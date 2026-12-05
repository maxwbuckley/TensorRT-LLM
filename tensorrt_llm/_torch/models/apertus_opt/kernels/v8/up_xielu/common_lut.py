"""Exact BF16 xIELU lookup epilogue, avoiding per-output transcendental work.

The 128 KiB table is generated once per coefficient set by the current CUDA
activation in prepare(), exclusively inside the kbench worker. All 65536 BF16
bit patterns are indexed after the required intermediate BF16 rounding.
"""
from pathlib import Path
import ast
import importlib.util
from kbench import cuda

p=Path(__file__).resolve().parent
source=ast.parse((p/"common.py").read_text())
base=next(ast.literal_eval(n.value) for n in source.body
          if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="CUDA_SRC" for t in n.targets))
base=base[:base.index('// Deliberately round')]
CUDA_SRC=base+r'''
struct LutEpilogue {
  using ElementOutput=cutlass::bfloat16_t;
  using ElementAccumulator=float;
  using ElementCompute=float;
  static int const kCount=8;
  using FragmentOutput=cutlass::Array<ElementOutput,kCount>;
  using FragmentAccumulator=cutlass::Array<float,kCount>;
  struct Params { ElementOutput const* table; };
  Params p;
  CUTLASS_HOST_DEVICE LutEpilogue(Params const &params):p(params) {}
  CUTLASS_HOST_DEVICE bool is_source_needed() const { return false; }
  CUTLASS_HOST_DEVICE void set_k_partition(int,int) {}
  CUTLASS_DEVICE FragmentOutput operator()(FragmentAccumulator const &a) const {
    FragmentOutput out;
    CUTLASS_PRAGMA_UNROLL
    for(int i=0;i<kCount;i++) {
      auto rounded=cutlass::bfloat16_t(a[i]);
      out[i]=p.table[rounded.raw()];
    }
    return out;
  }
  CUTLASS_DEVICE FragmentOutput operator()(FragmentAccumulator const &a,FragmentOutput const &) const {
    return (*this)(a);
  }
};
template<int Tile,bool UseLut=true>
torch::Tensor cutlass_lut(torch::Tensor x,torch::Tensor w,torch::Tensor table,double ap=0,double an=0,double beta=0,double eps=0) {
  c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && x.scalar_type()==at::kBFloat16 && w.scalar_type()==at::kBFloat16,"contiguous BF16 x/w required");
  if constexpr(UseLut) TORCH_CHECK(table.scalar_type()==at::kBFloat16 && table.is_contiguous() && table.numel()==65536 && table.device()==x.device(),"65536-entry BF16 activation table required");
  using B=cutlass::bfloat16_t;
  constexpr int TM=Tile==1?128:64, TN=Tile==0?256:128;
  constexpr int WM=Tile==2?32:64, Stages=Tile==2?3:4;
  using Epi=typename std::conditional<UseLut,LutEpilogue,
    cutlass::epilogue::thread::LinearCombination<B,8,float,float>>::type;
  using Gemm=cutlass::gemm::device::Gemm<B,cutlass::layout::RowMajor,
    B,cutlass::layout::ColumnMajor,B,cutlass::layout::RowMajor,float,
    cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<TM,TN,32>,cutlass::gemm::GemmShape<WM,64,32>,
    cutlass::gemm::GemmShape<16,8,16>,Epi,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,Stages,8,8>;
  int m=x.size(0),k=x.size(1),n=w.size(0);
  TORCH_CHECK(w.size(1)==k && x.device()==w.device(),"GEMM shape/device mismatch");
  auto out=torch::empty({m,n},x.options());
  typename Epi::Params ep;
  if constexpr(UseLut) ep={(B*)table.data_ptr()};
  else ep=typename Epi::Params(1.f,0.f);
  typename Gemm::Arguments args({m,n,k},{(B*)x.data_ptr(),k},{(B*)w.data_ptr(),k},
    {(B*)out.data_ptr(),n},{(B*)out.data_ptr(),n},ep);
  Gemm op;
  TORCH_CHECK(op.can_implement(args)==cutlass::Status::kSuccess,"CUTLASS LUT can_implement");
  TORCH_CHECK(op(args,nullptr,at::cuda::getCurrentCUDAStream())==cutlass::Status::kSuccess,"CUTLASS LUT launch");
  if constexpr(UseLut) return out;
  else return xielu(out,ap,an,beta,eps);
}
torch::Tensor lut_up(torch::Tensor x,torch::Tensor w,torch::Tensor table,int64_t tile) {
  if(tile==0) return cutlass_lut<0>(x,w,table);
  if(tile==1) return cutlass_lut<1>(x,w,table);
  TORCH_CHECK(tile==2,"unknown tile");
  return cutlass_lut<2>(x,w,table);
}
torch::Tensor unfused128(torch::Tensor x,torch::Tensor w,double ap,double an,double beta,double eps) {
  return cutlass_lut<1,false>(x,w,x,ap,an,beta,eps);
}
'''
CPP_SRC="torch::Tensor xielu(torch::Tensor,double,double,double,double); torch::Tensor lut_up(torch::Tensor,torch::Tensor,torch::Tensor,int64_t); torch::Tensor unfused128(torch::Tensor,torch::Tensor,double,double,double,double);"
headers=Path(importlib.util.find_spec("flashinfer").origin).parent/"data/cutlass/include"
ext=cuda.load("apertus_up_xielu_lut",CUDA_SRC,CPP_SRC,["xielu","lut_up","unfused128"],
              extra_cuda_cflags=[f"-I{headers}"])
