"""Frozen search selection; requires independent full decision before adoption.

Helper ABI: _plans[(M,N,K)]=[id,split], _ext.execute(x,w,y,scratch,id,split).
Scratch is persistent and private to this runtime; fp32 split-K partials only.
"""
import importlib.util
from pathlib import Path
import torch
from kbench import cuda
CUDA_SRC = '#include "/mnt/drive2/trtllm-venv/lib/python3.12/site-packages/flashinfer/data/cutlass/include/cutlass/gemm/device/gemm.h"\n#include <cuda_bf16.h>\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAGuard.h>\n#include <c10/cuda/CUDAException.h>\nnamespace variant_0 {\nusing E = cutlass::bfloat16_t;\nconstexpr int BM=32, BN=128, BK=64;\nconstexpr int WM=32, WN=32, STAGES=3;\nconstexpr int SPLIT=4, SWIZZLE=1, EP=4;\n\nusing O = std::conditional_t<SPLIT == 1, E, float>;\n// Each blockIdx.z owns a separate fp32 output plane. CUTLASS sees a local GEMM.\nstruct Swizzle : cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SWIZZLE> {\n  CUTLASS_DEVICE static cutlass::gemm::GemmCoord get_tile_offset(int log) {\n    auto t = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SWIZZLE>::get_tile_offset(log);\n    return {t.m(), t.n(), 0};\n  }\n};\nusing G = cutlass::gemm::device::Gemm<E,cutlass::layout::RowMajor,\n    E,cutlass::layout::ColumnMajor,O,cutlass::layout::RowMajor,float,\n    cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,\n    cutlass::gemm::GemmShape<BM,BN,BK>,cutlass::gemm::GemmShape<WM,WN,BK>,\n    cutlass::gemm::GemmShape<16,8,16>,\n    cutlass::epilogue::thread::LinearCombination<O,EP,float,float>,Swizzle,STAGES,8,8>;\nusing Kernel = typename G::GemmKernel;\nconstexpr int SWEEP_SMEM = ((BM+BN)*BK*2*STAGES > (BM/WM)*8*(BN+8)*4*((SPLIT>1 && EP==4)?2:1) ? (BM+BN)*BK*2*STAGES : (BM/WM)*8*(BN+8)*4*((SPLIT>1 && EP==4)?2:1))+16;\nstatic_assert(sizeof(typename Kernel::SharedStorage) <= SWEEP_SMEM, "shared memory bound");\nstatic_assert(sizeof(typename Kernel::SharedStorage) <= 99*1024, "SM120 shared memory limit");\nstatic_assert(Kernel::kThreadCount <= 48*32, "SM120 warp limit");\nextern "C" __global__ void sweep_kernel_0(E const* x, E const* w, O* out, int M, int N, int K) {\n  extern __shared__ __align__(16) char smem[];\n  int chunk = ((K+BK-1)/BK+SPLIT-1)/SPLIT*BK;\n  int first = int(blockIdx.z)*chunk;\n  int count = min(chunk,K-first);\n  O* dest = out + int64_t(blockIdx.z)*M*N;\n  typename Kernel::Params params({M,N,count},{(M+BM-1)/BM,(N+BN-1)/BN,1},\n      {const_cast<E*>(x)+first,K},{const_cast<E*>(w)+first,K},\n      {dest,N},{dest,N},{1.f,0.f});\n  Kernel kernel;\n  kernel(params,*reinterpret_cast<typename Kernel::SharedStorage*>(smem));\n}\nextern "C" __global__ void sweep_tail_0(E const* x, E const* w, O* y, int M,int N,int K) {\n  int i=blockIdx.x*blockDim.x+threadIdx.x;\n  if(i>=M*N) return;\n  int m=i/N,n=i%N;\n  int chunk=((K+BK-1)/BK+SPLIT-1)/SPLIT*BK;\n  float sum=0;\n  for(int k=blockIdx.z*chunk;k<min(K,(int(blockIdx.z)+1)*chunk);++k)\n    sum=fmaf(float(x[m*K+k]),float(w[n*K+k]),sum);\n  y[int64_t(blockIdx.z)*M*N+i]=O(sum);\n}\nextern "C" __global__ void sweep_reduce_0(float const* partial,E* y,int size) {\n  int i=blockIdx.x*blockDim.x+threadIdx.x;\n  if(i<size) {\n    float sum=0;\n    #pragma unroll\n    for(int s=0;s<SPLIT;++s) sum+=partial[int64_t(s)*size+i];\n    y[i]=E(sum);\n  }\n}\n\nvoid run(torch::Tensor x,torch::Tensor w,torch::Tensor y,torch::Tensor workspace) {\n  c10::cuda::CUDAGuard guard(x.device());\n  int m=x.size(0),n=w.size(0),k=x.size(1);\n\n  auto tmp = SPLIT==1 ? y : workspace;\n  auto stream=at::cuda::getCurrentCUDAStream(x.get_device());\n  auto a=reinterpret_cast<E const*>(x.data_ptr());\n  auto b=reinterpret_cast<E const*>(w.data_ptr());\n  auto c=reinterpret_cast<O*>(tmp.data_ptr());\n  if(k%8 || n%EP || k<SPLIT*BK) {\n    sweep_tail_0<<<dim3((m*n+255)/256,1,SPLIT),256,0,stream>>>(a,b,c,m,n,k);\n  } else {\n    constexpr int smem=SWEEP_SMEM;\n    cudaFuncSetAttribute(sweep_kernel_0,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);\n    dim3 grid=Swizzle::get_grid_shape({(m+BM-1)/BM,(n+BN-1)/BN,SPLIT});\n    sweep_kernel_0<<<grid,Kernel::kThreadCount,smem,stream>>>(a,b,c,m,n,k);\n  }\n  if constexpr(SPLIT>1)\n    sweep_reduce_0<<<(m*n+255)/256,256,0,stream>>>((float*)tmp.data_ptr(),(E*)y.data_ptr(),m*n);\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n  return;\n}\n}\nvoid execute(torch::Tensor x,torch::Tensor w,torch::Tensor y,torch::Tensor workspace,int id,int split) {\n  switch(id) {\ncase 0: variant_0::run(x,w,y,workspace); break;\n  default: TORCH_CHECK(false,"unknown sweep plan");\n  }\n}\n'
_ext = cuda.load('sweep_decode_table', CUDA_SRC, 'void execute(torch::Tensor x,torch::Tensor w,torch::Tensor y,torch::Tensor workspace,int id,int split);', ['execute'], extra_cuda_cflags=['--expt-relaxed-constexpr', '-I/mnt/drive2/trtllm-venv/lib/python3.12/site-packages/flashinfer/data/cutlass/include'])
_plans = {(16, 4096, 21504): [0, 4], (32, 4096, 21504): [0, 4], (8, 4096, 21504): [0, 4]}
_WORKSPACE_BYTES = 2097152
_workspace = None
_incumbent = None

def prepare(state):
    global _workspace
    _workspace = torch.empty(_WORKSPACE_BYTES, device='cuda', dtype=torch.uint8)

def kernel_fn(inputs):
    x, w = (inputs['x'], inputs['w'])
    key = (x.shape[0], w.shape[0], x.shape[1])
    plan = _plans.get(key)
    if plan is None:
        raise KeyError(key)
    y = torch.empty((key[0], key[1]), device=x.device, dtype=x.dtype)
    _ext.execute(x, w, y, _workspace, *plan)
    return y
