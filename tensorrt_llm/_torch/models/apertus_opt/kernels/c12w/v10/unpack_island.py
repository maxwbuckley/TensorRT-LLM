# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/unpack_island.py
"""Experimental exact inverse on selected SMs; no custom floating-point math.

The original integer decode/store body is copied verbatim into a work-queue
loop. Each selected CTA holds 96 KiB shared memory to limit co-residency.
Whether this helps native GEMMs is a measurement, not an affinity guarantee.
"""
import hashlib
import json
from pathlib import Path

from tensorrt_llm._torch.models.apertus_opt.c12w.v10_routes import load

HERE=Path(__file__).resolve().parent
base=load(HERE/'kbench/problems/gemm_c12w_prefill/unpackcoal_default.py')
BEGIN='  int lane=i%32,tile=i/32,'
END='\n  }\n}\nvoid unpack_into('
assert base.CUDA_SRC.count(BEGIN)==base.CUDA_SRC.count(END)==1
body=base.CUDA_SRC[base.CUDA_SRC.index(BEGIN):base.CUDA_SRC.index(END)]
assert body.endswith('\n  }') # end the four original integer stores
assert '__shfl_sync(0xffffffffu' in body
prefix=base.CUDA_SRC[:base.CUDA_SRC.index('__global__')]
SOURCE=prefix+r'''
constexpr int MASK_SIZE=1024, CHUNK=16384, SMEM=96*1024;
__device__ __forceinline__ unsigned sm_id(){
  unsigned value; asm volatile("mov.u32 %0, %%smid;":"=r"(value)); return value;
}
__global__ void census(int* mask,int* overflow){
  extern __shared__ unsigned char reserved[];
  if(threadIdx.x==0){
    unsigned id=sm_id(); if(id<MASK_SIZE) atomicExch(mask+id,1); else atomicExch(overflow,1);
    // Hold one large CTA/SM while the rest of the census grid is scheduled.
    reserved[0]=1; unsigned long long start=clock64();
    while(clock64()-start<300000ULL){asm volatile("":::"memory");}
  }
}
template<int THREADS>
__global__ void __launch_bounds__(THREADS,1) island_decode(uint32_t const* words,uint32_t const* header,
    uint4 const* payload,uint32_t const* bias,uint16_t* out,int N,int K,
    int const* mask,int* state){
  extern __shared__ unsigned char reserved[];
  __shared__ int start;
  unsigned id=sm_id();
  if(id>=MASK_SIZE || !mask[id]) return;
  // Keep the dynamic reservation observable. No value affects decoded bits.
  if(threadIdx.x==0){
    reserved[0]=1;
    if(atomicCAS(state+3+id,0,1)==0) atomicAdd(state+1,1);
  }
  int kt=((K+31)/32)*2,nt=(N+15)/16;
  while(true){
    if(threadIdx.x==0) start=atomicAdd(state,CHUNK);
    __syncthreads();
    if(start>=nt*kt*32) break;
    // Both chunk boundaries and the total are warp multiples, including tails.
    for(int i=start+threadIdx.x;i<min(start+CHUNK,nt*kt*32);i+=blockDim.x){
''' +body+r'''
    }
    __syncthreads();
  }
}
// If the scheduler never visits a selected SM, execute the original inverse.
// This tail is ordered after every island CTA on the same side stream.
__global__ void missed_decode(uint32_t const* words,uint32_t const* header,
    uint4 const* payload,uint32_t const* bias,uint16_t* out,int N,int K,int const* state){
  if(state[0]!=0) return;
  int kt=((K+31)/32)*2,nt=(N+15)/16;
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<nt*kt*32;i+=gridDim.x*blockDim.x){
''' +body+r'''
  }
}
__global__ void mark_done(int* state){atomicExch(state+2,1);}
__global__ void wait_started(int* state,int count){
  if(threadIdx.x==0){
    while(atomicAdd(state+1,0)<count && atomicAdd(state+2,0)==0){__nanosleep(64);}
  }
}
void get_census(torch::Tensor mask,torch::Tensor overflow,int64_t grid){
  c10::cuda::CUDAGuard guard(mask.device());
  auto stream=at::cuda::getCurrentCUDAStream(mask.get_device());
  C10_CUDA_CHECK(cudaFuncSetAttribute(census,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM));
  census<<<grid,128,SMEM,stream>>>(mask.data_ptr<int>(),overflow.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void configure_island(torch::Tensor state){
  c10::cuda::CUDAGuard guard(state.device());
  C10_CUDA_CHECK(cudaFuncSetAttribute(island_decode<128>,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM));
  C10_CUDA_CHECK(cudaFuncSetAttribute(island_decode<512>,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM));
  C10_CUDA_CHECK(cudaFuncSetAttribute(island_decode<1024>,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM));
}
void unpack_island(torch::Tensor words,torch::Tensor header,torch::Tensor payload,
    torch::Tensor bias,torch::Tensor out,torch::Tensor mask,torch::Tensor state,
    int64_t n,int64_t k,int64_t grid,int64_t threads){
  c10::cuda::CUDAGuard guard(words.device());
  auto stream=at::cuda::getCurrentCUDAStream(words.get_device());
  TORCH_CHECK(mask.scalar_type()==torch::kInt32 && mask.numel()==MASK_SIZE);
  TORCH_CHECK(state.scalar_type()==torch::kInt32 && state.numel()==MASK_SIZE+3);
  auto w=(uint32_t*)words.data_ptr();auto h=(uint32_t*)header.data_ptr();
  auto p=(uint4*)payload.data_ptr();auto b=(uint32_t*)bias.data_ptr();auto o=(uint16_t*)out.data_ptr();
  #define ISLAND_LAUNCH(T) island_decode<T><<<grid,T,SMEM,stream>>>(w,h,p,b,o,n,k,mask.data_ptr<int>(),state.data_ptr<int>())
  if(threads==128){ISLAND_LAUNCH(128);}
  else if(threads==512){ISLAND_LAUNCH(512);}
  else if(threads==1024){ISLAND_LAUNCH(1024);}
  else{TORCH_CHECK(false,"Unsupported island thread count");}
  #undef ISLAND_LAUNCH
  missed_decode<<<grid,128,0,stream>>>(w,h,p,b,o,n,k,state.data_ptr<int>());
  mark_done<<<1,1,0,stream>>>(state.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void wait_island(torch::Tensor state,int64_t count){
  c10::cuda::CUDAGuard guard(state.device());
  auto stream=at::cuda::getCurrentCUDAStream(state.get_device());
  wait_started<<<1,32,0,stream>>>(state.data_ptr<int>(),count);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
'''
DECLS='''
void get_census(torch::Tensor mask,torch::Tensor overflow,int64_t grid);
void configure_island(torch::Tensor state);
void unpack_island(torch::Tensor words,torch::Tensor header,torch::Tensor payload,torch::Tensor bias,torch::Tensor out,torch::Tensor mask,torch::Tensor state,int64_t n,int64_t k,int64_t grid,int64_t threads);
void wait_island(torch::Tensor state,int64_t count);
'''
_ext=None


def api():
    global _ext
    if _ext is None:
        from kbench import cuda
        _ext=cuda.load('task11_unpack_island',SOURCE,DECLS,
                      ['get_census','configure_island','unpack_island','wait_island'])
    return _ext


class Island:
    def __init__(self,mask,count,threads=128):
        import torch
        assert mask.dtype==torch.int32 and mask.numel()==1024 and 0<=count<=1024
        assert threads in (128,512,1024)
        self.mask,self.count,self.threads=mask,count,threads
        self.state=torch.zeros(1027,device=mask.device,dtype=torch.int32)
        self.extension=api()
        self.extension.configure_island(self.state)

    def unpack_into(self,inputs,out,grid=1360,*,reset=True):
        # Direct single-stream callers reset here. Side-stream callers must
        # reset on main BEFORE its fork event, so the start wait cannot read a
        # previous replay's completion flag before the side reset has executed.
        if reset:self.state.zero_()
        self.extension.unpack_island(inputs['words'],inputs['header'],inputs['payload'],
            inputs['bias'],out,self.mask,self.state,inputs['n'],inputs['k'],grid,self.threads)
        return out

    def wait(self):
        self.extension.wait_island(self.state,self.count)


def build():
    extension=api()
    import re
    import subprocess
    usage=subprocess.check_output(['/usr/local/cuda-13.2/bin/cuobjdump',
        '--dump-resource-usage',extension.__file__],text=True)
    functions={name:dict(registers=int(reg),stack=int(stack),shared=int(shared),local=int(local))
        for name,reg,stack,shared,local in re.findall(
            r'Function (\S+):\s+REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)',usage)}
    island={str(t):next(row for name,row in functions.items()
        if f'island_decodeILi{t}E' in name) for t in (128,512,1024)}
    wait=next(row for name,row in functions.items() if 'wait_started' in name)
    assert all(r['stack']==r['local']==0 and r['registers']<=64 for r in island.values())
    import torch
    assert not torch.cuda.is_initialized()
    assert SOURCE.count(body)==2
    report=dict(passed=True,cuda_initialized=False,
        original_source_sha256=hashlib.sha256(base.CUDA_SRC.encode()).hexdigest(),
        integer_body_sha256=hashlib.sha256(body.encode()).hexdigest(),
        source_sha256=hashlib.sha256(SOURCE.encode()).hexdigest(),
        exact_decode_body_copies=2,chunk=16384,dynamic_shared_bytes=98304,
        threads=[128,512,1024],attributes_configured_before_capture=True,
        compiled_island_resources=island,compiled_wait_resources=wait,
        scope='CPU compile and verbatim integer-body proof only. SM census, all-zero-mask '
              'tail, actual129 weights/original operators, graph replay/progress and costs '
              'remain worker gates. No engine, BF16 GEMM math or serving admission.')
    (HERE/'unpack-island-cpu.json').write_text(json.dumps(report,indent=2)+'\n')
    print('SM island CPU build/verbatim integer decode PASS; CUDA uninitialized')


if __name__=='__main__':
    build()
