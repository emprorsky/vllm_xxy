import torch
from vllm.triton_utils import triton,tl
@triton.jit
def meta_io(M,W,I,N,UNPACK:tl.constexpr,B:tl.constexpr):
 a=tl.program_id(0)*B+tl.arange(0,B);ok=a<N
 if UNPACK:
  z=tl.load(M+a,mask=ok,other=0).to(tl.uint64,bitcast=True)
  tl.store(W+a,(z&0xffffffff).to(tl.uint32).to(tl.int32,bitcast=True),mask=ok)
  tl.store(I+a,(z>>32).to(tl.int32),mask=ok)
 else:
  w=tl.load(W+a,mask=ok,other=0).to(tl.uint32,bitcast=True).to(tl.uint64)
  i=tl.load(I+a,mask=ok,other=0).to(tl.uint32,bitcast=True).to(tl.uint64)
  tl.store(M+a,((i<<32)|w).to(tl.int64,bitcast=True),mask=ok)
def dispatch(g,s,x,w,i):
 packed=torch.empty(i.shape,device=i.device,dtype=torch.int64)
 meta_io[(triton.cdiv(i.numel(),256),)](packed,w.view(torch.int32),i,i.numel(),False,256)
 y,m=g.all_gatherv([x,packed],dim=0,sizes=s)
 weights=torch.empty(m.shape,device=w.device,dtype=w.dtype);ids=torch.empty(m.shape,device=i.device,dtype=i.dtype)
 meta_io[(triton.cdiv(ids.numel(),256),)](m,weights.view(torch.int32),ids,ids.numel(),True,256)
 return y,weights,ids

