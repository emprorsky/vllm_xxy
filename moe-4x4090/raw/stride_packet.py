"""Return a pitched activation view and materialize only the two small router fields."""
import torch
from vllm.triton_utils import triton, tl
from vllm.distributed.device_communicators import packed_dispatch
@triton.jit
def unpack_router_fields(P,W,I,T,H:tl.constexpr,K2:tl.constexpr,R:tl.constexpr):
    rows=tl.program_id(0)*R+tl.arange(0,R)
    c=tl.arange(0,K2);m=rows[:,None]<T
    j=rows[:,None]*(H+2*K2)+H+c[None,:]
    z=rows[:,None]*K2+c[None,:]
    tl.store(W+z,tl.load(P+j,mask=m,other=0),mask=m)
    tl.store(I+z,tl.load(P+j+K2,mask=m,other=0),mask=m)
def dispatch(g,s,x,w,i):
    m,h=x.shape;k=w.shape[1]
    packet=g.all_gatherv(packed_dispatch.pack(x,w,i),dim=0,sizes=s)
    n=packet.size(0);weight=torch.empty((n,k),device=x.device,dtype=w.dtype)
    ids=torch.empty((n,k),device=x.device,dtype=i.dtype)
    unpack_router_fields[(triton.cdiv(n,32),)](packet.view(torch.int16),weight.view(torch.int16),ids.view(torch.int16),n,h,2*k,32,num_warps=4)
    return packet[:,:h],weight,ids

