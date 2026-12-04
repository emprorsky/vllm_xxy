"""Turn ragged two-rank dispatch into one uniform all-gather and fuse padding removal."""
import torch
from vllm.triton_utils import triton,tl
from vllm.distributed.device_communicators import packed_dispatch as ordinary

@triton.jit
def padded_io(P,X,W,I,H:tl.constexpr,K2:tl.constexpr,N0,NMAX,NLOCAL,UNPACK:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0);h=tl.arange(0,B);k=tl.arange(0,K2)
    if UNPACK:
        srcrow=tl.where(row<N0,row,row-N0+NMAX)
        base=srcrow*(H+2*K2)
        tl.store(X+row*H+h,tl.load(P+base+h,mask=h<H,other=0),mask=h<H)
        tl.store(W+row*K2+k,tl.load(P+base+H+k))
        tl.store(I+row*K2+k,tl.load(P+base+H+K2+k))
    else:
        base=row*(H+2*K2)
        tl.store(P+base+h,tl.load(X+row*H+h,mask=(row<NLOCAL)&(h<H),other=0),mask=h<H)
        tl.store(P+base+H+k,tl.load(W+row*K2+k,mask=row<NLOCAL,other=0))
        tl.store(P+base+H+K2+k,tl.load(I+row*K2+k,mask=row<NLOCAL,other=0))

def dispatch(comm,sizes,x,w,i):
    if sizes[0]==sizes[1]:return ordinary.dispatch(comm,sizes,x,w,i)
    m,h=x.shape;k=i.shape[1];nmax=max(sizes);total=sum(sizes)
    padded=torch.empty((nmax,h+4*k),device=x.device,dtype=x.dtype)
    padded_io[(nmax,)](padded.view(torch.int16),x.view(torch.int16),w.view(torch.int16),i.view(torch.int16),h,2*k,sizes[0],nmax,m,False,triton.next_power_of_2(h),num_warps=4)
    joined=comm.all_gatherv(padded,dim=0,sizes=[nmax,nmax])
    y=torch.empty((total,h),device=x.device,dtype=x.dtype)
    weights=torch.empty((total,k),device=w.device,dtype=w.dtype);ids=torch.empty_like(weights,dtype=i.dtype)
    padded_io[(total,)](joined.view(torch.int16),y.view(torch.int16),weights.view(torch.int16),ids.view(torch.int16),h,2*k,sizes[0],nmax,m,True,triton.next_power_of_2(h),num_warps=4)
    return y,weights,ids

