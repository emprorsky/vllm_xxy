"""Bit-preserving BF16 activation and two 32-bit routing arrays in one all-gatherv."""
import torch
from vllm.triton_utils import triton,tl

@triton.jit
def copy_packet(P, X, W, I, H:tl.constexpr, K2:tl.constexpr, UNPACK:tl.constexpr, B:tl.constexpr):
    row=tl.program_id(0)
    h=tl.arange(0,B); k=tl.arange(0,K2)
    base=row*(H+2*K2)
    if UNPACK:
        tl.store(X+row*H+h,tl.load(P+base+h,mask=h<H,other=0),mask=h<H)
        tl.store(W+row*K2+k,tl.load(P+base+H+k))
        tl.store(I+row*K2+k,tl.load(P+base+H+K2+k))
    else:
        tl.store(P+base+h,tl.load(X+row*H+h,mask=h<H,other=0),mask=h<H)
        tl.store(P+base+H+k,tl.load(W+row*K2+k))
        tl.store(P+base+H+K2+k,tl.load(I+row*K2+k))

def eligible(x,w,i,extra,sizes,limit):
    return (extra is None and len(sizes)==2 and 0<min(sizes)
            and sum(sizes)<=limit and x.dtype==torch.bfloat16
            and w.dtype==torch.float32 and i.dtype==torch.int32
            and x.shape==(w.shape[0],2048) and w.shape==i.shape
            and w.shape[1]==8 and x.is_contiguous() and w.is_contiguous() and i.is_contiguous())

def pack(x,w,i):
    m,h=x.shape;k2=w.shape[1]*2
    p=torch.empty((m,h+2*k2),device=x.device,dtype=torch.bfloat16)
    copy_packet[(m,)](p.view(torch.int16),x.view(torch.int16),w.view(torch.int16),i.view(torch.int16),h,k2,False,triton.next_power_of_2(h),num_warps=4)
    return p

def unpack(p,h,k):
    m=p.shape[0]
    x=torch.empty((m,h),device=p.device,dtype=torch.bfloat16)
    w=torch.empty((m,k),device=p.device,dtype=torch.float32)
    i=torch.empty((m,k),device=p.device,dtype=torch.int32)
    copy_packet[(m,)](p.view(torch.int16),x.view(torch.int16),w.view(torch.int16),i.view(torch.int16),h,k*2,True,triton.next_power_of_2(h),num_warps=4)
    return x,w,i

def dispatch(comm,sizes,x,w,i):
    gathered=comm.all_gatherv(pack(x,w,i),dim=0,sizes=sizes)
    return unpack(gathered,x.shape[1],i.shape[1])

