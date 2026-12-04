"""Two-rank unequal return counts; fuse the insertion of zero padding into one copy."""
import torch
from vllm.triton_utils import triton,tl
@triton.jit
def scatter_pack(X,P,N0,N1,NMAX,H:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0);cols=tl.arange(0,B)
    first=row<NMAX;offset=tl.where(first,row,row-NMAX+N0)
    valid=tl.where(first,row<N0,row-NMAX<N1)
    val=tl.load(X+offset*H+cols,mask=valid&(cols<H),other=0)
    tl.store(P+row*H+cols,val,mask=cols<H)
def eligible(x,sizes,limit):
    return (len(sizes)==2 and 0<min(sizes) and sizes[0]!=sizes[1] and sum(sizes)<=limit
            and x.dtype==torch.bfloat16 and x.shape==(sum(sizes),2048) and x.is_contiguous())
def combine(comm,x,sizes,output=None):
    n=max(sizes);h=x.shape[1];p=torch.empty((2*n,h),dtype=x.dtype,device=x.device)
    scatter_pack[(2*n,)](x,p,sizes[0],sizes[1],n,h,triton.next_power_of_2(h),num_warps=4)
    if output is not None and output.shape[0]==n:
        return comm.reduce_scatterv_into_output(p,output,dim=0,sizes=[n,n])
    y=comm.reduce_scatterv(p,dim=0,sizes=[n,n])[:sizes[comm.rank_in_group]]
    return y if output is None else output.copy_(y)

