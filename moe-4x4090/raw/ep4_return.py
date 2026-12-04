import torch
from vllm.triton_utils import triton,tl
@triton.jit
def insert_zeros(X,P,A,B,C,D,MX,H:tl.constexpr,BLOCK:tl.constexpr):
 row=tl.program_id(0);j=row//MX;local=row-j*MX
 start=tl.where(j==0,0,tl.where(j==1,A,tl.where(j==2,A+B,A+B+C)))
 size=tl.where(j==0,A,tl.where(j==1,B,tl.where(j==2,C,D)))
 cols=tl.arange(0,BLOCK);v=tl.load(X+(start+local)*H+cols,mask=(local<size)&(cols<H),other=0);tl.store(P+row*H+cols,v,mask=cols<H)
def eligible(x,s,limit):return len(s)==4 and 0<min(s)<max(s) and sum(s)<=limit and x.shape==(sum(s),2048) and x.dtype==torch.bfloat16 and x.is_contiguous()
def combine(comm,x,o,sizes):
 mx=max(sizes);h=x.shape[1];t=torch.empty((4*mx,h),dtype=x.dtype,device=x.device)
 insert_zeros[(4*mx,)](x,t,*sizes,mx,h,triton.next_power_of_2(h),num_warps=4)
 if o.shape[0]==mx:return comm.reduce_scatterv_into_output(t,o,dim=0,sizes=[mx]*4)
 y=comm.reduce_scatterv(t,dim=0,sizes=[mx]*4)
 return o.copy_(y[:o.shape[0]])

