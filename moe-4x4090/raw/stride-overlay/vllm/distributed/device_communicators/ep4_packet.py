"""Use one typed-opaque NCCL collective on EP4. Pad/unpad four ranks only when requested."""
import os,torch
from vllm.triton_utils import triton,tl
from vllm.distributed.device_communicators import packed_dispatch as packet
@triton.jit
def pio(P,X,W,I,A,B,C,D,NMAX,NLOCAL,H:tl.constexpr,K2:tl.constexpr,UNPACK:tl.constexpr,BLOCK:tl.constexpr):
 row=tl.program_id(0);cols=tl.arange(0,BLOCK);meta=tl.arange(0,K2)
 if UNPACK:
  src=tl.where(row<A,row,tl.where(row<A+B,NMAX+row-A,tl.where(row<A+B+C,2*NMAX+row-A-B,3*NMAX+row-A-B-C)))
  base=src*(H+2*K2)
  tl.store(X+row*H+cols,tl.load(P+base+cols,mask=cols<H,other=0),mask=cols<H)
  tl.store(W+row*K2+meta,tl.load(P+base+H+meta));tl.store(I+row*K2+meta,tl.load(P+base+H+K2+meta))
 else:
  base=row*(H+2*K2)
  tl.store(P+base+cols,tl.load(X+row*H+cols,mask=(row<NLOCAL)&(cols<H),other=0),mask=cols<H)
  tl.store(P+base+H+meta,tl.load(W+row*K2+meta,mask=row<NLOCAL,other=0));tl.store(P+base+H+K2+meta,tl.load(I+row*K2+meta,mask=row<NLOCAL,other=0))
def eligible(x,w,i,extra,sizes,limit):
 return (extra is None and len(sizes)==4 and min(sizes)>0 and sum(sizes)<=limit and x.dtype==torch.bfloat16 and w.dtype==torch.float32 and i.dtype==torch.int32 and x.shape==(w.shape[0],2048) and w.shape==i.shape and i.shape[1]==8 and all(t.is_contiguous() for t in (x,w,i)))
def dispatch(g,sizes,x,w,i,mode):
 if mode=='variable' or min(sizes)==max(sizes):return packet.dispatch(g,sizes,x,w,i)
 m,h=x.shape;k=w.shape[1];mx=max(sizes);total=sum(sizes);blk=triton.next_power_of_2(h)
 p=torch.empty((mx,h+4*k),device=x.device,dtype=x.dtype)
 pio[(mx,)](p.view(torch.int16),x.view(torch.int16),w.view(torch.int16),i.view(torch.int16),*sizes,mx,m,h,k*2,False,blk,num_warps=4)
 joined=g.all_gatherv(p,dim=0,sizes=[mx]*4)
 y=torch.empty((total,h),device=x.device,dtype=x.dtype);z=torch.empty((total,k),device=w.device,dtype=w.dtype);j=torch.empty_like(z,dtype=i.dtype)
 pio[(total,)](joined.view(torch.int16),y.view(torch.int16),z.view(torch.int16),j.view(torch.int16),*sizes,mx,m,h,k*2,True,blk,num_warps=4)
 return y,z,j

