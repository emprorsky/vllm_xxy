"""Activate only rows consumed by this EP rank in BF16 Qwen3 MoE."""
import torch
from vllm.triton_utils import triton,tl
from triton.language.extra.cuda import libdevice
@triton.jit
def local_swiglu(X,Y,IDS,MAP,M,D:tl.constexpr,R:tl.constexpr,C:tl.constexpr):
    row=tl.program_id(0)*R+tl.arange(0,R)
    col=tl.program_id(1)*C+tl.arange(0,C)
    e=tl.load(IDS+row,mask=row<M,other=0)
    local=tl.load(MAP+e,mask=row<M,other=-1)>=0
    mask=local[:,None]&(row[:,None]<M)&(col[None,:]<D)
    off=row[:,None]*(2*D)+col[None,:]
    gate=tl.load(X+off,mask=mask,other=0).to(tl.float32)
    up=tl.load(X+off+D,mask=mask,other=0).to(tl.float32)
    activated=tl.div_rn(gate,1.+libdevice.exp(-gate)).to(tl.bfloat16)
    tl.store(Y+row[:,None]*D+col[None,:],activated.to(tl.float32)*up,mask=mask)
def apply(x,y,ids,emap):
    m=x.size(0);d=y.size(1)
    local_swiglu[(triton.cdiv(m,4),triton.cdiv(d,256))](x,y,ids,emap,m,d,4,256,num_warps=4)

