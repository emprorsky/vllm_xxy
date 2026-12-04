"""Qwen3 BF16 grouped GEMM epilogue. Keep identical BF16 rounding boundaries."""
import torch
from vllm.triton_utils import triton,tl
from triton.language.extra.cuda import libdevice
@triton.jit(do_not_specialize=["M"])
def gate_up_swiglu_runtime(X,W,Y,S,E,T,M,H:tl.constexpr,D:tl.constexpr,K:tl.constexpr,SM:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,GN:tl.constexpr):
    # Group neighboring output tiles on the same expert before moving to another row block.
    pid=tl.program_id(0);nblocks=tl.cdiv(D,BN);mb=pid//nblocks;nb=pid%nblocks
    if mb*BM>=tl.load(T):return
    expert=tl.load(E+mb).to(tl.int64)
    if expert<0:return
    rows=tl.load(S+mb*BM+tl.arange(0,BM)).to(tl.int64);active=rows<M*K
    cols=nb*BN+tl.arange(0,BN);kk=tl.arange(0,BK)
    xp=X+(rows//K)[:,None]*SM+kk[None,:]
    base=W+expert*(2*D*H)+kk[:,None]+cols[None,:]*H
    gate=tl.full((BM,BN),0,tl.float32);up=tl.full((BM,BN),0,tl.float32)
    for step in range(0,tl.cdiv(H,BK)):
        a=tl.load(xp,mask=active[:,None],other=0.)
        b0=tl.load(base,mask=cols[None,:]<D,other=0.)
        b1=tl.load(base+D*H,mask=cols[None,:]<D,other=0.)
        gate+=tl.dot(a,b0);up+=tl.dot(a,b1)
        xp+=BK;base+=BK
    g=gate.to(tl.bfloat16).to(tl.float32);u=up.to(tl.bfloat16).to(tl.float32)
    act=tl.div_rn(g,1.+libdevice.exp(-g)).to(tl.bfloat16).to(tl.float32)
    tl.store(Y+rows[:,None]*D+cols[None,:],act*u,mask=active[:,None]&(cols[None,:]<D))
def apply(x,w,y,sorted_ids,experts,total,config,bn):
    m,h=x.shape;d=y.shape[1];bm=config['BLOCK_SIZE_M'];bk=config['BLOCK_SIZE_K'];em=sorted_ids.numel()
    if m<bm:em=min(em,m*8*bm)
    assert h%bk==0 and w.is_contiguous() and y.is_contiguous() and d%bn==0
    gate_up_swiglu_runtime[(triton.cdiv(em,bm)*triton.cdiv(d,bn),)](x,w,y,sorted_ids,experts,total,m,h,d,8,x.stride(0),bm,bn,bk,1,num_warps=4,num_stages=1)

