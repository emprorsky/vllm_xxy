"""Recover the two-level BF16 sum from one four-rank gather for small token counts."""
import os
import torch
from vllm.triton_utils import triton,tl
@triton.jit
def fold_kernel(S,O,STRIDE,ROW0,H:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0);col=tl.arange(0,B);k=(ROW0+row)*H+col;ok=col<H
    a=tl.load(S+k,mask=ok,other=0).to(tl.float32);b=tl.load(S+STRIDE+k,mask=ok,other=0).to(tl.float32)
    c=tl.load(S+2*STRIDE+k,mask=ok,other=0).to(tl.float32);d=tl.load(S+3*STRIDE+k,mask=ok,other=0).to(tl.float32)
    even=(a+c).to(tl.bfloat16).to(tl.float32);odd=(b+d).to(tl.bfloat16).to(tl.float32)
    tl.store(O+row*H+col,even+odd,mask=ok)
def write(comm,x,output,sizes,dp,kind):
    row0=0 if dp==0 else sizes[0]
    if kind=='allreduce':
        return output.copy_(comm.all_reduce(x)[row0:row0+sizes[dp]])
    gathered=comm.all_gather(x,dim=0)
    fold_kernel[(output.shape[0],)](gathered,output,x.numel(),row0,x.shape[1],triton.next_power_of_2(x.shape[1]),num_warps=4)
    return output
def try_write(x,output,sp):
    from vllm.distributed import get_dp_group,get_ep_group,get_tp_group
    from vllm.forward_context import get_forward_context
    group=get_ep_group();dp=get_dp_group();tp=get_tp_group()
    if sp or group.world_size!=4 or dp.world_size!=2 or tp.world_size!=2 or x.dtype!=torch.bfloat16 or x.shape[1]!=2048:return False
    md=get_forward_context().dp_metadata
    if md is None:return False
    sizes=md.get_chunk_sizes_across_dp_rank()
    if sizes is None or len(sizes)!=2 or min(sizes)<=0 or sum(sizes)!=x.shape[0] or sizes[dp.rank_in_group]!=output.shape[0] or x.shape[0]>int(os.environ.get('EP_FOLD_LIMIT','64')):return False
    assert group.rank_in_group==2*dp.rank_in_group+tp.rank_in_group
    write(group,x,output,sizes,dp.rank_in_group,os.environ.get('EP_FOLD_KIND','gather'))
    return True

