"""Compact only this GPU's routed branches into BM-sized expert blocks."""
import torch
from vllm.triton_utils import triton, tl
@triton.jit(do_not_specialize=["N"])
def count_and_prefix_runtime(IDS,MAP,OFF,COUNT,TOTAL,N,E:tl.constexpr,BM:tl.constexpr,V:tl.constexpr):
    i=tl.arange(0,V)
    g=tl.load(IDS+i,mask=i<N,other=0)
    local=tl.load(MAP+g,mask=i<N,other=-1)
    bins=tl.histogram(tl.where((i<N)&(local>=0),local,E),E)
    blocks=(bins+BM-1)//BM
    inclusive=tl.cumsum(blocks,0)
    j=tl.arange(0,E)
    tl.store(OFF+j,inclusive-blocks);tl.store(COUNT+j,bins)
    tl.store(TOTAL,tl.sum(blocks,0)*BM)
@triton.jit(do_not_specialize=["N"])
def compact_rows_runtime(IDS,MAP,OFF,COUNT,SORTED,EXPERT,N,E:tl.constexpr,BM:tl.constexpr,V:tl.constexpr,MAX_BLOCKS:tl.constexpr):
    e=tl.program_id(0);count=tl.load(COUNT+e)
    if count>0:
        off=tl.load(OFF+e);i=tl.arange(0,V)
        g=tl.load(IDS+i,mask=i<N,other=0);mapped=tl.load(MAP+g,mask=i<N,other=-1)
        hit=(i<N)&(mapped==e)
        pos=tl.cumsum(hit.to(tl.int32),0)-1
        tl.store(SORTED+off*BM+pos,i,mask=hit)
        nb=(count+BM-1)//BM;p=tl.arange(0,BM)
        tl.store(SORTED+off*BM+count+p,N,mask=p<nb*BM-count)
        b=tl.arange(0,MAX_BLOCKS);tl.store(EXPERT+off+b,e,mask=b<nb)
def assign(ids,emap,bm,experts=32):
    n=ids.numel();assert n>0 and experts==32 and ids.is_contiguous()
    max_blocks=min(n,(n+experts*(bm-1)+bm-1)//bm)
    dev=ids.device;kw=dict(device=dev,dtype=torch.int32)
    sorted_ids=torch.empty(max_blocks*bm,**kw);expert=torch.empty(max_blocks,**kw);total=torch.empty(1,**kw)
    offsets=torch.empty(experts,**kw);counts=torch.empty_like(offsets);v=triton.next_power_of_2(n)
    count_and_prefix_runtime[(1,)](ids,emap,offsets,counts,total,n,experts,bm,v,num_warps=4)
    compact_rows_runtime[(experts,)](ids,emap,offsets,counts,sorted_ids,expert,n,experts,bm,v,triton.next_power_of_2(triton.cdiv(n,bm)),num_warps=4)
    return sorted_ids,expert,total

