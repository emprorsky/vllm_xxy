import torch
from vllm.triton_utils import triton,tl
from vllm.model_executor.layers.fused_moe.experts import replicate_tree
@triton.jit
def parts(X,IDS,P,M,H:tl.constexpr,RANK:tl.constexpr,B:tl.constexpr):
    m=tl.program_id(0);c=tl.program_id(1)*B+tl.arange(0,B)
    lo=tl.full((B,),0.,tl.float32);hi=tl.full((B,),0.,tl.float32)
    for j in tl.static_range(8):
        e=tl.load(IDS+m*8+j)//32
        value=tl.load(X+(m*8+j)*H+c,mask=(c<H)&((e%2)==RANK),other=0.).to(tl.float32)
        lo+=tl.where(e==RANK,value,0.);hi+=tl.where(e==RANK+2,value,0.)
    tl.store(P+m*H+c,lo,mask=c<H);tl.store(P+(M+m)*H+c,hi,mask=c<H)
@triton.jit
def tree_sum(v0,v1,v2,v3,CODE:tl.constexpr):
    if CODE==99999:out=v0+v1+v2+v3
    elif CODE==77930:out=(v0+(v1+(v2+v3).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    elif CODE==77430:out=(v0+((v1+v2).to(tl.bfloat16).to(tl.float32)+v3).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    elif CODE==76830:out=(v0+((v1+v3).to(tl.bfloat16).to(tl.float32)+v2).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    elif CODE==77230:out=((v0+v1).to(tl.bfloat16).to(tl.float32)+(v2+v3).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    elif CODE==77110:out=((v0+v2).to(tl.bfloat16).to(tl.float32)+(v1+v3).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    elif CODE==76490:out=((v0+v3).to(tl.bfloat16).to(tl.float32)+(v1+v2).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    elif CODE==74930:out=((v0+(v1+v2).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)+v3).to(tl.bfloat16).to(tl.float32)
    elif CODE==74730:out=(((v0+v1).to(tl.bfloat16).to(tl.float32)+v2).to(tl.bfloat16).to(tl.float32)+v3).to(tl.bfloat16).to(tl.float32)
    elif CODE==74610:out=(((v0+v2).to(tl.bfloat16).to(tl.float32)+v1).to(tl.bfloat16).to(tl.float32)+v3).to(tl.bfloat16).to(tl.float32)
    elif CODE==71830:out=((v0+(v1+v3).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)+v2).to(tl.bfloat16).to(tl.float32)
    elif CODE==71730:out=(((v0+v1).to(tl.bfloat16).to(tl.float32)+v3).to(tl.bfloat16).to(tl.float32)+v2).to(tl.bfloat16).to(tl.float32)
    elif CODE==71490:out=(((v0+v3).to(tl.bfloat16).to(tl.float32)+v1).to(tl.bfloat16).to(tl.float32)+v2).to(tl.bfloat16).to(tl.float32)
    elif CODE==68710:out=((v0+(v2+v3).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)+v1).to(tl.bfloat16).to(tl.float32)
    elif CODE==68610:out=(((v0+v2).to(tl.bfloat16).to(tl.float32)+v3).to(tl.bfloat16).to(tl.float32)+v1).to(tl.bfloat16).to(tl.float32)
    elif CODE==68490:out=(((v0+v3).to(tl.bfloat16).to(tl.float32)+v2).to(tl.bfloat16).to(tl.float32)+v1).to(tl.bfloat16).to(tl.float32)
    else:out=v0+v1+v2+v3
    return out
@triton.jit
def merge(S,Y,M,H:tl.constexpr,C0:tl.constexpr,C1:tl.constexpr,B:tl.constexpr):
    m=tl.program_id(0);c=tl.program_id(1)*B+tl.arange(0,B);i=m*H+c;step=M*H
    v0=tl.load(S+i,mask=c<H,other=0.).to(tl.float32);v2=tl.load(S+step+i,mask=c<H,other=0.).to(tl.float32)
    v1=tl.load(S+2*step+i,mask=c<H,other=0.).to(tl.float32);v3=tl.load(S+3*step+i,mask=c<H,other=0.).to(tl.float32)
    if m<M//2:v=tree_sum(v0,v1,v2,v3,C0)
    else:v=tree_sum(v0,v1,v2,v3,C1)
    tl.store(Y+i,v,mask=c<H)
def apply(x,y,ids):
    from vllm.distributed import get_tp_group,get_ep_group
    pair=get_tp_group();rank=get_ep_group().rank_in_group
    m,k,h=x.shape;assert m%2==0 and h==2048 and k==8 and pair.world_size==2
    shape=replicate_tree.sizes() or [m//2,m//2]
    c0=replicate_tree.select(rank//2*2,*shape);c1=replicate_tree.select(rank//2*2+1,*shape)
    partial=torch.empty((2,m,h),device=x.device,dtype=x.dtype)
    grid=(m,triton.cdiv(h,256));parts[grid](x,ids,partial,m,h,rank%2,256,num_warps=4)
    shared=pair.all_gather(partial,dim=0);merge[grid](shared,y,m,h,c0,c1,256,num_warps=4)

