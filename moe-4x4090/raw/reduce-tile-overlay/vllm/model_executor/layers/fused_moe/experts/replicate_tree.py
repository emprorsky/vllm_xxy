import json, os
from functools import lru_cache
from pathlib import Path
import torch
from vllm.triton_utils import triton,tl
@lru_cache(1)
def table():
    return json.loads(Path(os.environ['EP_TREE_FILE']).read_text())
def sizes():
    from vllm.forward_context import get_forward_context
    meta=get_forward_context().dp_metadata
    if meta is None:return None
    v=meta.num_tokens_across_dp_cpu.tolist()
    if len(v)!=2:return None
    return [(int(q)+1)//2 for q in v]
@lru_cache(256)
def select(rank,a,b):
    from math import log2
    t=table();k=f'{rank},{a},{b}'
    if k in t:return t[k]['code']
    # Same root, same equal/unequal class and same direction. Interpolate in log-size.
    choices=[]
    for key,q in t.items():
        r,x,y=map(int,key.split(','))
        if r==rank and ((a>b)-(a<b))==((x>y)-(x<y)):
            choices.append((abs(log2(max(a,1)/x))+abs(log2(max(b,1)/y)),key,q['code']))
    return min(choices)[2] if choices else 99999
@triton.jit
def reduce_parts(X,IDS,Y,H:tl.constexpr,CODE:tl.constexpr,B:tl.constexpr):
    m=tl.program_id(0);c=tl.program_id(1)*B+tl.arange(0,B)
    v0=tl.full((B,),0.,tl.float32);v1=tl.full((B,),0.,tl.float32)
    v2=tl.full((B,),0.,tl.float32);v3=tl.full((B,),0.,tl.float32)
    for j in tl.static_range(8):
        owner=tl.load(IDS+m*8+j)//32
        v=tl.load(X+(m*8+j)*H+c,mask=c<H,other=0.).to(tl.float32)
        v0+=tl.where(owner==0,v,0.);v1+=tl.where(owner==1,v,0.)
        v2+=tl.where(owner==2,v,0.);v3+=tl.where(owner==3,v,0.)
    v0=v0.to(tl.bfloat16).to(tl.float32);v1=v1.to(tl.bfloat16).to(tl.float32)
    v2=v2.to(tl.bfloat16).to(tl.float32);v3=v3.to(tl.bfloat16).to(tl.float32)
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
    tl.store(Y+m*H+c,out,mask=c<H)
@lru_cache(512)
def _choice(m):
    from math import log2
    policy={1: (128, 2), 2: (256, 4), 4: (256, 4), 8: (256, 4), 16: (256, 4), 32: (256, 4), 64: (256, 4), 128: (256, 4), 256: (256, 4), 512: (256, 4)}
    return policy[min(policy,key=lambda k:abs(log2(max(1,m)/k)))]
def apply(x,y,ids):
    from vllm.distributed import get_ep_group
    s=sizes();rank=get_ep_group().rank_in_group
    code=99999 if s is None else select(rank,*s)
    b,w=_choice(x.size(0));reduce_parts[(x.size(0),triton.cdiv(x.size(2),b))](x,ids,y,x.size(2),code,b,num_warps=w)
