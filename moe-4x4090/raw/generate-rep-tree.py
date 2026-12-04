from pathlib import Path
import itertools,json
def trees(nodes):
 if len(nodes)==1:return [nodes[0]]
 out=[]
 for i in range(1,len(nodes)):
  for left in itertools.combinations(nodes,i):
   if nodes[0] not in left:continue
   right=[n for n in nodes if n not in left]
   out.extend((a,b) for a in trees(list(left)) for b in trees(right))
 return out
def postfix(t):return [t] if isinstance(t,int) else postfix(t[0])+postfix(t[1])+[4]
def expr(t):return 'v'+str(t) if isinstance(t,int) else '('+expr(t[0])+'+'+expr(t[1])+').to(tl.bfloat16).to(tl.float32)'
part="""import json, os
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
"""
for t in trees(list(range(4))):
 code=sum(v*(5**i) for i,v in enumerate(postfix(t)))
 part+='    elif CODE=='+str(code)+':out='+expr(t)+'\n'
part+="""    else:out=v0+v1+v2+v3
    tl.store(Y+m*H+c,out,mask=c<H)
def apply(x,y,ids):
    from vllm.distributed import get_ep_group
    s=sizes();rank=get_ep_group().rank_in_group
    code=99999 if s is None else select(rank,*s)
    reduce_parts[(x.size(0),triton.cdiv(x.size(2),256))](x,ids,y,x.size(2),code,256,num_warps=4)
"""
Path('replicate_tree.py').write_text(part)

