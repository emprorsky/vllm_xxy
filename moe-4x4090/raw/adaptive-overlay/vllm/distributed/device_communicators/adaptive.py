import json,math,os
from pathlib import Path
from functools import lru_cache
from vllm.distributed.device_communicators import ep4_packet,meta_packet
_policy={tuple(map(int,k.split(','))):v for k,v in json.loads((Path(os.environ['EP_RESULT_DIR'])/'data/comm-policy.json').read_text()).items()}
@lru_cache(1024)
def select(a,b,mode):
 if mode=='metadata':return 'metadata'
 size=tuple(sorted((a,b)))
 if size in _policy:return _policy[size]
 if a<1 or b<1:return 'native'
 nearest=min(_policy,key=lambda s:abs(math.log2(s[0]/size[0]))+abs(math.log2(s[1]/size[1])))
 distance=abs(math.log2(nearest[0]/size[0]))+abs(math.log2(nearest[1]/size[1]))
 return _policy[nearest] if distance<=.65 else 'native'
def apply(g,s,x,w,i,mode):
 if mode=='metadata':return meta_packet.dispatch(g,s,x,w,i)
 return ep4_packet.dispatch(g,s,x,w,i,mode)

