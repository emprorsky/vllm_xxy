"""Calibrate local native Triton expert compute time with real routes and varied equal-memory placements."""
import os,json,statistics as st
from pathlib import Path
import torch,numpy as np
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);dev=torch.device('cuda',rank);torch.manual_seed(550+rank)
w1=torch.randn(32,1536,2048,device=dev,dtype=torch.bfloat16)*.01;w2=torch.randn(32,2048,768,device=dev,dtype=torch.bfloat16)*.01
d=Path('data');rows=[]
for m in [128,256]:
 x=torch.randn(m,2048,device=dev,dtype=torch.bfloat16);ids=torch.zeros((m,8),device=dev,dtype=torch.int32);w=torch.full((m,8),.125,device=dev)
 em=torch.full((128,),-1,device=dev,dtype=torch.int32);em[32*rank:32*rank+32]=torch.arange(32,device=dev,dtype=torch.int32)
 def call():return fused_experts(x,w1,w2,w,ids,global_num_experts=128,expert_map=em)
 call();torch.cuda.synchronize();g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g):y=call()
 for split in ('fit','dev'):
  ar=np.load(d/f'route-routes01-{split}.npz',allow_pickle=False)
  allids=np.concatenate([ar[k] for k in sorted(ar.files,key=int)])
  rng=np.random.default_rng((145 if split=='fit' else 825)+m)
  for i in range(36 if split=='fit' else 20):
   l=i%8;j=int(rng.integers(0,len(allids)-m));arr=allids[j:j+m,l].astype('int32')
   perm=(np.arange(128) if i%3==0 else rng.permutation(128)).reshape(4,32);own=perm[rank];emap=np.full(128,-1,dtype=np.int32);emap[own]=np.arange(32)
   em.copy_(torch.from_numpy(emap));ids.copy_(torch.from_numpy(arr.copy()));g.replay();torch.cuda.synchronize();samples=[]
   for z in range(7):
    a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record()
    for k in range(4):g.replay()
    b.record();b.synchronize();samples.append(a.elapsed_time(b)*1000/4)
   counts=np.bincount(arr.ravel(),minlength=128)[own]
   rows.append(dict(split=split,rank=rank,m=m,layer=l,off=j,counts=counts.tolist(),us=st.median(samples),sample_us=samples))
  p=d/f'expert-cost-rank{rank}.json';tmp=p.with_suffix('.part');tmp.write_text(json.dumps(rows));tmp.replace(p)
 g.reset()

