import os,json,statistics as st,torch,random
import numpy as np
from pathlib import Path
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
import local_align
r=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(r);dev=torch.device('cuda',r);d=Path('data');ar=np.load(d/'route-routes01-fit.npz')
src=np.concatenate([ar[k][:,(r+1)%8,:] for k in ar.files]);torch.manual_seed(749+r)
def canonical(z,bm,n):
 rows,ex,npost=z;tot=int(npost.item());a=rows[:tot].cpu().tolist();e=ex[:tot//bm].cpu().tolist();pairs=[]
 for b,expert in enumerate(e):
  if expert>=0:pairs.extend((expert,t) for t in a[b*bm:(b+1)*bm] if 0<=t<n)
 return sorted(pairs)
f=d/f'local-align-rank{r}.json';stats=[]
for m in [1,2,4,8,16,32,64,128,256]:
 for kind in ['fit','hot','empty']:
  ids=(torch.as_tensor(src[13*m:14*m].astype('int32'),device=dev) if kind=='fit' else torch.randint((0 if kind=='hot' else 32*((r+1)%4)),(8 if kind=='hot' else 32*((r+1)%4)+8),(m,8),device=dev,dtype=torch.int32))
  em=torch.full((128,),-1,device=dev,dtype=torch.int32);em[32*r:32*(r+1)]=torch.randperm(32,device=dev,dtype=torch.int32)
  for bm in [16,32,64]:
   def a():return moe_align_block_size(ids,bm,128,em,ignore_invalid_experts=True)
   def b():return local_align.assign(ids,em,bm)
   v=a();w=b();ca=canonical(v,bm,ids.numel());cb=canonical(w,bm,ids.numel());mp=em.cpu().tolist()
   ref=sorted((mp[x],slot) for slot,x in enumerate(ids.flatten().cpu().tolist()) if mp[x]>=0)
   assert ca==cb==ref,(m,kind,bm,len(ca),len(cb),len(ref))
   scores={};methods=['native','local','native2'];random.Random(m+bm+r).shuffle(methods)
   for name in methods:
    fn=b if name=='local' else a
    for _ in range(3):fn()
    torch.cuda.synchronize();g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):out=fn()
    for _ in range(3):g.replay()
    samples=[]
    for _ in range(7):
     s=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);s.record()
     for j in range(8):g.replay()
     end.record();end.synchronize();samples.append(s.elapsed_time(end)*1000/8)
    g.reset();del g,out;scores[name]=samples
   stats.append(dict(m=m,distribution=kind,bm=bm,exact=True,branches=len(ref),us={k:st.median(v) for k,v in scores.items()},samples=scores))
  tmp=f.with_suffix('.new');tmp.write_text(json.dumps(stats));tmp.replace(f)
print(r,len(stats),'pass',flush=True)

