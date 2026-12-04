import os,random,json,statistics as st,torch
from pathlib import Path
from vllm import _custom_ops
import sparse_swiglu
r=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(r);dev=torch.device('cuda',r)
p=Path(f'data/sparse-activation-rank{r}.json');recs=[]
for seed in [302,939]:
 for m in [1,4,16,64,128,256,512,1024]:
  torch.manual_seed(seed+r);ids=torch.randint(0,128,(m,8),device=dev,dtype=torch.int32);emap=torch.full((128,),-1,device=dev,dtype=torch.int32);emap[r*32:(r+1)*32]=torch.arange(32,dtype=torch.int32,device=dev)
  active=emap[ids.long()].reshape(-1)>=0
  x=(torch.randn((8*m,1536),device=dev)*3).bfloat16();ref=torch.empty((8*m,768),dtype=x.dtype,device=dev);y=torch.full_like(ref,31.5)
  torch.ops._C.silu_and_mul(ref,x);sparse_swiglu.apply(x,y,ids,emap)
  diff=(ref[active].float()-y[active].float()).abs();exact=torch.equal(ref[active],y[active]);assert bool((y[~active]==31.5).all())
  pair={}
  names=['native','sparse','native2'];random.Random(seed+m+r).shuffle(names)
  for name in names:
   def call():
    if name=='sparse':sparse_swiglu.apply(x,y,ids,emap)
    else:torch.ops._C.silu_and_mul(ref,x)
   for _ in range(3):call()
   torch.cuda.synchronize();graph=torch.cuda.CUDAGraph()
   with torch.cuda.graph(graph):call()
   for _ in range(3):graph.replay()
   samples=[]
   for _ in range(9):
    u=torch.cuda.Event(enable_timing=True);v=torch.cuda.Event(enable_timing=True);u.record()
    for j in range(10):graph.replay()
    v.record();v.synchronize();samples.append(u.elapsed_time(v)*1000/10)
   pair[name]=samples;graph.reset();del graph
  recs.append(dict(seed=seed,m=m,active=int(active.sum()),matches=exact,maxerr=float(diff.max()) if diff.numel() else 0,wrong=int((diff!=0).sum()),inactive_untouched=True,us={k:st.median(v) for k,v in pair.items()},samples_us=pair))
  t=p.with_suffix('.part');t.write_text(json.dumps(recs));t.replace(p)
print(r,'cases',len(recs),'nonexact',sum(not z['matches'] for z in recs),flush=True)

