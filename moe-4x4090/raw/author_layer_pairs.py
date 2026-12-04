"""Five independently seeded paired repeats for RouteEP's per-source capacities."""
import os,json,statistics as st,torch,torch.distributed as dist
from pathlib import Path
from mini_ep.model.deduplicated_moe import ep_forward
r=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(r);dev=torch.device('cuda',r);dist.init_process_group('nccl',device_id=dev)
h=2048;f=768;rows=[];p=Path(f'data/source-cap-paired-r{r}.json')
for block in range(5):
 torch.manual_seed(2467+block*11+r)
 w1=(torch.randn(32,2*f,h,device=dev)*.02).bfloat16();w2=(torch.randn(32,h,f,device=dev)*.02).bfloat16()
 for a,b in [(1,256),(64,192),(128,128),(0,32)]:
  sizes=[a,a,b,b];n=sizes[r]
  for skew in [0,4]:
   gen=torch.Generator(device=dev).manual_seed(7333+block*100+r*9+a+b)
   x=torch.randn(n,h,device=dev,generator=gen).bfloat16();scores=torch.randn(n,128,generator=gen,device=dev);scores[:,:16]+=skew
   wt,ids=torch.topk(scores.softmax(-1),8);wt=(wt/wt.sum(-1,keepdim=True)).contiguous();ids=ids.int().contiguous()
   def run(mode):return ep_forward(x,ids,wt,w1,w2,dist.group.WORLD,validate=False,fixed_capacity=max(sizes),source_capacities=sizes if mode=='source' else None)[0]
   ref=run('fixed');got=run('source');wrong=int((ref!=got).sum());stats={};base_order=['source','fixed'] if (block+a+skew)%2 else ['fixed','source']
   # Alternate order on every sample and record slowest rank for each arm.
   for mode in base_order:
    for q in range(4):run(mode)
   for j in range(13):
    for mode in (base_order if j%2==0 else base_order[::-1]):
     dist.barrier();torch.cuda.synchronize();t=torch.cuda.Event(enable_timing=True);e=torch.cuda.Event(enable_timing=True);t.record()
     for k in range(3):run(mode)
     e.record();e.synchronize();ms=torch.tensor([t.elapsed_time(e)/3],device=dev);dist.all_reduce(ms,op=dist.ReduceOp.MAX)
     stats.setdefault(mode,[]).append(float(ms.item()))
   rows.append(dict(block=block,a=a,b=b,skew=skew,wrong=wrong,elements=got.numel(),fixed=stats['fixed'],source=stats['source'],old_ms=st.median(stats['fixed']),new_ms=st.median(stats['source'])))
  tmp=p.with_suffix('.part');tmp.write_text(json.dumps(rows));tmp.replace(p)
dist.barrier();dist.destroy_process_group()

