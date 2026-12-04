"""Measure same-size NCCL collectives in TP and DP rank pairs on this node."""
import torch,torch.distributed as dist,json,os,statistics
from pathlib import Path
r=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(r);dist.init_process_group('nccl',device_id=torch.device('cuda',r))
pairs=[([0,1],[2,3]),([0,2],[1,3])];out=[]
for name,pairset in zip(['tp_PXB','dp_SYS'],pairs):
 gs=[dist.new_group(z) for z in pairset];ix=next(i for i,z in enumerate(pairset) if r in z);group=gs[ix]
 for m in [1,4,16,64,256,1024]:
  x=torch.full((m,2048),r+1,dtype=torch.bfloat16,device='cuda');ag=torch.empty((2*m,2048),dtype=x.dtype,device=x.device);rs=torch.empty_like(x)
  for op in ['gather','scatter']:
   def run():
    if op=='gather':dist.all_gather_into_tensor(ag,x,group=group)
    else:dist.reduce_scatter_tensor(rs,ag,group=group)
   for _ in range(8):run()
   if op=='gather':assert all(torch.all(block==k+1) for block,k in zip(ag.chunk(2),pairset[ix]))
   else:assert torch.all(rs==(r+1)*2)
   torch.cuda.synchronize();samples=[]
   for _ in range(21):
    dist.barrier();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
    for j in range(12):run()
    end.record();end.synchronize();samples.append(start.elapsed_time(end)*1000/12)
   out.append(dict(route=name,pair=pairset[ix],op=op,m=m,bytes_per_source=m*2048*2,us=samples))
Path(f'data/link-nccl-rank{r}.json').write_text(json.dumps(out));dist.barrier();dist.destroy_process_group()

