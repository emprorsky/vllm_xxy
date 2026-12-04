import json,os,sys,time,statistics as st
from pathlib import Path
import torch,torch.distributed as dist
from mini_ep.model.deduplicated_moe import ep_forward
r=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(r);dev=torch.device('cuda',r);dist.init_process_group('nccl',device_id=dev)
torch.manual_seed(531+r);h=2048;f=768;local=32
w13=(torch.randn(local,2*f,h,device=dev)*.02).bfloat16();w2=(torch.randn(local,h,f,device=dev)*.02).bfloat16()
rows=[];p=Path(f'data/course-source-cap-r{r}.json')
for ai,(a,b) in enumerate([(4,4),(1,32),(8,32),(16,128),(1,256),(64,192),(128,128),(0,32),(7,13),(21,85),(193,65),(250,7)]):
 sizes=[a,a,b,b];n=sizes[r]
 for skew in [0,4]:
  g=torch.Generator(device=dev).manual_seed(327+ai+r);x=torch.randn(n,h,device=dev,generator=g).bfloat16()
  logits=torch.randn(n,128,device=dev,generator=g);logits[:,:16]+=skew
  w,ids=torch.topk(logits.softmax(-1),8);w=(w/w.sum(-1,keepdim=True)).float().contiguous();ids=ids.int().contiguous()
  def op(mode):
   return ep_forward(x,ids,w,w13,w2,dist.group.WORLD,validate=False,fixed_capacity=None if mode=='variable' else max(sizes),source_capacities=sizes if mode=='source' else None)
  base=op('fixed')[0].clone();modes=['fixed','source','variable']
  if ai%2:modes.reverse()
  for mode in modes:
   y,meta=op(mode);wrong=int((y!=base).sum());err=float((y.float()-base.float()).abs().max()) if n else 0.
   for j in range(3):op(mode)
   samples=[]
   for j in range(9):
    dist.barrier();torch.cuda.synchronize();t=torch.cuda.Event(enable_timing=True);u=torch.cuda.Event(enable_timing=True);t.record()
    for k in range(2):op(mode)
    u.record();u.synchronize();q=torch.tensor([t.elapsed_time(u)/2],device=dev);dist.all_reduce(q,op=dist.ReduceOp.MAX);samples.append(q.item())
   rows.append(dict(a=a,b=b,skew=skew,mode=mode,elements=y.numel(),wrong=wrong,absmax=err,send_rows=meta['send_rows'],recv_rows=meta['recv_rows'],median_ms=st.median(samples),samples=samples))
  tmp=p.with_suffix('.part');tmp.write_text(json.dumps(rows));tmp.replace(p)
dist.barrier();dist.destroy_process_group()

