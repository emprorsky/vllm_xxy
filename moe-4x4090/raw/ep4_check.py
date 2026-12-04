import os,torch,json,torch.distributed as d
from pathlib import Path
from vllm.distributed.device_communicators import ep4_packet as ep
r=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(r);d.init_process_group('nccl',device_id=torch.device('cuda',r))
class Comm:
 def all_gatherv(self,x,dim,sizes):
  n=max(sizes);t=torch.zeros((n,*x.shape[1:]),dtype=x.dtype,device=x.device);t[:x.shape[0]].copy_(x)
  y=torch.empty((4*n,*x.shape[1:]),dtype=x.dtype,device=x.device);d.all_gather_into_tensor(y,t);return torch.cat([a[:s] for a,s in zip(y.chunk(4),sizes)])
g=Comm();checks=[]
for sz in [[1,1,1,1],[1,1,4,4],[17,17,1,1],[1,3,5,7],[0,0,4,4],[128]*4]:
 n=sz[r];torch.manual_seed(865+r+n);x=torch.randn(n,2048,device='cuda',dtype=torch.bfloat16);w=torch.randint(-(1<<31),(1<<31)-1,(n,8),device='cuda',dtype=torch.int32).view(torch.float32);i=torch.randint(0,128,(n,8),device='cuda',dtype=torch.int32)
 ok=ep.eligible(x,w,i,None,sz,1024);assert ok==bool(min(sz))
 if ok:
  ref=[g.all_gatherv(a,0,sz) for a in (x,w,i)]
  for mode in ['variable','pad']:
   out=ep.dispatch(g,sz,x,w,i,mode);assert all(torch.equal(a.view(torch.uint8),b.view(torch.uint8)) for a,b in zip(ref,out))
 checks.append(dict(sizes=sz,fast=ok))
Path(f'data/ep4-bits-rank{r}.json').write_text(json.dumps(checks));d.barrier();d.destroy_process_group()

