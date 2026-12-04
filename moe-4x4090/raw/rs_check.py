import os,json,torch,torch.distributed as d
from pathlib import Path
from vllm.distributed.device_communicators import padded_reduce as impl
r=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(r);d.init_process_group('nccl',device_id=torch.device('cuda',r));g=[d.new_group(z) for z in [[0,2],[1,3]]][r%2]
class Comm:
 rank_in_group=r//2
 def reduce_scatterv(self,x,dim,sizes):
  y=torch.empty((sizes[self.rank_in_group],x.shape[1]),dtype=x.dtype,device=x.device);d.reduce_scatter_tensor(y,x,group=g);return y
c=Comm();rows=[]
for n0,n1 in [(1,1),(1,2),(2,1),(4,32),(128,127),(511,1),(0,4)]:
 torch.manual_seed(42+r+n0);x=torch.randn((n0+n1,2048),device='cuda',dtype=torch.bfloat16);sizes=[n0,n1]
 allowed=impl.eligible(x,sizes,512);assert allowed==(min(sizes)>0 and n0!=n1 and n0+n1<=512)
 if allowed:
  ref=x.clone();d.all_reduce(ref,group=g);ref=ref[:n0] if r//2==0 else ref[n0:]
  y=impl.combine(c,x,sizes);assert torch.equal(ref,y)
 rows.append(dict(sizes=sizes,fast=allowed))
Path(f'data/rs-rank{r}.json').write_text(json.dumps(rows));d.barrier();d.destroy_process_group()

