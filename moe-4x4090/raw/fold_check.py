import os,torch,json,torch.distributed as d
from pathlib import Path
from vllm.model_executor.layers.fused_moe.prepare_finalize import folded_return as impl
r=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(r);d.init_process_group('nccl',device_id=torch.device('cuda',r))
dp=[d.new_group(g) for g in [[0,2],[1,3]]][r%2];tp=[d.new_group(g) for g in [[0,1],[2,3]]][r//2]
class Comm:
 def all_gather(self,x,dim):
  y=torch.empty((x.shape[0]*4,x.shape[1]),device=x.device,dtype=x.dtype);d.all_gather_into_tensor(y,x);return y
 def all_reduce(self,x):
  y=x.clone();d.all_reduce(y);return y
comm=Comm();rows=[]
for n0,n1 in [(1,1),(1,5),(5,1),(7,9),(16,16),(64,64),(128,3)]:
 sizes=[n0,n1];torch.manual_seed(990+r+n0);x=torch.randn((n0+n1,2048),device='cuda').bfloat16()
 y=x.clone();d.all_reduce(y,group=dp);y=(y[:n0] if r//2==0 else y[n0:]).contiguous();d.all_reduce(y,group=tp)
 out=torch.empty_like(y);impl.write(comm,x,out,sizes,r//2,'gather');assert torch.equal(out,y),(r,sizes,(out-y).abs().max())
 alt=torch.empty_like(y);impl.write(comm,x,alt,sizes,r//2,'allreduce')
 rows.append(dict(sizes=sizes,paired_rounding_exact=True,flat_allreduce_max_delta=float((alt.float()-y.float()).abs().max())))
Path(f'data/fold-rank{r}.json').write_text(json.dumps(rows));d.barrier();d.destroy_process_group()

