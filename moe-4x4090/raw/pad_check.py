"""Four real ranks, two concurrent DP pairs, exact bits vs original ragged gather."""
import json,os
from pathlib import Path
import torch,torch.distributed as d
from vllm.distributed.device_communicators import packed_dispatch as p
from vllm.distributed.device_communicators import packed_pad as pad
r=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(r);d.init_process_group('nccl',device_id=torch.device('cuda',r))
groups=[d.new_group(pair) for pair in [[0,2],[1,3]]];group=groups[r%2];idx=r//2;results=[]
class Comm:
 def all_gatherv(self,x,dim,sizes):
  n=max(sizes);a=torch.zeros((n,*x.shape[1:]),device=x.device,dtype=x.dtype);a[:x.shape[0]].copy_(x)
  out=[torch.empty_like(a),torch.empty_like(a)];d.all_gather(out,a,group=group)
  return torch.cat([t[:sz] for t,sz in zip(out,sizes)],dim=0)
comm=Comm()
for sizes in [[1,1],[1,4],[4,1],[15,17],[32,32],[0,3],[5,0]]:
 n=sizes[idx];torch.manual_seed(42+r+n)
 x=torch.randn(n,2048,device='cuda').bfloat16()
 w=torch.randint(-(1<<31),(1<<31)-1,(n,8),device='cuda',dtype=torch.int32).view(torch.float32)
 i=torch.randint(0,128,(n,8),device='cuda',dtype=torch.int32)
 eligible=p.eligible(x,w,i,None,sizes,512);assert eligible==bool(min(sizes))
 if eligible:
  base=[comm.all_gatherv(a,0,sizes) for a in (x,w,i)];out=pad.dispatch(comm,sizes,x,w,i)
  assert all(torch.equal(left.view(torch.uint8),right.view(torch.uint8)) for left,right in zip(base,out))
 results.append(dict(sizes=sizes,eligible=eligible,validated=eligible))
Path(f'data/pad-rank{r}.json').write_text(json.dumps(results))
d.barrier();d.destroy_process_group()

