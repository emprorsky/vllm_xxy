import os,torch,json,torch.distributed as d
from pathlib import Path
from vllm.distributed.device_communicators import ep4_return as ep
r=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(r);d.init_process_group('nccl',device_id=torch.device('cuda',r))
class Comm:
 rank_in_group=r
 def reduce_scatterv_into_output(self,x,y,dim,sizes):d.reduce_scatter_tensor(y,x);return y
 def reduce_scatterv(self,x,dim,sizes):return self.reduce_scatterv_into_output(x,torch.empty((sizes[r],x.shape[1]),device=x.device,dtype=x.dtype),dim,sizes)
g=Comm();results=[]
for sz in [[1,1,3,3],[5,5,1,1],[3,4,5,7],[32,32,32,32],[0,0,4,4],[128,128,127,127]]:
 for kind in ['exact','random']:
  torch.manual_seed(572+r);shape=(sum(sz),2048);x=(torch.randint(-10,10,shape,device='cuda').bfloat16() if kind=='exact' else torch.randn(shape,device='cuda').bfloat16())
  ok=ep.eligible(x,sz,1024);assert ok==(min(sz)>0 and min(sz)!=max(sz))
  err=None
  if ok:
   # Canonical FP32 sum as a separate oracle. Integral BF16 inputs are exactly representable.
   ref=x.float();d.all_reduce(ref);ref=ref[sum(sz[:r]):sum(sz[:r+1])]
   out=torch.empty_like(ref,dtype=x.dtype);ep.combine(g,x,out,sz);err=(out.float()-ref).abs().max().item()
   if kind=='exact':assert err==0
   else:assert torch.allclose(out.float(),ref,rtol=.025,atol=.04)
  results.append(dict(sizes=sz,kind=kind,fast=ok,maxabs=err))
Path(f'data/rs4-rank{r}.json').write_text(json.dumps(results));d.barrier();d.destroy_process_group()

