import os,json,torch,torch.distributed as d
from pathlib import Path
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.device_communicators import stride_packet
r=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(r);dev=torch.device('cuda',r);d.init_process_group('gloo');nc=PyNcclCommunicator(d.group.WORLD,dev)
class G:
 def all_gatherv(self,t,dim,sizes):
  y=torch.empty((sum(sizes),*t.shape[1:]),device=t.device,dtype=t.dtype)
  if min(sizes)==max(sizes):nc.all_gather(y,t)
  else:nc.all_gatherv(y,t,sizes)
  return y
g=G();rows=[]
for s in [[1]*4,[1,1,4,4],[17,17,2,2],[32]*4,[127,127,128,128],[256,256,16,16]]:
 for seed in [312,546]:
  torch.manual_seed(seed+r);n=s[r];x=torch.randn((n,2048),device=dev,dtype=torch.bfloat16)
  w=torch.randint(-2147483648,2147483647,(n,8),device=dev,dtype=torch.int32).view(torch.float32)
  ids=torch.randint(0,128,(n,8),device=dev,dtype=torch.int32);z=stride_packet.dispatch(g,s,x,w,ids)
  ref=[g.all_gatherv(t,0,s) for t in [x,w,ids]]
  assert z[0].stride()==(2080,1) and z[1].is_contiguous() and z[2].is_contiguous()
  assert all(torch.equal(a.contiguous().view(torch.uint8),b.view(torch.uint8)) for a,b in zip(z,ref))
  weight=torch.randn(128,2048,device=dev,dtype=torch.bfloat16)
  proj=z[0]@weight.T;refproj=ref[0]@weight.T;assert torch.equal(proj,refproj)
  rows.append(dict(sizes=s,seed=seed,bit_exact=True,projection_max_abs=float((proj-refproj).abs().max()),stride=list(z[0].stride()),avoided_copy_bytes=2*sum(s)*2048))
Path(f'data/pitched-rank{r}.json').write_text(json.dumps(rows));torch.cuda.synchronize();d.barrier();nc.destroy();d.destroy_process_group()

