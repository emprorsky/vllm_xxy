"""CUDAGraph envelope incl pack/unpack on production PyNccl collectives; save each rank."""
import os,json,random,time,statistics,torch
import torch.distributed as d
from pathlib import Path
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.device_communicators import ep4_packet
import meta_packet
r=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(r);device=torch.device('cuda',r);d.init_process_group('gloo')
nc=PyNcclCommunicator(d.group.WORLD,device);assert not nc.disabled
class Group:
 rank_in_group=r
 def all_gatherv(self,x,dim,sizes):
  def run(t):
   y=torch.empty((sum(sizes),*t.shape[1:]),dtype=t.dtype,device=t.device)
   if min(sizes)==max(sizes):nc.all_gather(y,t)
   else:nc.all_gatherv(y,t,sizes)
   return y
  if isinstance(x,list):
   nc.group_start();z=[run(t) for t in x];nc.group_end();return z
  return run(x)
g=Group();res=[];f=Path(f'data/comm-screen-rank{r}.json')
shapes=[(1,1),(1,2),(2,2),(2,4),(2,8),(4,4),(4,8),(8,8),(8,32),(16,16),(16,64),(32,32),(32,128),(64,64),(64,128),(128,128),(128,256),(256,256),(32,256),(128,512),(256,512),(512,512)]
bar=torch.ones((1,),dtype=torch.float32,device=device)
for rnd in [0,1]:
 seq=shapes.copy();random.Random(877+rnd).shuffle(seq)
 for a,b in seq:
  sizes=[a,a,b,b] if rnd==0 else [b,b,a,a];m=sizes[r]
  torch.manual_seed(400+r+rnd);x=torch.randn(m,2048,device=device,dtype=torch.bfloat16);w=torch.randn(m,8,device=device);i=torch.randint(0,128,(m,8),device=device,dtype=torch.int32)
  def native():return g.all_gatherv([x,w,i],0,sizes)
  oracle=native();modes=['native','native2','variable','pad','metadata'];random.Random(a*2003+b+rnd).shuffle(modes)
  for mode in modes:
   def call():
    if mode.startswith('native'):return native()
    if mode=='metadata':return meta_packet.dispatch(g,sizes,x,w,i)
    return ep4_packet.dispatch(g,sizes,x,w,i,mode)
   z=call();assert all(torch.equal(u.view(torch.uint8),v.view(torch.uint8)) for u,v in zip(z,oracle))
   for _ in range(3):call()
   torch.cuda.synchronize();d.barrier()
   graph=torch.cuda.CUDAGraph()
   with torch.cuda.graph(graph):out=call()
   for _ in range(3):graph.replay()
   torch.cuda.synchronize()
   sam=[]
   for _ in range(9):
    nc.all_reduce(bar, out_tensor=bar);start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
    for _ in range(6):graph.replay()
    end.record();end.synchronize();sam.append(start.elapsed_time(end)*1000/6)
   graph.reset();del graph,out;d.barrier()
   res.append(dict(a=a,b=b,sizes=sizes,mode=mode,repeat=rnd,rank=r,samples_us=sam))
  tmp=f.with_suffix('.part');tmp.write_text(json.dumps(res));tmp.replace(f)
 print(r,rnd,'complete',flush=True)
torch.cuda.synchronize();d.barrier();nc.destroy();d.destroy_process_group()

