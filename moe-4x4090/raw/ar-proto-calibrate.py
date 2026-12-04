"""Replay EP4 dispatch/return plus a TP-pair AllGather on observed sizes using NCCL."""
import os,json,random,torch,statistics as st,torch.distributed as d
from pathlib import Path
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
r=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(r);dev=torch.device('cuda',r);d.init_process_group('gloo')
groups=[d.new_group(x,backend='gloo') for x in [[0,1],[2,3]]];nc=PyNcclCommunicator(d.group.WORLD,dev);tp=PyNcclCommunicator(groups[r//2],dev)
label=os.environ['EP_PROTO_TAG'];records=[];f=Path(f'data/protocol-{label}-rank{r}.json')
shapes=[(1,1),(1,2),(2,4),(4,4),(2,8),(4,16),(8,32),(8,64),(32,32),(32,96),(64,128),(64,256),(128,256),(256,256)]
for repeat in range(2):
 a_shapes=shapes.copy();random.Random(146+repeat).shuffle(a_shapes)
 for a,b in a_shapes:
  s=[a,a,b,b] if repeat==0 else [b,b,a,a];m=s[r];n=sum(s)
  torch.manual_seed(991+r+repeat);x=torch.randn((m,2048),device=dev,dtype=torch.bfloat16);w=torch.rand((m,8),device=dev);ids=torch.randint(0,128,(m,8),device=dev,dtype=torch.int32)
  fake=torch.randint(-8,9,(n,2048),device=dev,dtype=torch.int16).bfloat16()
  full=nc.all_reduce(fake.float());expected=full.narrow(0,sum(s[:2*(r//2)]),2*m)
  sources=[x,w,ids];gath=[torch.empty((n,*z.shape[1:]),device=dev,dtype=z.dtype) for z in sources];ret=torch.empty_like(x);recons=torch.empty((2*m,2048),device=dev,dtype=x.dtype)
  def call():
   nc.group_start()
   for src,dst in zip(sources,gath):
    if min(s)==max(s):nc.all_gather(dst,src)
    else:nc.all_gatherv(dst,src,s)
   nc.group_end()
   if min(s)==max(s):nc.reduce_scatter(ret,fake)
   else:nc.reduce_scatterv(ret,fake,s)
   tp.all_gather(recons,ret)
  for _ in range(3):call()
  assert torch.equal(recons.float(),expected);torch.cuda.synchronize();d.barrier()
  graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph):call()
  for _ in range(3):graph.replay()
  torch.cuda.synchronize();samples=[]
  for _ in range(9):
   d.barrier();s1=torch.cuda.Event(enable_timing=True);s2=torch.cuda.Event(enable_timing=True);s1.record()
   for j in range(6):graph.replay()
   s2.record();s2.synchronize();samples.append(s1.elapsed_time(s2)*1000/6)
  assert torch.equal(recons.float(),expected);graph.reset();del graph;d.barrier()
  records.append(dict(a=a,b=b,repeat=repeat,s=s,samples_us=samples,pass_exact=True))
  part=f.with_suffix('.part');part.write_text(json.dumps(records));part.replace(f)
print(label,r,len(records),flush=True);d.barrier();tp.destroy();nc.destroy();d.destroy_process_group()

