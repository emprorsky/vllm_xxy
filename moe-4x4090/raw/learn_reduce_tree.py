"""Identify numerical addition order of the actual NCCL return on this four-GPU host."""
import os,json,itertools,torch,torch.distributed as d
from pathlib import Path
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
r=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(r);dev=torch.device('cuda',r);d.init_process_group('gloo');nc=PyNcclCommunicator(d.group.WORLD,dev)
shapes=[(1,1),(1,2),(2,2),(2,4),(4,4),(4,8),(8,8),(16,16),(8,32),(16,64),(32,32),(32,128),(64,64),(64,128),(128,128),(64,256),(128,256),(256,256),(256,512),(512,512)]
def trees(nodes):
 if len(nodes)==1:return [nodes[0]]
 out=[]
 for i in range(1,len(nodes)):
  for left in itertools.combinations(nodes,i):
   if nodes[0] not in left:continue
   right=[n for n in nodes if n not in left]
   for a in trees(list(left)):
    for b in trees(right):out.append((a,b))
 return out
plans=trees(list(range(4)))
def add(order,xs):
 if isinstance(order,int):return xs[order]
 return (add(order[0],xs).float()+add(order[1],xs).float()).bfloat16()
rec=[]
for rnd in range(2):
 for a,b in shapes:
  sizes=[a,a,b,b] if rnd==0 else [b,b,a,a];n=sum(sizes);start=sum(sizes[:r]);m=sizes[r]
  parts=[]
  for g in range(4):
   gen=torch.Generator(device=dev).manual_seed(3431+g+91*rnd+a+b)
   parts.append(torch.randn((n,2048),device=dev,generator=gen).bfloat16())
  y=torch.empty((m,2048),device=dev,dtype=torch.bfloat16)
  if a==b:nc.reduce_scatter(y,parts[r])
  else:nc.reduce_scatterv(y,parts[r],sizes)
  xs=[v.narrow(0,start,m) for v in parts];scores={str(t):int((y==add(t,xs)).sum()) for t in plans}
  scores['fp32']=int((y==sum(x.float() for x in xs).bfloat16()).sum());full=y.numel()
  rec.append(dict(a=a,b=b,sizes=sizes,rank=r,repeat=rnd,elements=full,scores=scores,perfect=[k for k,v in scores.items() if v==full],best=max(scores.values())/full))
  f=Path(f'data/nccl-tree-rank{r}.json');t=f.with_suffix('.new');t.write_text(json.dumps(rec));t.replace(f)
print(r,[(z['a'],z['b'],z['perfect']) for z in rec[:4]],flush=True);torch.cuda.synchronize();d.barrier();nc.destroy();d.destroy_process_group()

