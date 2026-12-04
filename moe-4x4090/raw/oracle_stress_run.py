"""Held-out shapes: compare local full replica sum directly with native distributed operators."""
import os,json,torch,torch.distributed as d
from pathlib import Path
from vllm import _custom_ops as ops
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
import replicate_tree
import random,sys
label=sys.argv[1]
r=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(r);dev=torch.device('cuda',r);d.init_process_group('gloo');nc=PyNcclCommunicator(d.group.WORLD,dev)
em=torch.full((128,),-1,device=dev,dtype=torch.int32);em[32*r:32*r+32]=torch.arange(32,device=dev,dtype=torch.int32)
rows=[];p=Path(f'data/replica-stress-{label}-rank{r}.json')
rng=random.Random(521017)
if label=='shapes':
 pairs=[(n,n) for n in (5,8,9,15,16,17,32,64,128,256,512,513,767,1023,1024)]
 pairs+=[(1,511),(511,1),(513,1),(1,513),(1023,2),(2,1023),(256,257),(257,256)]
 pairs+=[(rng.randint(1,666),rng.randint(1,666)) for i in range(22)]
else:
 pairs=[(1,1),(1,3),(3,1),(3,3),(7,13),(13,7),(31,33),(63,115),(140,96),(193,193),(257,257),(512,512)]
for a,b in pairs:
 s=[a,a,b,b];m=s[r];n=sum(s)
 for kind in ['uniform','hot','same-owner']:
  gen=torch.Generator(device=dev).manual_seed(841+a*7+b)
  ids=torch.randint(0,128,(n,8),device=dev,dtype=torch.int32,generator=gen)
  if kind=='hot':ids[:,1::2]%=32
  if kind=='same-owner':ids=ids%32+32*(torch.arange(n,device=dev,dtype=torch.int32)%4)[:,None]
  x=torch.randn(n,8,2048,device=dev,generator=gen).bfloat16();partial=torch.empty((n,2048),device=dev,dtype=x.dtype);ops.moe_sum(x,partial,ids,em)
  out=torch.empty((m,2048),device=dev,dtype=x.dtype)
  if a==b:nc.reduce_scatter(out,partial)
  else:nc.reduce_scatterv(out,partial,s)
  u=sum(s[:r]);ys=torch.empty_like(out);code=replicate_tree.select(r,a,b)
  replicate_tree.reduce_parts[(m,8)](x[u:u+m],ids[u:u+m],ys,2048,code,256,num_warps=4)
  rows.append(dict(a=a,b=b,distribution=kind,elements=out.numel(),wrong=int((out!=ys).sum()),maxerr=float((out.float()-ys.float()).abs().max()),code=code))
  t=p.with_suffix('.part');t.write_text(json.dumps(rows));t.replace(p)
print(r,len(rows),'bad',sum(z['wrong'] for z in rows),flush=True);torch.cuda.synchronize();d.barrier();nc.destroy();d.destroy_process_group()
print('observed transport agreement',sum(z['wrong']==0 for z in rows),'/',len(rows),flush=True)

