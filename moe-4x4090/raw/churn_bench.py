from pathlib import Path
import os,sys,time,json,hashlib,random
import torch
from vllm.triton_utils import triton,tl
mode,run=sys.argv[1:3];device=torch.device('cuda',0);torch.cuda.set_device(device)
if mode=='dynamic':
 from vllm.model_executor.layers.fused_moe.experts import fused_gate_up as variant
else:
 import fused_gate_up as variant
@triton.jit
def warm_runtime(X,B:tl.constexpr):
 x=tl.arange(0,B);tl.store(X+x,tl.load(X+x)+1.)
torch.manual_seed(873);temp=torch.zeros(256,device=device);warm_runtime[(1,)](temp,256);torch.cuda.synchronize()
w=torch.randn((32,1536,2048),device=device,dtype=torch.bfloat16)*.015625
sizes=list(range(65,128,4));random.Random(883).shuffle(sizes)
store={};bm=32;bk=64
for m in sizes:
 x=torch.randn(m,2048,device=device,dtype=torch.bfloat16);y=torch.zeros(m*8,768,device=device,dtype=x.dtype)
 ids=torch.randint(0,128,(m*8,),dtype=torch.int32,generator=torch.Generator().manual_seed(772+m));packed=[];owners=[]
 for e in range(32):
  slots=(ids==e).nonzero().flatten().tolist();blocks=(len(slots)+bm-1)//bm
  packed+=slots+[m*8]*(blocks*bm-len(slots));owners+=[e]*blocks
 ix=torch.tensor(packed,device=device,dtype=torch.int32);exp=torch.tensor(owners,device=device,dtype=torch.int32);length=torch.tensor([len(packed)],device=device,dtype=torch.int32)
 store[m]=(x,y,ix,exp,length)
rows=[]
for rep in [0,1,2]:
 for m in sizes:
  x,y,ix,exp,n=store[m];torch.cuda.synchronize();u=time.perf_counter()
  variant.apply(x,w,y,ix,exp,n,{'BLOCK_SIZE_M':bm,'BLOCK_SIZE_K':bk},16);torch.cuda.synchronize()
  elapsed=time.perf_counter()-u
  rows.append(dict(m=m,rep=rep,ms=elapsed*1000,sha=hashlib.sha256(y.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()))
cache=Path(os.environ['TRITON_CACHE_DIR']);objects=list(cache.glob('*/*gate_up_swiglu*.cubin'))
Path(f'data/churn-{run}-{mode}.json').write_text(json.dumps(dict(rows=rows,compiled=len(objects),bytes=sum(p.stat().st_size for p in objects)),indent=2))

