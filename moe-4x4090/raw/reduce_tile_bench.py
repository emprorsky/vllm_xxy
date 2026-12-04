"""Fit and validate tile selection for exact four-owner reduction on SM89."""
import os,json,time,statistics as st
from pathlib import Path
import torch,torch.distributed as dist
from vllm.triton_utils import triton
from replicate_tree import reduce_parts
r=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(r);dist.init_process_group('nccl')
t=json.loads(Path('data/nccl-trees.json').read_text());code=next(v['code'] for k,v in t.items() if k.startswith(str(r)+','))
g=torch.Generator(device='cuda').manual_seed(901+r);h=2048
opts=[(128,2),(256,4),(512,4),(1024,8),(2048,8)];base=(256,4)
rows=[];p=Path(f'data/reduce-tile-r{r}.json')
for m in (1,2,4,8,16,32,64,128,256,512,3,7,14,26,50,97,190,390):
 x=torch.randn((m,8,h),device='cuda',dtype=torch.bfloat16,generator=g);ids=torch.randint(0,128,(m,8),dtype=torch.int32,device='cuda',generator=g)
 ref=torch.empty((m,h),device='cuda',dtype=x.dtype);y=torch.empty_like(ref)
 def fn(b,w,o):
  reduce_parts[(m,triton.cdiv(h,b))](x,ids,o,h,code,b,num_warps=w)
 fn(*base,ref)
 for pos,(b,w) in enumerate(opts):
  fn(b,w,y);torch.cuda.synchronize();ex=torch.equal(y,ref);assert ex
  # Capture a small fixed graph to exclude Python launch overhead.
  gr=torch.cuda.CUDAGraph()
  with torch.cuda.graph(gr):
   for _ in range(12):fn(b,w,y)
  gr.replay();torch.cuda.synchronize();samples=[]
  for _ in range(11):
   a=torch.cuda.Event(enable_timing=True);z=torch.cuda.Event(enable_timing=True);a.record()
   for j in range(4):gr.replay()
   z.record();z.synchronize();samples.append(a.elapsed_time(z)*1000/48)
  gr.reset();rows.append(dict(m=m,b=b,w=w,code=code,bit_exact=ex,median_us=st.median(samples),samples_us=samples))
 p.with_suffix('.tmp').write_text(json.dumps(rows));p.with_suffix('.tmp').replace(p)
dist.barrier();dist.destroy_process_group()

