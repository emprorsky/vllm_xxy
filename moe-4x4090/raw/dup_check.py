import os,torch,json
from pathlib import Path
from replicate_tree import reduce_parts,select
from dup_sum_probe_impl import reduce_two_owners
from vllm.triton_utils import triton
r=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(r);g=torch.Generator(device='cuda').manual_seed(622+r);rows=[]
for m in [1,2,3,4,7,12,27,56,127,128,257,511]:
 for other in [1,13,256]:
  h=2048;half=(m+1)//2;s=(half,other) if r<2 else (other,half);p=r//2*2;c0=select(p,*s);c1=select(p+1,*s)
  x=torch.randn(m,8,h,device='cuda',generator=g).bfloat16();ids=torch.randint(0,128,(m,8),device='cuda',generator=g,dtype=torch.int32);ref=torch.empty(m,h,device='cuda',dtype=x.dtype);b=torch.empty_like(ref)
  reduce_parts[(half,8)](x[:half],ids[:half],ref[:half],h,c0,256,num_warps=4)
  if half<m:reduce_parts[(m-half,8)](x[half:],ids[half:],ref[half:],h,c1,256,num_warps=4)
  reduce_two_owners[(m,8)](x,ids,b,h,c0,c1,half,256,num_warps=4);wrong=int((b!=ref).sum());assert wrong==0
  rows.append(dict(m=m,other=other,elements=b.numel(),wrong=wrong))
Path(f'data/duplicate-input-kernel-r{r}.json').write_text(json.dumps(rows))

