import os,json,time,sys
from pathlib import Path
import torch
from mini_ep.kernels.grouped_gemm.triton_impl import _tile_config,build_device_plan,grouped_expert_mlp
tag=sys.argv[1];r=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(r);dev=torch.device('cuda',r);torch.manual_seed(381+r)
h=2048;f=768;ne=4;w1=torch.randn(ne,2*f,h,device=dev,dtype=torch.bfloat16)*.015625;w2=torch.randn(ne,h,f,device=dev,dtype=torch.bfloat16)*.015625
out=[];p=Path(f'data/course-boundary-{tag}-r{r}.json')
for n in [16383,16384,16385,18432]:
 gen=torch.Generator(device=dev).manual_seed(602+n+r);x=torch.randn((n,h),device=dev,dtype=torch.bfloat16,generator=gen)
 ids=(torch.arange(n,device=dev,dtype=torch.int64)*ne//n).int();order=torch.arange(n,device=dev,dtype=torch.int64)
 bm=_tile_config(x.dtype,n)[0];plan=build_device_plan(ids,order,ne,bm)
 val=dict(n=n,bm=bm,config_fused=_tile_config(x.dtype,n,fused_swiglu=True),config_down=_tile_config(x.dtype,n))
 try:
  y=grouped_expert_mlp(x,w1,w2,plan,fuse_swiglu=True);ref=grouped_expert_mlp(x,w1,w2,plan,fuse_swiglu=False)
  torch.cuda.synchronize();ix=[0,41,n//2,n-1];errs=[]
  for i in ix:
   e=int(ids[i]);z=x[i].float()@w1[e].float().T;g,u=z.chunk(2);z2=torch.nn.functional.silu(g.bfloat16().float())*u.bfloat16().float();yp=z2.bfloat16().float()@w2[e].float().T;errs.append(float((yp-y[i].float()).norm()/(yp.norm()+1e-12)))
  val.update(run=True,finite=bool(torch.isfinite(y).all()),max_difference=float((y-ref).abs().max()),bit_exact=torch.equal(y,ref),fp32_rows_max_rel=max(errs))
 except Exception as exc:val.update(run=False,error_type=type(exc).__name__,error=str(exc)[:550])
 out.append(val);q=p.with_suffix('.new');q.write_text(json.dumps(out));q.replace(p)
print(tag,r,[(x['n'],x['run'],x.get('bit_exact'),x.get('error_type')) for x in out])

