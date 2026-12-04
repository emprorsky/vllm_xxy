import os,json,random,statistics as st
import numpy as np
import torch
from vllm.triton_utils import tl
from vllm.model_executor.layers.fused_moe.fused_moe import invoke_fused_moe_triton_kernel,get_default_config
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
import fused_gate_up
from pathlib import Path
r=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(r);dev=torch.device('cuda',r);torch.manual_seed(782+r)
d=Path('data');ar=np.load(d/'route-routes01-fit.npz');allid=np.concatenate([ar[k][:,r,:] for k in ar.files]);outf=d/f'fused-gate-rank{r}.json';recs=[]
w=(torch.randn(32,1536,2048,device=dev,dtype=torch.bfloat16)*.03125).contiguous()
em=torch.full((128,),-1,device=dev,dtype=torch.int32);em[32*r:32*(r+1)]=torch.arange(32,device=dev,dtype=torch.int32)
for m in [4,8,16,32,64,128,256,512]:
 for seed in [4,29]:
  ofs=seed+m;ids=torch.as_tensor(allid[ofs:ofs+m].astype('int32'),device=dev);valid=em[ids.long()].flatten()>=0
  x=torch.randn(m,2048,device=dev,dtype=torch.bfloat16);cfg=get_default_config(m,32,768,2048,8,None,None);bm=cfg['BLOCK_SIZE_M']
  sorted_ids,ex,total=moe_align_block_size(ids,bm,128,em,ignore_invalid_experts=True)
  tmp=torch.zeros((m,8,1536),device=dev,dtype=x.dtype);ref=torch.empty((m*8,768),device=dev,dtype=x.dtype);y=torch.full_like(ref,31.5)
  def base():
   invoke_fused_moe_triton_kernel(x,w,tmp,None,None,None,sorted_ids,ex,total,False,8,cfg,compute_type=tl.bfloat16,use_fp8_w8a8=False,use_int8_w8a8=False,use_int8_w8a16=False,use_int4_w4a16=False,per_channel_quant=False,block_shape=None)
   torch.ops._C.silu_and_mul(ref,tmp.view(-1,1536))
  base();modes=['native','native2',16,32,64];random.Random(m+seed+r).shuffle(modes)
  for k in modes:
   def call():
    if isinstance(k,str):base()
    else:fused_gate_up.apply(x,w,y,sorted_ids,ex,total,cfg,k)
   call();exact=True;err=0
   if not isinstance(k,str) and valid.any():
    err=float((ref[valid].float()-y[valid].float()).abs().max());exact=torch.equal(ref[valid],y[valid]);assert (y[~valid]==31.5).all()
   for _ in range(3):call()
   torch.cuda.synchronize();g=torch.cuda.CUDAGraph()
   with torch.cuda.graph(g):call()
   for _ in range(3):g.replay()
   sam=[]
   for _ in range(9):
    u=torch.cuda.Event(enable_timing=True);v=torch.cuda.Event(enable_timing=True);u.record()
    for j in range(5):g.replay()
    v.record();v.synchronize();sam.append(u.elapsed_time(v)*1000/5)
   g.reset();del g
   recs.append(dict(m=m,seed=seed,mode=k,bm=bm,bk=cfg['BLOCK_SIZE_K'],active=int(valid.sum()),exact=exact,maxerr=err,us=st.median(sam),samples_us=sam))
  t=outf.with_suffix('.part');t.write_text(json.dumps(recs));t.replace(outf)
print(r,'rows',len(recs),'nonexact',sum(not z['exact'] for z in recs),flush=True)

