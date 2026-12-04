"""Screen single-rank unquantized Triton EP projection tiles on real routed IDs."""
import argparse,json,random,time,traceback
from pathlib import Path
import torch,numpy as np
from vllm.model_executor.layers.fused_moe import override_config
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts,get_default_config
p=argparse.ArgumentParser();p.add_argument('rank',type=int);p.add_argument('--seed',type=int,default=17);p.add_argument('--phase',choices=['screen','repeat'],default='screen')
args=p.parse_args();r=args.rank;data=Path('data');gpu='cuda'
torch.manual_seed(args.seed+r);torch.set_grad_enabled(False)
def weight(*dims):return torch.randn(*dims,device=gpu,dtype=torch.bfloat16).mul_(0.015)
w1=weight(32,1536,2048);w2=weight(32,2048,768)
emap=torch.full((128,),-1,device=gpu,dtype=torch.int32);emap[32*r:32*(r+1)]=torch.arange(32,device=gpu,dtype=torch.int32)
split='fit' if args.phase=='screen' else 'dev';ar=np.load(data/f'route-routes01-{split}.npz')
allids=np.concatenate([ar[str(i)][:,(r+3)%8,:] for i in range(len(ar.files))])
shapes=[[1,48,256],[4,64,512],[8,96,768],[16,128,1024]][r]
results=[]
for m in shapes:
 x=weight(m,2048);offset=(r*153+args.seed*13)%(len(allids)-m);ids=torch.tensor(allids[offset:offset+m].astype('int32'),device=gpu);wt=torch.softmax(torch.randn(m,8,device=gpu),-1)
 base=get_default_config(m,32,768,2048,8,None,None)
 def call():return fused_experts(x,w1,w2,wt,ids,global_num_experts=128,expert_map=emap)
 with override_config(base):reference=call().clone()
 plans={'A':base,'A_repeat':base}
 if args.phase=='screen':
  for field,values in dict(BLOCK_SIZE_M=[16,32,64,128],BLOCK_SIZE_N=[32,64,128,256],BLOCK_SIZE_K=[32,64,128],num_warps=[4,8],num_stages=[2,3,4]).items():
   for value in values:
    if value!=base[field]:plans[f'{field}={value}']={**base,field:value}
 else:
  old=json.loads((data/f'micro-screen-{r}.json').read_text())
  good=sorted([x for x in old if x['m']==m and x.get('qualified') and x['name'] not in ['A','A_repeat']],key=lambda x:x['us'])
  for x0 in good[:3]:plans[x0['name']]=x0['config']
 keys=list(plans);random.Random(490+m+args.seed).shuffle(keys)
 for k in keys:
  config=plans[k];rec=dict(m=m,rank=r,name=k,config=config,seed=args.seed,local_branches=int(((ids>=32*r)&(ids<32*(r+1))).sum().item()),shape_w1=list(w1.shape),stride_w1=list(w1.stride()))
  try:
   with override_config(config):
    got=call();torch.cuda.synchronize();rec['max_abs']=float((got.float()-reference.float()).abs().max())
    rec['qualified']=bool(torch.allclose(got.float(),reference.float(),rtol=.015,atol=.001));assert rec['qualified'],'numeric'
    for _ in range(3):call()
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):z=call()
    for _ in range(3):g.replay()
    samples=[]
    for _ in range(11):
     ev=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);ev.record()
     for _ in range(6):g.replay()
     end.record();end.synchronize();samples.append(ev.elapsed_time(end)*1000/6)
    rec.update(us=float(np.median(samples)),samples_us=samples)
    if args.phase=='repeat' and (k=='A' or k==keys[-1]):
     try:
      from flashinfer.testing import bench_gpu_time_with_cupti
      times=bench_gpu_time_with_cupti(call,dry_run_iters=2,repeat_iters=7,use_cuda_graph=True,cold_l2_cache=True)
      rec['cold_cupti_or_event_us']=float(np.median(times)*1000)
     except Exception as e:rec['cold_check_error']=repr(e)
    del g
  except Exception as e:rec.update(qualified=False,error=repr(e))
  results.append(rec);path=data/f'micro-{args.phase}-{r}.json';tmp=path.with_suffix('.part');tmp.write_text(json.dumps(results));tmp.replace(path)
 print(r,m,len(keys),sum(v.get('qualified',False) for v in results if v['m']==m),flush=True)

