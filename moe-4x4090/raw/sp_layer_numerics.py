"""Real weights and captured expert IDs. NCCL hierarchical BF16 reduction vs FP32 reference."""
import os,contextlib,json,hashlib
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F,torch.distributed as dist
from safetensors import safe_open
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);device=torch.device('cuda',rank);dist.init_process_group('nccl',device_id=device)
dpg=[dist.new_group(r) for r in [[0,2],[1,3]]];tpg=[dist.new_group(r) for r in [[0,1],[2,3]]]
torch.backends.cuda.matmul.allow_tf32=False;torch.set_grad_enabled(False)
p=Path('data');base=p/'qwen3-8layer';wm=json.loads((base/'model.safetensors.index.json').read_text())['weight_map']
maps={k:json.loads((p/f'layout-{k}.json').read_text()) for k in 'ACD'}
archive=np.load(p/'route-routes01-dev.npz');ids_all=np.concatenate([archive[str(i)] for i in range(len(archive.files))])
result=[]
with contextlib.ExitStack() as stack:
 files={n:stack.enter_context(safe_open(str(base/n),framework='pt',device='cpu')) for n in set(wm.values())}
 def weight(key):return files[wm[key]].get_tensor(key)
 for layer in [0,3,7]:
  cases={}
  for n in [1,4,17,64]:
   gen=torch.Generator(device=device).manual_seed(818+n+layer)
   x=torch.randn((4*n,2048),device=device,generator=gen,dtype=torch.bfloat16)
   ids=torch.tensor(ids_all[37:37+4*n,layer,:],dtype=torch.int32,device=device)
   weights=torch.softmax(torch.randn((4*n,8),device=device,generator=gen),dim=-1)
   cases[n]=dict(x=x,ids=ids,weights=weights)
  for group,layout in maps.items():
   mine=layout[layer][32*rank:32*(rank+1)]
   emap=torch.full((128,),-1,dtype=torch.int32,device=device);emap[mine]=torch.arange(32,dtype=torch.int32,device=device)
   def projection(name):return torch.stack([weight(f'model.layers.{layer}.mlp.experts.{e}.{name}.weight') for e in mine]).to(device)
   w1=torch.cat([projection('gate_proj'),projection('up_proj')],1).contiguous();w2=projection('down_proj').contiguous()
   for n,case in cases.items():
    x,ids,weights=case['x'],case['ids'],case['weights']
    y=fused_experts(x,w1,w2,weights,ids,global_num_experts=128,expert_map=emap)
    local=torch.empty((n,2048),device=device,dtype=y.dtype);dist.reduce_scatter_tensor(local,y);pair=torch.empty((2*n,2048),device=device,dtype=y.dtype);dist.all_gather_into_tensor(pair,local,group=tpg[rank//2]);y=pair
    if group=='A':
     ref=torch.zeros((4*n,2048),device=device,dtype=torch.float32)
     for pos,e in enumerate(mine):
      ii,jj=torch.where(ids==e)
      if len(ii)==0:continue
      gate,up=F.linear(x[ii].float(),w1[pos].float()).chunk(2,dim=-1)
      z=F.linear(F.silu(gate)*up,w2[pos].float())*weights[ii,jj,None]
      ref.index_add_(0,ii,z)
     dist.all_reduce(ref);case['ref']=ref[(rank//2)*2*n:(rank//2+1)*2*n];case['A']=y.clone()
    ref=case['ref'];af=case['A'].float();yf=y.float()
    result.append(dict(group=group,layer=layer,n=n,max_error_fp32=(yf-ref).abs().max().item(),relative_l2_fp32=((yf-ref).norm()/ref.norm()).item(),relative_l2_vs_A=((yf-af).norm()/af.norm()).item(),identical_A=torch.equal(y,case['A']),cosine_fp32=F.cosine_similarity(yf.flatten(),ref.flatten(),dim=0).item()))
   del w1,w2
  print(rank,layer,flush=True)
(p/f'sp-layer-numerics-rank{rank}.json').write_text(json.dumps(result,indent=2))
dist.barrier();dist.destroy_process_group()

