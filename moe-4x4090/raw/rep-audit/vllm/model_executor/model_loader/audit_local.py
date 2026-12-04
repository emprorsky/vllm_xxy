"""Read each in-memory logical expert after loading; compare all bytes and shapes across layouts."""
import hashlib,json,os,re
from pathlib import Path
import torch
def snapshot(model):
 dst=Path(os.environ['EP_RESULT_DIR'])/'data';tag=os.environ['EP_TRIAL_TAG'];records=[]
 for name,m in model.named_modules():
  own=dict(m.named_parameters(recurse=False))
  if 'w13_weight' not in own or 'w2_weight' not in own:continue
  em=m.expert_map_manager;rank=em.ep_rank;idx=em.expert_map.detach().cpu().tolist();l=int(re.search(r'layers\.(\d+)',name)[1])
  local=sorted(((v,e) for e,v in enumerate(idx) if v>=0));assert len(local) in (32,64)
  for pname in ['w13_weight','w2_weight']:
   weight=own[pname].detach()
   for slot,e in local:
    b=weight[slot].contiguous().view(torch.uint8).cpu().numpy()
    records.append(dict(l=l,e=e,p=pname,shape=list(weight[slot].shape),sha=hashlib.sha256(b).hexdigest()))
 assert len(records) in (8*64*2,8*32*2),len(records)
 from vllm.distributed import get_ep_group
 rank=get_ep_group().rank_in_group
 (dst/f'rep-projections-{tag}-rank{rank}.json').write_text(json.dumps(records))

