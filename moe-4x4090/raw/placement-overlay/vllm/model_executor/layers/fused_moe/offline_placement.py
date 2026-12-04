"""Scoped to linear AgRs + Triton MoE, 4 EP ranks, no redundant or shared experts."""
import json,os,re
from pathlib import Path
import torch
def apply(manager,name,parallel):
 if not os.environ.get('EP_STATIC_LAYOUT'):return
 assert manager.ep_size==4 and manager.global_num_experts==128 and manager.local_num_experts==32
 assert manager.num_fused_shared_experts==0 and manager.routing_tables is None
 assert not parallel.enable_eplb and not parallel.enable_ep_weight_filter
 match=re.search(r'(?:^|\.)layers\.(\d+)\.',name);assert match,name
 layer=int(match[1]);m=json.loads(Path(os.environ['EP_STATIC_LAYOUT']).read_text())[layer]
 assert sorted(m)==list(range(128))
 rank=manager.ep_rank;mine=m[rank*32:(rank+1)*32]
 lookup=[-1]*128
 for slot,expert in enumerate(mine):lookup[expert]=slot
 target=manager.expert_map;assert target.shape==(128,)
 target.copy_(torch.tensor(lookup,device=target.device,dtype=target.dtype))
 audit=Path(os.environ['EP_RESULT_DIR'])/'data'/('applied-'+os.environ['EP_TRIAL_TAG']+'-rank'+str(rank)+'.jsonl')
 with audit.open('a') as f:print(json.dumps(dict(layer=layer,rank=rank,local_to_global=mine)),file=f)

