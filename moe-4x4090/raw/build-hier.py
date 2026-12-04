import subprocess,difflib
from pathlib import Path
base=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm');dst=Path('hier-experts/vllm');dst.parent.mkdir(exist_ok=True)
if not dst.exists():subprocess.run(['cp','-as',str(base),str(dst)],check=True)
patch=[]
def save(rel,s):
 p=dst/rel;t=p.with_suffix('.new');t.write_text(s);t.replace(p);patch.append(''.join(difflib.unified_diff((base/rel).read_text().splitlines(True),s.splitlines(True),fromfile=str(rel),tofile=str(rel))))
rel=Path('model_executor/layers/fused_moe/layer.py');s=(base/rel).read_text();start=s.index('    expert_map_manager = ExpertMapManager(');end=s.index('    # TODO(bnell)',start);b=s[start:end]
b=b.replace('    expert_map_manager =','    from dataclasses import replace\n    assert moe_parallel_config.is_sequence_parallel and moe_parallel_config.ep_size == 4 and num_experts==128 and top_k==8\n    local_parallel=replace(moe_parallel_config,ep_size=2,ep_rank=moe_parallel_config.ep_rank%2)\n    expert_map_manager =').replace('moe_parallel_config=moe_parallel_config','moe_parallel_config=local_parallel')
b+="""    owned=[e for e in range(128) if (e//32)%2==local_parallel.ep_rank]
    mapping=[-1]*128
    for slot,e in enumerate(owned):mapping[e]=slot
    target=expert_map_manager.expert_map
    assert target is not None and expert_map_manager.local_num_experts==64
    target.copy_(torch.tensor(mapping,device=target.device,dtype=target.dtype))
"""
save(rel,s[:start]+b+s[end:])
rel=Path('distributed/device_communicators/all2all.py');s=(base/rel).read_text();a='        tensors_to_gather = [hidden_states, topk_weights, topk_ids]';assert s.count(a)==1
ins="""        from vllm.distributed import get_tp_group
        import os
        assert is_sequence_parallel and dist_group.world_size==4 and extra_tensors is None
        pair=get_tp_group(); own=[hidden_states.shape[0]]*2
        if not getattr(self,'_hier_seen',False):
            self._hier_seen=True
            logger.info("EP4 paired replica dispatch sizes=%s local=%s",sizes,own)
        if os.environ['EP_HIER_PACKET']=='1':
            from vllm.distributed.device_communicators import packed_dispatch
            return packed_dispatch.dispatch(pair,own,hidden_states,topk_weights,topk_ids)
        return tuple(pair.all_gatherv([hidden_states,topk_weights,topk_ids],dim=0,sizes=own))
"""
s=s.replace(a,ins+a);a='        return dist_group.reduce_scatterv_into_output(';assert s.count(a)==1
s=s.replace(a,"""        from vllm.distributed import get_tp_group
        local=output.shape[0];assert is_sequence_parallel and hidden_states.shape[0]==2*local
        return output.copy_(hidden_states.narrow(0,get_tp_group().rank_in_group*local,local))
"""+a)
save(rel,s);(dst/rel.parent/'packed_dispatch.py').write_bytes(Path('packed_dispatch.py').read_bytes())
rel=Path('model_executor/layers/fused_moe/experts/triton_moe.py');s=(base/rel).read_text()
a='            self._finalize_expert_output(\n                intermediate_cache3, output, topk_ids, expert_map\n            )';assert s.count(a)==1
ins="""            assert w1.shape[0]==64 and top_k_num==8 and not apply_router_weight_on_input
            from vllm.model_executor.layers.fused_moe.experts import hier_reduce
            hier_reduce.apply(intermediate_cache3,output,topk_ids)
"""
save(rel,s.replace(a,ins))
d=dst/rel.parent
(d/'replicate_tree.py').write_bytes(Path('replicate_tree.py').read_bytes())
g=Path('replicate_tree.py').read_text();tree=g[g.index('    if CODE==99999:'):g.index('    tl.store(Y+m*H+c,out')]
source=Path('hier_reduce_template.py').read_text().replace('    # INSERT_TREE',tree+'    return out')
(d/'hier_reduce.py').write_text(source);Path('hier_reduce.py').write_text(source)
Path('data/hier-replica.patch').write_text('\n'.join(patch))
p=Path('registry.py');s=p.read_text();anchor=" elif tag=='graph-local-chunk':"
if 'graph-hier-' not in s:
 s=s.replace(anchor,""" elif tag.startswith('graph-hier-'):
  mode=tag.removeprefix('graph-hier-');assert mode in ('list','packet')
  overlay('hier-experts',['build-hier.py','hier_reduce.py','hier_reduce_template.py','replicate_tree.py','data/nccl-trees.json','packed_dispatch.py'])
  env.update(EP_HIER_PACKET='1' if mode=='packet' else '0',EP_TREE_FILE=str(root/'data/nccl-trees.json'),EP_REPLICA_LAYERS='0,1,2,3,4,5,6,7')
"""+anchor)
 s=s.replace('def active(tag):',"def active(tag):\n if tag.startswith('graph-hier-'):\n  f=root/'logs'/f'server-{tag}.log';s=f.read_text(errors='replace') if f.exists() else '';return 'EP4 paired replica dispatch' in s")
 p.write_text(s)

