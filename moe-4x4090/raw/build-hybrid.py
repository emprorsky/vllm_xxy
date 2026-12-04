import subprocess,difflib
from pathlib import Path
base=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm');dst=Path('hybrid-experts/vllm');dst.parent.mkdir(exist_ok=True)
if not dst.exists():subprocess.run(['cp','-as',str(base),str(dst)],check=True)
patch=[]
def save(rel,s):
 f=dst/rel;t=f.with_suffix('.new');t.write_text(s);t.replace(f);patch.append(''.join(difflib.unified_diff((base/rel).read_text().splitlines(True),s.splitlines(True),fromfile=str(rel),tofile=str(rel))))
r=Path('model_executor/layers/fused_moe/layer.py');s=(base/r).read_text();start=s.index('    expert_map_manager = ExpertMapManager(');end=s.index('    # TODO(bnell)',start)
b=s[start:end].replace('    expert_map_manager =','    from dataclasses import replace\n    assert moe_parallel_config.is_sequence_parallel and moe_parallel_config.ep_size==4 and num_experts==128 and top_k==8\n    storage=replace(moe_parallel_config,ep_size=1,ep_rank=0,use_ep=False)\n    expert_map_manager =').replace('moe_parallel_config=moe_parallel_config','moe_parallel_config=storage')
b+='    assert expert_map_manager.local_num_experts==128 and expert_map_manager.expert_map is None\n'
save(r,s[:start]+b+s[end:])
r=Path('distributed/device_communicators/all2all.py');s=(base/r).read_text()
a='        tensors_to_gather = [hidden_states, topk_weights, topk_ids]';assert s.count(a)==1
s=s.replace(a,"""        from vllm.distributed.device_communicators.hybrid_policy import local_choice
        take_local=local_choice()
        if not hasattr(self,'_hybrid_log'):self._hybrid_log=set()
        if take_local not in self._hybrid_log:
            self._hybrid_log.add(take_local)
            logger.info("EP4 hybrid replica take_local=%s sizes=%s", take_local, sizes)
        if take_local:
            assert extra_tensors is None and is_sequence_parallel
            return hidden_states,topk_weights,topk_ids
"""+a)
i=s.index('    def allocate_combine_input(');i=s.index('        dist_group = ',i);s=s[:i]+"""        from vllm.distributed.device_communicators.hybrid_policy import local_choice
        if local_choice():return None
"""+s[i:]
a='        return dist_group.reduce_scatterv_into_output(';assert s.count(a)==1
s=s.replace(a,"""        from vllm.distributed.device_communicators.hybrid_policy import local_choice
        if local_choice():
            assert hidden_states.shape==output.shape
            return output.copy_(hidden_states)
"""+a)
save(r,s);(dst/r.parent/'hybrid_policy.py').write_bytes(Path('hybrid_policy.py').read_bytes())
r=Path('model_executor/layers/fused_moe/experts/triton_moe.py');s=(base/r).read_text();i=s.index('        # Check constraints.',s.index('class TritonExperts('))
ins="""        from vllm.distributed.device_communicators.hybrid_policy import local_choice,local_map
        from vllm.distributed import get_ep_group
        hybrid_local=local_choice()
        assert w1.shape[0]==128 and expert_map is None
        if not hybrid_local:
            rank=get_ep_group().rank_in_group
            w1=w1.narrow(0,rank*32,32);w2=w2.narrow(0,rank*32,32)
            expert_map=local_map(rank,w1.device)
"""
s=s[:i]+ins+s[i:]
a='            self._finalize_expert_output(\n                intermediate_cache3, output, topk_ids, expert_map\n            )';assert s.count(a)==1
s=s.replace(a,"""            if hybrid_local:
                from vllm.model_executor.layers.fused_moe.experts import replicate_tree
                replicate_tree.apply(intermediate_cache3,output,topk_ids)
            else:
                self._finalize_expert_output(intermediate_cache3,output,topk_ids,expert_map)
""")
save(r,s);(dst/r.parent/'replicate_tree.py').write_bytes(Path('replicate_tree.py').read_bytes())
Path('data/hybrid-experts.patch').write_text('\n'.join(patch))
p=Path('registry.py');s=p.read_text();a=" elif tag=='graph-local-chunk':"
if 'graph-combo-switch-' not in s:
 s=s.replace(a,""" elif tag.startswith('graph-combo-switch-'):
  overlay('hybrid-experts',['build-hybrid.py','hybrid_policy.py','replicate_tree.py','data/nccl-trees.json'])
  env.update(EP_HYBRID_CAP=tag.rsplit('-',1)[-1],EP_TREE_FILE=str(root/'data/nccl-trees.json'),EP_REPLICA_LAYERS='0,1,2,3,4,5,6,7')
"""+a)
 s=s.replace('def active(tag):',"def active(tag):\n if tag.startswith('graph-combo-switch-'):\n  f=root/'logs'/f'server-{tag}.log';s=f.read_text(errors='replace') if f.exists() else '';return 'EP4 hybrid replica take_local=False' in s and (tag.endswith('-0') or 'EP4 hybrid replica take_local=True' in s)")
 p.write_text(s)

