import subprocess,difflib
from pathlib import Path
base=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm');dst=Path('full-experts/vllm');dst.parent.mkdir(exist_ok=True)
if not dst.exists():subprocess.run(['cp','-as',str(base),str(dst)],check=True)
patch=[]
def save(r,s):
 f=dst/r;t=f.with_suffix('.new');t.write_text(s);t.replace(f);patch.append(''.join(difflib.unified_diff((base/r).read_text().splitlines(True),s.splitlines(True),fromfile=str(r),tofile=str(r))))
r=Path('model_executor/layers/fused_moe/layer.py');s=(base/r).read_text();a='    moe_parallel_config = make_parallel_config(';assert s.count(a)==1
insert="""    import re, os
    token=re.search(r'(?:^|\\.)layers\\.(\\d+)\\.',layer_name+'.')
    if token and int(token[1]) in {int(x) for x in os.environ['EP_REPLICA_LAYERS'].split(',')}:
        assert is_sequence_parallel and num_experts==128 and top_k==8
        tp_size=dp_size=pcp_size=1
        is_sequence_parallel=False
        from vllm.logger import init_logger
        init_logger(__name__).info("EP4 full local replica layer=%s mode=%s",token[1],os.environ['EP_FULL_MODE'])
"""
save(r,s.replace(a,insert+a))
r=Path('model_executor/layers/fused_moe/experts/triton_moe.py');s=(base/r).read_text();a='        config = try_get_optimal_moe_config(';i=s.index(a,s.index('class TritonExperts('));end=s.index('        compute_dtype =',i)
s=s[:end]+"""        import os
        full_replica = w1.shape[0] == 128 and global_num_experts == 128 and top_k_num == 8 and os.environ.get('EP_FULL_MODE') is not None
        if full_replica and os.environ['EP_FULL_MODE'] == 'treecfg':
            from vllm.model_executor.layers.fused_moe.experts import replicate_tree
            sizes = replicate_tree.sizes()
            if sizes is not None:
                config = try_get_optimal_moe_config(
                    torch.Size([32,*w1.shape[1:]]),torch.Size([32,*w2.shape[1:]]),top_k_num,
                    self.quant_config.config_name(hidden_states.dtype),2*sum(sizes),block_shape=self.block_shape)
"""+s[end:]
a='            self._finalize_expert_output(\n                intermediate_cache3, output, topk_ids, expert_map\n            )'
assert s.count(a)==1
z="""            if full_replica and os.environ['EP_FULL_MODE'] in ('tree','treecfg'):
                assert self._apply_router_weight_in_gemm2(apply_router_weight_on_input) and not apply_router_weight_on_input
                from vllm.model_executor.layers.fused_moe.experts import replicate_tree
                if not getattr(self,'_canonical_seen',False):
                    from vllm.logger import init_logger
                    self._canonical_seen=True
                    init_logger(__name__).info("EP4 canonical partial reduction M=%s",num_tokens)
                replicate_tree.apply(intermediate_cache3,output,topk_ids)
            else:
                self._finalize_expert_output(intermediate_cache3,output,topk_ids,expert_map)"""
save(r,s.replace(a,z));(dst/r.parent/'replicate_tree.py').write_bytes(Path('replicate_tree.py').read_bytes())
Path('data/full-replica.patch').write_text('\n'.join(patch))
p=Path('registry.py');s=p.read_text();a=" elif tag=='graph-local-chunk':"
if 'graph-repfix-' not in s:
 s=s.replace(a,""" elif tag.startswith('graph-repfix-'):
  mode,depth=tag.removeprefix('graph-repfix-').split('-')
  layers=','.join(map(str,range(8-int(depth),8)))
  overlay('full-experts',['generate-rep-tree.py','replicate_tree.py','build-full-rep.py'])
  env.update(EP_REPLICA_LAYERS=layers,EP_FULL_MODE=mode)
  if mode!='plain':env['EP_TREE_FILE']=str(root/'data/nccl-trees.json');code+=['data/nccl-trees.json']
"""+a)
 s=s.replace('def active(tag):',"def active(tag):\n if tag.startswith('graph-repfix-'):\n  f=root/'logs'/f'server-{tag}.log';s=f.read_text(errors='replace') if f.exists() else '';return 'EP4 full local replica' in s and ('plain' in tag or 'EP4 canonical partial reduction' in s)")
 p.write_text(s)

