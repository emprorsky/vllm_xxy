from pathlib import Path
src=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm')
dest=Path('eplb-observation/vllm')
rel=Path('model_executor/layers/fused_moe/experts/triton_moe.py')
s=(src/rel).read_text();marker='        config = try_get_optimal_moe_config('
code="""        import os as _os, json as _json
        from pathlib import Path as _Path
        if not getattr(self, '_ep_sample_count', 0) >= 100:
            self._ep_sample_count = getattr(self, '_ep_sample_count', 0) + 1
            with (_Path(_os.environ['EP_RESULT_DIR'])/'data'/('shapes-'+_os.environ['EP_TRIAL_TAG']+'-'+str(_os.getpid())+'.jsonl')).open('a') as _sink:
                print(_json.dumps(dict(M=hidden_states.shape[0], hshape=list(hidden_states.shape), hstride=list(hidden_states.stride()), w1=list(w1.shape), s1=list(w1.stride()), w2=list(w2.shape), s2=list(w2.stride()), ids=list(topk_ids.shape), local_map=(list(expert_map.shape) if expert_map is not None else None), ep=global_num_experts)),file=_sink)
"""
assert s.count(marker)>=1
target=dest/rel;tmp=target.with_suffix('.new');tmp.write_text(s.replace(marker,code+marker,1));tmp.replace(target)

