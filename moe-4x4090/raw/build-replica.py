"""Build a Qwen3-only local replica experiment; only nominated layers use EP2 per DP."""
import subprocess,difflib
from pathlib import Path
src=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm')
dst=Path('replica-overlay/vllm');dst.parent.mkdir(exist_ok=True)
if not dst.exists():subprocess.run(['cp','-as',str(src),str(dst)],check=True)
rel=Path('model_executor/layers/fused_moe/layer.py');orig=(src/rel).read_text()
anchor='    moe_parallel_config = make_parallel_config('
src1="""    import os, re
    from pathlib import Path
    import json
    replicated_layers = {int(i) for i in os.environ.get('EP_REPLICA_LAYERS','').split(',') if i}
    match = re.search(r'(?:^|\\.)layers\\.(\\d+)\\.', layer_name)
    local_replica = match is not None and int(match[1]) in replicated_layers
    if local_replica:
        parallel = vllm_config.parallel_config
        assert parallel.tensor_parallel_size == 2 and parallel.data_parallel_size == 2
        assert parallel.enable_expert_parallel and not parallel.enable_eplb and not parallel.enable_ep_weight_filter
        assert not is_sequence_parallel and num_experts == 128 and top_k == 8
        dp_size = 1
"""
m='    # TODO(bnell): we should not have to create a router'
src2="""    if local_replica:
        assert expert_map_manager.ep_size == 2 and expert_map_manager.local_num_experts == 64
        assert not moe_parallel_config.use_all2all_kernels
        rank = expert_map_manager.ep_rank
        logical_ids = [e for e in range(128) if (e // 32) % 2 == rank]
        mapping = [-1] * 128
        for slot, logical in enumerate(logical_ids):
            mapping[logical] = slot
        view = expert_map_manager.expert_map
        view.copy_(torch.tensor(mapping, dtype=view.dtype, device=view.device))
        with (Path(os.environ['EP_RESULT_DIR']) / 'data' / ('replicas-' + os.environ['EP_TRIAL_TAG'] + '-' + str(os.getpid()) + '.jsonl')).open('a') as f:
            print(json.dumps(dict(layer=int(match[1]), local_rank=rank, owners=logical_ids, dp=1, ep=2)),file=f)
"""
assert orig.count(anchor)==1 and orig.count(m)==1
new=orig.replace(anchor,src1+anchor).replace(m,src2+m);p=dst/rel;t=p.with_suffix('.new');t.write_text(new);t.replace(p)
Path('data/replica.patch').write_text(''.join(difflib.unified_diff(orig.splitlines(True),new.splitlines(True),fromfile=str(rel),tofile=str(rel))))

