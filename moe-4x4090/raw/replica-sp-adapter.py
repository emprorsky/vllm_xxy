from pathlib import Path
import subprocess
p=Path('replica2-overlay/vllm');p.parent.mkdir(exist_ok=True)
src=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm')
if not p.exists():subprocess.run(['cp','-as',str(src),str(p)],check=True)
rel=Path('model_executor/layers/fused_moe/layer.py');target=p/rel;t=target.with_suffix('.new');t.write_text((Path('replica-overlay/vllm')/rel).read_text());t.replace(target)
r=Path('model_executor/models/qwen3_moe.py');s=(src/r).read_text();old='        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe';assert s.count(old)==1
new="""        import os, re
        layer_id = int(re.search(r'(?:^|\\.)layers\\.(\\d+)\\.', prefix + '.')[1])
        replica_layers = {int(x) for x in os.environ['EP_REPLICA_LAYERS'].split(',') if x}
        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe and layer_id not in replica_layers
"""
dst=p/r;tmp=dst.with_suffix('.new');tmp.write_text(s.replace(old,new));tmp.replace(dst)

