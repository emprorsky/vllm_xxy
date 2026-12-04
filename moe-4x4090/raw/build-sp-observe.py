from pathlib import Path
import subprocess
s=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm');d=Path('sp-observe/vllm');d.parent.mkdir(exist_ok=True)
if not d.exists():subprocess.run(['cp','-as',str(s),str(d)],check=True)
r=Path('distributed/device_communicators/all2all.py');org=(s/r).read_text();m='        tensors_to_gather = [hidden_states, topk_weights, topk_ids]';assert org.count(m)==1
p=d/r;t=p.with_suffix('.new');t.write_text(org.replace(m,'        from vllm.distributed.device_communicators.route_observe import shape\n        shape(is_sequence_parallel,dist_group,sizes,hidden_states,topk_weights,topk_ids,extra_tensors)\n'+m));t.replace(p)
(d/r.parent/'route_observe.py').write_text(Path('route_observe.py').read_text())

