from pathlib import Path
import shutil,subprocess
base=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm')
src=Path('full-experts/vllm');dst=Path('full-audit/vllm');dst.parent.mkdir(exist_ok=True)
if not dst.exists():subprocess.run(['cp','-as',str(base),str(dst)],check=True)
for n in ['model_executor/layers/fused_moe/layer.py','model_executor/layers/fused_moe/experts/triton_moe.py','model_executor/layers/fused_moe/experts/replicate_tree.py','model_executor/model_loader/default_loader.py']:
 p=dst/n;t=p.with_suffix('.new');source=src/n if 'default_loader' not in n else Path('weight-observation/vllm')/n;t.write_bytes(source.read_bytes());t.replace(p)
(dst/'model_executor/model_loader/audit_local.py').write_bytes(Path('audit_full_shards.py').read_bytes())

