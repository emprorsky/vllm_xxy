from pathlib import Path
import subprocess
base=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm')
rep=Path('replica2-overlay/vllm');dest=Path('rep-audit/vllm');dest.parent.mkdir(exist_ok=True)
if not dest.exists():subprocess.run(['cp','-as',str(base),str(dest)],check=True)
for n in ['model_executor/models/qwen3_moe.py','model_executor/layers/fused_moe/layer.py','model_executor/model_loader/default_loader.py']:
 f=dest/n;tmp=f.with_suffix('.new');src=(rep/n) if 'default_loader' not in n else Path('weight-observation/vllm')/n
 tmp.write_bytes(src.read_bytes());tmp.replace(f)
code=Path('audit_loaded.py').read_text().replace('assert len(local)==32','assert len(local) in (32,64)').replace('assert len(records)==8*32*2,len(records)',"assert len(records) in (8*64*2,8*32*2),len(records)\n from vllm.distributed import get_ep_group\n rank=get_ep_group().rank_in_group").replace("f'loaded-{tag}-rank{rank}.json'","f'rep-projections-{tag}-rank{rank}.json'")
(dest/'model_executor/model_loader/audit_local.py').write_text(code)

