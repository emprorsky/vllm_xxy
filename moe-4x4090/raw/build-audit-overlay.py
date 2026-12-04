import subprocess
from pathlib import Path
src=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm');r=Path('model_executor/model_loader/default_loader.py')
dest=Path('weight-observation/vllm');dest.parent.mkdir(exist_ok=True)
if not dest.exists():subprocess.run(['cp','-as',str(src),str(dest)],check=True)
layer=Path('model_executor/layers/fused_moe/layer.py');p=dest/layer
for rel in (layer,layer.parent/'offline_placement.py'):
 p=dest/rel;tmp=p.with_suffix('.new');tmp.write_bytes((Path('placement-overlay/vllm')/rel).read_bytes());tmp.replace(p)
p=dest/r;anchor='        loaded_weights = model.load_weights(self.get_all_weights(model_config, model))';s=(src/r).read_text();assert s.count(anchor)==1
tmp=p.with_suffix('.new');tmp.write_text(s.replace(anchor,anchor+'\n        from vllm.model_executor.model_loader.audit_local import snapshot\n        snapshot(model)'));tmp.replace(p)
(dest/r.parent/'audit_local.py').write_text(Path('audit_loaded.py').read_text())

