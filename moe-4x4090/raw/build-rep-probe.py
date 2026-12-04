from pathlib import Path
import subprocess
base=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm')
for mode in ['native','rep']:
 rt=Path('probe-'+mode)/'vllm';rt.parent.mkdir(exist_ok=True)
 if not rt.exists():subprocess.run(['cp','-as',str(base),str(rt)],check=True)
 rel=Path('model_executor/model_loader/default_loader.py');src=(base/rel).read_text();a='        loaded_weights = model.load_weights(self.get_all_weights(model_config, model))';assert src.count(a)==1
 f=rt/rel;t=f.with_suffix('.new');t.write_text(src.replace(a,a+'\n        from vllm.model_executor.model_loader.rep_probe import attach\n        attach(model)'));t.replace(f)
 (rt/rel.parent/'rep_probe.py').write_text(Path('rep_probe.py').read_text())
 if mode=='rep':
  for n in ['model_executor/models/qwen3_moe.py','model_executor/layers/fused_moe/layer.py']:
   f=rt/n;t=f.with_suffix('.new');t.write_bytes((Path('replica2-overlay/vllm')/n).read_bytes());t.replace(f)

