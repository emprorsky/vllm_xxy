"""Build a session-local source overlay; original checkout and checkpoint stay immutable."""
from pathlib import Path
import subprocess,difflib
src=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm');dest=Path('placement-overlay/vllm')
dest.parent.mkdir(exist_ok=True)
if not dest.exists():subprocess.run(['cp','-as',str(src),str(dest)],check=True)
rel=Path('model_executor/layers/fused_moe/layer.py');orig=(src/rel).read_text()
marker='    # TODO(bnell): we should not have to create a router'
assert orig.count(marker)==1
edit=orig.replace(marker,'    from vllm.model_executor.layers.fused_moe.offline_placement import apply\n    apply(expert_map_manager, layer_name, vllm_config.parallel_config)\n\n'+marker)
p=dest/rel;tmp=p.with_suffix('.new');tmp.write_text(edit);tmp.replace(p)
(dst:=dest/rel.parent/'offline_placement.py').write_text(Path('placement.py').read_text())
Path('data/placement.patch').write_text(''.join(difflib.unified_diff(orig.splitlines(True),edit.splitlines(True),fromfile=str(rel),tofile=str(rel)))+''.join(difflib.unified_diff([],dst.read_text().splitlines(True),fromfile='/dev/null',tofile=str(rel.parent/dst.name))))

