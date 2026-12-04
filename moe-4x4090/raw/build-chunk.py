from pathlib import Path
import subprocess,difflib
src=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm');root=Path('chunk-overlay/vllm');root.parent.mkdir(exist_ok=True)
if not root.exists():subprocess.run(['cp','-as',str(src),str(root)],check=True)
r=Path('model_executor/models/utils.py');orig=(src/r).read_text();anchor='    # all_gather needs the sequence length to be divisible by tp_size'
start=orig.index(anchor,orig.index('def sequence_parallel_chunk_impl('))
new=orig[:start]+"    if x.ndim == 2:\n        from vllm.model_executor.models.sp_chunk import local_chunk\n        return local_chunk(x,tp_size,tp_rank)\n\n"+orig[start:]
p=root/r;t=p.with_suffix('.new');t.write_text(new);t.replace(p);(root/r.parent/'sp_chunk.py').write_text(Path('sp_chunk.py').read_text())
Path('data/chunk.patch').write_text(''.join(difflib.unified_diff(orig.splitlines(True),new.splitlines(True),fromfile=str(r),tofile=str(r))))

