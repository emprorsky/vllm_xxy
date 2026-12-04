from pathlib import Path
import subprocess,difflib
src=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm')
dst=Path('pad-overlay/vllm');dst.parent.mkdir(exist_ok=True)
if not dst.exists():subprocess.run(['cp','-as',str(src),str(dst)],check=True)
r=Path('distributed/device_communicators/all2all.py');orig=(Path('pack-overlay/vllm')/r).read_text();s=orig.replace("            return packed_dispatch.dispatch(dist_group", "            from vllm.distributed.device_communicators import packed_pad\n            return packed_pad.dispatch(dist_group")
assert orig!=s
for rel,txt in [(r,s),(r.parent/'packed_dispatch.py',Path('packed_dispatch.py').read_text()),(r.parent/'packed_pad.py',Path('packed_pad.py').read_text())]:
 p=dst/rel;tmp=p.with_suffix('.new');tmp.write_text(txt);tmp.replace(p)
q=Path('packet_check.py').read_text().replace('out=p.dispatch(comm,sizes,x,w,i)', 'out=pad.dispatch(comm,sizes,x,w,i)').replace('r=int(os.environ', 'from vllm.distributed.device_communicators import packed_pad as pad\nr=int(os.environ').replace('packet-rank','pad-rank')
Path('pad_check.py').write_text(q)

