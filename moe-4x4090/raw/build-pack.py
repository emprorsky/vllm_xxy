import subprocess,difflib
from pathlib import Path
src=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm')
dest=Path('pack-overlay/vllm');dest.parent.mkdir(exist_ok=True)
if not dest.exists():subprocess.run(['cp','-as',str(src),str(dest)],check=True)
rel=Path('distributed/device_communicators/all2all.py');s=(src/rel).read_text()
m='        tensors_to_gather = [hidden_states, topk_weights, topk_ids]';assert s.count(m)==1
code="""        from vllm.distributed.device_communicators import packed_dispatch
        import os
        packet_limit = int(os.environ.get('EP_PACKET_LIMIT', '32'))
        if packed_dispatch.eligible(hidden_states, topk_weights, topk_ids,
                                    extra_tensors, sizes, packet_limit):
            return packed_dispatch.dispatch(dist_group, sizes, hidden_states, topk_weights, topk_ids)

"""
edited=s.replace(m,code+m);p=dest/rel;tmp=p.with_suffix('.new');tmp.write_text(edited);tmp.replace(p)
p=dest/rel.parent/'packed_dispatch.py';p.write_text(Path('packed_dispatch.py').read_text())
Path('data/pack.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),edited.splitlines(True),fromfile=str(rel),tofile=str(rel)))+''.join(difflib.unified_diff([],p.read_text().splitlines(True),fromfile='/dev/null',tofile=str(rel.parent/p.name))))

