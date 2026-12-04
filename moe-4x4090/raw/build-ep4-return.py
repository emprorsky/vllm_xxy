from pathlib import Path
import subprocess,difflib
src=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm')
rel=Path('distributed/device_communicators/all2all.py')
for variant in ['rs','duplex']:
 root=Path('ep4-'+variant)/'vllm';root.parent.mkdir(exist_ok=True)
 if not root.exists():subprocess.run(['cp','-as',str(src),str(root)],check=True)
 base=src if variant=='rs' else Path('ep4-packet/vllm')
 orig=(base/rel).read_text();anchor='        return dist_group.reduce_scatterv_into_output('
 new="""        import os
        from vllm.distributed.device_communicators import ep4_return
        if ep4_return.eligible(hidden_states,sizes,int(os.environ.get('EP_RS_LIMIT','512'))):
            if not getattr(self,'_rs_hit',False):
                self._rs_hit=True
                logger.info("EP4 RS fast path sizes=%s rank=%s",sizes,dist_group.rank_in_group)
            return ep4_return.combine(dist_group,hidden_states,output,sizes)
"""
 assert orig.count(anchor)==1
 p=root/rel;t=p.with_suffix('.new');edit=orig.replace(anchor,new+anchor);t.write_text(edit);t.replace(p)
 files=['ep4_return.py']+(['packed_dispatch.py','ep4_packet.py'] if variant=='duplex' else [])
 for name in files:(root/rel.parent/name).write_text(Path(name).read_text())
 Path('data/ep4-'+variant+'.patch').write_text(''.join(difflib.unified_diff(orig.splitlines(True),edit.splitlines(True),fromfile=str(rel),tofile=str(rel))))

