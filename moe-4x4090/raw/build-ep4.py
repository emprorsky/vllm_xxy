from pathlib import Path
import subprocess,difflib
src=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm');dst=Path('ep4-packet/vllm');dst.parent.mkdir(exist_ok=True)
if not dst.exists():subprocess.run(['cp','-as',str(src),str(dst)],check=True)
r=Path('distributed/device_communicators/all2all.py');orig=(src/r).read_text();m='        tensors_to_gather = [hidden_states, topk_weights, topk_ids]';assert orig.count(m)==1
code="""        import os
        from vllm.distributed.device_communicators import ep4_packet
        if ep4_packet.eligible(hidden_states, topk_weights, topk_ids, extra_tensors, sizes, int(os.environ.get('EP_PACKET_LIMIT','256'))):
            if not getattr(self,'_packet_hit',False):
                self._packet_hit=True
                logger.info("EP4 packet fast path, actual sizes=%s rank=%s mode=%s", sizes, dist_group.rank_in_group, os.environ.get('EP_PACKET_MODE','variable'))
            return ep4_packet.dispatch(dist_group,sizes,hidden_states,topk_weights,topk_ids,os.environ.get('EP_PACKET_MODE','variable'))

"""
p=dst/r;t=p.with_suffix('.new');new=orig.replace(m,code+m);t.write_text(new);t.replace(p)
for f in ['ep4_packet.py','packed_dispatch.py']:(dst/r.parent/f).write_text(Path(f).read_text())
Path('data/ep4-dispatch.patch').write_text(''.join(difflib.unified_diff(orig.splitlines(True),new.splitlines(True),fromfile=str(r),tofile=str(r))))

