from pathlib import Path
import subprocess,difflib
src=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm');dst=Path('adaptive-overlay/vllm');dst.parent.mkdir(exist_ok=True)
if not dst.exists():subprocess.run(['cp','-as',str(src),str(dst)],check=True)
r=Path('distributed/device_communicators/all2all.py');orig=(src/r).read_text();anchor='        tensors_to_gather = [hidden_states, topk_weights, topk_ids]'
code="""        import os
        from vllm.distributed.device_communicators import adaptive,ep4_packet
        if ep4_packet.eligible(hidden_states,topk_weights,topk_ids,extra_tensors,sizes,8192) and sizes[0]==sizes[1] and sizes[2]==sizes[3]:
            mode=adaptive.select(sizes[0],sizes[2],os.environ.get('EP_COMM_POLICY','adaptive'))
            if mode!='native':
                if not getattr(self,'_ep4_hit_'+mode,False):
                    setattr(self,'_ep4_hit_'+mode,True)
                    logger.info("EP4 measured-policy fast path: mode=%s sizes=%s rank=%s",mode,sizes,dist_group.rank_in_group)
                return adaptive.apply(dist_group,sizes,hidden_states,topk_weights,topk_ids,mode)
"""
assert orig.count(anchor)==1;out=orig.replace(anchor,code+anchor);p=dst/r;t=p.with_suffix('.new');t.write_text(out);t.replace(p)
for n in ['ep4_packet.py','packed_dispatch.py','meta_packet.py','adaptive.py']:(dst/r.parent/n).write_text(Path(n).read_text())
Path('data/adaptive.patch').write_text(''.join(difflib.unified_diff(orig.splitlines(True),out.splitlines(True),fromfile=str(r),tofile=str(r))))

