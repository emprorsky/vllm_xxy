from pathlib import Path
import subprocess,difflib
src=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm')
r=Path('distributed/device_communicators/all2all.py');orig=(src/r).read_text();anchor='        hidden_states = dist_group.reduce_scatterv(hidden_states, dim=0, sizes=sizes)'
hook="""        import os
        from vllm.distributed.device_communicators import padded_reduce
        if padded_reduce.eligible(hidden_states,sizes,int(os.environ.get('EP_RS_LIMIT','512'))):
            return padded_reduce.combine(dist_group,hidden_states,sizes)
"""
for label in ['return','both']:
 dst=Path(label+'-overlay/vllm');dst.parent.mkdir(exist_ok=True)
 if not dst.exists():subprocess.run(['cp','-as',str(src),str(dst)],check=True)
 source=(Path('pad-overlay/vllm')/r).read_text() if label=='both' else orig
 assert source.count(anchor)==1
 into='        return dist_group.reduce_scatterv_into_output('
 assert source.count(into)==1
 dest_hook=hook.replace('dist_group,hidden_states,sizes)','dist_group,hidden_states,sizes,output)')
 new=source.replace(anchor,hook+anchor).replace(into,dest_hook+into);f=dst/r;tmp=f.with_suffix('.new');tmp.write_text(new);tmp.replace(f)
 (dst/r.parent/'padded_reduce.py').write_text(Path('padded_reduce.py').read_text())
 if label=='both':
  for n in ['packed_pad.py','packed_dispatch.py']:(dst/r.parent/n).write_text(Path(n).read_text())
 Path('data/'+label+'.patch').write_text(''.join(difflib.unified_diff(source.splitlines(True),new.splitlines(True),fromfile=str(r),tofile=str(r))))

