from pathlib import Path
import subprocess,difflib
base=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm')
r=Path('model_executor/layers/fused_moe/experts/triton_moe.py')
for dest,old,filename in [('fused-dynamic','fused-act','fused_gate_up.py'),('align-dynamic','local-align','local_align.py')]:
 dst=Path(dest)/'vllm';dst.parent.mkdir(exist_ok=True)
 if not dst.exists():subprocess.run(['cp','-as',str(base),str(dst)],check=True)
 f=dst/r;t=f.with_suffix('.new');t.write_bytes((Path(old)/'vllm'/r).read_bytes());t.replace(f)
 s=Path(filename).read_text()
 if old=='fused-act':
  revised=s.replace('@triton.jit\ndef gate_up_swiglu(', '@triton.jit(do_not_specialize=["M"])\ndef gate_up_swiglu_runtime(').replace('M:tl.constexpr,H:', 'M,H:').replace('gate_up_swiglu[','gate_up_swiglu_runtime[')
 else:
  revised=s.replace('@triton.jit\n','@triton.jit(do_not_specialize=["N"])\n').replace('N:tl.constexpr,E:','N,E:').replace('count_and_prefix','count_and_prefix_runtime').replace('compact_rows','compact_rows_runtime')
 assert s!=revised;(dst/r.parent/filename).write_text(revised)
 Path('data/'+dest+'.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),revised.splitlines(True),fromfile=filename,tofile=filename)))
p=Path('registry.py');s=p.read_text();a=" elif tag.startswith('graph-fusion-'):"
if 'graph-fusion-rt' not in s:
 s=s.replace(a,""" elif tag.startswith('graph-fusion-rt'):
  bn,lo,hi=tag.removeprefix('graph-fusion-rt').split('-')
  overlay('fused-dynamic',['fused_gate_up.py','build-fusion.py','build-dynamic-kernels.py','data/fused-dynamic.patch']);env.update(EP_FUSE_BN=bn,EP_FUSE_MIN=lo,EP_FUSE_MAX=hi)
"""+a)
 a=" elif tag.startswith('graph-small-'):"
 s=s.replace(a,""" elif tag.startswith('graph-small-rt'):
  overlay('align-dynamic',['local_align.py','build-local-align.py','build-dynamic-kernels.py','data/align-dynamic.patch']);env['EP_ALIGN_MAX']=tag.removeprefix('graph-small-rt')
"""+a)
 p.write_text(s)

