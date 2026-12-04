from pathlib import Path
import subprocess,difflib
src=Path('routeep/mini_ep').resolve();dst=Path('author-sm89-v2/mini_ep');dst.parent.mkdir(exist_ok=True)
if not dst.exists():subprocess.run(['cp','-as',str(src),str(dst)],check=True)
r=Path('integration/runner.py');p=dst/r;t=p.with_suffix('.new');t.write_bytes((Path('author-sm89/mini_ep')/r).read_bytes());t.replace(p)
r=Path('kernels/grouped_gemm/triton_impl.py');s=(src/r).read_text();a='        return bm, bn, _BF16_BLOCK_K, warps, stages';assert s.count(a)==1
new="""        if rows > 16384 and torch.cuda.get_device_capability() == (8,9):
            # Keep the row tile used by the device plan; reduce shared-memory staging.
            bn = min(bn,64 if fused_swiglu else 128)
            stages = min(stages,2)
"""
s1=s.replace(a,new+a);p=dst/r;t=p.with_suffix('.new');t.write_text(s1);t.replace(p)
Path('data/course-sm89-tiles.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),s1.splitlines(True),fromfile=str(r),tofile=str(r))))

