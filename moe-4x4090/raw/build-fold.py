from pathlib import Path
import subprocess,difflib
src=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm')
d=Path('fold-overlay/vllm');d.parent.mkdir(exist_ok=True)
if not d.exists():subprocess.run(['cp','-as',str(src),str(d)],check=True)
r=Path('model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py');orig=(src/r).read_text();a,b=orig.split('class MoEPrepareAndFinalizeNaiveDPEPMonolithic',1)
k='    def output_is_reduced(self) -> bool:\n        return False';assert a.count(k)==1
a=a.replace(k,k.replace('False','True'))
mark='        with self._comm_region():\n            get_ep_group().combine_into_output('
assert a.count(mark)==1
a=a.replace(mark,"        from vllm.model_executor.layers.fused_moe.prepare_finalize.folded_return import try_write\n        from vllm.distributed import tensor_model_parallel_all_reduce\n        if try_write(out, output, self.is_sequence_parallel):\n            return\n"+mark)
last='                is_sequence_parallel=self.is_sequence_parallel,\n            )'
ix=a.rindex(last)+len(last);a=a[:ix]+'\n        output.copy_(tensor_model_parallel_all_reduce(output))'+a[ix:]
new=a+'class MoEPrepareAndFinalizeNaiveDPEPMonolithic'+b;p=d/r;t=p.with_suffix('.new');t.write_text(new);t.replace(p)
(d/r.parent/'folded_return.py').write_text(Path('folded_return.py').read_text())
Path('data/fold.patch').write_text(''.join(difflib.unified_diff(orig.splitlines(True),new.splitlines(True),fromfile=str(r),tofile=str(r))))

