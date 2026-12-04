from pathlib import Path
import subprocess,difflib
src=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm')
rel=Path('model_executor/models/qwen3_moe.py')
source=(src/rel).read_text()
for name in ['control','miniep']:
 dst=Path('author-'+name)/'vllm';dst.parent.mkdir(exist_ok=True)
 if not dst.exists():subprocess.run(['cp','-as',str(src),str(dst)],check=True)
 a='        self.experts = FusedMoEFactory(';assert source.count(a)==1
 pre='        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False\n'
 if name=='miniep':pre+='        from mini_ep.integration.runner import MiniEPRunner\n'
 edit=source.replace(a,pre+a+('\n            runner_cls=MiniEPRunner,' if name=='miniep' else ''));f=dst/rel;t=f.with_suffix('.new');t.write_text(edit);t.replace(f)
 Path('data/author-'+name+'-host.patch').write_text(''.join(difflib.unified_diff(source.splitlines(True),edit.splitlines(True),fromfile=str(rel),tofile=str(rel))))
s=Path('serve_batch.py').read_text().replace("lock=open('gpu.lock','a')","cmd += ['--no-async-scheduling','--kernel-config',json.dumps({'moe_backend':'triton'})]\nlock=open('gpu.lock','a')").replace("dict(mode=0,cudagraph_mode='FULL_DECODE_ONLY')","dict(mode=0,cudagraph_mode='FULL_DECODE_ONLY',cudagraph_capture_sizes=[1,2,4,8])")
Path('serve_author.py').write_text(s)

