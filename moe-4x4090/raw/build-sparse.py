from pathlib import Path
import subprocess,difflib
src=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm');root=Path('sparse-act/vllm');root.parent.mkdir(exist_ok=True)
if not root.exists():subprocess.run(['cp','-as',str(src),str(root)],check=True)
r=Path('model_executor/layers/fused_moe/experts/triton_moe.py');s=(src/r).read_text();a='            self.activation(\n                activation, intermediate_cache2, intermediate_cache1.view(-1, N)\n            )';assert s.count(a)==1
new="""            import os
            if (skip_invalid and self.quant_dtype is None
                and self.activation_config.clamp_limit is None and activation == MoEActivation.SILU
                and hidden_states.dtype == torch.bfloat16 and N == 1536 and top_k_num == 8
                and num_tokens >= int(os.environ['EP_SPARSE_MIN']) and not use_sorted_a):
                from vllm.model_executor.layers.fused_moe.experts import sparse_swiglu
                if not getattr(self, '_sparse_seen', False):
                    self._sparse_seen = True
                    logger.info("EP4 sparse SwiGLU hit M=%s", num_tokens)
                sparse_swiglu.apply(intermediate_cache1.view(-1,N), intermediate_cache2, topk_ids, expert_map)
            else:
                self.activation(activation, intermediate_cache2, intermediate_cache1.view(-1,N))
"""
edit=s.replace(a,new)
if 'logger = ' not in s:
 edit=edit.replace('            import os\n            if (skip_invalid','            import os\n            from vllm.logger import init_logger\n            logger = init_logger(__name__)\n            if (skip_invalid')
f=root/r;t=f.with_suffix('.new');t.write_text(edit);t.replace(f);(root/r.parent/'sparse_swiglu.py').write_text(Path('sparse_swiglu.py').read_text())
Path('data/sparse-swiglu.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),edit.splitlines(True),fromfile=str(r),tofile=str(r))))
p=Path('registry.py');s=p.read_text();a=" elif tag=='graph-local-chunk':"
if 'graph-sparse-' not in s:
 s=s.replace(a," elif tag.startswith('graph-sparse-'):\n  overlay('sparse-act',['sparse_swiglu.py','build-sparse.py']);env['EP_SPARSE_MIN']=str(int(tag.rsplit('-',1)[-1]))\n"+a)
 s=s.replace('def active(tag):',"def active(tag):\n if tag.startswith('graph-sparse-'):\n  f=root/'logs'/f'server-{tag}.log';return f.exists() and 'EP4 sparse SwiGLU hit' in f.read_text(errors='replace')")
 p.write_text(s)

