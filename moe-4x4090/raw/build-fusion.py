from pathlib import Path
import subprocess,difflib
base=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm');dst=Path('fused-act/vllm');dst.parent.mkdir(exist_ok=True)
if not dst.exists():subprocess.run(['cp','-as',str(base),str(dst)],check=True)
r=Path('model_executor/layers/fused_moe/experts/triton_moe.py');s=(base/r).read_text();a='        def _base_w13_fn():\n'
assert s.count(a)==1
ins="""        import os
        use_fused_gate = (
            lora_context is None and not use_sorted_a and not weight_in_gemm1
            and skip_invalid and sorted_token_ids is not None and self.quant_dtype is None
            and self.w1_bias is None and self.activation_config.clamp_limit is None
            and activation == MoEActivation.SILU and hidden_states.dtype == w1.dtype == torch.bfloat16
            and w1.is_contiguous() and tuple(w1.shape[1:]) == (1536,2048) and top_k_num==8
            and int(os.environ['EP_FUSE_MIN']) <= num_tokens <= int(os.environ['EP_FUSE_MAX'])
        )
        def _base_w13_fn():
            if use_fused_gate:
                from vllm.model_executor.layers.fused_moe.experts import fused_gate_up
                from vllm.logger import init_logger
                if not getattr(self,'_fused_gate_seen',False):
                    self._fused_gate_seen=True
                    init_logger(__name__).info("EP4 fused gate/up SwiGLU hit M=%s",num_tokens)
                fused_gate_up.apply(hidden_states,w1,intermediate_cache2,sorted_token_ids,expert_ids,num_tokens_post_padded,config,int(os.environ['EP_FUSE_BN']))
                return
"""
s1=s.replace(a,ins);a='        # Fuse SiLU+Mul + FP8 block quantize into a single kernel';i=s1.index(a);j=s1.index('        if use_sorted_a:',i);s1=s1[:j]+s1[j:].replace('        if use_sorted_a:', '        if use_fused_gate:\n            qintermediate_cache2=intermediate_cache2\n        elif use_sorted_a:',1)
f=dst/r;t=f.with_suffix('.new');t.write_text(s1);t.replace(f);(dst/r.parent/'fused_gate_up.py').write_text(Path('fused_gate_up.py').read_text())
Path('data/fused-gate-up.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),s1.splitlines(True),fromfile=str(r),tofile=str(r))))
p=Path('registry.py');s=p.read_text();a=" elif tag=='graph-local-chunk':"
if 'graph-fusion-' not in s:
 s=s.replace(a,""" elif tag.startswith('graph-fusion-'):
  bn,lo,hi=tag.removeprefix('graph-fusion-').split('-')
  overlay('fused-act',['fused_gate_up.py','build-fusion.py']);env.update(EP_FUSE_BN=bn,EP_FUSE_MIN=lo,EP_FUSE_MAX=hi)
"""+a)
 s=s.replace('def active(tag):',"def active(tag):\n if tag.startswith('graph-fusion-'):\n  f=root/'logs'/f'server-{tag}.log';return f.exists() and 'EP4 fused gate/up SwiGLU hit' in f.read_text(errors='replace')")
 p.write_text(s)

