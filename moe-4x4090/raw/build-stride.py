from pathlib import Path
import subprocess,difflib
src=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm')
out=Path('stride-overlay/vllm');out.parent.mkdir(exist_ok=True)
if not out.exists():subprocess.run(['cp','-as',str(src),str(out)],check=True)
def save(rel,s):
 f=out/rel;t=f.with_suffix('.new');t.write_text(s);t.replace(f)
 return ''.join(difflib.unified_diff((src/rel).read_text().splitlines(True),s.splitlines(True),fromfile=str(rel),tofile=str(rel)))
r=Path('distributed/device_communicators/all2all.py');s=(src/r).read_text();m='        tensors_to_gather = [hidden_states, topk_weights, topk_ids]'
ins="""        import os
        from vllm.distributed.device_communicators import ep4_packet, stride_packet
        if ep4_packet.eligible(hidden_states, topk_weights, topk_ids, extra_tensors, sizes, int(os.environ['EP_STRIDE_LIMIT'])):
            if not getattr(self, '_stride_seen', False):
                self._stride_seen = True
                logger.info("EP4 pitched activation path sizes=%s", sizes)
            return stride_packet.dispatch(dist_group, sizes, hidden_states, topk_weights, topk_ids)
"""
assert s.count(m)==1;patch=save(r,s.replace(m,ins+m))
for name in ['packed_dispatch.py','ep4_packet.py','stride_packet.py']:(out/r.parent/name).write_text(Path(name).read_text())
r=Path('model_executor/layers/fused_moe/experts/triton_moe.py');s=(src/r).read_text();m='        assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"'
ins="""        pitched_qwen_bf16 = (
            hidden_states.dtype == w1.dtype == w2.dtype == torch.bfloat16
            and hidden_states.dim() == 2 and hidden_states.shape[1] == 2048
            and hidden_states.stride() == (2080, 1) and not apply_router_weight_on_input
            and a1q_scale is None and self.quant_dtype is None
        )
        assert hidden_states.is_contiguous() or pitched_qwen_bf16
"""
assert s.count(m)>=1;patch+=save(r,s.replace(m,ins,1))
Path('data/stride-activation.patch').write_text(patch)
p=Path('registry.py');s=p.read_text();anchor=" elif tag=='graph-local-chunk':"
if 'graph-stride-' not in s:
 s=s.replace(anchor," elif tag.startswith('graph-stride-'):\n  overlay('stride-overlay',['stride_packet.py','packed_dispatch.py','build-stride.py','ep4_packet.py']);env['EP_STRIDE_LIMIT']=str(int(tag.rsplit('-',1)[-1]))\n"+anchor)
 s=s.replace("def active(tag):","def active(tag):\n if tag.startswith('graph-stride-'):\n  f=root/'logs'/f'server-{tag}.log';return f.exists() and 'EP4 pitched activation path' in f.read_text(errors='replace')")
 p.write_text(s)

