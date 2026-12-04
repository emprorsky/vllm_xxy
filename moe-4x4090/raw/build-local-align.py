from pathlib import Path
import subprocess,difflib
base=Path('/root/autodl-tmp/miniep1/stage1-20261204-0437/vllm-d7964f956acf9e871cd763fcac22d269647f820f/vllm');dst=Path('local-align/vllm');dst.parent.mkdir(exist_ok=True)
if not dst.exists():subprocess.run(['cp','-as',str(base),str(dst)],check=True)
r=Path('model_executor/layers/fused_moe/experts/triton_moe.py');s=(base/r).read_text();a=s.index('        sorted_token_ids, expert_ids, num_tokens_post_padded = (',s.index('        num_align_experts = w1.shape[0]'));b=s.index('        from vllm.model_executor.layers.fused_moe import get_config',a)
old=s[a:b].rstrip()
new="""        import os
        if (skip_invalid and 0 < num_tokens <= int(os.environ['EP_ALIGN_MAX'])
            and hidden_states.dtype == torch.bfloat16 and self.quant_dtype is None
            and num_align_experts == 128 and w1.shape[0] == 32 and top_k_num == 8
            and topk_ids.is_contiguous()):
            from vllm.model_executor.layers.fused_moe.experts import local_align
            if not getattr(self,'_align_seen',False):
                self._align_seen=True
                from vllm.logger import init_logger
                init_logger(__name__).info("EP4 local assignment hit M=%s BM=%s",num_tokens,config['BLOCK_SIZE_M'])
            sorted_token_ids, expert_ids, num_tokens_post_padded = local_align.assign(topk_ids,expert_map,config['BLOCK_SIZE_M'])
        else:
"""+'\n'.join('    '+z for z in old.splitlines())+'\n\n'
edit=s[:a]+new+s[b:];f=dst/r;t=f.with_suffix('.new');t.write_text(edit);t.replace(f);(dst/r.parent/'local_align.py').write_text(Path('local_align.py').read_text())
Path('data/local-align.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),edit.splitlines(True),fromfile=str(r),tofile=str(r))))
p=Path('registry.py');s=p.read_text();a=" elif tag=='graph-local-chunk':"
if 'graph-small-' not in s:
 s=s.replace(a," elif tag.startswith('graph-small-'):\n  overlay('local-align',['local_align.py','build-local-align.py']);env['EP_ALIGN_MAX']=str(int(tag.rsplit('-',1)[-1]))\n"+a)
 s=s.replace('def active(tag):',"def active(tag):\n if tag.startswith('graph-small-'):\n  f=root/'logs'/f'server-{tag}.log';return f.exists() and 'EP4 local assignment hit' in f.read_text(errors='replace')")
 p.write_text(s)

