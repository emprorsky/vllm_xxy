"""Keep TP-replicated attention input and reproduce each original TP half's EP rounding."""
from pathlib import Path
import subprocess,difflib
root=Path.cwd();src=root/'full-experts'/'vllm';dst=root/'dup-input'/'vllm';dst.parent.mkdir(exist_ok=True)
if not dst.exists():subprocess.run(['cp','-as',str(src),str(dst)],check=True)
patch=[]
def save(rel,old,s):
 assert s!=old;f=dst/rel;t=f.with_suffix('.new');t.write_text(s);t.replace(f)
 patch.append(''.join(difflib.unified_diff(old.splitlines(True),s.splitlines(True),fromfile='a/'+rel,tofile='b/'+rel)))
rel='model_executor/models/qwen3_moe.py';s0=(src/rel).read_text()
a=s0.index('    def forward(self, hidden_states: torch.Tensor)',s0.index('class Qwen3MoeSparseMoeBlock'));z=s0.index('class Qwen3MoeAttention',a)
b=s0[a:z];a1='        if self.is_sequence_parallel:\n            hidden_states = sequence_parallel_chunk(hidden_states)';assert a1 in b;b=b.replace(a1,'')
a2=b.index('        if self.is_sequence_parallel:');e=b.index('        # return to 1d',a2)
b=b[:a2]+b[e:];save(rel,s0,s0[:a]+b+s0[z:])
rel='model_executor/layers/fused_moe/experts/replicate_tree.py';s0=(src/rel).read_text()
a=s0.index('    if CODE==99999');z=s0.index('    tl.store(',a)
expr=s0[a:z];sum_fn='@triton.jit\ndef _rounded(v0,v1,v2,v3,CODE:tl.constexpr):\n'+expr+'    return out\n'
a=s0.index('@triton.jit\ndef reduce_parts');z=s0.index('def apply(',a)
k=s0[a:z];k=k.replace('def reduce_parts(X,IDS,Y,H:tl.constexpr,CODE:tl.constexpr,B:tl.constexpr):','def reduce_two_owners(X,IDS,Y,H:tl.constexpr,C0:tl.constexpr,C1:tl.constexpr,HALF,B:tl.constexpr):')
k=k.replace(expr,'    out=tl.where(m<HALF,_rounded(v0,v1,v2,v3,C0),_rounded(v0,v1,v2,v3,C1))\n')
s=s0[:a]+sum_fn+k+"""def apply(x,y,ids):
    from vllm.distributed import get_ep_group
    rank=get_ep_group().rank_in_group;pair=rank//2*2;s=sizes();m=x.size(0)
    c0=99999 if s is None else select(pair,*s)
    c1=99999 if s is None else select(pair+1,*s)
    reduce_two_owners[(m,triton.cdiv(x.size(2),256))](x,ids,y,x.size(2),c0,c1,(m+1)//2,256,num_warps=4)
"""
save(rel,s0,s);(root/'dup_sum_probe_impl.py').write_text(s)
(root/'data/duplicate-input.patch').write_text('\n'.join(patch))

