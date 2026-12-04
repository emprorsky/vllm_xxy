import json,statistics as st,subprocess,difflib
from pathlib import Path
d=Path('data');q=[json.loads((d/f'reduce-tile-r{i}.json').read_text()) for i in range(4)]
assert all(len(r)==90 and all(x['bit_exact'] for x in r) for r in q)
train=[1,2,4,8,16,32,64,128,256,512];test=[3,7,14,26,50,97,190,390];from math import log2
keys=sorted({(v['b'],v['w']) for v in q[0]})
def us(m,k):return max(next(v['median_us'] for v in hist if v['m']==m and (v['b'],v['w'])==k) for hist in q)
pick={}
for n in train:
 k=min(keys,key=lambda k:us(n,k));pick[n]=k if us(n,k)<.97*us(n,(256,4)) else (256,4)
hold=[]
for n in test:
 k=pick[min(train,key=lambda m:abs(log2(n/m)))];hold.append(dict(n=n,selection=k,base_us=us(n,(256,4)),new_us=us(n,k)))
(d/'reduce-tile-policy.json').write_text(json.dumps(dict(table=pick,heldout=hold),indent=2))
dst=Path('reduce-tile-overlay/vllm');src=Path('full-experts/vllm').resolve()
dst.parent.mkdir(exist_ok=True)
if not dst.exists():subprocess.run(['cp','-as',str(src),str(dst)],check=True)
rel=Path('model_executor/layers/fused_moe/experts/replicate_tree.py');f=dst/rel;s0=(src/rel).read_text()
a='    reduce_parts[(x.size(0),triton.cdiv(x.size(2),256))](x,ids,y,x.size(2),code,256,num_warps=4)'
s=s0.replace('def apply(x,y,ids):','@lru_cache(512)\ndef _choice(m):\n    from math import log2\n    policy='+repr(pick)+'\n    return policy[min(policy,key=lambda k:abs(log2(max(1,m)/k)))]\ndef apply(x,y,ids):').replace(a,"    b,w=_choice(x.size(0));reduce_parts[(x.size(0),triton.cdiv(x.size(2),b))](x,ids,y,x.size(2),code,b,num_warps=w)")
assert s!=s0 and a not in s
tmp=f.with_suffix('.new');tmp.write_text(s);tmp.replace(f)
(d/'reduce-tile.patch').write_text(''.join(difflib.unified_diff(s0.splitlines(True),s.splitlines(True))))

