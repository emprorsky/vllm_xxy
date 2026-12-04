import json,statistics as st
from pathlib import Path
d=Path('data');pool={}
for f in d.glob('protocol-*-rank*.json'):
 t=f.stem.split('-')[1];r=int(f.stem.split('rank')[1]);rs=json.loads(f.read_text())
 for x in rs:pool.setdefault(t,{}).setdefault((x['a'],x['b'],x['repeat']),{})[r]=x['samples_us']
def score(v):return st.median(max(x) for x in zip(*[v[r] for r in range(4)]))
scores={g:{k:score(v) for k,v in table.items() if len(v)==4} for g,table in pool.items()}
valid={g:table for g,table in scores.items() if len(table)==28};assert 'base' in valid and 'repeat' in valid
base={k:st.median((v,valid['repeat'][k])) for k,v in valid['base'].items()};out={}
for g,vs in valid.items():
 gain=[base[k]/v-1 for k,v in vs.items()];out[g]=dict(median_relative=st.median(gain),positive=sum(v>0 for v in gain),shape_count=len(gain),per_shape={str(k):v for k,v in zip(vs,gain)})
noise=st.median(abs(valid['base'][k]/valid['repeat'][k]-1) for k in base)
order=sorted([g for g in valid if g not in ('base','repeat')],key=lambda t:out[t]['median_relative'],reverse=True)
result=dict(median_AA_absolute_noise=noise,shortlist=order[:2],scores=out,method='2 orientations x 14 shapes, max each 4 ranks, median 9 CUDA-event samples. Two best tested in real service even if below A/A.')
(d/'protocol-selection.json').write_text(json.dumps(result,indent=2));print(noise,[(g,out[g]['median_relative']) for g in order])

