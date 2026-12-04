"""Retain gains reproduced across opposite orientations on the slowest EP rank."""
import json,statistics as st,math
from pathlib import Path
p=Path('data');by={}
for r in range(4):
 vals=json.loads((p/f'comm-screen-rank{r}.json').read_text())
 for v in vals:by.setdefault((v['a'],v['b'],v['repeat'],v['mode']),{})[r]=v['samples_us']
scores={}
for key,rs in by.items():
 assert len(rs)==4
 scores[key]=st.median(max(z) for z in zip(*[rs[r] for r in range(4)]))
table={};lines=[]
for a,b in sorted({k[:2] for k in by}):
 nat=[st.median([scores[a,b,q,n] for n in ['native','native2']]) for q in range(2)]
 aa=max(abs(scores[a,b,q,'native']/scores[a,b,q,'native2']-1) for q in range(2))
 scores_by={k:[nat[q]/scores[a,b,q,k]-1 for q in range(2)] for k in ['variable','pad','metadata']}
 winner=max(scores_by,key=lambda k:min(scores_by[k]))
 if min(scores_by[winner])<max(.06,aa):winner='native'
 k=str(a)+','+str(b);table[k]=winner;lines.append(dict(a=a,b=b,baseline_us=nat,noise=aa,gains=scores_by,pick=winner))
(p/'comm-policy.json').write_text(json.dumps(table,indent=2));(p/'comm-policy-evidence.json').write_text(json.dumps(lines,indent=2));print(table)

