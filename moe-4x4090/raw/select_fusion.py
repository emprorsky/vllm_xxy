import json,statistics as st
from pathlib import Path
d=Path('data');by={};rows=[]
for r in range(4):
 a=json.loads((d/f'fused-gate-rank{r}.json').read_text())
 for v in a:by.setdefault((r,v['m'],v['seed']),{})[str(v['mode'])]=v
assert len(by)==64
for x in [16,32,64]:
 ks=list(sorted(set(k[1] for k in by)));shape={}
 for m in ks:
  bs=[v for k,v in by.items() if k[1]==m]
  rel=[st.median([v['native']['us'],v['native2']['us']])/v[str(x)]['us']-1 for v in bs]
  ok=all(v[str(x)]['exact'] for v in bs);noise=st.median(abs(v['native']['us']/v['native2']['us']-1) for v in bs)
  shape[m]=dict(median=st.median(rel),positive=sum(i>0 for i in rel),exact=ok,noise=noise)
 for lo in range(len(ks)):
  for hi in range(lo,len(ks)):
   sub=ks[lo:hi+1]
   if not all(shape[m]['exact'] for m in sub):continue
   # Benefit over geometric shapes, A/A-adjusted; unseen sizes will be guarded by model checks.
   gain=sum((shape[m]['median']-shape[m]['noise']) for m in sub)/len(ks)
   rows.append(dict(bn=x,lo=sub[0],hi=sub[-1],score=gain,shapes=shape))
rows.sort(key=lambda z:z['score'],reverse=True);selected=[]
if rows:
 selected.append(rows[0])
 for q in rows:
  if q['bn']!=rows[0]['bn'] and (q['lo'],q['hi'])!=(rows[0]['lo'],rows[0]['hi']):selected.append(q);break
(d/'fusion-selection.json').write_text(json.dumps(dict(chosen=selected,eligible_intervals=len(rows),rule='Exact at all sampled ranks/seeds. Rank by sum of gain less A/A noise over range divided by eight shape classes.'),indent=2))
print([(z['bn'],z['lo'],z['hi'],z['score']) for z in selected])

