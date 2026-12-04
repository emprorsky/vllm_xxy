from pathlib import Path
import json,statistics as st
p=Path('data');xs={};ref=None
for f in sorted(p.glob('churn-*-*.json')):
 run,kind=f.stem.split('-')[1:];v=json.loads(f.read_text());dig={z['m']:z['sha'] for z in v['rows']};assert all(z['sha']==dig[z['m']] for z in v['rows'])
 if ref is None:ref=dig
 assert ref==dig
 by={i:[z['ms'] for z in v['rows'] if z['rep']==i] for i in [0,1,2]};xs.setdefault(kind,[]).append(dict(run=run,cold_16_total_ms=sum(by[0]),warm_median_ms=st.median(by[1]+by[2]),cubin=v['compiled'],bytes=v['bytes']))
assert len(xs['dynamic'])==len(xs['static'])==2
(p/'churn-summary.json').write_text(json.dumps(dict(groups=xs,exact_shapes=len(ref),paired_order=['static','dynamic','dynamic','static'],prior_common_warmup=True),indent=2));print(xs)

