import argparse,json,statistics as st,glob
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('split');a=p.parse_args();key=a.split;d=Path('data');freeze=json.loads((d/f'frozen-{key}.json').read_text());groups=freeze['groups'];rounds={}
expected_rows=json.loads((d/f'tokens-{key}.json').read_text())
for g in groups:
 out=[]
 for r in range(5):
  fs=sorted(d.glob(f'replay-{key}-{r}-{g}-{key}-main-mixed-*.json'));assert len(fs)==3,(r,g,len(fs))
  vals=[json.loads(f.read_text()) for f in fs]
  ids=[tuple(row['id'] for row in v['rows']) for v in vals];assert len(set(ids))==1
  assert ids[0]==tuple(x['id'] for x in expected_rows)
  assert all(all(rr['input']==len(src['tokens'][:512]) and rr['success'] and len(rr['output_ids'])==8 for rr,src in zip(v['rows'],expected_rows)) for v in vals)
  assert json.loads((d/f'service-{key}-{r}-{g}.json').read_text())['client_ok']
  expected=freeze['tokens_per_cycle'];assert all(v['inputs']+v['outputs']==expected and v['errors']==0 and v['ok']==freeze['requests'] for v in vals)
  ttfts=[row['first_s']*1000 for v in vals for row in v['rows']];wall=sum(v['elapsed_s'] for v in vals)
  out.append(dict(round=r,tps=3*expected/wall,p95_ms=float(np.percentile(ttfts,95)),p50_ms=float(np.percentile(ttfts,50)),errors=sum(v['errors'] for v in vals),output_tps=sum(v['outputs'] for v in vals)/wall,rps=sum(v['ok'] for v in vals)/wall))
 rounds[g]=out
med={g:{k:st.median(row[k] for row in rows) for k in ['tps','p95_ms','p50_ms','output_tps','rps']} for g,rows in rounds.items()}
baselines=['A','B'] if 'B' in groups and freeze.get('B_active') else ['A']
best=max(baselines,key=lambda k:med[k]['tps']);wins=sum(w['tps']>b['tps'] for w,b in zip(rounds['W'],rounds[best]))
gain=med['W']['tps']/med[best]['tps']-1;p95=med['W']['p95_ms']/med[best]['p95_ms']-1
result=dict(split=key,candidate=freeze['candidate'],best=best,median=med,rounds=rounds,relative_throughput=gain,paired_wins=wins,relative_ttft_p95=p95,correct=freeze['correct'],passed=bool(gain>=.10 and wins>=4 and p95<=.05 and freeze['correct']))
(d/f'confirmed-{key}.json').write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k not in ['median','rounds']})

