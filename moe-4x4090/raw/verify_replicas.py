from pathlib import Path
import json
p=Path('data');ref={}
for f in p.glob('loaded-weights-A-rank*.json'):
 for a in json.loads(f.read_text()):ref[a['l'],a['e'],a['p']]=a['sha']
assert len(ref)==2048
vid='rep-weights';maps={};bad=[]
for r in range(4):
 rows=json.loads((p/f'rep-projections-{vid}-rank{r}.json').read_text());assert len(rows)==1024
 for a in rows:
  k=(a['l'],a['e'],a['p']);maps.setdefault(k,[]).append(r)
  if ref.get(k)!=a['sha']:bad.append((r,*k))
coverage={str(pair):sum(owners==pair for owners in maps.values()) for pair in [[0,2],[1,3]]}
out=dict(projections=4096,distinct=len(maps),coverage=coverage,wrong_replica_count=sum(len(v)!=2 for v in maps.values()),missing=len(ref.keys()-maps.keys()),bad_count=len(bad),first_mismatch=bad[:15])
(p/'replica-weight-audit.json').write_text(json.dumps(out,indent=2));print(out)

