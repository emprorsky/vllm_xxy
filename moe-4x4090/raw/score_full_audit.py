import json,sys
from pathlib import Path
d=Path('data');t=sys.argv[1];ref={}
for f in d.glob('loaded-weights-A-rank*.json'):
 for x in json.loads(f.read_text()):ref[x['l'],x['e'],x['p']]=x['sha']
assert len(ref)==2048
owns={};bad=[];n=0
for rank in range(4):
 xs=json.loads((d/f'full-shards-{t}-r{rank}.json').read_text())
 for x in xs:
  k=x['layer'],x['expert'],x['name'];owns.setdefault(k,[]).append(rank);n+=1
  if x['sha']!=ref.get(k):bad.append((rank,*k))
rec=dict(projections=n,unique=len(owns),missing=len(ref.keys()-owns.keys()),wrong=len(bad),first_bad=bad[:8],four_copies=sum(set(r)=={0,1,2,3} and len(r)==4 for r in owns.values()))
(d/f'{t}-hashes.json').write_text(json.dumps(rec,indent=2));print(rec);assert n==8192 and rec['unique']==rec['four_copies']==2048 and not bad

