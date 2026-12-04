"""Rank-preserving physical expert slots fitted on calibration rows only."""
import os,json,hashlib
import numpy as np
from pathlib import Path
p=Path('data');a=np.load(p/'route-routes01-fit.npz');layouts={k:[] for k in ['SlotHot','SlotPair']};audit=[]
for layer in range(8):
 picks=np.concatenate([a[i][:,layer,:] for i in a.files]);cnt=np.bincount(picks.ravel(),minlength=128);co=np.zeros((128,128),dtype=np.int64)
 for left in range(8):
  for right in range(left+1,8):np.add.at(co,(picks[:,left],picks[:,right]),1);np.add.at(co,(picks[:,right],picks[:,left]),1)
 hot=[];pair=[]
 for r in range(4):
  orig=list(range(32*r,32*r+32));order=sorted(orig,key=lambda e:(-int(cnt[e]),e));hot+=order
  # Place experts selected by the same tokens in nearby physical weight slots.
  ids=[order[0]];left=set(orig)-set(ids)
  while left:
   q=max(left,key=lambda e:(int(co[ids[-1],e]),int(cnt[e]),-e));ids.append(q);left.remove(q)
  pair+=ids
 for name,mp in [('SlotHot',hot),('SlotPair',pair)]:
  assert len(set(mp))==128 and all(i//32==e//32 for i,e in enumerate(mp))
  layouts[name].append(mp);audit.append(dict(group=name,layer=layer,moved_slots=sum(i!=e for i,e in enumerate(mp)),moved_ranks=0,adjacent_cooccurrence=sum(int(co[mp[i],mp[i+1]]) for i in range(127) if i%32!=31),default_adjacent=sum(int(co[i,i+1]) for i in range(127) if i%32!=31)))
for k,v in layouts.items():(p/f'layout-{k}.json').write_text(json.dumps(v))
(p/'slot-audit.json').write_text(json.dumps(audit,indent=2))
p=Path('registry.py');s=p.read_text();a=" elif tag=='graph-local-chunk':"
if 'graph-slot-' not in s:
 s=s.replace(a,""" elif tag.startswith('graph-slot-'):
  conf={'hot':'SlotHot','pair':'SlotPair'}[tag.split('-')[-1]]
  overlay('placement-overlay',['local_slots.py','data/layout-'+conf+'.json','placement-overlay/vllm/model_executor/layers/fused_moe/offline_placement.py'])
  return dict(config=conf,env=env,code=code)
"""+a)
 s=s.replace('def active(tag):',"""def active(tag):
 if tag.startswith('graph-slot-'):
  import json
  fs=list((root/'data').glob('applied-'+tag+'-rank*.jsonl'));return len(fs)==4 and all(len({json.loads(l)['layer'] for l in f.read_text().splitlines()})==8 for f in fs)
""")
 p.write_text(s)

