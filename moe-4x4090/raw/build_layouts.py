"""Fit C and D on native per-token route IDs. Evaluate proxy on separate development rows."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('tag');a=p.parse_args();out=Path('data')
def load_counts(split):
 archive=np.load(out/f'route-{a.tag}-{split}.npz',allow_pickle=False)
 rows=json.loads((out/f'tokens-{split}.json').read_text())
 hist=[]
 for i,row in enumerate(rows):
  ids=archive[str(i)];assert ids.shape==(len(row['tokens'])+7,8,8)
  cnt=np.stack([np.bincount(ids[:,l].ravel(),minlength=128) for l in range(8)])
  assert np.all(cnt.sum(1)==ids.shape[0]*8)
  hist.append(cnt)
 # Actual client calibration waves have four requests, independent of engine microbatch scheduling.
 return np.stack(hist).reshape(-1,4,8,128).sum(1)
def greedy(h):
 owner=np.zeros(128,dtype=int);loads=np.zeros(4,dtype=int);used=np.zeros(4,dtype=int)
 for expert in np.argsort(-h.sum(0),kind='stable'):
  rank=min((i for i in range(4) if used[i]<32),key=lambda i:(loads[i],used[i],i))
  owner[expert]=rank;used[rank]+=1;loads[rank]+=h[:,expert].sum()
 return owner
def byrank(h,m):return np.stack([h[:,m==r].sum(1) for r in range(4)],1)
def optimize(h,owner,steps=32):
 owner=owner.copy();trace=[]
 for _ in range(steps):
  load=byrank(h,owner);best=load.max(1).sum();swap=None
  for r in range(4):
   left=np.flatnonzero(owner==r)
   for s in range(r+1,4):
    right=np.flatnonzero(owner==s);other=load[:,[i for i in range(4) if i not in (r,s)]].max(1)
    delta=h[:,right][:,None,:]-h[:,left][:,:,None]
    scores=np.maximum(other[:,None,None],np.maximum(load[:,r,None,None]+delta,load[:,s,None,None]-delta)).sum(0)
    ix=np.unravel_index(scores.argmin(),scores.shape);cost=int(scores[ix])
    if cost<best:best=cost;swap=(left[ix[0]],right[ix[1]])
  if swap is None:break
  i,j=swap;owner[i],owner[j]=owner[j],owner[i];trace.append(dict(i=int(i),j=int(j),objective=int(best)))
 return owner,trace
fit=load_counts('fit');dev=load_counts('dev');layouts={g:[] for g in ['A','C','D']};scores=[];history=[]
for l in range(8):
 c=greedy(fit[:,l]);d,steps=optimize(fit[:,l],c);history.append(steps)
 for k,owner in [('A',np.arange(128)//32),('C',c),('D',d)]:
  slots=np.concatenate([np.flatnonzero(owner==r) for r in range(4)])
  assert np.array_equal(np.sort(slots),np.arange(128)) and np.all(np.bincount(owner)==32)
  layouts[k].append(slots.tolist())
  for split,mat in [('fit',fit[:,l]),('dev',dev[:,l])]:
   loads=byrank(mat,owner);scores.append(dict(group=k,layer=l,split=split,busiest_mean=float(loads.max(1).mean()),imbalance=float((loads.max(1)/loads.mean(1)).mean())))
for k,m in layouts.items():
 path=out/f'layout-{k}.json';path.write_text(json.dumps(m));print(k,hashlib.sha256(path.read_bytes()).hexdigest())
(out/'layout-scores.json').write_text(json.dumps(scores,indent=2));(out/'swap-trace.json').write_text(json.dumps(history))

