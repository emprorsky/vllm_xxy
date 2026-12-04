from pathlib import Path
import json,numpy as np
def nnls(X,y):
    # Seven independent terms: enumerate active sets, solve each least-squares system.
    best=float('inf');coef=np.zeros(X.shape[1])
    for mask in range(1,1 << X.shape[1]):
        pos=[i for i in range(X.shape[1]) if mask >> i & 1]
        weights=np.linalg.lstsq(X[:,pos],y,rcond=None)[0]
        if np.min(weights)<-1e-9:continue
        trial=np.zeros(X.shape[1]);trial[pos]=np.maximum(weights,0)
        err=np.linalg.norm(X@trial-y)
        if err<best:best,coef=err,trial
    return coef,best
d=Path('data');z=[v for f in sorted(d.glob('expert-cost-rank*.json')) for v in json.loads(f.read_text())]
assert len(z)==448
def atom(c):return np.stack([c,(c>0).astype(float),(c+7)//8,(c+15)//16,(c+31)//32,(c+63)//64],axis=-1)
coef={};report={}
for m in (128,256):
 sets=[]
 for split in ('fit','dev'):
  rows=[r for r in z if r['split']==split and r['m']==m];X=np.array([np.r_[1,atom(np.array(r['counts'])).sum(0)] for r in rows]);y=np.array([r['us'] for r in rows]);sets.append((X,y))
 X,y=sets[0];beta,_=nnls(X,y);coef[m]=beta
 Xv,yv=sets[1];pred=Xv@beta;naive=Xv@np.r_[np.linalg.lstsq(X[:,:2],y,rcond=None)[0],np.zeros(5)]
 report[m]=dict(fit=len(y),dev=len(yv),coeff=beta.tolist(),median_dev_us=float(np.median(yv)),mae=float(np.abs(yv-pred).mean()),r2=float(1-((yv-pred)**2).sum()/((yv-yv.mean())**2).sum()),count_only_mae=float(np.abs(yv-naive).mean()))
# Existing fixed-size exchange search can optimize any additive per-expert cost matrix.
s=Path('build_layouts.py').read_text();lib={'np':np};exec(s[s.index('def greedy('):s.index('fit=load_counts')].replace('best=cost','best=cost').replace('cost=int(scores[ix])','cost=float(scores[ix])'),lib)
def inputs(split):
 f=np.load(d/f'route-routes01-{split}.npz');q=[f[k] for k in sorted(f.files,key=int)];raw=[];cost=[]
 for i in range(0,len(q),4):
  wave=np.concatenate(q[i:i+4])
  for m in (128,256):
   if len(wave)<m:continue
   for start in list(range(0,len(wave)-m+1,m))[:2]:
    rows=wave[start:start+m];counts=np.stack([np.bincount(rows[:,l].ravel(),minlength=128) for l in range(8)]);raw.append(counts);cost.append(atom(counts)@coef[m][1:])
 return np.stack(raw),np.stack(cost)
train,tc=inputs('fit');dev,dc=inputs('dev');layouts={k:[] for k in ('CostCount','CostTime')};scores=[]
for l in range(8):
 for name,criterion in [('CostCount',train),('CostTime',tc)]:
  h=criterion[:,l,:];own=lib['greedy'](h) if name=='CostCount' else lib['greedy'](np.rint(h*1000).astype(np.int64));own,hist=lib['optimize'](h,own)
  slots=np.concatenate([np.flatnonzero(own==r) for r in range(4)]);layouts[name].append(slots.tolist())
  scores.append(dict(layout=name,layer=l,dev_count=float(lib['byrank'](dev[:,l],own).max(1).mean()),estimated_us_varying_part=float(lib['byrank'](dc[:,l],own).max(1).mean()),swaps=len(hist)))
for k,x in layouts.items():(d/f'layout-{k}.json').write_text(json.dumps(x))
(d/'expert-cost-model.json').write_text(json.dumps(dict(quality=report,features=['intercept','branch_count','active_experts','ceil_8','ceil_16','ceil_32','ceil_64'],fit_windows=len(train),dev_windows=len(dev),scores=scores,layout_equal=layouts['CostCount']==layouts['CostTime']),indent=2))

