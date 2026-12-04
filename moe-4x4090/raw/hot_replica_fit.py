"""Estimate the local-only opportunity, given a fitted expert cache and real routes."""
import hashlib,json,numpy as np
from pathlib import Path
d=Path('data')
def routes(split):
 p=d/f'route-routes01-{split}.npz';f=np.load(p,allow_pickle=False)
 v=np.concatenate([f[k] for k in sorted(f.files,key=int)],axis=0).astype(np.int16)
 assert v.shape[1:]==(8,8)
 return v,hashlib.sha256(p.read_bytes()).hexdigest()
fit,sh1=routes('fit');dev,sh2=routes('dev');rows=[]
for extra in [0,4,8,16,32,48,64,80,96]:
 observed=[]
 for layer in range(8):
  heat=np.bincount(fit[:,layer,:].ravel(),minlength=128)
  for rank in range(4):
   owner=(np.arange(128)//32)==rank;remote=np.flatnonzero(~owner);hot=remote[np.argsort(-heat[remote],kind='stable')[:extra]]
   have=owner.copy();have[hot]=True
   token=have[dev[:,layer,:]]
   observed.append(dict(layer=layer,rank=rank,expert_fraction=float(token.mean()),all_local_fraction=float(token.all(axis=1).mean())))
 rows.append(dict(extra=extra,weight_mib_per_gpu=extra*8*2048*768*3*2/1024**2,mean_local_branches=float(np.mean([v['expert_fraction'] for v in observed])),mean_all_local_tokens=float(np.mean([v['all_local_fraction'] for v in observed])),per_layer_rank=observed))
(d/'hot-replica-opportunity.json').write_text(json.dumps(dict(fit_sha=sh1,dev_sha=sh2,fit_token_sites=len(fit),dev_token_sites=len(dev),method='average over all four possible origin ranks; availability alone; excludes dispatch/queue/kernel time',rows=rows),indent=2))

