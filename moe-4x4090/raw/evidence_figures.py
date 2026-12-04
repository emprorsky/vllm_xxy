"""Publish raw tables, heatmaps and a deterministic GPU timeline for the same transaction window."""
from pathlib import Path
import json,gzip,csv,sys,statistics as st
import numpy as np
sys.path.append('/root/miniconda3/lib/python3.12/site-packages')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
d=Path('data');out=Path('reports');out.mkdir(exist_ok=True)
z=np.load(d/'route-routes01-dev.npz');records=[z[k] for k in sorted(z.files,key=int)]
features=[]
for i in range(0,len(records),4):
 a=np.concatenate(records[i:i+4]);features.append(np.stack([np.bincount(a[:,layer].ravel(),minlength=128) for layer in range(8)]))
mat=np.stack(features);arrays={}
for group in ['A','C','D']:
 slots=np.array(json.loads((d/f'layout-{group}.json').read_text())).reshape(8,4,32)
 loads=np.stack([np.stack([mat[:,l,slots[l,r]].sum(axis=-1) for r in range(4)],axis=-1) for l in range(8)],axis=1)
 arrays[group]=loads.mean(axis=0)
with (out/'layer-rank-heat.csv').open('w',newline='') as fs:
 wr=csv.writer(fs);wr.writerow(['layout','layer','ep_rank','mean_routed_branches_per_four_requests'])
 for k,v in arrays.items():
  for l in range(8):
   for r in range(4):wr.writerow([k,l,r,float(v[l,r])])
fig,axs=plt.subplots(1,3,figsize=(9.3,4.1),sharey=True,layout='constrained')
for ax,(k,v) in zip(axs,arrays.items()):
 im=ax.imshow(v,cmap='Blues',vmin=min(x.min() for x in arrays.values()),vmax=max(x.max() for x in arrays.values()),aspect='auto');ax.set(title={'A':'A  Native layout','C':'C  Expert heat','D':'D  Batch-aware'}[k],xlabel='Physical GPU rank',xticks=np.arange(4),yticks=np.arange(8))
 for l in range(8):
  for r in range(4):
   ax.text(r,l,f'{v[l,r]:.0f}',ha='center',va='center',fontsize=8,color='white' if im.norm(v[l,r])>.62 else '#0c2234')
axs[0].set_ylabel('MoE layer');fig.colorbar(im,ax=axs,shrink=.84,label='Mean routed branches per 4 requests');fig.savefig(out/'layer-rank-heat.png',dpi=170);plt.close(fig)
q=json.loads((d/'replay-trace-graph-A-dev-main-mixed-0.json').read_text());start=q['start_epoch']*1e6;end=start+q['elapsed_s']*1e6
span=12000;lo=(start+end-span)/2;hi=lo+span;colors={'NCCL':'#cf5c36','Experts':'#35798a','Attention':'#6f58a5','Other math':'#778795'}
fig,ax=plt.subplots(figsize=(10,3.4),layout='constrained');fs=open(out/'native-timeline.csv','w',newline='');w=csv.writer(fs);w.writerow(['rank','category','start_ms_relative_to_client','end_ms_relative_to_client','name'])
import re
for f in sorted(Path('traces/trace-graph-A').glob('*.gz')):
 r=int(re.search(r'_ep(\d+)_',f.name)[1]);tr=json.load(gzip.open(f));base=tr['baseTimeNanoseconds']/1000
 for ev in tr['traceEvents']:
  if ev.get('cat')!='kernel' or ev.get('ph')!='X':continue
  t=base+ev['ts'];a=max(t,lo);b=min(t+ev['dur'],hi)
  if b<=a:continue
  name=ev['name'];v=name.lower()
  cat='NCCL' if any(x in v for x in ('nccl','allreduce','all_reduce')) else 'Experts' if any(x in v for x in ('moe','marlin','grouped_gemm')) else 'Attention' if any(x in v for x in ('attn','flash')) else 'Other math'
  w.writerow([r,cat,(a-start)/1000,(b-start)/1000,name])
  # Separate communication from local compute; preserve overlaps on each GPU.
  yy=r+(.18 if cat=='NCCL' else -.18);ax.broken_barh([((a-start)/1000,(b-a)/1000)],(yy-.115,.23),facecolors=colors[cat],edgecolors='none')
fs.close();ax.set(yticks=[0,1,2,3],yticklabels=['GPU 0','GPU 1','GPU 2','GPU 3'],xlabel='Milliseconds from first client request',title='Native Graph A  |  center 12 ms of measured client window',xlim=((lo-start)/1000,(hi-start)/1000),ylim=(-.5,3.5))
ax.grid(axis='x',alpha=.2);ax.legend(handles=[Patch(facecolor=v,label=k) for k,v in colors.items()],loc='upper center',bbox_to_anchor=(.5,-.24),ncol=4,frameon=False);fig.savefig(out/'native-timeline.png',dpi=170);plt.close(fig)

