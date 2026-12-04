import json,statistics,hashlib
from pathlib import Path
from vllm.model_executor.layers.fused_moe.fused_moe import get_default_config
p=Path('data');recommend={}
for rank in range(4):
 phase=[json.loads((p/f'micro-{s}-{rank}.json').read_text()) for s in ['screen','repeat']]
 for m in sorted({r['m'] for r in phase[0]}):
  rows=[{r['name']:r for r in v if r['m']==m and r.get('qualified') and 'us' in r} for v in phase]
  a=[statistics.median([x[t]['us'] for t in ['A','A_repeat']]) for x in rows]
  noise=max(abs(x['A_repeat']['us']/x['A']['us']-1) for x in rows)
  choices=[]
  for key in sorted(rows[0].keys()&rows[1].keys()-{'A','A_repeat'}):
   pair=[x[key] for x in rows];gains=[aa/r['us']-1 for aa,r in zip(a,pair)]
   if min(gains) < max(.025,noise) or max(r['max_abs'] for r in pair)>0:continue
   choices.append((min(gains),key,pair[0]['config']))
  if choices:
   gain,name,config=max(choices);recommend[m]=dict(gain=gain,name=name,config=config,noise=noise)
(p/'tile-selection.json').write_text(json.dumps(recommend,indent=2))
def default(m):return get_default_config(m,32,768,2048,8,None,None)
for region in ['all','prefill','decode']:
 table={};previous=None;last=None
 for m in range(1,4097):
  cfg=default(m)
  if recommend and (region=='all' or (region=='prefill' and m>32) or (region=='decode' and m<=32)):
   n=min(recommend,key=lambda x:abs(x-m))
   if abs(n-m)<=.35*n:
    # Only the single winning field overrides that M's normal heuristic.
    field=recommend[n]['name'].split('=')[0];cfg={**cfg,field:recommend[n]['config'][field]}
  if cfg!=previous:
   if last is not None:table[last]=previous
   table[m]=cfg;previous=cfg
  last=m
 table[last]=previous;d=p/('tiles-'+region);d.mkdir(exist_ok=True)
 (d/'E=32,N=768,device_name=NVIDIA_GeForce_RTX_4090.json').write_text(json.dumps(table,indent=2))
print(recommend)

