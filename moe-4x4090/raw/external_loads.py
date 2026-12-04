"""Repeat fixed, untuned profiles in reverse orders on development domain shifts."""
import sys,os,subprocess,json,time,statistics as st
from pathlib import Path
root=Path.cwd();d=root/'data';key=sys.argv[1];freeze=json.loads((d/f'frozen-{key}.json').read_text())
profiles=freeze['groups'];orders=[['A','B','W'],['W','B','A']];stats={}
for j,order in enumerate(orders):
 for g in order:
  t=f'xval-{key}-{j}-{g}';profile=profiles[g];meta=d/f'service-{t}.json'
  if not meta.exists() or not json.loads(meta.read_text()).get('client_ok'):
   if time.time()+110>int(os.environ['EP_STOP_EPOCH']):raise SystemExit(7)
   with (root/'logs'/f'trial-{t}.log').open('w') as f:
    subprocess.run([sys.executable,'serve_batch.py',t,profile['config'],'cross-client.sh'],env={**os.environ,**profile['env']},stdout=f,stderr=subprocess.STDOUT,check=True)
  for m,dom in [('main','code'),('main','math'),('main','shuffled'),('decode','mixed')]:
   xs=[json.loads(f.read_text()) for f in d.glob(f'replay-{t}-dev-{m}-{dom}-*.json')];assert len(xs)==3 and all(v['errors']==0 for v in xs)
   import numpy as np
   sec=sum(o['elapsed_s'] for o in xs);tt=[r['first_s']*1000 for o in xs for r in o['rows']]
   stats.setdefault(m+'-'+dom,{}).setdefault(g,[]).append(dict(boot=j,total_tps=sum(x['inputs']+x['outputs'] for x in xs)/sec,output_tps=sum(x['outputs'] for x in xs)/sec,p95_ms=float(np.percentile(tt,95)),requests=sum(x['ok'] for x in xs),errors=sum(x['errors'] for x in xs)))
  (d/f'xval-{key}.json').write_text(json.dumps(stats,indent=2))
print(key,{load:{g:round(st.median(x['total_tps'] for x in lis)) for g,lis in allg.items()} for load,allg in stats.items()})

