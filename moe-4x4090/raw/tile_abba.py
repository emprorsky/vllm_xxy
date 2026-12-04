import json,sys,os,subprocess,statistics as st
from pathlib import Path
from registry import spec
d=Path('data');s=spec('graph-repfix-tree-8');res=[]
for i,group in enumerate(('default','tuned','tuned','default')):
 tag=f'tree-tiles-{i}-{group}';env=s['env'].copy()
 if group=='tuned':env['EP_OBS_PATH']=str(Path('reduce-tile-overlay').resolve())
 with Path(f'logs/trial-{tag}.log').open('w') as log:
  rc=subprocess.run([sys.executable,'serve_batch.py',tag,'A','tune-client.sh','--timeout','210'],env={**os.environ,**env},stdout=log,stderr=subprocess.STDOUT)
 if rc.returncode:continue
 vals=[json.loads(p.read_text()) for p in d.glob(f'replay-{tag}-dev-main-mixed-*.json')]
 acc=[]
 for r in (0,1):
  a=f'graph-A-dp{r}';b=f'{tag}-dp{r}';subprocess.run([sys.executable,'check_accuracy.py',a,b],check=True);acc.append(json.loads((d/f'accuracy-{a}-{b}.json').read_text())['exact_requests'])
 res.append(dict(tag=tag,group=group,tps=st.median(v['total_tps'] for v in vals),p95=st.median(v['ttft_p95_ms'] for v in vals),correct=acc,errors=sum(v['errors'] for v in vals)))
 (d/'reduce-tile-abba.json').write_text(json.dumps(res,indent=2))

