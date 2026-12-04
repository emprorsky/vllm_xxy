import sys,os,json,subprocess,statistics as st
from pathlib import Path
d=Path('data');out=[]
for name in ('CostCount','CostTime'):
 tag='cost-layout-'+name
 with Path('logs',f'trial-{tag}.log').open('w') as log:
  rc=subprocess.run([sys.executable,'serve_batch.py',tag,name,'tune-client.sh','--timeout','205'],env={**os.environ,'EP_GRAPHS':'default'},stdout=log,stderr=subprocess.STDOUT)
 if rc.returncode:continue
 checks=[]
 for rank in [0,1]:
  a=f'graph-A-dp{rank}';b=f'{tag}-dp{rank}';subprocess.run([sys.executable,'check_accuracy.py',a,b],check=True);checks.append(json.loads((d/f'accuracy-{a}-{b}.json').read_text())['exact_requests'])
 qs=[json.loads(f.read_text()) for f in d.glob(f'replay-{tag}-dev-main-mixed-*.json')]
 out.append(dict(layout=name,tps=st.median(x['total_tps'] for x in qs),p95=st.median(x['ttft_p95_ms'] for x in qs),correct=checks,errors=sum(x['errors'] for x in qs)))
 (d/'expert-cost-service.json').write_text(json.dumps(out,indent=2))

