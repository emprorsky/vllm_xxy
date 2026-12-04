import sys,json,os,subprocess,time
from pathlib import Path
from registry import spec
t=sys.argv[1];g=spec(t);data=Path('data');meta=data/f'service-{t}.json'
if meta.exists() and json.loads(meta.read_text()).get('client_ok'):raise SystemExit(0)
with Path(f'logs/trial-{t}.log').open('w') as log:
 subprocess.run([sys.executable,'serve_batch.py',t,g['config'],'tune-client.sh','--timeout','450'],stdout=log,stderr=subprocess.STDOUT,env={**os.environ,**g['env']},check=True)
for r in (0,1):subprocess.run([sys.executable,'check_accuracy.py',f'graph-A-dp{r}',f'{t}-dp{r}'],check=True)

