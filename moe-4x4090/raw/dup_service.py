import os,sys,subprocess,json,statistics as st
from pathlib import Path
from registry import spec
d=Path('data');g=spec('graph-repfix-tree-8');out=[]
for i,group in enumerate(['dup','base','base','dup']):
 tag=f'dup-input-{i}-{group}';env={**os.environ,**g['env']}
 if group=='dup':env['EP_OBS_PATH']=str(Path('dup-input').resolve())
 with Path('logs',f'trial-{tag}.log').open('w') as log:
  rc=subprocess.run([sys.executable,'serve_batch.py',tag,'A','tune-client.sh','--timeout','200'],env=env,stdout=log,stderr=subprocess.STDOUT)
 if rc.returncode:continue
 arr=[]
 for r in [0,1]:
  a=f'graph-A-dp{r}';b=f'{tag}-dp{r}';subprocess.run([sys.executable,'check_accuracy.py',a,b],check=True)
  arr.append(json.loads((d/f'accuracy-{a}-{b}.json').read_text())['exact_requests'])
 qs=[json.loads(f.read_text()) for f in d.glob(f'replay-{tag}-dev-main-mixed-*.json')];dec=[json.loads(f.read_text()) for f in d.glob(f'replay-{tag}-dev-decode-mixed-*.json')]
 out.append(dict(tag=tag,mode=group,tps=st.median(x['total_tps'] for x in qs),decode=st.median(x['total_tps'] for x in dec),p95=st.median(x['ttft_p95_ms'] for x in qs),correct=arr))
 (d/'duplicate-input-abba.json').write_text(json.dumps(out,indent=2))
 if i==0 and arr!=[16,16]:break

