import os,json,sys,subprocess,time,re,statistics as st
from pathlib import Path
root=Path.cwd();d=root/'data'
while not (d/'confirmed-H2.json').exists():time.sleep(3)
summary={}
for cap in ['1.30','0.00','1.12','1.48']:
 tag='eplb-roi-'+cap
 with (root/'logs'/('trial-'+tag+'.log')).open('w') as log:
  cp=subprocess.run([sys.executable,'serve_batch.py',tag,'B','tune-client.sh','--timeout','200'],env={**os.environ,'EP_ROI_LIMIT':cap,'EP_OBS_PATH':str(root/'roi-overlay'),'EP_GRAPHS':'default'},stdout=log,stderr=subprocess.STDOUT)
 if cp.returncode:continue
 for r in (0,1):subprocess.run([sys.executable,'check_accuracy.py',f'graph-A-dp{r}',f'{tag}-dp{r}'],check=True)
 entries=re.findall(r'EP4 ROI cap=[\d.]+ imbalance=([\d.]+) skip=(True|False)',(root/'logs'/('server-'+tag+'.log')).read_text(errors='replace'))
 q=[json.loads(f.read_text()) for f in d.glob(f'replay-{tag}-dev-main-mixed-*.json')]
 summary[cap]=dict(windows=len(entries),skipped=sum(b=='True' for _,b in entries),ratio=[float(a) for a,_ in entries],tps=st.median(x['total_tps'] for x in q),p95=st.median(x['ttft_p95_ms'] for x in q),errors=sum(x['errors'] for x in q))
 (d/'eplb-roi-development.json').write_text(json.dumps(summary,indent=2))

