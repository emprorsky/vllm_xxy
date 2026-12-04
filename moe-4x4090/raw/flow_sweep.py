"""Predeclared open-loop sweep on development data; two reversed boot orders."""
import os,sys,time,json,subprocess,statistics as st
from registry import spec,root
d=root/'data'
while not (d/'confirmed-H2.json').exists():time.sleep(5)
w=json.loads((d/'frozen-H2.json').read_text())['candidate']
pool=list(dict.fromkeys(['graph-A',w,'graph-repfix-tree-8']))
rows={}
for boot,sequence in enumerate([pool,pool[::-1]]):
 for i in sequence:
  tag=f'offered-{boot}-{i}'; conf=spec(i)
  with (root/'logs'/('trial-'+tag+'.log')).open('w') as log:
   cp=subprocess.run([sys.executable,'serve_batch.py',tag,conf['config'],'flow-client.sh','--timeout','210'],env={**os.environ,**conf['env']},stdout=log,stderr=subprocess.STDOUT)
  if cp.returncode:continue
  for rate in (40,90,160):
   qs=[json.loads(f.read_text()) for f in d.glob(f'flow-{tag}-{rate}-*.json')]
   if len(qs)!=2:continue
   rows.setdefault(i,{}).setdefault(str(rate),[]).extend([{k:v for k,v in q.items() if k!='rows'} for q in qs])
  (d/'offered-development.json').write_text(json.dumps(rows,indent=2))
