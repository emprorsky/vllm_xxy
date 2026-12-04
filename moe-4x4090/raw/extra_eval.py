import os,sys,subprocess,json
from pathlib import Path
d=Path('data');arg=sys.argv[1]
def run(t,g):
 meta=d/f'service-{t}.json'
 if meta.exists() and json.loads(meta.read_text()).get('client_ok'):return
 with Path('logs',f'trial-{t}.log').open('w') as log:subprocess.run([sys.executable,'serve_batch.py',t,g['config'],'extra-client.sh'],env={**os.environ,**g['env']},stdout=log,stderr=subprocess.STDOUT,check=True)
if arg=='base':
 for t in ['extra-A1','extra-A2']:run(t,dict(config='A',env=dict(EP_GRAPHS='default')))
else:
 f=json.loads((d/f'frozen-{arg}.json').read_text());t='extra-'+arg;run(t,f['groups']['W'])
 stats=[]
 for r in range(2):
  for b in (1,4):
   def read(s):return json.loads((d/f'extra32-{s}-dp{r}-b{b}.json').read_text())
   a1,a2,w=map(read,['extra-A1','extra-A2',t]);assert len(a1)==len(a2)==len(w)==32;assert [x['id'] for x in a1]==[x['id'] for x in a2]==[x['id'] for x in w]
   stable=[(x,y) for x,z,y in zip(a1,a2,w) if x['token_ids']==z['token_ids']]
   failures=[dict(id=x['id'],first_mismatch=next(i for i,(u,v) in enumerate(zip(x['token_ids'],y['token_ids'])) if u!=v)) for x,y in stable if x['token_ids']!=y['token_ids']]
   stats.append(dict(rank=r,batch=b,stable=len(stable),total=32,exact_stable=len(stable)-len(failures),equal_tokens=sum(u==v for x,y in stable for u,v in zip(x['token_ids'],y['token_ids'])),compared_tokens=16*len(stable),failures=failures))
 (d/f'extra32-report-{arg}.json').write_text(json.dumps(stats,indent=2));print([(v['rank'],v['batch'],v['stable'],v['exact_stable']) for v in stats])

