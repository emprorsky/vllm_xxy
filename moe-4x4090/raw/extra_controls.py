import sys,os,json,subprocess
from pathlib import Path
d=Path('data');p=sys.executable
if sys.argv[1]=='run':
 for name in ['extra-A3','extra-A4','extra-A5']:
  f=d/f'service-{name}.json'
  if not f.exists() or not json.loads(f.read_text()).get('client_ok'):
   with Path('logs',f'trial-{name}.log').open('w') as s:subprocess.run([p,'serve_batch.py',name,'A','extra-client.sh'],stdout=s,stderr=subprocess.STDOUT,env={**os.environ,'EP_GRAPHS':'default'},check=True)
else:
 split=sys.argv[1];summary=[]
 for r in range(2):
  for b in (1,4):
   def read(t):return json.loads((d/f'extra32-{t}-dp{r}-b{b}.json').read_text())
   baselines=[read(f'extra-A{i}') for i in range(1,6)];w=read('extra-'+split)
   for j in range(32):assert len(set(arr[j]['id'] for arr in baselines+[w]))==1
   stable=[j for j in range(32) if len({tuple(a[j]['token_ids']) for a in baselines[:4]})==1]
   baseline_noise=sum(baselines[4][j]['token_ids']!=baselines[0][j]['token_ids'] for j in stable)
   candidate_mismatch=sum(w[j]['token_ids']!=baselines[0][j]['token_ids'] for j in stable)
   out_of_envelope=[w[j]['id'] for j in range(32) if tuple(w[j]['token_ids']) not in {tuple(a[j]['token_ids']) for a in baselines}]
   summary.append(dict(rank=r,batch=b,stable_first_four=len(stable),held_out_native_mismatch=baseline_noise,candidate_mismatch=candidate_mismatch,total=32,unseen_vs_five_native=len(out_of_envelope),out_of_envelope_ids=out_of_envelope))
 (d/f'extra32-controls-{split}.json').write_text(json.dumps(summary,indent=2));print(summary)

