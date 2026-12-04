"""Use only development observations for the shortlist and an independently rerun ranking."""
import sys,json,time,hashlib,statistics as st,subprocess,os,datetime
from pathlib import Path
from registry import spec,active,root
d=root/'data';split=sys.argv[1];k=2 if split=='H1' else 3
def valid_acc(tag):
 def load(t,r):return json.loads((d/f'replay-{t}-dp{r}-correct-correct-mixed-0.json').read_text())['rows']
 try:
  for r in range(2):
   a=load('graph-A',r);b=load(tag,r)
   if len(a)!=16 or len(b)!=16 or any(x['id']!=y['id'] or not y['success'] or x['output_ids']!=y['output_ids'] for x,y in zip(a,b)):return False
 except (OSError,ValueError,KeyError):return False
 return True
def dev(tag):
 fs=list(d.glob(f'replay-{tag}-dev-main-mixed-*.json'));xs=[json.loads(f.read_text()) for f in fs]
 if len(xs)<5 or any(x['errors'] for x in xs):return None
 return dict(tps=st.median(x['total_tps'] for x in xs),p95=st.median(x['ttft_p95_ms'] for x in xs),rounds=len(xs))
excluded={'graph-A','graph-B'}
if split=='H2':excluded.add(json.loads((d/'frozen-H1.json').read_text())['candidate'])
candidates={}
for f in d.glob('service-graph-*.json'):
 tag=f.stem[8:]
 if tag in excluded:continue
 if split=='H2':
  revised_families=('graph-stride-','graph-sparse-','graph-nccl-','graph-slot-','graph-combo-','graph-small-','graph-fusion-','graph-cache-','graph-repfix-','graph-hier-')
  if not tag.startswith(revised_families):continue
 try:sp=spec(tag)
 except (ValueError,KeyError):continue
 s=dev(tag)
 if s and active(tag) and valid_acc(tag):candidates[tag]=s
assert candidates,candidates
ranked=sorted(candidates,key=lambda x:candidates[x]['tps'],reverse=True)
selected=ranked[:k];label=split+'dev';baseline='graph-A';review={}
manifest=d/f'shortlist-{split}.json'
if manifest.exists():
 selected=json.loads(manifest.read_text())['shortlist']
else:manifest.write_text(json.dumps(dict(time=time.time(),shortlist=selected,development=candidates),indent=2))
def run(tag,name):
 tstamp=d/f'service-{name}.json'
 if not tstamp.exists() or not dev(name):
  s=spec(tag);env={**os.environ,**s['env']}
  with (root/'logs'/f'trial-{name}.log').open('w') as log:
   r=subprocess.run([sys.executable,'serve_batch.py',name,s['config'],'review-client.sh','--timeout','430'],env=env,stdout=log,stderr=subprocess.STDOUT)
  if r.returncode:return None
 return dev(name) if valid_acc(name) else None
for pos,g in enumerate([baseline]+selected[::-1]+[baseline]+selected):
 if time.time()+100>=float(os.environ['EP_STOP_EPOCH']):raise RuntimeError('cutoff')
 name=f'{label}-{pos}-{g}';result=run(g,name)
 if result:review.setdefault(g,[]).append(result)
(d/f'dev-rereview-{split}.json').write_text(json.dumps(review,indent=2))
eligible=[x for x in selected if len(review.get(x,[]))==2]
assert eligible,review
winner=max(eligible,key=lambda x:st.median(v['tps'] for v in review[x]));groups={'A':spec('graph-A'),'B':spec('graph-B'),'W':spec(winner)}
bactive=any(json.loads(ln)['moved']>0 for ln in (d/'eplb-graph-Bdiag-rank0.jsonl').read_text().splitlines())
corpus=json.loads((d/f'tokens-{split}.json').read_text());weights=json.loads((d/'model-audit.json').read_text())
from hashlib import sha256
code=sorted(set(groups['W']['code']+['replay.py','serve_batch.py','confirm.py','score_confirm.py','confirm-client.sh','native-env.sh']))
obj=dict(split=split,time=time.time(),beijing=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),candidate=winner,correct=True,correctness='Each fixed DP rank matched all 16 requests x 8 tokens in initial test and two independent development restarts.',B_active=bactive,groups=groups,requests=len(corpus),tokens_per_cycle=sum(len(x['tokens'])+8 for x in corpus),input_sha256=sha256((d/f'tokens-{split}.json').read_bytes()).hexdigest(),model_revision=weights['revision'],source='d7964f956acf9e871cd763fcac22d269647f820f',script_sha={n:sha256((root/n).read_bytes()).hexdigest() for n in code},evaluation='5 balanced reboot blocks, 3 complete cycles per group and block; median aggregate tps, median pooled P95 per block.')
out=d/f'frozen-{split}.json'
if out.exists():assert json.loads(out.read_text())['candidate']==winner
else:out.write_text(json.dumps(obj,indent=2));print('FROZEN',split,winner,flush=True)

