"""Independent standard-library audit of frozen sources, request identity, wall time and deadline."""
import hashlib,json,statistics as st
from pathlib import Path
d=Path('data');o={}
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def parse(f):return json.loads(Path(f).read_text())
for key in ('H1','H2'):
 frozen=d/f'frozen-{key}.json';fz=parse(frozen);scores=parse(d/f'confirmed-{key}.json');expected=parse(d/f'tokens-{key}.json')
 check={k:sha(k)==h for k,h in fz['script_sha'].items()};assert all(check.values())
 assert sha(d/f'tokens-{key}.json')==fz['input_sha256']
 status=[json.loads(s) for s in (d/f'{key}-status.jsonl').read_text().splitlines()]
 starts=[x for x in status if x['state']=='start'];ends=[x for x in status if x['state']=='end']
 assert len(starts)==len(ends)==15 and all(x['rc']==0 for x in ends) and {x['frozen_sha'] for x in starts}=={sha(frozen)}
 results={};total=0
 for group in ('A','B','W'):
  block=[]
  for round_no in range(5):
   t=f'{key}-{round_no}-{group}';meta=parse(d/f'service-{t}.json');assert meta['client_ok'] and not meta['remaining']
   hits=sorted(d.glob(f'replay-{t}-{key}-main-mixed-*.json'));assert len(hits)==3
   elapsed=0.;tokens=0.;delays=[]
   for f in hits:
    q=parse(f);rr=q['rows'];assert len(rr)==len(expected)
    for actual,ref in zip(rr,expected):
     assert actual['success'] and actual['id']==ref['id'] and actual['input']==len(ref['tokens'][:512]) and len(actual['output_ids'])==8
     delays.append(actual['first_s']*1000);tokens+=actual['input']+8;total+=1
    elapsed+=q['elapsed_s']
   p95=st.quantiles(delays,n=100,method='inclusive')[94];tps=tokens/elapsed
   assert abs(tps-scores['rounds'][group][round_no]['tps'])<1e-8 and abs(p95-scores['rounds'][group][round_no]['p95_ms'])<1e-8
   block.append(tps)
  results[group]=block
 best=max(('A','B'),key=lambda g:st.median(results[g]));win=sum(x>y for x,y in zip(results['W'],results[best]))
 gain=st.median(results['W'])/st.median(results[best])-1
 assert win==scores['paired_wins'] and abs(gain-scores['relative_throughput'])<1e-10
 o[key]=dict(frozen_sha=sha(frozen),script_checks=check,services=len(starts),cycles=45,validated_requests=total,gain=gain,wins=win,latest_epoch=max(z['epoch'] for z in ends))
 if key=='H2':
  copy=Path('full-experts/vllm/model_executor/layers/fused_moe/experts/replicate_tree.py')
  o[key]['loaded_kernel_file_matches_frozen']=sha(copy)==fz['script_sha']['replicate_tree.py'];assert o[key]['loaded_kernel_file_matches_frozen']
(d/'formal-independent-audit.json').write_text(json.dumps(o,indent=2))

