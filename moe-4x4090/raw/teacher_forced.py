"""Compare next-token distributions with identical input prefixes, including after a free-run mismatch."""
import sys,json,requests
from pathlib import Path
tag=sys.argv[1];d=Path('data');qs=json.loads((d/'tokens-extra32.json').read_text());sess=requests.Session()
# Balance topic and avoid inspecting any candidate results.
chosen=set(x['id'] for domain in ('code','math') for x in [z for z in qs if z['domain']==domain][:8])
assert len(chosen)==16
for rank in [0,1]:
 base=json.loads((d/f'extra32-extra-A1-dp{rank}-b1.json').read_text());assert [x['id'] for x in qs]==[x['id'] for x in base]
 for batch in (1,4):
  rows=[]
  for step in (0,6,13):
   pairs=[(q['id'],q['tokens']+r['token_ids'][:step],r['token_ids'][step]) for q,r in zip(qs,base) if q['id'] in chosen]
   for start in range(0,len(pairs),batch):
    part=pairs[start:start+batch]
    response=sess.post('http://127.0.0.1:8137/v1/completions',json=dict(model='epstudy',prompt=[q[1] for q in part],temperature=0,max_tokens=1,ignore_eos=True,logprobs=5,return_token_ids=True,return_tokens_as_token_ids=True),headers={'X-data-parallel-rank':str(rank)},timeout=45)
    response.raise_for_status();obj=response.json();assert obj['usage']['completion_tokens']==len(part)
    for (i,ids,target),c in zip(part,sorted(obj['choices'],key=lambda v:v['index'])):
     top=c['logprobs']['top_logprobs'][0];sample=c['token_ids'][0];assert len(top)>=5 and 'token_id:'+str(sample) in top,(sample,top)
     rows.append(dict(id=i,step=step,source=target,chosen=sample,top=top))
  (d/f'teacher-{tag}-dp{rank}-b{batch}.json').write_text(json.dumps(rows))

