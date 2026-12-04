import requests,json,time,sys
from pathlib import Path
t=sys.argv[1];d=Path('data');qs=json.loads((d/'tokens-extra32.json').read_text());session=requests.Session()
for rank in range(2):
 for batch in (1,4):
  result=[]
  for off in range(0,len(qs),batch):
   chunk=qs[off:off+batch];payload=dict(model='epstudy',prompt=[x['tokens'] for x in chunk],temperature=0,max_tokens=16,ignore_eos=True,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=3,stream=False)
   response=session.post('http://127.0.0.1:8137/v1/completions',json=payload,headers={'X-data-parallel-rank':str(rank)},timeout=80);response.raise_for_status();o=response.json()
   assert o['usage']['completion_tokens']==len(chunk)*16 and o['usage']['prompt_tokens']==sum(len(x['tokens']) for x in chunk)
   choices=sorted(o['choices'],key=lambda c:c['index']);assert len(choices)==len(chunk)
   for q,c in zip(chunk,choices):
    assert len(c['token_ids'])==16;result.append(dict(id=q['id'],token_ids=c['token_ids'],logprobs=c['logprobs']['top_logprobs']))
  (d/f'extra32-{t}-dp{rank}-b{batch}.json').write_text(json.dumps(result))

