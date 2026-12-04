"""Replay fixed waves through completions; include input+output, capture first sampled ID."""
import argparse,asyncio,time,json,base64,io,random,hashlib,os
from pathlib import Path
import aiohttp,numpy as np
p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('split')
p.add_argument('--mode',choices=['main','decode','routes','correct','warm'],default='main');p.add_argument('--rounds',type=int,default=1);p.add_argument('--start',type=int,default=0)
p.add_argument('--domain',choices=['code','math','shuffled']);p.add_argument('--limit',type=int)
args=p.parse_args();data=Path('data');url='http://127.0.0.1:8137'
items=json.loads((data/f'tokens-{args.split}.json').read_text())
if args.domain=='shuffled':random.Random(722).shuffle(items)
elif args.domain:items=[r for r in items if r['domain']==args.domain]
if args.limit:items=items[:args.limit]
mode=args.mode
cap,out_n,concurrency=(128,64,8) if mode=='decode' else (512,8,16)
if mode=='routes':concurrency=4
if mode=='correct':concurrency=1
if mode=='warm':concurrency=4
routes={}
async def one(session,row,index,t0):
 ids=row['tokens'][:cap];stream=mode not in ['routes','correct']
 post=dict(model='epstudy',prompt=ids,temperature=0,max_tokens=out_n,ignore_eos=True,return_token_ids=True,stream=stream)
 if stream:post['stream_options']={'include_usage':True}
 if mode=='correct':post.update(logprobs=5,return_tokens_as_token_ids=True)
 begin=time.perf_counter();record=dict(id=row['id'],domain=row['domain'],order=index,start_s=begin-t0,input=len(ids));out=[];first=None
 try:
  placement=os.environ.get('EP_PIN_ARRIVAL','balanced')
  pin=str(index%2) if placement=='balanced' else str(1 if index%8==7 else 0)
  if placement=='single':pin='0'
  headers={'X-data-parallel-rank':pin} if pin is not None else {}
  record['requested_dp']=pin
  async with session.post(url+'/v1/completions',json=post,headers=headers) as r:
   if r.status!=200:raise ValueError(str(r.status)+' '+(await r.text())[:500])
   if stream:
    usage=None
    async for line in r.content:
     if not line.startswith(b'data:') or line.strip().endswith(b'[DONE]'):continue
     ev=json.loads(line[5:]);usage=ev.get('usage') or usage
     if 'error' in ev:raise ValueError(str(ev['error'])[:450])
     for c in ev.get('choices',[]):
      emitted=c.get('token_ids') or []
      if emitted and first is None:first=time.perf_counter()-begin
      out.extend(emitted)
    assert usage and usage['prompt_tokens']==len(ids) and usage['completion_tokens']==out_n,(usage,len(ids),out)
    assert first is not None
   else:
    obj=await r.json();c=obj['choices'][0];out=c['token_ids'];assert obj['usage']['prompt_tokens']==len(ids)
    if mode=='routes':
     arr=np.load(io.BytesIO(base64.b64decode(c['routed_experts'])),allow_pickle=False)
     assert arr.shape==(len(ids)+out_n-1,8,8) and arr.min()>=0 and arr.max()<128,arr.shape
     # Raw IDs permit recalibration and per-token audits without TP duplication.
     routes[str(index)]=arr.astype('uint8')
    if mode=='correct':record['top_logprobs']=c['logprobs']['top_logprobs']
   assert len(out)==out_n,(len(out),out_n)
   record.update(output_ids=out,first_s=first,success=True)
 except Exception as e:record.update(success=False,error=repr(e))
 record['end_s']=time.perf_counter()-t0
 return record
async def run():
 async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=100),connector=aiohttp.TCPConnector(limit=concurrency)) as session:
  for n in range(args.start,args.start+args.rounds):
   rows=[];clock=time.time();start=time.perf_counter()
   for off in range(0,len(items),concurrency):
    rows+=await asyncio.gather(*[one(session,r,off+i,start) for i,r in enumerate(items[off:off+concurrency])])
   elapsed=time.perf_counter()-start
   ok=[r for r in rows if r['success']];tin=sum(r['input'] for r in ok);tout=sum(len(r['output_ids']) for r in ok)
   tt=[r['first_s'] for r in ok if r['first_s'] is not None]
   result=dict(tag=args.tag,split=args.split,mode=mode,domain=args.domain,round=n,start_epoch=clock,elapsed_s=elapsed,concurrency=concurrency,inputs=tin,outputs=tout,ok=len(ok),errors=len(rows)-len(ok),total_tps=(tin+tout)/elapsed,output_tps=tout/elapsed,rps=len(ok)/elapsed,ttft_p50_ms=float(np.percentile(tt,50)*1000) if tt else None,ttft_p95_ms=float(np.percentile(tt,95)*1000) if tt else None,rows=rows)
   path=data/f'replay-{args.tag}-{args.split}-{mode}-{args.domain or "mixed"}-{n}.json';path.write_text(json.dumps(result))
   print(path,result['total_tps'],result['ttft_p95_ms'],result['errors'],flush=True)
   if mode=='routes' and ok:np.savez_compressed(data/f'route-{args.tag}-{args.split}.npz',**routes)
   if len(ok)!=len(rows):raise RuntimeError([r.get('error') for r in rows if not r['success']][:2])
asyncio.run(run())

