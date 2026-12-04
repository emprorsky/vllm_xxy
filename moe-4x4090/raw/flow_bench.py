"""Independent development-only offered-rate experiment with absolute arrivals."""
import asyncio, time, json, hashlib, sys, statistics
from pathlib import Path
import aiohttp, numpy as np
root=Path.cwd()
def one_source():
 source=(root/'replay.py').read_text()
 pieces=source[source.index('async def one('):source.index('async def run():')]
 scope=dict(asyncio=asyncio,time=time,json=json,cap=512,out_n=8,mode='main',url='http://127.0.0.1:8137')
 exec(compile(pieces,'replay.py:one','exec'),scope)
 return scope['one']
one=one_source(); tag=sys.argv[1]
items=json.loads(Path('data/tokens-dev.json').read_text())*3
async def run():
 async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60),connector=aiohttp.TCPConnector(limit=256)) as session:
  for round_no in range(2):
   for rate in ([40,90,160] if round_no==0 else [160,90,40]):
    t=time.perf_counter()
    async def submit(i,row):
     scheduled=i/rate
     await asyncio.sleep(max(0,t+scheduled-time.perf_counter()))
     r=await one(session,row,i,t);r['scheduled_s']=scheduled
     return r
    rows=await asyncio.gather(*(submit(i,row) for i,row in enumerate(items)))
    elapsed=time.perf_counter()-t;good=[r for r in rows if r['success']]
    delays=[(r['start_s']-r['scheduled_s'])*1000 for r in good]
    ttft=[r['first_s']*1000+delay for r,delay in zip(good,delays)]
    last=[(r['end_s']-r['scheduled_s'])*1000 for r in good]
    q=dict(tag=tag,rate=rate,round=round_no,elapsed=elapsed,ok=len(good),errors=len(rows)-len(good),ids_sha=hashlib.sha256(json.dumps([r['id'] for r in rows]).encode()).hexdigest(),effective_tps=sum(r['input']+len(r['output_ids']) for r in good)/elapsed,ttft_scheduled_p95_ms=float(np.percentile(ttft,95)) if ttft else None,scheduler_p95_ms=float(np.percentile(delays,95)) if delays else None,e2e_p95_ms=float(np.percentile(last,95)) if last else None,rows=rows)
    Path(f'data/flow-{tag}-{rate}-{round_no}.json').write_text(json.dumps(q)); print(tag,rate,round_no,q['ok'],q['ttft_scheduled_p95_ms'],flush=True)
    assert q['errors']==0
asyncio.run(run())
