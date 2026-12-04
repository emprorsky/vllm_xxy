"""Positive kernel evidence during a CPU-client measured window on four real workers."""
import gzip,json,hashlib,collections,time,sys,os,subprocess
from pathlib import Path
from registry import spec
root=Path.cwd(); d=root/'data';t='trace-supp-replica';s=spec('graph-repfix-tree-8')
while not (d/'confirmed-H2.json').exists():time.sleep(5)
with (root/'logs'/f'trial-{t}.log').open('w') as log:
 subprocess.run([sys.executable,'serve_batch.py',t,s['config'],'profile-client.sh','--timeout','240'],env={**os.environ,**s['env'],'EP_PROFILE':'1'},stdout=log,stderr=subprocess.STDOUT,check=True)
subprocess.run([sys.executable,'clip_trace.py',t],check=True)
for t in ('trace-graph-A','trace-supp-replica'):
 q=json.loads((d/f'replay-{t}-dev-main-mixed-0.json').read_text());start=q['start_epoch']*1e6;end=start+q['elapsed_s']*1e6;res={}
 for p in (root/'traces'/t).glob('*.gz'):
  tr=json.load(gzip.open(p));origin=tr['baseTimeNanoseconds']/1000;counts=collections.Counter();dur=collections.Counter();detail=collections.Counter()
  for e in tr['traceEvents']:
   if e.get('cat')!='kernel' or e.get('ph')!='X':continue
   a=origin+e['ts'];z=min(a+e['dur'],end)-max(a,start)
   if z<=0:continue
   n=e['name'].lower()
   key=next((k for k in ['nccl','reduce_parts','expert_parts','canonical','reduce_tree','moe_sum','swiglu','silu','moe_kernel','gemm'] if k in n),'other')
   counts[key]+=1;dur[key]+=z;detail[e['name']]+=1
  res[p.name]=dict(count=dict(counts),summed_gpu_us=dict(dur),kernel_names=dict(detail),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
 assert len(res)==4
 (d/f'kernel-census-{t}.json').write_text(json.dumps(res,indent=2))

