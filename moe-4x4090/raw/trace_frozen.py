import sys,os,subprocess,json,gzip,hashlib
from pathlib import Path
k=sys.argv[1];root=Path.cwd();d=root/'data';f=json.loads((d/f'frozen-{k}.json').read_text());t='trace-final-'+k;s=f['groups']['W']
with (root/'logs'/f'trial-{t}.log').open('w') as log:
 subprocess.run([sys.executable,'serve_batch.py',t,s['config'],'profile-client.sh','--timeout','520'],env={**os.environ,**s['env'],'EP_PROFILE':'1'},stdout=log,stderr=subprocess.STDOUT,check=True)
subprocess.run([sys.executable,'clip_trace.py',t],check=True)
q=json.loads((d/f'replay-{t}-dev-main-mixed-0.json').read_text());start=q['start_epoch']*1e6;end=start+q['elapsed_s']*1e6
hits={}
for p in (root/'traces'/t).glob('*.gz'):
 tr=json.load(gzip.open(p));origin=tr['baseTimeNanoseconds']/1000;ks={}
 for e in tr['traceEvents']:
  if e.get('cat')!='kernel' or e.get('ph')!='X' or origin+e['ts']>=end or origin+e['ts']+e['dur']<=start:continue
  n=e['name']
  if 'nccl' in n.lower() or any(w in n.lower() for w in ['packet','insert_zero','unpack','pack_rows','ep4_','copy_bits','packed','local_chunk','reduce_parts','canonical','swiglu','moe_sum']):
   ks[n]=ks.get(n,0)+1
 hits[p.name]=dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),window_kernels=ks)
(d/f'trace-hit-{k}.json').write_text(json.dumps(hits,indent=2));assert len(hits)==4

