"""Audit cut weights against byte ranges from the immutable Hub revision."""
import json,struct,random,hashlib,concurrent.futures,time
from pathlib import Path
import requests
base=Path('data/qwen3-8layer');rev=(base/'source-revision.txt').read_text().strip();url='https://hf-mirror.com/Qwen/Qwen3-30B-A3B/resolve/'+rev+'/'
def fetch(n,start=None,end=None):
 for a in range(4):
  try:
   h={} if start is None else {'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'}
   r=requests.get(url+n,headers=h,timeout=45);r.raise_for_status()
   if start is not None:assert r.status_code==206 and len(r.content)==end-start+1 and r.headers['Content-Range'].startswith(f'bytes {start}-{end}/')
   return r.content
  except Exception:
   if a==3:raise
   time.sleep(2)
src=json.loads(fetch('model.safetensors.index.json'))['weight_map'];new=json.loads((base/'model.safetensors.index.json').read_text())['weight_map']
config=json.loads((base/'config.json').read_text());assert config['num_hidden_layers']==8
expected={k for k in src if not k.startswith('model.layers.') or int(k.split('.')[2])<8};assert set(new)==expected
evidence=[];rng=random.Random(91)
for filename in sorted(set(new.values())):
 keys=sorted(k for k,v in new.items() if v==filename)
 orig=src[keys[0]];assert all(src[k]==orig for k in keys)
 n=struct.unpack('<Q',fetch(orig,0,7))[0];head=fetch(orig,8,n+7);h=json.loads(head)
 with (base/filename).open('rb') as f:
  m=struct.unpack('<Q',f.read(8))[0];local=json.loads(f.read(m));assert set(local)==set(keys)
  for k in keys:assert h[k]['shape']==local[k]['shape'] and h[k]['dtype']==local[k]['dtype']
  aligned=(set(h)-{'__metadata__'}==set(keys) and all(h[k]['data_offsets']==local[k]['data_offsets'] for k in keys))
  samples=[]
  for k in rng.sample(keys,min(8,len(keys))):
   lo,hi=local[k]['data_offsets'];size=min(65536,hi-lo);offset=rng.randrange(hi-lo-size+1)
   f.seek(8+m+lo+offset);b=f.read(size);a=8+n+h[k]['data_offsets'][0]+offset;samples.append((k,a,size,hashlib.sha256(b).hexdigest()))
  if aligned:
   f.seek(8+m);sha=hashlib.sha256(struct.pack('<Q',n)+head)
   for chunk in iter(lambda:f.read(4<<20),b''):sha.update(chunk)
   orig_sha=sha.hexdigest()
  else:orig_sha=None
 def check(it):
  k,a,size,want=it;b=fetch(orig,a,a+size-1);got=hashlib.sha256(b).hexdigest();assert got==want
  return dict(key=k,source_start=a,bytes=size,sha256=got)
 with concurrent.futures.ThreadPoolExecutor(5) as pool:verified=list(pool.map(check,samples))
 evidence.append(dict(file=filename,source=orig,keys=len(keys),original_reconstructed_sha256=orig_sha,independent_samples=verified))
result=dict(revision=rev,total_tensors=len(new),local_sha256=json.loads((base/'sha256.json').read_text()),shards=evidence)
Path('data/model-audit.json').write_text(json.dumps(result,indent=2));print(rev,len(new),sum(len(s['independent_samples']) for s in evidence),'segments verified')

