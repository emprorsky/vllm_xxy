import json,hashlib,struct,re
from pathlib import Path
p=Path('data');base=p/'qwen3-8layer';wm=json.loads((base/'model.safetensors.index.json').read_text())['weight_map'];tables={};handles={}
for n in set(wm.values()):
 f=(base/n).open('rb');N=struct.unpack('<Q',f.read(8))[0];h=json.loads(f.read(N));tables[n]=(h,N+8);handles[n]=f
def update(sha,k):
 n=wm[k];h,offset=tables[n];lo,hi=h[k]['data_offsets'];f=handles[n];f.seek(offset+lo);sha.update(f.read(hi-lo))
expected={}
for l in range(8):
 for e in range(128):
  for param,parts in [('w13_weight',['gate_proj','up_proj']),('w2_weight',['down_proj'])]:
   s=hashlib.sha256()
   for part in parts:update(s,f'model.layers.{l}.mlp.experts.{e}.{part}.weight')
   expected[(l,e,param)]=s.hexdigest()
groups={}
for f in p.glob('loaded-*-rank*.json'):
 tag=f.name[7:].split('-rank')[0]
 g=groups.setdefault(tag,{})
 for v in json.loads(f.read_text()):
  key=(v['l'],v['e'],v['p']);assert key not in g;g[key]=v['sha']
result={}
for tag,g in groups.items():
 missing=expected.keys()-g.keys();bad=[k for k in g if expected.get(k)!=g[k]]
 result[tag]=dict(expected=len(expected),seen=len(g),missing=len(missing),mismatched=len(bad),first_bad=bad[:10])
(p/'loaded-weight-audit.json').write_text(json.dumps(result,indent=2));print(result)

