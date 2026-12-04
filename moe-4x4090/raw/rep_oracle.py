"""Use saved input rows and unmodified checkpoint. The expert oracle does not call vLLM."""
import json,torch,sys
from safetensors import safe_open
from pathlib import Path
d=Path('data');base=d/'qwen3-8layer';wm=json.loads((base/'model.safetensors.index.json').read_text())['weight_map'];files={}
def get(key):
 shard=wm[key]
 if shard not in files:files[shard]=safe_open(str(base/shard),framework='pt',device='cpu')
 return files[shard].get_tensor(key).float()
def diff(y,ref):
 y=y.float();ref=ref.float()
 return dict(l2=float((y-ref).norm()/ref.norm()),scale=float((y*ref).sum()/(ref*ref).sum()),cos=float(torch.nn.functional.cosine_similarity(y.flatten(),ref.flatten(),dim=0)),max_abs=float((y-ref).abs().max()))
def oracle(x,l):
 name=f'model.layers.{l}.mlp.';x=x.float();route=torch.softmax(x@get(name+'gate.weight').T,dim=-1)
 weights,ids=route.topk(8,dim=-1);weights=weights/weights.sum(-1,keepdim=True);parts=torch.zeros((3,4,2048),dtype=x.dtype)
 for i in range(3):
  for j,e in enumerate(ids[i].tolist()):
   pre=name+f'experts.{e}.';gate=x[i]@get(pre+'gate_proj.weight').T;up=x[i]@get(pre+'up_proj.weight').T
   y=(torch.nn.functional.silu(gate)*up)@get(pre+'down_proj.weight').T;parts[i,e//32]+=weights[i,j]*y
 return parts
rows=[];torch.set_num_threads(3)
for l in [0,1,4,7]:
 for tag in ['native','rep']:
  f=d/f'probe-capture-{tag}-r0-l{l}.pt';a=torch.load(f,map_location='cpu',weights_only=True);x=a['input'];y=a['output'];parts=oracle(x,l);ref=parts.sum(1)
  native=torch.load(d/f'probe-capture-native-r0-l{l}.pt',weights_only=True);assert a['n']==native['n']
  rows.append(dict(layer=l,profile=tag,n=a['n'],pos=a['positions'],vs_independent_full=diff(y,ref),vs_native_input=diff(x,native['input']),vs_native_output=diff(y,native['output']),vs_local_even_experts=diff(y,parts[:,0]+parts[:,2]),vs_local_odd_experts=diff(y,parts[:,1]+parts[:,3]),vs_half_full=diff(y,ref*.5)))
(d/'replica-live-layer-oracle.json').write_text(json.dumps(rows,indent=2));print([(x['layer'],x['profile'],x['vs_independent_full']['l2'],x['vs_independent_full']['scale']) for x in rows])

