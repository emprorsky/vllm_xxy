import json,hashlib,random,requests,gzip
from pathlib import Path
from tokenizers import Tokenizer
d=Path('data');m=json.loads((d/'corpus-manifest.json').read_text());used={i for x in m.values() for i in x.get('ids',[])};tok=Tokenizer.from_file(str(d/'qwen3-8layer/tokenizer.json'));allrows=[]
for domain,field in [('code','prompt'),('math','question')]:
 e=m[domain];url='https://raw.githubusercontent.com/'+e['repo']+'/'+e['revision']+'/'+e['path'];response=requests.get(url,timeout=40);response.raise_for_status();raw=response.content;assert hashlib.sha256(raw).hexdigest()==e['file_sha256']
 if e['path'].endswith('.gz'):raw=gzip.decompress(raw)
 pool=[]
 for i,line in enumerate(raw.splitlines()):
  j=json.loads(line);idx=j.get('task_id',f'{domain}/{i}')
  if idx not in used:pool.append(dict(id=idx,domain=domain,tokens=tok.encode(j[field],add_special_tokens=False).ids[:512]))
 random.Random(9071+(domain=='math')).shuffle(pool);assert len(pool)>=16;allrows+=pool[:16]
assert len(set(x['id'] for x in allrows))==32 and not any(x['id'] in used for x in allrows)
f=d/'tokens-extra32.json';f.write_text(json.dumps(allrows));(d/'extra32-manifest.json').write_text(json.dumps(dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest(),ids=[x['id'] for x in allrows],disjoint_with=['fit','dev','correct','H1','H2'],greedy_tokens=16,fixed_dp=[0,1],atomic_batch=[1,4],seed=9071),indent=2))

