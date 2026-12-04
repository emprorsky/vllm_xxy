import json,random,requests,gzip,time,hashlib
from pathlib import Path
p=Path('data'); repo_path={'code':('openai/human-eval','data/HumanEval.jsonl.gz','prompt'),'math':('openai/grade-school-math','grade_school_math/data/test.jsonl','question')}
def fetch(url):
 for a in range(5):
  try:
   r=requests.get(url,timeout=(10,35));r.raise_for_status();return r
  except requests.RequestException:
   if a==4:raise
   time.sleep(1)
allsets={};manifest={}
for name,(repo,path,field) in repo_path.items():
 rev=fetch('https://api.github.com/repos/'+repo+'/commits/HEAD').json()['sha']
 raw=fetch('https://raw.githubusercontent.com/'+repo+'/'+rev+'/'+path).content
 digest=hashlib.sha256(raw).hexdigest()
 data=[json.loads(s) for s in (gzip.decompress(raw) if path.endswith('.gz') else raw).splitlines() if s]
 rows=[dict(domain=name,id=r.get('task_id',f'{name}/{i}'),prompt=r[field]) for i,r in enumerate(data)]
 rng=random.Random(4182 if name=='code' else 4183);rng.shuffle(rows);k=0
 for key,n in [('fit',32),('dev',24),('H1',48),('H2',32),('correct',8)]:
  allsets.setdefault(key,{})[name]=rows[k:k+n];k+=n
 manifest[name]=dict(repo=repo,path=path,revision=rev,file_sha256=digest)
for key,groups in allsets.items():
 rows=[]
 for s in range(0,len(groups['code']),4):
  for domain in ('code','math'):rows.extend(groups[domain][s:s+4])
 file=p/('workload-'+key+'.json');file.write_text(json.dumps(rows,ensure_ascii=False))
 manifest[key]=dict(n=len(rows),sha256=hashlib.sha256(file.read_bytes()).hexdigest(),ids=[r['id'] for r in rows])
(p/'corpus-manifest.json').write_text(json.dumps(manifest,indent=2));print({k:len(v['ids']) for k,v in manifest.items() if 'ids'in v})
