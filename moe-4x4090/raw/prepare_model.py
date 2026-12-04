import requests,sys,json,struct,os,time,hashlib,concurrent.futures,threading,collections,shutil
from pathlib import Path
p=Path('data/qwen3-8layer');p.mkdir(exist_ok=True)
repo='Qwen/Qwen3-30B-A3B'; meta=requests.get('https://hf-mirror.com/api/models/'+repo,timeout=20).json()
sha=meta['sha'];(p/'source-revision.txt').write_text(sha)
hosts=['https://modelscope.cn/models/'+repo+'/resolve/master/','https://hf-mirror.com/'+repo+'/resolve/'+sha+'/']
def get(path,s=None,e=None):
 for attempt in range(8):
  try:
   host=hosts[attempt%2]; headers={} if s is None else {'Range':f'bytes={s}-{e}','Accept-Encoding':'identity'}
   r=requests.get(host+path,headers=headers,timeout=(12,65))
   if s is None:r.raise_for_status()
   else:assert r.status_code==206 and r.headers.get('Content-Range','').startswith(f'bytes {s}-{e}/') and len(r.content)==e-s+1,(r.status_code,s,e,r.headers.get('Content-Range'))
   return r.content
  except Exception as err:
   if attempt==7:raise
   time.sleep(1)
def refget(name):
 r=requests.get(hosts[1]+name,timeout=45);r.raise_for_status();return r.content
index=json.loads(refget('model.safetensors.index.json'))['weight_map']
def keep(k):
 a=k.split('.');return a[:2]!=['model','layers'] or int(a[2])<8
sel={k:v for k,v in index.items() if keep(k)}
group=collections.defaultdict(list)
for k,v in sel.items():group[v].append(k)
c=json.loads(refget('config.json'));assert c['num_hidden_layers']>8;c['num_hidden_layers']=8
(p/'config.json').write_text(json.dumps(c))
for name in ('tokenizer.json','tokenizer_config.json','generation_config.json','vocab.json','merges.txt'):
 if name in {x['rfilename'] for x in meta['siblings']}:(p/name).write_bytes(refget(name))
files={};total=0;seen={}
for num,(name,keys) in enumerate(sorted(group.items())):
 # Require matching safetensors headers on mirror and immutable HF revision.
 n=struct.unpack('<Q',get(name,0,7))[0]; header=get(name,8,7+n)
 fixed=requests.get(hosts[1]+name,headers={'Range':f'bytes=0-{7+n}'},timeout=60);fixed.raise_for_status()
 assert fixed.status_code==206 and fixed.content[8:]==header
 h=json.loads(header); entries=sorted([(h[k]['data_offsets'][0],h[k]['data_offsets'][1],k) for k in keys]);dest=p/f'base-{num:02}.safetensors'
 flat={};off=0; jobs=[]
 for s,e,k in entries:
  flat[k]={**h[k],'data_offsets':[off,off+e-s]};files[k]=dest.name
  if jobs and jobs[-1][1]==s:jobs[-1]=(jobs[-1][0],e,jobs[-1][2])
  else:jobs.append((s,e,off))
  off+=e-s
 enc=json.dumps(flat,separators=(',',':')).encode();enc+=b' '*((-len(enc))%8);pre=8+len(enc)
 tmp=dest.with_suffix('.partial');fd=os.open(tmp,os.O_CREAT|os.O_RDWR,0o644);os.ftruncate(fd,pre+off);os.pwrite(fd,struct.pack('<Q',len(enc))+enc,0)
 def part(j):
  s,e,o=j
  payload=get(name,8+n+s,8+n+e-1);assert os.pwrite(fd,payload,pre+o)==len(payload)
 pieces=[(i,min(e,i+16*2**20),o+i-s) for s,e,o in jobs for i in range(s,e,16*2**20)]
 print(name,len(keys),off,len(pieces),flush=True)
 with concurrent.futures.ThreadPoolExecutor(10) as ex:list(ex.map(part,pieces))
 os.close(fd);tmp.replace(dest);total+=off
 with dest.open('rb') as f:seen[dest.name]=hashlib.file_digest(f,'sha256').hexdigest()
 print('saved',dest,flush=True)
(p/'model.safetensors.index.json').write_text(json.dumps({'metadata':{'total_size':total},'weight_map':files}))
(p/'sha256.json').write_text(json.dumps(seen,indent=2)); print('COMPLETE',sha,total,len(files))
