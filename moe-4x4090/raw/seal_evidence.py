"""Seal this run's code, logs and raw measurements after its own GPU groups have exited."""
import os,time,json,hashlib,tarfile,socket,subprocess
from pathlib import Path
root=Path.cwd();clock=json.loads((root/'clock.json').read_text());end=clock['end']['epoch'];stop=clock['stop']['epoch']
assert stop<=time.time()<end-45
stopped=json.loads((root/'stopped.json').read_text());assert not stopped['remaining']
seal=root/'evidence';seal.mkdir(exist_ok=True)
apps=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader'],capture_output=True,text=True,timeout=8)
gpu=subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True,timeout=8)
token=('MINIEP_EXPERIMENT_ID='+(root/'runid').read_text().strip()).encode();members=[]
for f in Path('/proc').glob('[0-9]*/environ'):
 try:
  if token in f.read_bytes().split(b'\0'):members.append(int(f.parent.name))
 except OSError:pass
probe=dict(epoch=time.time(),reachable=True,hostname=socket.gethostname(),task_members=members,nvidia_smi_rc=apps.returncode,compute_apps=apps.stdout.splitlines(),compute_errors=apps.stderr.splitlines(),gpu=gpu.stdout.splitlines(),billing='unverified',watchdog=stopped)
(root/'reports'/'stop-verified.json').write_text(json.dumps(probe,indent=2));assert not members
import cutoff_report
files={}
def take(f):
 if f.is_file() and not f.is_symlink():files[str(f.relative_to(root))]=f
for f in root.iterdir():
 if f.is_file() and f.suffix not in ['.tgz','.part'] and f.name not in ['gpu.lock','runid']:take(f)
for dirn in ['data','logs','reports','jobs','traces']:
 for folder,dirs,names in os.walk(root/dirn):
  dirs[:]=[x for x in dirs if x not in ['__pycache__','qwen3-8layer']]
  for n in names:
   if not n.endswith(('.partial','.part','.pyc')) and n not in ['raw-manifest.tsv','seal-summary.json']:take(Path(folder)/n)
for rel in ['data/qwen3-8layer/config.json','data/qwen3-8layer/model.safetensors.index.json','data/qwen3-8layer/generation_config.json']:
 take(root/rel)
for d in root.iterdir():
 if not d.is_dir() or d.name=='routeep':continue
 for inner in ['vllm','mini_ep']:
  tree=d/inner
  if not tree.is_dir():continue
  for folder,dirs,names in os.walk(tree):
   dirs[:]=[x for x in dirs if x!='__pycache__']
   for n in names:
    if n.endswith(('.py','.json','.cu','.cpp')):take(Path(folder)/n)
def sha(f):
 h=hashlib.sha256()
 with f.open('rb') as s:
  for b in iter(lambda:s.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
manifest=root/'reports/raw-manifest.tsv'
manifest.write_text('sha256\tbytes\tpath\n'+''.join(sha(f)+'\t'+str(f.stat().st_size)+'\t'+key+'\n' for key,f in sorted(files.items())))
author=root/'author-routeep.tgz'
summary=root/'reports/seal-summary.json'
summary.write_text(json.dumps(dict(files=len(files),bytes=sum(v.stat().st_size for v in files.values()),raw_manifest_sha256=sha(manifest),diagnostic_model='8 original Qwen3-30B-A3B blocks',big_model_weights='remote data/qwen3-8layer; per-shard digests in model audit',author_tar_sha256=sha(author),stop_probe=probe['epoch']),indent=2))
take(manifest);take(summary)
out=seal/'phase2-final.tgz';tmp=out.with_suffix('.part')
with tarfile.open(tmp,'w:gz',compresslevel=3) as t:
 for k,f in sorted(files.items()):t.add(f,arcname=k,recursive=False)
assert time.time()<end-10;tmp.replace(out)
(seal/'phase2-final.sha256').write_text(sha(out)+'  phase2-final.tgz\n')
print(json.dumps(dict(files=len(files),bytes=out.stat().st_size,sha256=sha(out),summary=json.loads(summary.read_text()),state=probe)))

