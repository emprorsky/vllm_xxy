"""Five interleaved blocks. Each service reboots, same warm history and 3 measured cycles."""
import argparse,os,json,subprocess,time,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('split',choices=['H1','H2']);args=p.parse_args();root=Path.cwd();data=root/'data';key=args.split
f=data/f'frozen-{key}.json';freeze=json.loads(f.read_text());assert freeze['split']==key and 'W' in freeze['groups']
orders=[['A','B','W'],['B','W','A'],['W','A','B'],['A','W','B'],['B','A','W']]
raw=data/f'{key}-status.jsonl'
def log(**row):
 with raw.open('a') as sink:print(json.dumps(dict(epoch=time.time(),**row)),file=sink)
for step,order in enumerate(orders):
 for label in order:
  if label not in freeze['groups']:continue
  tag=f'{key}-{step}-{label}'
  if (data/f'service-{tag}.json').is_file() and len(list(data.glob(f'replay-{tag}-{key}-main-mixed-*.json')))==3:continue
  if time.time()+100>=float(os.environ['EP_STOP_EPOCH']):log(tag=tag,state='cutoff');raise SystemExit(2)
  group=freeze['groups'][label];env={**os.environ,**group.get('env',{}),'EP_HOLDOUT':key}
  log(tag=tag,state='start',frozen_sha=hashlib.sha256(f.read_bytes()).hexdigest())
  with (Path('logs')/f'trial-{tag}.log').open('w') as out:
   r=subprocess.run(['/root/miniconda3/envs/vllm-dev/bin/python','serve_batch.py',tag,group['config'],'confirm-client.sh','--timeout','450'],stdout=out,stderr=subprocess.STDOUT,env=env)
  log(tag=tag,state='end',rc=r.returncode)
  if r.returncode:raise RuntimeError(f'{tag} rc {r.returncode}')

