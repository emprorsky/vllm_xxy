import json,csv,statistics as st
from pathlib import Path
d=Path('data');f=d/'live-gpu-samples.csv'
if not f.exists():raise SystemExit(0)
with f.open() as handle:
 samples=[]
 for row in csv.DictReader(handle):
  try:samples.append((float(row['epoch']),int(row['rank']),int(row['used_mib']),float(row['gpu_busy_percent'])))
  except (TypeError,ValueError):continue
if not samples:raise SystemExit(0)
out={}
for f in d.glob('service-*.json'):
 try:m=json.loads(f.read_text())
 except ValueError:continue
 t=f.stem[8:];start,end=m.get('start'),m.get('end')
 if not end or not m.get('client_ok') or start>samples[-1][0] or end<samples[0][0]:continue
 windows=[]
 for g in d.glob('replay-'+t+'-*.json'):
  try:r=json.loads(g.read_text())
  except ValueError:continue
  if r.get('mode') in ('main','decode') and r.get('ok',0)>0:windows.append((r['start_epoch'],r['start_epoch']+r['elapsed_s']))
 # Offered/teacher clients have a different record schema; also record whole-service values.
 v=[z for z in samples if start<=z[0]<=end];inrun=[z for z in v if any(x<=z[0]<=y for x,y in windows)]
 if not v:continue
 def pack(rows):
  return {str(k):dict(observations=len(g),max_used_mib=max(x[2] for x in g),median_busy_percent=st.median(x[3] for x in g)) for k in range(4) if (g:=[z for z in rows if z[1]==k])}
 out[t]=dict(full_service_observed=(samples[0][0]<=start and samples[-1][0]>=end),service=pack(v),inside_replay=pack(inrun))
(d/'live-gpu-high-water.json').write_text(json.dumps(out,indent=2))

