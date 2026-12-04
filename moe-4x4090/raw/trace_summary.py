import json,gzip,collections,sys,statistics,hashlib
from pathlib import Path
root=Path('traces')/sys.argv[1];result={}
for f in root.rglob('*.json*'):
 try:
  op=gzip.open if f.suffix=='.gz' else open
  with op(f,'rt') as stream:events=json.load(stream)['traceEvents']
 except (ValueError,KeyError,OSError):continue
 groups=collections.Counter();names=collections.Counter();counts=collections.Counter();windows=[]
 for e in events:
  if e.get('cat')!='kernel' or e.get('ph')!='X':continue
  name=e['name'].lower();d=e['dur'];t=e['ts'];windows.append((t,t+d))
  cat=('collective' if 'nccl' in name or 'allreduce' in name or 'all_reduce' in name else 'experts' if 'moe' in name or 'marlin' in name or 'grouped_gemm' in name else 'attention' if 'flash' in name or 'attn' in name else 'gemm' if 'gemm' in name else 'other')
  groups[cat]+=d;counts[cat]+=1;names[e['name']]+=d
 if not windows:continue
 windows.sort();lo,hi=windows[0];busy=0
 for a,b in windows[1:]:
  if a>hi:busy+=hi-lo;lo,hi=a,b
  else:hi=max(hi,b)
 busy+=hi-lo;result[f.name]=dict(total_gpu_us=sum(groups.values()),gpu_kernel_union_us=busy,first_to_last_us=windows[-1][1]-windows[0][0],groups_us=dict(groups),instances=dict(counts),top=names.most_common(15),bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
Path('data/trace-summary-'+sys.argv[1]+'.json').write_text(json.dumps(result,indent=2));print([(k,v['instances']) for k,v in result.items()]);assert result

