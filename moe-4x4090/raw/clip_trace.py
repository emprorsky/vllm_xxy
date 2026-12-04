"""Clip each worker's GPU intervals to the client-clock window via Kineto absolute origin."""
import json,gzip,collections,hashlib,sys
from pathlib import Path
tag=sys.argv[1];q=json.loads(Path(f'data/replay-{tag}-dev-main-mixed-0.json').read_text());start=q['start_epoch']*1e6;end=start+q['elapsed_s']*1e6;summary={}
for f in Path('traces',tag).glob('*.gz'):
 trace=json.load(gzip.open(f));origin=trace['baseTimeNanoseconds']/1000;hits=[];sums=collections.Counter();top=collections.Counter()
 for ev in trace['traceEvents']:
  if ev.get('cat')!='kernel' or ev.get('ph')!='X':continue
  left=max(start,origin+ev['ts']);right=min(end,origin+ev['ts']+ev['dur'])
  if right<=left:continue
  v=ev['name'].lower();nm=('collective' if any(k in v for k in ['nccl','all_reduce','allreduce']) else 'expert' if any(k in v for k in ['moe','grouped_gemm','marlin']) else 'attention' if 'flash' in v or 'attn' in v else 'gemm' if 'gemm' in v else 'other')
  hits.append((left,right));sums[nm]+=right-left;top[ev['name']]+=right-left
 if not hits:continue
 hits.sort();l,r=hits[0];busy=0
 for a,b in hits[1:]:
  if a>r:busy+=r-l;l,r=a,b
  else:r=max(r,b)
 busy+=r-l
 summary[f.name]=dict(window_ms=(end-start)/1000,union_ms=busy/1000,categories_ms={k:v/1000 for k,v in sums.items()},share_of_summed_kernel_time={k:v/sum(sums.values()) for k,v in sums.items()},top_ms=[(k,v/1000) for k,v in top.most_common(12)],kernels=len(hits))
Path(f'data/clipped-trace-{tag}.json').write_text(json.dumps(summary,indent=2));print([(k.split('.')[0],round(v['share_of_summed_kernel_time'].get('collective',0)*100,1),round(v['union_ms'],1)) for k,v in summary.items()]);assert len(summary)==4

