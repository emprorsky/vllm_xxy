from pathlib import Path
import json
d=Path('data');out={}
for k in 'ABCD':
 f=d/f'clipped-trace-trace-graph-{k}.json'
 if not f.exists():continue
 src=json.loads(f.read_text());assert len(src)==4
 out[k]=dict(rank_stats=[dict(worker=a,window_ms=v['window_ms'],busy_union_ms=v['union_ms'],expert_ms=v['categories_ms'].get('expert',0),collective_ms=v['categories_ms'].get('collective',0),collective_share=v['share_of_summed_kernel_time'].get('collective',0),kernels=v['kernels']) for a,v in src.items()])
(d/'abcd-profile-summary.json').write_text(json.dumps(out,indent=2))

