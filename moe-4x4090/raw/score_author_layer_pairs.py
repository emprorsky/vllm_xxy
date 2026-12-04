from pathlib import Path
import json,statistics as st
d=Path('data');vs=[json.loads((d/f'source-cap-paired-r{i}.json').read_text()) for i in range(4)];assert all(len(s)==40 for s in vs);a=vs[0]
summ=[]
for shape in [(1,256),(64,192),(128,128),(0,32)]:
 for sk in (0,4):
  rows=[v for v in a if (v['a'],v['b'])==shape and v['skew']==sk]
  old=st.median(q['old_ms'] for q in rows);new=st.median(q['new_ms'] for q in rows);summ.append(dict(shape=shape,skew=sk,old_ms=old,new_ms=new,throughput_ratio=old/new,latency_change=new/old-1,paired_wins=sum(q['old_ms']>q['new_ms'] for q in rows),blocks=5,payload_row_reduction=1-(max(1,shape[0])+max(1,shape[1]))/(2*max(shape))))
(d/'source-cap-paired-summary.json').write_text(json.dumps(dict(cases=sum(map(len,vs)),wrong=sum(x['wrong'] for s in vs for x in s),elements=sum(x['elements'] for s in vs for x in s),per_shape=summ),indent=2))

