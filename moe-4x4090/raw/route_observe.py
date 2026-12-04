import json,os
from pathlib import Path
_seen=set()
def shape(sp,g,sizes,x,w,i,extra):
 key=(sp,tuple(sizes),tuple(x.shape),str(w.dtype),str(i.dtype),extra is None)
 if key in _seen or len(_seen)>=80:return
 _seen.add(key)
 f=Path(os.environ['EP_RESULT_DIR'])/'data'/('dispatch-'+os.environ['EP_TRIAL_TAG']+'-'+str(os.getpid())+'.jsonl')
 with f.open('a') as sink:print(json.dumps(dict(sp=sp,world=g.world_size,rank=g.rank_in_group,sizes=sizes,shape=list(x.shape),dtype=str(x.dtype),weight_dtype=str(w.dtype),ids_dtype=str(i.dtype),extra=extra is not None)),file=sink)

