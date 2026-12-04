import os,sys,json,time
from pathlib import Path
from collections import Counter
q=Counter();amount=Counter();root=Path(os.environ.get('TRITON_CACHE_DIR',str(Path.home()/'.triton/cache')))
for p in root.glob('*/*.cubin'):
 n=p.stem
 if n not in ['gate_up_swiglu','gate_up_swiglu_runtime','count_and_prefix','count_and_prefix_runtime','compact_rows','compact_rows_runtime']:continue
 q[n]+=1;amount[n]+=p.stat().st_size
Path('data/cache-'+sys.argv[1]+'.json').write_text(json.dumps(dict(time=time.time(),cache=str(root),compiled_objects=q,bytes=amount),indent=2));print(q)

