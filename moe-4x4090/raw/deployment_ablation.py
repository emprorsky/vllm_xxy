"""Native-only deployment controls. Preserve model, total GPUs, Graph, client and per-worker KV."""
from pathlib import Path
import os,sys,subprocess,json,statistics as st
root=Path.cwd();d=root/'data';p=root/'serve_native_layout.py'
base=(root/'serve_batch.py').read_text()
new="""layout=os.environ['EP_CONTROL_LAYOUT']
if layout in ('tp2noep','dp4noep','tp4'):
    cmd.remove('--enable-expert-parallel')
if layout in ('dp4noep','dp4ep'):
    cmd[cmd.index('--tensor-parallel-size')+1]='1'
    cmd[cmd.index('--data-parallel-size')+1]='4'
if layout=='tp4':
    cmd[cmd.index('--tensor-parallel-size')+1]='4'
    cmd[cmd.index('--data-parallel-size')+1]='1'
assert layout in ('original','tp2noep','dp4noep','dp4ep','tp4')
"""
p.write_text(base.replace("lock=open('gpu.lock','a')",new+"lock=open('gpu.lock','a')"))
layouts=['original','tp2noep','dp4noep','dp4ep','tp4']
summary={}
for pos,grp in enumerate((layouts,layouts[::-1])):
 for layout in grp:
  tag=f'native-dep-{pos}-{layout}';env={**os.environ,'EP_CONTROL_LAYOUT':layout,'EP_GRAPHS':'default'}
  meta=d/f'service-{tag}.json'
  if not meta.is_file():
   with (root/'logs'/f'trial-{tag}.log').open('w') as log:
    r=subprocess.run([sys.executable,str(p),tag,'A','layout-client.sh','--timeout','230'],env=env,stdout=log,stderr=subprocess.STDOUT)
  if not meta.exists() or not json.loads(meta.read_text()).get('client_ok'):continue
  o=json.loads(meta.read_text());vals=[json.loads(q.read_text()) for q in d.glob(f'replay-{tag}-dev-main-mixed-*.json')];assert len(vals)==5 and sum(v['errors'] for v in vals)==0
  dec=[json.loads(q.read_text()) for q in d.glob(f'replay-{tag}-dev-decode-mixed-*.json')];assert len(dec)==2
  summary.setdefault(layout,[]).append(dict(boot=pos,tps=st.median(v['total_tps'] for v in vals),p95=st.median(v['ttft_p95_ms'] for v in vals),decode_tps=st.median(v['total_tps'] for v in dec),gpu_before=o['gpu_before'],command=o['command']))
  (d/'native-deployment-controls.json').write_text(json.dumps(summary,indent=2))

