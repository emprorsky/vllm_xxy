import os,sys,subprocess,json,collections
from pathlib import Path
root=Path.cwd();d=root/'data';src=root/'source-capacity'/'mini_ep';dst=root/'source-cap-diag'/'mini_ep';dst.parent.mkdir(exist_ok=True)
if not dst.exists():subprocess.run(['cp','-as',str(src),str(dst)],check=True)
rel='integration/runner.py';base=(src/rel).read_text();anchor='        gate_up_weights = self.routed_experts.w13_weight';i=base.index(anchor,base.index('        source_caps = None'))
code="""        if os.path.isfile(os.environ['EP_CAP_WINDOW']):
            cnt = getattr(MiniEPRunner, "_cap_events", 0)
            if cnt < 2000:
                import json
                _rank = torch.distributed.get_rank(self.ep_group)
                with open(os.environ['EP_CAP_WINDOW'] + '-r' + str(_rank) + '.jsonl', 'a') as f:
                    f.write(json.dumps([ep_sizes, source_caps is not None]) + '\\n')
                MiniEPRunner._cap_events = cnt + 1
"""
f=dst/rel;t=f.with_suffix('.new');t.write_text(base[:i]+code+base[i:]);t.replace(f)
tag='course-cap-window';env={**os.environ,'VLLM_MOE_SKIP_PADDING':'0','MINIEP_TRANSPORT':'nccl','MINIEP_OWNER_FIXED':'auto','MINIEP_MODEL_FAMILY':'qwen3_moe','MINIEP_BACKEND':'miniep','EP_OBS_PATH':str(root/'author-miniep')+':'+str(root/'source-cap-diag'),'EP_SOURCE_CAP_OCC':'0.80','EP_CAP_WINDOW':str(d/'source-cap-window-active')}
with Path('logs',f'trial-{tag}.log').open('w') as log:
 subprocess.run([sys.executable,'serve_author.py',tag,'A','sourcecap-window.sh','--timeout','190'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
results={}
for n in range(4):
 a=[json.loads(q) for q in (d/f'source-cap-window-active-r{n}.jsonl').read_text().splitlines()]
 results[n]=dict(calls=len(a),hits=sum(bool(h) for _,h in a),how_many_rows_saved=sum(4*max(shape)-sum(max(1,x) for x in shape) for shape,hit in a if hit),layouts=dict(collections.Counter(str(shape) for shape,hit in a if hit)))
(d/'source-cap-window-usage.json').write_text(json.dumps(results,indent=2))

