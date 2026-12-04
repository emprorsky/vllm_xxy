"""Compare the smallest nonzero equal replica budget with zero using native EPLB."""
import sys,os,json,subprocess,statistics as st
from pathlib import Path
root=Path.cwd();d=root/'data';s=(root/'serve_batch.py').read_text();old='num_redundant_experts=0'
assert s.count(old)==1
launcher=root/'serve_native_budget.py';launcher.write_text(s.replace(old,"num_redundant_experts=int(os.environ['EP_NATIVE_EXTRA_SLOTS'])"))
src=next((root.parent/'stage1-20261204-0437').glob('vllm-d79*/vllm'));dst=root/'native-budget-diag'/'vllm'
dst.parent.mkdir(exist_ok=True)
if not dst.exists():subprocess.run(['cp','-as',str(src),str(dst)],check=True)
rel=Path('distributed/eplb/eplb_state.py');base=(src/rel).read_text()
a='            logical_expert_load_window = torch.zeros('
needle="""            if not is_profile and rank_mapping is None:
                import json as _json, os as _os
                from pathlib import Path as _Path
                import torch.distributed as _dist
                raw = expert_load_window.sum(dim=0).clone()
                _dist.all_reduce(raw, group=ep_group)
                if ep_rank == 0:
                    with gpu_sync_allowed():
                        counts=raw.cpu().tolist()
                        mapping=physical_to_logical.cpu().tolist()
                    capfile=_Path(_os.environ['EP_RESULT_DIR'])/'data'/'native-budget-active.jsonl'
                    with capfile.open('a') as fh:
                        fh.write(_json.dumps(dict(mapping=mapping,counts=counts))+'\\n')
"""
assert base.count(a)==1
p=dst/rel;t=p.with_suffix('.new');t.write_text(base.replace(a,needle+a));t.replace(p)
out=[]
for seq,slots in enumerate([4,0,4,4,0]):
 diag=seq==0;tag='native-bgt-diag4' if diag else f'native-bgt-{seq}-{slots}'
 env={**os.environ,'EP_NATIVE_EXTRA_SLOTS':str(slots),'EP_GRAPHS':'default'}
 if diag:env['EP_OBS_PATH']=str(dst.parent)
 with Path(f'logs/trial-{tag}.log').open('w') as log:
  rc=subprocess.run([sys.executable,str(launcher),tag,'B','tune-client.sh','--timeout','205'],env=env,stdout=log,stderr=subprocess.STDOUT)
 if rc.returncode:continue
 if diag:
  srcrows=[json.loads(l) for l in (d/'native-budget-active.jsonl').read_text().splitlines()];examples=[];branches=0;dup=0;bihit=0;opps=0
  for j,v in enumerate(srcrows):
   for layer,(m,c) in enumerate(zip(v['mapping'],v['counts'])):
    assert len(m)==132 and len(c)==132
    branches+=sum(c);ids=set(x for x in m if x>=0 and m.count(x)>1)
    for expert in ids:
     cs=[z for k,z in zip(m,c) if k==expert];dup+=sum(cs);opps+=1
     if sum(k>0 for k in cs)>1:
      bihit+=1
      if len(examples)<8:examples.append(dict(window=j,layer=layer,logical=expert,physical=[i for i,v in enumerate(m) if v==expert],load=cs))
  (d/'native-budget-replica-hits.json').write_text(json.dumps(dict(windows=len(srcrows),physical_slots=132,branches=branches,branches_on_replicated_experts=dup,replicated_expert_windows=opps,both_slots_active=bihit,examples=examples),indent=2));continue
 qs=[json.loads(x.read_text()) for x in d.glob(f'replay-{tag}-dev-main-mixed-*.json')];acc=[]
 for r in (0,1):
  a=f'graph-A-dp{r}';b=f'{tag}-dp{r}';subprocess.run([sys.executable,'check_accuracy.py',a,b],check=True);acc.append(json.loads((d/f'accuracy-{a}-{b}.json').read_text())['exact_requests'])
 meta=json.loads((d/f'service-{tag}.json').read_text());out.append(dict(tag=tag,slots=slots,tps=st.median(x['total_tps'] for x in qs),p95=st.median(x['ttft_p95_ms'] for x in qs),correct=acc,errors=sum(x['errors'] for x in qs),ready_gpu=meta['gpu_before']))
 (d/'native-budget-abba.json').write_text(json.dumps(out,indent=2))

