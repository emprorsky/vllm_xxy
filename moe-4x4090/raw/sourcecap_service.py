import os,sys,subprocess,json,statistics as st
from pathlib import Path
root=Path.cwd();d=root/'data'
raw=[json.loads((d/f'course-source-cap-r{r}.json').read_text()) for r in range(4)]
src=[x for row in raw for x in row if x['mode']=='source'];full=len(src)==96
exact=all(x['wrong']==0 for x in src)
groups=[]
for q in raw[0]:
 if q['mode']!='source':continue
 a,b,sk=q['a'],q['b'],q['skew']
 pair=[x for x in raw[0] if (x['a'],x['b'],x['skew'])==(a,b,sk)]
 base=next(z for z in pair if z['mode']=='fixed');var=next(z for z in pair if z['mode']=='variable')
 groups.append(dict(a=a,b=b,skew=sk,old_ms=base['median_ms'],new_ms=q['median_ms'],variable_ms=var['median_ms'],gain=base['median_ms']/q['median_ms']-1))
(d/'course-source-cap-summary.json').write_text(json.dumps(dict(complete=full,exact=exact,wrong=sum(x['wrong'] for x in src),elements=sum(x['elements'] for x in src),cases=len(src),shape_results=groups),indent=2))
if not(full and exact):raise SystemExit('excluded from real service by correctness gate')
results=[]
for mode in ['base','cap','cap','base']:
 tag=f'course-eager-caps-{len(results)}-{mode}'
 overlay='source-capacity' if mode=='cap' else 'author-sm89-v2'
 env={**os.environ,'VLLM_MOE_SKIP_PADDING':'0','MINIEP_TRANSPORT':'nccl','MINIEP_OWNER_FIXED':'auto','MINIEP_MODEL_FAMILY':'qwen3_moe','MINIEP_BACKEND':'miniep','EP_OBS_PATH':str(root/'author-miniep')+':'+str(root/overlay),'EP_SOURCE_CAP_OCC':'0.80'}
 with Path('logs',f'trial-{tag}.log').open('w') as log:
  rc=subprocess.run([sys.executable,'serve_author.py',tag,'A','author-compat-client.sh','--timeout','180'],env=env,stdout=log,stderr=subprocess.STDOUT)
 if rc.returncode:raise SystemExit(f'{tag} failed')
 qs=[json.loads(z.read_text()) for z in d.glob(f'replay-{tag}-dev-main-mixed-*.json')]
 acc=[]
 for r in (0,1):
  a=f'course-eager-sm89-dp{r}';b=f'{tag}-dp{r}';subprocess.run([sys.executable,'check_accuracy.py',a,b],check=True);acc.append(json.loads((d/f'accuracy-{a}-{b}.json').read_text())['exact_requests'])
 results.append(dict(tag=tag,group=mode,ready_path_hit='RouteEP per-source NCCL capacity sizes=' in (root/'logs'/('server-'+tag+'.log')).read_text(errors='replace'),tok=st.median(x['total_tps'] for x in qs),p95=st.median(x['ttft_p95_ms'] for x in qs),errors=sum(x['errors'] for x in qs),correct=acc))
 (d/'course-source-cap-abba.json').write_text(json.dumps(results,indent=2))

