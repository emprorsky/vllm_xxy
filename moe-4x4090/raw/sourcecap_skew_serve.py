import os,sys,subprocess,json,statistics as st
from pathlib import Path
root=Path.cwd();d=root/'data';out=[]
for i,group in enumerate(['base','cap','cap','base']):
 tag=f'source-skew-{i}-{group}';overlay='source-capacity' if group=='cap' else 'author-sm89-v2'
 env={**os.environ,'VLLM_MOE_SKIP_PADDING':'0','MINIEP_TRANSPORT':'nccl','MINIEP_OWNER_FIXED':'auto','MINIEP_MODEL_FAMILY':'qwen3_moe','MINIEP_BACKEND':'miniep','EP_OBS_PATH':str(root/'author-miniep')+':'+str(root/overlay),'EP_SOURCE_CAP_OCC':'0.80'}
 with Path('logs',f'trial-{tag}.log').open('w') as log:
  rc=subprocess.run([sys.executable,'serve_author.py',tag,'A','skew-traffic-client.sh','--timeout','200'],env=env,stdout=log,stderr=subprocess.STDOUT)
 if rc.returncode:continue
 for mode in ['balanced','skew','single']:
  a=[json.loads(f.read_text()) for f in d.glob(f'replay-{tag}-{mode}-dev-main-mixed-*.json')];assert len(a)==3 and all(v['errors']==0 for v in a)
  counts=[sum(r['requested_dp']==str(k) for r in a[0]['rows']) for k in (0,1)];assert counts=={'balanced':[24,24],'skew':[42,6],'single':[48,0]}[mode]
  out.append(dict(tag=tag,group=group,mode=mode,counts=counts,tps=st.median(v['total_tps'] for v in a),p95=st.median(v['ttft_p95_ms'] for v in a),errors=sum(v['errors'] for v in a)))
 (d/'source-cap-serving-skew.json').write_text(json.dumps(out,indent=2))

