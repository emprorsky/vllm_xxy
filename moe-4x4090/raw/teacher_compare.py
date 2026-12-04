import sys,os,json,subprocess,time,statistics as st
from pathlib import Path
d=Path('data')
while not (d/'confirmed-H2.json').exists():time.sleep(5)
f=json.loads((d/'frozen-H2.json').read_text());o={}
for group in ['A1','W1','W2','A2']:
 tag='teacher-'+group;s=f['groups'][group[0]]
 with Path('logs',f'trial-{tag}.log').open('w') as log:
  rc=subprocess.run([sys.executable,'serve_batch.py',tag,s['config'],'teacher-client.sh','--timeout','200'],env={**os.environ,**s['env']},stdout=log,stderr=subprocess.STDOUT)
 if rc.returncode:continue
 for rank in [0,1]:
  for batch in [1,4]:
   def read(g):return json.loads((d/f'teacher-teacher-{g}-dp{rank}-b{batch}.json').read_text())
   a=read('A1');b=read(group);assert [(x['id'],x['step']) for x in a]==[(x['id'],x['step']) for x in b] and len(a)==48
   diffs=[];agreements=[];overlaps=[];margins=[];outside=0
   for x,y in zip(a,b):
    key='token_id:'+str(x['source']);overlaps.append(len(x['top'].keys()&y['top'].keys())/5);agreements.append(x['chosen']==y['chosen'])
    if key in x['top'] and key in y['top']:diffs.append(abs(x['top'][key]-y['top'][key]))
    else:outside+=1
    if x['chosen']!=y['chosen']:
     z=sorted(x['top'].values(),reverse=True);margins.append(z[0]-z[1])
   o[f'{group}-dp{rank}-b{batch}']=dict(positions=len(a),top1_agree=sum(agreements),mean_top5_overlap=st.mean(overlaps),shared_target_logp=len(diffs),outside_top5=outside,mean_abs_target_logp=st.mean(diffs) if diffs else None,max_abs_target_logp=max(diffs,default=None),disagreement_baseline_margins=margins)
 (d/'teacher-forced-comparison.json').write_text(json.dumps(o,indent=2))

