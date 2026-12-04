"""Read-only accounting after the experiment watchdog has reclaimed its process tree."""
import os,time,json,collections
from pathlib import Path
root=Path.cwd();d=root/'data';logs=root/'logs';rep=root/'reports';stop=json.loads((root/'stopped.json').read_text());clock=json.loads((root/'clock.json').read_text());assert clock['stop']['epoch']<=time.time()<clock['end']['epoch']
groups={'59-cross-H2':[f'xval-H2-{i}-{g}' for i in (0,1) for g in 'ABW'],
'62-deployment-controls':[f'native-dep-{i}-{t}' for i in (0,1) for t in ('original','tp2noep','dp4noep','dp4ep','tp4')],
'70-tail-layers':[f'graph-repfix-tree-{n}' for n in [4,2,6,1]],'71-eplb-roi':['eplb-roi-'+c for c in ['1.30','0.00','1.12','1.48']],
'73-local-reduce-tiles':[f'tree-tiles-{i}-{g}' for i,g in enumerate(['default','tuned','tuned','default'])],
'75-common-prefix-correctness':['teacher-'+s for s in ['A1','W1','W2','A2']],
'76-offered-rate-retry':[f'offered-{i}-{s}' for i in (0,1) for s in ('graph-A','graph-repfix-tree-8')],
'77-author-source-cap':[f'course-eager-caps-{i}-{g}' for i,g in enumerate(['base','cap','cap','base'])],
'80-empirical-placement':['cost-layout-CostCount','cost-layout-CostTime'],'81-author-paired-and-hits':['course-cap-window'],'82-figures-and-abcd':['trace-graph-'+g for g in 'BCD'],
'84-native-replica-budget':['native-bgt-diag4','native-bgt-1-0','native-bgt-2-4','native-bgt-3-4','native-bgt-4-0'],
'86-source-cap-traffic':[f'source-skew-{i}-{g}' for i,g in enumerate(['base','cap','cap','base'])]}
rows=[]
for job,tags in groups.items():
 rcfile=logs/(job+'.rc');rc=rcfile.read_text().strip() if rcfile.exists() else None
 for tag in tags:
  meta=d/f'service-{tag}.json';skip=d/f'budget-skip-{tag}.json';stream=logs/f'server-{tag}.log';launch=logs/f'trial-{tag}.log'
  if meta.exists():
   v=json.loads(meta.read_text());state='完整' if v.get('client_ok') else '截止时截断（已启动）' if v.get('end',0)>=clock['stop']['epoch']-5 else '运行未通过'
  elif skip.exists():state='按预算主动省略'
  elif stream.exists():state='截止时截断（已启动）'
  elif tag in ('native-bgt-3-4','native-bgt-4-0','native-dep-0-tp4','native-dep-1-dp4ep','native-dep-1-tp4','native-dep-1-tp2noep','native-dep-1-dp4noep','native-dep-1-original') and (d/'final-scope-decision.json').exists():state='按预算主动省略'
  elif launch.exists() or job in stop['truncated'] or rc=='7':state='截止时截断（未轮到 GPU）'
  else:state='未形成完整试验'
  rows.append(dict(job=job,tag=tag,status=state,job_exit=rc,metadata=meta.name if meta.exists() else None))
counts=dict(collections.Counter(v['status'] for v in rows));(rep/'cutoff-rounds.json').write_text(json.dumps(dict(coverage='supplementary registered service groups listed below; H1/H2 independently completed and audited',gpu_cutoff=stop,counts=counts,rounds=rows),ensure_ascii=False,indent=2))
lines=['# 截止时的实验状态','', 'H1/H2 两个正式确认集的 30 次启动、90 个完整周期另见 [独立审计](../data/formal-independent-audit.json)。以下只列追加服务的计划轮次，单层实验另有专门记录。','','| 状态 | 轮次 |','|---|---:|']+[f'| {k} | {v} |' for k,v in counts.items()]+['','| 作业 | 轮次 | 状态 |','|---|---|---|']+[f"| {r['job']} | {r['tag']} | {r['status']} |" for r in rows]+['','[逐项机器可读清单](cutoff-rounds.json) · [最终停机记录](stop-verified.json)']
(rep/'截止状态.md').write_text('\n'.join(lines)+'\n')

