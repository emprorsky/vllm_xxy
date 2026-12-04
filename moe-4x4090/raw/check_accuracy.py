"""Paired generation and teacher-forced first output log probabilities; retain every discrepancy."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('ref');p.add_argument('candidate');a=p.parse_args()
def load(tag):
 d=json.loads(Path(f'data/replay-{tag}-correct-correct-mixed-0.json').read_text())
 return {r['id']:r for r in d['rows'] if r['success']}
ref=load(a.ref);cand=load(a.candidate);assert len(ref)==len(cand)==16 and ref.keys()==cand.keys()
diff=[];maxlp=0;total=0;equal=0
for k,row in ref.items():
 c=cand[k];x=row['output_ids'];y=c['output_ids'];assert len(x)==len(y)==8
 equal+=sum(i==j for i,j in zip(x,y));total+=len(x)
 # Same token history until first mismatch, compare logprobs on common returned support.
 for n,(i,j) in enumerate(zip(x,y)):
  l=row['top_logprobs'][n];r=c['top_logprobs'][n];common=l.keys()&r.keys()
  if common:maxlp=max(maxlp,max(abs(l[h]-r[h]) for h in common))
  if i!=j:break
 if x!=y:diff.append(dict(id=k,reference=x,candidate=y))
summary=dict(ref=a.ref,candidate=a.candidate,exact_requests=len(ref)-len(diff),requests=len(ref),equal_positions=equal,total_positions=total,max_logprob_delta_on_common_prefix_top5=maxlp,disagreements=diff)
Path(f'data/accuracy-{a.ref}-{a.candidate}.json').write_text(json.dumps(summary,indent=2));print({k:v for k,v in summary.items() if k!='disagreements'})

