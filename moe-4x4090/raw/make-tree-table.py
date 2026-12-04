import json,ast,statistics as st
from pathlib import Path
p=Path('data');table={};tot=[]
def postfix(tree):
 if isinstance(tree,int):return [tree]
 return postfix(tree[0])+postfix(tree[1])+[4]
# Store numerical tree per direction and physical root; make ties deterministic.
for r in range(4):
 xs=json.loads((p/f'nccl-tree-rank{r}.json').read_text());assert len(xs)==40
 for x in xs:
  s=x['sizes'];key=','.join(map(str,[r,s[0],s[2]]));supported=x['perfect'];order=(min(supported,key=lambda k:(k!='fp32',k)) if supported else max(x['scores'],key=x['scores'].get))
  code=99999 if order=='fp32' else sum(v*(5**i) for i,v in enumerate(postfix(ast.literal_eval(order))))
  q=table.setdefault(key,[]);q.append(dict(order=order,code=code,match=x['best'],perfect=bool(supported)));tot.append(x['best'])
out={k:dict(code=v[0]['code'],order=v[0]['order'],perfect=all(z['perfect'] for z in v) and len(set(z['code'] for z in v))==1,min_match=min(z['match'] for z in v)) for k,v in table.items()}
(p/'nccl-trees.json').write_text(json.dumps(out,indent=2));print('exact',sum(x['perfect'] for x in out.values()),'of',len(out),'median_fraction',st.median(tot),'distinct',sorted(set(x['order'] for x in out.values())))

