import json
from pathlib import Path
d=Path('data');o={}
for mode,n in [('shapes',45),('simple',12),('channels4',12)]:
 files=[d/f'replica-stress-{mode}-rank{i}.json' for i in range(4)]
 if not all(f.exists() for f in files):continue
 q=[x for f in files for x in json.loads(f.read_text())]
 assert len(q)==n*3*4
 failures=[x for x in q if x['wrong']];o[mode]=dict(comparisons=sum(x['elements'] for x in q),cases=len(q),wrong_elements=sum(x['wrong'] for x in q),bad_cases=len(failures),maxerr=max(x['maxerr'] for x in q),example=failures[:5])
(d/'replica-oracle-stress-summary.json').write_text(json.dumps(o,indent=2))

