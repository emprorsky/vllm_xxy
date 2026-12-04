from pathlib import Path
import json
p=Path('data');base=json.loads((p/'layout-A.json').read_text());d=json.loads((p/'layout-D.json').read_text())
scores=json.loads((p/'layout-scores.json').read_text())
def value(g,l):return next(v['busiest_mean'] for v in scores if v['split']=='dev' and v['layer']==l and v['group']==g)
order=sorted(range(8),key=lambda l:value('D',l)/value('A',l))
for tag,layers in [(f'L{i}',[i]) for i in range(8)]+[('S2',order[:2]),('S4',order[:4])]:
 m=[d[i] if i in layers else base[i] for i in range(8)];(p/f'layout-{tag}.json').write_text(json.dumps(m))
(p/'layer-selection-dev.json').write_text(json.dumps([dict(layer=l,D_to_A=value('D',l)/value('A',l)) for l in order],indent=2))

