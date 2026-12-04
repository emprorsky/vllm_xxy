"""Narrow ancillary native topology screening to reverse repeats of the paired deployment question."""
from pathlib import Path
import json,time,datetime
root=Path.cwd();p=root/'serve_native_layout.py'
if p.exists():
 s=p.read_text();key="layout=os.environ['EP_CONTROL_LAYOUT']";assert s.count(key)==1
 body="""# Keep the original and full-replica DP4 anchor repeats within the remaining window.
if a.tag in ('native-dep-1-tp4','native-dep-1-dp4ep','native-dep-1-tp2noep'):
    Path('data', 'budget-skip-'+a.tag+'.json').write_text(json.dumps(dict(tag=a.tag,epoch=time.time(),reason='reserved remaining time for matched DP4-full and original repeats, RouteEP verification and final synchronization')))
    raise SystemExit(0)
"""
 if 'budget-skip-' not in s:p.write_text(s.replace(key,body+key))
p=Path('extended_report.py');s=p.read_text();old="def link(key):return '[原始 JSON](../data/'+key+'.json)'";new="def link(key):return '[原始 JSON](../data/'+key+'.json)' if (p/(key+'.json')).exists() else '本项完整汇总尚未产生。'"
if old in s:p.write_text(s.replace(old,new))

