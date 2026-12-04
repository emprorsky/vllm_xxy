from pathlib import Path
import json,time
decisions={
 'serve_native_layout.py':['native-dep-0-tp4','native-dep-1-dp4noep','native-dep-1-original'],
 'serve_native_budget.py':['native-bgt-3-4','native-bgt-4-0']
}
for file,tags in decisions.items():
 p=Path(file)
 if not p.exists():continue
 s=p.read_text();anchor="lock=open('gpu.lock','a')";assert s.count(anchor)==1
 body="if a.tag in "+repr(tuple(tags))+":\n    Path('data','budget-skip-'+a.tag+'.json').write_text(json.dumps(dict(tag=a.tag,epoch=time.time(),reason='ancillary topology or native replica repeat shortened; preserve time for original four-GPU RouteEP and registered diagnostic pairs')))\n    raise SystemExit(75)\n"
 if 'ancillary topology or native replica repeat shortened' not in s:p.write_text(s.replace(anchor,body+anchor))
Path('data/final-scope-decision.json').write_text(json.dumps(dict(epoch=time.time(),reason='recent boots need 44–107 seconds, primary H1/H2 and kernel replication completed; protect source capacity, paired comparison and actual workload profiling',ancillary_skips=decisions),indent=2))

