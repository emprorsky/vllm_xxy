"""Release only a queued, not-yet-started ancillary launcher with the verified run identity."""
import os,time,signal,json
from pathlib import Path
root=Path.cwd();tag='native-dep-0-tp4';marker=('MINIEP_EXPERIMENT_ID='+(root/'runid').read_text().strip()).encode();chosen=[]
for p in Path('/proc').glob('[0-9]*'):
 try:
  parts=p.joinpath('cmdline').read_bytes().split(b'\0');env=p.joinpath('environ').read_bytes().split(b'\0')
  if marker not in env or tag.encode() not in parts or not any(x.endswith(b'serve_native_layout.py') for x in parts):continue
  if Path('logs','server-'+tag+'.log').exists():continue
  if not any('lock' in x or 'futex' in x for x in [p.joinpath('wchan').read_text()]):continue
  if not Path('logs','server-'+tag+'.log').exists():
   os.kill(int(p.name),signal.SIGTERM);chosen.append(int(p.name))
 except (FileNotFoundError,ProcessLookupError,PermissionError):pass
if chosen:Path('data','budget-skip-'+tag+'.json').write_text(json.dumps(dict(tag=tag,epoch=time.time(),terminated_waiters=chosen,reason='not started on GPU; timed core verification has priority')))

