"""Match native A/B/C/D graph diagnostics on identical 16-request CPU windows."""
import sys,os,subprocess,json
from pathlib import Path
root=Path.cwd();d=root/'data'
for group in ['B','C','D']:
 t='trace-graph-'+group;env={**os.environ,'EP_GRAPHS':'default','EP_PROFILE':'1'}
 with (root/'logs'/f'trial-{t}.log').open('w') as log:
  rc=subprocess.run([sys.executable,'serve_batch.py',t,group,'profile-client.sh','--timeout','215'],env=env,stdout=log,stderr=subprocess.STDOUT)
 if rc.returncode:continue
 subprocess.run([sys.executable,'clip_trace.py',t],check=True)

