import os,sys,time,json,signal,subprocess,uuid,pathlib
p=pathlib.Path(__file__).resolve().parent; j=json.loads((p/'clock.json').read_text());stop=j['stop']['epoch']; end=j['end']['epoch']
token=uuid.uuid4().hex;tag='MINIEP_EXPERIMENT_ID';marker=(tag+'='+token).encode()
(p/'runid').write_text(token)
def log(s):
 with (p/'supervisor.log').open('a') as f:print(time.strftime('%Y-%m-%dT%H:%M:%S%z'),s,file=f)
def members():
 ret=[]
 for e in pathlib.Path('/proc').glob('[0-9]*'):
  try:
   if marker in (e/'environ').read_bytes().split(b'\0'):ret.append(int(e.name))
  except (OSError,PermissionError):pass
 return ret
active={}
while time.time()<stop:
 for f in sorted((p/'jobs').glob('*.ready')):
  if time.time()>=stop:break
  sh=f.with_suffix('.running');f.rename(sh)
  out=(p/'logs'/(sh.stem+'.log')).open('ab')
  proc=subprocess.Popen(['bash',str(sh)],cwd=p,start_new_session=True,env={**os.environ,tag:token,'EP_STOP_EPOCH':str(stop),'EP_RESULT_DIR':str(p)},stdout=out,stderr=subprocess.STDOUT)
  active[sh.stem]=(proc,out);log('start '+sh.stem+' '+str(proc.pid))
 for n,(proc,out) in list(active.items()):
  if proc.poll() is not None:out.close();(p/'logs'/(n+'.rc')).write_text(str(proc.returncode));log('exit '+n+' '+str(proc.returncode));del active[n]
 time.sleep(.5)
log('cutoff: reclaiming owned groups and tagged workers')
for sig in [signal.SIGTERM,signal.SIGKILL,signal.SIGKILL]:
 for proc,out in active.values():
  if proc.poll() is None:
   try:os.killpg(proc.pid,sig)
   except ProcessLookupError:pass
 for pid in members():
  try:os.kill(pid,sig)
  except ProcessLookupError:pass
 time.sleep(1)
for n in active:(p/'logs'/(n+'.rc')).write_text('cutoff')
(p/'stopped.json').write_text(json.dumps(dict(time=time.time(),remaining=members(),truncated=list(active))))
log('stopped')
