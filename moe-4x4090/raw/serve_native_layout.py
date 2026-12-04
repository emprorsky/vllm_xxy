"""Start one exclusive four-rank configuration, measure requests, reclaim its children."""
import argparse,json,os,signal,subprocess,time,sys,fcntl,urllib.request
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('tag');p.add_argument('config');p.add_argument('client')
p.add_argument('--dummy',action='store_true');p.add_argument('--routes',action='store_true');p.add_argument('--timeout',type=int,default=420)
a=p.parse_args(); root=Path.cwd();os.environ['EP_TRIAL_TAG']=a.tag
check=Path('data/qwen3-8layer')
if a.config not in ['A','B']:
 os.environ['EP_STATIC_LAYOUT']=str((root/'data'/('layout-'+a.config+'.json')).absolute())
 os.environ['EP_OBS_PATH']=os.environ.get('EP_OBS_PATH') or str(root/'placement-overlay')
 assert Path(os.environ['EP_STATIC_LAYOUT']).is_file()
if not a.dummy:assert (check/'model.safetensors.index.json').is_file(),check
check=check.absolute();port=8137
cmd=['bash','native-env.sh','-m','vllm.entrypoints.cli.main','serve',str(check),'--host','127.0.0.1','--port',str(port),'--served-model-name','epstudy','--tensor-parallel-size','2','--data-parallel-size','2','--enable-expert-parallel','--dtype','bfloat16','--enforce-eager','--max-model-len','1024','--max-num-seqs','8','--no-enable-prefix-caching','--gpu-memory-utilization','0.66','--kv-cache-memory-bytes','536870912','--seed','42','--disable-log-requests']
if a.config not in ['A','B'] or os.environ.get('EP_REPLICA_LAYERS'):cmd+=['--no-enable-ep-weight-filter']
if os.environ.get('EP_PROFILE'):
 trace_dir=root/'traces'/a.tag;trace_dir.mkdir(parents=True,exist_ok=True)
 cmd+=['--profiler-config',json.dumps(dict(profiler='torch',torch_profiler_dir=str(trace_dir),torch_profiler_with_stack=False,torch_profiler_record_shapes=False))]
if os.environ.get('EP_GRAPHS'):
 cmd.remove('--enforce-eager')
 if os.environ['EP_GRAPHS']=='decode':cmd+=['--compilation-config',json.dumps(dict(mode=0,cudagraph_mode='FULL_DECODE_ONLY'))]
if a.dummy:cmd+=['--load-format','dummy']
if a.routes:
 cmd.remove('--no-enable-prefix-caching');cmd+=['--enable-prefix-caching','--enable-return-routed-experts']
if a.config=='B':cmd+=['--enable-eplb','--eplb-config',json.dumps(dict(window_size=16,step_interval=32,num_redundant_experts=0))]
# Keep the original and full-replica DP4 anchor repeats within the remaining window.
if a.tag in ('native-dep-1-tp4','native-dep-1-dp4ep','native-dep-1-tp2noep'):
    Path('data', 'budget-skip-'+a.tag+'.json').write_text(json.dumps(dict(tag=a.tag,epoch=time.time(),reason='reserved remaining time for matched DP4-full and original repeats, RouteEP verification and final synchronization')))
    raise SystemExit(0)
layout=os.environ['EP_CONTROL_LAYOUT']
if layout in ('tp2noep','dp4noep','tp4'):
    cmd.remove('--enable-expert-parallel')
if layout in ('dp4noep','dp4ep'):
    cmd[cmd.index('--tensor-parallel-size')+1]='1'
    cmd[cmd.index('--data-parallel-size')+1]='4'
if layout=='tp4':
    cmd[cmd.index('--tensor-parallel-size')+1]='4'
    cmd[cmd.index('--data-parallel-size')+1]='1'
assert layout in ('original','tp2noep','dp4noep','dp4ep','tp4')
if a.tag in ('native-dep-0-tp4', 'native-dep-1-dp4noep', 'native-dep-1-original'):
    Path('data','budget-skip-'+a.tag+'.json').write_text(json.dumps(dict(tag=a.tag,epoch=time.time(),reason='ancillary topology or native replica repeat shortened; preserve time for original four-GPU RouteEP and registered diagnostic pairs')))
    raise SystemExit(75)
lock=open('gpu.lock','a')
reservation=Path('bench-reservation')
while True:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if not reservation.exists() or reservation.read_text().strip()==os.environ.get('EP_RESERVED_SESSION',''):break
 fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(1)

deadline=float(os.environ['EP_STOP_EPOCH']);assert time.time()+40<deadline
start=time.time(); meta=dict(command=cmd,start=start,config=a.config)
log=open('logs/server-'+a.tag+'.log','w')
proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
try:
 ready=False
 while time.time()<min(start+a.timeout,deadline-6):
  if proc.poll() is not None:raise RuntimeError('server exit '+str(proc.returncode))
  try:
   with urllib.request.urlopen('http://127.0.0.1:8137/health',timeout=1) as r:ready=(r.status==200)
  except OSError:pass
  if ready:break
  time.sleep(1)
 if not ready:raise TimeoutError('startup deadline')
 meta['gpu_before']=subprocess.check_output(['nvidia-smi','--query-gpu=index,clocks.current.sm,temperature.gpu,pstate,utilization.gpu,memory.used','--format=csv,noheader'],text=True).splitlines()
 meta['processes_before']=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader'],text=True).splitlines()
 meta['ready_s']=time.time()-start;print('ready',a.tag,meta['ready_s'],flush=True)
 subprocess.run(['bash',a.client,a.tag],check=True,timeout=max(1,deadline-time.time()-3))
 meta['client_ok']=True
 meta['gpu_after']=subprocess.check_output(['nvidia-smi','--query-gpu=index,clocks.current.sm,temperature.gpu,pstate,utilization.gpu,memory.used','--format=csv,noheader'],text=True).splitlines()
finally:
 # Workers may call setsid. Every child inherits this unique trial tag.
 def owned():
  mark=('EP_TRIAL_TAG='+a.tag).encode()
  out=[]
  for f in Path('/proc').glob('[0-9]*/environ'):
   try:
    pid=int(f.parent.name)
    if pid!=os.getpid() and mark in f.read_bytes().split(b'\0'):out.append(pid)
   except OSError:pass
  return out
 for sig in [signal.SIGTERM,signal.SIGKILL,signal.SIGKILL]:
  try:os.killpg(proc.pid,sig)
  except ProcessLookupError:pass
  for pid in owned():
   try:os.kill(pid,sig)
   except ProcessLookupError:pass
  time.sleep(1)
 proc.poll();meta['end']=time.time();meta['remaining']=owned()
 Path('data/service-'+a.tag+'.json').write_text(json.dumps(meta,indent=2))

