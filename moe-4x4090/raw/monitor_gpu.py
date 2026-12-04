"""Sample high-water and activity without creating a CUDA context."""
import os,time,csv,subprocess
from pathlib import Path
cutoff=int(os.environ['EP_STOP_EPOCH'])-55
p=subprocess.Popen(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu,power.draw,clocks.sm','--format=csv,noheader,nounits','--loop-ms=500'],stdout=subprocess.PIPE,text=True,bufsize=1)
with Path('data/live-gpu-samples.csv').open('w') as file:
 writer=csv.writer(file);writer.writerow(['epoch','rank','used_mib','gpu_busy_percent','power_w','sm_mhz'])
 try:
  for line in p.stdout:
   if time.time()>=cutoff:break
   vs=[a.strip() for a in line.split(',')]
   if len(vs)==5 and vs[0].isdigit():
    writer.writerow([time.time(),*vs])
    if vs[0]=='3':file.flush()
 finally:p.terminate();p.wait(5)

