from pathlib import Path
p=Path('extended_report.py');s=p.read_text();anchor="doc.extend(['## 任务级审计'"
block="""vs=read('source-cap-serving-skew',[]);rows=[]
for mode in ('balanced','skew','single'):
 for group in ('base','cap'):
  x=[q for q in vs if q['mode']==mode and q['group']==group]
  if x:rows.append([mode,group,str(x[0]['counts']),len(x),q(st.median(j['tps'] for j in x)),q(st.median(j['p95'] for j in x),1),sum(j['errors'] for j in x)])
section('RouteEP 服务在不同 DP 流量倾斜下的表现','个人改动只改变不均匀来源的 NCCL 缓冲容量。比较同后端原始容量和个人容量。每个服务启动在三种固定 DP 比例下分别回放三遍。', ['流量模式','容量实现','两 DP 请求数','重启数','开发有效 token/s','P95 ms','失败'],rows,'source-cap-serving-skew')
vs=read('live-gpu-high-water',{});rows=[]
for tag,z in sorted(vs.items()):
 if not z['inside_replay'] or len(z['inside_replay'])!=4:continue
 values=list(z['inside_replay'].values())
 rows.append([tag,'完整' if z['full_service_observed'] else '部分',min(v['observations'] for v in values),min(v['max_used_mib'] for v in values),max(v['max_used_mib'] for v in values)])
section('实际回放窗口内的显存采样','约每 0.5 秒只读取一次显卡遥测。高水位指采样中见到的最大值，采样间隙可能还有更高的瞬时占用。',['已测服务','整次启动覆盖','每卡最少样点','最低卡高水位 MiB','最高卡高水位 MiB'],rows,'live-gpu-high-water')
"""
if 'RouteEP 服务在不同 DP' not in s:p.write_text(s.replace(anchor,block+anchor))

