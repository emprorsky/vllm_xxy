"""Write a human-readable snapshot from completed immutable records during this episode."""
from pathlib import Path
import time,json,datetime,statistics as st
p=Path('data');report=Path('reports/补充实验对照.md')
def read(name,default=None):
 try:return json.loads((p/(name+'.json')).read_text())
 except (ValueError,OSError):return default
def link(key):return '[原始 JSON](../data/'+key+'.json)' if (p/(key+'.json')).exists() else '本项完整汇总尚未产生。'
def q(v,n=0):return '—' if v is None else f'{v:,.{n}f}'
def tab(cols,rows):
 return ['| '+' | '.join(cols)+' |','|'+'|'.join(['---']*len(cols))+'|']+['| '+' | '.join(map(str,row))+' |' for row in rows]+['']
doc=['# 补充实验对照','',datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('最近重建于北京时间 %Y-%m-%d %H:%M:%S。下表只读取已经产生的完整结果文件。独立集成绩固定，后续测量均按其自身对照解释。'),'']
def section(title,desc,cols,rows,key):
 doc.extend(['## '+title,'',desc+' '+link(key),'']);doc.extend(tab(cols,rows) if rows else ['尚无完整结果。',''])
vs=read('development',[]);by={v['tag']:v for v in vs};rows=[]
for tag in ['graph-A','graph-B','graph-C','graph-D','graph-repfix-tree-1','graph-repfix-tree-2','graph-repfix-tree-4','graph-repfix-tree-6','graph-repfix-tree-8','graph-combo-switch-0','graph-combo-switch-2','graph-combo-switch-8','graph-combo-switch-32','graph-combo-switch-128']:
 v=by.get(tag)
 if not v:continue
 meta=read('service-'+tag,{});mem=[int(t.rsplit(',',1)[-1].strip().split()[0]) for t in meta.get('gpu_before',[])]
 rows.append((tag,q(v['tps']),q(v.get('decode_tps')),q(v['p95'],1),v['pinned'] or '见专门检查',max(mem,default=0)))
section('同卡同模型的布局及副本消融','各次运行内多次回放取中位数。卡上显存取健康检查之后四卡中最大一张，不是运行峰值。后缀 1/2/4/6/8 表示复制最后几层，switch 组均常驻完整副本，阈值决定当前步是否做本地计算。',['开发配置','主负载 token/s','长输出 token/s','P95 ms','固定 DP 各 16 条','就绪 MiB'],rows,'development')
vs=read('abcd-profile-summary',{});rows=[]
for k,v in vs.items():
 a=v['rank_stats'];span=lambda key,sc=1: f"{min(x[key] for x in a)*sc:.1f}–{max(x[key] for x in a)*sc:.1f}"
 rows.append([k,span('window_ms'),span('expert_ms'),span('collective_ms'),span('collective_share',100),span('busy_union_ms')])
section('A/B/C/D 的真实 GPU 诊断','相同的 16 条请求、每组独立启动。范围为四个 rank 最小至最大。Expert 只计可识别 kernel；NCCL 含等待，时长相加可能重叠。',['组','客户端窗口 ms','Expert 累计 ms','通信累计 ms','通信份额 %','GPU 忙碌并集 ms'],rows,'abcd-profile-summary')
vs=read('xval-H2',{});rows=[]
for workload,groups in vs.items():
 for k,arr in groups.items():
  if not arr:continue
  rows.append((workload,k,len(arr),q(st.median(x['total_tps'] for x in arr)),q(st.median(x['output_tps'] for x in arr))))
section('冻结全副本换负载','每种负载用相同请求分别启动 A、B 和冻结候选，汇总已完成的独立启动。同一个表中的不同行可能有不同输入/输出比例。',['负载','组','启动数（计划 2）','有效 token/s','输出 token/s'],rows,'xval-H2')
vs=read('offered-development',{});rows=[]
for name,series in vs.items():
 for rate,arr in series.items():
  rows.append([name,rate,len(arr),q(st.median(v['effective_tps'] for v in arr)),q(st.median(v['ttft_scheduled_p95_ms'] for v in arr),1),q(st.median(v['scheduler_p95_ms'] for v in arr),1),sum(v['errors'] for v in arr)])
section('固定到达率下的吞吐与排队','开发请求按预定时刻发送。首 token 从应到达时刻起算，包含客户端调度迟到和服务排队。每组每次独立启动正序、逆序各一次，每种速率四个周期为完整。',['配置','请求/s','测量周期','有效 token/s','首 token P95 ms','客户端迟到 P95 ms','失败请求'],rows,'offered-development')
vs=read('native-deployment-controls',{});rows=[]
for name,arr in vs.items():
 if arr:rows.append([name,len(arr),q(st.median(v['tps'] for v in arr)),q(st.median(v['p95'] for v in arr),1),q(st.median(v['decode_tps'] for v in arr))])
section('原生部署拓扑','所有配置都使用四张卡。多副本可以增加 aggregate KV，也会改变 TP 数学与可容纳的模型规模。这里对照的是部署选择。',['原生配置','独立启动数（计划 2）','主负载 token/s','P95 ms','长输出 token/s'],rows,'native-deployment-controls')
vs=read('eplb-roi-development',{});rows=[]
for cap,v in sorted(vs.items()):
 acc=[(read(f'accuracy-graph-A-dp{r}-eplb-roi-{cap}-dp{r}',{}) or {}).get('exact_requests') for r in (0,1)]
 rows.append([cap,v['windows'],v['skipped'],q(v['tps']),q(v['p95'],1),acc,v['errors']])
section('原生动态重排的触发条件','把每层最忙卡负载与平均负载的比值按层合并。低于阈值时，rank 0 广播相同决定，保留原布局。0.00 是加上相同观察和广播、允许每次重排的开销对照。',['阈值','观察窗口','跳过窗口','有效 token/s','P95 ms','固定 DP 各 16 条','请求失败'],rows,'eplb-roi-development')
vs=read('expert-cost-model',{});rows=[]
for m,v in vs.get('quality',{}).items():rows.append([m,v['fit'],v['dev'],q(v['mae'],2),q(v['count_only_mae'],2),q(v['r2'],3)])
section('实测专家计算代价能否优于分支数','使用真实路由驱动原生 Triton 专家算子，BF16 合成权重、固定宽度、Graph 计时。预测单卡专家前向的微秒数。',['每步 token 数','拟合','独立开发','新模型 MAE µs','只看分支数 MAE µs','开发 R²'],rows,'expert-cost-model')
vs=read('expert-cost-service',[]);rows=[[z['layout'],q(z['tps']),q(z['p95'],1),z['correct'],z['errors']] for z in vs]
section('实测代价能否改善布局后的服务','CostCount 和 CostTime 在同一批数据、固定 32 专家/卡下使用相同交换搜索，仅改变目标函数。',['布局目标','开发有效 token/s','P95 ms','两 DP 各 16 条','失败'],rows,'expert-cost-service')
vs=read('teacher-forced-comparison',{});rows=[]
for k,z in sorted(vs.items()):
 rows.append([k,f"{z['top1_agree']}/{z['positions']}",q(z['mean_top5_overlap']*100,1),q(z['mean_abs_target_logp'],5),q(z['max_abs_target_logp'],5),z['outside_top5']])
section('固定前缀下的下一 token','两次原生 A、两次冻结 W；每次固定 16 个请求、三个生成位置，强制相同历史前缀。所有行统一对比 A1。B1/B4 表示每次提交一或四条请求。',['配置与批次','Top-1 相同','平均 Top-5 重合 %','目标 logp 平均绝对差','最大绝对差','目标不在共同 Top-5'],rows,'teacher-forced-comparison')
vs=read('source-cap-paired-summary',{});rows=[]
for z in vs.get('per_shape',[]):
 rows.append([z['shape'],z['skew'],q(z['old_ms'],3),q(z['new_ms'],3),f"{z['latency_change']:+.1%}",f"{z['paired_wins']}/5",f"{z['payload_row_reduction']:.1%}"])
section('RouteEP 按来源预分配的五次配对单层复验','形状 [a,b] 表示四个 rank 实际为 [a,a,b,b]；热点偏置 4，均匀偏置 0。每轮换权重与种子，并交替计时顺序。发包行数是缓冲区逻辑行数。',['每来源形状','路由偏置','作者全局容量 ms','来源容量 ms','延迟差','胜场','少发逻辑行'],rows,'source-cap-paired-summary')
for key,title,tname in [('course-source-cap-abba','RouteEP 作者后端的真实服务 ABBA','tok'),('duplicate-input-abba','用重复计算尝试省掉剩余 TP AllGather','tps'),('reduce-tile-abba','校准本地归约的线程分块','tps'),('native-budget-abba','原生 EPLB 额外四个物理专家槽','tps')]:
 vs=read(key,[]);rows=[]
 for z in vs:rows.append([z['tag'],q(z[tname]),q(z['p95'],1),z['correct'],z.get('ready_path_hit','见源码与调度')])
 section(title,'同一组内比较各次启动；与原生正式留出集的比较另见主文档。',['标签','开发有效 token/s','P95 ms','固定 DP 各 16 条','命中记录'],rows,key)
vs=read('source-cap-serving-skew',[]);rows=[]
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
doc.extend(['## 任务级审计','','实验在 08:52:07 开始回收。最终以 [watchdog 截止记录](../stopped.json) 为准，仍处于执行中的轮次标为“截止时截断”。'])
tmp=report.with_suffix('.partial');tmp.write_text('\n'.join(doc)+'\n');tmp.replace(report)

