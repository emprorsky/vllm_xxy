"""Regenerate the per-trial ledger from completed JSON. Never read holdout results here."""
import json,statistics as st,time,os,datetime
from pathlib import Path
p=Path('data');dest=Path('reports');dest.mkdir(exist_ok=True);rows=[]
def read(f):
 try:return json.loads(f.read_text())
 except (OSError,ValueError):return None
def med(rows,key):return st.median(x[key] for x in rows)
def classify(tag):
 graph=tag.startswith('graph-')
 if tag.startswith('dev01-'):return dict(A='默认连续分配',B='原生 EPLB',C='总热度贪心',D='同批交换').get(tag.split('-')[-1],'诊断')
 if tag.startswith('graph-nccl-'):return '只改变 NCCL 协议或通道'
 if tag.startswith('graph-slot-'):return '只改变同设备的专家权重顺序'
 if tag.startswith('graph-hier-'):return 'TP 对内共享副本并重构四个原属 rank 的部分和'
 if tag.startswith('graph-combo-'):return '保持完整副本驻留，按每步全局路由量切换执行路径'
 if tag.startswith('graph-repfix-'):return '每卡复制指定尾层，按指定策略合并部分和'
 if tag.startswith('graph-small-'):return '小批次专家本地对齐内核'
 if tag.startswith('graph-sparse-'):return '跳过无路由 SwiGLU 行'
 if tag.startswith('graph-stride-'):return '按前向下游步幅打包 EP4 输入'
 if tag.startswith('graph-fusion-'):return '合并第一层专家 GEMM 与 SwiGLU'
 if tag.startswith('native-dep-'):return '原生部署拓扑控制，只在同组比较'
 if tag.startswith('course-'):return '作者系统在相同插件接口和 Graph 模式的服务对照'
 if tag.startswith('eplb-roi-'):return '原生 EPLB 增加基于实际负载的重排判断'
 if tag.startswith('mask-'):return '只重排 '+tag[5:]+' 层集合'
 if tag.startswith('graph-ep4-'):return '四 rank 真热路径 '+tag.removeprefix('graph-ep4-')
 if tag=='graph-calibrated-rs':return '按两套独立形状实测选择 NCCL 返回'
 if tag in ['graph-adaptive','graph-metadata']:return 'EP4 自适应分发或只打包 Top-K 元数据'
 if tag.startswith('graph-dp-'):return '按排队 Token 债务分发至 DP，单位 '+tag.rsplit('-',1)[-1]
 if tag=='graph-local-chunk':return '只物化本 TP rank 的序列切片'
 if 'rep2-' in tag:return '指定层各 DP 完整复制专家到 TP 对'
 if 'replica-' in tag:return '指定层额外一份专家，TP 对内执行'
 if 'fold-' in tag:return '一次四卡通信归约 '+tag.split('fold-')[1]
 if 'packet-' in tag:return '激活与路由位打包，Token 上限 '+tag.split('packet-')[1]
 if 'pad-' in tag:return '不等长先填充再一次聚合，上限 '+tag.split('pad-')[1]
 if tag.endswith('-return'):return '变长返回改一次定长 ReduceScatter'
 if tag.endswith('-both'):return '在固定容量分发上增加返回规约'
 if 'topology' in tag:return '交换物理 rank 1 和 2'
 if 'tune-' in tag or 'tiles-' in tag:return '形状分块表 '+tag.split('-')[-1]
 return '原生或同口径复测 '+tag
def pinned(tag,ref):
 ret=[]
 for r in range(2):
  c=read(p/f'replay-{tag}-dp{r}-correct-correct-mixed-0.json');a=read(p/f'replay-{ref}-dp{r}-correct-correct-mixed-0.json')
  if not a or not c or len(c['rows'])!=16 or len(a['rows'])!=16:return None
  pairs=list(zip(a['rows'],c['rows']));assert all(l['id']==v['id'] for l,v in pairs)
  ret.append(sum(l.get('success') and v.get('success') and l['output_ids']==v['output_ids'] for l,v in pairs))
 return ret
for f in p.glob('service-*.json'):
 meta=read(f)
 if not meta:continue
 tag=f.stem[8:];graph='--enforce-eager' not in meta['command'];baseline='graph-A' if graph else 'dev01-A';pref='graph-A' if graph else 'pin-A'
 if tag.startswith(('H1-','H2-','trace','probe','route','pin','weights')) or 'diag'in tag:continue
 if tag.startswith('course-'):
  baseline='course-decode-control' if 'decode' in tag else 'course-eager-control';pref=baseline
 if tag.startswith('native-dep-'):baseline='native-dep-'+tag.split('-')[2]+'-original'
 files=sorted(p.glob(f'replay-{tag}-dev-main-mixed-*.json'));ds=[o for f0 in files if (o:=read(f0))]
 if not ds:continue
 pa=pinned(tag,pref)
 row=dict(tag=tag,start=meta['start'],ready_s=meta.get('ready_s'),variable=classify(tag),graph=graph,baseline=baseline,config=meta['config'],n=len(ds),tps=med(ds,'total_tps'),p95=med(ds,'ttft_p95_ms'),errors=sum(x['errors'] for x in ds),pinned=pa,files=[v.name for v in files],raw_tps=[v['total_tps'] for v in ds])
 dec=[v for f0 in p.glob(f'replay-{tag}-dev-decode-mixed-*.json') if (v:=read(f0))]
 if dec:row['decode_tps']=med(dec,'total_tps')
 rows.append(row)
bytag={r['tag']:r for r in rows};rows.sort(key=lambda r:r['start'])
tbl=['# 开发集逐轮账本','', '同一服务每轮回放相同开发请求，表中吞吐及 P95 为各轮中位数。百分比用同模式 A 比较；结论只用于筛选。固定 DP0、DP1 各有 16 条严格对照。每项链接展开可见独立请求时间戳、token 与错误。','', '| 北京时间 | 组别与改动 | 对照 | 轮数 | 有效 Token/s | 差值 | TTFT P95 ms | DP0/DP1 完全相同请求 | 去留依据 |','|---|---|---|---:|---:|---:|---:|---|---|']
for r in rows:
 b=bytag.get(r['baseline']);r['gain']=r['tps']/b['tps']-1 if b else None
 t=datetime.datetime.fromtimestamp(r['start'],datetime.timezone(datetime.timedelta(hours=8))).strftime('%H:%M:%S')
 acc=r['pinned'];reason=('基线' if r['tag']==r['baseline'] else '数值门槛失败' if acc and acc!=[16,16] else '待受控确认' if acc==[16,16] and r['gain'] is not None and r['gain']>0 else '开发集无正向吞吐信号' if r['gain'] is not None and r['gain']<=0 else '数值证据见配对检查')
 if r['tag'].startswith(('graph-packet-','graph-pad-','graph-fold-','packet-','pad-','fold-','graph-return','graph-both')):reason='仅作为运行对照，旧两 rank 分支不代表默认 EP4'
 g='—' if r['gain'] is None else f"{r['gain']:+.1%}"
 tbl.append(f"| {t} | [{r['tag']}](../data/{r['files'][0]}) {r['variable']} | {r['baseline']} | {r['n']} | {r['tps']:.0f} | {g} | {r['p95']:.1f} | {acc or '另见专门验证'} | {reason} |")
for file,value in [(dest/'开发集逐轮账本.md','\n'.join(tbl)+'\n'),(p/'development.json',json.dumps(rows,indent=2,ensure_ascii=False))]:
 tmp=file.with_suffix('.partial');tmp.write_text(value);tmp.replace(file)

