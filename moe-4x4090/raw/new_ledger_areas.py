from pathlib import Path
p=Path('live_ledger.py');s=p.read_text();old=" if tag.startswith('mask-')"
specs={'graph-nccl-':'只改变 NCCL 协议或通道','graph-slot-':'只改变同设备的专家权重顺序','graph-hier-':'TP 对内共享副本并重构四个原属 rank 的部分和','graph-combo-':'保持完整副本驻留，按每步全局路由量切换执行路径','graph-repfix-':'每卡复制指定尾层，按指定策略合并部分和','graph-small-':'小批次专家本地对齐内核','graph-sparse-':'跳过无路由 SwiGLU 行','graph-stride-':'按前向下游步幅打包 EP4 输入','graph-fusion-':'合并第一层专家 GEMM 与 SwiGLU','native-dep-':'原生部署拓扑控制，只在同组比较','course-':'作者系统在相同插件接口和 Graph 模式的服务对照','eplb-roi-':'原生 EPLB 增加基于实际负载的重排判断'}
if '原生部署拓扑控制' not in s:
 s=s.replace(old,"".join(f" if tag.startswith({k!r}):return {v!r}\n" for k,v in specs.items())+old)
 mark=" files=sorted(p.glob"
 s=s.replace(mark," if tag.startswith('course-'):\n  baseline='course-decode-control' if 'decode' in tag else 'course-eager-control';pref=baseline\n if tag.startswith('native-dep-'):baseline='native-dep-'+tag.split('-')[2]+'-original'\n"+mark)
 p.write_text(s)

