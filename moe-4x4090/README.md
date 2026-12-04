# 四卡 RTX 4090 上的 MoE 推理实验

在同一台 4×RTX 4090 上，用 Qwen3-30B-A3B 的前八层真实权重比较了原生 vLLM、原生动态专家负载均衡（EPLB）和个人实现。独立确认集 H2 有 64 个不同的代码与数学请求，每条生成 8 个 token，并发 16。下表的吞吐包含输入与输出 token。五轮中，每轮重启服务，每组完整回放三次。

| 独立确认集 | 原生默认布局 A | 原生 EPLB B | 个人实现 | 相对较快的原生基线 | 配对胜场 |
|---|---:|---:|---:|---:|---:|
| H1 · 合并专家分发消息 | 19,452 tok/s | 14,419 tok/s | 18,512 tok/s | −4.83% | 1/5 |
| H2 · 本地专家全副本，复现四卡 BF16 求和顺序 | 20,037 tok/s | 15,123 tok/s | 20,631 tok/s | +2.97% | 5/5 |

H2 的首 token P95 从 63.43 降至 57.38 ms，每卡服务启动时多用 6,714 MiB。+10% 的预设吞吐目标未达到。额外 32 条请求在逐条、固定 DP 的条件下验证了输出；批量对照的差异记录在正确性报告中。结果范围限于这台机器、八层模型和所列负载。[H2 正式成绩](raw/data/confirmed-H2.json) · [额外 32 条请求](raw/data/extra32-report-H2.json)

另一项改动按各来源 GPU 的 token 数分配通信容量。在四卡负载为 1、1、256、256 且路由均匀时，MoE 单层耗时从 1.413 降至 1.183 ms，下降 16.2%，五轮均领先。全部形状共核对 32,808,960 个元素，差异为零。真实服务的交错顺序对照记录为 −0.48%。[四卡单层原始结果汇总](raw/data/source-cap-paired-summary.json) · [服务对照](raw/data/course-source-cap-abba.json)

## 面试与代码入口

| 想回答的问题 | 从这里看 |
|---|---|
| 怎么在五分钟内讲清瓶颈、个人贡献和局限？ | [一小时面试速读](03-一小时面试速读.md) |
| 作者的后端做了什么，四张 4090 复现了哪些现象？ | [作者实验复现](01-作者实验复现.md) |
| 哪些想法试过、怎么验证、哪些退化？ | [个人优化账本](02-个人优化账本.md) |
| 全副本如何改变 MoE 执行，又如何匹配归约顺序？ | [实际运行的 vLLM 改动](raw/data/full-replica.patch) · [归约实现](raw/replicate_tree.py) · [H2 冻结的代码和配置](raw/data/frozen-H2.json) |
| 4090 如何处理共享内存边界和不均匀的 token 数？ | [SM89 分块补丁](raw/data/course-sm89-tiles.patch) · [按来源分配容量的补丁](raw/data/course-per-source-capacity.patch) |
| 如何从原始记录检查数字？ | [原始结果索引](04-原始结果索引.md) · [逐文件 SHA-256](published-files.tsv) |

## 复现

**在普通电脑复核已测数据。** 从分支根目录使用 PowerShell 7。脚本逐文件核对发布版 SHA-256，读取 H1/H2 的逐请求 JSON，复算吞吐、配对胜场、P95 和四卡单层数值结果。全程离线。Linux 也可在实验目录的副本中进入 `raw/`，用原环境运行 `/root/miniconda3/envs/vllm-dev/bin/python audit_formal_results.py`，它会重写其中的审计摘要。

```powershell
pwsh -NoProfile -File ./moe-4x4090/reproduce/verify-results.ps1
```

**用四卡重跑单层实验。** 在具备 CUDA、NCCL、PyTorch、Triton 和原实验 vLLM 环境的 Linux 主机，准备作者仓库的 Git checkout。命令从固定提交提取源码，依次应用三个补丁，再用四个 rank 运行五轮配对，结果写到命令打印的新目录。该实验使用随机生成的输入与专家权重。加上 `--prepare-only` 可在无卡环境检查补丁是否适配指定版本。

```bash
git clone https://gitee.com/hellofss/miniep1.git /tmp/miniep1-author
bash moe-4x4090/reproduce/four-gpu-layer.sh /tmp/miniep1-author
```

**复核服务实验。** H1/H2 冻结文件给出了 A、B、W 各自的环境、源码哈希和输入摘要。每个 `raw/data/service-*.json` 保存该次服务配置，每个 `raw/data/replay-*.json` 保存请求、输出 ID 和计时。原服务驱动按当时实例的目录、八层权重与依赖布局编写；迁移到另一台机器时需准备对应模型分片、核对哈希、调整路径，复用相同的并发与 Graph 设置。在新的输出目录运行，提供新的 EP_STOP_EPOCH 截止时间，并指向该机按冻结配置准备的源码与权重。驱动遇到已有的完整轮次会跳过。[五轮服务驱动](raw/confirm.py) · [模型配置](raw/data/qwen3-8layer/config.json) · [权重校验](raw/data/model-audit.json) · [历史环境入口](raw/native-env.sh)

## 来源与发布范围

作者 RouteEP 后端来自 hellofss/miniep1 的提交 `ce31a5770131e932eadd23da48381e4c522f5692`。本分支基于 vLLM 提交 `d7964f956acf9e871cd763fcac22d269647f820f`。模型使用 Qwen3-30B-A3B revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`。工作负载取自 HumanEval 和 GSM8K，样本来源与划分可按清单复查。[RouteEP 作者源码](https://gitee.com/hellofss/miniep1/tree/ce31a5770131e932eadd23da48381e4c522f5692) · [vLLM 基线](https://github.com/vllm-project/vllm/tree/d7964f956acf9e871cd763fcac22d269647f820f) · [模型](https://huggingface.co/Qwen/Qwen3-30B-A3B/tree/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39) · [语料清单](raw/data/corpus-manifest.json)

发布版含个人代码和补丁、逐请求数据、各轮对照、Profiler 汇总、图表与复现脚本。实例标识已从发布副本中移除。完整课程源码包、模型权重、Profiler 二进制和中间张量保留在原仓或原实验存储。历史文档中的 4,245 个文件指当时的完整封存包，本分支实际文件以发布清单为准。[当时的封存验证](windows-verification.json) · [本分支清单](published-files.tsv)

随样本保存了对应版本的许可文本。[HumanEval 许可](licenses/code-LICENSE.txt) · [GSM8K 许可](licenses/math-LICENSE.txt)
