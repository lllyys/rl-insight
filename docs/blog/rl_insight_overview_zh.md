# RL-Insight：填补 WandB 与 Profiler 之间的断层，让大规模 RL 训练“看见系统原本的样子”

> **TL;DR**：当强化学习（RL）训练从单机脚本演进为多进程交织的分布式系统，Rollout 长尾、TransferQueue 积压与显存尖刺往往藏在宏观曲线之下。`RL-Insight` 是 `verl-project` 旗下的开源 RL 在线观测底座，基于 Prometheus + Tempo + Grafana 统一打通 Trainer、Rollouter、TransferQueue 与硬件四层视图，原生覆盖 `verl`、vLLM、SGLang、Slime 及昇腾 Ascend NPU。**实测 200 万事件 0 丢失、吞吐超 13 万 events/s（p50 延迟 0.4ms），真实训练几乎零额外开销。**

---

## 一、为什么 RL 训练需要“统一”的在线观测底座？

在同步或异步分布式 RL 训练中，工程师长期面临两道割裂的断层：

- **宏观曲线与微观现场割裂**：`idle_ratio`、`timing_s/gen`、`throughput` 等压缩指标只告诉你“系统慢了”，却不告诉你哪张卡在空转、哪个 Rollout 副本被长尾拖住、谁阻塞了谁；
- **WandB 与 Profiler 之间的工具断层**：WandB 在线但太粗，看不见跨进程交错与因果；传统 Profiler 够细，却离线、分散且沉重，往往跑完数小时才发现调度配置浪费了算力。

**`RL-Insight` 因此确立了一条清晰的架构原则：把“训练侧轻量采集”与“Prometheus / Tempo / Grafana 存储和展示”解耦。** 训练侧只负责极简、非阻塞的事件上报，存储、查询与画图全面复用这套成熟的开源监控栈，不重造轮子，把精力聚焦在还原分布式 RL 系统真实运行的样子。

---

## 二、五大核心能力：从统一底座到全链路透视

### 1. 统一观测底座：一条命令拉起全套云原生监控栈

无需手工拼装组件，`rl-insight server install / start` 一条命令即可在 Linux（`amd64`/`arm64`）或 Windows 上拉起预配置好的 Prometheus、Tempo 与 Grafana，并支持 All-in-One Docker 镜像、无外网环境的 `--local-archive` 离线安装以及 `--auto-port` 端口自动避让，可直接与宿主机存量监控共存不冲突。

![图 1：RL-Insight Online Monitor 整体架构图](https://github.com/verl-project/rl-insight/raw/main/assets/monitor/rl-insight-monitor-architecture.svg)

### 2. 看调度：跨节点状态时间线，一眼定位 Rollout 长尾与异步气泡

通过轻量级 `trace_state` 上下文埋点，`RL-Insight` 将分布在不同节点与进程上的 `vllm_generate`、`log_prob`、`actor_update` 等阶段按真实时间轴一层层铺开，直接还原分布式 RL 的执行现场。哪个 Rollout 副本被长尾拖住、哪张训练卡在黑屏干等、异步训推之间是否存在空洞错位，无需翻日志即可一眼定位。

![图 2：Trainer 与 Rollouter 状态时间线（同一时间轴对齐）](https://github.com/mengchengTang/verl-data/raw/master/separate_async_timeline.png)

### 3. 看瓶颈：四维指标同轴对齐，一屏排查引擎、队列与硬件

过去散落在训练日志、推理引擎、数据队列和机器监控里的四层信息，被 `RL-Insight` 用统一时间轴与 134 项标准指标目录汇聚进同一套 Grafana 看板，让 KV Cache 抖动、TransferQueue 积压与昇腾 NPU 显存尖刺无处遁形。

| 观察维度 | 采集方式 | 核心观测内容 | 回答的工程问题 |
| :--- | :--- | :--- | :--- |
| **Trainer（训练端）** | Python API + `trace_state` | 阶段耗时（`update_actor` / `log_prob` / `ref`）、吞吐、MFU、DP 序列均衡、Loss/Reward | 哪一阶段最耗时？DP 负载是否均衡？收敛是否受影响？ |
| **Rollouter（推理端）** | 原生 `/metrics` + 请求级 Tracing | vLLM / SGLang 并发请求数、KV Cache 利用率、TTFT/TPOT、响应长度与截断率 | 哪个副本在空转？谁被长尾拖住？KV Cache 是否打满？ |
| **TransferQueue** | 原生 `/metrics` | 分区生产/消费进度比、存储容量利用率、控制器请求 P50/P99 时延 | Rollout 供给与 Trainer 消费谁快谁慢？队列是否积压？ |
| **Host & Device** | 训练侧 + 节点/NPU 监控工具 | CPU/主机内存、PyTorch 显存峰值、昇腾 Ascend NPU 利用率与 HBM 显存 | 哪一步触发 OOM？显存余量能否继续放宽吞吐配置？ |

![图 3：TransferQueue 官方监控面板（生产/消费进度、容量利用率与请求时延）](https://github.com/mengchengTang/verl-data/raw/master/transfer_queue_metric.png)

### 4. 看实验：Run 级隔离与按 Step 精确绘图，多实验同屏对照

每次训练启动时，`RL-Insight` 自动为原始 `experiment_name` 追加 UTC 时间戳与短后缀，并持久化 Run 元数据，彻底避免同名实验反复重跑串数据。在 Grafana 顶部可按 Project / Run 多选叠加，将多组实验曲线直接按 `global_step` 同屏对照；默认本地持久化 30 天，配合 `rl-insight server status` 无需启动服务即可秒查历史实验时间范围。

### 5. 扩展场景：面向 Agent 多轮轨迹与多框架生态

针对 Agent RL 的多轮交互盲区，`RL-Insight` 定义了框架无关的 **Agent Loop Protocol**，按 `Experiment → Sample → Session → Trajectory` 四级钻取，完整回放每一轮思考、工具调用参数、Token 消耗与成败原因。同时，训练侧提供极简 Python API，已扩展支持 vLLM 请求级 Tracing、SGLang 专项看板与 Slime 框架，并支持直接推送至已有 OTLP 监控平台，无需额外部署服务端。

![图 4：Agent Loop Trajectory 多轮轨迹官方仪表盘](https://github.com/verl-project/rl-insight/raw/main/assets/monitor/agent_loop_trajectory_dashboard.png)

---

## 三、把开销、漏点与漂移压下去：三个关键工程设计

在线观测最大的工程拷问在于：**可观测性本身不是免费的——高频打点会不会拖慢昂贵的 RL 训练？定时抓取会不会漏掉关键步？排队延迟会不会把时间线拉歪？** `RL-Insight` 从三个维度把这些代价压到了最低：

### 1. 异步上报“发完就走”：200 万事件 0 丢失，单步开销可忽略

对于 vLLM、SGLang、TransferQueue 与昇腾 NPU 监控工具等原本就暴露 `/metrics` 的子系统，`RL-Insight` 直接交由 Prometheus 拉取，免去训练侧重复埋点与转发；训练侧自定义事件则异步投递至作业级隔离的 `MonitorHubActor`，**发完即返回、不等落盘**，绝不阻塞训练主循环。官方压测覆盖 100 组进程×线程组合、累计 **200 万事件 0 丢失 0 报错**，`64p × 10t` 下平均吞吐达 **135,489 events/s、p50 延迟 0.4ms**；在昇腾 Ascend 910B4 真实 GRPO 训练的 A/B 对照中，开启前后单步耗时差异处于正常波动范围内，额外开销近似可忽略。

![图 5：MonitorHubActor 吞吐与延迟压测热力图](https://github.com/verl-project/rl-insight/raw/main/assets/monitor/stress_heatmap.png)

### 2. `metric_log` 走 Trace 落盘：避开定时拉取盲区，逐 step 不丢点

Prometheus 采用周期性 Pull 抓取，当训练步较快时，两次抓取之间的中间步标量容易被覆盖漏采。`RL-Insight` 将按步记录的 `metric_log(name, value, step=...)` 显式路由至 Tempo 追踪存储，确保每一个 `global_step` 的关键标量都精确落盘、按步可查。

### 3. 客户端纳秒打戳 + 故障静默降级：时间线零漂移，监控绝不拖垮训练

为避免状态时间线受 Hub 队列排队影响，`trace_state` 与 `trace_op` 均在客户端调用瞬间记录 `time.time_ns()`，保证跨节点甘特图严格忠实于真实执行时刻；同时，当 `RL_INSIGHT_SERVER_URL` 未配置或观测服务短暂不可达时，所有上报自动静默降级为 no-op，确保监控异常绝不中断训练主进程。

---

## 四、快速开始：三步接入 RL-Insight

- **项目仓库**：<https://github.com/verl-project/rl-insight>
- **在线文档**：<https://rl-insight.readthedocs.io/en/latest/>

**1. 安装并一键启动观测服务**（无外网环境可加 `--local-archive`，端口冲突可加 `--auto-port`）：
```bash
pip install rl-insight
rl-insight server install && rl-insight server start --detach
```

**2. 在训练节点配置服务端地址**（默认端口 `18080`，多机 Ray 集群写入 `runtime_env.yaml`）：
```bash
export RL_INSIGHT_SERVER_URL="http://<server-ip>:18080"
```

**3. 在 `verl` 启动脚本中开启接入**：
```bash
trainer.logger='["console","rl_insight"]' \
actor_rollout_ref.rollout.disable_log_stats=False \
transfer_queue.metrics.enabled=True
```

启动后浏览器访问 Grafana（默认端口 `3000`），进入 `Dashboards → verl` 即可实时查看全链路视图。

---

## 五、写在最后

`RL-Insight` 要解决的不是“再多画几张监控面板”，而是填补分布式 RL 中宏观曲线与底层执行之间的盲区，沉淀出一套埋点清晰、语义统一、时间可对齐、实验可追溯的训练数据底座。正如社区对未来的判断——展示层会越来越便宜，而可靠的结构化数据才是长期资产：**如果未来 AI 是分析与调优的巧妇，`RL-Insight` 要做的就是那座装满好米的米仓。**

项目已在 GitHub 开源，欢迎 Star、提 Issue / PR，一起把 RL 训练从“黑盒盲调”推进到透明可控的新阶段。
