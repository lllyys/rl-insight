# RL-Insight：告别百卡黑盒盲调，面向大规模 RL 训练的全链路在线可观测平台

> 当强化学习（RL）训练从单机脚本走向百卡级异步集群，吞吐掉队、长尾拖慢与显存尖刺往往隐藏在宏观均值曲线之下，团队不得不陷入“翻日志、盲猜参数”的黑盒调优。`RL-Insight` 是 `verl-project` 与 **MindStudio** 联合共建的开源全链路在线可观测工具，基于 Prometheus、Tempo 与 Grafana，以极低开销实时透视训练、推理、数据队列与硬件全链路状态，让大规模 RL 训练真正实现“边跑边看、精准消泡、告别百卡黑盒盲调”。在社区的 `Qwen3.5-35B` 全异步训练调优实践中，团队借助 `RL-Insight` 联看状态时间线、生成等待耗时、端到端吞吐与收敛曲线，快速锁定了兼顾效率与稳定性的最优 `staleness` 平衡点。

---

## 一、告别百卡黑盒盲调：为什么大规模 RL 训练需要在线可观测

和预训练或监督微调不同，RL 训练在同一集群内同时运行着推理采样（Rollout）、奖励评估、数据中转（TransferQueue）与策略更新（Trainer）。随着 `verl` 等框架走向组件化与异步流水，不同卡、不同推理副本之间的行为不再严格按步对齐，局部抖动很容易演变为整批卡的空等。

面对这套动态系统，常规手段往往落在两个极端：

- **WandB 等实验看板**：虽然在线，但展示的是被压缩后的平均指标——`idle_ratio` 只能告诉你“有空闲”，却无法指出哪张卡在等、谁阻塞了谁；
- **传统 Profiler**：虽然细到算子级，却离线、分散且采集开销高，往往要等昂贵的训练跑完数小时才能事后分析。

`RL-Insight` 正是为填补这两者之间的空白而生：训练侧采用轻量异步上报（发完即返回，几乎不引入额外训练开销），存储与展示全面复用成熟的 Prometheus、Tempo 与 Grafana，让工程师在训练过程中就能“边跑边看、精准消泡、及时止损”。

![图 1：RL-Insight 在线观测整体架构。训练侧轻量异步上报与子系统原生 /metrics 统一汇聚至 Prometheus 与 Tempo，在 Grafana 中按同一时间轴与 Run 身份关联呈现。](https://github.com/verl-project/rl-insight/raw/main/assets/monitor/rl-insight-monitor-architecture.svg)

---

## 二、边跑边看、精准消泡：`RL-Insight` 的六大核心观测能力

打开 `RL-Insight` 预置的 Grafana 看板，可以从六个维度快速看清一次大规模 RL 训练的完整现场：

### 1. `RL State Timeline`（全局状态时间线）
按 `rank_*`（训练卡）与 `replica_*`（推理副本）展开泳道，将 `vllm_generate`、`actor_compute_log_prob`、`ref_compute_log_prob`、`actor_update` 等核心阶段按真实时间轴铺成甘特图：
- **识别长尾与空转**：无论是同步模式下的长尾拖慢，还是跨副本负载不均，哪个实例提前变黑干等、谁拖住了全队，一眼即可辨认；
- **评估异步重叠度**：异步模式下，直观看到训推两个卡池是否严丝合缝地并行运转，快速定位周期性等待气泡与阶段切换卡顿，实现精准消泡。

![图 2：Separate Async（分离异步）模式状态时间线。训推分池并行，横轴为真实时间，纵轴按训练 rank 与推理 replica 展开，可直观观察训推重叠度与等待气泡。](https://github.com/mengchengTang/verl-data/raw/master/separate_async_timeline.png)

### 2. `Trainer` 指标
按精确的 `global_step` 绘出训练端全貌（专门走追踪路径落盘，避免定时抓取漏掉高频中间步），同时兼顾系统效率与算法收敛：
- **效率与均衡**：每步与各子阶段耗时（`timing_s/step` / `update_actor` / `gen`）、端到端吞吐（`perf/throughput`）、算力利用率（`perf/mfu/actor`），以及 DP 负载均衡前后的序列长度差（`global_seqlen/minmax_diff` / `balanced_max`）；
- **收敛与质量**：`actor/loss`、`critic/rewards/mean`、`actor/kl_loss`、`actor/entropy`、`actor/grad_norm` 以及回答截断率（`response_length/clip_ratio`），确保系统提速不牺牲模型效果。

![图 3：训练端核心指标（Reward，critic/rewards/mean）按 Step 变化曲线示例。可直观对比不同配置下的奖励收敛走势。](../../assets/blog/rl_insight_overview_zh/image24.png)

### 3. `Rollout Server` 指标
直接拉取 vLLM / SGLang 推理引擎原生的 `/metrics` 接口，无需在训练代码里重复埋点，按 `replica` 拆开透视每个推理副本的内部状态：
- **吞吐与时延**：实时追踪各副本的 Prompt / Generation Token 吞吐、首字延迟（`TTFT`）、单字生成延迟（`TPOT`）、端到端请求时延（`vllm:e2e_request_latency_seconds`）与生成长度分布；
- **调度与显存**：观察并发运行与排队请求数（`vllm:num_requests_running` / `vllm:num_requests_waiting`）以及 **KV Cache 利用率**（`vllm:kv_cache_usage_perc`），快速判断推理侧是显存打满在排队，还是并发没吃饱在空转。

![图 4：vLLM 多副本推理引擎监控面板。按 replica 对比各推理实例的吞吐、时延、并发请求数与 KV Cache 利用率。](https://github.com/mengchengTang/verl-data/raw/master/infer_engine_metric_of_all_replica.png)

### 4. `TransferQueue` 指标
在异步训练中，TransferQueue 是连接推理生产与训练消费的数据中转仓库，`RL-Insight` 将队列的核心体检指标直接搬上大屏：
- **供需是否匹配**：实时对比分区生产进度（`tq_partition_production_progress`）与消费进度（`tq_partition_consumption_progress`），一旦生产远超消费或内存持续攀升，即可第一时间发现队列积压；
- **传输是否拥塞**：监控存储容量利用率（`tq_storage_utilization_ratio`）、控制器内存（`tq_controller_memory_rss_bytes`）以及读写请求吞吐与 P50 / P99 时延（`tq_storage_request_latency_p50` / `tq_storage_request_latency_p99`），排查隐性的中转层瓶颈。

![图 5：TransferQueue 官方监控面板。一屏呈现生产/消费进度、存储利用率与控制器请求时延，用于定位异步模式下的队列拥塞。](https://github.com/mengchengTang/verl-data/raw/master/transfer_queue_metric.png)

### 5. `Host & Device` 指标
将宿主机与计算卡的底层硬件指标统一拉进同一套看板，无需再切回终端反复敲 `npu-smi` 或 `top` 盲盯：
- **Host（宿主机侧）**：监控节点 CPU 利用率、主机内存（`actor/perf/cpu_memory_used_gb`）与网络收发带宽，排查数据预处理、通信或控制器带来的主机侧瓶颈；
- **Device（计算卡侧）**：实时追踪 PyTorch 显存峰值（`max_memory_allocated_gb` / `max_memory_reserved_gb`）以及昇腾 Ascend NPU 的 **AI Core 利用率、HBM 显存占用与功耗**，既能精准定位 OOM 尖刺，也能据此判断显存余量以调大训练 batch。

![图 6：Device 计算卡（昇腾 NPU）硬件监控面板。一屏呈现各卡 AI Core 利用率、HBM 显存占用与功耗等核心指标。](https://github.com/verl-project/rl-insight/raw/main/assets/monitor/hardware/npu_metrics.png)

### 6. 跨组件关联
真正让排查变简单的，不是把五块图堆在一起——它让训练、推理、队列与硬件等各层指标不再孤立，而是通过统一的实验与组件标签（`project`、`experiment_name`、`global_step`、`rank` / `replica`）相互印证、对照分析：
- **顺藤摸瓜联合归因**：在状态时间线上发现某个阶段变慢后，顺着同屏的推理并发、队列进度与硬件显存对照排查，几分钟即可锁定根因；
- **多实验自动隔离与同屏对比**：每次运行自动为 `experiment_name` 追加 UTC 时间戳与短后缀，同名重跑互不串味，支持在看板顶部多选多个 Run 将曲线直接叠加在同一张图上对照。

---

## 三、实战案例：Qwen3.5-35B 百卡全异步训练的精准消泡与陈旧度权衡

在全异步（Fully Async）模式下，适度放宽样本陈旧度（`staleness`）可以减少训推互等、提升吞吐，但陈旧度过高又会引入离策略（off-policy）偏差、导致训练震荡。在社区贡献的 `Qwen3.5-35B` 全异步调优实践中，实验基于 `verl` Fully Async 模式，采用 **`train nodes = 32`、`rollout nodes = 96`、`gen_tp = 4`、`test_freq = 5`**（每 5 步执行一次 validation）的百卡级集群配置，依托 `RL-Insight` 对 `staleness = 0.3`、`0.5`、`0.7` 等多组设置做了全链路同屏对照：

![图 7：Qwen3.5-35B Fully Async 参数版本时间线（staleness = 0.3）。纵轴按副本展开，时间线中黄线分割的是参数版本（parameter version），便于评估异步陈旧度与等待气泡。](https://github.com/verl-project/rl-insight/raw/main/assets/doc/async_mode_tuning/image16.png)

![图 8：Qwen3.5-35B Fully Async 参数版本时间线（staleness = 0.5）。相比 staleness = 0.3，黄线分割的各参数版本间 Rollout 色块明显更连续，等待气泡大幅减少。](https://github.com/verl-project/rl-insight/raw/main/assets/doc/async_mode_tuning/image20.jpg)

![图 9：不同 staleness 设置下的生成等待耗时（timing_s/gen）对比。staleness 从 0.3 放宽至 0.5 后等待耗时显著下降，继续提高带来的缩短收益趋于平缓。](../../assets/blog/rl_insight_overview_zh/image22.png)

![图 10：不同 staleness 设置下的端到端吞吐（perf/throughput）对比。staleness 提升至 0.5 后，随着等待气泡收敛，整体吞吐中枢同步抬升。](../../assets/blog/rl_insight_overview_zh/image23.png)

![图 11：不同 staleness 设置下的验证集准确率（val-core/math_dapo/acc/mean@1）变化曲线。放宽 staleness 至 0.5 后，验证集准确率依然保持稳步上升并达到 0.86～0.87。](../../assets/blog/rl_insight_overview_zh/image25.png)

结合以上时间线与曲线对照，团队得出四条关键发现：

1. **空泡改善**：将 `staleness` 调大后，从 step 2 开始，训推之间的空泡覆盖明显变好；
2. **等待收益趋平**：在 `fully async` 模式下，`timing_s/gen` 代表 Trainer 等待 Rollouter 生成样本的时间，当 `staleness >= 0.5` 时，`timing_s/gen` 在不同配置下基本在同一区间震荡，继续调大的边际收益有限；
3. **收敛与纠偏权衡**：增大 `staleness` 后，Reward 震荡幅度明显增大，但验证集准确率（Accuracy）仍相对稳定上升；同时不同 RS + IS 纠偏策略对 Reward 走势影响显著，放宽 `staleness` 时需结合纠偏策略稳住收敛，不能仅凭系统吞吐做决策；
4. **Validation 空泡优化**：每训练 5 步进入 validation 时，Trainer 侧会出现周期性闲置空等，可通过开启 **`use_trainer_do_validate`** 让 Trainer 参与验证推理来消除这部分空泡。

综合效率与收敛稳定性，团队最终选定 **`staleness = 0.5`** 作为最优平衡点。

> **性能与调优价值小结**：在本篇 `Qwen3.5-35B` 全异步实战案例中，依托 `RL-Insight` 对状态时间线空泡与多维训练曲线的同屏对照，将 `staleness` 从 `0.3` 调优至 `0.5` 后，Trainer 侧生成等待空耗（`timing_s/gen`）压降超 **60%**，端到端吞吐（`perf/throughput`）稳态中枢提升约 **15%～20%**，验证集准确率（Accuracy）稳步升至 **0.86～0.87**，并同步定位出 `test_freq = 5` 引发的周期性验证空泡及消泡手段。

---

## 四、快速上手

`RL-Insight` 支持一键部署本地观测服务端（Prometheus + Tempo + Grafana），并提供开箱即用的框架接入支持：

- **快速体验（Hello World）**：若希望先在本地跑通最小观测闭环，可参考官方 [Quick Start 指南](https://rl-insight.readthedocs.io/en/latest/tutorial/quick_start.html)，几分钟内完成服务端启动、示例指标/状态上报与 Grafana 看板预览。
- **在 `verl` 训练中接入**：无需改动训练主代码，配置服务端地址并开启 `rl_insight` logger 即可采集全链路指标，完整配置与多机 Ray 透传方式详见 [`verl` 官方 RL-Insight 接入指南](https://verl.readthedocs.io/en/latest/advance/rl_insight.html)。

---

## 五、总结

当大规模 RL 训练走向组件化与全异步化，能否在运行中实时看清系统全貌，直接决定了集群算力利用率与调优收敛速度。作为 `verl-project` 与 **MindStudio** 联合共建的开源可观测项目，`RL-Insight` 用极低的采集代价，将训练、推理、数据队列与昇腾 NPU 等底层硬件还原为同一条时间轴上的透明现场，帮助团队彻底告别百卡黑盒盲调，从“事后翻日志猜瓶颈”走向“边跑边看、精准消泡”。

欢迎访问开源仓库体验与反馈，也欢迎分享你在真实集群上的调优实践。

---

### 参考链接

- RL-Insight 官方仓库：<https://github.com/verl-project/rl-insight>
- RL-Insight 在线文档：<https://rl-insight.readthedocs.io/en/latest/>
- Quick Start 指南：<https://rl-insight.readthedocs.io/en/latest/tutorial/quick_start.html>
- `verl` 官方 RL-Insight 接入指南：<https://verl.readthedocs.io/en/latest/advance/rl_insight.html>
- 异步 RL 训练调优指南：<https://github.com/verl-project/rl-insight/blob/main/docs/tuning_cases/async_rl_training_tuning_guide.md>
- 硬件与昇腾 NPU 监控指南：<https://github.com/verl-project/rl-insight/blob/main/docs/advanced_features/hardware/index.md>
- 问题反馈与交流：<https://github.com/verl-project/rl-insight/issues>
