# Inductor 离线引擎与在线 QPS inf 补测汇总（2026-12-10）

> 当前状态：15 个条目（14 个 TP1 模型加 Qwen3.8-27B-W8A8-TP2）的离线引擎性能和在线 ShareGPT QPS inf 各测 2 轮，每轮先 default 后 Inductor。离线 15 个条目全部完成并通过校验。在线 14 个条目完成并通过校验；BF16 的 Qwen3.6-35B-A3B 在并发上限 256 下单卡起不来，改用 TP2 单独补测，2 轮完成并通过校验。离线有 4 个单元、在线有 2 个单元低于阈值，都是单轮，同一模型的另一轮在阈值内。

## 执行摘要

- 测试时间：离线阶段 19:14–21:30（北京时间，下同），在线阶段 21:30–22:35，BF16 35B 的 TP2 补测 22:47–23:07。
- 加速比以 Inductor 相对 default 计算，都是越高越好。在线阈值：吞吐加速比不低于 0.95，TPOT 不低于 0.9524，TTFT 不低于 0.9091。离线没有单独定义阈值，本报告对平均 latency 和吞吐都按不低于 0.95 判定。
- 离线：11 个中大型模型（Qwen3.6-35B-A3B 四个版本、Qwen3.8-27B 三个版本、Qwen3-30B-A3B-W8A8、Qwen2.5-VL-7B、DeepSeek-V2-Lite、Qwen3-8B-W8A8）的平均 latency 加速比在 0.995–1.050 之间，吞吐在 0.943–1.045 之间。两轮都有 2% 以上 latency 收益的是 Qwen2.5-VL-7B-Instruct、Qwen3-8B-W8A8、Qwen3-30B-A3B-W8A8。
- 在线 QPS inf：11 个中大型条目（含 Qwen3.8-27B-W8A8-TP2 和补测的 Qwen3.6-35B-A3B-TP2）里 10 个的三项指标两轮都在阈值内，例外是 Qwen3.6-35B-A3B-W8A8-MXFP8，它的 TTFT 第 2 轮为 0.860。Qwen2.5-VL-7B-Instruct 两轮吞吐 +4.1%–4.3%、TPOT +4.3%–4.9%，是中大型模型里在线收益最明确的一个。
- 三个小模型（Qwen3.5-0.8B、Qwen3-0.6B-W8A8、Qwen3-0.6B）的离线结果轮间波动大，各有 1 个单元低于 0.95，另一轮方向相反。在线 QPS inf 上 Qwen3-0.6B-W8A8 第 2 轮吞吐 0.887、TPOT 0.860。
- 幅度偏大、需要复测才能确认的在线收益有三处：Qwen3-30B-A3B-W8A8 的吞吐 1.082 / 1.144、TTFT 1.241 / 1.786；Qwen3.5-0.8B 的吞吐 1.148 / 1.061、TTFT 1.930 / 1.581；DeepSeek-V2-Lite 第 2 轮的 TTFT 1.246。其中 Qwen3.5-0.8B 运行期间所在的 0 号卡上有其他容器的进程。
- 90 次 Inductor 运行（离线 60、在线 28、TP2 补测 2）的日志判定全部为走 Inductor：启动行的 backend 是 inductor，有编译或加载已编译图的记录，默认编译器的标记和离开 Inductor 路径的警告都是 0 行。
- Inductor 编译缓存：离线每条路径的缓存目录在该条路径第一次启动（第 1 轮 latency）时是 cold，之后三次启动（同一轮的 throughput 和第 2 轮）都是 warm；在线是第 1 轮 cold、第 2 轮 warm。15 个离线条目和 30 次在线 Inductor 运行无一例外。
- 原始结果：服务器 `results/perf_offline_20261210_01/`、`results/perf_qpsinf_20261210_01/`、`results/perf_qpsinf_tp2_20261210_01/`；本地 `server-results/benchmark/20261210_perf_offline_qpsinf/`（不含缓存）。

## 环境与配置

- A5 容器 `inductor_214build_z00896543_20261120_1546`，8 × Ascend950DT，CANN 9.2.0；Python 3.12，torch 2.13.0+cpu，vllm-ascend 0.33.0（editable 安装，直接用源码树）。
- pytorch 源码在分支 `hanya/fix/torch-npu-2.13.0-post1` 的 `6f34428052`，工作区无改动；已安装的 torch_npu 是 `2.13.0.post1+git6f34428`，RECORD 的 2720 个文件全部一致，`torch_npu/` 下 532 个 `.py` 与源码树逐字节相同。vllm-ascend 源码在 `main-dev` 的 `8215785`，工作区无改动。两个仓库与容器 `inductor_cann930b1_z00896543_20261128_1110` 是同一批提交，都不含 RMSNorm 和 sigmoid 的精度修复。torch 的 RECORD 12417 个文件一致，没有补丁。
- 测试脚本：`tests/full_benchmark.skill/scripts/`（InfraDocs 提交 `c0b56fe` 时的内容），三个批次各自保存了逐文件的哈希清单 `benchmark_scripts_md5.txt`。
- 两个阶段共同的服务参数：真实权重，显存利用率 0.8，最大上下文 40960，并发上限 `--max-num-seqs 256`，`--seed 0`，prefix caching 用 vLLM 默认值。
- 每个条目用自己的缓存目录，default 和 Inductor 各一个。

## 方法

- 同时最多使用 4 张卡，每个任务启动时由 `npu_run.sh` 按卡号升序在 8 张卡里挑没有进程、HBM 低于 6000 MB 的卡，占位后静置 15 秒复核。开跑时 0、1 号卡上有其他容器的进程，前半段的任务落在 2–7 号卡；之后 0 号卡空出来被用到，期间有其他容器的短时进程出现（见"运行期间的外来进程"）。
- 每个条目 2 轮，每轮先 default 后 Inductor。
- 离线引擎性能（`PHASE=engine_performance`）：每条路径测两项，各自启动一个引擎。latency 用 `vllm bench latency`，batch 8、输入 32 个 token、输出 128 个 token，预热 5 次、测量 15 次；throughput 用 `vllm bench throughput`，ShareGPT 200 条。不设置图捕获尺寸，由 vLLM 和 vllm-ascend 决定。
- 在线 QPS inf（`PHASE=serving_performance`，任务清单第四列传 `--qps inf --skip-long`）：ShareGPT 200 条请求、预热 10 条、固定输出 256 个 token（`--ignore-eos`）、请求速率 inf。图捕获上限 1024，尺寸为 1、2、4、8、16、24、32，再按 2 的幂到 1024，两条路径相同。
- BF16 的 Qwen3.6-35B-A3B 在线用 TP2 单独成一个批次（名字 `Qwen3.6-35B-A3B-TP2`），参数与上面相同；它的离线结果仍是单卡。
- 判定：单个"模型 × 负载 × 轮次"单元的三项加速比都在阈值内记为阈值内；两轮的取值用中位数（两轮时即均值），方括号里是各轮的最小值和最大值。大于 1.05 用粗体，小于 0.95 用斜体。

## 结果总览

每格是 2 轮加速比的中位数。最后一栏是低于阈值的单元数：离线统计平均 latency 和吞吐两项里低于 0.95 的单元（每个模型最多 4 个），在线统计三项指标里任意一项低于阈值的轮数。

| 模型 | 离线 latency | 离线 throughput | 在线 吞吐 | 在线 TPOT | 在线 TTFT | 低于阈值的单元数（离线 / 在线） |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.6-35B-A3B-W8A8 | 1.005 | 0.999 | 1.005 | 1.003 | 1.030 | 0 / 0 |
| Qwen3.6-35B-A3B | 1.021 | 1.045 | 失败 | 失败 | 失败 | 0 / 0 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | 1.015 | 1.006 | 0.991 | 1.004 | *0.906* | 0 / 1 |
| Qwen3.6-35B-A3B-W4A8-MXFP | 1.013 | 1.003 | 1.000 | 1.002 | 0.984 | 0 / 0 |
| Qwen3.8-27B-W8A8 | 1.005 | 1.001 | 1.005 | 0.998 | 1.035 | 0 / 0 |
| Qwen3.8-27B-W8A8-MXFP8 | 0.995 | 1.009 | 1.003 | 1.011 | 0.983 | 0 / 0 |
| Qwen3.8-27B-W8A8-TP2 | 0.999 | *0.943* | 1.006 | 1.003 | 1.019 | 1 / 0 |
| Qwen3-30B-A3B-W8A8 | 1.040 | 1.028 | **1.113** | **1.057** | **1.514** | 0 / 0 |
| Qwen2.5-VL-7B-Instruct | 1.050 | 1.040 | 1.042 | 1.046 | 1.027 | 0 / 0 |
| DeepSeek-V2-Lite | 1.022 | 0.999 | 1.032 | 1.015 | **1.126** | 0 / 0 |
| Qwen3-8B-W8A8 | 1.046 | 1.030 | 1.014 | 1.014 | 1.013 | 0 / 0 |
| Qwen3.5-0.8B | 1.023 | 0.954 | **1.105** | 1.013 | **1.756** | 1 / 0 |
| Qwen3-0.6B-W8A8 | 0.958 | 1.031 | *0.948* | *0.938* | 1.010 | 1 / 1 |
| Qwen3-0.6B | 0.956 | **1.079** | 1.049 | 1.013 | **1.213** | 1 / 0 |
| Qwen3.8-27B | 1.011 | 1.017 | 1.003 | 1.001 | 0.999 | 0 / 0 |
| Qwen3.6-35B-A3B-TP2 | — | — | 1.013 | 1.011 | 1.028 | 0 / 0 |

## 离线引擎性能

每个模型三项：平均 latency、P99 latency（batch 8、输入 32、输出 128）和吞吐（ShareGPT 200 条）。default → Inductor 一栏是各轮的均值。

| 模型 | 测试 | 指标 | 轮数 | default → Inductor | 加速比中位数 | 各轮范围 | 低于 0.95 的单元数 |
|---|---|---|---:|---:|---:|---:|---:|
| Qwen3.6-35B-A3B-W8A8 | latency | avg latency (秒) | 2 | 1.4670 → 1.4596 | 1.005 | [0.998, 1.012] | 0 |
| Qwen3.6-35B-A3B-W8A8 | latency | p99 latency (秒) | 2 | 1.5203 → 1.5365 | 0.989 | [0.975, 1.004] | 0 |
| Qwen3.6-35B-A3B-W8A8 | throughput | tokens per second (tok/s) | 2 | 4241.1 → 4245.3 | 0.999 | [0.985, 1.012] | 0 |
| Qwen3.6-35B-A3B | latency | avg latency (秒) | 2 | 1.4867 → 1.4556 | 1.021 | [1.018, 1.025] | 0 |
| Qwen3.6-35B-A3B | latency | p99 latency (秒) | 2 | 1.5811 → 1.5321 | 1.032 | [1.029, 1.035] | 0 |
| Qwen3.6-35B-A3B | throughput | tokens per second (tok/s) | 2 | 3387.7 → 3508.0 | 1.045 | [1.008, 1.083] | 0 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | latency | avg latency (秒) | 2 | 1.3077 → 1.2880 | 1.015 | [1.011, 1.020] | 0 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | latency | p99 latency (秒) | 2 | 1.3981 → 1.3696 | 1.021 | [1.020, 1.022] | 0 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | throughput | tokens per second (tok/s) | 2 | 4608.6 → 4634.6 | 1.006 | [1.003, 1.010] | 0 |
| Qwen3.6-35B-A3B-W4A8-MXFP | latency | avg latency (秒) | 2 | 1.3060 → 1.2897 | 1.013 | [1.011, 1.014] | 0 |
| Qwen3.6-35B-A3B-W4A8-MXFP | latency | p99 latency (秒) | 2 | 1.3924 → 1.3780 | 1.010 | [1.007, 1.014] | 0 |
| Qwen3.6-35B-A3B-W4A8-MXFP | throughput | tokens per second (tok/s) | 2 | 5184.8 → 5201.1 | 1.003 | [1.003, 1.003] | 0 |
| Qwen3.8-27B-W8A8 | latency | avg latency (秒) | 2 | 2.0179 → 2.0082 | 1.005 | [1.002, 1.008] | 0 |
| Qwen3.8-27B-W8A8 | latency | p99 latency (秒) | 2 | 2.1467 → 2.1411 | 1.003 | [1.002, 1.004] | 0 |
| Qwen3.8-27B-W8A8 | throughput | tokens per second (tok/s) | 2 | 3186.8 → 3191.9 | 1.001 | [0.995, 1.007] | 0 |
| Qwen3.8-27B-W8A8-MXFP8 | latency | avg latency (秒) | 2 | 2.2552 → 2.2661 | 0.995 | [0.994, 0.996] | 0 |
| Qwen3.8-27B-W8A8-MXFP8 | latency | p99 latency (秒) | 2 | 2.3841 → 2.3867 | 0.999 | [0.998, 1.000] | 0 |
| Qwen3.8-27B-W8A8-MXFP8 | throughput | tokens per second (tok/s) | 2 | 3035.2 → 3061.2 | 1.009 | [1.008, 1.009] | 0 |
| Qwen3.8-27B-W8A8-TP2 | latency | avg latency (秒) | 2 | 1.9789 → 1.9805 | 0.999 | [0.997, 1.001] | 0 |
| Qwen3.8-27B-W8A8-TP2 | latency | p99 latency (秒) | 2 | 2.1369 → 2.2079 | 0.968 | [0.930, 1.007] | 1 |
| Qwen3.8-27B-W8A8-TP2 | throughput | tokens per second (tok/s) | 2 | 3856.4 → 3670.8 | *0.943* | [0.884, 1.002] | 1 |
| Qwen3-30B-A3B-W8A8 | latency | avg latency (秒) | 2 | 1.3714 → 1.3188 | 1.040 | [1.036, 1.043] | 0 |
| Qwen3-30B-A3B-W8A8 | latency | p99 latency (秒) | 2 | 1.4048 → 1.4175 | 0.991 | [0.989, 0.993] | 0 |
| Qwen3-30B-A3B-W8A8 | throughput | tokens per second (tok/s) | 2 | 6329.1 → 6504.8 | 1.028 | [1.026, 1.030] | 0 |
| Qwen2.5-VL-7B-Instruct | latency | avg latency (秒) | 2 | 0.9442 → 0.8994 | 1.050 | [1.040, 1.059] | 0 |
| Qwen2.5-VL-7B-Instruct | latency | p99 latency (秒) | 2 | 1.0035 → 0.9649 | 1.039 | [1.008, 1.071] | 0 |
| Qwen2.5-VL-7B-Instruct | throughput | tokens per second (tok/s) | 2 | 9700.8 → 10092.0 | 1.040 | [1.038, 1.043] | 0 |
| DeepSeek-V2-Lite | latency | avg latency (秒) | 2 | 1.0037 → 0.9822 | 1.022 | [1.009, 1.035] | 0 |
| DeepSeek-V2-Lite | latency | p99 latency (秒) | 2 | 1.0717 → 1.0455 | 1.025 | [1.004, 1.047] | 0 |
| DeepSeek-V2-Lite | throughput | tokens per second (tok/s) | 2 | 7782.8 → 7771.8 | 0.999 | [0.997, 1.000] | 0 |
| Qwen3-8B-W8A8 | latency | avg latency (秒) | 2 | 0.8756 → 0.8368 | 1.046 | [1.038, 1.055] | 0 |
| Qwen3-8B-W8A8 | latency | p99 latency (秒) | 2 | 0.9603 → 0.9072 | **1.059** | [1.020, 1.099] | 0 |
| Qwen3-8B-W8A8 | throughput | tokens per second (tok/s) | 2 | 10522.9 → 10838.2 | 1.030 | [1.029, 1.031] | 0 |
| Qwen3.5-0.8B | latency | avg latency (秒) | 2 | 0.5651 → 0.5529 | 1.023 | [0.997, 1.049] | 0 |
| Qwen3.5-0.8B | latency | p99 latency (秒) | 2 | 0.6966 → 0.6271 | **1.124** | [1.020, 1.228] | 0 |
| Qwen3.5-0.8B | throughput | tokens per second (tok/s) | 2 | 8764.7 → 8387.6 | 0.954 | [0.947, 0.962] | 1 |
| Qwen3-0.6B-W8A8 | latency | avg latency (秒) | 2 | 0.5667 → 0.5937 | 0.958 | [0.906, 1.009] | 1 |
| Qwen3-0.6B-W8A8 | latency | p99 latency (秒) | 2 | 0.6393 → 0.7048 | *0.913* | [0.831, 0.995] | 1 |
| Qwen3-0.6B-W8A8 | throughput | tokens per second (tok/s) | 2 | 16451.2 → 16943.9 | 1.031 | [0.984, 1.078] | 0 |
| Qwen3-0.6B | latency | avg latency (秒) | 2 | 0.5743 → 0.6020 | 0.956 | [0.910, 1.003] | 1 |
| Qwen3-0.6B | latency | p99 latency (秒) | 2 | 0.6278 → 0.6935 | *0.907* | [0.859, 0.954] | 1 |
| Qwen3-0.6B | throughput | tokens per second (tok/s) | 2 | 15602.6 → 16841.5 | **1.079** | [1.079, 1.080] | 0 |
| Qwen3.8-27B | latency | avg latency (秒) | 2 | 2.9609 → 2.9293 | 1.011 | [1.010, 1.012] | 0 |
| Qwen3.8-27B | latency | p99 latency (秒) | 2 | 3.0805 → 3.0553 | 1.008 | [1.003, 1.013] | 0 |
| Qwen3.8-27B | throughput | tokens per second (tok/s) | 2 | 2320.9 → 2361.0 | 1.017 | [1.012, 1.022] | 0 |

### 低于 0.95 的单元

| 模型 | 测试 | 指标 | 轮次 | default | Inductor | 加速比 | 同一模型另一轮的加速比 |
|---|---|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B-W8A8-TP2 | throughput | tokens per second | 1 | 3267.1 | 2888.9 | 0.884 | 1.002 |
| Qwen3.5-0.8B | throughput | tokens per second | 1 | 5652.3 | 5350.4 | 0.947 | 0.962 |
| Qwen3-0.6B-W8A8 | latency | avg latency | 2 | 0.5699 | 0.6289 | 0.906 | 1.009 |
| Qwen3-0.6B | latency | avg latency | 1 | 0.5760 | 0.6329 | 0.910 | 1.003 |

四个单元所在的另一轮都在阈值内，方向相反，两轮不足以判定为回退。

### 两轮之间绝对吞吐的差别

Qwen3.5、Qwen3.6、Qwen3.8 系列的 9 个条目，第 1 轮吞吐都比第 2 轮低 15.5%–52.8%，default 和 Inductor 都如此；其余 6 个条目两轮相差不到 1%。两次运行的请求和 token 总数相同（每轮 91,226 个 token），差别在用时上。原因没有查明。同一轮里 default 和 Inductor 是相邻时间测的，轮内比较不受影响；这些模型的绝对吞吐应以第 2 轮为准。

| 模型 | default 第 1 轮 / 第 2 轮 (tok/s) | Inductor 第 1 轮 / 第 2 轮 (tok/s) | 第 1 轮比第 2 轮低 |
|---|---:|---:|---:|
| Qwen3.6-35B-A3B-W8A8 | 3495.3 / 4987.0 | 3443.5 / 5047.2 | 30.8% |
| Qwen3.6-35B-A3B | 2499.8 / 4275.5 | 2708.3 / 4307.7 | 39.3% |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | 3657.9 / 5559.4 | 3693.7 / 5575.5 | 34.0% |
| Qwen3.6-35B-A3B-W4A8-MXFP | 4064.9 / 6304.7 | 4078.2 / 6324.1 | 35.5% |
| Qwen3.8-27B-W8A8 | 2800.2 / 3573.4 | 2786.3 / 3597.5 | 22.1% |
| Qwen3.8-27B-W8A8-MXFP8 | 2690.6 / 3379.8 | 2715.3 / 3407.1 | 20.3% |
| Qwen3.8-27B-W8A8-TP2 | 3267.1 / 4445.8 | 2888.9 / 4452.7 | 30.8% |
| Qwen3-30B-A3B-W8A8 | 6333.1 / 6325.2 | 6495.4 / 6514.3 | 0.1% |
| Qwen2.5-VL-7B-Instruct | 9683.5 / 9718.2 | 10099.6 / 10084.3 | 0.1% |
| DeepSeek-V2-Lite | 7779.9 / 7785.7 | 7777.6 / 7766.1 | -0.0% |
| Qwen3-8B-W8A8 | 10492.8 / 10553.1 | 10814.3 / 10862.1 | 0.5% |
| Qwen3.5-0.8B | 5652.3 / 11877.1 | 5350.4 / 11424.8 | 52.8% |
| Qwen3-0.6B-W8A8 | 16089.3 / 16813.2 | 17336.3 / 16551.5 | -0.2% |
| Qwen3-0.6B | 15675.3 / 15529.8 | 16929.3 / 16753.7 | -1.0% |
| Qwen3.8-27B | 2131.3 / 2510.5 | 2156.3 / 2565.6 | 15.5% |

## 在线 ShareGPT QPS inf

| 模型 | 轮数 | 吞吐 (tokens/s) | TPOT (ms) | TTFT (ms) | 吞吐加速比 | TPOT 加速比 | TTFT 加速比 | 阈值内轮数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.6-35B-A3B-W8A8 | 2 | 4832.4 → 4854.2 | 37.09 → 37.00 | 1052.3 → 1023.8 | 1.005 [0.999, 1.010] | 1.003 [1.001, 1.004] | 1.030 [0.960, 1.100] | 2/2 |
| Qwen3.6-35B-A3B | 0 | 服务未能启动 | | | | | | |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | 2 | 5276.6 → 5226.7 | 34.17 → 34.05 | 918.3 → 1016.0 | 0.991 [0.984, 0.997] | 1.004 [1.003, 1.004] | *0.906* [0.860, 0.952] | 1/2 |
| Qwen3.6-35B-A3B-W4A8-MXFP | 2 | 5910.7 → 5909.6 | 30.00 → 29.92 | 939.3 → 954.3 | 1.000 [0.996, 1.004] | 1.002 [1.001, 1.004] | 0.984 [0.937, 1.032] | 2/2 |
| Qwen3.8-27B-W8A8 | 2 | 2167.7 → 2177.9 | 63.78 → 63.90 | 3405.6 → 3291.7 | 1.005 [0.998, 1.011] | 0.998 [0.987, 1.009] | 1.035 [1.024, 1.045] | 2/2 |
| Qwen3.8-27B-W8A8-MXFP8 | 2 | 2003.6 → 2008.6 | 57.90 → 57.26 | 5470.3 → 5564.6 | 1.003 [0.994, 1.011] | 1.011 [0.994, 1.029] | 0.983 [0.972, 0.994] | 2/2 |
| Qwen3.8-27B-W8A8-TP2 | 2 | 3384.2 → 3404.1 | 49.93 → 49.78 | 2308.0 → 2265.9 | 1.006 [1.002, 1.009] | 1.003 [1.003, 1.003] | 1.019 [0.995, 1.042] | 2/2 |
| Qwen3-30B-A3B-W8A8 | 2 | 5783.6 → 6435.4 | 27.87 → 26.37 | 1490.5 → 1000.3 | **1.113** [1.082, 1.144] | **1.057** [1.055, 1.058] | **1.514** [1.241, 1.786] | 2/2 |
| Qwen2.5-VL-7B-Instruct | 2 | 8317.5 → 8665.9 | 18.83 → 18.00 | 1204.0 → 1172.9 | 1.042 [1.041, 1.043] | 1.046 [1.043, 1.049] | 1.027 [1.021, 1.032] | 2/2 |
| DeepSeek-V2-Lite | 2 | 7794.6 → 8037.7 | 20.37 → 20.08 | 1191.9 → 1060.6 | 1.032 [1.003, 1.061] | 1.015 [1.003, 1.026] | **1.126** [1.006, 1.246] | 2/2 |
| Qwen3-8B-W8A8 | 2 | 8444.5 → 8562.5 | 19.32 → 19.04 | 982.6 → 970.1 | 1.014 [1.007, 1.021] | 1.014 [1.014, 1.015] | 1.013 [0.984, 1.043] | 2/2 |
| Qwen3.5-0.8B | 2 | 9818.7 → 10831.3 | 16.48 → 16.28 | 914.5 → 520.0 | **1.105** [1.061, 1.148] | 1.013 [0.991, 1.035] | **1.756** [1.581, 1.930] | 2/2 |
| Qwen3-0.6B-W8A8 | 2 | 13239.2 → 12525.4 | 12.05 → 12.89 | 684.6 → 678.2 | *0.948* [0.887, 1.008] | *0.938* [0.860, 1.017] | 1.010 [0.989, 1.031] | 1/2 |
| Qwen3-0.6B | 2 | 13017.1 → 13659.7 | 11.80 → 11.65 | 800.4 → 659.7 | 1.049 [1.046, 1.053] | 1.013 [1.012, 1.014] | **1.213** [1.200, 1.227] | 2/2 |
| Qwen3.8-27B | 2 | 1387.0 → 1390.7 | 47.38 → 47.32 | 12342.5 → 12352.4 | 1.003 [0.997, 1.009] | 1.001 [0.992, 1.010] | 0.999 [0.987, 1.011] | 2/2 |
| Qwen3.6-35B-A3B-TP2 | 2 | 5851.2 → 5925.4 | 30.35 → 30.02 | 942.8 → 918.0 | 1.013 [1.009, 1.017] | 1.011 [1.010, 1.012] | 1.028 [1.003, 1.052] | 2/2 |

### 低于阈值的单元

| 模型 | 轮次 | 吞吐加速比 | TPOT 加速比 | TTFT 加速比 |
|---|---:|---:|---:|---:|
| Qwen3-0.6B-W8A8 | 2 | 0.887 | 0.860 | 1.031 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | 2 | 0.984 | 1.003 | 0.860 |

- Qwen3-0.6B-W8A8 第 2 轮：default 13607.6 → Inductor 12070.9 tok/s，TPOT 11.62 → 13.52 ms。四次启动的可用 KV cache 都是 71.69 GiB，运行期间没有外来进程记录。第 1 轮是 1.008，两轮方向相反，原因没有查明。
- Qwen3.6-35B-A3B-W8A8-MXFP8 第 2 轮的 TTFT：default 913.6 ms，Inductor 1062.9 ms。这个任务全程在 0 号卡上，三次服务启动期间 0 号卡上都记录到其他容器的进程（13:56–14:08，其中进程 857515 持续 11 分钟以上），第 2 轮 default 启动时可用 KV cache 是 36.28 GiB，其余三次是 35.78–35.92 GiB。这一轮的 TTFT 不能排除受了影响。

### 幅度偏大的收益

下表是低于阈值、有外来进程记录或加速比超过 1.1 的几个模型的逐轮绝对值，格式为 default → Inductor。

| 模型 | 轮次 | 吞吐 (tok/s) | 吞吐加速比 | TPOT (ms) | TPOT 加速比 | TTFT (ms) | TTFT 加速比 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B-W8A8 | 1 | 12870.7 → 12979.8 | 1.008 | 12.47 → 12.26 | 1.017 | 685.2 → 693.0 | 0.989 |
| Qwen3-0.6B-W8A8 | 2 | 13607.6 → 12070.9 | *0.887* | 11.62 → 13.52 | *0.860* | 684.1 → 663.5 | 1.031 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | 1 | 5265.8 → 5249.5 | 0.997 | 34.22 → 34.09 | 1.004 | 922.9 → 969.1 | 0.952 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | 2 | 5287.5 → 5204.0 | 0.984 | 34.11 → 34.01 | 1.003 | 913.6 → 1062.9 | *0.860* |
| Qwen3-30B-A3B-W8A8 | 1 | 5856.0 → 6336.7 | **1.082** | 28.01 → 26.47 | **1.058** | 1348.8 → 1086.8 | **1.241** |
| Qwen3-30B-A3B-W8A8 | 2 | 5711.2 → 6534.1 | **1.144** | 27.72 → 26.27 | **1.055** | 1632.1 → 913.8 | **1.786** |
| Qwen3.5-0.8B | 1 | 9449.4 → 10852.2 | **1.148** | 16.77 → 16.20 | 1.035 | 1019.7 → 528.3 | **1.930** |
| Qwen3.5-0.8B | 2 | 10187.9 → 10810.3 | **1.061** | 16.20 → 16.35 | 0.991 | 809.3 → 511.8 | **1.581** |
| DeepSeek-V2-Lite | 1 | 8001.5 → 8028.7 | 1.003 | 20.09 → 20.03 | 1.003 | 1087.4 → 1081.0 | 1.006 |
| DeepSeek-V2-Lite | 2 | 7587.6 → 8046.8 | **1.061** | 20.66 → 20.13 | 1.026 | 1296.5 → 1040.3 | **1.246** |

- Qwen3-30B-A3B-W8A8：两轮同向，没有外来进程记录，四次启动 KV cache 都是 43.31 GiB（Inductor 第 1 轮 43.28）。第 2 轮的 default 吞吐比第 1 轮低 2.5%、TTFT 高 283 ms，default 自己两轮就不一致。11-28 批次同一个负载的吞吐加速比是 1.046–1.056，本批的 1.082 / 1.144 需要复测确认是代码变化带来的还是波动。
- Qwen3.5-0.8B：两轮 TTFT 都是 default 明显更慢（1019.7、809.3 ms，Inductor 是 528.3、511.8 ms）。任务在 0 号卡上，三次服务启动期间有其他容器的进程；default 两次压测期间是否也有，日志里不能确定。
- DeepSeek-V2-Lite 第 2 轮：default 吞吐比第 1 轮低 5.2%、TTFT 高 209 ms，是 default 这一次变慢，不是 Inductor 变快。

### 与 2026-11-28 批次的在线 QPS inf 对比

11-28 批次（`20261128_perf_cap1024_SUMMARY.md`）在同一个容器里跑，torch_npu 是 `+gitddd0c9f`、vllm-ascend 是 `0e82ba34`，并发上限 32；本批 torch_npu 是 `+git6f34428`、vllm-ascend 是 `8215785`，并发上限 256。条件不同，只能看加速比的大致范围。

| 模型 | 11-28 吞吐 / TPOT / TTFT | 本批 吞吐 / TPOT / TTFT |
|---|---|---|
| Qwen3.6-35B-A3B-W8A8 | 1.016 / 1.014 / 1.021 | 1.005 / 1.003 / 1.030 |
| Qwen3.6-35B-A3B | 1.008 / 1.005 / 1.009 | 失败 / 失败 / 失败 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | 1.025 / 1.018 / 1.029 | 0.991 / 1.004 / 0.906 |
| Qwen3.6-35B-A3B-W4A8-MXFP | 1.000 / 1.004 / 0.994 | 1.000 / 1.002 / 0.984 |
| Qwen3.8-27B-W8A8 | 1.011 / 0.992 / 1.014 | 1.005 / 0.998 / 1.035 |
| Qwen3.8-27B-W8A8-MXFP8 | 1.009 / 1.015 / 1.006 | 1.003 / 1.011 / 0.983 |
| Qwen3.8-27B-W8A8-TP2 | 1.008 / 1.006 / 1.009 | 1.006 / 1.003 / 1.019 |
| Qwen3-30B-A3B-W8A8 | 1.051 / 1.046 / 1.053 | 1.113 / 1.057 / 1.514 |
| Qwen2.5-VL-7B-Instruct | 1.052 / 1.055 / 1.092 | 1.042 / 1.046 / 1.027 |
| DeepSeek-V2-Lite | 1.002 / 0.999 / 1.011 | 1.032 / 1.015 / 1.126 |
| Qwen3-8B-W8A8 | 1.039 / 1.039 / 1.034 | 1.014 / 1.014 / 1.013 |
| Qwen3.5-0.8B | 1.004 / 0.990 / 1.026 | 1.105 / 1.013 / 1.756 |
| Qwen3-0.6B-W8A8 | 0.972 / 0.967 / 0.986 | 0.948 / 0.938 / 1.010 |
| Qwen3-0.6B | 1.051 / 1.046 / 1.088 | 1.049 / 1.013 / 1.213 |
| Qwen3.8-27B | 1.005 / 1.007 / 1.003 | 1.003 / 1.001 / 0.999 |
| Qwen3.6-35B-A3B-TP2 | — / — / — | 1.013 / 1.011 / 1.028 |

9 个有结果的中大型 TP1 条目里，8 个的吞吐加速比与 11-28 相差不超过 0.034，例外是 Qwen3-30B-A3B-W8A8，本批的中位数高 0.062（两轮分别高 0.026 和 0.098）。三个小模型的 TTFT 两批相差较大，两边都是轮间波动大的负载。

## BF16 的 Qwen3.6-35B-A3B：单卡启动失败与 TP2 补测

- 在线第 1 轮 default 的服务没有起来，报错是 `max_num_seqs (256) exceeds available Mamba cache blocks (206)`，由 vLLM `config/compilation.py:1525` 的 `resolve_cudagraph_mode_and_sizes` 抛出，调用点是 vllm-ascend `patch/worker/patch_model_runner.py:158` 的 `initialize_kv_cache`。原因：BF16 权重约 67 GB，显存利用率 0.8 下可用 KV cache 只有 4.53 GiB，分到的 Mamba 缓存块是 206 个，少于并发上限 256；每条解码序列要占一个 Mamba 缓存块。报错信息给的出路是把并发上限降到 206 以内，或者提高显存利用率。11-28 批次这个模型的并发上限是 32，可以启动。
- 同一个模型的离线阶段不受影响，因为不设置图捕获尺寸。
- TP2 补测：每卡权重约 33.5 GB，可用 KV cache 37.85–37.87 GiB，四次启动一致；800 条请求全部成功。

| 轮次 | 吞吐 (tok/s) | 吞吐加速比 | TPOT (ms) | TPOT 加速比 | TTFT (ms) | TTFT 加速比 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 5851.1 → 5903.1 | 1.009 | 30.33 → 30.03 | 1.010 | 946.3 → 943.2 | 1.003 |
| 2 | 5851.3 → 5947.8 | 1.017 | 30.36 → 30.01 | 1.012 | 939.4 → 892.8 | 1.052 |

## 运行期间的外来进程

`npu_run.sh` 每隔约 6 秒检查一次所选卡上的进程，出现本任务的占位进程和服务进程以外的进程时记一行"运行期出现外来 NPU 进程"。完整记录见附录。

- 记录集中在 0 号卡。13:30–14:35 之间在 0 号卡上运行的 4 个任务都有记录：Qwen3.6-35B-A3B-W8A8（3 条）、Qwen3.8-27B-W8A8-MXFP8（11 条，其中 4 条是同一个进程 857515）、Qwen3.5-0.8B（3 条）、Qwen3.8-27B-W8A8-TP2（0 号卡上 3 条）。
- 其他卡上的记录都是在两条路径的服务切换时刻出现一次的短时进程，按以往的经验是本任务上一条路径的服务进程，不是别人的任务；事后查不到这些进程号的归属，不能逐一证实。
- 两个 TP2 任务各有几条"两张卡各一个、进程号相邻"的记录（Qwen3.8-27B-W8A8-TP2 的 14:44:17，Qwen3.6-35B-A3B-TP2 的 14:52:47、14:59:09、15:03:07、15:06:52），进程名是 `VLLM::Worker_TP`，父进程是本容器的初始化进程，是本任务自己的 TP2 工作进程。
- 受影响的单元已在"低于阈值的单元"和"幅度偏大的收益"里逐个说明。

## Inductor 路径核查

每次 Inductor 运行结束后，`runtime.py evidence` 从服务日志判断这次运行有没有走 Inductor。

| 批次 | Inductor 运行次数 | 判定为走 Inductor | 编译或加载已编译图 | 默认编译器标记 | 离开路径的警告 |
|---|---:|---:|---:|---:|---:|
| 离线 | 60 | 60 | 60 | 0 | 0 |
| 在线 QPS inf | 28 | 28 | 28 | 0 | 0 |
| 在线 QPS inf（BF16 35B，TP2） | 2 | 2 | 2 | 0 | 0 |

判定依据：启动行的 backend 为 inductor 且不是 eager 模式；日志里有编译或加载已编译图的记录；`AscendCompiler`、`npugraph_ex`、`torchair` 等默认编译器的标记为 0 行，Inductor 路径失效的警告、重编译上限和缓存加载失败的警告为 0 行。

## 完整性检查

| 批次 | 任务 | 对比结果 | Inductor 证据 | 请求 | 低于阈值 | 校验结论 |
|---|---|---|---|---|---|---|
| 离线引擎性能 | 15/15 | 60/60 | 60/60 | latency 测量 900 次迭代 | 4 个单元 | PASS |
| 在线 QPS inf | 14/15（BF16 35B 单卡失败） | 28/28 | 28/28 | 11,200 条全部完整 | 2 个单元 | PARTIAL |
| 在线 QPS inf（BF16 35B，TP2） | 1/1 | 2/2 | 2/2 | 800 条全部完整 | 0 | PASS |

- 校验器检查产物是否完整、缓存目录、Inductor 证据和请求计数；它按任务清单第四列的 `--qps` 和 `--skip-long` 判断应有哪几个负载的结果。
- 两条路径的图捕获上限和尺寸列表一致（在线 1024、12 个尺寸）。
- 每份报告的中位数和最小/最大值来自 2 轮，单轮波动不能解释为稳定收益或回退。多模态模型只用了文本负载。
- 结束时本任务没有残留进程，用过的卡 HBM 回到约 4.8 GB 基线。

## 文件位置

| 内容 | 路径 |
|---|---|
| 服务器结果（含缓存） | `/home/z00896543/validation/214build_20261120_1546/results/perf_offline_20261210_01/`、`perf_qpsinf_20261210_01/`、`perf_qpsinf_tp2_20261210_01/` |
| 本地结果（不含缓存） | `server-results/benchmark/20261210_perf_offline_qpsinf/offline/`、`qpsinf/`，各含 `SUMMARY.md`、`summary.json`、`validation.json`、逐模型结果和日志；`driver.log` 是主批次完整日志 |
| 调度脚本 | `server-scripts/benchmark-runs/20261210_perf_offline_qpsinf/`（`run_perf_1210.sh`、`run_perf_1210_tp2.sh`、两份任务清单） |
| 表格生成脚本 | 同上目录的 `make_tables.py`，从本地归档的对比结果生成各表，`report_template.md` 是报告模板 |
| 测试脚本改动 | InfraDocs `8bf2eea`（派发间隔和选卡重试等待改为 20 秒）、`ab2cc4e`（校验器按任务清单的实际负载检查）；这两个提交在本批运行之后才同步到容器，本批运行用的是 `c0b56fe` 的脚本 |

## 附录：逐轮明细

### 离线引擎性能逐轮

| 模型 | 测试 | 指标 | 轮次 | default | Inductor | 加速比 |
|---|---|---|---:|---:|---:|---:|
| Qwen3.6-35B-A3B-W8A8 | latency | avg latency | 1 | 1.4584 | 1.4610 | 0.998 |
| Qwen3.6-35B-A3B-W8A8 | latency | avg latency | 2 | 1.4755 | 1.4582 | 1.012 |
| Qwen3.6-35B-A3B-W8A8 | latency | p99 latency | 1 | 1.5424 | 1.5359 | 1.004 |
| Qwen3.6-35B-A3B-W8A8 | latency | p99 latency | 2 | 1.4982 | 1.5370 | 0.975 |
| Qwen3.6-35B-A3B-W8A8 | throughput | tokens per second | 1 | 3495.3 | 3443.5 | 0.985 |
| Qwen3.6-35B-A3B-W8A8 | throughput | tokens per second | 2 | 4987.0 | 5047.2 | 1.012 |
| Qwen3.6-35B-A3B | latency | avg latency | 1 | 1.4929 | 1.4567 | 1.025 |
| Qwen3.6-35B-A3B | latency | avg latency | 2 | 1.4805 | 1.4546 | 1.018 |
| Qwen3.6-35B-A3B | latency | p99 latency | 1 | 1.5812 | 1.5365 | 1.029 |
| Qwen3.6-35B-A3B | latency | p99 latency | 2 | 1.5810 | 1.5277 | 1.035 |
| Qwen3.6-35B-A3B | throughput | tokens per second | 1 | 2499.8 | 2708.3 | **1.083** |
| Qwen3.6-35B-A3B | throughput | tokens per second | 2 | 4275.5 | 4307.7 | 1.008 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | latency | avg latency | 1 | 1.3088 | 1.2831 | 1.020 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | latency | avg latency | 2 | 1.3065 | 1.2929 | 1.011 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | latency | p99 latency | 1 | 1.4062 | 1.3787 | 1.020 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | latency | p99 latency | 2 | 1.3900 | 1.3605 | 1.022 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | throughput | tokens per second | 1 | 3657.9 | 3693.7 | 1.010 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | throughput | tokens per second | 2 | 5559.4 | 5575.5 | 1.003 |
| Qwen3.6-35B-A3B-W4A8-MXFP | latency | avg latency | 1 | 1.3015 | 1.2830 | 1.014 |
| Qwen3.6-35B-A3B-W4A8-MXFP | latency | avg latency | 2 | 1.3106 | 1.2964 | 1.011 |
| Qwen3.6-35B-A3B-W4A8-MXFP | latency | p99 latency | 1 | 1.3824 | 1.3627 | 1.014 |
| Qwen3.6-35B-A3B-W4A8-MXFP | latency | p99 latency | 2 | 1.4025 | 1.3933 | 1.007 |
| Qwen3.6-35B-A3B-W4A8-MXFP | throughput | tokens per second | 1 | 4064.9 | 4078.2 | 1.003 |
| Qwen3.6-35B-A3B-W4A8-MXFP | throughput | tokens per second | 2 | 6304.7 | 6324.1 | 1.003 |
| Qwen3.8-27B-W8A8 | latency | avg latency | 1 | 2.0263 | 2.0104 | 1.008 |
| Qwen3.8-27B-W8A8 | latency | avg latency | 2 | 2.0094 | 2.0060 | 1.002 |
| Qwen3.8-27B-W8A8 | latency | p99 latency | 1 | 2.1444 | 2.1412 | 1.002 |
| Qwen3.8-27B-W8A8 | latency | p99 latency | 2 | 2.1490 | 2.1410 | 1.004 |
| Qwen3.8-27B-W8A8 | throughput | tokens per second | 1 | 2800.2 | 2786.3 | 0.995 |
| Qwen3.8-27B-W8A8 | throughput | tokens per second | 2 | 3573.4 | 3597.5 | 1.007 |
| Qwen3.8-27B-W8A8-MXFP8 | latency | avg latency | 1 | 2.2588 | 2.2679 | 0.996 |
| Qwen3.8-27B-W8A8-MXFP8 | latency | avg latency | 2 | 2.2517 | 2.2643 | 0.994 |
| Qwen3.8-27B-W8A8-MXFP8 | latency | p99 latency | 1 | 2.3947 | 2.3952 | 1.000 |
| Qwen3.8-27B-W8A8-MXFP8 | latency | p99 latency | 2 | 2.3736 | 2.3782 | 0.998 |
| Qwen3.8-27B-W8A8-MXFP8 | throughput | tokens per second | 1 | 2690.6 | 2715.3 | 1.009 |
| Qwen3.8-27B-W8A8-MXFP8 | throughput | tokens per second | 2 | 3379.8 | 3407.1 | 1.008 |
| Qwen3.8-27B-W8A8-TP2 | latency | avg latency | 1 | 2.0065 | 2.0038 | 1.001 |
| Qwen3.8-27B-W8A8-TP2 | latency | avg latency | 2 | 1.9513 | 1.9572 | 0.997 |
| Qwen3.8-27B-W8A8-TP2 | latency | p99 latency | 1 | 2.1844 | 2.1695 | 1.007 |
| Qwen3.8-27B-W8A8-TP2 | latency | p99 latency | 2 | 2.0894 | 2.2464 | *0.930* |
| Qwen3.8-27B-W8A8-TP2 | throughput | tokens per second | 1 | 3267.1 | 2888.9 | *0.884* |
| Qwen3.8-27B-W8A8-TP2 | throughput | tokens per second | 2 | 4445.8 | 4452.7 | 1.002 |
| Qwen3-30B-A3B-W8A8 | latency | avg latency | 1 | 1.3693 | 1.3123 | 1.043 |
| Qwen3-30B-A3B-W8A8 | latency | avg latency | 2 | 1.3736 | 1.3253 | 1.036 |
| Qwen3-30B-A3B-W8A8 | latency | p99 latency | 1 | 1.4000 | 1.4156 | 0.989 |
| Qwen3-30B-A3B-W8A8 | latency | p99 latency | 2 | 1.4095 | 1.4193 | 0.993 |
| Qwen3-30B-A3B-W8A8 | throughput | tokens per second | 1 | 6333.1 | 6495.4 | 1.026 |
| Qwen3-30B-A3B-W8A8 | throughput | tokens per second | 2 | 6325.2 | 6514.3 | 1.030 |
| Qwen2.5-VL-7B-Instruct | latency | avg latency | 1 | 0.9558 | 0.9024 | **1.059** |
| Qwen2.5-VL-7B-Instruct | latency | avg latency | 2 | 0.9327 | 0.8964 | 1.040 |
| Qwen2.5-VL-7B-Instruct | latency | p99 latency | 1 | 1.0513 | 0.9820 | **1.071** |
| Qwen2.5-VL-7B-Instruct | latency | p99 latency | 2 | 0.9558 | 0.9478 | 1.008 |
| Qwen2.5-VL-7B-Instruct | throughput | tokens per second | 1 | 9683.5 | 10099.6 | 1.043 |
| Qwen2.5-VL-7B-Instruct | throughput | tokens per second | 2 | 9718.2 | 10084.3 | 1.038 |
| DeepSeek-V2-Lite | latency | avg latency | 1 | 1.0155 | 0.9810 | 1.035 |
| DeepSeek-V2-Lite | latency | avg latency | 2 | 0.9918 | 0.9833 | 1.009 |
| DeepSeek-V2-Lite | latency | p99 latency | 1 | 1.0824 | 1.0341 | 1.047 |
| DeepSeek-V2-Lite | latency | p99 latency | 2 | 1.0610 | 1.0568 | 1.004 |
| DeepSeek-V2-Lite | throughput | tokens per second | 1 | 7779.9 | 7777.6 | 1.000 |
| DeepSeek-V2-Lite | throughput | tokens per second | 2 | 7785.7 | 7766.1 | 0.997 |
| Qwen3-8B-W8A8 | latency | avg latency | 1 | 0.8741 | 0.8424 | 1.038 |
| Qwen3-8B-W8A8 | latency | avg latency | 2 | 0.8772 | 0.8311 | **1.055** |
| Qwen3-8B-W8A8 | latency | p99 latency | 1 | 0.9406 | 0.9224 | 1.020 |
| Qwen3-8B-W8A8 | latency | p99 latency | 2 | 0.9800 | 0.8920 | **1.099** |
| Qwen3-8B-W8A8 | throughput | tokens per second | 1 | 10492.8 | 10814.3 | 1.031 |
| Qwen3-8B-W8A8 | throughput | tokens per second | 2 | 10553.1 | 10862.1 | 1.029 |
| Qwen3.5-0.8B | latency | avg latency | 1 | 0.5672 | 0.5691 | 0.997 |
| Qwen3.5-0.8B | latency | avg latency | 2 | 0.5630 | 0.5367 | 1.049 |
| Qwen3.5-0.8B | latency | p99 latency | 1 | 0.7205 | 0.7061 | 1.020 |
| Qwen3.5-0.8B | latency | p99 latency | 2 | 0.6728 | 0.5480 | **1.228** |
| Qwen3.5-0.8B | throughput | tokens per second | 1 | 5652.3 | 5350.4 | *0.947* |
| Qwen3.5-0.8B | throughput | tokens per second | 2 | 11877.1 | 11424.8 | 0.962 |
| Qwen3-0.6B-W8A8 | latency | avg latency | 1 | 0.5636 | 0.5585 | 1.009 |
| Qwen3-0.6B-W8A8 | latency | avg latency | 2 | 0.5699 | 0.6289 | *0.906* |
| Qwen3-0.6B-W8A8 | latency | p99 latency | 1 | 0.6503 | 0.6534 | 0.995 |
| Qwen3-0.6B-W8A8 | latency | p99 latency | 2 | 0.6284 | 0.7563 | *0.831* |
| Qwen3-0.6B-W8A8 | throughput | tokens per second | 1 | 16089.3 | 17336.3 | **1.078** |
| Qwen3-0.6B-W8A8 | throughput | tokens per second | 2 | 16813.2 | 16551.5 | 0.984 |
| Qwen3-0.6B | latency | avg latency | 1 | 0.5760 | 0.6329 | *0.910* |
| Qwen3-0.6B | latency | avg latency | 2 | 0.5726 | 0.5712 | 1.003 |
| Qwen3-0.6B | latency | p99 latency | 1 | 0.6115 | 0.7114 | *0.859* |
| Qwen3-0.6B | latency | p99 latency | 2 | 0.6442 | 0.6755 | 0.954 |
| Qwen3-0.6B | throughput | tokens per second | 1 | 15675.3 | 16929.3 | **1.080** |
| Qwen3-0.6B | throughput | tokens per second | 2 | 15529.8 | 16753.7 | **1.079** |
| Qwen3.8-27B | latency | avg latency | 1 | 2.9517 | 2.9228 | 1.010 |
| Qwen3.8-27B | latency | avg latency | 2 | 2.9701 | 2.9359 | 1.012 |
| Qwen3.8-27B | latency | p99 latency | 1 | 3.0593 | 3.0486 | 1.003 |
| Qwen3.8-27B | latency | p99 latency | 2 | 3.1016 | 3.0620 | 1.013 |
| Qwen3.8-27B | throughput | tokens per second | 1 | 2131.3 | 2156.3 | 1.012 |
| Qwen3.8-27B | throughput | tokens per second | 2 | 2510.5 | 2565.6 | 1.022 |

### 在线 QPS inf 逐轮

| 模型 | 轮次 | 吞吐加速比 | TPOT 加速比 | TTFT 加速比 | 阈值内 |
|---|---:|---:|---:|---:|---|
| Qwen3.6-35B-A3B-W8A8 | 1 | 1.010 | 1.001 | **1.100** | 是 |
| Qwen3.6-35B-A3B-W8A8 | 2 | 0.999 | 1.004 | 0.960 | 是 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | 1 | 0.997 | 1.004 | 0.952 | 是 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | 2 | 0.984 | 1.003 | *0.860* | 否 |
| Qwen3.6-35B-A3B-W4A8-MXFP | 1 | 0.996 | 1.004 | 0.937 | 是 |
| Qwen3.6-35B-A3B-W4A8-MXFP | 2 | 1.004 | 1.001 | 1.032 | 是 |
| Qwen3.8-27B-W8A8 | 1 | 1.011 | 1.009 | 1.024 | 是 |
| Qwen3.8-27B-W8A8 | 2 | 0.998 | 0.987 | 1.045 | 是 |
| Qwen3.8-27B-W8A8-MXFP8 | 1 | 0.994 | 0.994 | 0.994 | 是 |
| Qwen3.8-27B-W8A8-MXFP8 | 2 | 1.011 | 1.029 | 0.972 | 是 |
| Qwen3.8-27B-W8A8-TP2 | 1 | 1.009 | 1.003 | 1.042 | 是 |
| Qwen3.8-27B-W8A8-TP2 | 2 | 1.002 | 1.003 | 0.995 | 是 |
| Qwen3-30B-A3B-W8A8 | 1 | **1.082** | **1.058** | **1.241** | 是 |
| Qwen3-30B-A3B-W8A8 | 2 | **1.144** | **1.055** | **1.786** | 是 |
| Qwen2.5-VL-7B-Instruct | 1 | 1.041 | 1.043 | 1.032 | 是 |
| Qwen2.5-VL-7B-Instruct | 2 | 1.043 | 1.049 | 1.021 | 是 |
| DeepSeek-V2-Lite | 1 | 1.003 | 1.003 | 1.006 | 是 |
| DeepSeek-V2-Lite | 2 | **1.061** | 1.026 | **1.246** | 是 |
| Qwen3-8B-W8A8 | 1 | 1.007 | 1.014 | 0.984 | 是 |
| Qwen3-8B-W8A8 | 2 | 1.021 | 1.015 | 1.043 | 是 |
| Qwen3.5-0.8B | 1 | **1.148** | 1.035 | **1.930** | 是 |
| Qwen3.5-0.8B | 2 | **1.061** | 0.991 | **1.581** | 是 |
| Qwen3-0.6B-W8A8 | 1 | 1.008 | 1.017 | 0.989 | 是 |
| Qwen3-0.6B-W8A8 | 2 | *0.887* | *0.860* | 1.031 | 否 |
| Qwen3-0.6B | 1 | **1.053** | 1.012 | **1.227** | 是 |
| Qwen3-0.6B | 2 | 1.046 | 1.014 | **1.200** | 是 |
| Qwen3.8-27B | 1 | 0.997 | 0.992 | 0.987 | 是 |
| Qwen3.8-27B | 2 | 1.009 | 1.010 | 1.011 | 是 |
| Qwen3.6-35B-A3B-TP2 | 1 | 1.009 | 1.010 | 1.003 | 是 |
| Qwen3.6-35B-A3B-TP2 | 2 | 1.017 | 1.012 | **1.052** | 是 |

### 在线各次启动的可用 KV cache

| 模型 | 在线各次启动的可用 KV cache（GiB，按 default 第 1 轮、第 2 轮、Inductor 第 1 轮、第 2 轮） |
|---|---|
| Qwen3.6-35B-A3B-W8A8 | default.repeat1 34.53；default.repeat2 34.53；inductor.repeat1 34.51；inductor.repeat2 34.53 |
| Qwen3.6-35B-A3B | default.repeat1 4.53 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | default.repeat1 34.55；default.repeat2 34.55；inductor.repeat1 34.53；inductor.repeat2 34.55 |
| Qwen3.6-35B-A3B-W4A8-MXFP | default.repeat1 50.51；default.repeat2 50.51；inductor.repeat1 50.49；inductor.repeat2 50.52 |
| Qwen3.8-27B-W8A8 | default.repeat1 42.03；default.repeat2 42.03；inductor.repeat1 42.00；inductor.repeat2 42.03 |
| Qwen3.8-27B-W8A8-MXFP8 | default.repeat1 35.92；default.repeat2 36.28；inductor.repeat1 35.78；inductor.repeat2 35.92 |
| Qwen3.8-27B-W8A8-TP2 | default.repeat1 56.64；default.repeat2 56.63；inductor.repeat1 56.61；inductor.repeat2 56.64 |
| Qwen3-30B-A3B-W8A8 | default.repeat1 43.31；default.repeat2 43.31；inductor.repeat1 43.28；inductor.repeat2 43.31 |
| Qwen2.5-VL-7B-Instruct | default.repeat1 52.18；default.repeat2 52.18；inductor.repeat1 52.15；inductor.repeat2 52.18 |
| DeepSeek-V2-Lite | default.repeat1 43.34；default.repeat2 43.34；inductor.repeat1 43.32；inductor.repeat2 43.34 |
| Qwen3-8B-W8A8 | default.repeat1 61.97；default.repeat2 61.97；inductor.repeat1 61.94；inductor.repeat2 61.97 |
| Qwen3.5-0.8B | default.repeat1 69.78；default.repeat2 69.78；inductor.repeat1 69.75；inductor.repeat2 69.77 |
| Qwen3-0.6B-W8A8 | default.repeat1 71.69；default.repeat2 71.69；inductor.repeat1 71.66；inductor.repeat2 71.69 |
| Qwen3-0.6B | default.repeat1 71.37；default.repeat2 71.37；inductor.repeat1 71.34；inductor.repeat2 71.37 |
| Qwen3.8-27B | default.repeat1 18.97；default.repeat2 18.97；inductor.repeat1 18.94；inductor.repeat2 18.96 |
| Qwen3.6-35B-A3B-TP2 | default.repeat1 37.87；default.repeat2 37.87；inductor.repeat1 37.85；inductor.repeat2 37.87 |

### 外来进程记录

| 阶段 | 模型 | 时间（UTC） | 记录到的卡:宿主机进程号 |
|---|---|---|---|
| 离线 | DeepSeek-V2-Lite | 12:31:33 | 2:4088664 |
| 离线 | DeepSeek-V2-Lite | 12:48:48 | 2:199482 |
| 离线 | DeepSeek-V2-Lite | 12:49:03 | 2:208323 2:199482 |
| 离线 | Qwen2.5-VL-7B-Instruct | 12:08:24 | 7:3728033 |
| 离线 | Qwen3-8B-W8A8 | 12:31:27 | 7:4088426 |
| 离线 | Qwen3.5-0.8B | 12:33:11 | 3:4121766 |
| 离线 | Qwen3.6-35B-A3B-W4A8-MXFP | 11:19:52 | 3:3049055 |
| 离线 | Qwen3.6-35B-A3B-W4A8-MXFP | 11:23:03 | 3:3109841 |
| 离线 | Qwen3.6-35B-A3B-W4A8-MXFP | 11:35:18 | 3:3274878 3:3033614 |
| 离线 | Qwen3.6-35B-A3B-W8A8-MXFP8 | 11:41:21 | 6:3357059 |
| 离线 | Qwen3.6-35B-A3B | 11:50:40 | 7:3471755 |
| 离线 | Qwen3.8-27B-W8A8-TP2 | 12:50:47 | 2:224064 |
| 离线 | Qwen3.8-27B-W8A8-TP2 | 12:51:02 | 2:230619 2:224064 |
| 离线 | Qwen3.8-27B-W8A8-TP2 | 12:53:41 | 2:224064 |
| 离线 | Qwen3.8-27B-W8A8-TP2 | 12:55:35 | 2:287795 |
| 离线 | Qwen3.8-27B-W8A8-TP2 | 13:00:26 | 2:300203 2:221707 3:221708 |
| 离线 | Qwen3.8-27B-W8A8-TP2 | 13:02:21 | 3:366774 |
| 离线 | Qwen3.8-27B-W8A8-TP2 | 13:02:43 | 3:371392 3:366774 |
| 离线 | Qwen3.8-27B-W8A8-TP2 | 13:04:09 | 3:366774 |
| 离线 | Qwen3.8-27B-W8A8-TP2 | 13:04:24 | 3:366774 3:401917 |
| 离线 | Qwen3.8-27B-W8A8-TP2 | 13:10:58 | 3:491152 |
| 离线 | Qwen3.8-27B-W8A8-TP2 | 13:12:42 | 3:530861 |
| 离线 | Qwen3.8-27B-W8A8-TP2 | 13:12:57 | 3:532633 3:530861 |
| 离线 | Qwen3.8-27B-W8A8-TP2 | 13:13:04 | 3:530861 |
| 离线 | Qwen3.8-27B-W8A8-TP2 | 13:13:15 | 3:221708 |
| 离线 | Qwen3.8-27B-W8A8-TP2 | 13:16:32 | 2:557175 3:557175 |
| 离线 | Qwen3.8-27B-W8A8-TP2 | 13:26:03 | 2:590695 2:593531 3:593532 |
| 离线 | Qwen3.8-27B-W8A8-TP2 | 13:29:46 | 2:615265 3:615266 |
| 离线 | Qwen3.8-27B-W8A8 | 12:05:56 | 3:3668946 3:3663608 |
| 离线 | Qwen3.8-27B | 12:46:49 | 6:104870 |
| 离线 | Qwen3.8-27B | 12:51:11 | 6:180299 |
| 在线 | Qwen2.5-VL-7B-Instruct | 14:01:34 | 1:885004 |
| 在线 | Qwen3-8B-W8A8 | 14:16:31 | 1:1127041 |
| 在线 | Qwen3.5-0.8B | 14:17:11 | 0:1200023 |
| 在线 | Qwen3.5-0.8B | 14:22:01 | 0:1128083 |
| 在线 | Qwen3.5-0.8B | 14:24:49 | 0:1319044 |
| 在线 | Qwen3.6-35B-A3B-W4A8-MXFP | 13:47:19 | 3:791607 |
| 在线 | Qwen3.6-35B-A3B-W4A8-MXFP | 13:47:43 | 3:827378 |
| 在线 | Qwen3.6-35B-A3B-W8A8-MXFP8 | 13:33:55 | 1:653619 |
| 在线 | Qwen3.6-35B-A3B-W8A8-MXFP8 | 13:38:29 | 1:653619 1:662019 |
| 在线 | Qwen3.6-35B-A3B-W8A8-MXFP8 | 13:39:11 | 1:709255 |
| 在线 | Qwen3.6-35B-A3B-W8A8-MXFP8 | 13:44:51 | 1:722185 1:709255 |
| 在线 | Qwen3.6-35B-A3B-W8A8-MXFP8 | 13:45:15 | 1:796518 |
| 在线 | Qwen3.6-35B-A3B-W8A8-MXFP8 | 13:49:01 | 1:845761 |
| 在线 | Qwen3.6-35B-A3B-W8A8 | 13:31:24 | 0:634472 |
| 在线 | Qwen3.6-35B-A3B-W8A8 | 13:36:28 | 0:679442 |
| 在线 | Qwen3.6-35B-A3B-W8A8 | 13:46:14 | 0:805862 |
| 在线 | Qwen3.8-27B-W8A8-MXFP8 | 13:56:23 | 0:857515 |
| 在线 | Qwen3.8-27B-W8A8-MXFP8 | 14:01:15 | 0:857515 |
| 在线 | Qwen3.8-27B-W8A8-MXFP8 | 14:01:22 | 0:999749 |
| 在线 | Qwen3.8-27B-W8A8-MXFP8 | 14:01:43 | 0:1007052 |
| 在线 | Qwen3.8-27B-W8A8-MXFP8 | 14:03:10 | 0:1027619 |
| 在线 | Qwen3.8-27B-W8A8-MXFP8 | 14:03:34 | 0:857515 |
| 在线 | Qwen3.8-27B-W8A8-MXFP8 | 14:03:49 | 0:1032431 |
| 在线 | Qwen3.8-27B-W8A8-MXFP8 | 14:04:54 | 0:1046622 0:1032431 |
| 在线 | Qwen3.8-27B-W8A8-MXFP8 | 14:05:01 | 0:1032431 |
| 在线 | Qwen3.8-27B-W8A8-MXFP8 | 14:07:59 | 0:857515 |
| 在线 | Qwen3.8-27B-W8A8-MXFP8 | 14:08:22 | 0:1087038 |
| 在线 | Qwen3.8-27B-W8A8-TP2 | 14:28:13 | 0:1346558 |
| 在线 | Qwen3.8-27B-W8A8-TP2 | 14:33:42 | 0:1411226 |
| 在线 | Qwen3.8-27B-W8A8-TP2 | 14:40:33 | 0:1343502 |
| 在线 | Qwen3.8-27B-W8A8-TP2 | 14:44:17 | 0:1491471 2:1491472 |
| 在线 | Qwen3.8-27B-W8A8-TP2 | 14:48:03 | 0:1514230 0:1520009 |
| 在线 | Qwen3.8-27B-W8A8 | 13:38:07 | 2:697601 |
| 在线 | Qwen3.8-27B-W8A8 | 13:50:59 | 2:864836 |
| 在线 | Qwen3.8-27B | 14:09:33 | 3:1092657 |
| 在线 | Qwen3.6-35B-A3B-TP2 | 14:52:47 | 1:1542555 3:1542556 |
| 在线 | Qwen3.6-35B-A3B-TP2 | 14:53:34 | 1:1571171 |
| 在线 | Qwen3.6-35B-A3B-TP2 | 14:59:09 | 1:1577760 3:1577761 |
| 在线 | Qwen3.6-35B-A3B-TP2 | 15:03:07 | 1:1628507 3:1628506 |
| 在线 | Qwen3.6-35B-A3B-TP2 | 15:06:52 | 1:1648595 3:1648596 |
