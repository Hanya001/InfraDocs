---
name: full_benchmark
description: 在 Ascend 容器里批量运行 vLLM Ascend 的 default 与 Inductor 对比，包括在线服务性能、离线引擎 latency/throughput、固定输入精度和 MMLU/GSM8K/GPQA 任务集准确率。含多模型动态选卡、统一报告、PR 前 3 token 校验，以及独立的 DeepSeek 专项工具。When to use: 用户要求性能批次、Inductor 对比、固定输入精度、任务集、full_benchmark、多卡并行跑模型，或提到 cap1024、DeepSeek 性能和 profiling 时。
---

# full_benchmark

本目录是长期测试脚本和统一调度入口。历史 `tests/benchmark/` 已合并到这里，不再单独维护。

## 目录

```text
scripts/
├── run_all.sh                  # 唯一调度入口
├── jobs.txt                    # 默认模型任务清单
├── common/                     # 公共配置、runtime、npu_run、status、stop
├── serving_performance/        # HTTP 在线服务性能
├── engine_performance/         # 离线引擎 latency、throughput
├── precision/                  # 固定输入 token/text/logprob 精度
├── task_accuracy/              # MMLU/GSM8K/GPQA 任务集
│   └── data/                   # fixed200、fixed1000_500
├── report/                     # 唯一的报告生成与结果校验实现
├── tools/                      # torch_npu 重建等维护工具
└── deepseek/                   # DeepSeek 专项脚本
```

各参数取什么值、和 vllm-ascend 官方基准哪里一致、哪里不同以及原因，见 [参数设置说明.md](参数设置说明.md)。

## 统一调用

在容器内执行：

```bash
cd full_benchmark.skill
PHASE=serving_performance bash scripts/run_all.sh
PHASE=engine_performance bash scripts/run_all.sh
PHASE=precision bash scripts/run_all.sh
PHASE=task_accuracy bash scripts/run_all.sh
```

旧名称 `performance`、`offline_performance`、`correctness`、`accuracy` 仍作为别名接受。`JOBS_FILE` 可指向另一份任务清单，默认读取 `scripts/jobs.txt`，每行格式为 `名字|权重路径|tp|额外参数`。

公共环境变量：

- `BATCH`：结果批次目录，每个模型自己的结果根目录必须尚未存在。
- `ROUNDS`：性能测试轮数，默认 2；`PRECISION_REPEATS` 控制精度生成次数，旧 `CORRECTNESS_REPEATS` 可继续使用。
- `MAX_CARDS`、`CARD_ORDER`、`DEVICE_SETTLE`、`DEVICE_WAIT`：控制可用卡和等待方式。
- `LAUNCH_STAGGER`：调度器放行两个任务之间的间隔秒数，默认 20。`npu_run.sh` 靠 `npu-smi` 进程表判断一张卡是否空闲，占位进程从启动到出现在进程表里要十几秒（起占位进程、等 1 秒、再调 `npu-smi` 确认，每次 3～4 秒）；任务紧挨着放行时，几个 `npu_run` 会同时看到同一张空闲卡、抢同一张卡，互相把对方当成外来进程后释放重来。间隔让前一个任务的占位先被看到，后面的任务自然挑下一张。`npu_run.sh` 静置复核失败后等 20 秒再重新选卡。多个 `run_all` 并行时，`npu_run.sh` 用每张卡一把文件锁（`/tmp/npu_run_locks/card-<卡号>.lock`，锁目录可用 `NPU_RUN_LOCK_DIR` 改）：扫到空闲卡后非阻塞地锁这张卡，锁住才启动占位并在持锁期间做静置复核，别的 `npu_run` 想选同一张卡会立刻失败、转去下一张。锁在卡这一级，锁不同卡的任务可以并行；等卡本身不持锁。
- `CAPTURE`：在线性能的图捕获上限，默认 1024，default 和 Inductor 两条路径都生效，展开成 1、2、4、8、16、24、32，再按 2 的幂到 1024，共 12 个尺寸。启动时写 `CAPTURE=`（空）则不设置，由 vllm-ascend 取并发上限和 512 中较小的那个作上限（`vllm_ascend/platform.py` 的 `_get_reduced_cg_cap`）：并发 256 时捕获 35 个尺寸（到 256）。离线性能不设置图捕获尺寸。
- `--max-num-seqs`：不传时 vLLM 按显存分档取默认值（`vllm/engine/arg_utils.py` 的 `get_batch_defaults`），A5 的 Ascend950DT 上是 1024；Qwen3.8-27B 在 1024 下起不来（Mamba 缓存块数不够，报 `max_num_seqs (1024) exceeds available Mamba cache blocks`）。测试条目最多 200 条请求同时发给服务，256 已经够用，更大的值没有区别，所以在线性能、离线性能和任务集三个阶段对所有模型统一传 256；精度阶段传 32，prompt 很少，启动更快。jobs 第四列可按模型覆盖。
- `SCRIPTS`：脚本根目录，默认从当前 skill 推导，不再依赖单独的 benchmark 副本。
- `V`、`WS`、`SHAREGPT`：运行根目录、Inductor 工作区和 ShareGPT 文件。

任务集还需要：

```bash
AISBENCH_HOME=<AISBench目录>
MMLU=<MMLU目录>
GSM8K=<GSM8K目录>
TASKS=mmlu,gsm8k
TASK_NUM_PROMPTS=200
FIXED_DATA_ROOT=scripts/task_accuracy/data/fixed200
PHASE=task_accuracy bash scripts/run_all.sh
```

`fixed200` 为 MMLU/GSM8K 各 200 题；`fixed1000_500` 为 MMLU 1000 题、GSM8K 500 题。GPQA 需要另外提供 `--gpqa-dataset`，完整 Diamond 集为 198 题。

## 四类测试

| PHASE | 测试内容 | 默认负载与判定 |
|---|---|---|
| `serving_performance` | default 与 Inductor 的 HTTP 在线服务性能 | ShareGPT QPS 4/16/inf，各 200 条、预热 10 条、输出 256；随机 8192/1024，32 条、预热 8 条、并发 8。比较输出吞吐、TPOT、TTFT |
| `engine_performance` | default 与 Inductor 的离线引擎性能 | latency 输入 32、输出 128、batch 8、预热 5 次、测量 15 次；throughput 使用 ShareGPT 200 条、0 条额外预热 |
| `precision` | eager 与 Inductor 的固定输入精度 | 4 条短 prompt 加 4 条长 prompt；比较 token、文本、PR 前 3 token 和原有全序列 logprob 规则；Embedding 走同一入口的 `--embedding` |
| `task_accuracy` | eager 与 Inductor 的任务集准确率 | 默认 MMLU、GSM8K 各 200 题，比较分数和逐样本变化；AISBench 检出的回复异常默认记录条数后继续，传 `--no-allow-response-anomalies` 则遇到任何回复异常就让任务失败；支持 GPQA Diamond |

精度检查同时保留两套要求：

1. **PR 前 3 token**：位置 0 的 token 必须相同，logprob 绝对差不超过 0.0689；位置 1、2 按 decode 规则检查，误差不超过 0.1378，token 不同时 eager token 必须出现在 Inductor Top-20 中。
2. **原全序列规则**：继续检查完整 token 序列、文本和全序列 logprob，不用 PR 前 3 token 结果替代。

数值差异只表示精度未通过，不会被当成结果文件损坏。缺字段、请求不完整或计数矛盾才属于完整性错误。

任务集的回复异常记录在该路径 `accuracy_results.json` 的 `response_anomalies` 字段，比较时按类别汇总进 `compare.json` 的 `reference_anomalies` / `candidate_anomalies`，校验器给出警告，批次报告的任务集表里列出条数。

## Inductor 路径核查（日志）

每次 Inductor 运行结束时，`runtime.py evidence` 从日志判断这次运行是否真的走了 Inductor，还是回退到了 eager 或默认编译器。结论写在证据文件的 `log_path_verdict`（`inductor`、`other_path`、`unconfirmed`），各项计数写在 `log_path_check`。

记为“走 Inductor”要同时满足：启动行的 backend 为 inductor 且不是 eager 模式；vllm-ascend 打印了 `Inductor compile-backend track active`；日志里有编译或加载已编译图的记录；默认编译器的标记（`AscendCompiler`、`npugraph_ex`、`torchair` 等）、Inductor 路径失效的警告、重编译上限和缓存加载失败的警告都是 0 行。

校验器把 `other_path` 和 `unconfirmed` 记为错误，旧证据文件没有这项记录时给出警告。批次报告开头有一张“Inductor 路径核查”表，列出每个 Inductor 运行的结论和各项计数。每个 Inductor 运行都必须有传给证据收集的日志；精度阶段单卡运行时由 runner 保存 `inductor.generation.log`。

## 结果与统一报告

每个模型的 runner 都生成自己的 Summary 和原始 JSON。单模型报告由同一个 `scripts/report/report.py` 生成，不再有第二套报告实现。

并发上限和图捕获设置记在两类文件里：每个阶段的 `environment.json` 的 `settings` 是 runner 传下去的值（`max_num_seqs`，在线阶段另有 `capture_size`）；在线的 `server.json` 和精度的 `run_config.json` 的 `actual_compilation_config` 是引擎实际生效的图捕获上限和尺寸列表，`server.json` 另有 `max_num_seqs` 字段。

批次报告：

```bash
python scripts/report/report.py \
  --batch "$BATCH" --rounds "$ROUNDS" \
  --out "$BATCH/SUMMARY.md" --json "$BATCH/summary.json"

# 与上一批比较
python scripts/report/report.py \
  --batch "$BATCH" --rounds "$ROUNDS" \
  --previous <上一批summary.json> --out "$BATCH/COMPARE.md"
```

结果校验：

```bash
python scripts/report/validate_results.py \
  --batch "$BATCH" --jobs "$JOBS_FILE" --rounds "$ROUNDS" \
  --json "$BATCH/validation.json"
```

也可显式指定 `--phase serving_performance|engine_performance|precision|task_accuracy`。校验器同时兼容旧阶段状态文件。`validate_results.py` 只检查产物完整性、缓存、Inductor 证据（含日志路径核查）和计数一致性，不负责生成报告。

结果仍放在 `server-results/benchmark/<日期_主题>/`，不带大体积缓存；临时调度脚本放 `server-scripts/benchmark-runs/<日期_主题>/`。历史结果和其中的绝对路径不改。

## 运行要求

- 脚本在 A5 容器内运行，先加载工作区 `env.sh`，使用真实模型权重；只有明确需要复刻官方快速 benchmark 时才传 `load-format=dummy`。
- 开跑前用 `npu-smi info` 和 `runtime.py check-devices` 检查设备。调度器用 `npu_run.sh` 包住整个 runner，负责选卡、占位、静置复核和释放。不要在计划阶段写死卡号，不抢占或终止其他用户进程。
- TP 按权重容量决定；任务所需卡数必须能一次获得。并发任务合计不超过 `MAX_CARDS`。
- 安装的 `torch_npu/_inductor` 必须与源码树一致；有实际内容差异时先说明，不自动重建。
- 每个任务使用自己的缓存目录，服务器上的脚本副本逐文件核对哈希。修改调度器后先 `DRY_RUN=10` 空跑。
- 后台任务直接运行并通过 `tee` 双写日志，不脱离会话，不在管道末端接 tail/head。
- 单个在线负载请求失败时由 `--load-retries` 在同一服务上重试；整个模型失败时先看日志，不自动重跑整个模型。
- 结束时确认使用过的 NPU 显存回落、无本任务残留进程，`/dev/shm` 恢复原大小。

## DeepSeek 专项

DeepSeek 文件集中在 `scripts/deepseek/`。这个阶段默认不跑；`PHASE=serving_performance` 时传 `DEEPSEEK=1` 才会在在线性能阶段结束后接上，其他三个阶段不会触发。

- 默认四卡 DP4/TP1/EP4，capture 32、`FULL_DECODE_ONLY`、`max-num-seqs 16`、`max-num-batched-tokens 2048`。capture 1024 在四卡上放不下。
- `deepseek.sh` 需要 Engram 的 `/dev/shm=512G`；Inductor 路径需要脚本中记录的 torch 补丁。已有环境中 DP8/EP8 未验证通过。
- `deepseek_profile.sh` 是独立工具，不进普通批次。产物需要 `msprof --export` 后再由 `analyze_profile.py` 聚合。

## 常见问题

- Windows 同步前检查 Shell/Python/JSON 文件为 LF；仓库属性已固定这些文本文件的换行。
- 容器 bash 5.1 在 `set -u` 下，关联数组必须显式初始化为 `declare -A X=()`。
- 工作区 `env.sh` 会覆盖缓存环境变量，`runtime.py` 会重新设置每个任务的独立路径。
- `pgrep -f` 可能匹配外层包装命令，停止任务时按脚本名识别进程树。
- Windows 的 `tar` 把 `D:` 当远程主机，本地解包使用 `--force-local`。
- `/start_profile` 只在服务带 `--profiler-config` 启动时注册。
