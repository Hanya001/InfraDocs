---
name: full_benchmark
description: 在 Ascend 容器里用 tests/benchmark 脚本批量跑 vLLM Ascend 的 default 与 Inductor 性能对比（在线服务、离线 latency/throughput、多模型并行、运行时动态选卡、DeepSeek 阶段与逐 token 正确性、独立的 DeepSeek kernel 级 profiling、汇总报告），含开跑前重建 torch_npu 和核对缓存隔离。When to use: 用户要求跑一批模型的性能测试、Inductor 对比、离线 latency/throughput、捕获 1024 批次、cap1024、全量 benchmark、DeepSeek 性能或正确性验证、DeepSeek 慢在哪的 profiling，或提到 full_benchmark、性能批次、多卡并行跑模型时。
---

# full_benchmark：vLLM Ascend Inductor 性能批次

benchmark 本体脚本以 `doc/InfraDocs/TorchNPU_Inductor/tests/benchmark/` 为准（InfraDocs `feat/benchmark-capture-size-controls`，提交 `fe6461e` 及之后）。本目录 `scripts/` 只放批次调度和报告表格脚本，不要照搬到别的场景，按下面的步骤裁剪。

## 环境适配

- 不假定 NPU 数量、单卡容量、可见卡号或空闲状态。开跑前用 `npu-smi info` 确认实际可见设备，再用 `runtime.py check-devices` 检查真正可用的显存；两者不一致时以运行时检查为准。
- `CARD_ORDER` 只包含本批允许使用的卡，按偏好排序，由调度器作为候选列表传给 `npu_run.sh`；`MAX_CARDS` 不能超过其中可同时使用的卡数。共享机器上不抢占、不终止其他用户的进程。TP2 任务必须一次拿到两张空闲卡，传给服务的卡号保持升序。
- 设备等待、占位和运行期外来进程检测由 `tests/benchmark/npu_run.sh` 统一负责；调度器只分配不同卡号，不再自己加锁或轮询。
- 大模型的 TP 由权重和单卡可用容量决定，不按固定机型或固定 TP 写死；找不到能容纳权重的配置时，先记录容量不足，不启动注定失败的任务。
- 报告和状态输出都从实际设备读取容量与用量，不硬编码单卡总显存。环境快照保留实际卡数、设备 ID、软件版本和缓存路径。

## 调用时先确认

用户没说明的才问，括号内是默认值；用户说了就以用户为准：

1. 跑哪些模型？（`scripts/jobs.txt` 里未注释的行：14 个 TP1 模型 + Qwen3.8-27B-W8A8 的 TP2；GLM 不跑；Qwen3.5-35B-A3B-w8a8-mtp 默认不跑，要跑就用 TP1）
2. 每个模型几轮？（2）3 轮约多 50% 时间。
3. 同时最多用几张卡？（4；占满全部可用卡需要用户明确同意）
4. 图捕获上限？（默认不显式设置，跟随官方默认；当前普通模型为 128。需要扩大捕获窗口时再设 `CAPTURE`，例如 1024）
5. 其他模型结束后要不要跑 DeepSeek-V4.1-Flash-1017？（跑；1 轮；**默认四卡** DP4/TP1/EP4 + capture 32 + `FULL_DECODE_ONLY`；只有整机可用卡全部空闲且用户同意时才尝试 DP8/EP8；要不要顺带跑逐 token 正确性？默认不跑）
6. 有没有截止时间？（无；有则在会话内设一次性停止任务）
7. 批次名？（`perf_<日期>_<序号>`）
8. 用户的 Inductor 源码有新提交时，装的是不是当前 HEAD？不是就先问是否重建安装（见 `scripts/rebuild_torch_npu.sh`）。

## 固定规则

**选卡**

- 不在计划阶段指定卡号，调度器也不选卡；它只按 `MAX_CARDS` 限制并发。调度器用 `npu_run.sh` 包住整个 runner，把 `CARD_ORDER` 作为候选列表交给 npu_run；npu_run 挑出真正空闲的卡，挂占位、静置复核，再把 `{devices}` 传给 runner。别的租户占着某张卡时会等，不会抢。
- 并发任务合计不超过卡预算；TP2 要同时拿到 2 张卡；传给 vLLM 的卡列表升序。不抢占别人的卡，没空闲就等。

**开跑前核对**

- 安装的 torch_npu 必须等于源码 HEAD：`diff -rq site-packages/torch_npu/_inductor <源码树>/torch_npu/_inductor` 出现 `differ` 就重建安装（先构建成功，再卸旧装新，不 checkout 到别的提交）。
- 每个任务用结果目录下自己的空缓存；开跑后抽查运行中服务的 `/proc/<pid>/environ`，`VLLM_CACHE_ROOT`、`TORCHINDUCTOR_CACHE_DIR`、`TRITON_CACHE_DIR` 都要在该任务的 `perf/cache/<track>/` 或 `acc/cache/<track>/` 下。
- 服务器上的脚本副本逐文件比 md5；模型路径、ShareGPT 数据集、磁盘空间先确认。
- 调度器改过就先空跑：`BATCH=<临时目录> PHASE=performance DRY_RUN=10 bash ./run_all.sh`，再用 `PHASE=correctness` 空跑；看并发预算、阶段状态命名、无残留 `running/` 记录。

**运行方式**

- 调度器由一个可跟踪的后台任务直接执行：`bash ./run_all.sh 2>&1 | tee -a "$BATCH/logs/master.log"`（先 `mkdir -p "$BATCH/logs"`）。每个任务的输出经 `tee` 同时写 `logs/<phase>_<名字>.log` 和调度器的标准输出（带任务名前缀），所以任务输出里实时能看到全部日志，`master.log` 是完整副本。不用脱离会话的进程。
- `PHASE=performance|offline_performance|correctness` 选择阶段，默认 performance。离线阶段调用 `run_offline_performance.sh`，每个模型依次执行 default/Inductor 的 latency 和 throughput，结果在 `<模型>/offline/offline_performance/`；正确性阶段调用 `run_correctness.sh`。状态和日志使用对应阶段名前缀，三个阶段可以共用同一个 `BATCH`。`JOBS_FILE` 可指定另一份任务清单，用于只跑新增模型、补跑或分批重试；`ROUNDS` 控制性能和离线测试轮数，`CORRECTNESS_REPEATS` 控制正确性重复次数。
- 正确性和离线阶段结束后不调用 DeepSeek；在线性能阶段仍按 `DEEPSEEK` 决定是否接 DeepSeek。
- 离线每轮顺序为 default latency → default throughput → Inductor latency → Inductor throughput。latency 使用输入 32、输出 128、batch 8、预热 5 次、测量 15 次；throughput 使用 ShareGPT 200 条、0 条额外预热。离线阶段不传在线 QPS 或 capture 参数，结果由 runner 自动生成 `SUMMARY.md`。
- 每 10 分钟一次监控回调（会话内定时任务，`3-59/10 * * * *` 避开整点）：`status.sh` 看已完成任务与 rc、在跑任务与卡、最近 30 分钟新文件数、每卡 HBM，再看后台任务的最新输出。正常时一两句话汇报；`rc≠0` 看该任务日志尾部说明，在跑但 30 分钟没有新文件视为疑似卡死，长时间等不到空卡要说明卡被谁占着；只说明，不自行 kill 或重跑。结束后汇总、拉回结果、出报告，删定时任务。
- 要停就 `stop.sh`（按进程树直接 SIGKILL，几秒完成）。
- 结束时确认本任务使用过的卡 HBM 回基线、无残留进程、`/dev/shm` 恢复为进场时的大小。

**DeepSeek 阶段**

- 默认四卡：DP4/TP1/EP4、`--capture-size 32`、`--cudagraph-mode FULL_DECODE_ONLY`、`max-model-len 40960`、`max-num-seqs 16`、`max-num-batched-tokens 2048`、`gpu-memory-utilization 0.95`、`HCCL_BUFFSIZE=1600`、`VLLM_USE_BREAKABLE_CUDAGRAPH=0`。只有整机可用卡全部空闲且用户同意时才尝试 DP8/EP8，该路径在已有环境中从未跑通过，按未验证对待。
- **capture 1024 在四卡上放不下**：放大窗口后权重装不进单卡（会 OOM）。capture 32 只捕获 decode 图（真实 decode 批量 ≤ `max-num-seqs`），功能上不缺东西，但不能和其他模型 capture 1024 的数字横比。
- **必须 decode-only**：预设的 `FULL_AND_PIECEWISE` 会在 warmup 的 piecewise 捕获里崩（`RuntimeError: No device metadata submission is in flight`）。
- **Inductor track 需要两处 torch 补丁**（`scripts/patch_dsv41_inductor.py`，见下面脚本表）。补丁缺失时 `deepseek.sh` 只跑 default track 并在日志里给出提示；不要为了编译去改别的代码。
- `/dev/shm` 要扩到 512G（Engram 主机表），结束后只在 `used==0` 时缩回原大小，否则记录残留用量。

**失败处理**

- 单个负载请求失败或不完整：`run_performance.sh --load-retries`（默认 2）在同一服务上自动重跑，失败结果保留为 `<名字>.failed_attempt<k>.json`，不用管。
- 整个任务失败（服务起不来等）：看 `logs/<phase>_<名字>.log` 尾部，向用户说明现象并问是否用 `--cache-root` 复用缓存重跑；不要自动重跑整个模型。

**结果与报告**

- `tests/` 只放最终报告（`<日期>_<主题>_SUMMARY.md`），不放中间文件，不改用户的其他报告。
- 脚本放 `server-scripts/benchmark-runs/<日期_主题>/`，原始结果放 `server-results/benchmark/<日期_主题>/`（不含 cache，附脚本快照）。
- 报告结构：执行摘要、环境与缓存、方法、性能总览、编译缓存复用、与上一批对比（如有）、DeepSeek 章节（如跑）、完整性检查、文件位置、模型详细。总览表 >1.05 加粗、<0.95 斜体。对比不同轮数或不同 torch_npu 版本的批次，只写方向一致的结论。
- 语言按工作区 AGENTS.md：避免“对拍、口径、xx轨、钉xx、收口”。

## 脚本

| 文件 | 作用 | 说明 |
|---|---|---|
| `scripts/jobs.txt` | 任务清单，每行 `名字\|权重路径\|tp\|额外参数` | 跑哪些模型在这里改；`#` 开头的行忽略 |
| `scripts/common.sh` | 路径和开关 | 全部可用环境变量覆盖：`V`、`BATCH`、`SCRIPTS`、`ROUNDS`（2）、`MAX_CARDS`（4）、`DEVICE_SETTLE`（15）、`DEVICE_WAIT`（1800）、`CAPTURE`（默认不设置，使用官方默认捕获尺寸；需要专项实验时可设为 1024）、`CARD_ORDER`（可用卡偏好顺序）、`CORRECTNESS_REPEATS`（1）、`DEEPSEEK`（1） |
| `scripts/run_all.sh` | 分阶段主调度器：读 `JOBS_FILE`、按 `MAX_CARDS` 限制并发、记录状态和日志；每个任务用 `npu_run.sh` 包住 runner，选卡、等待和占位由 npu_run 负责；支持 performance、offline_performance、correctness，只有 performance 结束后按 `DEEPSEEK` 接 DeepSeek | `PHASE=offline_performance BATCH=... MAX_CARDS=1 ROUNDS=1 bash ./run_all.sh 2>&1 \| tee -a "$BATCH/logs/master.log"` |
| `scripts/deepseek.sh` | DeepSeek 阶段：动态选卡（默认 4 张）、`/dev/shm` 扩到 512G 并恢复、DP4/EP4 + capture 32 + decode-only 跑 1 轮，可选接正确性 | 可调 `DS_CARDS`(4) `DS_CTX`(40960) `DS_CAPTURE`(32) `DS_SEQS`(16) `DS_BATCHED`(2048) `DS_QPS`(4,16,inf) `DS_CORRECTNESS`(0) |
| `scripts/deepseek_correctness.sh` | 逐 token 正确性：eager 参照 vs inductor 候选 | 需要 benchmark 副本支持 `--vllm-arg/--correctness-arg/--cudagraph-mode/--max-num-seqs`；用 `--ignore-eos` 强制 1024 token |
| `scripts/patch_dsv41_inductor.py` | 给 torch 打两处 DeepSeek 必需的补丁，`--check/--apply/--revert` | 不打补丁 Inductor track 在 warmup 必崩；只影响编译路径，default track 不受影响 |
| `scripts/deepseek_profile.sh` | **单独工具，不在批次里**：两条 track 各起一次服务，`/start_profile` 采固定 decode 窗口，`msprof --export` 后用 `analyze_profile.py` 按 kernel 聚合 | `DS_DEVICES` 不设就自己扫 4 张空闲卡；辅助脚本 `profile_driver.py`、`analyze_profile.py` 只在它内部用 |
| `scripts/status.sh` | 进度：已完成任务、在跑任务与 tp（`running/`）、主日志尾、三种阶段的运行日志、最近 30 分钟新文件数、NPU 实际用量 | 同时兼容 `performance_`、`offline_performance_`、`correctness_` 和旧的 `perf_` 日志；卡片总容量从设备输出读取，不写死 |
| `scripts/stop.sh` | 停批次：按脚本名匹配 `run_all.sh`/`run_performance.sh`/`run_offline_performance.sh`/`run_correctness.sh`/`npu_run.sh`/`deepseek.sh`（不看路径、不匹配自身），SIGKILL 整棵进程树，清 `running/` 记录，恢复 `/dev/shm`，几秒完成 | 会停容器里所有这样的批次 |
| `scripts/summarize.py` | compare JSON → Markdown + `summary.json` | `--entry NAME=PERF_DIR --rounds N`，有重试结果就用重试目录 |
| `scripts/make_report_tables.py` | 从 `summary.json` 生成总览、编译复用、与上一批对比、详细表 | 第二个参数是上一批 `summary.json`；本批路径在 `--batch` 下按 `<模型>/perf/performance` 找日志 |
| `scripts/validate_results.py` | 收尾校验：状态与任务清单、在线/离线 compare、Inductor 证据、缓存路径/状态、请求完整性；同时校验正确性 compare 和证据 | `--phase performance\|offline_performance\|correctness --batch BATCH --jobs jobs.txt --rounds N`；PASS/PARTIAL/FAIL 分别返回 0/1/2，任务失败与结果不完整分开报告 |
| `scripts/rebuild_torch_npu.sh` | 从当前检出重建并安装 torch_npu | `TORCH_NPU_ARCH`、`--torch` 版本按环境改 |

## 运行手册

1. 确认容器、工作区、`env.sh`；用 `npu-smi info` 和 `runtime.py check-devices` 确认实际可用设备，设置本批的 `CARD_ORDER`；核对模型路径、数据集、磁盘。
2. 本地改 `tests/benchmark/`（如有）并提交 InfraDocs，`scp` 到服务器新目录，逐文件比 md5（Windows 的 `md5sum` 输出带 `*`，比对时去掉）。
3. 核对 torch_npu 版本（见固定规则），需要就重建，之后 `diff` 为 0、`te_smoke.py` 通过再继续。
4. 改 `jobs.txt`，`scp` 本目录 `scripts/` 到服务器 `scripts/<主题>/`，比 md5，空跑验证：`BATCH=<临时目录> PHASE=performance DRY_RUN=10 bash ./run_all.sh`，再按本次需要以 `PHASE=offline_performance` 或 `PHASE=correctness` 空跑。
5. 要跑 DeepSeek 且有 Inductor track：先在容器里执行 `python scripts/patch_dsv41_inductor.py --apply` 并 `--check` 通过；不打补丁时 `deepseek.sh` 会自动只跑 default track。
6. 启动一个阶段：把 `PHASE`、`BATCH`、`JOBS_FILE`、`ROUNDS`、`MAX_CARDS`、`CAPTURE`、`DEEPSEEK`、`SCRIPTS` 作为环境变量，执行 `mkdir -p "$BATCH/logs" && PHASE=performance bash ./run_all.sh 2>&1 | tee -a "$BATCH/logs/master.log"`。只跑新增或补跑模型时把 `JOBS_FILE` 指向另一份清单；离线阶段用 `PHASE=offline_performance`，正确性阶段用 `PHASE=correctness`，这两种阶段都不会触发 DeepSeek。
7. 启动后 1–2 分钟核对 `JOB_LAUNCH` 的卡号、运行中服务的缓存环境变量、`environment.json` 里的 torch-npu 版本。
8. 开每 10 分钟一次的监控回调（见固定规则）；有截止时间就在会话内设一次性停止任务，到点执行 `stop.sh`。
9. 每个阶段结束（输出末尾是 `MASTER_END`）后先跑 `validate_results.py`。性能阶段需要 `--rounds`；只有显式设置过 `CAPTURE` 时才传对应的 `--capture`。正确性分散在多个批次时，用可重复的 `--acc NAME=DIR` 合并。PASS=0、PARTIAL=1、FAIL=2；PARTIAL 表示有任务失败但成功条目的产物完整，FAIL 必须先处理，不能进入报告。
10. 在线性能校验通过后执行 `summarize.py` → `make_report_tables.py` → 写报告；离线阶段直接使用每个模型 `offline/offline_performance/SUMMARY.md` 中的延迟、吞吐和加速比表。`tar --exclude='*/cache'` 拉回本地；删监控定时任务；确认服务器现场干净。
11. 报告发布前再确认：校验器无 ERROR、失败任务逐项列明、阈值外单元有解释、运行卡已释放。要回答"慢在哪"时，另跑 `deepseek_profile.sh`（独立工具，见下一节），结果不进批次报告的性能表。

### 收尾校验命令

```bash
python scripts/validate_results.py \
  --batch "$BATCH" --jobs "$JOBS_FILE" --rounds "$ROUNDS" \
  --json "$BATCH/validation.json"

# 离线 latency/throughput
python scripts/validate_results.py \
  --phase offline_performance --batch "$BATCH" --jobs "$JOBS_FILE" \
  --rounds "$ROUNDS" --json "$BATCH/offline_validation.json"

# 正确性结果在别的批次目录时，按模型补充；可重复
python scripts/validate_results.py \
  --batch "$BATCH" --jobs "$JOBS_FILE" --rounds "$ROUNDS" \
  --acc Qwen3-8B-W8A8=/path/to/acc/correctness
```

同一 `BATCH` 下已有 `correctness/` 结果时会自动发现，不需要额外传 `--acc`。校验器的 ERROR 只表示成功任务的数据不完整或配置矛盾；`TASK_FAILED` 是已记录的任务失败；`OUTSIDE_THRESHOLD` 只是性能阈值外的单元。

## 单独工具：DeepSeek profiling

不进批次，独立运行，用于回答"慢在哪个算子、是不是通信慢"：

```bash
bash scripts/deepseek_profile.sh                 # 自己扫 4 张空闲卡
DS_DEVICES=2,3,6,7 DS_OUT=/path/out bash scripts/deepseek_profile.sh
```

流程：两条 track 各起一次服务（带 `--profiler-config`）→ 采固定负载（16 请求 × 32 token、并发 8）→ `msprof --export` 把 Ascend 原生 trace 转成 SQLite → `analyze_profile.py` 按 kernel 聚合，输出在 `$DS_OUT/analysis.txt`。

读法：只看**每次调用的 kernel 时长与构成**，不看墙钟。profiler 会拖慢 host，各 DP rank 互相等待，等待类状态（`NOTIFY_WAIT_SQE` 等）会占掉大部分窗口。

## 已知情况

- 第 1 轮 Inductor 冷编译引擎初始化 61–207 秒，第 2 轮热加载 11–38 秒，日志含 `Directly load the compiled graph` 即复用成功。
- 批次耗时随模型大小、上下文长度、轮数、卡数和排队情况变化，应先用单个模型计时再估算，不能把多个模型当成可无限并行。
- ShareGPT 负载偶发 1/200 请求断连（`Connection reset by peer`），与代码无关，由 `--load-retries` 处理。
- DeepSeek-V4.1-Flash-1017 四卡（DP4/EP4、capture 32、decode-only）已能跑通两条 track；DP8/EP8 在已有低版本 CANN 记录中卡在 `MoeDistributeDispatchV3` tiling，较新版本尚未验证，启动前按未验证路径对待。
- DeepSeek 的 Inductor track 依赖 `scripts/patch_dsv41_inductor.py` 的两处 torch 修改，否则 warmup 阶段必崩。补丁是对容器内 torch 源码的临时修改，重建容器或重装 torch 后要重新 `--apply`。

## 坑

- 容器 bash 5.1 在 `set -u` 下，`declare -A X` 不赋值会把 X 当未定义，要写 `declare -A X=()`。
- `docker exec` 给 `bash -s` 喂脚本要加 `-i`。
- `npu-smi info` 的输出格式随终端宽度变化，HBM 用 `grep -oE '[0-9]+ +/ +[0-9]+'` 取已用量和总容量，不写死总容量，也不按字段号读取。
- 容器时钟是 UTC、没有 zoneinfo，日志比北京时间慢 8 小时。
- 工具写文件落盘有延迟：同步前确认本地 md5 变了再 `scp`，同步后比两端 md5；heredoc 里的反斜杠序列会被改写，脚本内容尽量不含反斜杠。
- Windows 的 `tar` 把 `D:` 当远程主机，用 `/d/...` 路径并加 `--force-local`。
- 仓库开了 `core.autocrlf`，切分支后工作区里的脚本会变成 CRLF，传到服务器就是 `set: pipefail: invalid option name`、`common.sh: No such file` 这类报错。目录里的 `.gitattributes` 已把 `.sh/.py/.txt/.md` 固定为 LF；同步前用 Python 按二进制检查没有 `\r`（Git Bash 的 grep/sed 对 CR 不可靠），再 scp。
- `pgrep -f` 会匹配到外层 `bash -c` 包装进程，统计时按脚本名精确匹配。
- 工作区 `env.sh` 无条件 export 三个缓存变量，`runtime.py` 已兜底；最好把 `env.sh` 第 113–115 行改成 `${VAR:-}` 形式。
- `/start_profile` 只有在服务启动时传了 `--profiler-config`（`profiler=torch`）才会注册（`vllm/entrypoints/serve/profile/api_router.py:60`），否则返回 404。
- profiling 产物是 Ascend 原生 `*_ascend_pt` 目录，不是 chrome trace；要先 `msprof --export=on --output=<含 PROF_* 的目录>` 导出成 SQLite，且库里的 `name`/`opName` 是 `STRING_IDS` 的 id，查询时要 join。
- `run_correctness.sh` 需要带 `--vllm-arg/--correctness-arg/--cudagraph-mode/--max-num-seqs` 的版本（本仓库已加）；旧副本会拒绝这些参数。
