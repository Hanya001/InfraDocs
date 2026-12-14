# DeepSeek-V4.1-Flash-1017 四卡运行记录

> 记录时间：2026-11-28 起（容器内为 UTC），性能与正确性批次目录按本地日期命名为 `20261129`
> 容器：`inductor_cann930b1_z00896543_20261128_1110`（CANN 9.3.0-beta.1、torch_npu 2.13.0.post1、vLLM 0.33.0、vllm-ascend `0e82ba34`）
> 卡：宿主机 `a5-25`，8 张 950DT，本次固定占用 **2/3/6/7** 这四张（0/1/4/5 长期有其他用户的 `VLLMWorker_DP`）
> 本文只记录 DeepSeek 这一路；小模型（Qwen3 / GLM 等）的结果见 `20261128_perf_cap1024_SUMMARY.md`

---

## 1. 为什么是四卡

八卡全空的窗口很难等，调试期几乎排不上。四卡版本能把整条链路（权重加载 → Engram → MoE 分发 → 图捕获 → 编译）跑起来，所以先用四卡把问题清干净，而不是在八卡窗口里反复试错。

四卡下模型按官方 950DT 示例的口径启动：

| 项 | 取值 |
|---|---|
| 并行 | DP 4 / TP 1 / EP 4 |
| 量化 | `--quantization deepseek_v4_fp8` |
| 图捕获 | `FULL_DECODE_ONLY`，捕获阶梯 `1,2,4,8,16,24,32` |
| 上下文 | `max-model-len 40960` |
| 并发 | `max-num-seqs 16`、`max-num-batched-tokens 2048` |
| 显存 | `gpu-memory-utilization 0.95`，block size 128 |
| Engram | `cpu_offload + dp_shared_memory`（两张表各约 94.42 GiB，卸载到主机内存，四个 DP rank 共用） |
| 通信 | `HCCL_BUFFSIZE=1600`、`HCCL_OP_EXPANSION_MODE=CCU_SCHED` |
| 编译开关 | `VLLM_USE_BREAKABLE_CUDAGRAPH=0` |

权重加载后 PyTorch 侧约占 73.6 GiB，单卡总容量 91.75 GiB。

### 1.1 权重规模与四卡装下的方式

checkpoint 在 `/mnt/weight/DeepSeek-V4.1-Flash-1017`，**475.25 GiB**，48 个 safetensors 分片。按 tensor 名归类：

| 类别 | 参数量 | 存储 dtype | 磁盘占用 | 占比 |
|---|---|---|---|---|
| experts（384 路由专家 × 40 层） | 543.6B | FP4 | 277.1 GiB | 58.3% |
| Engram（`layers.1` / `layers.14` 两张表） | 2 × 98.3B = 196.6B | FP8（E4M3 + E8M0 scale） | 189.1 GiB | 39.8% |
| dense / attention | 7.2B | FP8 | 8.3 GiB | 1.7% |
| vision tower | 0.4B | BF16 | 0.8 GiB | 0.2% |
| **合计** | **约 748B** | — | **475.25 GiB** | — |

合计 748B = 552B 主干 + 196B Engram，与官方规格一致；存储是原生的 FP8（dense/engram）+ FP4（experts），**不是裁剪或二次量化**。同样的参数若存 bf16 约 1.4 TiB，所以 475 GiB 这个数字本身就是 FP8/FP4 形态下的体积。

单卡 91.75 GiB × 4 = 367 GiB，小于 475 GiB，所以不是"切一切就装下"，靠三件事：

1. **EP4 切专家**：277.1 GiB ÷ 4 ≈ 69.3 GiB/卡；dense/attention 由 DP4 的每个 rank 各持一份（8.3 GiB）。
2. **Engram 卸到主机内存**：两张表各约 94.42 GiB（98.3B × 1 byte），`cpu_offload + dp_shared_memory` 下放进注册过的主机内存、四个 DP rank 共用一份，不占 HBM。
3. **原生 FP4/FP8**：上面这些数字已经是压缩后的，不含二次量化。

每卡预算大致是：

| 项 | 大小 |
|---|---|
| 设备侧权重（EP4 专家分片 + 复制的 dense/vision） | 计算约 78 GiB；实测 PyTorch 侧约 73.6 GiB |
| KV cache（478,445 token，约 22.5 KiB/token） | ~10.3 GiB |
| HCCL 缓冲 + workspace | 几 GiB |
| 合计 | 贴着 91.75 GiB |

日志能对上：权重加载 43 秒，`init engine` 113 秒，`NPU KV cache size: 478,445 tokens`（40960 上下文下并发 11.68 倍）。八卡时专家按 EP8 再对半，约 43.7 GiB/卡——所以八卡装得下，它没跑通不是容量问题。

---

## 2. 遇到的问题

### 2.1 依赖缺失（三批，原因各不相同）

| 批次 | 缺什么 | 为什么缺 | 处理 |
|---|---|---|---|
| 一 | `orjson`、`grpcio`、`websockets`、`python-multipart` | 起 OpenAI API server 的基础依赖 | 直接装 |
| 二 | `model-hosting-container-standards`、`httpx`、`httpcore`、`jmespath`、`supervisor` | vLLM 0.33 的 SageMaker 兼容端点是**无条件**挂载的：`vllm/entrypoints/launchers/app.py` 末尾固定调用 `sagemaker_standards_bootstrap(app)`，`routers.py` 固定注册 `register_sagemaker_api_router`，没有开关能跳过 | 装这 5 个包；fastapi / pydantic / starlette 环境里本来就有，没有被升级；torch / torch_npu / triton 一个都没动 |
| 三 | `cannbotdsl`、`cannbot-arena-net-ops`（提供 `ops`） | 官方 A5 镜像构建步骤里就装了这两个包（`vllm-ascend/Dockerfile.a5:88-94`）；`ops/__init__.py` 第一行 `from cannbotdsl.package.native import register_resources`，两者必须一起装。DeepSeek 的 `packaged_attention.py:26` 会 `import_module("ops.mixed_quant_sparse_flash_mla")` | 从华为云 Ascend 源拉同版本 wheel，`--no-deps` 安装，导入自检通过 |

两个附带结论：

- `xgrammar` 装的是 0.2.9，vLLM 0.33 要求 0.2.8。这次 DeepSeek 不用结构化输出，先不动；小模型那边按原版本跑，没有影响。
- 之前小模型没撞上这些依赖，是因为它们跑在旧容器那套安装里；这是本容器第一次起 vLLM 的 API server，所以第一次暴露。

### 2.2 `/dev/shm` 与 Engram

Engram 的两张表（各约 94.42 GiB，合计约 189 GiB）在 `dp_shared_memory` 模式下要放进 `/dev/shm`，默认 64 MB 完全不够。做法是跑到这一步前把 `/dev/shm` 扩到 512G，结束后再缩回 16G。

踩过的坑：

- **缩回失败**：`mount -o remount,size=17179869184` 传的是字节数，`mount` 不认，直接失败。改成 `16G`。
- **残留占满**：进程被 kill 时，`psm_*` 文件会留在 tmpfs 里，实测一次残留 189–202 GB。这些是匿名共享内存文件，进程退出后应当释放；判断是否真的释放看 `df -B1 /dev/shm` 的 used 是否为 0，而不是只看文件在不在。
- **不要重试 30 次**：早期版本在进程刚被杀、页还没释放时反复 remount，既慢又容易留下半成品状态。现在的做法是**只看 used==0 再单次 remount**，否则记录 holders 后跳过，由人工确认。
- 容器里的 `fuser` 不一定有，`df` 的 used 更可靠。

### 2.3 图捕获与 `HCCL_BUFFSIZE`

- `FULL_AND_PIECEWISE` 在 DeepSeek-V4.1 上过不去（piecewise 捕获断言），而且 piecewise 要覆盖 prefill 形状，单步 batch 会被顶到 `max-num-batched-tokens=2048`，MoE 分发窗口需求随之涨到 1.3–1.5 GB。改成 `FULL_DECODE_ONLY` 后这条路径才稳定。
- **capture 1024 在四卡上做不到**，这是算出来的，也是实测撞出来的：窗口需求约 8 GB（`HCCL_BUFFSIZE=8192` 时），而 `900.96 MiB free` 直接 OOM。权重 73.6 GiB + PyTorch 之外的约 17 GiB（HCCL 缓冲、ACL workspace、vLLM 常驻）+ 8 GB 窗口 > 91.75 GiB，两个条件无法同时成立。
- 另外，`FULL_DECODE_ONLY` 只捕获 decode 图，真实 decode 批量上限是 `max-num-seqs=16`，捕获阶梯里 64 以上的档位根本不会被命中。所以 capture 32 对这条路径**功能上不缺东西**，但**不能和其他模型 capture 1024 的数字横向比较**，报告里必须注明。
- 八卡时代的 `EZ1008 MoeDistributeDispatchV3 ... Get WinSize failed`：在 CANN 9.2.0 + vllm-ascend `0e82ba34` 上，六次尝试全部倒在这一步。降上下文、降显存、FP8 KV、去掉 `additional-config`、改 `max-num-batched-tokens`、改 `max-num-seqs` 都无效，说明不是参数问题。换到 CANN 9.3.0-beta.1 的容器后这一步通过。

### 2.4 编译模式被悄悄关掉（两次）

两次都是"配置写了 inductor，实际没编译"，排查成本很高：

1. **`VLLM_USE_BREAKABLE_CUDAGRAPH` 自动开启**。`DeepseekV41ForCausalLM` 在 vLLM 的 `DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES` 里，变量不设就自动开，而 breakable 路径会把编译模式压成 `NONE`，`backend=inductor` 空转。官方给的开关就是显式设 `VLLM_USE_BREAKABLE_CUDAGRAPH=0`。
2. **整份 `--compilation-config` 覆盖**。早期 runner 用整份 JSON 传 `cudagraph_mode`，它作为命令行最后一个同名参数把 server.py 自己组装的那份（含 `backend=inductor`）整个冲掉，模式变成 `NONE`，两条 track 都在跑未编译路径，加速比清一色 1.0。现在 `run_performance.sh` 增加了 `--cudagraph-mode` 透传参数，由 server.py 按 track 组装。

判断是否真的编译了，不能只看启动日志，要看 evidence 里的 `actual_compilation_config.mode` 是否为 `VLLM_COMPILE`、`artifacts` 是否非空。

### 2.5 调度与脚本

- **不要预先指定卡号**。选卡一律走 `npu_run.sh`，它自己扫空闲卡；手工指定会撞上别人的任务。
- `run_performance.sh` 开头会自己做 `check-devices`，如果 `npu_run.sh` 提前占位，会被判成"卡忙"。所以启动时用 `NPU_RUN_NO_HOLDER=1`，由外层等卡确认后再交棒。
- `performance.py` 对"请求不完整"返回非零，这个非零会直接终止整个批次。一次 qps 4 的失败尝试就是这种：`failed_attempt1.json` 留下后整轮退出。排查时先看这个文件，不要先怀疑服务。
- 闸门 TERM 收不掉 `api_server`（它自己另开会话），停批次时要手工 `kill -TERM <pid>`，否则卡不会真正释放。
- 共享机器上不杀别人的进程；0/1/4/5 上的 `VLLMWorker_DP` 一直不是我们的。

---

## 3. 目前的结果

### 3.1 default track（未编译，图捕获 capture 32，decode-only）

四卡、单轮、200 条 ShareGPT（或 32 条随机长输入），全部请求成功：

| 负载 | 成功 | 输出吞吐 tok/s | 总吞吐 tok/s | TTFT 中位 | TPOT 中位 | 端到端中位 |
|---|---|---|---|---|---|---|
| sharegpt_qps_4 | 200/200 | **927.1** | 1734.6 | 224.6 ms | 39.43 ms | 10.31 s |
| sharegpt_qps_16 | 200/200 | **1401.3** | 2621.6 | 7.32 s | 39.17 ms | 17.03 s |
| sharegpt_qps_inf | 200/200 | **1875.3** | 3508.5 | 8.77 s | 27.97 ms | 16.14 s |
| random_8192_1024 | 32/32 | **475.9** | 4283.2 | 1.98 s | 14.92 ms | 17.20 s |
| random_32768_1024 | 32/32 | **344.5** | 11368.9 | 6.41 s | 16.89 ms | 23.75 s |

原始 json 在容器 `results/deepseek_compare_20261128_11/perf/performance/default/`。这是更早一轮"只跑 default"的完整指标；本轮两条 track 成对对照见 3.2。

从 eager 到图捕获的收益是明显的：同一批次早前不开图捕获时，ShareGPT qps 4 只有约 322 tok/s、TPOT 约 150 ms；开了 `FULL_DECODE_ONLY` 之后是 927 tok/s、39 ms。

### 3.2 Inductor track：已跑通，性能略低于 default

状态：**跑通**。引擎完成编译并跑完五个负载，全部请求成功；证据文件里 `mode=VLLM_COMPILE`、`backend=inductor`、`cudagraph_mode=FULL_DECODE_ONLY`、编译产物 659 个。

完整负载跑了两遍（`deepseek_full_20261129_01` / `_02`），每遍两条 track 各五个负载：

| 负载 | default 第一遍 | default 第二遍 | Inductor 第一遍 | Inductor 第二遍 | Inductor/default |
|---|---|---|---|---|---|
| sharegpt_qps_4 | 928.2 | 926.0 | 923.8 | 926.1 | **0.0%** |
| sharegpt_qps_16 | 1408.5 | 1425.5 | 1493.7 | 1363.3 | −4.4%（第一遍 +6.0% 是噪声） |
| sharegpt_qps_inf | 1975.6 | 1958.4 | 1830.4 | 1815.4 | **−7.3%** |
| random_8192_1024 | 471.3 | 470.6 | 449.4 | 449.9 | **−4.4%** |
| random_32768_1024 | 345.8 | 345.1 | 330.9 | 330.0 | **−4.4%** |

（单位 tok/s，均为输出吞吐；200/200 与 32/32 全部成功。原始数据：`results/deepseek_full_20261129_01|02/perf/performance/{default,inductor}/`。）

时延指标（以第二遍 `_02` 为例）：

| 负载 | default TTFT | Inductor TTFT | default TPOT | Inductor TPOT |
|---|---|---|---|---|
| sharegpt_qps_4 | 271.7 ms | **213.6 ms** | 43.94 ms | **39.43 ms** |
| sharegpt_qps_16 | 7.33 s | 7.47 s | 38.91 ms | 40.12 ms |
| sharegpt_qps_inf | 8.17 s | 8.67 s | 26.63 ms | **29.01 ms** |
| random_8192_1024 | 1.98 s | 2.02 s | 15.05 ms | 15.95 ms |
| random_32768_1024 | 6.27 s | 6.31 s | 16.94 ms | 17.96 ms |

能看出吞吐下降的来源：长上下文（8192 / 32768）的 TTFT 基本没变，TPOT 涨了约 6%（15.05→15.95、16.94→17.96），所以输出吞吐掉 4.4%；最高并发下 TTFT 和 TPOT 同时变差（8.17→8.67 s、26.63→29.01 ms），叠加出 7.3%。低并发相反，TTFT 和 TPOT 都更低，但吞吐受限于请求速率，所以吞吐持平。

两遍完整加速比如下。加速比均按 Inductor 相对 default 计算：吞吐加速比 = Inductor 吞吐 / default 吞吐；TPOT、TTFT 加速比 = default 时延 / Inductor 时延。**大于 1 表示 Inductor 更快，小于 1 表示更慢**。数据来自各轮 `perf/performance/compare/` 中的对照结果，并用 `default/`、`inductor/` 原始指标复算。

| 模型 | 轮次 | 负载 | 吞吐加速比 | TPOT 加速比 | TTFT 加速比 |
|---|---|---|---:|---:|---:|
| DeepSeek-V4.1-Flash-1017 | 第一遍（_01） | sharegpt_qps_4 | 0.995 | 1.060 | 1.138 |
| DeepSeek-V4.1-Flash-1017 | 第一遍（_01） | sharegpt_qps_16 | 1.060 | 1.094 | 1.135 |
| DeepSeek-V4.1-Flash-1017 | 第一遍（_01） | sharegpt_qps_inf | 0.926 | 0.910 | 0.930 |
| DeepSeek-V4.1-Flash-1017 | 第一遍（_01） | random_8192_1024 | 0.954 | 0.948 | 0.998 |
| DeepSeek-V4.1-Flash-1017 | 第一遍（_01） | random_32768_1024 | 0.957 | 0.939 | 1.005 |
| DeepSeek-V4.1-Flash-1017 | 第二遍（_02） | sharegpt_qps_4 | 1.000 | 1.101 | 1.190 |
| DeepSeek-V4.1-Flash-1017 | 第二遍（_02） | sharegpt_qps_16 | 0.956 | 0.951 | 0.970 |
| DeepSeek-V4.1-Flash-1017 | 第二遍（_02） | sharegpt_qps_inf | 0.927 | 0.912 | 0.918 |
| DeepSeek-V4.1-Flash-1017 | 第二遍（_02） | random_8192_1024 | 0.956 | 0.954 | 0.977 |
| DeepSeek-V4.1-Flash-1017 | 第二遍（_02） | random_32768_1024 | 0.956 | 0.943 | 0.993 |

结论：

- 低并发短上下文（qps 4）两者相同，编译没有收益也没有损失。
- 高并发（qps_inf）稳定慢 **7.3%**，两遍一致，不是噪声。
- 长上下文（8192 / 32768 输入）稳定慢 **4.4%**，两遍一致。
- qps 16 的 Inductor 两遍相差 9.5%（1493.7 vs 1363.3），这个档位本身波动大，不能用来下结论。

也就是说：**这个模型在四卡 DP4/EP4 上，Inductor 没有带来收益，在长上下文和高并发下是负收益**。这与模型的计算特征一致——主体是访存密集的 MoE 与稀疏注意力，编译能融合的 elementwise 很少，而 control_deps 包装带来的调度约束会削弱原本就有的 stream 级重叠。

#### 跑通之前挡路的两处缺陷

两处都在"引擎第一次 dummy run"里崩，四个 rank 一致，报错形如：

```
torch._inductor.exc.InductorError: AttributeError: 'immutable_dict' object has no attribute 'name'
torch._inductor.exc.InductorError: AttributeError: 'NoneType' object has no attribute 'name'
```

**共同的触发前提**：DeepSeek-V4.1 的 indexer / Engram 为了做旁路并行，在模型里显式用了 `record_event` / `wait_event` / `wait_stream`（`vllm_ascend/models/deepseek_v4/indexer.py:541` 起），这版 torch 会把它们捕获成 `torch.ops.streams.*` 节点。AOTAutograd 的 `streams.py:497 wrap_all_sync_nodes_with_control_deps` 再把 `wait_event` 包成 `control_deps`，依赖列表是"该 stream 上自上次同步以来的**所有节点**"（`streams.py:409`，不做类型过滤）。实测一条这样的 `control_deps` 依赖元组有 **548 项**。

**第一处**：依赖里放了 `triton_kernel_wrapper_functional_proxy`（KV 写入的 triton kernel，原地写，功能化后运行期值是 dict）。`decompose_triton_kernel_wrapper_functional` 把它换成 dict 时，`getitem` 用户能按 key 取到张量，直接使用整个 dict 的 `control_deps` 没有合法替换物。
**修法**：物化依赖时把"值是容器"的节点换成它的解包 `getitem`（只取位于同步节点之前的）；没有解包用户就保持原样，不静默放松顺序。

**第二处**：依赖里放了 `getitem_N = auto_functionalized_M[0]`，而 `dsa_v41_forward` 是 `-> None` 的原地自定义算子（`vllm_ascend/attention/dsa_v41.py:67`，`mutates_args=["output"]`），自动功能化后第 0 个输出就是 `None`。这个 getitem 本来是死代码，被 `control_deps` 钉住才活下来。拆解时替换值是字面量 `None`，而 `pattern_matcher.replace` 的 `new is None` 分支用了 `replace_all_uses_with(None)`——FX 的这个 API 只接受节点，取 `None.name` 就崩。
**修法**：把该分支改成用 `torch.fx.node.map_arg` 把使用者里的该节点替换成字面量 `None`（实测这样会同步维护 users 记录），再删掉死节点。

两处补丁都在容器内的 torch 包里，脚本与复现步骤在 `server-scripts/benchmark-diagnosis/20261128_deepseek_inductor_dict/`。这属于对源码的临时修改，重建容器或重装 torch 后需要重新应用；长期应该报到 PyTorch 上游——`wrap_all_sync_nodes_with_control_deps` 已经在修（参见 issue #201143 的同类问题），依赖列表的类型约束迟早要补。

#### 为什么只有这个模型撞上

要同时满足"图里有 `record_event/wait_event`"和"同步窗口里有 void 原地算子或多输出 HOP"。只有 DeepSeek-V4.1 的 indexer/Engram 这么写，其余模型图里连 `control_deps` 都没有。

### 3.3 逐 token 正确性验证：短 prompt 参照不可靠，长 prompt 存在可复现的路径差异

方法：`run_correctness.sh`，eager 作参照、inductor 作候选；DP4/EP4、`deepseek_v4_fp8`、40960 上下文、`FULL_DECODE_ONLY`、`max-num-seqs 16`；8 条固定 prompt（4 短 + 4 长）× 2 次重复 × 1024 token；比较逐位置 token 是否相同、logprob 差、top-k 重叠。

结果（`deepseek_correctness_20261129_03`；原始文件：`correctness/compare.json`、`correctness/{eager,inductor}/acc_track.jsonl`、`eager|inductor/acc_self_compare.json`）：

| 对比 | token 完全一致 | 平均 \|Δlogprob\| | 最大 \|Δ\| | 平均 top-k 重叠 |
|---|---|---|---|---|
| **eager vs eager**（同参数两遍） | **4/8** | 0.318 | 5.0 | 0.888 |
| inductor vs inductor | **8/8** | 0 | 0 | 1.0 |
| eager vs inductor | 0/8 | 0.635 | 3.53 | 0.688 |

要分两层看：

- **严格判据（逐 token 完全相同）不通过**：eager 与 inductor 0/8。
- 差异的性质并不一样，必须按 prompt 分组看：

| idx | prompt | 首个分歧位置 | eager 的 token（logprob） | inductor 的 token（logprob） | eager token 在 inductor 侧的 logprob |
|---|---|---|---|---|---|
| 0 | Hello, my name is | 1 | 16（−0.80） | 94498（−0.78） | −2.67 |
| 1 | The president … is | 5 | 2578（−0.49） | 3635（−0.20） | −1.12 |
| 2 | The capital of France is | 3 | 201（−0.13） | 16（−0.69） | −5.50 |
| 3 | The future of AI is | 0 | 554（−1.71） | 2526（−1.48） | −2.08 |
| 4 | 长文（医学，中文） | 7 | 1（EOS，−0.20） | 223（−1.54） | −3.26 |
| 5 | 长文（法律，中文） | 1 | 844（−2.29） | 223（−1.18） | −3.29 |
| 6 | 长文（气候，英文） | 1 | 90（−0.54） | 19（−2.11） | −4.54 |
| 7 | 长文（历史，英文） | 2 | 2042（−1.42） | 223（−1.18） | −3.30 |

分组结论：

- **4 条短 prompt（idx 0–3）：参照不可靠。** eager 自己跑两遍就在 idx 0 的第 0 位、idx 3 的第 0 位、idx 2 的第 3 位、idx 1 的第 135 位分叉，所以这几条的跨 track 差异无法区分"编译造成"和"eager 自身噪声"。
- **4 条长 prompt（idx 4–7）：差异是真实且可复现的。** eager 两遍完全一致（4/8 里稳定的是这四条），inductor 两遍也一致，但两者在第 1–7 个 token 就分叉，分叉点上参考 token 在对方分布里的 logprob 差 2–4.5 nats。这不是抖动，是两条路径在解码前几步就算出了不同分布。
- 第 0 个 token 在这四条上是一致的，分叉从第 1–7 步出现——说明 prefill 末位的 logits 基本一致，差异出现在随后的 decode 步骤（KV 写入 / 注意力 / 融合算子的组合）。

还有一个未分离的变量：这次只比了 `eager` 和 `inductor`，没有比 `default`（只做图捕获、不编译）。所以现在无法判断长 prompt 上的差异来自"编译"还是"图捕获"。这是下一步最该做的判别实验：把 default 也纳入对比，如果 default 与 eager 也分叉，那根因在捕获路径而不在 Inductor。

两条过程性发现：

- **长指令型 prompt 会直接 EOS**。脚本走 `/v1/completions` 发裸文本，不套 chat 模板；那 4 条"长文 + 请根据上文回答"的 prompt 被模型当成文章续写，第一个 token 就是 EOS（id=1），文本为空，脚本随即判定 `empty or obviously garbled output` 并中止。模型本身是有模板的（`vllm/tokenizers/deepseek_v41.py:72`），只是这条路径没用上。为拿到可比较的 token，本次用 `--ignore-eos` 强制生成 1024 token——**因此这次对比是"强制续写"下的逐 token 对比，不是自然回答下的对比**。
- **默认 `FULL_AND_PIECEWISE` 在本模型上起不来**。同一套参数走默认捕获模式时，引擎在 warmup 阶段崩在 piecewise 捕获里：`RuntimeError: No device metadata submission is in flight`（`dsa_v41` → `qsmla` → `wait_for_device_metadata`）。改 `FULL_DECODE_ONLY` 才能起服务，所以正确性验证也必须用与性能跑相同的捕获模式。

要把长 prompt 上的差异定位到底，按优先级做两件事：

1. **加 `default` track**（只做图捕获、不编译）到正确性对比里。如果 default 与 eager 也在这四条上分叉，说明差异来自捕获路径；如果 default 与 eager 一致、只有 inductor 分叉，才说明是编译引入的。
2. 如果要一个完全确定性的参照，需要关掉 indexer 的 aux-stream 并行（`vllm_ascend/models/deepseek_v4/indexer.py` 里的 `npu_stream_switch`，目前没有配置开关，需要改代码），或者离线用固定输入直接比 logits。

在这两步完成之前，这份结果不支持"通过"的结论，也不足以判定"编译算错"——它目前能确认的是：四条长 prompt 上，两条路径在解码前几步就给出了不同的分布，且各自都是可复现的。

---

### 3.4 profiling：kernel 级没有证据显示“同一个算子被编慢”，差异在每一步的构成

方法：用 vLLM 的 `/start_profile`（`--profiler-config` 指定 `profiler=torch`，Activity 为 `CPU`+`PrivateUse1`），在固定负载（16 请求 × 32 token、并发 8）上分别采两条 track；`msprof --export` 导出 SQLite，按 kernel 名聚合 dp0。

profiler 会放大墙钟（设备侧大部分是 `NOTIFY_WAIT_SQE` 这类同步等待，占 51 s，是各 DP rank 被追踪拖慢后互相等待的结果），所以不能看总时长。

**方法上踩过的坑（第一版结论作废的原因）**：直接按 kernel 名把两个窗口的调用做平均，会把不同 shape 的调用混在一起。这个模型的 grouped matmul 覆盖 16752 / 8400 / 48 / 24 token 等多档，两轮窗口的调用构成并不相同（default 是 120+120 大档，Inductor 是 160+160 大档），平均值不可比。第一版据此写下的“GroupedMatmul 每次慢 26%、Dispatch 翻倍、indexer 慢 12%”全部作废，下面按 shape 逐档对齐。

按 shape 逐档对齐（同 shape、同 blockNum=32、同 dtype）：

| kernel / 主要 shape | default | Inductor | 比值 |
|---|---|---|---|
| GroupedMatmul 16752×5120 | 412.1 µs（120 次） | 428.0 µs（160 次） | 1.04 |
| GroupedMatmul 16752×2304 | 212.8 µs（120 次） | 221.6 µs（160 次） | 1.04 |
| GroupedMatmul 48×5120 | 21.2 µs（40 次） | 21.8 µs（80 次） | 1.03 |
| GroupedMatmul 24×5120 | 12.7 µs（160 次） | 9.8 µs（80 次） | 0.77 |
| Mqsmla（注意力） | 189.0 µs（152 次） | 189.1 µs（152 次） | 1.00 |
| `_quantize_mxfp4_indexer_kernel` 698×32×128 | 413.3 µs（8 次） | 411.5 µs（8 次） | 1.00 |
| InplacePartialRotaryMul 698 token | 20.8 µs（80 次） | 21.2 µs（80 次） | 1.02 |
| InplacePartialRotaryMul batch=1 | 5.3 µs（400 次） | 5.4 µs（240 次） | 1.02 |

AI Core 频率两轮都是 1650 MHz，可以排除降频。

结论：

1. **同一个算子在同一 shape 下，两条 track 的时长差在 0–4% 之间**，个别小 shape 上 Inductor 还更快；没有证据说 Inductor 把某个算子编慢了。
2. **注意力和集合通信完全一致**：Mqsmla 189.0 vs 189.1 µs（注意它在 `dsa_v41_forward` 里是不透明自定义算子，本来就不参与编译）；HCCL 的 allGather / reduceScatter 两轮一致。
3. **唯一的构成性差异是 norm 路径**：default 用融合的 `RmsNorm`；Inductor 侧一部分融合成 triton rms_norm，另一部分拆成 `Mul` + `ReduceMean`。在窗口尾部 1.2 s（decode 段，无 prefill）复核，这个拆解依然存在（融合 rms_norm 约 377 次、`Mul` 947 次、`ReduceMean` 418 次），所以不是 prefill 独有。
4. 因此 4–7% 的吞吐差更可能来自**每一步 kernel 数量与调度**，而不是单个 kernel 的效率。这一点必须用步对齐的对照才能量化；本次两次窗口的步数不同（kernel 5873 vs 12269），不能下结论。

**一个必须说清的前提**：两条 track 都开了 `FULL_DECODE_ONLY` 图捕获，decode 阶段是整图 replay，host 侧逐 kernel launch 的开销已经被消除。所以“kernel 次数变多”只能按设备侧开销算，不能算 host launch。

补采 decode 主导数据的尝试失败了：闸门等了两小时也没凑齐 4 张卡（7 号一直被外部进程占用），这次对照没有完成。要量化“每步多出多少 kernel、值多少时间”，还需要一次 4 卡窗口。

#### 一个纯 decode 步的逐算子对照（shape 对齐）

要比较“一个 decode 步”，必须保证两边的 shape 一致。做法是只在窗口尾部选 grouped matmul 全部落在 **48-token 档**的 burst，取跨度最小的一个（避免把两步合并），batch 8、捕获图 replay：

| | default | Inductor |
|---|---|---|
| kernel 次数 | 1789 | 2371 |
| 步跨度 | 12.81 ms | 13.87 ms |
| 设备忙时（各流求和） | 13.46 ms（105%，双流重叠） | 14.71 ms（106%） |

逐算子（`次数 / µs 每次`，两边次数相同的都是同一个 shape）：

| 算子 | default | Inductor |
|---|---|---|
| HcPre | 80 / 11.7 | 80 / 11.5 |
| `mixed_quant_sparse_flash_mla`（稀疏注意力） | 40 / 22.4 | 40 / 22.2 |
| GroupedMatmul（专家矩阵乘，48 档） | 40 / 21.2 | 40 / 21.9 |
| QuantBatchMatmul | 40 / 19.8 | 40 / 19.8 |
| TransposeQuantBatchMatMul | 40 / 19.7 | 40 / 19.5 |
| MoeDistributeCombineV3（专家回传） | 40 / 19.1 | 40 / 18.4 |
| MoeDistributeDispatchV3（专家分发） | 40 / 15.7 | 40 / 17.1 |
| InplacePartialRotaryMul | 80 / 5.6 | 80 / 5.5 |
| **RmsNorm（融合）** | **81 / 2.8** | — |
| **triton 融合 rms_norm** | — | 26 / 4.9 |
| **Rsqrt / Adds / Mul / ReduceMean / Cast** | 0 / 0 / 0 / 0 / 0 | **88 / 88 / 128 / 44 / 168** |

结论：

1. **算子级没有变慢**。同 shape、同次数的算子，两边差 1–5%（GroupedMatmul 21.2→21.9、Dispatch 15.7→17.1，其余的差在噪声内）。
2. **多出来的 582 次 kernel 几乎全是 norm 拆解链**：`Rsqrt` 88 次、`Adds` 88 次、`Mul` 128 次、`ReduceMean` 44 次、`Cast` 168 次，加 26 次 triton 融合 rms_norm；它们替掉的是 default 里 81 次融合 `RmsNorm`（2.8 µs/次）。
3. **这 1.2 ms 正好对上总差**：这些逐元素 kernel 合计约 1.2 ms，而设备忙时增量是 +1.25 ms、步跨度增量是 +1.06 ms。
4. **每步的通信只有 MoE 的专家分发/回传**：`MoeDistributeDispatchV3` 0.63→0.68 ms、`MoeDistributeCombineV3` 0.77→0.73 ms（各 40 次），合计约 1.4 ms，占步跨度约 10–11%。之所以看不到 `hcom_*` 形式的集合通信，是配置决定的：TP=1 没有张量并行的 allreduce；DP=4 是四个独立引擎、步内不做跨 rank 集合通信（dcp=1）；EP=4 的 all-to-all 就在这两个 kernel 内部完成。窗口里那两条 `hcom_allGather`（3.2 s / 1.3 s，各 1 次）是长驻的 AICPU kernel，覆盖整个采集窗口，属于初始化/协调，不是每步开销；`CCU_LAUNCH`（720 / 640 次）是 `HCCL_OP_EXPANSION_MODE=CCU_SCHED` 下的 CCU 调度程序（内容只有 `Wait`、`LoopGroup` 指令，走独立 stream），也不是集合通信 kernel 本身。

所以“慢”的账可以结清了：**不是某个算子变慢，也不是通信变慢，而是 RMSNorm 有一部分没有融合，在每步里拆成了 5 类逐元素 kernel，多出约 1.2 ms 设备时间。** 至于为什么只有部分 RMSNorm 被拆（另一半走 triton 融合），这是编译侧的问题，需要看 Inductor 对 `vllm_ir.rms_norm` 的 lower 路径。

### 3.5 Indexer 的优化空间

先给量级（按主要 shape 的单次设备时长，不是混平均）：`_quantize_mxfp4_indexer_kernel` 对 698 token 约 413 µs、对 350 token 约 207 µs；`QuantSparseLightningIndexer` 约 120 µs；`mixed_quant_sparse_flash_mla` 约 15 µs；`InplacePartialRotaryMul` 对 698 token 约 21 µs、decode batch=1 约 5.3 µs；`KvCompressEpilogV2` 约 5 µs。按调用次数加权，Indexer 相关 kernel 在设备时间里大约占 5–7%。所以它不是当前 4–7% 性能差的主因，真正的空间在结构上：

1. **同一 aux stream 上有三次 `wait_stream`**（`indexer.py:568 / 583 / 606`）。第 568 行那次在 qr matmul 之后立刻等 aux 的 kv_quant+scatter 完成，等于把 aux 的工作串行到 rope 之前，与函数注释里写的 “Part1 ∥ Part2” 重叠设计相矛盾；583、606 两次在此之后已经无事可等。合并成 `select_topk` 前一次即可，顺序语义不变（`select_topk` 才真正读 k_cache/scale_cache）。
2. **每层 2 次 `record_event` + 2 次 `wait_event` + 3 次 `wait_stream`**。在编译路径上，每个同步点都会变成 `control_deps`，依赖列表是“自上次同步以来的所有节点”（实测一条 548 项）。这既增加编译期风险（3.2 节的两处崩溃就出在这里），也给调度器加了约束。减少同步点是同时改善性能与编译稳定性的杠杆。
3. **`weights_proj` 的 aux stream 重叠窗口很小**（decode 批量 8–16 时只是一个 GEMV），但每层要付 2 个 event + 2 个 wait 的固定开销；代码里有串行版本 `_select_topk_serial`，值得在同配置下对比。
4. **`InplacePartialRotaryMul` 每层每步一次（1224 次，7.2 µs/次）**，属于启动开销与计算量同量级的小算子，可与 q 的 matmul epilogue 或随后的 `hadamard_scale` 合并，减少一次调度。
5. **`_quantize_mxfp4_indexer_kernel` 是 Indexer 里最重的单次 kernel**（698 token 时约 413 µs，与 default 基本一致），它的输入是 compressor 的输出，值得确认是否能与 `KvCompressEpilogV2` 合并成一次读写。

以上 1、3 是**可以直接试**的（改代码 + 同一负载复测）；4、5 需要算子侧改动，收益上限受 Indexer 整体 6% 的占比限制。

---

## 4. 复现命令

```bash
# 四卡，default + Inductor 两条 track（需要先应用 3.2 的两处补丁）
OUT_DIR=$PWD/results/deepseek_compare_20261128_xx \
CAPTURE=32 MAX_MODEL_LEN=40960 \
  bash scripts/npu_run.sh run -n 4 -w 43200 -t 0 -- bash scripts/run_deepseek_compare.sh

# 只跑 Inductor、单个负载，用来验证编译是否通过
NPU_RUN_NO_HOLDER=1 OUT_DIR=$PWD/results/deepseek_compare_20261128_xx \
TRACKS=inductor QPS=4 SKIP_LONG=1 CAPTURE=32 MAX_MODEL_LEN=40960 \
  bash scripts/npu_run.sh run -n 4 -w 43200 -t 0 -- bash scripts/run_deepseek_compare.sh

# 逐 token 正确性：eager 参照 vs inductor 候选
NPU_RUN_NO_HOLDER=1 OUT_DIR=$PWD/results/deepseek_correctness_xx \
  bash scripts/npu_run.sh run -n 4 -w 43200 -t 0 -- bash scripts/run_correctness_dsv41.sh
```

`run_correctness_dsv41.sh` 是对 `run_correctness.sh` 的薄包装：扩/收 `/dev/shm`、导出 HCCL 等环境变量，并带上 DeepSeek 必需的 `--engram-config`、`--cudagraph-mode FULL_DECODE_ONLY`、`--max-num-seqs 16`、`--correctness-arg --ignore-eos`。

---

## 5. 下次接手时的检查清单

1. `npu_run.sh` 选到的四张卡是否真的空闲（HBM 约 4.8 GB、无进程）。
2. `/dev/shm` 起始为 16G、used 接近 0；跑之前会扩到 512G，跑完要确认回到 16G。
3. `VLLM_USE_BREAKABLE_CUDAGRAPH=0` 是否生效，evidence 里 `mode` 是不是 `VLLM_COMPILE`。
4. 上一次失败有没有留下 `api_server` 或 `npu_run.sh` 进程。
5. `HCCL_BUFFSIZE` 与捕获上限是否匹配：capture 32 用 1600，想上 1024 需要约 8 GB，四卡装不下。
6. 容器里的 torch 是否还带着 3.2 的两处补丁（重建环境后要重新应用）。
7. 正确性脚本用到的扩展参数（`--vllm-arg`、`--correctness-arg`、`--cudagraph-mode`、`--max-num-seqs`）来自本仓库 `tests/benchmark/run_correctness.sh`；容器里的 `benchmark_v11/` 副本需要同步。
8. 做逐 token 对比前，先用同一 track 跑两遍确认参照是否可复现——本例中 eager 两遍只有 4/8 一致。
