# Inductor 收益点的 kernel 级分析与泛用性（捕获 1024）

日期：2026-11-28。环境：A5 容器 `inductor_214build_z00896543_20261120_1546`，8 × Ascend950DT，CANN 9.2.0，torch 2.13.0 + torch_npu `2.13.0.post1+gitddd0c9f`，vLLM / vllm-ascend 0.33.0（`0e82ba34`），triton-ascend 3.6.0.post2。

本文回答两个问题：perf_cap1024 批次里五个模型（Qwen3-30B-A3B-W8A8、Qwen3-8B-W8A8、Qwen2.5-VL-7B-Instruct、Qwen3.6-35B-A3B-W8A8-MXFP8、Qwen3.8-27B-W8A8-TP2，另加事后补充的 DeepSeek-V2-Lite）的收益具体来自哪些算子层面的变化（哪几个算子合并了、省掉了哪块读写或计算），以及每个收益点能推广到哪类模型。只讨论性能，不涉及精度。

## 1. 结论

Inductor 带来的实质变化只有三类，全部是**数据搬运和调用开销的消除**，没有任何主计算 kernel（GEMM、attention、MoE、HCCL）变快：

| 收益点 | default 路径每层的做法 | Inductor 每层的做法 | 省掉的东西（每层，2048 token prefill） | 出现的模型 |
|---|---|---|---|---|
| **A. Q/K RMSNorm 与 split 融合** | `split` 出 Q、K 视图 → `contiguous()` 拷贝（`Slice`）→ `npu_rms_norm`，Q、K 各一遍，共 4 个 kernel | 2 个 Triton kernel，直接按偏移从 QKV 投影输出读 Q、K，算完写到连续缓冲 | 2 次中间张量的写+读：Q 16+16 MB、K 2+2 MB；4 个 kernel → 2 个；Host 侧 2 条 aclnn 调用链（每次 `GetWorkspaceSize` 约 59 µs）→ 2 次 Triton 启动 | Qwen3-30B-A3B-W8A8、Qwen3-8B-W8A8 |
| **B. MoE 输入的 clone 消除** | `vllm::moe_forward` 声明 `mutates_args`，auto-functionalization 在每层调用前 `clone` hidden_states（`TensorMove`），再走 Python 参数重建 | 生成代码直接 `moe_forward(buf5, buf5, ...)`，同一缓冲做输入输出 | `[tokens, 2048]` bf16 一次读+写（8+8 MB）；每层约 50 µs Host 时间 | Qwen3-30B-A3B-W8A8 |
| **C. MRoPE 切分与写回的拷贝重写** | `npu_mrope` 封装里的 `contiguous()` 和写回，加上编译图对原地写的功能化，每层约 11 个拷贝类 kernel（含 4 次整个 QKV 的 clone） | 4 个 Triton kernel：Q、K 的 clone 和融合的写回（外加 1–2 个 `Cast`） | 每层名义流量约 449 MB → 约 98 MB，11 个 kernel → 5–6 个 | Qwen2.5-VL-7B-Instruct |

每步的量级取自 profile 里三种受控的步（采集方法见第 2 节）：一次 2048 或 8192 token 的 prefill、8 个请求的纯 decode、32 个请求的纯 decode。箭头左侧是 default，右侧是 Inductor。

这张表要看两点：

1. **prefill 步只有一个模型变化大。** Qwen3-30B-A3B-W8A8 从 86.5 ms 降到 62.0 ms（−28.4%），但 kernel 时间只少了 5.3%；步长变短主要靠设备空闲从 21.2 ms 降到 0.1 ms。也就是说，default 在这一步里大部分时间在等 Host 发指令，Inductor 把这些 Host 开销去掉了。其余模型的 prefill 步变化不超过 4%，Qwen3.6-35B-A3B-W8A8-MXFP8 还慢了 3.8%。
2. **decode 步的改善是每层固定开销的消失，不随 batch 放大。** Qwen3-30B-A3B-W8A8、Qwen3-8B-W8A8、Qwen2.5-VL-7B-Instruct 的 batch 8 decode 步快 2.5%–3.7%，对应每步少 70～90 个 kernel；Qwen3.6-35B-A3B-W8A8-MXFP8 和 Qwen3.8-27B-W8A8-TP2 的 decode 步在 ±1% 内。batch 32 时 Qwen3-8B-W8A8 和 Qwen2.5-VL-7B-Instruct 仍有 3%–4%，Qwen3-30B-A3B-W8A8 的那点收益被 MoE 路由差异抵消（−0.7%）。

| 模型 | prefill 步（直接执行） | decode 步（FULL replay，batch 8，上下文 8K） | decode 步（FULL replay，batch 32） |
|---|---|---|---|
| Qwen3-30B-A3B-W8A8 | 86.5 → 62.0 ms（−28.4%）：kernel 时间 −5.3%（A+B），设备空闲 21.2 → 0.1 ms（A+B 的 Host 侧效果） | 11.07 → 10.66 ms（−3.7%），kernel 数 1032 → 941（A） | 10.47 → 10.39 ms（−0.7%），kernel 数 1036 → 941（A 净 −0.48 ms，被 MoE 路由差异抵消） |
| Qwen3-8B-W8A8 | 71.6 → 71.2 ms（−0.6%），设备受限，只有 A 的设备侧效果 | 10.13 → 9.83 ms（−3.0%），602 → 531 个 kernel（A） | 8.98 → 8.70 ms（−3.2%），601 → 530 个 kernel（A） |
| Qwen2.5-VL-7B-Instruct | 85.2 → 83.9 ms（−1.5%），设备受限 | 8.49 → 8.27 ms（−2.5%），637 → 554 个 kernel（C） | 9.37 → 9.00 ms（−4.0%），635 → 552 个 kernel（C） |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | 158.5 → 164.4 ms（+3.8%）：default 已用融合算子做 QK-norm，GDN 门控路径的 Triton 替换在 prefill 形状下更慢 | 10.64 → 10.61 ms（−0.3%） | 11.95 → 11.74 ms（−1.8%） |
| Qwen3.8-27B-W8A8-TP2 | 615.0 → 614.2 ms（−0.1%） | 14.47 → 14.32 ms（−1.0%） | 17.35 → 17.23 ms（−0.6%） |
| DeepSeek-V2-Lite（补充） | 67.5 → 66.9 ms（−0.9%），两条路径 kernel 流相同 | 7.56 → 7.57 ms（+0.1%），每步 750 → 752 个 kernel | 6.67 → 7.19 ms（+7.8%），差异全部来自 MoE 的 `GroupedMatmulV5`（次数相同、耗时 +29%，是专家路由分布不同），见 3.5 |

DeepSeek-V2-Lite 是另一种情况：vllm-ascend 把它每一层都做成了自定义算子（`npu_add_rms_norm_bias`、`moe_forward_shared`、MLA attention 整体），编译图里没有可以融合的 pointwise 或形状操作，Inductor 整个模型只生成了 2 个 Triton kernel（见 3.5 和 13.1）。

Qwen3.6-35B-A3B-W8A8-MXFP8 和 Qwen3.8-27B-W8A8-TP2 属于 Qwen3.5、Qwen3.6、Qwen3.8 系列：vllm-ascend 在 default 路径里已经用 `vllm::triton_split_qkv_rmsnorm_mrope` 把 split + RMSNorm + MRoPE 融成一个自定义算子，收益点 A 没有可融合的对象；它们的差别是一批小算子（`Slice`、`Adds`、`ZerosLike`、`Index`、`Mul`、`Sigmoid`）消失、8 种 Triton kernel 出现，移除与新增的耗时基本抵消。每个 Triton kernel 融合了哪些原始算子，已按生成代码里的来源标注（`Original ATen`）逐个核对，见 3.4。

这两个模型的端到端收益（ShareGPT QPS16 吞吐 +3.4%）不来自 decode 步，而来自有新请求接入的混合步：Qwen3.6-35B-A3B-W8A8-MXFP8 的混合步从 50～52 ms 降到 46～47 ms；Qwen3.8-27B-W8A8-TP2 的混合步约 250 ms、Host 受限，它的数量和时长只有小幅变化。Qwen2.5-VL-7B-Instruct 的收益来自 decode 步本身（压测里快 6%，对应收益点 C）。逐轮数字见第 8 节。

## 2. 变量控制与采集方法

### 2.1 两条路径的配置

两条路径都用 perf 批次的 `runtime.py exec → server.py run` 启动，只追加 `--profiler-config`。每次运行自己的记录可以证明捕获上限相同：

| 核对点 | default | Inductor |
|---|---|---|
| `server.log` 里的启动命令 | `--compilation-config '{"max_cudagraph_capture_size":1024,"cudagraph_capture_sizes":[1,2,4,8,16,24,32,64,128,256,512,1024]}'` | 同左，多一项 `"backend":"inductor"` |
| `server.json` 请求的捕获阶梯 | 1…1024，12 档 | 同 |
| 实际生效的 `cudagraph_mode` | FULL_AND_PIECEWISE | 同 |
| 捕获进度 | FULL 7/7，PIECEWISE 12/12 | 同 |
| trace 里的执行路径 | ≤32 token 的 decode 步 1 次 replay；≤1024 token 的混合步 49 次（Qwen3-30B-A3B-W8A8，48 层 + 1）；8192 token 的 prefill 步 0 次 | 同 |

最后一行同时说明捕获窗口是 1024：捕获 32 时长混合步不会有逐层 replay。其余保持一致的参数：`max-model-len 40960`、`max-num-seqs 32`、显存利用率 0.8、关闭 prefix cache、seed 0；负载走同一个 `performance.py`；两条路径在同一张卡上先后运行；Inductor 复用 perf 批次的编译缓存副本（日志含 `Directly load the compiled graph`）；两边都开同样的 torch profiler。

### 2.2 窗口

| 窗口 | 负载 | 开窗时机 | 内容 |
|---|---|---|---|
| sharegpt_qps16 w0 | ShareGPT QPS16，200 条，输出 256 | `Starting main benchmark run...` 后 1–3 s | 请求到达、排队上升阶段，decode 与混合步并存 |
| sharegpt_qps16 w1 | 同上 | 锚点后 7–9 s（第二波） | 稳态 |
| random_8192 w0 | 8192 输入 / 1024 输出，8 并发 | `Warming up with 8 requests...` 后 0–2 s | 8 路 8192 token 的 prefill（直接执行路径） |
| random_8192 w1 | 同上 | 锚点后 8–10 s | 8 个请求的纯 decode（FULL replay） |
| random_512_c32 w0 | 512 输入 / 1024 输出，32 并发 | `Warming up with 32 requests...` 后 4–6 s | 32 个请求的纯 decode（FULL replay，batch 32） |

第一波（Qwen3-30B-A3B-W8A8、Qwen2.5-VL-7B-Instruct、Qwen3-8B-W8A8）的 ShareGPT 两个窗口在同一次压测里连采，第二次导出阻塞引擎约 47 s，w1 落在请求积压期，不用于 decode 的定量结论；random_8192 w1 虽然也在导出之后，但此时没有新请求到达，仍是干净的纯 decode。第二波（Qwen3.6-35B-A3B-W8A8-MXFP8、Qwen3.8-27B-W8A8-TP2）和 DeepSeek-V2-Lite 的补充采集每次压测只开一个窗口。DeepSeek-V2-Lite 采了 random_8192 w0、random_8192 w1、random_512_c32 w0 三个窗口。

### 2.3 统计方法

- 引擎步以 `AscendCL@aclrtSynchronizeEvent` 为边界；按 `aclmdlRIExecuteAsync` 次数分类：1 次为 FULL，多次为 PIECEWISE，0 次为 DIRECT。
- 步内 kernel 时间取所有流上非等待、非 MEMCPY 类 device 事件之和。FULL 步只有一个主计算流，相邻事件不重叠；PIECEWISE 步的子图各在一个流上但顺序执行，和值等于区间并集（校验：Qwen3-30B-A3B-W8A8 FULL 15.43 vs 15.41 ms，Qwen2.5-VL-7B-Instruct PIECEWISE 19.33 vs 19.32 ms）。Qwen3.8-27B-W8A8-TP2 的通信流与计算流并行，和值会比步长大，此时只看步长和逐算子数字。
- 每个算子的字节数来自 `kernel_details.csv` 的输入/输出形状和 dtype；`Slice` 类的输入形状记的是底层整块张量，实际读取量按输出大小算。Triton kernel 的形状没有记录，读写量按生成代码里的 `tl.load`/`tl.store` 推算。
- ShareGPT 下两条路径的 batch 构成不完全相同，MoE 的大 kernel 时间会随 batch 浮动 ±3%，所以 decode 的定量结论以 random_8192 w1（batch 8）和 random_512_c32（batch 32）两个受控窗口为准。

## 3. 收益点 A：Q/K RMSNorm 与 split 融合

### 3.1 图层变化

Qwen3 系列（Qwen3-30B-A3B-W8A8、Qwen3-8B-W8A8）的 attention 对 Q、K 各做一次 RMSNorm。vLLM 原始实现是 `qkv.split([q_size, kv_size, kv_size])` 取出 Q、K 视图，再 `q_norm(q.view(-1, head_dim))`。取出的视图行跨度是 5120（Qwen3-30B-A3B-W8A8）而不是 4096，不满足连续性要求，于是 default 路径每层实际执行：

```text
Contiguous_Slice   把 Q 从 QKV[tokens, 5120] 拷到连续的 [tokens, 32, 128]     读 16.0 MB + 写 16.0 MB
RmsNorm            aclnnRmsNorm：GetWorkspaceSize + Tiling + 启动             读 16.0 MB + 写 16.25 MB
Contiguous_Slice   K 同理                                                          读 2.0 MB + 写 2.0 MB
RmsNorm            K                                                               读 2.0 MB + 写 2.03 MB
```

Inductor 把 `split_with_sizes + view + contiguous + npu_rms_norm` 四个节点合成一个 kernel（名字 `triton_unk_fused_npu_rms_norm_split_with_sizes_view_0`，K 是 `_1`）。生成代码的核心部分（Qwen3-30B-A3B-W8A8，`output_code.py`）：

```python
tmp0 = tl.load(in_ptr0 + (r0 + 128*x0 + 5120*x1), ...)      # 直接按 QKV 的行跨度读 Q
_tmp4 = 累加 tmp0*tmp0                                        # 第一遍：平方和
tmp6 = tl.load(in_ptr0 + (r0 + 128*x0 + 5120*x1), ...)      # 第二遍：再读一次
tmp14 = tl.load(in_ptr1 + r0, ...)                            # weight[128]
tmp16 = tmp6 * rsqrt(tmp4/128 + 1e-6) * weight                # fp32 计算
tl.store(out_ptr1 + (r0 + 128*x0 + 4096*x1), tmp16, ...)     # 写到连续的 [tokens, 32, 128]
```

行跨度 5120、头数 32、头维 128 都是编译期常量，地址计算被常量折叠；数学计算（fp32 平方和、rsqrt、乘权重）与 aclnn `RmsNorm` 相同。生成代码里的来源标注是 `Original ATen: [aten.split_with_sizes, aten.view, npu.npu_rms_norm]`；`split_with_sizes` 和 `view` 本身只是视图，default 侧的 `Contiguous_Slice` 拷贝是为了满足 aclnn 输入连续性插入的。全部模型的对应关系汇总见第 13 节。

### 3.2 数据量与耗时

每层每次调用（2048 token）：

| | kernel 数 | 读 | 写 | 流量合计 | 耗时 |
|---|---|---:|---:|---:|---|
| Qwen3-30B-A3B-W8A8 default | 4 | Q 32.0 + K 4.0 = 36.0 MB | Q 32.25 + K 4.03 = 36.3 MB | 72.3 MB | 10.70 + 15.04 + 4.38 + 5.52 = 35.6 µs |
| Qwen3-30B-A3B-W8A8 Inductor | 2 | Q 32.0（读两遍）+ K 4.0 = 36.0 MB | Q 16.25 + K 2.03 = 18.3 MB | 54.3 MB（−25%） | 14.82 + 5.60 = 20.4 µs（−43%） |
| Qwen3-8B-W8A8 default | 4 | Q 32.0 + K 8.0 = 40.0 MB | Q 32.25 + K 4.06 = 36.3 MB | 76.3 MB | 10.57 + 14.99 + 5.21 + 7.11 = 37.9 µs |
| Qwen3-8B-W8A8 Inductor | 2 | Q 32.0 + K 8.0 = 40.0 MB | Q 16.25 + K 4.06 = 20.3 MB | 60.3 MB（−21%） | 15.39 + 7.07 = 22.5 µs（−41%） |

每一步：

| 场景 | default | Inductor | 变化 |
|---|---|---|---|
| Qwen3-30B-A3B-W8A8 prefill 2048 token，设备时间（48 层） | 1.71 ms | 0.98 ms | −0.73 ms |
| Qwen3-30B-A3B-W8A8 prefill，Host 时间 | `npu::npu_rms_norm` 97 次 × 83 µs = 8.28 ms（其中 `aclnnRmsNormGetWorkspaceSize` 每次 59 µs）；`aclnnContiguousGetWorkspaceSize` 96 次 × 47 µs = 4.56 ms；`Slice_Tiling` 192 次 × 12.5 µs = 2.40 ms | 96 次 Triton 启动（静态启动器，每次约 5–10 µs） | `npu_rms_norm` −8.28 ms/步，contiguous/Slice 的准备调用基本消失 |
| Qwen3-30B-A3B-W8A8 decode batch 8，每层 | Slice Q 4.68 + RmsNorm Q 5.47 + Slice K 2.63 + RmsNorm K 5.24 = 18.0 µs | Triton Q 4.15 + Triton K 3.35 = 7.5 µs | −10.5 µs，×48 层 = −0.50 ms/步（步长 −3.7%） |
| Qwen3-8B-W8A8 decode batch 8，每层 | 4.72 + 5.07 + 2.65 + 5.35 = 17.8 µs | 4.22 + 4.25 = 8.5 µs | −9.3 µs，×36 层 = −0.33 ms/步（步长 −3.0%） |

decode 下每次调用只搬 0.01–0.06 MB，省下的 10 µs 基本是 2 个 kernel 的固定开销（启动、流调度、尾部），不是带宽。

batch 32 的受控 decode 窗口见 3.3。

### 3.3 batch 32 decode（random_512_c32，窗口内 100% 为 FULL 步）

| 模型 | 步长 default → Inductor | kernel 时间/步 | kernel 数/步 | 收益点核对（每步） |
|---|---|---|---|---|
| Qwen3-30B-A3B-W8A8 | 10.47 → 10.39 ms（−0.7%） | 10.27 → 10.24 ms | 1036 → 941 | A：移除 `RmsNorm` −0.48 ms、`Slice` −0.38 ms，新增 Triton +0.38 ms，净 −0.48 ms（−4.7%）。同一窗口 MoE 的 `GroupedMatmul*` 比 default 多 0.36 ms（+8%–11%），是两条路径生成的 token 不同导致的专家路由差异，把步级数字抵消了 |
| Qwen3-8B-W8A8 | 8.98 → 8.70 ms（−3.2%） | 8.86 → 8.57 ms | 601 → 530 | A：移除 −0.63 ms，新增 +0.31 ms，净 −0.31 ms（−3.6%）；其余 kernel 两侧一致 |
| Qwen2.5-VL-7B-Instruct | 9.37 → 9.00 ms（−4.0%） | 8.63 → 8.21 ms | 635 → 552 | C：移除 `Slice` −0.48 ms、`ViewCopy` −0.37 ms，新增 Triton +0.27 ms、`Cast` +0.12 ms，净 −0.42 ms（−4.9%） |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | 11.95 → 11.74 ms（−1.8%） | 11.79 → 11.62 ms | 1476 → 1465 | 消失的小算子：`Slice` −0.24 ms、`Adds` −0.20 ms、`ZerosLike` −0.13 ms、`Index`/`Index_Slice` −0.06 ms、`Mul`/`Sigmoid` −0.08 ms，共 −0.70 ms；新增 Triton kernel +0.55 ms、`Cast` +0.03 ms；MoE kernel −0.10 ms 属波动 |
| Qwen3.8-27B-W8A8-TP2 | 17.35 → 17.23 ms（−0.6%） | 通信流与计算流重叠，不取和 | 2999 → 2982 | 消失的小算子共 −1.11 ms，新增 Triton kernel +0.98 ms、`Cast` +0.05 ms |

batch 32 下这些小 kernel 的单次耗时与 batch 8 基本相同（数据量仍然很小），收益仍是固定的 kernel 开销：Qwen3-30B-A3B-W8A8、Qwen3-8B-W8A8 每层少 2 个 kernel，Qwen2.5-VL-7B-Instruct 每层少 5 个。

逐层取中位步做序列对比（`analysis/sequences/*_decode_batch32.json`）：Qwen3-8B-W8A8 每层 −10.9 µs（35 层合计 −0.37 ms），Qwen2.5-VL-7B-Instruct 每层 −18.8 µs（25 层合计 −0.47 ms）。Qwen3-30B-A3B-W8A8 的中位步只有 −3.3 µs/层，是那一步的 MoE 路由恰好落在 Inductor 一侧更慢的分布上，以按算子汇总的 −0.48 ms 为准。

### 3.4 Qwen3.5 系列两个模型的 kernel 对应关系（按生成代码核对）

Inductor 在 `output_code.py` 的每个 kernel 调用点上方标注了被融合的原始算子（`Original ATen: [...]`），下表的对应关系以此为准；括号内是 Qwen3.6-35B-A3B-W8A8-MXFP8 decode batch 8 的每步次数。

| Triton kernel | 融合的原始算子 | kernel 实际做的事 | default 侧消失的 kernel |
|---|---|---|---|
| `triton_unk_fused_mul_sigmoid_view_0`（10） | `aten.view`、`aten.sigmoid`、`aten.mul` | `out = in0 * sigmoid(in1)` | `Mul` −10、`Sigmoid` −10 |
| `triton_unk_fused_index_3`（10） | `aten.index` | 按索引取 64 元素宽的行，负索引加 262144 回绕 | `Index` −10（`Index_Slice` −10 的融合点没有在标注里找到） |
| `triton_unk_fused_clone_split_2`、`_3`（30、29） | `aten.split`、`aten.clone` | 把 64 列宽张量的前 32 列、后 32 列各拷成连续张量 | `Slice` 类拷贝 |
| `triton_unk_fused__unsafe_view_clone_view_0`（30） | `aten.view`、`aten.clone`、`aten._unsafe_view` | 从 12288 列的 in_proj 输出里拷出前 4096 列（`[tokens, 32, 128]`） | `Slice` 类拷贝 |
| `triton_unk_fused_zeros_4`（29） | `aten.zeros` | 写零 | `ZerosLike` −30 |
| `triton_unk_fused_add_npu_add_rms_norm_1`（80） | `aten.add`、`npu.npu_add_rms_norm` | 对 2048 元素的向量做 `+1.0`（norm 的权重加一）；norm 本体仍是 aclnn kernel，两边都是 70 次/步 | `Adds_Add` 101 → 0（另外 21 次的融合点没有找到） |

Qwen3.8-27B-W8A8-TP2 是同一组：`fused_mul_npu_dynamic_quant_sigmoid_view_0`（来源标注含 `npu_dynamic_quant`，但 kernel 体只有 `mul` 和 `sigmoid`，`DynamicQuantV2` 两边都是 224 次/步）、`fused_index_3`、`fused_clone_split_1/2/3`（48 列宽拆成 24 + 24）、`fused__unsafe_view_clone_view_0`（从 8192 列里拷前 3072 列）、`fused_zeros_4`，以及三个只对参数向量做 `+1.0` 的 kernel：`fused_add_npu_add_rms_norm_dynamic_quant_1`（5120 元素，128 次/步）、`fused_add_2`（256 元素，32 次/步）；另有 1 次/步的 `fused_add_npu_dynamic_quant_npu_rms_norm_0`，是真正的 RMSNorm Triton 实现（平方和、rsqrt、乘权重，两个输出）。

这些 kernel 处理的都是小张量：`+1.0` 作用在 norm 的权重向量上，每层每步都要重算一遍，default 和 Inductor 都没有把它折叠掉；其余是对激活的 `sigmoid` 门控乘法、按索引取行、对切片视图的拷贝和写零。没有哪个融合碰到 GDN 的计算本身。

### 3.5 DeepSeek-V2-Lite：没有可融合的算子

DeepSeek-V2-Lite 不在最初的五个条目里，是事后补充的（prefill、decode batch 8、decode batch 32 三个窗口，两条路径）。它的 28 张 Inductor 编译图里只有 2 个 Triton kernel：每步 1 次的最后一个 RMSNorm（`triton_unk_fused_npu_rms_norm_1`，来源 `npu.npu_rms_norm`）和每步 1 次的 token id 类型转换（`triton_unk_fused__to_copy_0`，int64 → int32）。每层子图的 `call()` 里只有这几个直接调用的自定义算子：

```text
_C_ascend.npu_add_rms_norm_bias        输入 layernorm（加残差 + RMSNorm + bias 融合算子）
（MLA attention 在编译图之外执行）
vllm.moe_forward_shared                MoE + 共享专家
vllm.maybe_all_reduce_shared_expert / maybe_all_reduce_tensor_model_parallel
aten._foreach_add.List                  extern
_C_ascend.npu_add_rms_norm_bias        attention 之后的 layernorm
```

trace 证实两条路径的 kernel 流相同（decode batch 8，每步）：

| | default | Inductor |
|---|---|---|
| kernel 数 | 750 | 752 |
| `FusedInferAttentionScore` | 27 次，1.252 ms | 27 次，1.246 ms |
| `GroupedMatmulV5`（MoE 专家） | 52 次，3.028 ms | 52 次，3.023 ms |
| `MatMulV3` | 136 次，1.107 ms | 136 次，1.109 ms |
| `AddRmsNormBias` | 54 次，0.181 ms | 54 次，0.183 ms |
| `KvRmsNormRopeCache`、`RotaryPositionEmbedding`、`SwiGlu`、`MoeInitRoutingV3`、`MoeFinalizeRoutingV2` 等 | 全部相同次数、耗时相差 <3% | 同 |
| 最后一个 RMSNorm | `RmsNorm` 1 次，0.004 ms | Triton 1 次，0.005 ms；另多 1 个 `_to_copy_0` |
| 步长 | 7.559 ms | 7.569 ms（+0.1%） |

prefill 步（直接执行）1338 → 1339 个 kernel，全部算子次数相同，步长 67.5 → 66.9 ms（−0.9%），差别在 Host 空闲 14.3 → 13.8 ms。batch 32 的窗口步长 6.67 → 7.19 ms（+7.8%），但逐算子看只有 `GroupedMatmulV5` 不同（52 次，1.913 → 2.465 ms，+29%），这是专家路由分布不同造成的（两条路径生成的 token 不同），没有任何机制把它和 Inductor 联系起来；perf 批次里这个模型 QPS16/QPSinf 的吞吐加速比是 1.003/1.002、TPOT 1.002/0.999，也没有退化。

## 4. 收益点 B：MoE 输入的 clone 消除

### 4.1 图层变化

上游 vLLM 把 `vllm::moe_forward` 注册为 `mutates_args=["hidden_states"]` 的自定义算子。torch.compile 会把原地修改功能化：default（AscendCompiler）路径的生成代码走 `auto_functionalized_v2 → _generate_new_op_kwargs_from_bases → maybe_copy → clone_preserve_strides → aten::clone`，每层调用 MoE 前先复制一份 hidden_states，调用后再把结果接回。Inductor 的生成代码直接把同一个缓冲同时作为输入和输出：

```python
buf8 = torch.ops.vllm.moe_forward.default(buf5, buf5, None, None, arg10_1, 0)
```

整段生成代码里没有 `clone`、`contiguous`、`_to_copy`。

### 4.2 数据量与耗时（Qwen3-30B-A3B-W8A8，2048 token）

| | kernel | 流量 | 耗时 |
|---|---|---|---:|
| default 每层 | `TensorMove` 对 `[2048, 2048]` bf16 | 读 8.0 MB + 写 8.0 MB | 6.95 µs 设备；Host 侧 `aten::clone` 约 18 µs 加 Python 参数重建，`vllm::moe_forward` 每次调用 437 µs |
| Inductor 每层 | 无 | 0 | `vllm::moe_forward` 每次调用 387 µs |
| 每步（48 层） | | −768 MB | −0.33 ms 设备；−2.4 ms Host（`moe_forward` 21.0 → 18.6 ms/步），`aten::clone` 96 → 48 次/步 |

这一项只在 Host 受限的 prefill 步里体现为时间。Qwen3-30B-A3B-W8A8 的 2048-token prefill 步 default 有 21.2 ms 设备空闲，Inductor 降到 0.1 ms；贡献的 Host 项（每步）：`npu_rms_norm` −8.28 ms（收益点 A）、`moe_forward` −2.41 ms、`unified_attention_with_output` −1.25 ms、`npu_rotary_embedding` −1.14 ms、`aten::clone` −1.06 ms、`aten::view` −0.88 ms、`aten::copy_` −0.71 ms、`aten::empty` −0.44 ms、`split_with_sizes` −0.38 ms、`as_strided` −0.35 ms，`GetWorkspaceSize`/`Tiling` 合计 15.5 → 2.7 ms。设备和 Host 两部分合起来，步长 86.5 → 62.0 ms。

## 5. 收益点 C：MRoPE 切分与写回的拷贝重写

### 5.1 图层变化

vllm-ascend 的 `ops/rotary_embedding.py` 对 MRoPE 模型调用 `torch_npu.npu_mrope(positions.to(int64).contiguous(), query.contiguous(), key.contiguous(), cos_sin_cache.contiguous(), ...)`，然后把旋转后的 q、k 写回 qkv。Qwen2.5-VL-7B-Instruct 每层 default 路径实际执行的拷贝类 kernel：

```text
TensorMove   整个 QKV [2048, 4608] 的 clone，每层 4.3 次      读 18 + 写 18 MB，8.88 µs
Slice        Q 切出 [2048, 3584]，每层 2.2 次                 读 14 + 写 14 MB，8.24 µs
ViewCopy     新 Q 写回 QKV（功能化的 slice_scatter），2.2 次   读 18 + 14，写 18 MB，7.64 µs
Slice        K 切出 [2048, 512]，4.9 次                         读 4 + 写 4 MB，3.55 / 3.57 µs
ViewCopy     新 K 写回 QKV，2.2 次                              读 20，写 18 MB，3.52 µs
Slice        位置索引切片 [3, 2049] → [3, 2048]，1 次            4.36 µs
```

（另有 1 个 `TensorMove` 把 Q 拷成 `[2048, 28, 128]` 和 1 个 K 切片，两条路径里都有，不计入变化。）

Inductor 生成 4 个 Triton kernel：`triton_unk_fused_clone_npu_mrope_split_with_sizes_1`（从 QKV 读 Q：`x0 + 4608*x1`，写连续的 `x0 + 3584*x1`）、`_2`（读 K：`3584 + x0 + 4608*x1`，写 `x0 + 512*x1`）、`_0`（带运行时跨度的拷贝），以及 `triton_unk_fused_copy_split_with_sizes_3`（写回：整行读出 QKV，按列范围 `tl.where` 选择新 Q、新 K 或旧值，整行写回）。`RopeWithSinCosCacheV2`（`npu_mrope` 的设备 kernel）两边相同。来源标注：三个 `clone_npu_mrope_split_with_sizes_*` 是 `[aten.split_with_sizes, aten.clone, npu.npu_mrope]`，`copy_split_with_sizes_3/4` 是 `[aten.split_with_sizes, aten.copy]`。

### 5.2 数据量与耗时（Qwen2.5-VL-7B-Instruct，28 层）

| 场景 | default | Inductor | 变化 |
|---|---|---|---|
| prefill 2048 token，每层拷贝类 kernel | 约 11 个，约 103 µs，名义流量约 449 MB | 5 个，约 39.6 µs，约 98 MB | −63 µs（−61%），流量 −78% |
| prefill 每步 | 2.58 ms（另有 2 个不变的 kernel 0.51 ms） | 1.19 ms | −1.39 ms（步长 −1.5%） |
| prefill 每步 Host | `aten::clone` 252 次 3.39 ms、`aten::copy_` 488 次 4.60 ms、`aten::copy` 56 次、`slice_scatter` 56 次、`split_with_sizes` 140 次 | `aten::clone` 56 次 0.72 ms、`copy_` 237 次 2.70 ms，其余为 0 | Host 约 −9 ms/步；该步设备受限，Host 节省不体现为时间 |
| decode batch 8，每层 | 11 个 kernel 30.8 µs | 6 个 kernel 14.9 µs | −15.9 µs，×28 = −0.45 ms/步（步长 −2.5%） |

batch 32 见 3.3 的表。

## 6. Inductor 新增的开销

这些是对比里 Inductor 多出来的部分，量都不大，但解释了为什么收益点 A/C 的净效果小于移除量：

- **Qwen2.5-VL-7B-Instruct 每层新增 2 个 `Cast` kernel**（位置索引 int32 → int64，`in="3,2048"` 和 `in="4106"`），各 2.0–2.2 µs，decode 每步 +0.12 ms（约 1.4%）。default 里这个转换由 `Slice` 的 INT64 输入顺带完成。
- **Qwen2.5-VL-7B-Instruct 的 `clone_npu_mrope_split_*` 三个 kernel 对 load 做了 `.to(tl.float32)` 再写回 bf16**，纯搬运多了一次类型往返；11-27 的纯搬运修复只覆盖了 `copy_split_with_sizes_3`。
- **Qwen2.5-VL-7B-Instruct 的写回 kernel 整行读写**：`copy_split_with_sizes_3` 读 4608 列、写 4608 列，而只有 Q 3584 列和 K 512 列需要写，V 的 512 列被读一遍又原样写回（多约 11% 流量）。这是 11-27 报告里记录的遗留项。
- **收益点 A 的 Q kernel 读两遍**（先求平方和再归一化），大 token 数下流量只省 25% 而不是 50%。
- Qwen3-30B-A3B-W8A8、Qwen3-8B-W8A8 每步多 1 个 `triton_unk_fused__to_copy_0`（1.7 µs，最后一层 norm 的输出类型转换）。
- Qwen3.6-35B-A3B-W8A8-MXFP8、Qwen3.8-27B-W8A8-TP2：GDN 门控路径的 Triton kernel 在 prefill 形状下比被替换的原生算子慢（Qwen3.6-35B-A3B-W8A8-MXFP8，每步 8192 token）：`Mul` 34.6 + `Sigmoid` 12.3 µs → `fused_mul_sigmoid_view_0` 76 µs；`Index` 7.3 µs → `fused_index_3` 102 µs；`ZerosLike` 21 µs → `fused_zeros_4` 24 µs；in_proj 输出切片的 clone `_unsafe_view_clone_view_0` 56 µs。移除的原生小算子共 −5.3 ms/步，新增 Triton kernel 共 +5 ms 以上，prefill 步 kernel 时间 +3.7%。

## 7. 没有变化的部分

两条路径里以下 kernel 完全相同（同形状下每次调用耗时相差在 ±1–2% 内）：`QuantBatchMatmulV3`、`MatMulV3`、`GroupedMatmul`、`GroupedMatmulSwigluQuantV2`、`FusedInferAttentionScore`、`AddRmsNormBias`、`AddRmsNormQuant`、`SwiGlu`、`AscendQuantV2`、`DynamicQuantV2`、`MoeGatingTopK`、`MoeInitRoutingV3`、`MoeFinalizeRoutingV2`、`ScatterPaKvCache`、`_triton_rope`/`RopeWithSinCosCacheV2`、`Cumsum`、HCCL 通信 kernel。Qwen3.6-35B-A3B-W8A8-MXFP8 和 Qwen3.8-27B-W8A8-TP2 的 `RecurrentGatedDeltaRule`、`ChunkGatedDeltaRuleFwd*`、`CausalConv1d`、`l2norm_fwd_kernel2`、`split_qkv_rmsnorm_mrope_kernel` 也相同。没有发现任何常量折叠类的收益：`aten::arange`、`aten::repeat`、`aten::index_select` 等在两条路径里的次数一致。

Qwen3.6-35B-A3B-W8A8-MXFP8 和 Qwen3.8-27B-W8A8-TP2 混合步的主要 Host 开销是 `vllm::qwen_gdn_attention_core`（每次调用约 1.5 ms；Qwen3.6-35B-A3B-W8A8-MXFP8 每步 30 次共 45 ms，Qwen3.8-27B-W8A8-TP2 每个 2 秒窗口 384 次共 570 ms），两条路径完全一样。这是自定义算子边界内部的 Python 开销，Inductor 触及不到。

## 8. 与端到端数字的对应

端到端数字来自 perf_cap1024 批次及其补充复测（都在 `tests/20261128_perf_cap1024_SUMMARY.md`）：Qwen3-30B-A3B-W8A8、Qwen3-8B-W8A8 取 perf_cap1024 批次的 2 轮；其余三个模型取两个批次合计的轮数（Qwen3.6-35B-A3B-W8A8-MXFP8 3 轮，Qwen3.8-27B-W8A8-TP2 5 轮，Qwen2.5-VL-7B-Instruct 的 ShareGPT 负载 5 轮、随机负载 2 轮）。所有数字都是 Inductor 相对 default，箭头左 default、右 Inductor。

下面这张表一列一个模型，一行一个指标，分三组。profile 组是受控条件下两种步各快了多少（第 1 节的表）。压测组取自 ShareGPT QPS16，是把每个 token 的时间拆开的结果：TPOT 是一个请求从首 token 到末 token 之间所有引擎步的平均时长，不等于 decode 步，因为有新请求接入的步（下称混合步）要同时算 prefill，比纯 decode 步长得多；vllm bench serve 保存了逐请求的 ITL，ITL 的中位数就是纯 decode 步，ITL 的尖峰就是混合步（所有在跑的请求在同一时刻停顿，新请求的首 token 紧跟在停顿结束后出现）。端到端组是压测的加速比。所有数字都是 Inductor 相对 default，箭头左 default、右 Inductor。

| 指标 | Qwen3-30B-A3B-W8A8 | Qwen3-8B-W8A8 | Qwen2.5-VL-7B-Instruct | Qwen3.6-35B-A3B-W8A8-MXFP8 | Qwen3.8-27B-W8A8-TP2 |
|---|---|---|---|---|---|
| **profile** | | | | | |
| decode 步（batch 8） | −3.7% | −3.0% | −2.5% | −0.3% | −1.0% |
| prefill 步 | −28.4%（Host 受限） | −0.6% | −1.5% | +3.8% | −0.1% |
| **压测（ShareGPT QPS16）** | | | | | |
| decode 步（ITL 中位数） | 15.6 → 15.05 ms（−3.5%） | 7.85 → 7.54 ms（−4.0%） | 8.14 → 7.62 ms（−6.4%） | 15.7 → 15.6 ms（−0.7%） | 16.56 → 16.49 ms（−0.5%） |
| 混合步（单 prompt） | 19 → 20～22 ms | 14 → 14～15 ms | 32 → 32 ms | 51～52 → 47 ms | 234～258 → 231～252 ms |
| 混合步时间占比 | 14%～16% → 12%～15% | 18% → 17%～19% | 6%～7% → 2%～7% | 28% → 27% | 41%～43% → 39%～41% |
| **端到端** | | | | | |
| TPOT 加速比（QPS16） | 1.034（2 轮） | 1.032（2 轮） | 1.047（5 轮） | 1.034（3 轮） | 1.035（5 轮） |
| 随机 8192 负载：吞吐 / TTFT 加速比 | 1.053 / 1.080 | 1.025 / 0.979 | 1.038 / 0.948 | 1.009 / 0.999 | 1.007 / 0.976 |

压测组三行都取自 ShareGPT QPS16，每格是多轮的范围。读法是先看压测组的 decode 步，再看它下面的混合步两行，最后和 TPOT 那行对：

- **decode 步变快的三个模型。** Qwen3-30B-A3B-W8A8、Qwen3-8B-W8A8、Qwen2.5-VL-7B-Instruct 的压测 decode 步快 3.5%、4.0%、6.4%，TPOT 就是 +3.4%、+3.2%、+4.7%。收益就是 decode 步本身，来自收益点 A（前两个）和 C（Qwen2.5-VL-7B-Instruct）。
- **decode 步没变、混合步变了的两个模型。** Qwen3.6-35B-A3B-W8A8-MXFP8 和 Qwen3.8-27B-W8A8-TP2 的 decode 步在 profile 里和压测里都在 ±1% 内，TPOT 却有 +3.4%、+3.5%。混合步时间占比那一行给出了原因：它们一轮压测有 28% 和 40% 的时间花在混合步上，其余模型不到 20%。Qwen3.6-35B-A3B-W8A8-MXFP8 的收益在混合步那一行，从 51～52 ms 降到 47 ms；Qwen3.8-27B-W8A8-TP2 单步时长没变，收益在混合步的总时间上（每轮少 0.2～2.7 s）。
- **profile 的 decode 步和压测的 decode 步对不上的时候，是步的形状不同。** Qwen2.5-VL-7B-Instruct 在 profile 里是 −2.5%，在压测里是 −6.4%：profile 量的是 batch 8、上下文 8K 的 decode 步，attention 占比大，每层固定节省的 16 µs 占比就小；压测里 batch 接近 32 的上限、上下文短，同样的节省占比更大。
- **prefill 步那一行只对一个模型有意义。** Qwen3-30B-A3B-W8A8 的 prefill 步快 28.4%（Host 受限），对应的随机 8192 负载 TTFT +8.0%、吞吐 +5.3%；prefill 只占那个负载总时间的一部分，所以端到端没有 28%。其余模型 prefill 步的变化不超过 4%，随机 8192 负载的 TTFT 和吞吐也都没有超过 6% 的变化。

数字的来源：profile 两行来自第 1 节的表；压测三行来自逐请求 ITL（脚本和结果见第 12 节），decode 步取 ITL 中位数，混合步取一步只接入 1 个 prompt 的步的中位数，这样两条路径比的是同一种步；TPOT 加速比是各轮均值，括号内是轮数；随机 8192 负载是 8192 输入、1024 输出、8 并发。

**Qwen2.5-VL-7B-Instruct 的 decode 步收益对得上收益点 C。** 收益点 C 每层省约 16 µs，28 层合计 0.45 ms，与压测里 ITL 中位数的差值（0.52 ms）相符。

**Qwen3.6-35B-A3B-W8A8-MXFP8：decode 步没有变化，收益来自混合步。** 混合步是固定代价：一步接入 1 个、2 个或 3 个 prompt，时长都一样。default 是 50～52 ms，Inductor 是 46～47 ms，3 轮 × 2 个负载共 6 组数据全部如此，两条路径的混合步步数相同。

- ShareGPT QPS16：混合步总时长每轮少 0.7～0.9 s，折合每个 token 约 0.5 ms，加上 decode 步的 −0.7%，与 TPOT 的差值（0.56～0.68 ms）相符。
- ShareGPT QPS4：混合步贡献每个 token 0.2～0.3 ms，decode 步快 2% 再贡献 0.2～0.3 ms，合计与 TPOT 的差值（0.4～0.8 ms）相符。

现有 profile 看不到这 4～5 ms 的来源。两个 ShareGPT 窗口里的混合步（两条路径各 12 步和 4 步）都是 62～65 ms，Host 调用结构逐项相同：`vllm::qwen_gdn_attention_core` 每步 30 次约 41 ms，`aclmdlRIExecuteAsync` 41 次，launch 约 740 次；device 时间也相同（29～32 ms）。开着 profiler 时两条路径一样快，说明这个差别要么被 profiler 的额外开销盖住了，要么在 profiler 没有覆盖的地方（比如调度器处理新请求的那一段）。现有数据分不出来。

**Qwen3.8-27B-W8A8-TP2：decode 步没变，收益来自混合步的数量和时长，但机制不直接。** 混合步每步约 250 ms，接入 1 个到 4 个 prompt 都一样，是固定代价。profile 里这类步 device 只忙 63 ms、空闲约 200 ms（每步约 650 次 aclnn 调用、1150 次 launch），是 Host 受限的步；TPOT 里约 40% 来自这些步。

五轮里 Inductor 轨道花在混合步上的总时间都更少（少 1%～13%），来源有两种：

- `_03` 两轮：混合步数相同，每步更短（单 prompt 步 258 → 232、234 → 231 ms）；
- `_08` 三轮：混合步少 6～7 次，一步接入的 prompt 更多。

profile 的窗口里（两条路径分别 6 步和 4 步，组成不同）没有看到步长变短（259 对 299 ms），样本太少，不足以判断。所以这个收益不是 decode kernel 变快，而是 Host 受限的 prefill 步在数量和时长上的小变化；如果 `qwen_gdn_attention_core` 的 Host 开销被修掉，这部分收益大概率随之消失。

**TTFT 为什么比 TPOT 改善得多。** QPS16 上三个模型都到了 `max_num_seqs` = 32 的上限。Qwen2.5-VL-7B-Instruct 的服务日志里是 `Running: 32 reqs, Waiting: 104 reqs`；按到达率 × 256 token × TPOT 估算，三个模型需要的并发分别是 39、76、107，都超过 32，请求必须排队。这时 TTFT 主要是排队时间：服务时间快 5%，每个请求占用槽位的时间就短 5%，排队时间会超线性地下降。因此 QPS16 上 TTFT 的改善幅度由排队决定，与 prefill 步的降幅没有直接关系。

没有排队的负载上，TTFT 的改善就和混合步一致：Qwen3.6-35B-A3B-W8A8-MXFP8 的 ShareGPT QPS4 并发约 15，TTFT 从 82 ms 降到 75 ms（−9.5%），对应混合步从 50～52 ms 降到 46～47 ms。

Qwen3-30B-A3B-W8A8 的 8192 负载 TTFT +8%、吞吐 +5.3%，对应 prefill 步的 −28%；prefill 只占该负载总时间的一部分，所以步长的降幅比端到端大。

**未解决的问题。** 现有数据回答不了两件事：Qwen3.6-35B-A3B-W8A8-MXFP8 混合步里那 4～5 ms 出在哪一段；Qwen3.8-27B-W8A8-TP2 混合步的时长是否真的变短。要回答，需要专门采混合步：固定组成的步（例如 32 路 decode 加 1 个固定长度的 prompt），两条路径各采几十步，同时记录不开 profiler 时的步长。

## 9. 泛用性评估

| 收益点 | 适用条件 | 已验证 | 不适用的原因 |
|---|---|---|---|
| A. Q/K RMSNorm 与 split 融合 | 模型有 QK-norm，且在 vLLM 里以 `split → contiguous → npu_rms_norm` 实现，vllm-ascend 没有为它注册融合算子 | Qwen3-30B-A3B-W8A8（MoE）、Qwen3-8B-W8A8（dense），W8A8 量化；prefill 每层 −15 µs，decode 每层 −10 µs | Qwen2.5-VL-7B-Instruct 没有 QK-norm；Qwen3.6-35B-A3B-W8A8-MXFP8、Qwen3.8-27B-W8A8-TP2 在 default 里已经用 `triton_split_qkv_rmsnorm_mrope` 融合，无对象可融 |
| B. MoE 输入 clone 消除 | MoE 层走上游 `vllm::moe_forward`（声明 `mutates_args`），且 prefill 步是 Host 受限的 | Qwen3-30B-A3B-W8A8：每层少一次 `[tokens, 2048]` 的读写和约 50 µs Host；8192 负载 TTFT +8% | Qwen3-8B-W8A8、Qwen2.5-VL-7B-Instruct、Qwen3.8-27B-W8A8-TP2 是 dense 模型没有 MoE；Qwen3.6-35B-A3B-W8A8-MXFP8 走 `moe_forward_shared`，profile 里未见对应的 hidden_states clone；Host 不受限的 prefill 步里只省设备时间 0.33 ms |
| C. MRoPE 切分/写回重写 | MRoPE 模型，vllm-ascend 用 `npu_mrope` 封装（含 `contiguous` 和写回） | Qwen2.5-VL-7B-Instruct：prefill 每层 −63 µs、名义流量 −78%，decode 每层 −16 µs | Qwen3.6-35B-A3B-W8A8-MXFP8 的 MRoPE 已并入 `triton_split_qkv_rmsnorm_mrope`；非 MRoPE 模型没有这段切分 |
| GDN 门控路径的 Triton 替换 | Qwen3.5、Qwen3.6、Qwen3.8 系列（线性注意力层） | Qwen3.6-35B-A3B-W8A8-MXFP8、Qwen3.8-27B-W8A8-TP2：decode −0.3% 到 −1.8%，prefill +3.8% 到 −0.1%，净效果接近 0 | 不构成收益点；prefill 形状下 `fused_mul_sigmoid_view`、`fused_index`、切片 clone 的 Triton kernel 比原生算子慢 |
| （无）DeepSeek-V2-Lite | 整层都是 vllm-ascend 的自定义算子（MLA attention 整体、`moe_forward_shared`、`npu_add_rms_norm_bias`） | 两条路径 kernel 流相同，decode batch 8 步长 +0.1%，prefill −0.9% | 编译图里没有可融合的算子，Inductor 只生成了最后一个 RMSNorm 和一个类型转换两个 Triton kernel |

量级上，收益点 A 和 C 在 decode 里每层只省 10–16 µs，对应 step 时间 −2.5% 到 −3.7%，与这些模型 1%–5% 的端到端收益一致。收益点 B 在 Host 受限的 prefill 里能把步长缩短 28%，但它依赖的是 default 路径 Host 开销过大这一前提；prefill 步本身设备受限的模型（Qwen3-8B-W8A8、Qwen2.5-VL-7B-Instruct、Qwen3.6-35B-A3B-W8A8-MXFP8、Qwen3.8-27B-W8A8-TP2）看不到这部分。

## 10. 综合判断：Inductor 的作用范围和剩余的优化空间

把六个模型放在一起看，可以得到三条判断。

**第一，Inductor 这次没有带来计算 kernel 层面的优化。** GEMM、attention、MoE、HCCL 和 vllm-ascend 的各类融合自定义算子在两条路径里完全相同，也没有张量级的常量折叠（第 7 节）。它做的事只有两类：把自定义算子之间的 pointwise 和数据搬运合成 Triton kernel（收益点 A、C，以及 3.4 节里 Qwen3.5 一族的那组 kernel），以及去掉 `mutates_args` 自定义算子前面的 auto-functionalization clone（收益点 B）。

**第二，能有多少收益，取决于编译图里还剩多少普通算子，不取决于模型新旧。** vllm-ascend 已经把 Qwen3.5、Qwen3.6、Qwen3.8 一族的 split + QK-norm + MRoPE 做成了一个自定义算子，把 DeepSeek-V2-Lite 的每一层都做成了自定义算子，Inductor 能动的只剩小张量上的 `+1.0`、split/clone、index 这些，净效果接近 0；Qwen3 系列和 Qwen2.5-VL-7B-Instruct 的 QK-norm、MRoPE 拷贝还是普通算子，才有收益点 A 和 C。按模型新旧去推断会推错——Qwen3.6-35B-A3B-W8A8-MXFP8 比 Qwen3-30B-A3B-W8A8 新，但被 vllm-ascend 融合的是前者；按生成代码里 Triton kernel 的数量和来源标注去判断才可靠（第 13.2 节）。

**第三，收益的量级小，而且主要来自 Host 开销，不是算子融合带来的计算提速。** Qwen3 系列和 Qwen2.5-VL-7B-Instruct 的 decode 步只快 3%–4%，端到端 1%–6%；最大的数字是 Qwen3-30B-A3B-W8A8 的 prefill 步 −28%，来自 aclnn 调用链和 MoE 前 clone 的 Host 开销，只在 Host 受限的步里体现。Qwen3.6-35B-A3B-W8A8-MXFP8 和 Qwen3.8-27B-W8A8-TP2 的端到端收益落在另一类 Host 受限的步上：带 prefill 的混合步；它们的 decode 步没有变化（第 8 节）。QK-norm 融合本身在 2048 token 的 prefill 里每层只省 15 µs。

“新模型已经被充分优化”这个说法不准确。下面这些是 default 和 Inductor 都没优化的部分：

- 每层每步重算 norm 权重的 `+1.0`（Qwen3.6-35B-A3B-W8A8-MXFP8 每步 80 个 kernel，Qwen3.8-27B-W8A8-TP2 每步 160 个），两条路径都在算，可以在加载时折叠掉；
- GDN 混合步的 Host 大头 `vllm::qwen_gdn_attention_core`（每次调用约 1.5 ms），是自定义算子封装内部的 Python 开销，Inductor 碰不到；
- Inductor 自己的 Triton 替换在 prefill 形状下比原生算子慢（`Mul`+`Sigmoid` 76 vs 47 µs，`Index` 102 vs 7 µs），这是 triton_experimental 代码生成或调优的问题，不是没有空间；
- Qwen2.5-VL-7B-Instruct 多出来的 `Cast` 和 clone kernel 里的 fp32 往返（第 6 节）。

反过来看，default 路径也有明显可以改的地方：Qwen3 系列的 QK-norm 可以像 Qwen3.5 一族那样在 vllm-ascend 里做成融合算子；`moe_forward` 前面的 clone 是纯粹的浪费。这两项做完，default 和 Inductor 的差距会进一步缩小。

一句话：Inductor 这次只清理了自定义算子之间的缝隙，缝隙大的模型有一点收益，缝隙小的模型没有；剩下真正的优化空间在 vllm-ascend 的自定义算子封装和 triton_experimental 的 kernel 质量上，不在“再融几个算子”上。

## 11. 局限

- 每个窗口只采一次，2 秒；profile 本身有开销，Host 侧数字（尤其 Host 受限的 Qwen3-30B-A3B-W8A8 prefill）只用于解释机制，不用于计算端到端收益。Qwen3-30B-A3B-W8A8、Qwen3-8B-W8A8、Qwen2.5-VL-7B-Instruct 的 prefill 步每步 2048 token，Qwen3.6-35B-A3B-W8A8-MXFP8、Qwen3.8-27B-W8A8-TP2 的每步 8192 token（取决于各自的最大批 token 配置），第 3–5 节每层的字节数按 2048 token 给出。
- 第一波 ShareGPT 的第二个窗口落在导出阻塞后的积压期，已排除在 decode 结论之外。
- 混合步（PIECEWISE）的 token 数每步不同，同形状分桶后两条路径差异仍在 ±10%–20% 间波动，所以混合步的定量结论取自压测的逐请求 ITL，不取自 profile。
- Qwen3.6-35B-A3B-W8A8-MXFP8 混合步里 4～5 ms 的差别在 profile 里看不到（开着 profiler 时两条路径步长相同、Host 调用结构相同），Qwen3.8-27B-W8A8-TP2 混合步的时长是否变短也判断不了（每条路径只有 4～6 步）；需要专门采固定组成的混合步（见第 8 节）。
- MoE 模型的 `GroupedMatmul*` 时间随专家路由分布浮动，batch 32 的 Qwen3-30B-A3B-W8A8 窗口里两条路径相差 8%–11%；这类模型以按算子汇总的数字为准，步级数字只作参考。
- Qwen3.8-27B-W8A8-TP2 的通信流与计算流并行，kernel 时间之和大于步长，只用了步长和逐算子数字。
- Qwen3.8-27B-W8A8-TP2 的 profile 是离线解析出来的（在线解析在守护进程里失败），与在线解析的字段一致，但没有在线解析时的 `logs/` 目录。

## 12. 文件位置

| 内容 | 路径 |
|---|---|
| 服务器结果（含 cache 和 `PROF_*` 原始数据） | `/home/z00896543/validation/214build_20261120_1546/results/profile_gain_points_20261128_01/`（主采集）、`..._01_c32/`（batch 32 补充） |
| 本地 profiling 文件 | `profilling/20261128_115214_inductor_gain_points_profile/main/`（主采集）和 `.../c32/`（batch 32 补充采集），布局相同：每个条目 `<模型>/<路径>/run/` 下有 `summary.json`、`server.json`（请求与实际编译配置）、`server.log`、`profile/<rank>_<时间>_ascend_pt/ASCEND_PROFILER_OUTPUT/`（`trace_view.json`、`kernel_details.csv`、`op_statistic.csv`、`api_statistic.csv`、`step_trace_time.csv`）；`main/logs/` 是闸门与解析日志 |
| 分析结果 | `main/analysis/`：`class_comparison.csv`、`step_classes.csv`、`window_summary.csv`、`operators_*.csv`、`class_operators_*.csv`、`class_host_*.csv`、`steps_*.csv`、`shapes/*.csv`（含形状与字节数）、`sequences/*.json`（逐层序列对比）、`analysis_27b_TP2/`（Qwen3.8-27B-W8A8-TP2 的分步对比）、`analysis_DeepSeek-V2-Lite/`（DeepSeek-V2-Lite 的分步对比）；`c32/analysis/` 是 batch 32 窗口的同类文件 |
| 生成代码 | `profilling/20261128_115214_inductor_gain_points_profile/generated_code/<模型>/inductor/cache/vllm_cache/torch_compile_cache/.../output_code.py`（Inductor 缓存里的生成代码，共 108 个文件） |
| 采集与分析脚本快照 | `profilling/20261128_115214_inductor_gain_points_profile/scripts_snapshot/`，工作副本在 `server-scripts/benchmark-diagnosis/20261128_profile_gain_points/` |
| 端到端补充复测结果 | `server-results/benchmark/20261128_perf_cap1024_recheck_08/`、`server-results/benchmark/20261128_perf_cap1024_recheck_10/`（不含 cache）；结论见 `tests/20261128_perf_cap1024_SUMMARY.md` 的"补充复测"一节 |
| TPOT 拆分（纯 decode 步与混合步） | 脚本 `server-scripts/benchmark-diagnosis/20261128_step_decomposition/step_decomposition.py`，结果 `server-results/benchmark/20261128_step_decomposition.md`；输入是各批次结果目录里 `vllm bench serve` 保存的逐请求 ITL |
| TPOT 拆分（纯 decode 步与混合步） | 脚本 `server-scripts/benchmark-diagnosis/20261128_step_decomposition/step_decomposition.py`，结果 `server-results/benchmark/20261128_step_decomposition.md`；输入是各批次结果目录里 `vllm bench serve` 保存的逐请求 ITL |

## 13. 附录：六个模型的融合算子与原始算子对应关系，以及查找方法

### 13.1 对应关系汇总

下表的“融合的原始算子”一列来自 Inductor 生成代码里的来源标注（`Original ATen`），"实际计算"来自 kernel 体，“default 侧消失的 kernel”来自 trace 的逐算子统计（`class_operators_*.csv`）。kernel 名字里的 `triton_unk_fused_` 前缀省略。

**Qwen3-30B-A3B-W8A8、Qwen3-8B-W8A8**（结构相同，括号内为每步次数）

| Triton kernel | 融合的原始算子 | 实际计算 | default 侧消失的 kernel |
|---|---|---|---|
| `npu_rms_norm_split_with_sizes_view_0`（每层 1 次） | `aten.split_with_sizes`、`aten.view`、`npu.npu_rms_norm` | 按行跨度 5120（30B）/ 6144（8B）直接从 QKV 投影输出读 Q，fp32 两遍算 RMSNorm，写到连续的 `[tokens, 32, 128]` | `Contiguous_Slice`（Q 的拷贝）、`RmsNorm`（Q） |
| `npu_rms_norm_split_with_sizes_view_1`（每层 1 次） | 同上 | 同上，对 K（4 / 8 个头 × 128） | `Contiguous_Slice`（K）、`RmsNorm`（K） |
| `npu_rms_norm_split_with_sizes_view_2`、`_3`（各 1 次） | 同上 | 第一层的 Q、K 归一化（输入缓冲不同） | 同上 |
| `npu_rms_norm_1`（1 次） | `npu.npu_rms_norm` | 最后一层之后的 RMSNorm，Triton 实现 | `RmsNorm`（最后一个） |
| `_to_copy_0`（1 次） | `aten._to_copy` | 输入 embedding 的类型转换 | （default 里由其他算子顺带完成） |

**Qwen2.5-VL-7B-Instruct**

| Triton kernel | 融合的原始算子 | 实际计算 | default 侧消失的 kernel |
|---|---|---|---|
| `clone_npu_mrope_split_with_sizes_1`（每层 1 次） | `aten.split_with_sizes`、`aten.clone`、`npu.npu_mrope` | 从 QKV `[tokens, 4608]` 拷出 Q（前 3584 列）成连续张量 | `InplaceCopy_Slice`（Q 切片拷贝） |
| `clone_npu_mrope_split_with_sizes_2`（每层 1 次） | 同上 | 拷出 K（偏移 3584 的 512 列） | `InplaceCopy_Slice`（K） |
| `clone_npu_mrope_split_with_sizes_0`（每层 1 次） | 同上 | 带运行时跨度的拷贝（MRoPE 的另一个输入） | `TensorMove` / `Slice` |
| `clone_npu_mrope_split_with_sizes_3`（1 次） | 同上 | 第一层的同类拷贝 | 同上 |
| `copy_split_with_sizes_3`（每层 1 次）、`_4`（1 次） | `aten.split_with_sizes`、`aten.copy` | 把旋转后的 q、k 写回 QKV：整行读出，按列范围 `tl.where` 选新值或旧值，整行写回 | `ViewCopy` ×2（q、k 写回）及整行的 `TensorMove` clone |
| `npu_rms_norm_0`（1 次） | `npu.npu_rms_norm` | 最后一层之后的 RMSNorm，Triton 实现 | `RmsNorm` |

`npu_mrope` 的设备 kernel `RopeWithSinCosCacheV2` 两条路径相同，不在表内。

**Qwen3.6-35B-A3B-W8A8-MXFP8**（见 3.4）

| Triton kernel | 融合的原始算子 | 实际计算 | default 侧消失的 kernel |
|---|---|---|---|
| `fused_mul_sigmoid_view_0`（10） | `aten.view`、`aten.sigmoid`、`aten.mul` | `in0 * sigmoid(in1)` | `Mul`、`Sigmoid` 各 10 次 |
| `fused_index_3`（10） | `aten.index` | 按索引取 64 元素宽的行，负索引加 262144 回绕 | `Index` 10 次 |
| `fused_clone_split_2`、`_3`（30、29） | `aten.split`、`aten.clone` | 64 列宽张量的前 32 列、后 32 列各拷成连续张量 | `Slice` 类拷贝 |
| `fused__unsafe_view_clone_view_0`（30） | `aten.view`、`aten.clone`、`aten._unsafe_view` | 从 12288 列的 in_proj 输出拷出前 4096 列 | `Slice` 类拷贝 |
| `fused_zeros_4`（29） | `aten.zeros` | 写零 | `ZerosLike` 30 次 |
| `fused_add_npu_add_rms_norm_1`（80） | `aten.add`、`npu.npu_add_rms_norm` | 对 2048 元素的向量做 `+1.0`（norm 权重加一）；norm 本体仍是 aclnn kernel | `Adds_Add` 101 次（其中 21 次的融合点未找到） |

**Qwen3.8-27B-W8A8-TP2**

| Triton kernel | 融合的原始算子 | 实际计算 | default 侧消失的 kernel |
|---|---|---|---|
| `fused_mul_npu_dynamic_quant_sigmoid_view_0`（16） | `aten.view`、`aten.sigmoid`、`aten.mul`、`npu.npu_dynamic_quant` | 只有 `in0 * sigmoid(in1)`；`DynamicQuantV2` 两边都是 224 次 | `Mul`、`Sigmoid` |
| `fused_index_3`（16） | `aten.index` | 同上 | `Index`、`Index_Slice` |
| `fused_clone_split_1`、`_2`、`_3`（约 47） | `aten.split`、`aten.clone` | 48 列宽张量拆成 24 + 24 拷贝 | `Slice` 类拷贝 |
| `fused__unsafe_view_clone_view_0`（48） | `aten.view`、`aten.clone`、`aten._unsafe_view` | 从 8192 列拷出前 3072 列 | `Slice` 类拷贝 |
| `fused_zeros_4`（47） | `aten.zeros` | 写零 | `ZerosLike` |
| `fused_add_npu_add_rms_norm_dynamic_quant_1`（128） | `aten.add`、`npu.npu_add_rms_norm_dynamic_quant` | `[5120] + 1.0` | `Adds_Add` |
| `fused_add_2`（32） | `aten.add` | `[256] + 1.0` | `Adds_Add` |
| `fused_add_npu_dynamic_quant_npu_rms_norm_0`（1） | `npu.npu_rms_norm`、`aten.add`、`npu.npu_dynamic_quant` | RMSNorm 的 Triton 实现（平方和、rsqrt、乘权重，两个输出） | `RmsNorm`（最后一个） |

**DeepSeek-V2-Lite**（28 张编译图，只有这 2 个 Triton kernel；其余全部是自定义算子直接调用，见 3.5）

| Triton kernel | 融合的原始算子 | 实际计算 | default 侧消失的 kernel |
|---|---|---|---|
| `npu_rms_norm_1`（1 次/步） | `npu.npu_rms_norm` | 最后一个 RMSNorm 的 Triton 实现（`[tokens, 2048]`，两遍读） | `RmsNorm` 1 次 |
| `_to_copy_0`（1 次/步） | `aten._to_copy` | token id int64 → int32 | （default 里由其他算子顺带完成） |

### 13.2 怎么找

1. **生成代码的位置。** 每个条目的 Inductor 缓存目录下：`<模型>/inductor/cache/vllm_cache/torch_compile_cache/<图哈希>/rank_0_0/inductor_cache/<两位前缀>/<哈希>.debug/output_code.py`。一个文件对应一张编译出来的图：30B 有 49 个文件（attention 把整图切成逐层子图，加首尾两段），8B 和 VL 各 3 个，35B-A3B 41 个，27B 12 个。本地归档在 `generated_code/<模型>/` 下，路径结构相同。
2. **打开 `output_code.py` 看三样东西。** 文件上半部分是 Triton kernel 的定义（`def triton_unk_fused_<算子名>_<编号>`，函数体就是 Triton 源码）；下半部分 `def call(self, args)` 是这张图的执行顺序。`call()` 里每个算子调用上方都有一行 `# Topologically Sorted Source Nodes: [...], Original ATen: [...]`，`Original ATen` 列出的就是这个 kernel 吸收的原始算子。
3. **调用行给出缓冲和尺寸。** 形如 `triton_unk_fused_xxx.run(in0, in1, out0, ..., 2048, stream=...)`：前面的参数是输入输出缓冲，数字是元素数——常量（如 `2048`、`5120`）说明是对固定长度向量的操作，符号（如 `s59`）是 token 数之类的运行期尺寸。
4. **kernel 体给出读写和计算。** `tl.load(in_ptrN + (地址表达式))` / `tl.store(...)` 里的跨度说明读的是哪块内存（例如 `5120*x1` 就是 QKV 投影输出的行跨度，说明直接从 QKV 读 Q）；`rsqrt`、`sigmoid`、乘加是真正的计算；`.to(tl.float32)` 是类型提升；`tl.full(..., 1.0, ...)` 是常量。
5. **和 default 侧对上。** default 路径没有 `output_code.py`，但它的设备 kernel 名字带有原始算子的信息：`aclnnAdds_AddAiCore_Add` 是 `aten.add`，`aclnnContiguous_SliceAiCore_Slice` 是切片后的连续拷贝，`aclnnInplaceZero_ZerosLikeAiCore_ZerosLike` 是 `zeros_like`，`RmsNorm` 是 `npu_rms_norm`，`InplaceCopy_Slice` / `ViewCopy` / `TensorMove` 是各类拷贝。两条路径逐算子的每步次数和耗时在 `class_operators_*.csv` 里（由 `analyze_gain_points.py` 读 `trace_view.json` 生成），Inductor 的 Triton kernel 在 trace 里的名字和 `output_code.py` 里的完全一样，这是两边的关联键：看哪个 kernel 消失、哪个出现、次数是否对得上（要乘以层数）。
6. **现成脚本。** `scripts_snapshot/fused_provenance.py <generated_code/模型目录> <kernel 名正则>`：打印每个 kernel 的来源标注、调用行和读写/计算语句；`show_code.py`、`kernels_compact.py`：列出文件里的 kernel 集合、打印 kernel 体；`analyze_gain_points.py`：生成 `class_operators_*.csv`。

需要注意的几点：kernel 名字是把融合组里的算子名拼起来的，融合组里的自定义算子（`npu.*`、`vllm.*`）不会被展开，仍然以 aclnn kernel 的形式单独调用，所以名字里有的算子不一定在这个 kernel 里计算（例如 `fused_add_npu_add_rms_norm_1` 只有加法，`fused_mul_npu_dynamic_quant_sigmoid_view_0` 没有量化）；编号 `_0`、`_1` 是每张图自己的；同一个 kernel 名字会在很多文件里各定义一份，形状随捕获尺寸变化；`kernel_details.csv` 里 Triton kernel 的形状是 `N/A`，尺寸只能从调用行看。
