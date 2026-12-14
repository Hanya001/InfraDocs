# RMSNorm 与 sigmoid 精度修复后的五模型精度和性能

- 日期：2026-12-08 至 2026-12-09
- 环境：a5-25，容器 `inductor_cann930b1_z00896543_20261128_1110`，CANN 9.3.0-beta.1，torch 2.13.0+cpu，vLLM 0.33.0，torch_npu `2.13.0.post1+git6f34428`
- 模型：Qwen3-0.6B、Qwen2.5-VL-7B-Instruct、Qwen3-30B-A3B-W8A8、Qwen3.8-27B、Qwen3.6-35B-A3B-W4A8-MXFP，均为 TP1
- 精度对照：eager 对 Inductor。性能对照：default 对 Inductor

## 1. 结论

### 1.1 精度

| 模型 | PR 前 3 token 通过 | 完整 1024-token 相同 | 最大 logprob 绝对差 |
|---|---:|---:|---:|
| Qwen3-0.6B | 8/8 | 8/8 | 0 |
| Qwen2.5-VL-7B-Instruct | 8/8 | 8/8 | 0 |
| Qwen3-30B-A3B-W8A8 | 0/8 | 0/8 | 3.124899 |
| Qwen3.8-27B | 8/8 | 8/8 | 0 |
| Qwen3.6-35B-A3B-W4A8-MXFP | 8/8 | 8/8 | 0 |

两项修复针对 RMSNorm 分解和 sigmoid 中间舍入。30B-A3B-W8A8 还保留静态 NormQuant 融合，它的 0/8 来自这项未处理的差异，不是两项修复无效。其余四个模型两项修复后完整 token 序列相同、logprob 差 0。27B 原始 Inductor 为 PR 前 3 token 7/8、完整 1024-token 3/8。

### 1.2 性能

在线每个模型 2 轮，离线 3 到 4 轮。27B 的在线四种负载都在并发上限 256 下；其余四个模型的 QPSinf 在 256 下，QPS4、QPS16 和随机 8192/1024 在 128 下（随机 8192/1024 另有 256 下的一行）。每个单元格是该模型这一列所有负载、所有轮次的加速比最小值到最大值，单位是相对 default 的变化百分比，正数表示 Inductor 更快。

| 模型 | 在线吞吐 | 在线 TPOT | 在线 TTFT | 离线 latency avg | 离线 throughput | 判定 |
|---|---:|---:|---:|---:|---:|---|
| Qwen3.8-27B | -0.3%～+0.7% | -0.3%～+2.5% | -6.0%～+4.2% | 0.0%～+1.4% | -6.9%～+1.4% | 持平 |
| Qwen3.6-35B-A3B-W4A8-MXFP | +0.1%～+4.5% | -1.3%～+2.7% | -4.7%～+60.9% | +0.8%～+1.8% | +0.2%～+14.8% | 小幅正收益，稳定 |
| Qwen2.5-VL-7B-Instruct | +0.2%～+5.2% | +3.4%～+9.0% | -3.3%～+15.5% | +3.0%～+17.1% | -31.1%～+6.8% | 正收益，稳定 |
| Qwen3-30B-A3B-W8A8 | -5.7%～+6.3% | -20.6%～+4.1% | -28.9%～+45.0% | -5.2%～-3.6% | -3.4%～-3.0% | **稳定回退** |
| Qwen3-0.6B | -2.2%～+8.1% | -13.2%～+6.9% | -18.0%～+21.5% | -1.7%～+37.9% | -13.3%～+8.0% | 实例波动大于路径差异 |

- 27B：在线吞吐在 -0.3%～+0.7% 之间，是持平。decode 单步快 0.5%～1.1%，首 token 慢 0.1%～1.2%，两者相抵。
- 35B：在线吞吐全部为正，+0.1%～+4.5%。收益落在 prefill 阶段（首 token 最多快 21.6%），decode 单步的变化不到 2.2%。QPS16 和 QPSinf 的 TTFT 两轮之间相差 49% 和 32%，这个指标在它上面不稳定。
- VL：在线收益最明显也最稳，吞吐 +0.2%～+5.2%，TPOT +3.4%～+9.0%，来自 decode 单步本身快 4.4%～8.1%。
- 30B：回退来自 decode 单步变慢 1.6%～7.8%。离线三项稳定回退 3%～5%；在线 QPS16 两轮都是负向，QPS4 和 QPSinf 两轮方向不一致。原因是 QK-norm 和 RoPE 这一段多出三次拷贝，两个候选修法的验证结果见 3.4.5 节：一个能让 decode 一步持平但改变 0.6B 的精度，一个数值不变但没有带来性能改善，所以本文的结论里 30B 仍是回退。
- 0.6B：同一条路径不同服务实例之间的波动（QPSinf 两轮相差 4.5%～5.8%）和两条路径之间的差异是同一个量级，decode 单步在不同负载下方向不一致，加速比没有稳定方向。
- TTFT 的范围普遍比吞吐和 TPOT 宽。VL 的随机 8192 在并发上限 128 下 TTFT 快 8.7%，在 256 下慢 0.4%。TTFT 不适合单独作为收益判据。

### 1.3 加速比的来源

把每个负载的时间拆成首 token、decode 单步、干扰项三部分（方法见 2.6 节，各模型的明细在 3.x.4 节）。下表是 Inductor 相对 default 的时间变化在各负载上的范围，负数表示 Inductor 更快：

| 模型 | decode 单步 | 首 token | 加速比落在哪里 |
|---|---|---|---|
| Qwen3.8-27B | -1.1%～-0.5% | -2.1%～+1.2% | decode 单步略快、首 token 略慢，两者相抵，持平 |
| Qwen3.6-35B-A3B-W4A8-MXFP | -2.2%～0.0% | -21.6%～-0.1% | 收益在 prefill 阶段，decode 单步基本没变 |
| Qwen2.5-VL-7B-Instruct | -8.1%～-4.4% | -7.7%～+0.2% | 收益在 decode 单步本身 |
| Qwen3-30B-A3B-W8A8 | +1.6%～+7.8% | -11.3%～+12.6% | decode 单步变慢，是回退的来源 |
| Qwen3-0.6B | -1.2%～+6.7% | -16.9%～+11.0% | 方向不一致，没有可归因的变化 |

decode 单步的差别来自哪里：下表是 ShareGPT QPSinf 负载运行中用 torch profiler 采到的 decode 一步（并发约 200，两个窗口的纯 decode 步，各模型的数据在 3.x.4 节），最后一列是并发 1 时单请求 profile 的 device 时间变化（3.x.3 节）。两者在同一个模型上方向可以不同，所以 kernel 变化要在接近真实并发的负载上看。

| 模型 | decode 一步 default → Inductor（并发 200） | device 忙碌（并发 200，Inductor 减 default） | 空闲（并发 200，Inductor 减 default） | device 时间（并发 1，Inductor 减 default） | 原因 |
|---|---|---:|---:|---:|---|
| Qwen3.8-27B | 29.58 → 29.10 ms | -473 μs | -5 μs | +206 μs | 残差加法、清零和一半的 Slice 拷贝换成了 Triton 融合 kernel |
| Qwen3.6-35B-A3B-W4A8-MXFP | 29.39 → 29.24 ms | -86 μs | -62 μs | +60 μs | 拷贝、加法、清零的减少被新的 Triton kernel 抵消 |
| Qwen2.5-VL-7B-Instruct | 17.19 → 16.31 ms | -776 μs | -10 μs | +269 μs | MRoPE 前后的三类拷贝换成了 4 个 Triton clone kernel |
| Qwen3-30B-A3B-W8A8 | 25.69 → 26.12 ms | +427 μs | +1 μs | +30 μs | QK-norm 和 RoPE 这一段多出了切片拷贝 |
| Qwen3-0.6B | 14.34 → 14.36 ms | +386 μs | -363 μs | -25 μs | 设备等 Host 的时间波动大于 kernel 的差别 |

- **27B**：decode 一步快 0.48 ms，大约一半来自 3.1.3 节那组融合的净减少，另一半来自调用次数相同的 kernel 略快（主要是矩阵乘，原因没有定位）。负载上这点收益和首 token 的小幅变慢相抵。
- **35B**：decode 一步的 kernel 时间只差 0.09 ms：Inductor 少调用的 kernel 省下约 1.0 ms，自己的新 kernel 多花约 0.8 ms，正好相抵。收益来自首 token，也就是 prefill 阶段；其中一部分是 default 自己两轮之间的波动（3.2.4 节）。
- **VL**：decode 一步快 0.88 ms，原因是 MRoPE 前后的拷贝被 4 个 Triton kernel 接走：省下约 1.3 ms，多花约 0.5 ms。
- **30B**：decode 一步慢 426 μs，原因是 QK-norm 和 RoPE 一段被拆开：default 的融合 kernel 省下约 1.05 ms，Inductor 的 RMSNorm、RoPE 和切片拷贝多花约 1.5 ms。default 的这个融合 kernel 是 RMSNorm 回退修复带来的，原因和修法见 3.4.5 节。
- **0.6B**：两个采集窗口方向相反（+7.6%、-3.4%）。原因是 decode 一步里约 38% 的时间设备在等 Host，这段等待的波动盖过了 kernel 的差别。

以上都是 decode 步。带新请求的步不回放图，两条路径的差别在 Host 侧，见 3.6 节。

并发 1 时一步 decode 里的 kernel 变化（单请求 profile，各模型的明细在 3.x.3 节）：

| 模型 | 消失的原生算子 | 新增的 Triton kernel | 保留为原生调用 | 新增索引 Cast | device 净变化/步 |
|---|---|---|---|---:|---:|
| Qwen3.8-27B | Sigmoid+Mul 32→16；Add 161→3；ZerosLike 49→1；Index 19→3 | 11 个 | AddRmsNorm ×128 | 16 个 INT64 | +206 μs |
| Qwen3.6-35B-A3B-W4A8-MXFP | Sigmoid+Mul 100→80（部分）；Add 101→3；ZerosLike 31→1；Index 13→3 | 11 个 | DynamicMxQuant ×140、AddRmsNorm ×70 | 10 个 INT64 | +60 μs |
| Qwen3-30B-A3B-W8A8 | 手写 split+QKnorm+RoPE 96→0（拆分） | `_triton_rope` ×48 | RmsNorm 1→97 | 0 | +30 μs |
| Qwen3-0.6B | 手写 split+QKnorm+RoPE 56→0（拆分） | `_triton_rope` ×28 | RmsNorm 1→57 | 0 | -25 μs |
| Qwen2.5-VL-7B-Instruct | Slice ×28 | 4 个 clone kernel | RopeWithSinCosCache ×28 | 56 个 INT64/INT32 | +269 μs |

## 2. 修改、判据与测试方法

### 2.1 RMSNorm 回退原生实现

`pytorch/torch_npu/_inductor/decomposition.py` 的 `_override_rms_norm_decomp()` 删除 forward 注册，backward 注册保留：

```python
# 删除这一行
_ind_decomps[npu.npu_rms_norm.default] = npu_rms_norm
```

`pytorch/torch_npu/_inductor/triton_experimental/lowering_fallback_list.py` 增加：

```python
npu.npu_rms_norm.default,
```

独立 `npu_rms_norm` 在 AOT 追踪时不再展开为 pow/mean/rsqrt，而是作为 extern 节点调用 CANN 原生实现。`npu_add_rms_norm`、量化变体和手写 QK-RMSNorm custom op 不变。

**代码位置。** 上面两处修改在 torch_npu 仓库的 fork（GitCode `AllenGuanC/pytorch`）的分支 [`hanya/fix/inductor_fix_precision_1210`](https://gitcode.com/AllenGuanC/pytorch/tree/hanya/fix/inductor_fix_precision_1210) 上，是提交 [`00e28d9f`](https://gitcode.com/AllenGuanC/pytorch/commit/00e28d9f1816ee212ff8ff684ba769b0ab0b8070)；配套的单测和输入数据（2.3 节）是同一分支上的提交 [`07be1c79`](https://gitcode.com/AllenGuanC/pytorch/commit/07be1c7907531b811f83ae430abcf40dab1dba13)。2.2 节配置的归一化用例在 vllm-ascend 仓库的 fork（GitHub `Allen-C-Guan/vllm-ascend`）的同名分支上，是提交 [`1f0aaee`](https://github.com/Allen-C-Guan/vllm-ascend/commit/1f0aaee9170478055e78f13db6f2e1a0372d92bf)。

**这个修改对 default 路径也有影响。** 测试期间容器里只有这一处精度修改，没有装任何性能修复（3.4.5 节里为 30B 试的两个性能候选是在全部数据采完之后单独跑的，没有进入本报告的数据）。vllm-ascend 的 QK-norm 和 RoPE 融合 pass 在追踪 pattern 时也查 `decomposition.py` 里这张分解表，所以 30B 和 0.6B 的 default 在这一段换成了融合 kernel，修复前的 default 没有；另外三个模型的图里没有这一段，default 的 kernel 集合没有变化。因此 30B、0.6B 两节里相对 default 的结果（加速比、decode 一步和每层 Host 时间的对比）比的是带融合 kernel 的 default，不是原始的 default；Inductor 自己的精度和性能不受影响。用原始 torch_npu 重测这两个模型的 default 还没有做。融合 kernel 的来源见 3.4.5 节。

### 2.2 保留低精度点算子的中间舍入

修复后 Inductor 使用：

```json
{
  "backend": "inductor",
  "inductor_compile_config": {
    "emulate_precision_casts": true
  }
}
```

这项配置作用于 Inductor 引擎内所有 BF16/FP16 点算子，不只 sigmoid。性能结果包含它的全部影响。

### 2.3 单测和生成代码验证

- vllm-ascend 配置归一化：16 个用例通过。TE 显式 fallback：11 个用例通过。
- 真实输入数值单测：sigmoid 的 prefill/decode 都是 0 个不同元素；RMSNorm 的 output 和 rstd 也都是 0 个不同元素。
- 五个模型的 128-token 运行均核对了实际配置和生成代码：

| 模型 | 原生 `npu_rms_norm` 调用文本数 | RMSNorm Triton 定义 | 目标 sigmoid 融合检查 |
|---|---:|---:|---:|
| Qwen3-0.6B | 25 | 0 | 无目标调用 |
| Qwen2.5-VL-7B-Instruct | 5 | 0 | 无目标调用 |
| Qwen3-30B-A3B-W8A8 | 485 | 0 | 无目标调用 |
| Qwen3.8-27B | 5 | 0 | 5 处均有 BF16 中间舍入 |
| Qwen3.6-35B-A3B-W4A8-MXFP | 5 | 0 | 21 处均有 BF16 中间舍入 |

调用文本数包含不同编译模块和重复保存的代码，不代表每步调用次数。每步次数以第 3 章各模型的算子变化为准。

### 2.4 精度判据

每个模型使用 8 条固定 prompt，eager 和 Inductor 各生成 2 轮，Top-20 logprobs，生成长度 1024 token。三个结果分别表示：

1. **PR 前 3 token**：vllm-ascend 官方 PR 规则，只检查最开始的三个位置。位置 0 要求 token 相同且 logprob 绝对差不超过 0.0689；位置 1、2 的阈值为 0.1378，token 不同时要求 eager 所选 token 出现在 Inductor 的 Top-20 中，并交叉比较同一 token 的 logprob。它不要求三个 token 全部相同。
2. **完整 token 一致性**：1024 个位置及输出长度全部相同。
3. **全序列 logprob 判定**：把同类 PR 检查应用到全部生成位置，与官方只检查前 3 个位置的规则分开记录。

### 2.5 性能方法

统一用 `tests/full_benchmark.skill/scripts/run_all.sh`，default 和修复后 Inductor 逐轮交错，capture-size 都是 1024（12 个尺寸，到 1024）。`npu_run` 负责选卡、占位和等待。prefix caching 保持 vLLM 默认。

| 阶段 | 负载 | 轮数 |
|---|---|---|
| 在线 | ShareGPT QPS4、QPS16、QPSinf，各 200 条正式请求、10 条预热、输出 256；随机 8192/1024，32 条正式请求、8 条预热、并发 8 | 2 |
| 离线 | latency：输入 32、输出 128、batch 8、预热 5 次、测量 15 次；throughput：ShareGPT 200 条 | 3，不稳定的模型追加到 4 |

加速比定义：吞吐和 throughput 为 `Inductor/default`，TPOT、TTFT、latency 为 `default/Inductor`。

稳定性判定：每个指标各轮加速比的最大值与最小值之差不超过 5% 视为稳定；超过则离线追加 1 轮。在线不追加。

**并发上限在各组数据里的取值不同。** 并发上限是 `--max-num-seqs`，即同时参与解码的最大请求数。27B 的全部在线负载和离线结果都在 256 下测量；其余四个模型如下表：

| 数据 | 并发上限 | 范围 |
|---|---:|---|
| 在线 QPS4、QPS16 | 128 | 其余四个模型 |
| 在线 QPSinf | 256 | 其余四个模型，以及 27B 的原始对照 |
| 在线 随机 8192/1024 | 128 和 256 各一行 | 其余四个模型，两行互为重复测量 |
| 在线四种负载 | 256 | 27B，以及 27B 的原始对照 |
| 离线 | 没有传，取默认值：35B-W4A8 是 1024，0.6B、30B、VL 是 256 | 其余四个模型 |
| 离线 | 256 | 27B |

- QPSinf 是 200 条请求同时发出，并发上限 128 会把同时解码的请汽数压到 128，所以所有模型的 QPSinf 都用 256。27B 的 QPS16 也受 128 的限制（按“到达率 × 平均端到端时延”估算需要约 319 个并发），所以 27B 的四种负载统一用 256。其余模型的 QPS4、QPS16 需要的并发不超过 128（最高是 35B 的 QPS16，约 120），取 128。
- 随机 8192/1024 同时最多 8 条请求，并发上限对它不起作用，128 和 256 两行的差异反映的是两次运行之间的波动。
- 离线阶段不传并发上限时取 vLLM 的默认值，35B-W4A8-MXFP 是 1024，0.6B、30B、VL 是 256（见 4.1）。27B 在 1024 下起不来，用 256。

每个加速比都是两条路径在同一取值下的比值，行与行之间取值不同不影响行内的比较；跨行比较绝对吞吐要以取值相同为前提。

**图捕获上限与并发上限是两个参数。** 图捕获上限是 `--max-cudagraph-capture-size`，本报告的运行都是 1024：一步的 token 数不超过 1024 时才回放捕获的图。并发上限只限制同时解码的请求数，256 低于图捕获上限，所以纯 decode 步不受影响；带新请求的步加上 prompt 的 token 就会超过上限。哪些步因此不回放图见 3.6.1 节。

### 2.6 性能分析方法

分析分四层。

**第一层：在负载上拆时间。** 不采 profile，用 benchmark 输出里每条请求的首 token 时间和逐 token 间隔。对一次运行（一条路径、一轮、一个负载）算三个量：

- 首 token 均值：每条请求从发出到收到第一个 token 的时间，包含排队和 prefill。
- decode 单步：全部请求的逐 token 间隔取中位数，即没有新请求插入时解码一步的时间。
- 干扰项：逐 token 间隔的均值减去中位数，即新请求的 prefill 让正在解码的请求多等的时间。

平均逐 token 间隔（TPOT）等于 decode 单步加干扰项。QPSinf 的 200 条请求是同时发出的，总时间还可以按“最后一个请求的首 token 时间”和“之后到全部请求结束”两段拆开，这个拆分是精确的。各模型的表在 3.x.4 节，每格是各轮均值。

**第二层：单请求 decode 的 profile。** 用来回答并发 1 时一步 decode 里两条路径各执行了哪些 kernel。数据是 2026-12-08 采集的 decode 窗口。

- 每个模型分别运行 default 和修复后 Inductor，TP1、capture-size 1024，Inductor 开 `emulate_precision_casts`。
- 输入 256 token、1 条请求、输出 16 token，采集第 4～8 个 decode token。
- **decode 步切分**：以 `_categorical_sample_kernel` 时间戳为锚，相邻锚点之间的 kernel 作为一个 decode 步。
- **间隔对齐**：两侧各有 2～4 个间隔。间隔数不少于 3 时丢弃第一个（profiler 刚启动，含预热），再用两侧相同数量的后端间隔。35B 的 Inductor 侧只有 2 个间隔，不丢弃，对齐到 1 步。
- **融合证据**：Inductor 生成代码里每个 `.run(...)` 调用上方有一行 `# Topologically Sorted Source Nodes: [...]`，给出该 Triton kernel 覆盖的 FX 节点。只认 `.run` 上一行的注释；原生 `torch.ops.*` 调用的同名注释会累积之前已执行过的节点，不能用来判断融合成员。
- **真假融合判别**：同时检查 Triton kernel 的函数体。函数体只有 `tl.load/store`、而 wrapper 里另有 `torch.ops.npu.xxx(...)` 单独调用的，该 extern 算子未被融合，kernel 名里的 extern 名字只表示调度邻接。
- **时间对账**：default 和 Inductor 每个 decode 步的 device 总时间相减得到一个差值，再把差值拆成四部分，分别对应上面几类变化，四部分加起来必须等于差值（五个模型的误差都在 ±15 μs 内）。四部分是：
  1. **融合带来的变化**：消失的原生算子省下的时间，减去新生成的 Triton kernel 花的时间。
  2. **调用次数变多的原生算子**：两边都有、没被融合，但 Inductor 调用次数不同的算子。五个模型里只有 `Cast`（类型转换）属于这一类。
  3. **次数没变、只是耗时有抖动的算子**：两边都有、次数也相同，单个算子每次耗时有一两微秒的浮动，没有分析意义，只给合计。
  4. **余数**：两边都有、次数相同、单个耗时变化不到 0.05 μs 的算子，一百多个加起来的余数。

证据等级：A = 生成代码 Source Nodes、函数体、运行时计数三方闭合；B = 仅运行时名称、计数、形状匹配。第 3 章所有 Triton 融合项都是 A 级。

**第三层：真实负载上的 profile。** 用来回答并发 30～200 时一步 decode 里两条路径各执行了哪些 kernel。

- 每个模型分别运行 default 和修复后 Inductor，配置与 2.5 节的在线负载相同（并发上限 256、capture-size 1024，Inductor 开 `emulate_precision_casts`），复用性能批次的编译缓存，一个服务实例里连续发三次 ShareGPT QPSinf 负载。
- 第一个负载是冷启动的 prefill：主 run 开始时启动 profiler，采 2.5 s。之后的负载都命中第一个负载的 prefix cache，首 token 很快返回，所以后两个负载各采一个 decode 窗口（主 run 开始后按模型设定的时刻起，各 1.5 s）。导出一个窗口要让引擎停顿几十秒，所以一个负载只采一个窗口。
- 步的切分与第二层相同。每个窗口去掉前 2 个采样点。device 忙碌是步内计算和拷贝类 kernel 时间的并集，空闲是一步的墙钟时间减去它。冷 prefill 窗口里长于 decode 一步中位数 1.5 倍的步记为“处理新请求的步”。decode 一步里的 kernel 再按调用次数分成三类（default 调用得多、Inductor 调用得多、两边相同），比较每一类在两条路径上的时间。
- profiler 本身有开销，同一步比不带 profiler 时略长，小模型上更大（各模型的数值在 3.x.4 节），比较的是同一采集条件下的两条路径。每个（模型、路径）只有一个服务实例，单个 kernel 100 μs 以内的耗时差别不作解读。

**第四层：Host 侧逐层拆分。** 用来回答不回放图的步里两条路径的 Host 时间差在哪里。

- 数据是第三层的冷 prefill 窗口。先按图回放次数给步分类（回放 0 次的是不回放的步）。trace 里 Host 侧每个算子调用有一段起止时间，算子里再调用的算子嵌套在里面，只取最外层。
- 按层切开：一层从一次 `vllm::moe_forward`、`vllm::moe_forward_shared` 或 `vllm::unified_attention_with_output`（按模型取其一）的调用到下一次，每步开头和结尾不完整的层丢掉。每个算子记两段时间：算子内部的时间，和它前面从上一个算子结束到它开始的空隙。
- 每个算子先在一个步内对所有层取中位数，再在所选的步上取中位数。窗口按时间顺序分成前、后两半，比较用后半段（原因见 3.6.3 节）。
- 为了知道空隙里的 Python 在做什么，30B 另采了带 Python 调用栈的窗口（两条路径各一次）。带调用栈时处理新请求的步一步是 117 ms 和 121 ms，不带时是 82～96 ms 和 77～94 ms，所以它只用来确认调用链和数函数出现的次数，不用来量时间。

加速比以 2.5 节的实测为准，它的来源以第一层的拆分为准；第二、三层说明 decode 一步的 kernel 差别，第四层说明不回放图的步里 Host 时间的差别，它们在 3.x.4 节和 3.6 节里对照。

## 3. 修复后五个模型：加速比与原因

每个模型一节，顺序是：精度、加速比、decode 每步的算子变化、这个加速比怎么解释。模型按结论的清晰程度排列，最稳定的在前。

在线和离线表的加速比是各轮的中位数，方括号内是各轮范围；绝对值是 default 和 Inductor 各自的中位数。

“decode 每步的算子变化”来自单请求、256 token 输入的 decode profile，只统计 device 上 kernel 的执行时间。表里的“每步”指一个 decode step，`+` 是 Inductor 新增的 kernel，`-` 是 default 有而 Inductor 消失的原生算子。

“这个加速比怎么解释”先用负载级的拆分（首 token、decode 单步、干扰项）给出结论，说明加速比落在哪一部分；再讲 decode 一步里的原因，并用真实负载下的 profile（并发约 200）的表来支撑。正文只给支撑结论的数字，明细在表里。

3.6 节讲另一类步：带新请求的步不回放图，两条路径的差别在 Host 上。30B 在 QPSinf 上首 token 更快主要来自这里。

### 3.1 Qwen3.8-27B

#### 3.1.1 精度

精度为 PR 前 3 token 8/8、完整 1024-token 8/8、logprob 差 0。

#### 3.1.2 加速比
在线：

| 负载 | 并发上限 | 吞吐加速比 | TPOT 加速比 | TTFT 加速比 | default 吞吐 → Inductor |
|---|---:|---:|---:|---:|---:|
| ShareGPT QPS4 | 256 | 1.001 [1.001, 1.001] | 1.013 [1.001, 1.025] | 1.021 [1.011, 1.031] | 892.6 → 893.4 |
| ShareGPT QPS16 | 256 | 1.001 [1.001, 1.001] | 1.001 [1.001, 1.001] | 0.999 [0.998, 0.999] | 1339.1 → 1340.8 |
| ShareGPT QPSinf | 256 | 1.000 [0.997, 1.004] | 1.002 [0.997, 1.007] | 0.993 [0.987, 1.000] | 1395.5 → 1396.0 |
| 随机 8192/1024 | 256 | 1.007 [1.007, 1.007] | 1.010 [1.002, 1.019] | 0.991 [0.940, 1.042] | 244.6 → 246.3 |

四种负载都在并发上限 256 下测量。吞吐在 0.0%～+0.7% 之间：QPS4 +0.1%，QPS16 +0.1%，QPSinf 0.0%，随机 8192 +0.7%，是持平。每格两轮之间吞吐相差不到 0.7%，TPOT 不到 2.5%。

TTFT 的中位数是 QPS4 +2.1%、QPS16 -0.1%、QPSinf -0.7%、随机 8192 -0.9%，随机 8192 的两轮是 0.940 / 1.042。QPSinf 和随机 8192 在另一批同配置的测量里各跑过 2 轮，吞吐分别是 0.997 / 0.999 和 1.008 / 1.008，与这一批的中位数一致。

离线（并发上限 256）：

| 离线测试 | 指标 | 加速比中位数 | 各轮 | default → Inductor |
|---|---|---:|---|---:|
| latency | avg | 1.010 | 1.010 / 1.000 / 1.014 | 2.956 s → 2.928 s |
| latency | p99 | 1.007 | 1.007 / 0.995 / 1.049 | 3.077 s → 2.945 s |
| throughput | tokens/s | 0.995 | 0.931 / 0.995 / 1.014 | 2519.9 → 2518.8 |

latency avg 三轮 1.010 / 1.000 / 1.014，p99 1.007 / 0.995 / 1.049，是持平。throughput 三轮 0.931 / 0.995 / 1.014：第 1 轮两条路径的绝对吞吐都比后两轮低（default 2149 / 2532 / 2520 tok/s，Inductor 2000 / 2519 / 2554），其中 Inductor 降得更多，所以这一轮的比值是 0.931；三轮的中位数是 0.995。离线也是持平，与在线一致。

#### 3.1.3 decode 每步的算子变化

对齐 2 个 decode 步；每步 kernel 启动 default 1128 次 → Inductor 1256 次；device 时间 default 19989 μs → Inductor 20195 μs。
| 组 | Inductor Triton kernel | Source Nodes | 次数/步 | 耗时/步 | 消失的 default 原生算子 | 次数/步 | 耗时/步 | 净变化 |
|---|---|---|---:|---:|---|---:|---:|---:|
| sigmoid 门控 | `triton_unk_fused_mul_sigmoid_view_0` | view+sigmoid+mul | 16 | 63.1 μs | `aclnnSigmoid` ×16 + `aclnnMul` ×16 | 32 | 91.0 μs | **-27.9 μs** |
| 残差加法 | `fused_add_npu_add_rms_norm_1` + `fused_add_2` + `fused_add_0` | add+npu_add_rms_norm / add_3 / add | 128+32+1 | 263.0 μs | `aclnnAdds_Add` | 161 | 316.4 μs | **-53.4 μs** |
| clone/split 物化 | `__unsafe_view_clone_view_0` + `clone_split_1/2/3` | reshape+reshape / chunk+contiguous | 48+48+47+1 | 284.8 μs | `aclnnIndex_Slice` | 16 | 41.0 μs | **+243.8 μs** |
| zeros | `fused_zeros_3/4` | zeros | 47+1 | 76.7 μs | `aclnnInplaceZero_ZerosLike` | 49→1 | 104.7→2.4 μs | **-25.6 μs** |
| index | `fused_index_3` | getitem | 16 | 38.8 μs | `aclnnIndex_Index` | 19→3 | 56.7→10.1 μs | **-7.9 μs** |

`fused_mul_sigmoid_view_0` 的函数体含 `tl.sigmoid`，sigmoid 和乘法确实在 kernel 内完成。`fused_add_npu_add_rms_norm_1` 的函数体只有 load/add/store，RMSNorm 本体仍在 wrapper 里单独调用 `torch.ops.npu.npu_add_rms_norm`，`aclnnAddRmsNorm` 仍是 128 次/步。

新增 Cast 1→17，+50.1 μs，形状 `16387` **INT64**（`s59+16384` 的索引类型转换），与 sigmoid 的 BF16 舍入无关。

每步 device 时间的来源：

**一个 decode 步 Inductor 比 default 多花 206.3 μs**（19989 → 20195，+1.0%），来源：

| 来源 | 变化 | 时间 |
|---|---|---:|
| 融合 | sigmoid+乘法、加法、清零、取下标四类融合省下 | −114.8 μs |
| 融合 | 为处理 reshape/chunk 多生成的 4 个拷贝 kernel | +243.8 μs |
| 调用次数变多的原生算子 | `Cast` 1 次 → 17 次，多 16 次 INT64 索引转换 | +50.1 μs |
| 次数没变的 22 个算子 | 耗时抖动，其中 MatMul 305 次合计 +26.4 为主 | +32.6 μs |
| 余数 | | −5.4 μs |

融合省了 115 μs，但拷贝 kernel 多花 244 μs、类型转换多花 50 μs，所以净慢 206 μs。

**并发 1 和并发 200 的对比。** 上面是并发 1 时的情况：Inductor 的 device 时间每步 +206 μs（+1.0%）。QPSinf 负载下并发约 200 的 decode 一步，Inductor 的 device 忙碌每步 -473 μs、一步的时间每步 -476 μs，按调用次数分类的比较见 3.1.4。

#### 3.1.4 这个加速比怎么解释

先把负载的时间拆开看，三部分的定义见 2.6 节第一层。下表每格是 default → Inductor，取各轮均值；最后一列是吞吐加速比。

| 负载 | 并发上限 | 首 token 均值（ms） | decode 单步（ms） | 干扰项（ms） | 吞吐加速比 |
|---|---:|---|---|---|---:|
| ShareGPT QPS4 | 256 | 168.3 → 164.8 | 33.49 → 33.13 | 5.06 → 4.92 | 1.001 |
| ShareGPT QPS16 | 256 | 6909.1 → 6918.7 | 43.20 → 43.00 | 7.27 → 7.44 | 1.001 |
| ShareGPT QPSinf | 256 | 12173.7 → 12255.8 | 43.16 → 42.92 | 4.17 → 4.33 | 1.000 |
| 随机 8192/1024 | 256 | 4681.6 → 4737.1 | 23.94 → 23.74 | 4.21 → 4.13 | 1.007 |

**decode 单步的小幅变快和首 token 的小幅变慢相互抵消，吞吐持平。** decode 单步在四种负载下都比 default 快，但幅度只有 0.5%～1.1%；首 token 有快有慢，幅度都在 2.1% 以内。QPSinf 上 200 条请求同时到达，prefill 一直持续到总时间的 80%，绝大多数 decode 步里都在同时处理新请求，decode 单步这一点变快对总时间的影响很小，干扰项两边也接近。

离线两项同样是持平（各轮加速比见 3.1.2 节）。两项修复在 27B 上没有带来可分辨的性能变化。

**decode 一步里的原因。** 把 decode 一步里的 kernel 按调用次数分成三类，时间差从哪来就看清楚了（下表）。前两类就是 3.1.3 节的那组变化：Inductor 不再调用或少调用 default 的残差加法、清零和一部分 Slice 拷贝，换来一批自己的 Triton kernel。并发 200 时，少调用省下约 1.3 ms，新 kernel 花掉约 1.1 ms，相抵只省 0.24 ms。另外约一半收益来自两边调用次数相同的 kernel：它们在 Inductor 上合计快了 0.24 ms，主要是矩阵乘差了不到 1%。这部分差别不是融合带来的，原因没有定位。

下面的两张表来自 QPSinf 负载运行中的 profiler 采集（方法见 2.6 节第三层）：先看一步的时间，再把 decode 一步里的 kernel 按调用次数分类，看时间差从哪一类来。

| 步的类型 | 步数 default / Inductor | 一步时间 default → Inductor | device 忙碌 default → Inductor | 空闲 default → Inductor |
|---|---|---|---|---|
| decode（并发约 200） | 98 / 100 | 29.58 → 29.10 ms（-1.6%） | 28.99 → 28.52 ms | 0.59 → 0.58 ms |
| 处理新请求的步 | — | 窗口里只采到 4 / 4 个采样点，样本不足 | — | — |

decode 一步里的 kernel 按调用次数分成三类。前两类对应 3.1.3 节表里的两组（消失的 default 算子、Inductor 新增的 kernel），每个 kernel 的明细在那里；这里把并发 200 时每一类的时间加起来：

| decode 一步里的 kernel（并发约 200） | kernel 个数 | 每步耗时 default | 每步耗时 Inductor | Inductor 减 default |
|---|---:|---:|---:|---:|
| default 调用得多、Inductor 减少或不再调用的 | 8 | 1.94 ms | 0.62 ms | -1.32 ms |
| Inductor 新增或调用得更多的 | 12 | 0.01 ms | 1.09 ms | +1.08 ms |
| 两边调用次数相同的 | 39 | 27.12 ms | 26.88 ms | -0.24 ms |
| 全部 kernel 合计 | 59 | 29.07 ms | 28.59 ms | -0.48 ms |

### 3.2 Qwen3.6-35B-A3B-W4A8-MXFP

#### 3.2.1 精度

精度为 PR 前 3 token 8/8、完整 1024-token 8/8、logprob 差 0。MX 融合保持开启。

#### 3.2.2 加速比
在线：

| 负载 | 并发上限 | 吞吐加速比 | TPOT 加速比 | TTFT 加速比 | default 吞吐 → Inductor |
|---|---:|---:|---:|---:|---:|
| ShareGPT QPS4 | 128 | 1.001 [1.001, 1.001] | 0.997 [0.987, 1.006] | 1.006 [0.953, 1.058] | 971.6 → 972.4 |
| ShareGPT QPS16 | 128 | 1.011 [1.006, 1.015] | 1.022 [1.016, 1.027] | 1.345 [1.080, 1.609] | 2894.2 → 2924.9 |
| ShareGPT QPSinf | 256 | 1.026 [1.008, 1.045] | 0.995 [0.992, 0.997] | 1.267 [1.091, 1.443] | 5798.8 → 5949.6 |
| 随机 8192/1024 | 128 | 1.028 [1.022, 1.034] | 1.014 [1.010, 1.018] | 1.184 [1.148, 1.219] | 653.0 → 671.3 |
| 随机 8192/1024 | 256 | 1.011 [1.011, 1.012] | 1.010 [1.008, 1.012] | 1.033 [1.008, 1.058] | 674.2 → 681.8 |

吞吐五种负载全部为正，+0.1%～+2.8%，每格两轮都大于 1。TPOT 在 QPS16 和两行随机 8192 上快 1.0%～2.2%，在 QPS4 和 QPSinf 上分别是慢 0.3%和慢 0.5%。

TTFT 在 QPS16 上两轮是 1.609 / 1.080，QPSinf 上是 1.443 / 1.091，两轮之间相差 49% 和 32%；随机 8192 在 128 下快 18.4%、256 下快 3.3%。TTFT 在 35B 上不稳定，不能当作收益证据。

离线（并发上限 1024）：

| 离线测试 | 指标 | 加速比中位数 | 各轮 | default → Inductor |
|---|---|---:|---|---:|
| latency | avg | 1.015 | 1.018 / 1.013 / 1.008 / 1.016 | 1.275 s → 1.256 s |
| latency | p99 | 1.011 | 1.028 / 1.012 / 1.000 / 1.010 | 1.352 s → 1.337 s |
| throughput | tokens/s | 1.005 | 1.148 / 1.005 / 1.002 / 1.005 | 5193.9 → 5212.4 |

latency avg 四轮为 +0.8%～+1.8%，p99 四轮在 1.000～1.028 之间。throughput 第 1 轮的 1.148 是单轮离群，其余三轮在 1.002～1.005。

#### 3.2.3 decode 每步的算子变化

对齐 1 个 decode 步；每步 kernel 启动 default 1336 次 → Inductor 1416 次；device 时间 default 7201 μs → Inductor 7261 μs。
| 组 | Inductor Triton kernel | Source Nodes | 次数/步 | 耗时/步 | 消失的 default 原生算子 | 次数/步 | 耗时/步 | 净变化 |
|---|---|---|---:|---:|---|---:|---:|---:|
| sigmoid 门控（部分） | `fused_mul_npu_dynamic_mx_quant_sigmoid_view_0` | view+sigmoid+mul+npu_dynamic_mx_quant | 10 | 30.6 μs | `aclnnSigmoid` 50→40、`aclnnMul` 50→40 | 20 | 38.4 μs | **-7.5 μs** |
| 残差加法 | `fused_add_npu_add_rms_norm_1` + `fused_add_2` + `fused_add_0` | add+npu_add_rms_norm / add_3 / add | 80+20+1 | 150.4 μs | `aclnnAdds_Add` | 101 | 197.6 μs | **-47.2 μs** |
| clone/split 物化 | `__unsafe_view_clone_view_0` + `clone_split_1/2/3` | reshape / chunk+contiguous | 30+30+29+1 | 137.2 μs | `aclnnIndex_Slice` | 10 | 20.8 μs | **+116.4 μs** |
| zeros | `fused_zeros_3/4` | zeros | 29+1 | 40.0 μs | `aclnnInplaceZero_ZerosLike` | 31→1 | 60.1→2.3 μs | **-17.8 μs** |
| index | `fused_index_3` | getitem | 10 | 17.7 μs | `aclnnIndex_Index` | 13→3 | 36.3→10.2 μs | **-8.3 μs** |

**35B 的 50 组 sigmoid+mul 只有 10 组被融合**，其余 40 组仍是原生 Sigmoid/Mul。`fused_mul_npu_dynamic_mx_quant_sigmoid_view_0` 的函数体含 `tl.sigmoid`，MX 量化本体 `npu_dynamic_mx_quant` 在 wrapper 里单独调用，`DynamicMxQuant` 仍是 140 次/步。残差加法与 27B 相同：`fused_add_npu_add_rms_norm_1` 的函数体只有加法，RMSNorm 本体在 wrapper 里单独调用，`aclnnAddRmsNorm` 仍是 70 次/步。

新增 Cast 41→51，+28.5 μs，形状 `16387` INT64，同 27B。

每步 device 时间的来源：

**一个 decode 步 Inductor 比 default 多花 59.9 μs**（7201 → 7261，+0.8%），来源：

| 来源 | 变化 | 时间 |
|---|---|---:|
| 融合 | sigmoid+乘法、加法、清零、取下标四类融合省下 | −80.7 μs |
| 融合 | 为处理 reshape/chunk 多生成的 4 个拷贝 kernel | +116.4 μs |
| 调用次数变多的原生算子 | `Cast` 41 次 → 51 次，多 10 次 INT64 索引转换 | +28.5 μs |
| 次数没变的 30 个算子 | 耗时抖动，正负抵消 | −9.7 μs |
| 余数 | | +5.5 μs |

融合省了 81 μs，但拷贝 kernel 多花 116 μs、类型转换多花 28 μs，所以净慢 60 μs。

**并发 1 和并发 200 的对比。** 上面是并发 1 时的情况：Inductor 的 device 时间每步 +60 μs（+0.8%）。QPSinf 负载下并发约 200 的 decode 一步，Inductor 的 device 忙碌每步 -86 μs、一步的时间每步 -147 μs，按调用次数分类的比较见 3.2.4。

#### 3.2.4 这个加速比怎么解释

先把负载的时间拆开看，三部分的定义见 2.6 节第一层。下表每格是 default → Inductor，取各轮均值；最后一列是吞吐加速比。

| 负载 | 并发上限 | 首 token 均值（ms） | decode 单步（ms） | 干扰项（ms） | 吞吐加速比 |
|---|---:|---|---|---|---:|
| ShareGPT QPS4 | 128 | 90.7 → 90.6 | 10.94 → 10.85 | 1.89 → 2.04 | 1.001 |
| ShareGPT QPS16 | 128 | 289.5 → 226.9 | 22.12 → 21.63 | 6.30 → 6.35 | 1.011 |
| ShareGPT QPSinf | 256 | 1131.3 → 892.7 | 28.91 → 28.91 | 0.98 → 1.08 | 1.026 |
| 随机 8192/1024 | 128 | 1172.9 → 992.4 | 10.59 → 10.45 | 0.51 → 0.51 | 1.028 |
| 随机 8192/1024 | 256 | 860.7 → 833.2 | 10.57 → 10.45 | 0.46 → 0.47 | 1.011 |

**收益来自首 token 更快，也就是 prefill 阶段更短；decode 单步没有变化。** QPSinf 下两条路径的 decode 单步相同（都是 28.91 ms），首 token 均值从 1131 ms 降到 893 ms。把 QPSinf 的总时间按“最后一个请求的首 token”分成两段（下表），prefill 阶段缩短的时间几乎就是全部收益。

| QPSinf 的总时间分成两段（各轮均值） | default | Inductor | Inductor 减 default |
|---|---:|---:|---:|
| prefill 阶段（到最后一个请求的首 token） | 1.513 s | 1.279 s | -235 ms |
| 之后的 decode 阶段（到全部请求结束） | 7.319 s | 7.327 s | +8 ms |
| 总时间 | 8.832 s | 8.606 s | -227 ms |

首 token 在 QPS16、随机 8192 上也更快，所以这些负载的吞吐也是正的。QPS4 的请求到达得慢、基本不排队，首 token 和吞吐都没有变化。

需要注意 default 两轮的首 token 时间并不一样（1290 ms 和 973 ms），Inductor 两轮都是 893 ms 左右。QPSinf 这一格的加速比因此在 1.008～1.045 之间摆动，其中一部分来自 default 自己的波动：第 1 轮首 token 快 31%，第 2 轮只快 8%。

**decode 一步里的原因。** decode 一步里的 kernel 有增有减，正好相抵（下表）：Inductor 少调用 default 侧的 kernel 省下约 1.0 ms，自己的新 kernel 花掉约 0.8 ms；两边调用次数相同的 kernel 合计也几乎相同。所以 decode 一步的 kernel 时间合计只差 0.09 ms，这和负载上 decode 单步没有变化是一致的。

处理新请求的步也快一些（约 2%，device 时间少 3 ms），但这个窗口里只有几步、两条路径的步数不同，它不足以解释首 token 快 8%～31%。这类步 device 忙约 89%，步长由 device 决定，Inductor 每层省下的 Host 时间并不缩短步长（3.6 节）；首 token 的其余差别没有定位到 kernel。

下面的两张表来自 QPSinf 负载运行中的 profiler 采集（方法见 2.6 节第三层）：先看一步的时间，再把 decode 一步里的 kernel 按调用次数分类，看时间差从哪一类来。

| 步的类型 | 步数 default / Inductor | 一步时间 default → Inductor | device 忙碌 default → Inductor | 空闲 default → Inductor |
|---|---|---|---|---|
| decode（并发约 200） | 98 / 100 | 29.39 → 29.24 ms（-0.5%） | 26.72 → 26.63 ms | 2.67 → 2.61 ms |
| 处理新请求的步（冷 prefill 窗口） | 4 / 3 | 168.24 → 164.32 ms（-2.3%） | 149.34 → 146.00 ms | 18.87 → 18.32 ms |

decode 一步里的 kernel 按调用次数分成三类。前两类对应 3.2.3 节表里的两组（消失的 default 算子、Inductor 新增的 kernel），每个 kernel 的明细在那里；这里把并发 200 时每一类的时间加起来：

| decode 一步里的 kernel（并发约 200） | kernel 个数 | 每步耗时 default | 每步耗时 Inductor | Inductor 减 default |
|---|---:|---:|---:|---:|
| default 调用得多、Inductor 减少或不再调用的 | 9 | 2.03 ms | 1.02 ms | -1.01 ms |
| Inductor 新增或调用得更多的 | 12 | 0.08 ms | 0.91 ms | +0.83 ms |
| 两边调用次数相同的 | 44 | 24.65 ms | 24.74 ms | +0.09 ms |
| 全部 kernel 合计 | 65 | 26.77 ms | 26.67 ms | -0.09 ms |

带 profiler 采到的一步比不带 profiler 时长 2%（default）和 1%（Inductor），所以这两张表只在两条路径之间比较。

### 3.3 Qwen2.5-VL-7B-Instruct

#### 3.3.1 精度

精度为 PR 前 3 token 8/8、完整 1024-token 8/8、logprob 差 0。

#### 3.3.2 加速比
在线：

| 负载 | 并发上限 | 吞吐加速比 | TPOT 加速比 | TTFT 加速比 | default 吞吐 → Inductor |
|---|---:|---:|---:|---:|---:|
| ShareGPT QPS4 | 128 | 1.002 [1.002, 1.002] | 1.059 [1.059, 1.060] | 1.021 [1.018, 1.024] | 988.2 → 990.1 |
| ShareGPT QPS16 | 128 | 1.013 [1.012, 1.014] | 1.083 [1.076, 1.090] | 1.029 [1.009, 1.049] | 3463.7 → 3508.0 |
| ShareGPT QPSinf | 256 | 1.046 [1.040, 1.052] | 1.042 [1.042, 1.043] | 1.057 [1.028, 1.087] | 8303.2 → 8684.4 |
| 随机 8192/1024 | 128 | 1.043 [1.042, 1.045] | 1.039 [1.034, 1.045] | 1.087 [1.020, 1.155] | 744.0 → 776.3 |
| 随机 8192/1024 | 256 | 1.042 [1.041, 1.042] | 1.046 [1.044, 1.048] | 0.996 [0.967, 1.025] | 743.5 → 774.5 |

吞吐五种负载全部为正，+0.2%～+4.6%；TPOT 在所有负载上都快 3.9%～8.3%。吞吐每格两轮之间相差不到 1.3%，TPOT 不到 1.3%。

随机 8192 的两行（128 和 256）几乎相同：吞吐 1.043 和 1.042，TPOT 1.039 和 1.046，这一格的结果不依赖并发上限。TTFT 在这一格 128 下快 8.7%、256 下慢 0.4%，方向不同，不能当作收益。

离线（并发上限 1024）：

| 离线测试 | 指标 | 加速比中位数 | 各轮 | default → Inductor |
|---|---|---:|---|---:|
| latency | avg | 1.044 | 1.171 / 1.034 / 1.030 / 1.055 | 0.972 s → 0.909 s |
| latency | p99 | 1.070 | 1.317 / 1.025 / 0.993 / 1.114 | 1.098 s → 0.978 s |
| throughput | tokens/s | 1.034 | 1.021 / 0.689 / 1.068 / 1.048 | 9615.4 → 10037.5 |

latency avg 四轮都为正，+3.0%～+17.1%；p99 在 0.993～1.317 之间，不收敛到单一数值。throughput 第 2 轮的 0.689 是单轮离群，其余三轮在 1.021～1.068。

#### 3.3.3 decode 每步的算子变化

对齐 2 个 decode 步；每步 kernel 启动 default 329 次 → Inductor 469 次；device 时间 default 5833 μs → Inductor 6102 μs。
| 组 | Inductor Triton kernel | Source Nodes | 次数/步 | 耗时/步 | 消失的 default 原生算子 | 次数/步 | 耗时/步 | 净变化 |
|---|---|---|---:|---:|---|---:|---:|---:|
| MRoPE 前后 clone | `fused_copy_split_with_sizes_3` | split+copy_+scatter+copy | 28 | 74.8 μs | `aclnnInplaceCopy_Slice` | 28 | 64.8 μs | **+194.4 μs** |
| | `fused_clone_npu_mrope_split_with_sizes_0/1/2` | split+contiguous×3+npu_mrope | 28×3 | 184.3 μs | | | | |

`aclnnRopeWithSinCosCacheV2` 仍是 28 次/步，MRoPE 本体没有被融合。4 个新 kernel 的函数体都只有 load/store，是纯拷贝。

新增 Cast 2→58，+107.5 μs，形状 `4099` INT64 和 `3,1` INT32，是 MRoPE 位置索引的类型转换。

这个模型没有本次目标 sigmoid 融合，也没有 QK-norm 拆分。它的全部变化都是 MRoPE 相邻的拷贝物化和索引转换。

每步 device 时间的来源：

**一个 decode 步 Inductor 比 default 多花 268.8 μs**（5833 → 6102，+4.6%），来源：

| 来源 | 变化 | 时间 |
|---|---|---:|
| 融合 | 28 个 Slice 换成 4 个 clone kernel | +194.4 μs |
| 调用次数变多的原生算子 | `Cast` 2 次 → 58 次，多 56 次 MRoPE 位置索引的类型转换 | +107.5 μs |
| 次数没变的 18 个算子 | 耗时抖动，正负抵消 | −18.7 μs |
| 余数 | | −14.4 μs |

这个模型没有目标 sigmoid 融合，也没有 QK-norm 拆分。它的全部变化都是 MRoPE 相邻的拷贝物化和索引转换：拷贝多花 194 μs、类型转换多花 108 μs，净慢 269 μs。

**并发 1 和并发 200 的对比。** 上面是并发 1 时的情况：Inductor 的 device 时间每步 +269 μs（+4.6%）。QPSinf 负载下并发约 200 的 decode 一步，Inductor 的 device 忙碌每步 -776 μs、一步的时间每步 -881 μs，按调用次数分类的比较见 3.3.4。

#### 3.3.4 这个加速比怎么解释

先把负载的时间拆开看，三部分的定义见 2.6 节第一层。下表每格是 default → Inductor，取各轮均值；最后一列是吞吐加速比。

| 负载 | 并发上限 | 首 token 均值（ms） | decode 单步（ms） | 干扰项（ms） | 吞吐加速比 |
|---|---:|---|---|---|---:|
| ShareGPT QPS4 | 128 | 37.8 → 37.0 | 7.10 → 6.69 | 0.38 → 0.37 | 1.002 |
| ShareGPT QPS16 | 128 | 37.7 → 36.7 | 10.40 → 9.56 | -0.02 → 0.02 | 1.013 |
| ShareGPT QPSinf | 256 | 1216.8 → 1151.5 | 16.50 → 15.77 | 2.35 → 2.31 | 1.046 |
| 随机 8192/1024 | 128 | 1066.9 → 985.2 | 8.27 → 7.86 | 1.42 → 1.46 | 1.043 |
| 随机 8192/1024 | 256 | 1007.7 → 1009.8 | 8.28 → 7.89 | 1.48 → 1.44 | 1.042 |

**收益来自 decode 单步本身变快。** decode 单步在五种负载下都比 default 快，幅度 4.4%～8.1%；首 token 在 4 种负载下也更快，干扰项两边接近。decode 单步决定了每个 token 的等待时间，所以吞吐和 TPOT 同向变好；QPSinf 的总时间里也是 decode 阶段省得多（下表）。

| QPSinf 的总时间分成两段（各轮均值） | default | Inductor | Inductor 减 default |
|---|---:|---:|---:|
| prefill 阶段（到最后一个请求的首 token） | 2.032 s | 1.956 s | -75 ms |
| 之后的 decode 阶段（到全部请求结束） | 4.135 s | 3.939 s | -195 ms |
| 总时间 | 6.166 s | 5.896 s | -271 ms |

**decode 一步里的原因。** decode 单步变快的原因是 MRoPE 前后的拷贝少了，这是 3.3.3 节里唯一的一组变化：default 侧的三类拷贝在 Inductor 上减少或消失，省下约 1.3 ms；换成的 4 个 Triton 拷贝 kernel 和类型转换花掉约 0.5 ms。两边调用次数相同的 kernel（矩阵乘、注意力、RoPE）合计只差 6 μs，所以 kernel 时间的减少全部来自拷贝：净省 0.79 ms（下表），对应 decode 一步快了 0.88 ms。

并发 1 时情况相反：那 4 个 Triton kernel 比它们替掉的拷贝还慢一点（3.3.3 节），所以单请求 profile 里看不到这个收益；并发 200 时 default 的 Slice 拷贝涨到并发 1 时的 7 倍，收益才出现。

下面的两张表来自 QPSinf 负载运行中的 profiler 采集（方法见 2.6 节第三层）：先看一步的时间，再把 decode 一步里的 kernel 按调用次数分类，看时间差从哪一类来。

| 步的类型 | 步数 default / Inductor | 一步时间 default → Inductor | device 忙碌 default → Inductor | 空闲 default → Inductor |
|---|---|---|---|---|
| decode（并发约 200） | 168 / 171 | 17.19 → 16.31 ms（-5.1%） | 17.04 → 16.27 ms | 0.05 → 0.04 ms |
| 处理新请求的步（冷 prefill 窗口） | 20 / 20 | 76.45 → 74.99 ms（-1.9%） | 76.41 → 74.96 ms | 0.04 → 0.03 ms |

decode 一步里的 kernel 按调用次数分成三类。前两类对应 3.3.3 节表里的两组（消失的 default 算子、Inductor 新增的 kernel），每个 kernel 的明细在那里；这里把并发 200 时每一类的时间加起来：

| decode 一步里的 kernel（并发约 200） | kernel 个数 | 每步耗时 default | 每步耗时 Inductor | Inductor 减 default |
|---|---:|---:|---:|---:|
| default 调用得多、Inductor 减少或不再调用的 | 3 | 1.77 ms | 0.44 ms | -1.32 ms |
| Inductor 新增或调用得更多的 | 6 | 0.18 ms | 0.71 ms | +0.53 ms |
| 两边调用次数相同的 | 27 | 15.24 ms | 15.24 ms | +0.01 ms |
| 全部 kernel 合计 | 36 | 17.19 ms | 16.39 ms | -0.79 ms |

带 profiler 采到的一步比不带 profiler 时长 4%（default）和 3%（Inductor），所以这两张表只在两条路径之间比较。

### 3.4 Qwen3-30B-A3B-W8A8

#### 3.4.1 精度

精度为 PR 前 3 token 0/8、完整 1024-token 0/8。NormQuant 保持开启，两项修复不处理它。

#### 3.4.2 加速比
在线：

| 负载 | 并发上限 | 吞吐加速比 | TPOT 加速比 | TTFT 加速比 | default 吞吐 → Inductor |
|---|---:|---:|---:|---:|---:|
| ShareGPT QPS4 | 128 | 0.993 [0.987, 0.998] | 0.899 [0.794, 1.003] | 0.919 [0.711, 1.127] | 968.3 → 961.1 |
| ShareGPT QPS16 | 128 | 0.991 [0.991, 0.991] | 0.973 [0.970, 0.976] | 0.955 [0.952, 0.959] | 3025.0 → 2997.7 |
| ShareGPT QPSinf | 256 | 1.016 [0.991, 1.042] | 1.000 [0.989, 1.011] | 1.132 [1.006, 1.257] | 6138.1 → 6236.4 |
| 随机 8192/1024 | 128 | 1.003 [0.943, 1.063] | 0.997 [0.952, 1.041] | 1.132 [0.813, 1.450] | 588.9 → 589.4 |
| 随机 8192/1024 | 256 | 0.959 [0.956, 0.961] | 0.951 [0.949, 0.954] | 1.095 [1.090, 1.099] | 637.2 → 610.8 |

在线没有一致的方向。QPS16 的三项两轮都几乎相同（吞吐 0.991 / 0.991、TPOT 0.970 / 0.976、TTFT 0.959 / 0.952），即吞吐慢 0.9%、TPOT 慢 2.7%、TTFT 慢 4.5%，是稳定的回退；随机 8192 在 256 下两轮吞吐 0.956 / 0.961、TPOT 0.949 / 0.954，也是稳定的回退。

QPSinf 两轮是 1.042 / 0.991，default 两轮 6032 / 6244 tok/s、Inductor 6286 / 6187，两条路径各自两轮相差 3.5% 和 1.6%；随机 8192 在 128 下两轮是 1.063 / 0.943，QPS4 的 TPOT 两轮是 0.794 / 1.003。这三格没有稳定方向。

离线（并发上限 1024）：

| 离线测试 | 指标 | 加速比中位数 | 各轮 | default → Inductor |
|---|---|---:|---|---:|
| latency | avg | 0.962 | 0.964 / 0.962 / 0.948 | 1.284 s → 1.335 s |
| latency | p99 | 0.952 | 0.962 / 0.952 / 0.937 | 1.360 s → 1.433 s |
| throughput | tokens/s | 0.968 | 0.966 / 0.970 / 0.968 | 6632.2 → 6421.4 |

离线三项 3 轮离散都小于 3%。离线和在线的 QPS16、随机 8192（256）指向同一个结论：修复后 Inductor 在这个模型上回退 3%～5%；在线的 QPS4 和 QPSinf 没有稳定方向。

#### 3.4.3 decode 每步的算子变化

对齐 2 个 decode 步；每步 kernel 启动 default 841 次 → Inductor 890 次；device 时间 default 5772 μs → Inductor 5803 μs。
| 组 | Inductor kernel | 来源 | 次数/步 | 耗时/步 | 消失的 default 原生算子 | 次数/步 | 耗时/步 | 净变化 |
|---|---|---|---:|---:|---|---:|---:|---:|
| QK-norm + RoPE 拆分 | `_triton_rope` | 手写 Triton kernel | 48 | 153.1 μs | `split_qkv_rmsnorm_rope_simt_kernel` + `precompute_rope_cos_sin_kernel` | 48+48 | 449.7 μs | **-296.6 μs** |

同 0.6B 的拆分结构。`RmsNorm` 1→97（48 层×2 + final），+359.2 μs，形状 `[1,32,128]`、`[1,4,128]`、`[1,2048]`。算入后组净变化 **+62.6 μs**。

其余 MoE/量化算子次数全部不变（GroupedMatmul、QuantBatchMatmul、MoeInitRouting 各 48/96/48），只有单次耗时漂移（-33.6、-23.7、+18.2 μs 等，合计 -34.1 μs）。

每步 device 时间的来源：

**一个 decode 步 Inductor 比 default 多花 30.2 μs**（5772 → 5803，+0.5%），来源：

| 来源 | 变化 | 时间 |
|---|---|---:|
| 拆分 | 手写融合 kernel 消失，换成 `_triton_rope` + 96 次原生 RmsNorm | +62.6 μs |
| 调用次数变多的原生算子 | 无（Cast 次数不变） | 0 |
| 次数没变的 26 个算子 | 耗时抖动，主要是 MoE 的三个矩阵乘合计 −57 μs | −34.1 μs |
| 新增的零散 kernel | 一个下标类型转换的 Triton kernel | +1.7 μs |
| 余数 | | 0 |

拆分本身多花 63 μs：96 次原生 RmsNorm 比原来融在一个 kernel 里贵，但 `_triton_rope` 比原来的两个手写 kernel 便宜，两者相抵后仍是正的。MoE 矩阵乘两边的调用次数完全相同，−34 μs 是测量抖动，不是修复带来的变化。

**并发 1 和并发 200 的对比。** 上面是并发 1 时的情况：Inductor 的 device 时间每步 +30 μs（+0.5%）。QPSinf 负载下并发约 200 的 decode 一步，Inductor 的 device 忙碌每步 +427 μs、一步的时间每步 +426 μs，按调用次数分类的比较见 3.4.4。表里 default 的手写融合 kernel 是 RMSNorm 回退修复带来的，见 3.4.5 节。

#### 3.4.4 这个加速比怎么解释

先把负载的时间拆开看，三部分的定义见 2.6 节第一层。下表每格是 default → Inductor，取各轮均值；最后一列是吞吐加速比。

| 负载 | 并发上限 | 首 token 均值（ms） | decode 单步（ms） | 干扰项（ms） | 吞吐加速比 |
|---|---:|---|---|---|---:|
| ShareGPT QPS4 | 128 | 59.0 → 66.4 | 13.00 → 14.02 | 0.81 → 1.55 | 0.993 |
| ShareGPT QPS16 | 128 | 61.1 → 63.9 | 21.11 → 21.58 | -0.84 → -0.76 | 0.991 |
| ShareGPT QPSinf | 256 | 1248.6 → 1107.5 | 25.23 → 25.64 | 1.71 → 1.30 | 1.016 |
| 随机 8192/1024 | 128 | 932.0 → 851.3 | 11.06 → 11.33 | 1.62 → 1.40 | 1.003 |
| 随机 8192/1024 | 256 | 733.5 → 670.1 | 10.75 → 11.26 | 1.08 → 1.16 | 0.959 |

**回退来自 decode 单步变慢。** decode 单步在五种负载下都变慢，幅度 1.6%～7.8%，所以离线三项和在线的 QPS16 都是回退。首 token 则在 QPSinf、随机 8192 上更快、在 QPS4、QPS16 上更慢。QPSinf 上这两个方向的作用接近：prefill 阶段缩短的时间略多于 decode 阶段多花的时间，所以这一格的吞吐还略高于 1（下表）。

| QPSinf 的总时间分成两段（各轮均值） | default | Inductor | Inductor 减 default |
|---|---:|---:|---:|
| prefill 阶段（到最后一个请求的首 token） | 2.008 s | 1.760 s | -247 ms |
| 之后的 decode 阶段（到全部请求结束） | 6.336 s | 6.450 s | +114 ms |
| 总时间 | 8.344 s | 8.210 s | -133 ms |

**decode 一步里的原因。** decode 单步变慢的原因是 QK-norm 和 RoPE 这一段被拆开了（3.4.3 节）：default 的融合 kernel 在 Inductor 上消失，省下约 1.05 ms；Inductor 换成原生 RMSNorm、RoPE 和三次切片拷贝，多花约 1.5 ms。这些切片拷贝在并发 1 时不存在：只有一行时切片本身就是连续的，原生 RMSNorm 不需要先拷贝。所以这是 3.4.3 节里没有的。两边调用次数相同的 kernel（注意力、MoE、矩阵乘）合计只差 72 μs。两者相抵，decode 一步多花约 0.4 ms。default 的这个融合 kernel 是 RMSNorm 回退修复带来的，Inductor 没有用上它的原因也见 3.4.5 节。

处理新请求的步反而快约 6%：这类步不回放图，一半左右的时间设备在等 Host，Inductor 每层的 Host 时间更少（3.6 节）。QPSinf 上首 token 快 11% 主要来自这里。

下面的两张表来自 QPSinf 负载运行中的 profiler 采集（方法见 2.6 节第三层）：先看一步的时间，再把 decode 一步里的 kernel 按调用次数分类，看时间差从哪一类来。

| 步的类型 | 步数 default / Inductor | 一步时间 default → Inductor | device 忙碌 default → Inductor | 空闲 default → Inductor |
|---|---|---|---|---|
| decode（并发约 200） | 114 / 112 | 25.69 → 26.12 ms（+1.7%） | 24.71 → 25.13 ms | 0.99 → 0.99 ms |
| 处理新请求的步（冷 prefill 窗口） | 23 / 20 | 87.99 → 82.35 ms（-6.4%） | 40.56 → 42.46 ms | 47.25 → 38.47 ms |

decode 一步里的 kernel 按调用次数分成三类。前两类对应 3.4.3 节表里的两组（消失的 default 算子、Inductor 新增的 kernel），每个 kernel 的明细在那里；这里把并发 200 时每一类的时间加起来：

| decode 一步里的 kernel（并发约 200） | kernel 个数 | 每步耗时 default | 每步耗时 Inductor | Inductor 减 default |
|---|---:|---:|---:|---:|
| default 调用得多、Inductor 减少或不再调用的 | 3 | 1.43 ms | 0.38 ms | -1.05 ms |
| Inductor 新增或调用得更多的 | 6 | 0.17 ms | 1.68 ms | +1.51 ms |
| 两边调用次数相同的 | 33 | 23.25 ms | 23.18 ms | -0.07 ms |
| 全部 kernel 合计 | 42 | 24.86 ms | 25.24 ms | +0.39 ms |

带 profiler 采到的一步比不带 profiler 时长 2%（default）和 2%（Inductor），所以这两张表只在两条路径之间比较。

#### 3.4.5 回退的原因与修法

**原因是 vllm-ascend 的一个融合 pass 在 Inductor 路径上没有生效。** default 路径上，`QKNormRopeFusionPass`（`vllm_ascend/compilation/passes/qknorm_rope_fusion_pass.py`）把每层注意力的 `split → view → npu_rms_norm → view → npu_rotary_embedding` 换成融合算子 `split_qkv_rmsnorm_rope`。Inductor 路径上这个 pass 对每个子图都运行，命中数是 0（服务日志里是 `Fused 0 QKNorm and Rope patterns`），因为两处代码对不上：

1. Inductor 在运行自定义 post-grad pass 之前，先把图里所有的 `aten.view` 改写成 `aten.reshape`：`torch/_inductor/compile_fx.py` 第 1349 行调用 `view_to_reshape`，第 1380 行才进入 post-grad 的 pass。
2. pass 的 pattern 是从带 `.view(...)` 的 Python 函数追踪出来的，节点是 `aten.view.default`。匹配时在第一个 view 节点上就失败（`function_mismatch`）：日志里的节点名还是 `view`，它的 target 已经是 `aten.reshape.default`。

所以 Inductor 用的是没有融合的形态。`npu_rms_norm` 的输入是 qkv 投影输出的切片（生成代码里是 `reinterpret_tensor(buf18, (s72, 32, 128), (5120, 128, 1), 0)`），`aclnnRmsNorm` 在算子内部先把它拷贝成连续内存，每层多 2 个 `aclnnContiguous_Slice`，另外每层多 1 个 `aclnnInplaceCopy_Slice`。每层这一段的时间：default 21.9 μs（融合 kernel 10.1、cos/sin 预计算 8.5、TensorMove 3.3），Inductor 31.7 μs（2 次 `RmsNorm` 10.0、`_triton_rope` 9.8、拷贝 11.9）。多出来的都是拷贝。

**default 上的这个融合 kernel 是 RMSNorm 回退修复（2.1 节）带来的，修复之前 default 没有。** 这决定了“回退”是相对哪一种 default 说的，所以单独说明。

pass 匹配用的 pattern 是用 `torch._inductor.pattern_matcher.fwd_only` 追踪出来的，这个追踪函数带着 Inductor 的分解表（`select_decomp_table`）。vllm-ascend 的 `AscendPostGradPassManager.configure()`（`vllm_ascend/compilation/ascend_post_grad_pass_manager.py`）在构造这些 pass 之前，先调用 torch_npu 的 `_register_triton_experimental_decompositions()`，把 triton_experimental 的分解装进这张表，default 路径上也走这一步。11-23 和本报告两个容器里 default 缓存下来的图在这一段上相同，都是 `split → view → npu_rms_norm → view → … → npu_rotary_embedding`，保留着 `npu::npu_rms_norm`。所以 pattern 能不能对上，取决于表里有没有 `npu_rms_norm` 的分解：有，pattern 就被追踪成 pow、mean、rsqrt 等小算子，与图对不上；没有，pattern 保留 `npu.npu_rms_norm.default`，能对上。修复去掉的正是这一条（`torch_npu/_inductor/decomposition.py` 的 `_override_rms_norm_decomp`）。

把同一段 pattern 函数和同一个追踪函数放到两个容器里各跑一次，结果如下（脚本 `qknorm_pattern_form.py`；default 的图用不带分解表的追踪得到）：

| 环境 | 分解表里有 `npu_rms_norm` | 追踪出来的 pattern | 在 default 的图上命中 |
|---|---|---|---:|
| 11-23 那一批的容器（`inductor_214build_z00896543_20261120_1546`，原始 torch_npu） | 有 | 分解成 `convert_element_type`、`pow`、`mean`、`add`、`rsqrt`、`mul`，没有 `npu_rms_norm` | 0 |
| 本报告的容器（修复版 torch_npu） | 没有 | 保留 `npu.npu_rms_norm.default`（2 个） | 1 |
| 本报告的容器，在实验进程里把这一条分解加回表里 | 有 | 分解成 `convert_element_type`、`pow`、`mean`、`add`、`rsqrt`、`mul`，没有 `npu_rms_norm` | 0 |

服务里也是这样。本报告的容器里用 default 路径带着这个 pass 的调试日志启动 30B（只编译和预热，不发请求），48 个子图各是 `Fused 1 QKNorm and Rope patterns`，另有 1 个子图是 `Fused 0`，注册的 pattern 里有 `npu.npu_rms_norm.default`。Inductor 路径上是本节开头说的情况，每个子图都是 `Fused 0`。

所以 11-23 的分析和本报告的结论都成立，只是对照的 default 变了。那一批 30B 的 trace（`analysis/20261123_Inductor三大优势场景收益来源.md`）里，`operator_events.csv` 的 window 1 中，default 是 1552 个 `RmsNorm` 对 768 个 `_triton_rope`（每层 2 个，另有 16 个 final norm），Inductor 是两种融合 kernel（`triton_unk_fused_npu_rms_norm_split_with_sizes_view_0`、`_1`）各 752 个，`_triton_rope` 768 个，没有原生 `RmsNorm`。按每层算：

| 30B 每层 QK-norm 和 RoPE 这一段 | default | Inductor |
|---|---|---|
| 修复前（11-23 那一批） | 不融合：2 个原生 `RmsNorm`、1 个 `_triton_rope` | Inductor 自己融合：分解后的 RMSNorm 与 split、view 融成 2 个 Triton kernel，加 1 个 `_triton_rope` |
| 修复后（本报告） | 融合：1 个 `split_qkv_rmsnorm_rope_simt_kernel`（上面说的副作用） | 不融合：2 个原生 `RmsNorm`、1 个 `_triton_rope`、3 个切片拷贝 |

同一处修复改变了两边：Inductor 这一段不再由 Inductor 融合（RMSNorm 回退成原生算子，为了与 eager 逐位一致），default 这一段得到 vllm-ascend 的融合 kernel。Inductor 相对 default 在这一段上变慢，是这两件事的合计。

下面两个候选都只动 0.6B 和 30B，另外三个模型的图里没有这段。

**候选一：让融合 pass 在 Inductor 路径上命中。** pattern 除了按原样注册，再按 Inductor 改写后的形态注册一次。做法和 vLLM 自己的 `VllmPatternMatcherPass._trace_fn` 相同：追踪 pattern 时先 `fwd_only`，再调用 Inductor 的 `view_to_reshape`。匹配后的形状复核用的是同一个追踪函数，所以只融合自己这种注意力形状的约束不变。改动都在 `qknorm_rope_fusion_pass.py` 里：

- 新增追踪函数 `_trace_as_post_grad` 和基类 `ViewAsReshapePattern`，后者在 `BasePattern.register` 之后再注册一次；两个 QK-norm 的 pattern 类改为从它继承。
- 这两个 pattern 函数里的 `split` 把 `ValueError` 转成 `RuntimeError`。匹配到别的注意力形状时，matcher 靠重新执行 pattern 函数来拒绝，但只把 `RuntimeError` 当作不匹配；`QKVNormRopeFusionPattern` 原来就有这个转换。
- pass 的 uuid 加入这两段代码的源码哈希，修改之前编译的缓存不会再被采用。

default 路径用的是按原样注册的 pattern，上面已经说明它在 default 上能命中；给 Inductor 打上这个补丁之后，default 的命中数没有另外测。修改后 30B Inductor 的服务日志里 48 个子图各命中 1 处，另有 1 个子图命中 0 处。

**候选二：保留原生 RMSNorm 的数值，让 kernel 直接读切片。** 2.1 节让 `npu_rms_norm` 在所有形状上都调用原生实现。候选二只在 QK-norm 的形状上（`[tokens, heads, 128]`，heads 是 2 的幂）把它换成 12-08 写过的 Triton kernel：它按 aclnnRmsNorm 在 A5 上的计算过程（`KernelRmsNormRegBasePerf`）逐步复刻求和、开方和牛顿迭代，通过 stride 直接读切片，不再有算子内部的拷贝；其他形状仍然调用原生实现。它是 torch_npu 仓库 fork 分支 [`hanya/feature/rmsnorm-cann-replica-1208`](https://gitcode.com/AllenGuanC/pytorch/tree/hanya/feature/rmsnorm-cann-replica-1208) 的提交 [`596b2fb2c2`](https://gitcode.com/AllenGuanC/pytorch/commit/596b2fb2c2c9f7a5d16e3618b150cd2f3d9e25a6)（`triton_experimental` 下 4 个文件，244 行新增、3 行删除）。这个分支没有采用，原因是并发 1 的 profile 里它不比原生实现快。RoPE 不动，仍然是 eager 用的 `npu_rotary_embedding`。

微基准（q、k 各一次，合计一步 decode 里每层的 device kernel 时间，单位 μs）：

| tokens | 原生实现直接读切片 | 其中算子内部的拷贝 | 原生实现读连续内存 | 逐位复刻的 Triton kernel | 复刻的输出和 rstd 与原生逐位相同 |
|---:|---:|---:|---:|---:|---|
| 1 | 6.4 | 0.0 | 6.4 | 2.6 | 是 |
| 8 | 13.6 | 5.0 | 8.7 | 3.6 | 是 |
| 32 | 13.8 | 5.8 | 7.7 | 4.7 | 是 |
| 200 | 14.7 | 6.2 | 8.1 | 7.9 | 是 |
| 1024 | 22.9 | 9.6 | 13.0 | 15.8 | 是 |
| 4096 | 46.5 | 16.5 | 29.5 | 46.3 | 是 |

tokens 为 1 时切片本身就是连续的，原生实现不需要拷贝。

**两个候选的端到端结果。** decode 一步和 3.4.4 节是同一采集条件（ShareGPT QPSinf，并发约 200，带 profiler）。0.6B 的图里有同一段，两个候选对它同样生效，所以一起列出。

| decode 一步 | default | Inductor（3.4.4 节的结果） | 候选一 | 候选二 |
|---|---|---|---|---|
| 30B，窗口 1 | 25.73 ms | 26.06 ms（+1.3%） | 25.51 ms（-0.9%） | 26.04 ms（+1.2%） |
| 30B，窗口 2 | 25.66 ms | 26.16 ms（+1.9%） | 25.60 ms（-0.2%） | 26.10 ms（+1.7%） |
| 0.6B，窗口 1 | 14.32 ms | 15.42 ms（+7.6%） | 13.35 ms（-6.8%） | 14.48 ms（+1.1%） |
| 0.6B，窗口 2 | 14.35 ms | 13.87 ms（-3.4%） | 13.28 ms（-7.5%） | 13.78 ms（-4.0%） |

精度（8 条固定 prompt，对 eager，判据见 2.4 节）：

| 模型 | Inductor 的版本 | PR 前 3 token | 完整 token 一致 | logprob 平均绝对差 | 最大绝对差 |
|---|---|---|---|---:|---:|
| 30B | 3.4.1 节的结果 | 0/8 | 0/8 | 0.312 | 3.125 |
| 30B | 候选一：让融合 pass 命中 | 0/8 | 0/8 | 0.310 | 3.695 |
| 30B | 候选二：逐位复刻的 RMSNorm kernel | 0/8 | 0/8 | 0.312 | 3.125 |
| 0.6B | 3.5.1 节的结果 | 8/8 | 8/8 | 0.000 | 0.000 |
| 0.6B | 候选一：让融合 pass 命中 | 7/8 | 2/8 | 0.059 | 1.500 |
| 0.6B | 候选二：逐位复刻的 RMSNorm kernel | 8/8 | 8/8 | 0.000 | 0.000 |

**候选一达到了性能目标，但改变了数值。** 30B 的 decode 一步相对 default 从 +1.3%～+1.9% 变成 -0.9%～-0.2%，`RmsNorm` 从每步 97 个回到 1 个，`split_qkv_rmsnorm_rope_simt_kernel` 每步 48 个，与 default 相同。30B 的精度不变（PR 前 3 token 0/8，完整 token 一致 0/8）；0.6B 的 PR 前 3 token 从 8/8 变成 7/8，完整 token 一致从 8/8 变成 2/8，logprob 最大绝对差从 0.000 变成 1.500，8 条 prompt 里第一次出现不同 token 的位置是 56、1024、12、4、36、79、139、1024。融合 kernel 里的 RMSNorm 和 RoPE 是 vllm-ascend 的 Triton 实现，与 eager 用的原生算子不是同一个计算，差别就来自这里。所以不采用。

**候选二不改变数值，但没有带来性能改善。** 30B 的 decode 一步相对 default 从 +1.3%～+1.9% 变成 +1.2%～+1.7%；每步的 `aclnnContiguous_Slice` 从 96 个降到 0 个，原生 `RmsNorm` 从每步 97 个降到 1 个，换成 `rms_norm_kernel` 每步 96 个。0.6B 的三项结果与修改前相同（PR 前 3 token 8/8，完整 token 一致 8/8，logprob 最大绝对差 0.000）。30B 的 PR 前 3 token 和完整 token 一致与修改前相同（0/8、0/8），8 条 prompt 第一次出现不同 token 的位置也相同，约束它的仍然是 NormQuant（3.4.1 节）。0.6B 的 decode 一步相对 default 从 -3.4%～+7.6% 变成 -4.0%～+1.1%。

端到端的收益远小于微基准给出的期望。服务里 `rms_norm_kernel` 每次调用 8.2 μs，q、k 两次是每层 16.5 μs；它替掉的两个原生 `RmsNorm` 加两次拷贝在服务里是每层 18.2 μs，每层只省了 1.7 μs。同样的 q、k 切片（200 个 token）在微基准里两种做法都快得多：

| 运行方式 | 逐位复刻的 kernel，q、k 两次 | 原生实现直接读切片，q、k 两次 |
|---|---:|---:|
| 微基准，Triton 直接启动 | 7.9 μs | 14.7 μs |
| 微基准，Inductor 编译出来的 kernel（与直接启动的结果逐位相同） | 7.9 μs | — |
| 微基准，放进 NPU graph 里回放 | 9.6 μs | 13.0 μs |
| 真实服务的 decode 一步里 | 16.5 μs | 18.2 μs |

微基准用 torch_npu 的 profiler 统计 device kernel 时间，与 2.6 节第三层相同。kernel 在服务里比单独运行慢一倍，原生算子只慢两到三成，这个差别的原因没有定位。

**结论。** 相对本批 default 的回退来自同一处修复的两面：Inductor 这一段不再融合，多出三次拷贝；default 这一段得到融合 kernel（修复的副作用）。候选一让 Inductor 也用上这个融合 kernel，30B 的 decode 一步与 default 持平并略快，但融合 kernel 的数值与 eager 不同，0.6B 的精度随之变差，不采用。这也意味着本批的 default 在这一段上用的同样是不与 eager 逐位一致的 kernel；default 对 eager 的精度本批没有测。候选二与 eager 逐位相同，但它的 kernel 在服务里不够快，30B 的 decode 一步相对 default 仍是 +1.2%～+1.7%，没有解决问题。在精度不变的前提下让 30B 持平，还缺两件事：查清 `rms_norm_kernel` 在服务里变慢的原因，以及把 q、k 两次调用合成一次启动。

本文其余部分的 Inductor 结果都不包含这两个改动。两个补丁在 `server-results/precision-fix-perf/20261209_01/qknorm_fix/`：`qknorm_rope_fusion_pass.patch`（57 行新增、6 行删除）和 `rmsnorm_lowering_596b2fb2c2.patch` 加同目录下的 `rms_norm_lowering_596b2fb2c2.py`；候选一的补丁没有提交，候选二的两个文件取自提交 [`596b2fb2c2`](https://gitcode.com/AllenGuanC/pytorch/commit/596b2fb2c2c9f7a5d16e3618b150cd2f3d9e25a6)；实验容器里已经还原。

### 3.5 Qwen3-0.6B

#### 3.5.1 精度

精度为 PR 前 3 token 8/8、完整 1024-token 8/8、logprob 差 0。

#### 3.5.2 加速比
在线：

| 负载 | 并发上限 | 吞吐加速比 | TPOT 加速比 | TTFT 加速比 | default 吞吐 → Inductor |
|---|---:|---:|---:|---:|---:|
| ShareGPT QPS4 | 128 | 1.003 [0.999, 1.006] | 0.954 [0.868, 1.040] | 0.910 [0.820, 1.001] | 997.0 → 999.7 |
| ShareGPT QPS16 | 128 | 0.990 [0.983, 0.996] | 0.994 [0.960, 1.028] | 1.091 [1.038, 1.145] | 3715.6 → 3677.4 |
| ShareGPT QPSinf | 256 | 1.029 [0.978, 1.081] | 1.019 [0.978, 1.060] | 1.071 [0.973, 1.169] | 12863.9 → 13221.5 |
| 随机 8192/1024 | 128 | 1.051 [1.023, 1.078] | 1.040 [1.010, 1.069] | 1.204 [1.193, 1.215] | 1395.2 → 1464.1 |
| 随机 8192/1024 | 256 | 1.005 [0.986, 1.023] | 1.001 [0.987, 1.015] | 1.051 [0.970, 1.132] | 1526.4 → 1533.0 |

在线没有稳定方向。QPSinf 两轮是 0.978 / 1.081，default 两轮 13224 / 12504 tok/s、Inductor 12927 / 13516，两条路径各自两轮相差 5.8% 和 4.5%。随机 8192 的吞吐在 128 下快 5.1%，在 256 下快 0.5%，两个取值相差 4.6 个百分点；QPS4 的 TPOT 两轮是 1.040 / 0.868，QPS16 的 TTFT 两轮是 1.145 / 1.038。同一条路径不同服务实例之间的波动和两条路径之间的差异是同一个量级，两轮数据分不出修复的影响。

离线（并发上限 1024）：

| 离线测试 | 指标 | 加速比中位数 | 各轮 | default → Inductor |
|---|---|---:|---|---:|
| latency | avg | 1.146 | 1.082 / 1.379 / 1.210 / 0.983 | 0.675 s → 0.581 s |
| latency | p99 | 1.262 | 1.133 / 1.497 / 1.391 / 0.971 | 0.862 s → 0.692 s |
| throughput | tokens/s | 0.988 | 0.987 / 1.080 / 0.867 / 0.989 | 16411.9 → 16485.6 |

第 4 轮 latency（0.983）落在前三轮范围之外，方向从正变负。四轮在 0.97～1.50 之间无规律波动，给不出稳定的离线加速比。

#### 3.5.3 decode 每步的算子变化

对齐 2 个 decode 步；每步 kernel 启动 default 330 次 → Inductor 359 次；device 时间 default 1503 μs → Inductor 1479 μs。
| 组 | Inductor kernel | 来源 | 次数/步 | 耗时/步 | 消失的 default 原生算子 | 次数/步 | 耗时/步 | 净变化 |
|---|---|---|---:|---:|---|---:|---:|---:|
| QK-norm + RoPE 拆分 | `_triton_rope` | vllm-ascend 手写 Triton kernel | 28 | 80.3 μs | `split_qkv_rmsnorm_rope_simt_kernel` + `precompute_rope_cos_sin_kernel` | 28+28 | 280.6 μs | **-200.4 μs** |

这不是融合，是拆分：default 把 split+QK-norm+RoPE 融在一个手写 kernel 里；修复后 RMSNorm 回退原生，QK-norm 变成 56 次原生 `RmsNorm`（28 层×2，形状 `[1,16,128]` 和 `[1,8,128]`），RoPE 单独走 `_triton_rope`。

`RmsNorm` 计数 1→57，+174.9 μs（default 只有 final norm 一次）。算入后组净变化 **-25.5 μs**。

每步 device 时间的来源：

**一个 decode 步 Inductor 比 default 少花 24.5 μs**（1503 → 1479，−1.6%），来源：

| 来源 | 变化 | 时间 |
|---|---|---:|
| 拆分 | 手写融合 kernel 消失，换成 `_triton_rope` + 56 次原生 RmsNorm | −25.5 μs |
| 调用次数变多的原生算子 | 无（Cast 仍是 1 次） | 0 |
| 次数没变的 16 个算子 | 耗时抖动 | −0.6 μs |
| 新增的零散 kernel | 一个下标类型转换的 Triton kernel | +1.8 μs |
| 余数 | | −0.1 μs |

拆分后总时间略降，四项加起来正好等于差值。

**并发 1 和并发 200 的对比。** 上面是并发 1 时的情况：Inductor 的 device 时间每步 -24 μs（-1.6%）。QPSinf 负载下并发约 200 的 decode 一步，Inductor 的 device 忙碌每步 +386 μs、一步的时间每步 +23 μs，按调用次数分类的比较见 3.5.4。表里 default 的手写融合 kernel 是 RMSNorm 回退修复带来的，见 3.4.5 节。

#### 3.5.4 这个加速比怎么解释

先把负载的时间拆开看，三部分的定义见 2.6 节第一层。下表每格是 default → Inductor，取各轮均值；最后一列是吞吐加速比。

| 负载 | 并发上限 | 首 token 均值（ms） | decode 单步（ms） | 干扰项（ms） | 吞吐加速比 |
|---|---:|---|---|---|---:|
| ShareGPT QPS4 | 128 | 27.6 → 30.7 | 4.50 → 4.80 | 0.50 → 0.47 | 1.003 |
| ShareGPT QPS16 | 128 | 31.8 → 29.1 | 5.49 → 5.61 | 0.75 → 0.67 | 0.990 |
| ShareGPT QPSinf | 256 | 802.4 → 753.3 | 11.16 → 11.02 | 0.85 → 0.77 | 1.029 |
| 随机 8192/1024 | 128 | 474.4 → 394.3 | 4.53 → 4.66 | 0.75 → 0.41 | 1.051 |
| 随机 8192/1024 | 256 | 380.8 → 362.9 | 4.46 → 4.46 | 0.40 → 0.39 | 1.005 |

**decode 单步没有稳定的变化，所以加速比没有稳定的方向。** decode 单步在不同负载下有快有慢（-1.2%～+6.7%），首 token 也是有快有慢（-16.9%～+11.0%）。同一条路径的两个服务实例之间，QPSinf 的吞吐就相差 5.8% 和 4.5%，和两条路径之间的差别是同一个量级，两轮数据分不出修复的影响。

**decode 一步里的原因。** 从 kernel 看，0.6B 和 30B 是同一种拆分（3.5.3 节）：default 的融合 kernel 省下约 0.5 ms，Inductor 的 RMSNorm、RoPE 和切片拷贝多花约 0.8 ms，kernel 时间净多约 0.4 ms。但 0.6B 的 decode 一步里约 38% 的时间设备在等 Host，这段等待在两个采集窗口里的差别（+0.62 和 -0.88 ms）比 kernel 带来的差别大，所以显不出稳定的影响。

下面的两张表来自 QPSinf 负载运行中的 profiler 采集（方法见 2.6 节第三层）：先看一步的时间，再把 decode 一步里的 kernel 按调用次数分类，看时间差从哪一类来。

| 步的类型 | 步数 default / Inductor | 一步时间 default → Inductor | device 忙碌 default → Inductor | 空闲 default → Inductor |
|---|---|---|---|---|
| decode（并发约 200） | 196 / 197 | 14.34 → 14.36 ms（+0.2%） | 8.97 → 9.36 ms | 5.38 → 5.02 ms |
| 处理新请求的步（冷 prefill 窗口） | 24 / 20 | 36.39 → 41.56 ms（+14.2%） | 10.50 → 11.78 ms | 25.51 → 28.59 ms |

decode 一步里的 kernel 按调用次数分成三类。前两类对应 3.5.3 节表里的两组（消失的 default 算子、Inductor 新增的 kernel），每个 kernel 的明细在那里；这里把并发 200 时每一类的时间加起来：

| decode 一步里的 kernel（并发约 200） | kernel 个数 | 每步耗时 default | 每步耗时 Inductor | Inductor 减 default |
|---|---:|---:|---:|---:|
| default 调用得多、Inductor 减少或不再调用的 | 2 | 0.49 ms | 0.00 ms | -0.49 ms |
| Inductor 新增或调用得更多的 | 6 | 0.13 ms | 0.97 ms | +0.84 ms |
| 两边调用次数相同的 | 26 | 8.43 ms | 8.48 ms | +0.05 ms |
| 全部 kernel 合计 | 34 | 9.05 ms | 9.44 ms | +0.39 ms |

带 profiler 采到的一步比不带 profiler 时长 29%（default）和 30%（Inductor），所以这两张表只在两条路径之间比较。

### 3.6 不回放图的步里，两条路径的 Host 时间差在哪里

3.x.4 节的 kernel 表只覆盖 decode 步。decode 步在两条路径上都是一次图回放，两条路径的差别只能在 kernel 上。带新请求的步不是这样：它们不回放图，每层的每个算子由 Host 逐个下发，两条路径的差别落在 Host 上，device 侧的 kernel 耗时看不到。下面按四个问题展开：哪些步不回放图、不回放时两条路径各执行什么、每层的 Host 时间差在哪里、这个差别对加速比意味着什么。数据是 30B、35B、VL、0.6B 的冷 prefill 窗口，方法见 2.6 节第四层。

#### 3.6.1 哪些步不回放图

一步回不回放图由这一步的 token 数决定。`vllm/v1/cudagraph_dispatcher.py:272-279` 的 `dispatch()` 在 `num_tokens` 超过图捕获上限（`max_cudagraph_capture_size`，本报告的运行是 1024）时返回 `CUDAGraphMode.NONE`。QPSinf 的 200 条请求同时发出，30B 这一批的 prompt 共 44,405 个 token，调度器分 21 步处理，平均每步约 2,100 个，超过上限。

下表是 30B default 的冷 prefill 窗口里按时间顺序排开的四类步。窗口的第一个和最后一个步被窗口的起点和终点截断，不计。

| 步的类型 | 步数 | 一步时间 | device 忙碌占比 | 图回放次数 | kernel 启动次数 |
|---|---:|---|---|---|---|
| 请求到达之前的 decode 步 | 6 | 11.5～12.2 ms | 95% | 1 | 26～96 |
| 处理新请求的步 | 21 | 82.2～95.9 ms | 42%～49% | 0 | 996～1044 |
| 新旧请求混合、按分段图回放的步 | 2 | 48.4～78.5 ms | 36%～64% | 48～50 | 196～295 |
| 之后的 decode 步 | 14 | 24.9～25.1 ms | 96% | 1 | 71～106 |

decode 步的 token 数不超过并发上限 256，低于图捕获上限，整步回放一次，Host 每步只启动几十到一百个 kernel。处理新请求的步加上 prompt 的 token 就超过了上限，不回放，Host 每步逐个启动约一千个 kernel，一步的时间是 decode 步的 3.5 倍。混合步的 token 数不超过上限时按分段图回放，一步回放 48～50 次。

Inductor 的窗口从第一个处理新请求的步中间开始，没有请求到达之前的 decode 步；之后的结构相同：21 个不回放的步（一步 77.2～94.2 ms，device 忙碌 37.2～44.7 ms），然后是 decode 步。

#### 3.6.2 不回放图的步里，两条路径各执行什么

原因在 vllm-ascend 给 default 路径选的后端上。`vllm_ascend/compilation/compiler_interface.py` 的 `npugraph_ex_compile` 先尝试导入 npugraph_ex，容器里没有安装，于是回退到 torchair，并把配置设成 `mode = "reduce-overhead"`、`debug.run_eagerly = True`。这样 default 只用 Dynamo 和 AOTAutograd 把模型整理成一段一段的图并捕获成 ACL 图：捕获尺寸以内的步靠回放，其余的步由 Python 逐个调用算子，没有 Inductor 生成的代码。Inductor 路径在不回放的步里执行的是 Inductor 生成的代码。

证据是带 Python 调用栈的 trace（30B，两条路径各采一个窗口，窗口里有 11 个带新请求的步）。下表是几个函数在窗口里出现的次数：

| Python 函数 | default | Inductor |
|---|---:|---:|
| Inductor 生成代码的入口 `torch/_inductor/output_code.py:721` | 0 | 539 |
| AOTAutograd 的 `runtime_wrapper`（`torch/_functorch/_aot_autograd/runtime_wrappers.py:1129`） | 539 | 0 |
| `auto_functionalize` 的 `get_mutable_args_from_schema`（`torch/_higher_order_ops/auto_functionalize.py:482`） | 528 | 0 |
| `make_fx` 生成的 forward（帧名 `<eval_with_key>.N`） | 49 段，每段 11 次 | 0 |

default 的调用链从外到内是：vllm-ascend 的 `vllm_ascend/compilation/acl_graph.py:165` → vLLM 的 `vllm/compilation/piecewise_backend.py:357` → Dynamo 的 `torch/_dynamo/eval_frame.py:1423` → AOTAutograd 的 `torch/_functorch/aot_autograd.py:1269` → `runtime_wrappers.py:1129` 的 `runtime_wrapper`（对全部参数做 pytree 展开并记录 prologue）→ `torch/fx/graph_module.py:999` → `<eval_with_key>.N` 里逐个调用算子。539 是 49 段图乘 11 步。会修改输入的 vLLM 自定义算子（每层一次 `vllm::moe_forward`）还要经过 `auto_functionalized` 的 Python 回退：`auto_functionalize.py:394` 每次调用 `can_auto_functionalize`、`get_mutable_args_from_schema`，再克隆被修改的参数，然后经 `torch/_ops.py:534` 调用算子。528 是 48 层乘 11 步。

#### 3.6.3 每层的 Host 时间差在哪里

每层的 Host 时间是这一层里最外层算子的时间加上算子之间的空隙（方法见 2.6 节第四层）。下表每格是各算子分别取中位数再相加，单位毫秒。30B、VL、0.6B 的窗口各有 20 个左右不回放的步，按时间顺序分成前、后两半；35B 的窗口里只有 3～4 个完整的步，取全部。

| 模型 | 取哪些步 | 步数 default / Inductor | 每层 Host 时间 default | Inductor | Inductor 减 default |
|---|---|---:|---:|---:|---:|
| Qwen3-30B-A3B-W8A8 | 窗口前半段 | 10 / 10 | 1.50 ms | 1.67 ms | +0.17 ms（+11%） |
| Qwen3-30B-A3B-W8A8 | 窗口后半段 | 10 / 11 | 1.56 ms | 1.37 ms | -0.19 ms（-12%） |
| Qwen3.6-35B-A3B-W4A8-MXFP | 全部 | 4 / 3 | 3.01 ms | 2.61 ms | -0.40 ms（-13%） |
| Qwen2.5-VL-7B-Instruct | 窗口前半段 | 9 / 9 | 1.17 ms | 0.92 ms | -0.25 ms（-22%） |
| Qwen2.5-VL-7B-Instruct | 窗口后半段 | 10 / 10 | 1.22 ms | 0.93 ms | -0.29 ms（-24%） |
| Qwen3-0.6B | 窗口前半段 | 10 / 10 | 0.90 ms | 0.97 ms | +0.07 ms（+8%） |
| Qwen3-0.6B | 窗口后半段 | 11 / 11 | 0.93 ms | 1.02 ms | +0.10 ms（+10%） |

**两条路径的比较用后半段。** 30B 的 Inductor 窗口在前半段整体偏慢：前半段有 10 步，每个算子的 Host 时间都比后半段高 15%～49%，连两条路径共有的 vLLM 自定义算子 `vllm::moe_forward` 也是（每层 0.53 ms，后半段 0.41 ms），所以它不是这条路径多做或少做了什么。default 的窗口里做同样的比较，变化在 -8% 到 +1% 之间。原因没有定位。前半段的数也和不带 profiler 的结果对不上：如果它也代表 Inductor 的常态，整个 prefill 阶段两边的 Host 时间只相差 20 ms，而 3.4.2 节里 Inductor 的 prefill 阶段短了 247 ms（12%）。所以下面的比较用后半段，前半段只列在表里。

**30B：少的是小算子，多的是 QK-norm 和 RoPE。** 下表是后半段里 30B 每层的构成：

| Qwen3-30B-A3B-W8A8 每层的 Host 时间（窗口后半段） | default | Inductor |
|---|---:|---:|
| `vllm::moe_forward` | 0.44 ms | 0.41 ms |
| `vllm::unified_attention_with_output` | 0.42 ms | 0.42 ms |
| QK-norm 和 RoPE | 0.19 ms（`vllm::qkv_rmsnorm_rope_simt`，1 个算子） | 0.31 ms（`npu::npu_rms_norm` 2 次加 `vllm::npu_rotary_embedding`） |
| 其余 vLLM 自定义算子（`vllm::quantize`、`vllm::maybe_all_reduce_tensor_model_parallel`） | 0.06 ms | 0.10 ms |
| 其余由编译产物直接下发的算子（`npu::npu_quant_matmul`、`_C_ascend::npu_add_rms_norm_bias`、`npu::npu_add_rms_norm_quant`） | 0.11 ms | 0.13 ms |
| 只做视图和拷贝的小算子（`aten::as_strided`、`aten::view`、`aten::empty`、`aten::clone`、`aten::alias`、`aten::detach`） | 0.34 ms | 0 |
| 合计 | 1.56 ms | 1.37 ms |

Inductor 不再有 default 的 6 种小算子，每层少 0.34 ms。其中 `aten::as_strided` 每层 2 次，算子本身合计 3 μs，时间几乎都在它前面的空隙里（0.18 ms），也就是 default 在两个算子之间执行的 Python 代码。多出来的是 QK-norm 和 RoPE：default 是一个融合的自定义算子，Inductor 是 2 次原生 RMSNorm 加 RoPE（3.4.3 节的拆分；default 的这个融合算子是 RMSNorm 回退修复带来的，见 3.4.5 节），每层多 0.12 ms；其余算子前后的时间合计多 0.05 ms。两条路径相同的部分是 vLLM 自己的 Python 自定义算子 `vllm::moe_forward` 和 `vllm::unified_attention_with_output`，合计 0.86 ms 对 0.84 ms，占每层 Host 时间的一半以上：两个后端都不编译它们，它们决定了这类步 Host 时间的下限。

其余三个模型列的是只在一条路径上出现的算子（一条路径上每层不到 5 μs 的算子算作不出现；每层 Host 时间，后半段，35B 是全部步），两边都有的算子给合计：

| 模型 | 只在 default 上出现的算子 | 每层 Host 时间 | 只在 Inductor 上出现的算子 | 每层 Host 时间 | 两边都有的算子 default | Inductor |
|---|---|---:|---|---:|---:|---:|
| Qwen3.6-35B-A3B-W4A8-MXFP | `aten::view`、`aten::as_strided`、`aten::clone`、`aten::add`、`aten::detach`、`aten::zeros`、`aten::empty`、`aten::split_with_sizes`、`aten::split`、`aten::empty_like`、`aten::_unsafe_view` | 0.46 ms | 5 个 Triton 融合 kernel（`fused__unsafe_view_clone_view_0`、`fused_add_npu_add_rms_norm_1`、`fused_clone_split_2`、`fused_zeros_4`、`fused_clone_split_3`） | 0.11 ms | 2.55 ms | 2.50 ms |
| Qwen2.5-VL-7B-Instruct | `aten::view`、`aten::slice_scatter`、`aten::clone`、`aten::copy`、`aten::split_with_sizes`、`aten::empty`、`aten::detach` | 0.35 ms | 4 个 Triton 融合 kernel（`fused_copy_split_with_sizes_3`、`fused_clone_npu_mrope_split_with_sizes_1`、`fused_clone_npu_mrope_split_with_sizes_2`、`fused_clone_npu_mrope_split_with_sizes_0`）、`aten::as_strided`、`aten::copy_`、`aten::to`、`aten::_debug_has_internal_overlap`、`aten::empty_strided` | 0.16 ms | 0.87 ms | 0.77 ms |
| Qwen3-0.6B | `vllm::qkv_rmsnorm_rope_simt`、`aten::view`、`aten::empty`、`aten::detach` | 0.36 ms | `vllm::npu_rotary_embedding`、`npu::npu_rms_norm` | 0.38 ms | 0.57 ms | 0.64 ms |

**35B、VL：去掉的是算子之间的视图和拷贝。** Inductor 不再在两个算子之间做 `aten::` 的视图、拷贝和小张量操作，换来少量 Triton 融合 kernel 和个别小算子。只在一条路径上出现的算子一进一出，35B 每层少 0.35 ms，VL 少 0.19 ms；两边都有的算子再少 0.05 ms 和 0.10 ms。

**0.6B：方向相反。** QK-norm 和 RoPE 的拆分与 30B 相同，这一处每层多 0.12 ms。去掉的小算子只有 `aten::view`、`aten::empty`、`aten::detach`，合计 0.10 ms，抵不过它。两边都有的算子里，`vllm::unified_attention_with_output` 的 Host 时间多 0.04 ms，`vllm::unquantized_gemm` 多 0.02 ms；这一部分合计多 0.07 ms。

#### 3.6.4 对加速比意味着什么

Host 侧省下的时间只有在这类步由 Host 决定步长时才会变成步长。下表取冷 prefill 窗口里全部处理新请求的步（含混合步），与 3.x.4 节的步表是同一组数：

| 模型 | 一步时间 default | Inductor | device 忙碌 default | Inductor | device 忙碌占比 default | Inductor | 步长由谁决定 |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen3-30B-A3B-W8A8 | 87.99 ms | 82.35 ms | 40.56 ms | 42.46 ms | 46% | 52% | Host |
| Qwen3-0.6B | 36.39 ms | 41.56 ms | 10.50 ms | 11.78 ms | 29% | 28% | Host |
| Qwen3.6-35B-A3B-W4A8-MXFP | 168.24 ms | 164.32 ms | 149.34 ms | 146.00 ms | 89% | 89% | device |
| Qwen2.5-VL-7B-Instruct | 76.45 ms | 74.99 ms | 76.41 ms | 74.96 ms | 100% | 100% | device |

- **30B、0.6B：这类步由 Host 决定步长。** device 只忙一半（30B）或不到三分之一（0.6B），其余时间设备在等 Host 下发。30B 的 48 层里 Inductor 每步少 9.2 ms 的 Host 时间（每层少 0.19 ms），后半段里一步时间少 10.2 ms，两者相符。不带 profiler 时 30B 在 QPSinf 上的 prefill 阶段短 12%（3.4.2 节），这是它首 token 更快的来源。0.6B 方向相反：后半段里 Inductor 每层的 Host 时间多 10%，一步时间多 9%。
- **35B、VL：这类步由 device 决定步长。** device 忙 89% 和 100%，Host 的时间藏在 device 后面：Inductor 每层的 Host 时间少 13% 和 24%，一步时间只少 2.3% 和 1.9%。所以 35B 首 token 的差别（3.2.4 节）和 VL 的收益（decode 单步，3.3.4 节）都不来自这里。

处理新请求的步里 device 只忙一半是否可信（上表 30B 的 46%），在 30B 的这份 trace 上核对过四处：

- 同一份 trace 里之后的 decode 步的占比是 96%，统计方法没有整体偏低。
- 46% 只算计算和拷贝类 kernel。把 device 流上的所有任务都算上（包括不做计算的 NOP 任务），这些步是 54%；两种算法下设备都有一半左右的时间空闲。
- 从 Host 侧独立算：后半段每层 1.56 ms，48 层是 75 ms；一步 90 ms，两者之差 15 ms 是各层之外的时间（调度、准备输入、采样），数量上合理。
- 不带 profiler 的两轮里，default 从第一个首 token 到最后一个首 token 用了 1.93 s 和 1.61 s，折合每个带新请求的步 92 ms 和 77 ms（带 profiler 时 89 ms）。如果这类步由 device 决定（每步 41 ms），全部首 token 应在 1.1 s 左右出来，实际是 2.17 s 和 1.85 s。

这一节有三点局限：每条路径只有一个冷 prefill 窗口，后半段的比较是十步对十步；Inductor 窗口前半段整体偏慢的原因没有定位；带 profiler 时 Host 更慢，这里的步长只在两条路径之间比较，不用来代替 2.5 节的实测。

## 4. 环境限制

### 4.1 27B 离线在 vLLM 默认的并发上限下起不来

27B 的离线测试不传 `--max-num-seqs` 时，default 和 Inductor 两条路径的引擎都在初始化 KV cache 时退出。单独复现一次（`vllm bench latency --model /mnt/weight/Qwen3.8-27B --max-model-len 40960 --input-len 32 --output-len 128 --batch-size 8`），完整报错是：

```text
ValueError: max_num_seqs (1024) exceeds available Mamba cache blocks (519).
Each decode sequence requires one Mamba cache block, so CUDA graph capture cannot proceed.
Please lower max_num_seqs to at most 519 or increase gpu_memory_utilization.
```

原因分三步：

1. **默认值是 1024。** 不传 `--max-num-seqs` 时，vLLM 按 `vllm/engine/arg_utils.py` 的 `get_batch_defaults` 取默认值，分两种情况：解析默认值时能查到设备显存，且不低于 70 GiB，给 1024；查不到显存，给 256。vllm-ascend 的 `get_device_total_memory`（`vllm_ascend/platform.py`）在 torch_npu 初始化前直接抛 `NotImplementedError`，属于后一种。所以同一个默认值在这批离线日志里有两个取值，可以从启动日志里的 `max_num_batched_tokens` 分辨：27B 和 35B-W4A8-MXFP 是 16384，对应 1024；0.6B、30B、VL 是 8192，对应 256。`vllm/config/scheduler.py` 的 `DEFAULT_MAX_NUM_SEQS = 128` 只是使用场景不在分档表里时的兜底值，这一批没有落到它。
2. **27B 的 Mamba 缓存只有 519 块。** 27B 的 KV cache 配置含 Mamba 类型的层（`kv_cache_config.has_mamba_layers` 为真）。KV cache 分配完成后（日志 `Available KV cache memory: 28.39 GiB`），Mamba 缓存的块数 `num_blocks` 是 519，这个数来自报错信息。
3. **完整 decode 图要求每个序列占一块。** `cudagraph_mode` 含 FULL 时，`vllm/config/compilation.py:1517-1528` 的 `resolve_cudagraph_mode_and_sizes` 在 `max_num_reqs > kv_cache_config.num_blocks` 时直接抛出上面的错误。调用点是 vllm-ascend 的 `vllm_ascend/patch/worker/patch_model_runner.py:158`（`initialize_kv_cache`），调用链依次经过 `vllm_ascend/worker/worker.py:1506` 和 `vllm_ascend/worker/v2/model_runner.py:514、463`。这是 vLLM 上游的通用检查，与 torch_npu 的修改无关，所以两条路径都失败。

显式传一个不超过 519 的并发上限即可启动。本报告中 27B 的离线结果用的是 256，与脚本更新后其他测试的取值一致。在线测试一直显式传并发上限（128 或 256），不受这个问题影响。其余四个模型的离线在默认的 1024 下正常启动。

### 4.2 共享卡上的外部进程

**主批次（五个模型顺序执行）。** 运行期间 `npu_run` 记录到 5 次其他容器进程短暂落到正在使用的 7 号卡上。其中一次（VL serving 第 1 次运行，宿主机 PID 2819788）恰好在引擎启动时占用显存，导致 `Available KV cache memory: 0.91 GiB`，EngineCore 启动失败。这次失败不影响报告，VL 的在线结果来自另一次完整运行。其余 4 次没有造成失败。

**并发上限 256 的 QPSinf 批次（最多四个模型同时运行）。** `npu_run` 在卡 0、1、4、5 上共记录了 12 条“运行期出现外来 NPU 进程”（35B 7 条、27B 3 条、VL 和 30B 各 1 条），VL 和 30B 的结束行因此标成 `shared`。逐条核对的情况：

- 27B（卡 1）和 35B（卡 4）上各有一个长驻 PID（宿主机 3178267、3523440），是 `npu_run` 自己的占位进程 `holder.py`，在宿主机上按启动时间和命令行、在容器里按 PID 都对得上，属于误报。
- 其余 7 个 PID 只出现一两次就消失，事后查不到归属，不能确认是本任务的进程还是其他容器的进程。其中一条和压测客户端的进度条写在同一行，即客户端进程刚启动时被记了一次。
- 这 12 条记录的时间全部落在本任务自己的服务启动阶段（第一个请求之前）、服务退出或两条路径交接的几秒内、以及每个负载开始和结束的时刻，负载稳定运行期间没有记录。
- 五个模型每个服务实例的 `Available KV cache memory` 在同一模型内一致（最大相差 0.33 GiB），说明启动时的显存探测没有受到其他进程影响。

所以这批结果可以按独占卡的结果使用。

**27B 四种在线负载的批次（并发上限 256）。** 这一组的第 2 轮 default 在跑随机 8192/1024 时，卡 6 上出现了其他容器的进程（宿主机 PID 56349）：该负载的耗时从 134 s 变成 237 s，服务退出后这张卡 5 分钟内没有回到空闲，runner 按超时退出，第 2 轮的 Inductor 没有运行。这一轮的数据不采用。报告里 27B 在线表的第 1 轮来自这次运行，第 2 轮来自另一次单独的完整运行（`round2_Qwen3.8-27B`）；那一次里 `npu_run` 记录的两条外来进程分别在 Inductor 服务启动阶段和最后一个负载结束之后，各负载的绝对吞吐与第 1 轮逐项一致（例如 QPSinf 的 default 1393.8 / 1397.2 tok/s、Inductor 1398.8 / 1393.1 tok/s）。

## 5. 原始 Qwen3.8-27B 对照

原始 Inductor 使用原始的 RMSNorm 分解，不传 `emulate_precision_casts`。精度复用同一组 eager 参考。性能部分两条路径各自对照同一批次里运行的 default，负载、capture-size 和并发上限相同：在线四种负载的并发上限都是 256，各 2 轮；离线两条路径的并发上限都是 1。

### 5.1 精度对照

| 路径 | PR 前 3 token | 完整 1024-token | 最大 logprob 绝对差 |
|---|---:|---:|---:|
| 原始 Inductor | 7/8 | 3/8 | 3.500086 |
| 修复后 Inductor | 8/8 | 8/8 | 0 |

### 5.2 性能对照

在线（并发上限 256，各 2 轮；方括号内是各轮范围）：

| 负载 | 修复后 吞吐 | 原始 吞吐 | 修复后 TPOT | 原始 TPOT | 修复后 TTFT | 原始 TTFT |
|---|---|---|---|---|---|---|
| ShareGPT QPS4 | 1.001 [1.001, 1.001] | 1.001 [1.001, 1.002] | 1.013 [1.001, 1.025] | 1.019 [1.016, 1.023] | 1.021 [1.011, 1.031] | 1.025 [1.013, 1.038] |
| ShareGPT QPS16 | 1.001 [1.001, 1.001] | 1.003 [1.002, 1.005] | 1.001 [1.001, 1.001] | 1.005 [1.004, 1.007] | 0.999 [0.998, 0.999] | 0.998 [0.995, 1.001] |
| ShareGPT QPSinf | 1.000 [0.997, 1.004] | 1.004 [1.001, 1.007] | 1.002 [0.997, 1.007] | 1.006 [1.001, 1.011] | 0.993 [0.987, 1.000] | 1.002 [1.001, 1.002] |
| 随机 8192/1024 | 1.007 [1.007, 1.007] | 1.008 [1.008, 1.008] | 1.010 [1.002, 1.019] | 1.009 [0.991, 1.027] | 0.991 [0.940, 1.042] | 1.007 [0.900, 1.114] |

离线（并发上限 1；修复后 3 轮，原始对照 1 轮）。这一组只用于两条路径之间的比较，与第 3.1 节并发上限 256 的离线结果不是同一配置。

| 离线测试 | 指标 | 修复后 Inductor | 原始 Inductor |
|---|---|---|---|
| latency | avg | 1.007 / 1.007 / 1.008 | 1.007 |
| latency | p99 | 1.007 / 1.008 / 1.008 | 1.004 |
| throughput | tokens/s | 1.003 / 1.002 / 1.003 | 1.003 |

两条路径相比，在线四种负载的吞吐中位数每格相差不超过 0.4 个百分点，TPOT 不超过 0.6 个，TTFT 不超过 1.6 个；离线三项的中位数相差不超过 0.3 个百分点。精度修复在 27B 上没有带来可分辨的性能变化。

## 数据来源

- 修复后精度与 2026-12-08 的 profiling 原始数据：`server-results/precision-fix-perf/20261208_01/`。
- 修复后性能（并发上限 128 的在线、并发上限 1024 的离线，含 `followup/` 下的追加轮次）：`server-results/precision-fix-perf/20261209_01/fixed/`，汇总在 `perf_summary.json`。
- 并发上限 256 的结果：`server-results/precision-fix-perf/20261209_01/qpsinf_rerun/`。`fixed_<模型>/` 是其余四个模型的 QPSinf 和随机 8192/1024；`full_Qwen3.8-27B/` 的第 1 轮和 `round2_Qwen3.8-27B/` 是 27B 的四种在线负载（`full_Qwen3.8-27B/` 的第 2 轮不采用，原因见 4.2 节）；`engine_Qwen3.8-27B/` 是 27B 的离线。
- 27B 原始对照：并发上限 256 的在线结果在 `qpsinf_rerun/original_Qwen3.8-27B/`（QPSinf、随机 8192/1024）和 `qpsinf_rerun/original_q4q16_Qwen3.8-27B/`（QPS4、QPS16）；并发上限 1 的离线 1 轮在 `server-results/precision-fix-perf/20261209_01/original/`。
- 27B 离线在 vLLM 默认并发上限下启动失败的复现日志：`server-results/precision-fix-perf/20261209_01/repro_q27.log`。
- 真实负载的 profile：`server-results/precision-fix-perf/20261209_01/load_profile_02/`，`analysis/<模型>__<窗口>.json` 是每个窗口的逐步和逐 kernel 统计（窗口名 `prefill`、`decode`、`decode_b`），`profile_summary.txt` 是五个模型的汇总。
- 3.4.5 节的两个候选：`load_profile_fix_01/`、`precision_fix_01/` 是候选一的 profile 和精度，`load_profile_fix_02/`、`precision_fix_02/` 是候选二的；`qknorm_fix/` 里是两个补丁、候选一的命中数（`diag_qknorm_fix_01/fused_counts.txt`）和微基准（`bench/`）。
- 3.6 节的 Host 侧分析：`host_analysis/layer_profile/<模型>.json` 是处理新请求的步里每层每个算子的 Host 时间（按步），`host_analysis/step_list_30b.txt` 是 30B 冷 prefill 窗口里逐步的回放次数和 device 时间，`host_analysis/stack/` 是带 Python 调用栈的窗口里的函数计数、调用链和一步的时间；带调用栈的原始 trace 在服务器的 `load_profile_stack_01/`。
- 3.4.5 节 default 融合的来源：`qknorm_fix/pattern_form_dec.txt`、`qknorm_fix/pattern_form_nov.txt` 是 `qknorm_pattern_form.py` 在两个容器里的输出，`qknorm_fix/diag_qknorm_default_01_pass_lines.txt` 是用 default 路径带调试日志启动 30B 时这个 pass 的输出，`qknorm_fix/commits_ab.txt`、`qknorm_fix/pass_two_commits.txt` 是两个容器的 vllm-ascend 提交对比；11-23 那一批的 device 算子统计在 `server-results/benchmark/20261123_30b_fixed1_256_prefill_profile_01/comparison/operator_events.csv`。
- 逐算子映射：`20261208_01/fixed/profile/<模型>/comparison/kernel_map.json` 和 `fusion_tables.json`，总表 `fusion_tables_all.json`。
- 服务器结果：`/home/z00896543/validation/cann930b1_20261128_1110/results/precision_fix_perf_20261209_01/`。
- 修复代码：torch_npu 在 fork（GitCode `AllenGuanC/pytorch`）的分支 [`hanya/fix/inductor_fix_precision_1210`](https://gitcode.com/AllenGuanC/pytorch/tree/hanya/fix/inductor_fix_precision_1210)，提交 [`00e28d9f`](https://gitcode.com/AllenGuanC/pytorch/commit/00e28d9f1816ee212ff8ff684ba769b0ab0b8070)（2.1 节的两处修改）和 [`07be1c79`](https://gitcode.com/AllenGuanC/pytorch/commit/07be1c7907531b811f83ae430abcf40dab1dba13)（单测和输入数据）；vllm-ascend 在 fork（GitHub `Allen-C-Guan/vllm-ascend`）的同名分支 [`hanya/fix/inductor_fix_precision_1210`](https://github.com/Allen-C-Guan/vllm-ascend/tree/hanya/fix/inductor_fix_precision_1210)，提交 [`1f0aaee`](https://github.com/Allen-C-Guan/vllm-ascend/commit/1f0aaee9170478055e78f13db6f2e1a0372d92bf)（配置归一化用例）；3.4.5 节的候选二在 torch_npu 的分支 [`hanya/feature/rmsnorm-cann-replica-1208`](https://gitcode.com/AllenGuanC/pytorch/tree/hanya/feature/rmsnorm-cann-replica-1208)，提交 [`596b2fb2c2`](https://gitcode.com/AllenGuanC/pytorch/commit/596b2fb2c2c9f7a5d16e3618b150cd2f3d9e25a6)。
- benchmark 工具改动：InfraDocs [`5e13e66`](https://github.com/Hanya001/InfraDocs/commit/5e13e6614fcbc1795456902a98eb14bbf25c8db0)（离线阶段增加 `--inductor-emulate-precision-casts`）、[`edfc92b`](https://github.com/Hanya001/InfraDocs/commit/edfc92b4468bd76e7f902be7eb9263c77de942d4)（离线 runner 增加 `--max-num-seqs`）、[`73a29f9`](https://github.com/Hanya001/InfraDocs/commit/73a29f9982d0cbc5bbdffc26fc040ae3707d59bf)（三个阶段统一传并发上限 256）。
