# vllm-ascend 接入 Inductor 后端的性能和精度分析

> 日期：2026-12-10。数据来自 2026-11-25 至 2026-12-07 的测试，各次测试的机器和软件版本见“测试环境”。

本文比较 vllm-ascend 把编译后端换成 Inductor 之后，模型在精度和性能上与现有运行方式的差别。精度有两项：Inductor 与 eager 在固定输入上的 token 和 logprob 对比，任务集上的准确率对比。性能有三项：A5 上的 15 个模型条目、DeepSeek-V4.1-Flash-1017 的四卡部署、A2 上的 12 个模型条目，比较的都是 Inductor 与 default。

## 三种运行方式

| 运行方式 | 含义 |
|---|---|
| eager | `enforce_eager=True`。模型代码原样执行，不编译，也不捕获图 |
| default | vllm-ascend 默认的图模式。启动时不带 `--compilation-config`，用 vllm-ascend 自带的 `AscendCompiler` 编译，并做 ACL 图捕获 |
| Inductor | 启动时带 `--compilation-config '{"backend":"inductor"}'`，由 torch_npu 的 Inductor 后端编译，同样做 ACL 图捕获 |

下文把 default 和 Inductor 叫作两条路径，eager 只用作精度对比的参照。

## 测试环境

| 测试 | 日期 | 机器与容器 | 软件 | 对应章节 |
|---|---|---|---|---|
| 固定输入的精度对比与问题定位 | 11-25 至 12-02 | a5-25，`inductor_214build_z00896543_20261120_1546`，CANN 9.2.0 | torch 2.13，vLLM 0.33.0，vllm-ascend 0.33.0（`0e82ba34`） | 1.2、1.3 |
| A5 性能（中大型条目） | 11-28 | 同上 | torch 2.13.0+cpu，torch_npu 2.13.0.post1+gitddd0c9f，vLLM / vllm-ascend 0.33.0（`0e82ba34`），triton-ascend 3.6.0.post2+git5aff558a | 2.2、2.3 |
| A2 性能总表 | 11-29 | shengteng116，`inductor_cann930b1_z00896543_20261129_0720`，Ascend 910B3（64 GB/卡），CANN 9.3.0-beta.1 | torch 2.13.0+cpu，torch_npu 2.13.0.post1+gitddd0c9f，vLLM / vllm-ascend 0.33.0（`0e82ba34`），triton-ascend 3.6.0.post2+git5aff558a | 2.5 |
| DeepSeek-V4.1-Flash-1017 四卡性能 | 12-06 | a5-25，`inductor_cann930b1_z00896543_20261128_1110`，CANN 9.3.0-beta.1 | torch 2.13.0+cpu，torch_npu 2.13.0.post1+gitd48bd73，vllm 0.33.0，vllm-ascend 0.33.0（工作区 `0e82ba3429f3`，有未提交的改动），triton-ascend 3.6.0.post2+git5aff558a | 2.4 |
| 完整任务集 | 12-07 | 同上 | 同上 | 1.4 |
| A5 性能（三个小模型，5 轮） | 12-07 | 同上 | 同上 | 2.2、2.3 |

不同容器的结果不能直接比大小：A5 性能总表里三个小模型的数字来自 CANN 9.3.0-beta.1 的容器，其余条目来自 CANN 9.2.0 的容器。

## 结论

| 方面 | 结论 | 详见 |
|---|---|---|
| 固定输入上的 token 和 logprob（Inductor 对 eager） | 只看每条输入的前 3 个 token，14 个模型里 5 个全部通过，其余 9 个有未通过的输入。差异来自三处：sigmoid 与乘法融合后少了一次中间舍入，独立的 RMSNorm 换了一种实现，NormQuant 融合。按模型把这三处改回与 eager 一致之后，14 个模型都是 8 条输入全部通过、logprob 差为 0。 | 1.2、1.3 |
| 任务集上的准确率 | 有全量结果的 5 个模型（Inductor 对 default），总分相差都在 1 个百分点以内；逐题看有 8% 到 21% 的题对错不同，两边各自答对的题数接近。其余 9 个模型只有 200 题抽样结果（Inductor 对 eager），在同一水平线上。 | 1.4 |
| A5 上的中大型模型 | 12 个条目基本持平。Qwen3-30B-A3B-W8A8、Qwen3-8B-W8A8、Qwen2.5-VL-7B-Instruct 在 ShareGPT QPS16 和 QPSinf 上的吞吐加速比在 1.026 到 1.052 之间。 | 2.2 |
| A5 上的三个小模型 | 用 5 轮的新数据替换原来两轮的数据。Qwen3-0.6B 的 6 个负载 5 轮都在阈值内；Qwen3.5-0.8B 的随机 8192/1024 是唯一按规则判为回退的组合，吞吐低约 5%，和服务实例之间的波动是同一个量级。 | 2.2 |
| 收益来自哪里 | Inductor 没有让矩阵乘、注意力这些计算 kernel 变快，省下的是夹在它们之间的小算子：Q/K 的 RMSNorm 与 QKV 切分合成一个 kernel，MoE 输入的拷贝不再需要，MRoPE 的切分与写回合并。Qwen3.5、3.6、3.8 一族已经把这些做成了自定义算子，所以基本持平。 | 2.3 |
| 三个小模型上 Inductor 融合了什么 | 只融合了大算子之间的小算子。Qwen3-0.6B 和 Qwen3-0.6B-W8A8 每次前向各有 58 个 Triton kernel，启动次数和 default 相同；Qwen3.5-0.8B 有 145 个，只少 7 次启动。 | 2.3 |
| DeepSeek-V4.1-Flash-1017 四卡 | `custom_ops` 的默认值补上之后，5 个负载里 4 个与 default 持平，ShareGPT QPS16 的吞吐低 5.7%，原因没有定位。 | 2.4 |
| A2 | 12 个条目基本持平，Qwen3.6-35B-A3B、它的 W8A8 版本和 Qwen3.5-0.8B 在长上下文负载上收益明显。 | 2.5 |

# 精度分析

## 1.1 精度标准

采用 vllm-ascend `accuracy_tests` 里公共函数 [`compare_logprobs()`](https://github.com/vllm-project/vllm-ascend/blob/d86f630b2292ded348ffcfe20050ea338698f384/tests/e2e/pull_request/utils.py) 的验证方法。这个函数先用 `enforce_eager=True` 把模型跑一遍，作为基线；再按配置的编译模式跑一遍。每条输入生成 3 个 token，逐项检查：

- **Prefill 的第 1 个 token**：两边的 token ID 必须完全相同，logprob 绝对误差默认不超过 **0.0689**。
- **Decode 的后 2 个 token**：两边 token 相同时直接比较 logprob；token 不同时，取基线一侧选中的那个 token，比较它在两边输出分布里的 logprob。绝对误差默认不超过 **0.1378**。

vllm-ascend 里调用这个函数的是 `tests/e2e/pull_request/` 下的正确性测试，例如 `two_card/test_shared_expert_dp_graph.py` 和 `two_card/test_qwen3_8_27b_dense_sp.py`，调用时传入模型的启动参数和一组固定输入。

## 1.2 Inductor 与 eager 在固定输入上的对比

输入是 8 条固定文本，4 条短输入、4 条长输入，多模态模型也只用文本输入。eager 和 Inductor 各生成 1024 个 token（`temperature=0`、`seed=0`，保存 Top-20 logprobs），Inductor 用默认的 O2 图模式。按 1.1 节的方法，每条输入只判定前 3 个 token。

- 每条输入遇到首个失败后，不再判定后面的 token；误差列只保留该模型这类失败中的**最大绝对误差**，不列多个误差值。
- 首 token 的 logprob 阈值是 **0.0689**，decode 的是 **0.1378**。
- `—` 表示 8 条输入里没有这类首失败。

| 模型 | PR 规则通过 | 首 Token 不同：失败输入数 | 首 Token logprob 最大误差（阈值 0.0689） | Decode logprob 最大误差（阈值 0.1378） |
|---|---|---|---|---|
| Qwen3-0.6B | 8/8 | — | — | — |
| Qwen3-0.6B-W8A8 | 0/8 | 4 | 0.407022 | 0.167986 |
| Qwen3.5-0.8B | 8/8 | — | — | — |
| Qwen2.5-VL-7B-Instruct | 8/8 | — | — | — |
| Qwen3-8B-W8A8 | 0/8 | 5 | 0.249067 | — |
| DeepSeek-V2-Lite | 8/8 | — | — | — |
| Qwen3.8-27B | 7/8 | — | 0.095963 | — |
| Qwen3.8-27B-W8A8 | 0/8 | 1 | 0.126826 | 0.422628 |
| Qwen3.8-27B-W8A8-MXFP8 | 6/8 | — | — | 0.235281 |
| Qwen3-30B-A3B-W8A8 | 1/8 | — | 0.330160 | 2.971161 |
| Qwen3.6-35B-A3B | 8/8 | — | — | — |
| Qwen3.6-35B-A3B-W8A8 | 5/8 | — | 0.194323 | 0.147242 |
| Qwen3.6-35B-A3B-W4A8-MXFP | 4/8 | 1 | 0.130833 | 0.219069 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | 5/8 | 1 | 0.144352 | — |

14 个模型里有 5 个 8 条输入全部通过，Qwen3.8-27B 通过 7 条，其余 8 个模型没有通过。首 token 就选得不一样的输入一共 12 条，全部出现在量化模型上；其余的失败是 logprob 超差。

Inductor 跑在图模式下，所以它和 eager 的差别同时包含编译和图捕获两部分，这张表不能把两者分开。

## 1.3 精度问题的来源

对算子逐个做单独测试和消融之后，找到三处让 logprob 产生较大误差的原因。三处的共同点是：eager 和编译路径在同一个计算上用了不同的数值实现。

1. **sigmoid 与乘法融合后，少了一次中间舍入。** eager 和 default 里，sigmoid 和后面的乘法是两个算子，sigmoid 的输出先舍入成 BF16 或 FP16，再去做乘法。Inductor 把两者融合进一个 kernel，在 FP32 里算完才写回，少了一次中间舍入。对应的修改是在 sigmoid 之后补上这次舍入，下表里写作“sigmoid 舍入”。
2. **独立的 RMSNorm 换了一种实现。** 这里说的是不带残差的 `npu_rms_norm`，比如 Qwen3 系列 Q、K 的归一化，不包括 NormQuant 融合算子里的 RMSNorm。eager 和 default 直接调用 CANN 的原生算子；Inductor 把它拆成平方、求均值、开方、相乘等基本算子（`torch_npu/_inductor/decomposition.py`），再用 Triton 实现。两者的数学公式相同，但平方和的归约顺序、倒数平方根指令和中间精度不同，结果不逐位相同。对应的修改是取消这个算子的 Inductor 分解、保留原生调用，下表里写作“原生 RMSNorm”。
3. **NormQuant 融合改变了量化的输入。** 出现在量化模型上。eager 里是两个算子：归一化算子把结果以 BF16 存下来，再由量化算子读出来做量化。编译路径把这两步换成 CANN 里现成的一个融合算子，比如动态量化的 `npu_add_rms_norm` 加 `npu_dynamic_quant` 换成 `npu_add_rms_norm_dynamic_quant`。算子级比较显示，融合与非融合的 residual 可以完全一致，但 scale 不完全一致，INT8 输出会相差少量整数值。这个融合 default 和 Inductor 都有、eager 没有，所以 eager 与 default 比较时同样会出现这个差异。对应的修改是用编译配置 `fuse_norm_quant=false` 关掉这个融合，下表里写作“关闭 NormQuant”。

这三项修改用来定位问题。“sigmoid 舍入”和“原生 RMSNorm”改的是 torch_npu 里 Inductor 的分解和代码生成，“关闭 NormQuant”是 vllm-ascend 的一个编译配置。

| 模型 | 最小有效诊断组合 | 完整 1024 token 的结果 |
|---|---|---|
| Qwen3-0.6B | 原生 RMSNorm | 8/8，logprob 差 0 |
| Qwen3-0.6B-W8A8 | 原生 RMSNorm + 关闭 NormQuant | 8/8，logprob 差 0 |
| Qwen3.5-0.8B | 原生 RMSNorm + sigmoid 舍入 | 8/8，logprob 差 0 |
| Qwen2.5-VL-7B-Instruct | 原生 RMSNorm | 8/8，logprob 差 0 |
| Qwen3-8B-W8A8 | 原生 RMSNorm + 关闭 NormQuant | 8/8，logprob 差 0 |
| DeepSeek-V2-Lite | 原生 RMSNorm | 8/8，logprob 差 0 |
| Qwen3.8-27B | 原生 RMSNorm + sigmoid 舍入 | 8/8，logprob 差 0 |
| Qwen3.8-27B-W8A8 | 原生 RMSNorm + sigmoid 舍入 + 关闭 NormQuant | 8/8，logprob 差 0 |
| Qwen3.8-27B-W8A8-MXFP8 | 原生 RMSNorm + sigmoid 舍入 | 8/8，logprob 差 0 |
| Qwen3-30B-A3B-W8A8 | 原生 RMSNorm + 关闭 NormQuant | 8/8，logprob 差 0 |
| Qwen3.6-35B-A3B | 原生 RMSNorm + sigmoid 舍入 | 8/8，logprob 差 0 |
| Qwen3.6-35B-A3B-W8A8 | 原生 RMSNorm + sigmoid 舍入 + 关闭 NormQuant | 8/8，logprob 差 0 |
| Qwen3.6-35B-A3B-W4A8-MXFP | 原生 RMSNorm + sigmoid 舍入 | 8/8，logprob 差 0 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | 原生 RMSNorm + sigmoid 舍入 | 8/8，logprob 差 0 |

这张表怎么读：

- “完整 1024 token 的结果”一列是三项修改全部打开时的结果：每条输入生成 1024 个 token，8 条输入的 token 序列都和 eager 相同，logprob 差为 0。
- “最小有效诊断组合”一列是每个模型至少要打开哪几项，只打开其中一部分时通不过。比如 Qwen3.8-27B 只保留原生 RMSNorm 时，8 条输入里只有 5 条的 token 一致。
- 三个静态量化的 W8A8 模型（Qwen3-0.6B-W8A8、Qwen3-8B-W8A8、Qwen3-30B-A3B-W8A8）的 sigmoid 舍入对生成代码没有影响，所以三项全开等价于表里的两项组合。这两项组合另外用 128 个 token 验证过，都是 8 条输入一致、差为 0。
- MX 量化的三个模型（Qwen3.8-27B-W8A8-MXFP8、Qwen3.6-35B-A3B-W4A8-MXFP、Qwen3.6-35B-A3B-W8A8-MXFP8）的图里也有 NormQuant 融合算子。在 Qwen3.8-27B-W8A8-MXFP8 上实测，融合开着时与 eager 逐值一致，所以不需要关闭；两个 35B 模型是按这个结果推断的，没有单独验证。

## 1.4 任务集结果

任务集结果分两部分。5 个模型做了完整的 MMLU（14,042 题）和 GSM8K（1,319 题），比较的是 default 与 Inductor。测试在 12-07，环境见“测试环境”；零样本提问，贪心解码（`temperature=0`），判分工具是 AISBench。

在不对上述问题进行修改的情况下，完整任务集的结果：

| 模型 | MMLU default | MMLU Inductor | 差值 | GSM8K default | GSM8K Inductor | 差值 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-27B | 83.29 | 83.51 | +0.22 | 96.13 | 96.06 | −0.07 |
| Qwen3.8-27B-W8A8 | 83.28 | 82.78 | −0.50 | 96.29 | 95.38 | −0.91 |
| Qwen3-30B-A3B-W8A8 | 81.19 | 80.87 | −0.32 | 93.33 | 93.03 | −0.30 |
| Qwen3.6-35B-A3B-W8A8 | 73.09 | 73.75 | +0.66 | 84.38 | 84.15 | −0.23 |
| Qwen3.5-0.8B | 53.50 | 53.06 | −0.44 | 54.06 | 54.59 | +0.53 |

差值是 Inductor 减 default，单位是百分点。两条路径的总分相差都在 1 个百分点以内，最大的是 Qwen3.8-27B-W8A8 的 GSM8K，Inductor 低 0.91 个百分点。逐题看，MMLU 上有 8% 到 21% 的题两条路径对错不同，两边各自答对的题数接近，抵消之后总分才接近。

其余 9 个模型没有完整任务集的结果，保留抽样 200 题的结果，比较的是 eager 与 Inductor：

| 模型及记录 | MMLU / GSM8K：eager → Inductor |
|---|---|
| Qwen3.6-35B-A3B BF16 | 78.0→77.5（-0.5 pp）/ 82.5→80.5（-2.0 pp） |
| Qwen3.6-35B-A3B-W4A8-MXFP | 72.5→72.5 / 80.0→74.5（-5.5 pp） |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | 72.5→78.5（+6.0 pp）/ 78.5→80.0（+1.5 pp） |
| Qwen3-0.6B BF16 | 52.0→55.5（+3.5 pp）/ 70.5→67.5（-3.0 pp） |
| Qwen3-0.6B-W8A8 | 43.0→50.0（+7.0 pp）/ 51.0→45.0（-6.0 pp） |
| Qwen3-8B-W8A8 | 80.0→82.5（+2.5 pp）/ 88.5→89.5（+1.0 pp） |
| DeepSeek-V2-Lite BF16 | 26.0→29.0（+3.0 pp）/ 11.0→12.5（+1.5 pp） |
| Qwen2.5-VL-7B-Instruct（文本） | 75.0→76.5（+1.5 pp）/ 87.0→85.5（-1.5 pp） |
| Qwen3.8-27B-W8A8-MXFP8 | 89.5→92.5（+3.0 pp）/ 93.5→94.5（+1.0 pp） |

由于是抽样 200 题，数据不是很稳定，不过可以看出还是在同一水平线上，没有特别大的误差。

# 性能分析

## 2.1 测试方法

### 负载

测试工具是 `vllm bench serve`，每个模型跑 6 个负载，分两类。

- **ShareGPT QPS 1、4、16、inf**：输入取自 ShareGPT 对话。QPS 是请求到达的速率，1、4、16 表示平均每秒到达 1、4、16 条，inf 表示全部请求同时到达。
- **随机 8192/1024、32768/1024**：输入长度固定。8192/1024 表示每条请求输入 8192 个 token、输出 1024 个 token。

请求条数和输出长度各批次略有差别，写在各自的章节里。

### 加速比

- **TTFT**（首 token 时延）：从发出请求到收到第 1 个 token 的时间。
- **TPOT**：首 token 之后，平均每个输出 token 的时间。
- **吞吐**：全部请求的输出 token 总数除以负载的持续时间。

加速比都按 Inductor 相对 default 计算：吞吐加速比是 Inductor 除以 default，TPOT 和 TTFT 加速比是 default 除以 Inductor。三项都是越大越好，等于 1 表示两条路径相同。

### 是否持平的判定

一轮里三项都在阈值内，这一轮算在阈值内。阈值是吞吐加速比不低于 0.95，TPOT 加速比不低于 0.9524，TTFT 加速比不低于 0.9091。

### 图捕获

捕获尺寸是 `[1,2,4,8,16,24,32,64,128,256,512,1024]`，上限 1024，两条路径相同。一步的 token 数不超过 1024 时走图回放，超过时直接执行编译后的图；这是两条路径共用的调度规则。

## 2.2 A5 性能测试结果

下表是 15 个条目、每个条目 6 个负载的结果。图捕获上限设为 1024，用来覆盖 prefill 长度，减少 host 侧下发 kernel 的开销。

12 个中大型条目在 11-28 测试，环境见“测试环境”：8 张卡同时使用，每个条目占一张卡（TP2 条目占两张）；每个条目跑 2 轮，每轮先 default 后 Inductor，每格是 2 轮的中位数。ShareGPT 的四个负载各 200 条请求（10 条预热），随机 8192/1024 是 32 条，随机 32768/1024 是 16 条。三个小模型的每格是 5 轮的中位数，见下面的说明。

| 模型 | 负载 | 吞吐加速比中位数 | TPOT 加速比中位数 | TTFT 加速比中位数 |
|---|---|---|---|---|
| Qwen3.6-35B-A3B-W8A8 | ShareGPT QPS1 | 1.001 | 1.035 | 1.011 |
| Qwen3.6-35B-A3B-W8A8 | ShareGPT QPS4 | 1.002 | 1.043 | 1.060 |
| Qwen3.6-35B-A3B-W8A8 | ShareGPT QPS16 | 1.012 | 1.011 | 1.019 |
| Qwen3.6-35B-A3B-W8A8 | ShareGPT QPSinf | 1.016 | 1.014 | 1.021 |
| Qwen3.6-35B-A3B-W8A8 | 随机 8192/1024 | 1.014 | 1.014 | 1.011 |
| Qwen3.6-35B-A3B-W8A8 | 随机 32768/1024 | 1.008 | 1.009 | 1.002 |
| Qwen3.6-35B-A3B | ShareGPT QPS1 | 1.000 | 1.010 | 0.966 |
| Qwen3.6-35B-A3B | ShareGPT QPS4 | 1.000 | 0.995 | 0.958 |
| Qwen3.6-35B-A3B | ShareGPT QPS16 | 0.999 | 0.998 | 0.994 |
| Qwen3.6-35B-A3B | ShareGPT QPSinf | 1.008 | 1.005 | 1.009 |
| Qwen3.6-35B-A3B | 随机 8192/1024 | 1.014 | 1.012 | 1.040 |
| Qwen3.6-35B-A3B | 随机 32768/1024 | 1.007 | 1.006 | 1.007 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | ShareGPT QPS1 | 1.000 | 1.012 | 1.034 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | ShareGPT QPS4 | 1.002 | 1.033 | 1.087 |
| **Qwen3.6-35B-A3B-W8A8-MXFP8** | **ShareGPT QPS16** | **1.032** | **1.032** | **1.063** |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | ShareGPT QPSinf | 1.025 | 1.018 | 1.029 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | 随机 8192/1024 | 1.008 | 1.009 | 0.994 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | 随机 32768/1024 | 1.009 | 1.013 | 0.986 |
| Qwen3.6-35B-A3B-W4A8-MXFP | ShareGPT QPS1 | 1.000 | 1.007 | 0.966 |
| Qwen3.6-35B-A3B-W4A8-MXFP | ShareGPT QPS4 | 1.001 | 0.993 | 0.990 |
| Qwen3.6-35B-A3B-W4A8-MXFP | ShareGPT QPS16 | 0.993 | 0.993 | 0.984 |
| Qwen3.6-35B-A3B-W4A8-MXFP | ShareGPT QPSinf | 1.000 | 1.004 | 0.994 |
| Qwen3.6-35B-A3B-W4A8-MXFP | 随机 8192/1024 | 1.013 | 1.015 | 0.988 |
| Qwen3.6-35B-A3B-W4A8-MXFP | 随机 32768/1024 | 1.007 | 1.009 | 0.998 |
| Qwen3.8-27B-W8A8 | ShareGPT QPS1 | 1.000 | 1.013 | 1.018 |
| Qwen3.8-27B-W8A8 | ShareGPT QPS4 | 1.001 | 1.021 | 1.152 |
| Qwen3.8-27B-W8A8 | ShareGPT QPS16 | 1.016 | 1.015 | 1.025 |
| Qwen3.8-27B-W8A8 | ShareGPT QPSinf | 1.011 | 0.992 | 1.014 |
| Qwen3.8-27B-W8A8 | 随机 8192/1024 | 1.011 | 1.012 | 1.006 |
| Qwen3.8-27B-W8A8 | 随机 32768/1024 | 1.009 | 1.008 | 1.011 |
| Qwen3.8-27B-W8A8-MXFP8 | ShareGPT QPS1 | 1.000 | 1.009 | 0.974 |
| Qwen3.8-27B-W8A8-MXFP8 | ShareGPT QPS4 | 1.001 | 1.007 | 1.018 |
| Qwen3.8-27B-W8A8-MXFP8 | ShareGPT QPS16 | 1.005 | 1.005 | 1.006 |
| Qwen3.8-27B-W8A8-MXFP8 | ShareGPT QPSinf | 1.009 | 1.015 | 1.006 |
| Qwen3.8-27B-W8A8-MXFP8 | 随机 8192/1024 | 1.011 | 1.011 | 1.007 |
| Qwen3.8-27B-W8A8-MXFP8 | 随机 32768/1024 | 1.006 | 1.007 | 1.003 |
| Qwen3.8-27B-W8A8-TP2 | ShareGPT QPS1 | 1.000 | 1.015 | 1.026 |
| Qwen3.8-27B-W8A8-TP2 | ShareGPT QPS4 | 1.003 | 1.008 | 1.017 |
| **Qwen3.8-27B-W8A8-TP2** | **ShareGPT QPS16** | **1.035** | **1.028** | **1.057** |
| Qwen3.8-27B-W8A8-TP2 | ShareGPT QPSinf | 1.008 | 1.006 | 1.009 |
| Qwen3.8-27B-W8A8-TP2 | 随机 8192/1024 | 1.009 | 1.010 | 1.002 |
| Qwen3.8-27B-W8A8-TP2 | 随机 32768/1024 | 1.004 | 1.007 | 0.995 |
| Qwen3-30B-A3B-W8A8 | ShareGPT QPS1 | 1.001 | 1.049 | 0.992 |
| Qwen3-30B-A3B-W8A8 | ShareGPT QPS4 | 1.003 | 1.053 | 1.031 |
| **Qwen3-30B-A3B-W8A8** | **ShareGPT QPS16** | **1.034** | **1.034** | **1.067** |
| **Qwen3-30B-A3B-W8A8** | **ShareGPT QPSinf** | **1.051** | **1.046** | **1.053** |
| **Qwen3-30B-A3B-W8A8** | **随机 8192/1024** | **1.053** | **1.051** | **1.080** |
| Qwen3-30B-A3B-W8A8 | 随机 32768/1024 | 1.013 | 1.017 | 0.992 |
| Qwen2.5-VL-7B-Instruct | ShareGPT QPS1 | 1.000 | 1.022 | 1.012 |
| Qwen2.5-VL-7B-Instruct | ShareGPT QPS4 | 1.000 | 1.053 | 1.027 |
| **Qwen2.5-VL-7B-Instruct** | **ShareGPT QPS16** | **1.043** | **1.051** | **1.240** |
| **Qwen2.5-VL-7B-Instruct** | **ShareGPT QPSinf** | **1.052** | **1.055** | **1.092** |
| Qwen2.5-VL-7B-Instruct | 随机 8192/1024 | 1.038 | 1.049 | 0.948 |
| Qwen2.5-VL-7B-Instruct | 随机 32768/1024 | 1.019 | 1.023 | 1.004 |
| DeepSeek-V2-Lite | ShareGPT QPS1 | 1.000 | 0.996 | 0.995 |
| DeepSeek-V2-Lite | ShareGPT QPS4 | 1.000 | 1.002 | 1.017 |
| DeepSeek-V2-Lite | ShareGPT QPS16 | 1.003 | 1.002 | 1.005 |
| DeepSeek-V2-Lite | ShareGPT QPSinf | 1.002 | 0.999 | 1.011 |
| DeepSeek-V2-Lite | 随机 8192/1024 | 1.006 | 1.004 | 1.027 |
| DeepSeek-V2-Lite | 随机 32768/1024 | 0.998 | 0.996 | 1.006 |
| Qwen3-8B-W8A8 | ShareGPT QPS1 | 1.000 | 1.030 | 1.003 |
| Qwen3-8B-W8A8 | ShareGPT QPS4 | 1.001 | 1.040 | 1.005 |
| **Qwen3-8B-W8A8** | **ShareGPT QPS16** | **1.026** | **1.032** | **1.195** |
| **Qwen3-8B-W8A8** | **ShareGPT QPSinf** | **1.039** | **1.039** | **1.034** |
| Qwen3-8B-W8A8 | 随机 8192/1024 | 1.025 | 1.029 | 0.979 |
| Qwen3-8B-W8A8 | 随机 32768/1024 | 1.005 | 1.005 | 1.010 |
| Qwen3.5-0.8B | ShareGPT QPS1 | 1.000 | 1.009 | 1.035 |
| Qwen3.5-0.8B | ShareGPT QPS4 | 1.001 | 1.062 | 1.083 |
| Qwen3.5-0.8B | ShareGPT QPS16 | 1.001 | 1.009 | 1.113 |
| Qwen3.5-0.8B | ShareGPT QPSinf | 1.000 | 0.994 | 0.960 |
| Qwen3.5-0.8B | 随机 8192/1024 | 0.952 | 0.948 | 1.006 |
| Qwen3.5-0.8B | 随机 32768/1024 | 0.998 | 0.996 | 1.003 |
| Qwen3-0.6B | ShareGPT QPS1 | 1.000 | 1.000 | 1.025 |
| Qwen3-0.6B | ShareGPT QPS4 | 1.000 | 1.023 | 1.042 |
| Qwen3-0.6B | ShareGPT QPS16 | 1.001 | 1.024 | 1.129 |
| **Qwen3-0.6B** | **ShareGPT QPSinf** | **1.033** | **1.029** | **1.028** |
| **Qwen3-0.6B** | **随机 8192/1024** | **1.073** | **1.061** | **1.383** |
| Qwen3-0.6B | 随机 32768/1024 | 1.011 | 1.011 | 1.005 |
| Qwen3-0.6B-W8A8 | ShareGPT QPS1 | 1.000 | 0.990 | 0.987 |
| Qwen3-0.6B-W8A8 | ShareGPT QPS4 | 1.000 | 1.004 | 0.986 |
| Qwen3-0.6B-W8A8 | ShareGPT QPS16 | 0.994 | 1.003 | 0.984 |
| Qwen3-0.6B-W8A8 | ShareGPT QPSinf | 1.004 | 1.000 | 1.014 |
| Qwen3-0.6B-W8A8 | 随机 8192/1024 | 1.045 | 1.032 | 1.239 |
| Qwen3-0.6B-W8A8 | 随机 32768/1024 | 1.012 | 1.012 | 1.007 |
| Qwen3.8-27B | ShareGPT QPS1 | 1.000 | 1.007 | 0.997 |
| Qwen3.8-27B | ShareGPT QPS4 | 1.004 | 1.005 | 1.035 |
| Qwen3.8-27B | ShareGPT QPS16 | 1.003 | 1.002 | 1.003 |
| Qwen3.8-27B | ShareGPT QPSinf | 1.005 | 1.007 | 1.003 |
| Qwen3.8-27B | 随机 8192/1024 | 1.007 | 1.010 | 0.987 |
| Qwen3.8-27B | 随机 32768/1024 | 1.004 | 1.003 | 1.011 |

从测试结果看，性能基本持平：部分模型有 3% 到 7% 的收益，部分模型长上下文的 TTFT 仍落后 1% 到 5%。

三个小模型（Qwen3-0.6B、Qwen3-0.6B-W8A8、Qwen3.5-0.8B）的数字来自 12-07 的 5 轮测试，图捕获设置与其余条目相同，容器是 CANN 9.3.0-beta.1 的那一个。之前每个模型只跑 2 轮时，这三个模型有 7 个“模型 × 负载”组合低于阈值，而且多数是一轮低于、另一轮不低于，怀疑是测试误差，所以把轮数加到 5 轮重新测试，用新数据替换原来的两轮。重新测试的结果表明，波动主要来自服务实例之间的差异：同一条路径先后启动的 5 个服务实例，吞吐最多相差 24%，比两条路径之间的差别大。按“某一项的中位数低于阈值、并且 5 轮里至少 3 轮低于阈值”才算回退的规则，18 个组合里只有 Qwen3.5-0.8B 的随机 8192/1024 被判为回退，吞吐低约 5%，和实例之间的波动是同一个量级，不能当成确定的回退。逐轮数据和实例之间波动的明细见来源报告。

## 2.3 收益来自哪里

### 获得收益的模型和场景

从 2.2 节的结果看，Qwen3.6-35B-A3B-W8A8-MXFP8、Qwen3.8-27B-W8A8-TP2、Qwen2.5-VL-7B-Instruct、Qwen3-30B-A3B-W8A8、Qwen3-8B-W8A8 这几个模型在 ShareGPT QPS16 下取得了 3% 以上的收益。下表把这份收益拆成三层来看。

**profile 一行**来自 profiler 采集的受控窗口：8 个请求同时解码（batch 8）、上下文 8K 的 decode 步，走的是图回放。数值是 Inductor 的步长相对 default 的变化，负数表示 Inductor 更快。

**压测一组**取自 ShareGPT QPS16，是把每个 token 的时间拆开的结果。TPOT 是一个请求从首 token 到末 token 之间所有引擎步的平均时长，它不等于 decode 步的时长，因为有新请求接入的步（下称混合步）要同时算 prefill，比纯 decode 步长得多。`vllm bench serve` 保存了逐请求的 ITL（相邻两个 token 的间隔）：ITL 的中位数对应纯 decode 步；ITL 的尖峰对应混合步，同一时刻在跑的请求会一起停顿，新请求的首 token 紧跟在停顿结束后出现。

**端到端一组**是压测的加速比。

表里的数字都是 Inductor 相对 default，箭头左边是 default、右边是 Inductor。

| 指标 | Qwen3-30B-A3B-W8A8 | Qwen3-8B-W8A8 | Qwen2.5-VL-7B-Instruct | Qwen3.6-35B-A3B-W8A8-MXFP8 | Qwen3.8-27B-W8A8-TP2 |
|---|---|---|---|---|---|
| **profile** |  |  |  |  |  |
| decode 步（batch 8） | −3.7% | −3.0% | −2.5% | −0.3% | −1.0% |
| **压测（ShareGPT QPS16）** |  |  |  |  |  |
| decode 步（ITL 中位数） | 15.6 → 15.05 ms（−3.5%） | 7.85 → 7.54 ms（−4.0%） | 8.14 → 7.62 ms（−6.4%） | 15.7 → 15.6 ms（−0.7%） | 16.56 → 16.49 ms（−0.5%） |
| 混合步（单 prompt） | 19 → 20～22 ms | 14 → 14～15 ms | 32 → 32 ms | 51～52 → 47 ms | 234～258 → 231～252 ms |
| 混合步时间占比 | 14%～16% → 12%～15% | 18% → 17%～19% | 6%～7% → 2%～7% | 28% → 27% | 41%～43% → 39%～41% |
| **端到端** |  |  |  |  |  |
| TPOT 加速比（QPS16） | 1.034（2 轮） | 1.032（2 轮） | 1.047（5 轮） | 1.034（3 轮） | 1.035（5 轮） |
| 随机 8192 负载：吞吐 / TTFT 加速比 | 1.053 / 1.080 | 1.025 / 0.979 | 1.038 / 0.948 | 1.009 / 0.999 | 1.007 / 0.976 |

Qwen2.5-VL-7B-Instruct、Qwen3.6-35B-A3B-W8A8-MXFP8、Qwen3.8-27B-W8A8-TP2 三个模型另外做过 3 轮以上的补充测试，表里带轮数的格子取自补充测试。

数据分析：

1. **decode 步变快的三个模型。** Qwen3-30B-A3B-W8A8、Qwen3-8B-W8A8、Qwen2.5-VL-7B-Instruct 的压测 decode 步快 3.5%、4.0%、6.4%，TPOT 加速比就是 1.034、1.032、1.047。收益就是 decode 步本身。
2. **decode 步没变、混合步变了的两个模型。** Qwen3.6-35B-A3B-W8A8-MXFP8 和 Qwen3.8-27B-W8A8-TP2 的 decode 步在 profile 里和压测里都在 ±1% 内，TPOT 加速比却有 1.034 和 1.035。TPOT 的改善主要来自少量长 ITL，而不是纯 decode 的中位数：35B 表现为混合步尖峰缩短，27B 表现为尖峰的总贡献下降。

### 收益点的 profile 分析

#### Qwen2.5-VL-7B-Instruct

比较两对形状相同的步：

- **Decode**：default `w0/step75` 对 Inductor `w0/step80`，均为 FULL replay，batch 32，28 层 QKV GEMM 输入均为 `[32,3584]`。
- **混合步**：default 与 Inductor 的 `w0/step62`，均为 PIECEWISE、29 次 replay，28 层 QKV GEMM 输入均为 `[128,3584]`。
- 两侧 attention 的 Q 形状也完全一致。KV cache 总分配块数不同，但它不是本步序列长度，因此匹配时忽略该容量字段。所选 decode 对的 attention 耗时仅差 0.003 ms，可尽量减少实际上下文长度差异的影响。

整体结果：

| 指标 | Decode default | Decode Inductor | 变化 | 混合步 default | 混合步 Inductor | 变化 |
|---|---|---|---|---|---|---|
| 整步时长 | 13.896 ms | 13.764 ms | **−0.132 ms，−0.95%** | 29.903 ms | 28.393 ms | **−1.510 ms，−5.05%** |
| Device 时间 | 8.387 ms | 7.941 ms | **−0.446 ms，−5.32%** | 11.240 ms | 10.422 ms | **−0.818 ms，−7.28%** |
| 非 Device 间隙 | 5.509 ms | 5.823 ms | **+0.314 ms** | 18.663 ms | 17.971 ms | **−0.692 ms** |
| Device kernel 数 | 636 | 552 | **−84，−13.2%** | 812 | 616 | **−196，−24.1%** |
| Replay 次数 | 1 | 1 | 0 | 29 | 29 | 0 |
| HCCL 通信 | 0 | 0 | 0 | 0 | 0 | 0 |

Decode 的 Device 侧快了 5.32%，但这一个配对里 Host 和调度的间隙增加了 0.314 ms，所以整步只快 0.95%。128-token 混合步不仅 Device 快了 7.28%，非 Device 间隙也缩短了 0.692 ms，最终整步快 5.05%。

**MRoPE 相关 kernel 的增减**（decode 步）：

| Kernel | default 次数 | Inductor 次数 | default 时间 | Inductor 时间 | 变化 |
|---|---|---|---|---|---|
| `InplaceCopy_Slice` | 196 | 56 | 0.633624 ms | 0.159049 ms | **−0.474575 ms** |
| `InplaceCopy_ViewCopy` | 112 | 0 | 0.359129 ms | 0 | **−0.359129 ms** |
| `InplaceCopy_Cast` | 1 | 57 | 0.001862 ms | 0.118808 ms | +0.116946 ms |
| `clone_npu_mrope_split_*` | 0 | 84 | 0 | 0.188891 ms | +0.188891 ms |
| `copy_split_with_sizes_*` | 0 | 28 | 0 | 0.092162 ms | +0.092162 ms |
| 最后一个 RMSNorm 替换 | 1 个原生 | 1 个 Triton | 0.006460 ms | 0.005575 ms | −0.000885 ms |
| **合计** |  |  |  |  | **−0.436590 ms** |

实际 Device 时间减少 0.446330 ms，与上表各项合计的 0.436590 ms 相差不到 0.010 ms。kernel 数也能对应：default 少了 140 个 `Slice` 和 112 个 `ViewCopy`；Inductor 多了 84 个 clone、28 个写回和 56 个 `Cast`。合计每步净减少 84 个 kernel，即每层净减少 3 个。

128-token 混合步的 Device 收益更大：

| Kernel | default 次数 | Inductor 次数 | default 时间 | Inductor 时间 | 变化 |
|---|---|---|---|---|---|
| `InplaceCopy_Slice` | 196 | 56 | 0.655655 ms | 0.160461 ms | **−0.495194 ms** |
| `InplaceCopy_ViewCopy` | 112 | 0 | 0.385620 ms | 0 | **−0.385620 ms** |
| `InplaceCopy_TensorMove` | 113 | 1 | 0.392885 ms | 0.004351 ms | **−0.388534 ms** |
| `InplaceCopy_Cast` | 1 | 57 | 0.002365 ms | 0.126497 ms | +0.124132 ms |
| `clone_npu_mrope_split_*` | 0 | 84 | 0 | 0.211505 ms | +0.211505 ms |
| `copy_split_with_sizes_*` | 0 | 28 | 0 | 0.121196 ms | +0.121196 ms |
| 最后一个 RMSNorm 替换 | 1 个原生 | 1 个 Triton | 0.006538 ms | 0.005684 ms | −0.000854 ms |
| **合计** |  |  |  |  | **−0.813369 ms** |

实际 Device 时间减少 0.818499 ms，同样基本对应。与 decode 相比，混合步还消除了 112 个 `TensorMove`，因此每步净减少 196 个 kernel，相当于每层净减少 7 个，Device 净收益从 decode 的约 0.44 ms 增加到约 0.81 ms。

主要收益来自 Slice、ViewCopy、TensorMove 的消除，扣除新增的 Triton 和 Cast 之后形成净收益。

#### Qwen3-30B-A3B-W8A8

整体结果：

| 指标 | Decode default | Decode Inductor | 变化 | 混合步 default | 混合步 Inductor | 变化 |
|---|---|---|---|---|---|---|
| 整步时长 | 14.873 ms | 14.412 ms | **−0.461 ms，−3.10%** | 35.828 ms | 35.104 ms | **−0.724 ms，−2.02%** |
| Device 时间 | 14.605 ms | 14.213 ms | **−0.392 ms，−2.69%** | 20.141 ms | 19.512 ms | **−0.629 ms，−3.12%** |
| 非 Device 间隙 | 0.268 ms | 0.199 ms | −0.069 ms | 15.687 ms | 15.592 ms | −0.096 ms |
| Device kernel 数 | 1016 | 924 | **−92，−9.06%** | 1141 | 998 | **−143，−12.53%** |
| Replay 次数 | 1 | 1 | 0 | 49 | 49 | 0 |
| HCCL 通信 | 0 | 0 | 0 | 0 | 0 | 0 |

Kernel 增减：

| Kernel | default 次数 | Inductor 次数 | default 时间 | Inductor 时间 | 变化 |
|---|---|---|---|---|---|
| `RmsNorm`，含最后一个 norm | 95 | 0 | 0.481430 ms | 0 | **−0.481430 ms** |
| `Contiguous_Slice` | 94 | 0 | 0.371208 ms | 0 | **−0.371208 ms** |
| `triton_unk_fused_npu_rms_norm_split_with_sizes_view_*` | 0 | 94 | 0 | 0.377652 ms | +0.377652 ms |
| 最后一个 `triton_unk_fused_npu_rms_norm_1` | 0 | 1 | 0 | 0.004543 ms | +0.004543 ms |
| **Q/K RMSNorm 路径净收益** |  |  |  |  | **−0.470443 ms** |

default 里的这一段：

```text
QKV split → Q/K contiguous 拷贝 → 原生 RmsNorm
```

在 Inductor 里换成直接从 QKV 输出读取的 Triton RMSNorm kernel。每层的 4 个 kernel 变成 2 个，省掉的是两个连续化拷贝和两个原生 RMSNorm 调用。

| 步长变化项，负数表示更快 | Decode batch 32 | 128-token 混合步 |
|---|---|---|
| A：Q/K RMSNorm 与 split/contiguous 融合 | −0.470443 ms | −0.443828 ms |
| B：MoE 输入 TensorMove 消除 | 无明显变化 | −0.179456 ms |
| MoE GroupedMatmul* 变化 | +0.074793 ms | +0.001606 ms，已包含在其他项 |
| 其他 Device kernel 合计 | +0.003396 ms | −0.005285 ms |
| 非 Device 间隙 | −0.068526 ms | −0.095681 ms |
| 整步变化 | −0.460780 ms | −0.724250 ms |

#### Qwen3-8B-W8A8

整体结果：

| 指标 | Decode default | Decode Inductor | 变化 |
|---|---|---|---|
| 整步时长 | 11.962 ms | 12.070 ms | **+0.108 ms，慢 0.90%** |
| Device 时间 | 8.140 ms | 7.849 ms | **−0.292 ms，−3.58%** |
| 非 Device 间隙 | 3.822 ms | 4.221 ms | **+0.400 ms** |
| Device kernel 数 | 602 | 532 | **−70，−11.63%** |
| HCCL 通信 | 0 | 0 | 0 |

| 指标 | Prefill default | Prefill  Inductor | 变化 |
|---|---|---|---|
| 36 层 prefill 区间时长 | 19.007699 ms | 18.446485 ms | −0.561214 ms，−2.95% |
| Device 时间 | 17.412499 ms | 17.013345 ms | −0.399154 ms，−2.29% |
| 非 Device 间隙 | 1.595200 ms | 1.433140 ms | −0.162060 ms |
| Device kernel 数 | 648 | 576 | −72，恰好每层 −2 |
| HCCL 通信 | 0 | 0 | 0 |

Kernel 增减（decode 步）：

| Kernel | default 次数 | Inductor 次数 | default 时间 | Inductor 时间 | 变化 |
|---|---|---|---|---|---|
| `RmsNorm`，含最后一个 norm | 73 | 0 | 0.344357 ms | 0 | **−0.344357 ms** |
| `Contiguous_Slice` | 72 | 0 | 0.286977 ms | 0 | **−0.286977 ms** |
| Q/K RMSNorm Triton kernel | 0 | 72 | 0 | 0.311720 ms | +0.311720 ms |
| 最后一个 Triton RMSNorm | 0 | 1 | 0 | 0.005810 ms | +0.005810 ms |
| **净收益** |  |  |  |  | **−0.313804 ms** |

36 层每层都是这样：default 里 Q、K 各一次 `Contiguous_Slice` 加 `RmsNorm`，共 4 个 kernel；Inductor 里 Q、K 各一个融合 Triton kernel，共 2 个。

实际 Device 只减少 0.291723 ms，比表里的净收益少，原因是其他 kernel 合计增加了 0.022081 ms。这个模型是 dense 模型，没有 Qwen3-30B 的 MoE 输入 clone 收益，Device 收益只有 Q/K RMSNorm 融合这一个来源。

### 三个小模型上 Inductor 融合了什么

#### 为什么看这个，怎么看

三个小模型的加速比都接近 1（2.2 节）。这里看 Inductor 在编译时具体把哪些算子合成了一个 kernel，哪些还是原来的调用。

两条路径交给编译器的图是同一份：每个模型的 default 和 Inductor 缓存目录里各有一个 `backbone/computation_graph.py`，三个模型的这两份文件逐字节相同。所以两条路径的差别只来自编译器这一步，图里的算子是一样的。

用的材料：

- **Inductor 这边**是它生成的代码。每个 kernel 上方有一行 `Topologically Sorted Source Nodes`，写着它融合了哪些原始算子。
- **default 这边**，`AscendCompiler` 不留下生成的代码。能看的是交给它的那份图，以及 vllm-ascend 里两条路径共用的融合代码和日志。

vLLM 把模型按注意力算子切开分段编译（Qwen3.5-0.8B 切成 25 段，两个 0.6B 模型各 29 段），相同的段共用一份生成代码。下文的“每次前向”指跑一遍模型主体（不含输出层），次数是按段累加出来的。

#### 两条路径共有的部分

在编译器介入之前，vLLM 和 vllm-ascend 已经把常见的算子组合换成了单个融合算子。两条路径的日志里都有这两行：

- `Enabled custom fusions: norm_quant, act_quant`（vLLM 的 `compilation.py:317`）。
- `QKVNorm and Rope fusion not enabled: split_qkv_rmsnorm_rope_vnorm has no kernel for this hardware`（`qknorm_rope_fusion_pass.py:362`）。

这些融合由同一组 vLLM pass 完成，只是挂载的位置不同：Inductor 路径挂在 `AscendPostGradPassManager`（`vllm_ascend/platform.py:262-263`），default 路径挂在 `GraphFusionPassManager`（`platform.py:264`，其中 `graph_fusion_pass_manager.py:59-67` 启用 `AddRMSNormQuantFusionPass`）。

图里已经是融合算子的部分，两条路径完全一样：

| 模型 | 层结构 | 图里已经是融合算子的部分 |
|---|---|---|
| Qwen3.5-0.8B | 24 层：18 层线性注意力，6 层全注意力（第 3、7、11、15、19、23 层） | 带残差的 RMSNorm `npu_add_rms_norm`；MLP 的激活 `npu_swiglu`；全注意力层的 QKV 切分、QK 归一化和旋转位置编码 `triton_split_qkv_rmsnorm_mrope`（它本身就是一个 Triton kernel）；线性注意力主体 `qwen_gdn_attention_core`；注意力 `unified_attention_with_output`；矩阵乘 `unquantized_gemm` |
| Qwen3-0.6B | 28 层全注意力 | 带残差的 RMSNorm `npu_add_rms_norm_bias`；QK 归一化 `npu_rms_norm`；旋转位置编码 `npu_rotary_embedding`；`npu_swiglu`；注意力；矩阵乘 `unquantized_gemm` |
| Qwen3-0.6B-W8A8 | 28 层全注意力；QKV、输出、gate_up 三个矩阵乘是 W8A8 量化矩阵乘 `npu_quant_matmul`，down_proj 不是 | 同上，另加激活量化 `vllm.quantize`；其中“带残差的 RMSNorm 后面接量化”的组合被换成单个算子 `npu_add_rms_norm_quant`（`norm_quant_fusion_pass.py:48-103`） |

#### Qwen3-0.6B

一层的算子顺序（两条路径拿到的图相同）：带残差的 RMSNorm → QKV 矩阵乘 → 切成 q、k、v（只是视图，不搬数据）→ q_norm、k_norm（`npu_rms_norm`）→ 旋转位置编码 → 注意力 → 输出矩阵乘 → 带残差的 RMSNorm → gate_up 矩阵乘 → `npu_swiglu` → down 矩阵乘。

Inductor 生成的 Triton kernel：

| kernel（Inductor 起的名字） | 融合的算子 | 每次前向 | 模型里的位置 |
|---|---|---:|---|
| `triton_unk_fused_npu_rms_norm_split_with_sizes_view_0`、`_1`（第 1 层里叫 `_2`、`_3`，内容相同） | `split_with_sizes`、`view`、`npu_rms_norm` | 56 | 每层的 q_norm 和 k_norm |
| `triton_unk_fused_npu_rms_norm_1` | `npu_rms_norm` | 1 | 第 1 层的输入归一化（这一层没有残差） |
| `triton_unk_fused__to_copy_0` | `_to_copy` | 1 | 输入的下标从 int32 转成 int64 |

合计 58 个 Triton kernel。其余仍是原来的算子：矩阵乘 112 次、`npu_add_rms_norm_bias` 56 次、旋转位置编码 28 次、`npu_swiglu` 28 次，加上分段边界上的 28 次注意力和 1 次 embedding。

和 default 的区别在 QK 归一化和第 1 层输入归一化的实现方式。default 路径里，q_norm 和 k_norm 调的是 NPU 自带的 `npu_rms_norm`。Inductor 路径里，torch_npu 先把 `npu_rms_norm` 拆成平方、求均值、开方、相乘等基本算子（`torch_npu/_inductor/decomposition.py:981`，登记在第 1004 行），Inductor 再把它们合成一个 Triton kernel，直接从 QKV 矩阵乘的输出里按偏移读 q 或 k，省掉了中间的切分和视图。两条路径每层的 kernel 启动次数一样，都是 11 次。

这个替换就是 1.3 节精度问题 2 说的地方。

#### Qwen3-0.6B-W8A8

一层的算子顺序：注意力输出量化（`vllm.quantize`）→ 输出矩阵乘（`npu_quant_matmul`）→ 带残差的 RMSNorm 并量化（`npu_add_rms_norm_quant`）→ gate_up 矩阵乘（`npu_quant_matmul`）→ `npu_swiglu` → down 矩阵乘（`unquantized_gemm`）→ 带残差的 RMSNorm 并量化 → QKV 矩阵乘（`npu_quant_matmul`）→ 切成 q、k、v → q_norm、k_norm → 旋转位置编码 → 注意力。

Inductor 生成的 Triton kernel 和 Qwen3-0.6B 完全一样：每层的 q_norm 和 k_norm 各一个（56 个），第 1 层的输入归一化一个，下标类型转换一个，合计 58 个。其余仍是原来的算子：`npu_quant_matmul` 84 次、`npu_add_rms_norm_quant` 55 次、`vllm.quantize` 29 次、旋转位置编码 28 次、`npu_swiglu` 28 次、`unquantized_gemm` 28 次，加上 28 次注意力、最后的归一化和 embedding 各 1 次。

和 default 的区别与 Qwen3-0.6B 相同，只在 QK 归一化和第 1 层输入归一化的实现方式上。`npu_add_rms_norm_quant` 这个融合在 default 路径里同样有，不是 Inductor 带来的。

#### Qwen3.5-0.8B

这个模型有两种层。

**线性注意力层**（18 层）的算子顺序：带残差的 RMSNorm → `in_proj_qkvz` 矩阵乘 → 切成 qkv 和 z → `in_proj_ba` 矩阵乘 → 切成 b、a，各自拷成连续内存 → 输出缓冲区清零 → 线性注意力主体 → 输出整理成连续内存 → `out_proj` 矩阵乘 → 带残差的 RMSNorm → gate_up 矩阵乘 → `npu_swiglu` → down 矩阵乘。

**全注意力层**（6 层）的算子顺序：带残差的 RMSNorm → QKV 矩阵乘 → 取旋转位置编码的缓存 → `triton_split_qkv_rmsnorm_mrope` → 注意力 → 输出和 `sigmoid(gate)` 相乘 → 输出矩阵乘 → 带残差的 RMSNorm → gate_up 矩阵乘 → `npu_swiglu` → down 矩阵乘。

Inductor 生成的 Triton kernel：

| kernel（Inductor 起的名字） | 融合的算子 | 每次前向 | 模型里的位置 |
|---|---|---:|---|
| `triton_unk_fused_add_npu_add_rms_norm_1` | `add`、`npu_add_rms_norm`（见下面的说明） | 48 | 每个带残差的 RMSNorm 前面的 `1.0 + weight` |
| `triton_unk_fused_add_npu_rms_norm_0` | `add` 和拆开后的 `npu_rms_norm`（共 9 个基本算子） | 1 | 第 1 层的输入归一化，整个 RMSNorm 在 Triton 里算 |
| `triton_unk_fused_mul_sigmoid_view_0` | `view`、`sigmoid`、`mul` | 6 | 全注意力层的输出和门控相乘 |
| `triton_unk_fused_add_2` | `add` | 12 | 全注意力层 q_norm、k_norm 各一个 `1.0 + weight` |
| `triton_unk_fused_index_3` | `index` | 6 | 全注意力层取旋转位置编码的缓存 |
| `triton_unk_fused__unsafe_view_clone_view_0` | `view`、`clone`、`_unsafe_view` | 18 | 线性注意力输出整理成连续内存 |
| `triton_unk_fused_clone_split_1`、`_2`、`_3` | `split`、`clone` | 36 | 线性注意力层把 b、a 拷成连续内存 |
| `triton_unk_fused_zeros_3`、`_4` | `zeros` | 18 | 线性注意力层输出缓冲区清零 |

合计 145 个 Triton kernel，共 11 种。其余仍是原来的算子：矩阵乘 114 次、`npu_add_rms_norm` 48 次、`npu_swiglu` 24 次、`triton_split_qkv_rmsnorm_mrope` 6 次，加上分段边界上的线性注意力主体和注意力。

表里第一行需要说明：kernel 的名字里带着 `npu_add_rms_norm`，但生成代码里这个算子仍然是单独的一句调用（`torch.ops.npu.npu_add_rms_norm.default(...)`，紧跟在 kernel 之后），Triton kernel 只算了 `1.0 + weight` 这 1024 个元素的加法。带残差的 RMSNorm 没有被拆开，也就没有被融合。

和 default 的区别：

- 启动次数变少的只有两处。第 1 层的输入归一化在 default 里是 `add` 加 `npu_rms_norm` 两次，Inductor 里是一个 kernel。全注意力层的输出门控在 default 里是 `sigmoid` 加 `mul` 两次，Inductor 里是一个 kernel。每次前向合计少 7 次。
- 其余 138 个 Triton kernel 是一一替换：default 里是单独的加法、拷贝、清零、取下标算子，Inductor 里是同样次数的 Triton kernel。
- 全注意力层的 q_norm、k_norm 两条路径都走 `triton_split_qkv_rmsnorm_mrope`，Inductor 只是把它们权重上的 `1.0 + weight` 换成了 Triton kernel。
- 矩阵乘、`npu_add_rms_norm`、`npu_swiglu`、注意力主体两条路径相同。

#### 汇总

| 模型 | Inductor 每次前向的 Triton kernel | 其中种类数 | 和 default 相比减少的启动次数 | 实现方式变了的算子 | 两条路径相同的算子 |
|---|---:|---:|---:|---|---|
| Qwen3-0.6B | 58 | 3 | 0 | q_norm、k_norm、第 1 层输入归一化（`npu_rms_norm` 换成 Triton 计算）；下标类型转换 | 矩阵乘、带残差的 RMSNorm、旋转位置编码、`npu_swiglu`、注意力 |
| Qwen3-0.6B-W8A8 | 58 | 3 | 0 | 同上 | 量化矩阵乘、`npu_add_rms_norm_quant`、激活量化、旋转位置编码、`npu_swiglu`、down 矩阵乘、注意力 |
| Qwen3.5-0.8B | 145 | 11 | 7 | 第 1 层输入归一化；全注意力层的输出门控；各个小算子（加法、拷贝、清零、取下标）改由 Triton 执行 | 矩阵乘、带残差的 RMSNorm、`npu_swiglu`、QKV 切分加 QK 归一化加旋转位置编码、注意力主体 |

Inductor 在这三个小模型上融合的都是夹在大算子之间的小算子：权重上的 `1.0 + weight`（几百到一千多个元素）、随 token 数变化的拷贝和清零、门控的 sigmoid 乘法，以及 QK 归一化。矩阵乘、注意力和 MLP 的激活两条路径调用的是同一批算子。这和 2.2 节加速比接近 1 的结果相符。

QK 归一化的实现方式变了（Triton kernel 对 NPU 的 `npu_rms_norm`），数值上可能有舍入差别。

default 编译器拿到那些小算子之后是怎么执行的，这次运行没有留下可核对的记录。上面“default 里是单独的算子”说的是图里的样子；`AscendCompiler` 在构图时有没有把它们再合并，这里看不到。

## 2.4 DeepSeek-V4.1-Flash-1017

### 部署方式

A5 四张卡上的部署方式：

| 项 | 取值 |
|---|---|
| 并行 | DP 4 / TP 1 / EP 4 |
| 量化 | `--quantization deepseek_v4_fp8` |
| 图捕获 | `FULL_DECODE_ONLY`，捕获阶梯 `1,2,4,8,16,24,32` |
| 上下文 / 并发 | `max-model-len 40960`，`max-num-seqs 16`，`max-num-batched-tokens 2048` |
| 显存 | `gpu-memory-utilization 0.95`，block size 128 |
| 环境 | `HCCL_BUFFSIZE=1600`，`VLLM_USE_BREAKABLE_CUDAGRAPH=0` |

跑通之前需要两类适配。一是 Engram 的两张表（各约 94 GiB）放在 `/dev/shm` 里，启动前要把它扩到 512G。二是已安装的 torch 里打了两处补丁，处理 Inductor 编译这个模型时 `control_deps` 依赖列表引起的两个崩溃；补丁是对已安装包的临时修改，重装 torch 之后要重新打。

这个模型在四卡上只能用 `FULL_DECODE_ONLY` 加捕获上限 32，和其他模型的捕获上限 1024 不是同一种配置，结果不能横向比较。

### 精度

判定方法同 1.1 节。

| 模型 | PR 规则通过 | 首 Token 不同：失败输入数 | 首 Token logprob 最大误差（阈值 0.0689） | Decode logprob 最大误差（阈值 0.1378） | Decode Top-20 未找到：失败输入数 |
|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash-1017 | 1/8 | 1 | 0.296395 | 2.954152 | — |

### 性能

default 和 Inductor 交替执行：default → Inductor → default → Inductor，各两轮，在一次启动里完成，用 2、3、6、7 四张卡。负载是 ShareGPT QPS 4 / 16 / inf 各 200 条，随机 8192 和 32768 各 32 条，输出都是 1024 个 token。

输出吞吐，单位 tok/s：

| 负载 | default 第 1 轮 | default 第 2 轮 | Inductor 第 1 轮 | Inductor 第 2 轮 | Inductor / default |
|---|---:|---:|---:|---:|---:|
| ShareGPT QPS4 | 928.8 | 927.7 | 931.2 | 931.2 | 1.003 |
| ShareGPT QPS16 | 1549.9 | 1542.3 | 1456.8 | 1458.3 | 0.943 |
| ShareGPT QPSinf | 1909.1 | 1913.2 | 1945.4 | 1976.0 | 1.026 |
| 随机 8192/1024 | 472.9 | 469.6 | 467.9 | 469.8 | 0.995 |
| 随机 32768/1024 | 344.5 | 343.7 | 343.6 | 344.0 | 0.999 |

最后一列是两轮吞吐比的中位数。两条路径各自的两个轮次都很接近。

时延，两轮取中位数：

| 负载 | default TTFT | Inductor TTFT | default TPOT | Inductor TPOT | default 端到端 | Inductor 端到端 |
|---|---:|---:|---:|---:|---:|---:|
| ShareGPT QPS4 | 232.2 ms | 194.3 ms | 39.64 ms | 36.68 ms | 10506.8 ms | 9902.5 ms |
| ShareGPT QPS16 | 6205.2 ms | 6955.5 ms | 33.83 ms | 38.14 ms | 14890.2 ms | 16729.7 ms |
| ShareGPT QPSinf | 8959.8 ms | 8196.2 ms | 27.61 ms | 27.23 ms | 15955.5 ms | 15019.0 ms |
| 随机 8192/1024 | 1982.8 ms | 1977.4 ms | 15.05 ms | 15.20 ms | 17351.1 ms | 17482.0 ms |
| 随机 32768/1024 | 6417.9 ms | 6262.1 ms | 16.90 ms | 17.12 ms | 23650.4 ms | 23729.5 ms |

每轮的比值和阈值：

| 负载 | 轮次 | 吞吐比 | TPOT 加速比 | TTFT 加速比 | 在阈值内 |
|---|---|---:|---:|---:|---|
| ShareGPT QPS4 | 1 | 1.003 | 1.048 | 1.151 | 是 |
| ShareGPT QPS4 | 2 | 1.004 | 1.116 | 1.242 | 是 |
| ShareGPT QPS16 | 1 | 0.940 | 0.884 | 0.883 | 否 |
| ShareGPT QPS16 | 2 | 0.946 | 0.890 | 0.901 | 否 |
| ShareGPT QPSinf | 1 | 1.019 | 1.007 | 1.110 | 是 |
| ShareGPT QPSinf | 2 | 1.033 | 1.021 | 1.076 | 是 |
| 随机 8192/1024 | 1 | 0.989 | 0.984 | 1.004 | 是 |
| 随机 8192/1024 | 2 | 1.000 | 0.996 | 1.001 | 是 |
| 随机 32768/1024 | 1 | 0.997 | 0.982 | 1.026 | 是 |
| 随机 32768/1024 | 2 | 1.001 | 0.992 | 1.024 | 是 |

5 个负载里 4 个与 default 持平，ShareGPT QPS16 两轮都比 default 低，吞吐比是 0.940 和 0.946，两轮一致，不是单轮的偶然。

其他情况：

- 请求全部完成：ShareGPT 三个负载每轮 200/200，长上下文两个负载每轮 32/32。
- 引擎就绪耗时：default 第 1 轮 525 秒（冷缓存），第 2 轮 455 秒；Inductor 第 1 轮 645 秒（冷缓存，含编译），第 2 轮 435 秒（暖缓存）。
- 机器是共用的，另外四张卡上全程有其他用户的任务。

### custom_ops 的默认值

**问题出在哪里。** vllm-ascend 的 `vllm_ascend/platform.py` 里，函数 `NPUPlatform._apply_inductor_track_defaults` 在编译后端是 inductor 时负责给 `custom_ops` 补默认值。`custom_ops` 里的 `all` 或 `none` 表示全部启用或全部关闭自定义算子，`+名字` 表示单独启用某个算子。

原来的写法只在列表为空时才补 `all`：

```python
if not compilation_config.custom_ops:
    compilation_config.custom_ops = ["all"]
```

vLLM 自带的代码会先往列表里追加 `+quant_fp8`（`vllm/config/vllm.py` 第 1822、2326 行），列表不再为空，默认值就没有补上。这时列表里没有任何基础模式，落到 vLLM 自己给 Inductor 的默认值 `none`，自定义算子整体关闭。

在这个模型上，后果是一部分 RMSNorm 没有融合，被拆成 `Mul`、`ReduceMean`、`Rsqrt` 等逐元素算子，每个 decode 步多出约 1.2 ms 的设备时间。

**改了什么。** 把“列表为空”换成“没有基础模式”：

```diff
-if not compilation_config.custom_ops:
-    compilation_config.custom_ops = ["all"]
+if not any(op in ("all", "none") for op in compilation_config.custom_ops):
+    compilation_config.custom_ops.append("all")
```

这个改动在 vllm-ascend 的提交 `821578517` 里，同时新增了一个单测 `test_track_on_fills_base_mode_when_only_tagged_ops_present`。

**生效的日志证据。** Inductor 服务端日志里同一个位置，改动前后内容不同。

改动前：

```text
Inductor compile-backend track: keeping upstream-derived custom_ops=['+quant_fp8', 'none'] (user-explicit values are respected; ...)
```

改动后，两轮相同：

```text
Inductor compile-backend track: custom_ops has no base mode — filling the track default 'all' (...)
Inductor compile-backend track: keeping upstream-derived custom_ops=['+quant_fp8', 'all'] (user-explicit values are respected; ...)
```

这个改动只作用于 Inductor 路径，default 不受影响：default 的实际配置（`default.repeat1/2.server.json`）是 `AscendCompiler`、`FULL_DECODE_ONLY`、`O2`、`VLLM_COMPILE`。

### 运行中有没有离开 Inductor 路径

核对两轮 Inductor 服务日志，看的是四类标志：启动配置里的 `backend` 和 `mode`，默认编译器的日志行，重新编译和超过重编译上限的告警，缓存加载失败的警告。

- 编译证据（`inductor.repeat1/2.evidence.json`）：两轮都是 `backend=inductor`、`cudagraph_mode=FULL_DECODE_ONLY`、`level=O2`、`mode=VLLM_COMPILE`，编译产物 665 个和 761 个。
- 默认编译器相关的日志（`AscendCompiler`、`npugraph_ex`、`torchair` 等）：0 行。default 日志里这类行有 30 多万行。
- 重新编译：第 1 轮 4 行，每个 DP rank 一行，范围都是 1 到 2048；第 2 轮 0 行，改为每个 rank 一行 `Directly load the compiled graph(s) … from the cache`。
- 超限警告 `torch._dynamo hit config.recompile_limit` 和缓存加载失败的警告：都是 0 行。做过对照，超过重编译上限时这条警告默认就会打出来，不会被 vLLM 的日志配置吞掉。

服务阶段每个 DP rank 另有 11 条 `Triton kernel JIT compilation during inference` 警告。它们来自 vLLM 的 JIT 监视器（`vllm/utils/jit_monitor.py`），指的是 vLLM 模型运行器的 11 个 `@triton.jit` 辅助 kernel 在服务阶段才第一次编译，会造成一次延迟尖峰。这 11 个 kernel 定义在 `vllm/v1/worker/` 和 `vllm_ascend/ops/triton/` 下，做的是块表整理、槽位映射、输入批准备这类工作，不在模型图里，也不是回退。default 日志里没有这类行，是因为监视器在 default 路径上没有激活：`Kernel JIT monitor activated` 在 default 日志里是 0 行，在 Inductor 日志里是 4 行。

### 分析

**4 个负载持平。** ShareGPT QPSinf 下 TTFT 和 TPOT 两项都比 default 好。长上下文两个负载的 TPOT 比 default 高约 1%（15.20 对 15.05 ms，17.12 对 16.90 ms）。

**ShareGPT QPS16 还没有持平。** 两轮的比值是 0.940 和 0.946，两轮一致。把这一档拆开看（两轮数值几乎相同，下面取平均）：

| ShareGPT QPS16 | default | Inductor |
|---|---:|---:|
| 整个负载的持续时间 | 33.1 s | 35.1 s |
| TTFT 平均值 | 6325 ms | 7098 ms |
| TPOT 平均值 | 32.8 ms | 35.9 ms |
| TPOT 的 p99 | 39.5 ms | 38.9 ms |

输入输出 token 数两条路径相同（44588 / 51200）。两边的 p99 TPOT 一样，差别在平均值：这一档的请求在 12.5 秒内陆续到达，prefill 和 decode 混在同一步里处理，Inductor 在这个混合阶段每步更慢一些（TTFT 高 12%，TPOT 平均高 9.5%）。到了纯 decode 阶段（QPSinf 的稳态），两条路径的 TPOT 都是 27 ms 多，没有差别。为什么会这样，这次的数据不足以判断。

这台机器是共用的，default 自己的绝对吞吐在不同次运行之间也有明显浮动。可靠的比较是同一次运行里两条路径的配对结果，也就是上面几张表。

### 局限

- 只在一台机器的四张卡上跑了各两轮，ShareGPT QPS16 的结论尤其需要更多轮次确认。
- 没有做 profiling。`custom_ops` 默认值生效的证据是日志里的 `custom_ops=['+quant_fp8', 'all']`，没有在 kernel 级别确认 RMSNorm 已经融合。
- 机器是共用的，另外四张卡上一直有其他用户的任务，主机负载没有受控。
- 捕获上限 32 加 `FULL_DECODE_ONLY` 是这个模型在四卡上的特定配置，结果不能和其他模型捕获上限 1024 的数字横向比较。
- 这项测试只回答性能，没有做正确性对比。

## 2.5 A2 性能测试结果

测试在 11-29 进行，环境见“测试环境”。12 个条目每个跑 3 轮 default → Inductor，捕获上限 1024，最多同时使用 4 张卡。ShareGPT 的四个负载各 200 条请求、10 条预热；随机 8192/1024 和 32768/1024 各 32 条请求、8 条预热，随机负载的并发上限是 8。每格是 3 轮的中位数。

Qwen3.6-35B-A3B、Qwen3.8-27B 两个 BF16 模型和 Qwen3.8-27B-W8A8-TP2 条目使用 TP2，其余是 TP1。TP2 与 TP1 是不同配置，绝对吞吐不能直接比较。

| 模型 | 负载 | 吞吐加速比中位数 | TPOT 加速比中位数 | TTFT 加速比中位数 |
|---|---|---|---|---|
| Qwen3.6-35B-A3B-W8A8 | ShareGPT QPS1 | 1.000 | 0.997 | 1.006 |
| Qwen3.6-35B-A3B-W8A8 | ShareGPT QPS4 | 1.003 | 1.006 | 1.054 |
| Qwen3.6-35B-A3B-W8A8 | ShareGPT QPS16 | 1.010 | 1.010 | 1.017 |
| Qwen3.6-35B-A3B-W8A8 | ShareGPT QPSinf | 1.015 | 1.009 | 1.025 |
| **Qwen3.6-35B-A3B-W8A8** | **随机 8192/1024** | **1.041** | **1.031** | **1.171** |
| **Qwen3.6-35B-A3B-W8A8** | **随机 32768/1024** | **1.103** | **1.087** | **1.200** |
| Qwen3.6-35B-A3B | ShareGPT QPS1 | 1.000 | 0.998 | 0.987 |
| Qwen3.6-35B-A3B | ShareGPT QPS4 | 0.994 | 0.992 | 0.968 |
| Qwen3.6-35B-A3B | ShareGPT QPS16 | 1.002 | 1.004 | 1.002 |
| Qwen3.6-35B-A3B | ShareGPT QPSinf | 1.009 | 1.007 | 1.015 |
| Qwen3.6-35B-A3B | 随机 8192/1024 | 1.026 | 1.014 | 1.137 |
| **Qwen3.6-35B-A3B** | **随机 32768/1024** | **1.069** | **1.064** | **1.146** |
| Qwen3.8-27B | ShareGPT QPS1 | 1.000 | 1.013 | 1.013 |
| Qwen3.8-27B | ShareGPT QPS4 | 1.003 | 1.004 | 0.995 |
| Qwen3.8-27B | ShareGPT QPS16 | 1.023 | 1.024 | 1.033 |
| Qwen3.8-27B | ShareGPT QPSinf | 1.021 | 1.023 | 1.025 |
| Qwen3.8-27B | 随机 8192/1024 | 0.998 | 0.998 | 1.003 |
| Qwen3.8-27B | 随机 32768/1024 | 1.000 | 0.999 | 1.002 |
| Qwen3.8-27B-W8A8 | ShareGPT QPS1 | 1.000 | 1.008 | 1.024 |
| Qwen3.8-27B-W8A8 | ShareGPT QPS4 | 1.009 | 1.009 | 1.021 |
| Qwen3.8-27B-W8A8 | ShareGPT QPS16 | 1.006 | 1.006 | 1.010 |
| Qwen3.8-27B-W8A8 | ShareGPT QPSinf | 1.007 | 1.004 | 1.011 |
| Qwen3.8-27B-W8A8 | 随机 8192/1024 | 1.003 | 1.003 | 1.007 |
| Qwen3.8-27B-W8A8 | 随机 32768/1024 | 1.003 | 1.003 | 1.005 |
| Qwen3-30B-A3B-W8A8 | ShareGPT QPS1 | 1.000 | 1.019 | 1.025 |
| Qwen3-30B-A3B-W8A8 | ShareGPT QPS4 | 1.003 | 1.017 | 1.175 |
| Qwen3-30B-A3B-W8A8 | ShareGPT QPS16 | 1.019 | 1.021 | 1.026 |
| **Qwen3-30B-A3B-W8A8** | **ShareGPT QPSinf** | **1.034** | **1.029** | **1.034** |
| **Qwen3-30B-A3B-W8A8** | **随机 8192/1024** | **1.027** | **1.021** | **1.131** |
| Qwen3-30B-A3B-W8A8 | 随机 32768/1024 | 1.006 | 1.006 | 1.006 |
| DeepSeek-V2-Lite | ShareGPT QPS1 | 1.000 | 1.006 | 1.047 |
| DeepSeek-V2-Lite | ShareGPT QPS4 | 1.004 | 1.005 | 1.024 |
| DeepSeek-V2-Lite | ShareGPT QPS16 | 1.011 | 1.010 | 1.016 |
| DeepSeek-V2-Lite | ShareGPT QPSinf | 1.000 | 1.000 | 1.010 |
| **DeepSeek-V2-Lite** | **随机 8192/1024** | **1.004** | **1.000** | **1.125** |
| DeepSeek-V2-Lite | 随机 32768/1024 | 1.003 | 1.001 | 1.008 |
| Qwen3-8B-W8A8 | ShareGPT QPS1 | 1.000 | 1.015 | 1.022 |
| Qwen3-8B-W8A8 | ShareGPT QPS4 | 1.002 | 1.026 | 1.011 |
| Qwen3-8B-W8A8 | ShareGPT QPS16 | 1.022 | 1.022 | 1.039 |
| Qwen3-8B-W8A8 | ShareGPT QPSinf | 1.029 | 1.027 | 1.032 |
| Qwen3-8B-W8A8 | 随机 8192/1024 | 1.007 | 1.008 | 1.004 |
| Qwen3-8B-W8A8 | 随机 32768/1024 | 1.003 | 1.003 | 1.004 |
| Qwen3.5-0.8B | ShareGPT QPS1 | 1.000 | 1.016 | 1.027 |
| Qwen3.5-0.8B | ShareGPT QPS4 | 1.001 | 1.017 | 1.030 |
| Qwen3.5-0.8B | ShareGPT QPS16 | 1.023 | 1.025 | 1.051 |
| Qwen3.5-0.8B | ShareGPT QPSinf | 1.021 | 1.023 | 1.030 |
| **Qwen3.5-0.8B** | **随机 8192/1024** | **1.068** | **1.047** | **1.275** |
| **Qwen3.5-0.8B** | **随机 32768/1024** | **1.114** | **1.092** | **1.266** |
| Qwen3-0.6B-W8A8 | ShareGPT QPS1 | 1.000 | 1.005 | 1.005 |
| Qwen3-0.6B-W8A8 | ShareGPT QPS4 | 1.000 | 1.001 | 0.991 |
| Qwen3-0.6B-W8A8 | ShareGPT QPS16 | 1.004 | 1.001 | 0.992 |
| Qwen3-0.6B-W8A8 | ShareGPT QPSinf | 1.027 | 1.024 | 1.036 |
| **Qwen3-0.6B-W8A8** | **随机 8192/1024** | **1.049** | **1.043** | **1.178** |
| **Qwen3-0.6B-W8A8** | **随机 32768/1024** | **1.014** | **1.013** | **1.010** |
| Qwen3-0.6B | ShareGPT QPS1 | 1.000 | 1.006 | 1.038 |
| Qwen3-0.6B | ShareGPT QPS4 | 1.000 | 1.009 | 1.024 |
| Qwen3-0.6B | ShareGPT QPS16 | 0.972 | 0.972 | 0.897 |
| Qwen3-0.6B | ShareGPT QPSinf | 0.998 | 0.994 | 1.001 |
| Qwen3-0.6B | 随机 8192/1024 | 1.027 | 1.019 | 1.226 |
| Qwen3-0.6B | 随机 32768/1024 | 1.006 | 1.005 | 1.019 |
| Qwen2.5-VL-7B-Instruct | ShareGPT QPS1 | 1.000 | 1.019 | 1.027 |
| Qwen2.5-VL-7B-Instruct | ShareGPT QPS4 | 1.002 | 1.025 | 1.023 |
| Qwen2.5-VL-7B-Instruct | ShareGPT QPS16 | 1.021 | 1.022 | 1.036 |
| Qwen2.5-VL-7B-Instruct | ShareGPT QPSinf | 1.020 | 1.020 | 1.015 |
| Qwen2.5-VL-7B-Instruct | 随机 8192/1024 | 1.012 | 1.012 | 1.016 |
| Qwen2.5-VL-7B-Instruct | 随机 32768/1024 | 1.008 | 1.008 | 1.010 |
| Qwen3.8-27B-W8A8-TP2 | ShareGPT QPS1 | 1.000 | 0.995 | 0.974 |
| Qwen3.8-27B-W8A8-TP2 | ShareGPT QPS4 | 0.991 | 0.993 | 0.968 |
| Qwen3.8-27B-W8A8-TP2 | ShareGPT QPS16 | 1.020 | 1.022 | 1.036 |
| Qwen3.8-27B-W8A8-TP2 | ShareGPT QPSinf | 1.021 | 1.019 | 1.034 |
| Qwen3.8-27B-W8A8-TP2 | 随机 8192/1024 | 0.995 | 0.997 | 0.962 |
| Qwen3.8-27B-W8A8-TP2 | 随机 32768/1024 | 0.998 | 0.998 | 1.002 |

### 结论

性能基本持平，加速比大于 1，略有加速效果；Qwen3.6-35B-A3B-W8A8、Qwen3.6-35B-A3B 和 Qwen3.5-0.8B 的长上下文负载加速效果明显。

## 2.6 结论

1. **Inductor 没有带来计算 kernel 层面的优化。** 矩阵乘、注意力这些计算 kernel 两条路径调用的是同一批，Inductor 做的是把夹在它们之间的小算子合并。
2. **图捕获覆盖不到 prefill 与 decode 混合步时，算子融合能明显节省 host 侧下发 kernel 的时间。**
3. **较旧的模型上有明确的收益点。** vllm-ascend 已经把 Qwen3.5、Qwen3.6、Qwen3.8 一族的 split + QK-norm + MRoPE 做成了一个自定义算子，把 DeepSeek-V2-Lite 的每一层都做成了自定义算子，Inductor 能动的只剩小张量上的 `+1.0`、split/clone、index 这些，净效果不明显。Qwen3 系列和 Qwen2.5-VL-7B-Instruct 的 QK-norm、MRoPE 拷贝还是普通算子，有明显的收益点：
   1. Q/K RMSNorm 与 split 融合
   2. MoE 输入的 clone 消除
   3. MRoPE 切分与写回的拷贝重写

   其中 Qwen3-0.6B 和 Qwen3-0.6B-W8A8 的 Q/K 归一化也被合成了 Triton kernel，但每次前向的 kernel 启动次数与 default 相同（2.3 节）。
4. **较新的模型上，Inductor 的性能与 default 基本持平，略有浮动。**
5. **三个小模型换成 5 轮的新数据之后，加速比接近 1。** Inductor 在它们上面只融合了大算子之间的小算子。原来看到的下降主要来自服务实例之间的波动：同一条路径先后启动的服务实例之间吞吐最多相差 24%，比两条路径之间的差别大，一两轮的样本不够下结论。
6. **DeepSeek-V4.1-Flash-1017 在 `custom_ops` 默认值补上之后，4 个负载与 default 持平，ShareGPT QPS16 低 5.7%，原因没有定位。**

# 数据来源

各章的数字来自下面的报告，原始结果和服务器上的文件位置见各报告的最后一节。

| 章节 | 来源 |
|---|---|
| 1.2 固定输入的精度对比 | [20261125_default_graph_token_accuracy_SUMMARY.md](../tests/20261125_default_graph_token_accuracy_SUMMARY.md) |
| 1.3 最小有效诊断组合 | [20261125_14模型精度最小修改验证.md](../bugfix/20261125_14模型精度最小修改验证.md) |
| 1.4 完整任务集（5 个模型） | [20261207_全量任务集_default与Inductor精度对比.md](../tests/20261207_全量任务集_default与Inductor精度对比.md) |
| 1.4 抽样 200 题（9 个模型）、2.3 中大型模型的收益分析、2.4 的部署方式和精度 | [20261130_vllm-ascend接入Inductor后端性能和精度分析.md](20261130_vllm-ascend接入Inductor后端性能和精度分析.md) |
| 2.2 中大型条目的性能总表 | [20261128_perf_cap1024_SUMMARY.md](../tests/20261128_perf_cap1024_SUMMARY.md) |
| 2.2 三个小模型的 5 轮数据、2.3 里三个小模型的融合情况 | [20261207_小模型性能回退复测与Inductor路径日志判定.md](../tests/20261207_小模型性能回退复测与Inductor路径日志判定.md) |
| 2.4 DeepSeek-V4.1-Flash-1017 的性能 | [20261206_DeepSeek-V4.1-Flash_custom_ops修复后四卡性能复测.md](../tests/20261206_DeepSeek-V4.1-Flash_custom_ops修复后四卡性能复测.md) |
| 2.5 A2 性能总表 | [20261129_A2_910B3_token_perf_SUMMARY.md](../tests/20261129_A2_910B3_token_perf_SUMMARY.md) |
