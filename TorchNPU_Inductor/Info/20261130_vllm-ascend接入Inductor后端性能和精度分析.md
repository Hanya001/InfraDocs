# 精度分析

## 精度标准

采用官方accuracy_tests中的公共函数 [`compare_logprobs()`](https://github.com/vllm-project/vllm-ascend/blob/d86f630b2292ded348ffcfe20050ea338698f384/tests/e2e/pull_request/utils.py)的验证方法对精度进行检查

![image-20261130144716382](./assets/image-20261130144716382.png)

- Prefill 第 1 个 Token：Token ID 必须完全相同，logprob 绝对误差默认 **≤0.0689**。
- Decode 后 2 个 Token：Token 相同时直接比较 logprob；Token 不同时，对同一基线 Token 做交叉比较。默认绝对误差 **≤0.1378**。

调用方：

![image-20261130145039419](./assets/image-20261130145039419.png)

## 对inductor后端与eager进行比较

- 每个输入遇到首个失败后停止后续判定；误差列只保留该模型此类失败中的**最大绝对误差**，不列多个误差值。
- 首 Token logprob 阈值为 **0.0689**；Decode logprob 阈值为 **0.1378**。
- `—` 表示前三 Token 内没有该类首失败。

| 模型                       | PR 规则通过 | 首 Token 不同：失败输入数 | 首 Token logprob 最大误差（阈值 0.0689） | Decode logprob 最大误差（阈值 0.1378） |
| -------------------------- | ----------- | ------------------------- | ---------------------------------------- | -------------------------------------- |
| Qwen3-0.6B                 | 8/8         | —                         | —                                        | —                                      |
| Qwen3-0.6B-W8A8            | 0/8         | 4                         | 0.407022                                 | 0.167986                               |
| Qwen3.5-0.8B               | 8/8         | —                         | —                                        | —                                      |
| Qwen2.5-VL-7B-Instruct     | 8/8         | —                         | —                                        | —                                      |
| Qwen3-8B-W8A8              | 0/8         | 5                         | 0.249067                                 | —                                      |
| DeepSeek-V2-Lite           | 8/8         | —                         | —                                        | —                                      |
| Qwen3.8-27B                | 7/8         | —                         | 0.095963                                 | —                                      |
| Qwen3.8-27B-W8A8           | 0/8         | 1                         | 0.126826                                 | 0.422628                               |
| Qwen3.8-27B-W8A8-MXFP8     | 6/8         | —                         | —                                        | 0.235281                               |
| Qwen3-30B-A3B-W8A8         | 1/8         | —                         | 0.330160                                 | 2.971161                               |
| Qwen3.6-35B-A3B            | 8/8         | —                         | —                                        | —                                      |
| Qwen3.6-35B-A3B-W8A8       | 5/8         | —                         | 0.194323                                 | 0.147242                               |
| Qwen3.6-35B-A3B-W4A8-MXFP  | 4/8         | 1                         | 0.130833                                 | 0.219069                               |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | 5/8         | 1                         | 0.144352                                 | —                                      |

## 精度问题分析

通过对算子进行单独的分析和消融实验，最终找到三个关键的导致logprob产生较大误差的问题：

1. aten.sigmoid → aten.mul 算子在融合后丢弃了sigmoid 中间舍入：恢复融合前丢失的一次 BF16/FP16 舍入

2. **独立的 `npu_rms_norm`**的计算方式在Inductor 与 CANN 原生 `npu_rms_norm`。两者数学公式相同，但平方和的归约顺序、倒数平方根指令和中间实现存在数值偏差。

3. 27B-W8A8、35B-W8A8：NormQuant 融合。这个在eager与defalut中也会出现。

   npu_add_rms_norm→ 保存 BF16 Norm 中间结果→ npu_dynamic_quant 编译路径可以把满足条件的部分替换为：npu_add_rms_norm_dynamic_quant 这个融合改变了 Norm 中间结果的保存方式和量化实现。已有算子级比较显示，融合与非融合的 residual 可以完全一致，但 scale 不完全一致，INT8 输出也会相差少量整数值。因此，eager 与编译路径之间会出现数值差异。

| 模型                       | 最小有效诊断组合                             | 完整 1024-token 结果 |
| -------------------------- | -------------------------------------------- | -------------------- |
| Qwen3-0.6B                 | 原生 RMSNorm                                 | 8/8，logprob 0       |
| Qwen3-0.6B-W8A8            | 原生 RMSNorm                                 | 8/8，logprob 0       |
| Qwen3.5-0.8B               | 原生 RMSNorm + sigmoid 舍入                  | 8/8，logprob 0       |
| Qwen2.5-VL-7B-Instruct     | 原生 RMSNorm                                 | 8/8，logprob 0       |
| Qwen3-8B-W8A8              | 原生 RMSNorm                                 | 8/8，logprob 0       |
| DeepSeek-V2-Lite           | 原生 RMSNorm                                 | 8/8，logprob 0       |
| Qwen3.8-27B                | 原生 RMSNorm + sigmoid 舍入                  | 8/8，logprob 0       |
| Qwen3.8-27B-W8A8           | 原生 RMSNorm + sigmoid 舍入 + 关闭 NormQuant | 8/8，logprob 0       |
| Qwen3.8-27B-W8A8-MXFP8     | 原生 RMSNorm + sigmoid 舍入                  | 8/8，logprob 0       |
| Qwen3-30B-A3B-W8A8         | 原生 RMSNorm                                 | 8/8，logprob 0       |
| Qwen3.6-35B-A3B            | 原生 RMSNorm + sigmoid 舍入                  | 8/8，logprob 0       |
| Qwen3.6-35B-A3B-W8A8       | 原生 RMSNorm + sigmoid 舍入 + 关闭 NormQuant | 8/8，logprob 0       |
| Qwen3.6-35B-A3B-W4A8-MXFP  | 原生 RMSNorm + sigmoid 舍入                  | 8/8，logprob 0       |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | 原生 RMSNorm + sigmoid 舍入                  | 8/8，logprob 0       |

## 任务集结果

在不对上述问题进行修改的情况下，运行抽样任务集200题结果：

| 模型及记录                     | MMLU / GSM8K：eager → Inductor                              |
| ------------------------------ | ----------------------------------------------------------- |
| Qwen3.5-0.8B                   | 57.0→52.0（-5.0 pp）/ 52.5→55.5（+3.0 pp）                  |
| Qwen3.8-27B BF16               | 87.0→88.5（+1.5 pp）/ 95.5→95.0（-0.5 pp）                  |
| Qwen3.8-27B-W8A8               | 86.8→87.6（+0.8 pp，1000 题）/ 95.4→95.2（-0.2 pp，500 题） |
| Qwen3.6-35B-A3B BF16           | 78.0→77.5（-0.5 pp）/ 82.5→80.5（-2.0 pp）                  |
| Qwen3.6-35B-A3B-W8A8           | 73.3→74.0（+0.7 pp，1000 题）/ 84.4→83.0（-1.4 pp，500 题） |
| Qwen3.6-35B-A3B-W4A8-MXFP      | 72.5→72.5 / 80.0→74.5（-5.5 pp）                            |
| Qwen3.6-35B-A3B-W8A8-MXFP8     | 72.5→78.5（+6.0 pp）/ 78.5→80.0（+1.5 pp）                  |
| Qwen3-0.6B BF16                | 52.0→55.5（+3.5 pp）/ 70.5→67.5（-3.0 pp）                  |
| Qwen3-0.6B-W8A8                | 43.0→50.0（+7.0 pp）/ 51.0→45.0（-6.0 pp）                  |
| Qwen3-8B-W8A8                  | 80.0→82.5（+2.5 pp）/ 88.5→89.5（+1.0 pp）                  |
| Qwen3-30B-A3B-W8A8             | 85.0→85.5（+0.5 pp）/ 89.5→95.5（+6.0 pp）                  |
| DeepSeek-V2-Lite BF16          | 26.0→29.0（+3.0 pp）/ 11.0→12.5（+1.5 pp）                  |
| Qwen2.5-VL-7B-Instruct（文本） | 75.0→76.5（+1.5 pp）/ 87.0→85.5（-1.5 pp）                  |
| Qwen3.8-27B-W8A8-MXFP8         | 89.5→92.5（+3.0 pp）/ 93.5→94.5（+1.0 pp）                  |

由于是抽样200题，数据不是很稳定，不过可以看出还是在同一水平线上，没有特别大的误差。

# 性能分析

## A5 性能测试结果

- 图捕获参数1024，覆盖prefill长度，减少host launch bound
- 测试方法：vllm bench serve

| 模型                           | 负载                | 吞吐加速比中位数 | TPOT 加速比中位数 | TTFT 加速比中位数 |
| ------------------------------ | ------------------- | ---------------- | ----------------- | ----------------- |
| Qwen3.6-35B-A3B-W8A8           | ShareGPT QPS1       | 1.001            | 1.035             | 1.011             |
| Qwen3.6-35B-A3B-W8A8           | ShareGPT QPS4       | 1.002            | 1.043             | 1.060             |
| Qwen3.6-35B-A3B-W8A8           | ShareGPT QPS16      | 1.012            | 1.011             | 1.019             |
| Qwen3.6-35B-A3B-W8A8           | ShareGPT QPSinf     | 1.016            | 1.014             | 1.021             |
| Qwen3.6-35B-A3B-W8A8           | 随机 8192/1024      | 1.014            | 1.014             | 1.011             |
| Qwen3.6-35B-A3B-W8A8           | 随机 32768/1024     | 1.008            | 1.009             | 1.002             |
| Qwen3.6-35B-A3B                | ShareGPT QPS1       | 1.000            | 1.010             | 0.966             |
| Qwen3.6-35B-A3B                | ShareGPT QPS4       | 1.000            | 0.995             | 0.958             |
| Qwen3.6-35B-A3B                | ShareGPT QPS16      | 0.999            | 0.998             | 0.994             |
| Qwen3.6-35B-A3B                | ShareGPT QPSinf     | 1.008            | 1.005             | 1.009             |
| Qwen3.6-35B-A3B                | 随机 8192/1024      | 1.014            | 1.012             | 1.040             |
| Qwen3.6-35B-A3B                | 随机 32768/1024     | 1.007            | 1.006             | 1.007             |
| Qwen3.6-35B-A3B-W8A8-MXFP8     | ShareGPT QPS1       | 1.000            | 1.012             | 1.034             |
| Qwen3.6-35B-A3B-W8A8-MXFP8     | ShareGPT QPS4       | 1.002            | 1.033             | 1.087             |
| **Qwen3.6-35B-A3B-W8A8-MXFP8** | **ShareGPT QPS16**  | **1.032**        | **1.032**         | **1.063**         |
| Qwen3.6-35B-A3B-W8A8-MXFP8     | ShareGPT QPSinf     | 1.025            | 1.018             | 1.029             |
| Qwen3.6-35B-A3B-W8A8-MXFP8     | 随机 8192/1024      | 1.008            | 1.009             | 0.994             |
| Qwen3.6-35B-A3B-W8A8-MXFP8     | 随机 32768/1024     | 1.009            | 1.013             | 0.986             |
| Qwen3.6-35B-A3B-W4A8-MXFP      | ShareGPT QPS1       | 1.000            | 1.007             | 0.966             |
| Qwen3.6-35B-A3B-W4A8-MXFP      | ShareGPT QPS4       | 1.001            | 0.993             | 0.990             |
| Qwen3.6-35B-A3B-W4A8-MXFP      | ShareGPT QPS16      | 0.993            | 0.993             | 0.984             |
| Qwen3.6-35B-A3B-W4A8-MXFP      | ShareGPT QPSinf     | 1.000            | 1.004             | 0.994             |
| Qwen3.6-35B-A3B-W4A8-MXFP      | 随机 8192/1024      | 1.013            | 1.015             | 0.988             |
| Qwen3.6-35B-A3B-W4A8-MXFP      | 随机 32768/1024     | 1.007            | 1.009             | 0.998             |
| Qwen3.8-27B-W8A8               | ShareGPT QPS1       | 1.000            | 1.013             | 1.018             |
| Qwen3.8-27B-W8A8               | ShareGPT QPS4       | 1.001            | 1.021             | 1.152             |
| Qwen3.8-27B-W8A8               | ShareGPT QPS16      | 1.016            | 1.015             | 1.025             |
| Qwen3.8-27B-W8A8               | ShareGPT QPSinf     | 1.011            | 0.992             | 1.014             |
| Qwen3.8-27B-W8A8               | 随机 8192/1024      | 1.011            | 1.012             | 1.006             |
| Qwen3.8-27B-W8A8               | 随机 32768/1024     | 1.009            | 1.008             | 1.011             |
| Qwen3.8-27B-W8A8-MXFP8         | ShareGPT QPS1       | 1.000            | 1.009             | 0.974             |
| Qwen3.8-27B-W8A8-MXFP8         | ShareGPT QPS4       | 1.001            | 1.007             | 1.018             |
| Qwen3.8-27B-W8A8-MXFP8         | ShareGPT QPS16      | 1.005            | 1.005             | 1.006             |
| Qwen3.8-27B-W8A8-MXFP8         | ShareGPT QPSinf     | 1.009            | 1.015             | 1.006             |
| Qwen3.8-27B-W8A8-MXFP8         | 随机 8192/1024      | 1.011            | 1.011             | 1.007             |
| Qwen3.8-27B-W8A8-MXFP8         | 随机 32768/1024     | 1.006            | 1.007             | 1.003             |
| Qwen3.8-27B-W8A8-TP2           | ShareGPT QPS1       | 1.000            | 1.015             | 1.026             |
| Qwen3.8-27B-W8A8-TP2           | ShareGPT QPS4       | 1.003            | 1.008             | 1.017             |
| **Qwen3.8-27B-W8A8-TP2**       | **ShareGPT QPS16**  | **1.035**        | **1.028**         | **1.057**         |
| Qwen3.8-27B-W8A8-TP2           | ShareGPT QPSinf     | 1.008            | 1.006             | 1.009             |
| Qwen3.8-27B-W8A8-TP2           | 随机 8192/1024      | 1.009            | 1.010             | 1.002             |
| Qwen3.8-27B-W8A8-TP2           | 随机 32768/1024     | 1.004            | 1.007             | 0.995             |
| Qwen3-30B-A3B-W8A8             | ShareGPT QPS1       | 1.001            | 1.049             | 0.992             |
| Qwen3-30B-A3B-W8A8             | ShareGPT QPS4       | 1.003            | 1.053             | 1.031             |
| **Qwen3-30B-A3B-W8A8**         | **ShareGPT QPS16**  | **1.034**        | **1.034**         | **1.067**         |
| **Qwen3-30B-A3B-W8A8**         | **ShareGPT QPSinf** | **1.051**        | **1.046**         | **1.053**         |
| **Qwen3-30B-A3B-W8A8**         | **随机 8192/1024**  | **1.053**        | **1.051**         | **1.080**         |
| Qwen3-30B-A3B-W8A8             | 随机 32768/1024     | 1.013            | 1.017             | 0.992             |
| Qwen2.5-VL-7B-Instruct         | ShareGPT QPS1       | 1.000            | 1.022             | 1.012             |
| Qwen2.5-VL-7B-Instruct         | ShareGPT QPS4       | 1.000            | 1.053             | 1.027             |
| **Qwen2.5-VL-7B-Instruct**     | **ShareGPT QPS16**  | **1.043**        | **1.051**         | **1.240**         |
| **Qwen2.5-VL-7B-Instruct**     | **ShareGPT QPSinf** | **1.052**        | **1.055**         | **1.092**         |
| Qwen2.5-VL-7B-Instruct         | 随机 8192/1024      | 1.038            | 1.049             | 0.948             |
| Qwen2.5-VL-7B-Instruct         | 随机 32768/1024     | 1.019            | 1.023             | 1.004             |
| DeepSeek-V2-Lite               | ShareGPT QPS1       | 1.000            | 0.996             | 0.995             |
| DeepSeek-V2-Lite               | ShareGPT QPS4       | 1.000            | 1.002             | 1.017             |
| DeepSeek-V2-Lite               | ShareGPT QPS16      | 1.003            | 1.002             | 1.005             |
| DeepSeek-V2-Lite               | ShareGPT QPSinf     | 1.002            | 0.999             | 1.011             |
| DeepSeek-V2-Lite               | 随机 8192/1024      | 1.006            | 1.004             | 1.027             |
| DeepSeek-V2-Lite               | 随机 32768/1024     | 0.998            | 0.996             | 1.006             |
| Qwen3-8B-W8A8                  | ShareGPT QPS1       | 1.000            | 1.030             | 1.003             |
| Qwen3-8B-W8A8                  | ShareGPT QPS4       | 1.001            | 1.040             | 1.005             |
| **Qwen3-8B-W8A8**              | **ShareGPT QPS16**  | **1.026**        | **1.032**         | **1.195**         |
| **Qwen3-8B-W8A8**              | **ShareGPT QPSinf** | **1.039**        | **1.039**         | **1.034**         |
| Qwen3-8B-W8A8                  | 随机 8192/1024      | 1.025            | 1.029             | 0.979             |
| Qwen3-8B-W8A8                  | 随机 32768/1024     | 1.005            | 1.005             | 1.010             |
| Qwen3.5-0.8B                   | ShareGPT QPS1       | 1.000            | 1.003             | 1.014             |
| Qwen3.5-0.8B                   | ShareGPT QPS4       | 1.000            | 0.982             | 0.999             |
| Qwen3.5-0.8B                   | ShareGPT QPS16      | 0.977            | 0.970             | 0.907             |
| Qwen3.5-0.8B                   | ShareGPT QPSinf     | 1.004            | 0.990             | 1.026             |
| Qwen3.5-0.8B                   | 随机 8192/1024      | 0.999            | 0.999             | 1.019             |
| Qwen3.5-0.8B                   | 随机 32768/1024     | 1.011            | 1.011             | 1.008             |
| Qwen3-0.6B                     | ShareGPT QPS1       | 1.000            | 1.000             | 1.047             |
| Qwen3-0.6B                     | ShareGPT QPS4       | 1.000            | 0.982             | 1.056             |
| Qwen3-0.6B                     | ShareGPT QPS16      | 0.999            | 0.977             | 0.920             |
| **Qwen3-0.6B**                 | **ShareGPT QPSinf** | **1.051**        | **1.046**         | **1.088**         |
| **Qwen3-0.6B**                 | **随机 8192/1024**  | **1.066**        | **1.041**         | **1.439**         |
| Qwen3-0.6B                     | 随机 32768/1024     | 1.013            | 1.012             | 1.024             |
| Qwen3.8-27B                    | ShareGPT QPS1       | 1.000            | 1.007             | 0.997             |
| Qwen3.8-27B                    | ShareGPT QPS4       | 1.004            | 1.005             | 1.035             |
| Qwen3.8-27B                    | ShareGPT QPS16      | 1.003            | 1.002             | 1.003             |
| Qwen3.8-27B                    | ShareGPT QPSinf     | 1.005            | 1.007             | 1.003             |
| Qwen3.8-27B                    | 随机 8192/1024      | 1.007            | 1.010             | 0.987             |
| Qwen3.8-27B                    | 随机 32768/1024     | 1.004            | 1.003             | 1.011             |

从测试结果看，性能基本持平，部分模型有1%~5%收益，部分模型长上下文TTFT仍有略微落后1%~2%。

## 模型收益分析

### 获得收益的模型和场景

通过上面的性能测试结果可以看到Qwen3.6-35B-A3B-W8A8-MXFP8  Qwen3.8-27B-W8A8-TP2 Qwen2.5-VL-7B-Instruct Qwen3-30B-A3B-W8A8 Qwen3-8B-W8A8这几个模型在QPS16的场景下取得了3%以上的性能收益。

profile 组是受控条件下两种步各快了多少（第 1 节的表）。

压测组取自 ShareGPT QPS16，是把每个 token 的时间拆开的结果：TPOT 是一个请求从首 token 到末 token 之间所有引擎步的平均时长，不等于 decode 步，因为有新请求接入的步（下称混合步）要同时算 prefill，比纯 decode 步长得多；vllm bench serve 保存了逐请求的 ITL，ITL 的中位数就是纯 decode 步，ITL 的尖峰就是混合步（所有在跑的请求在同一时刻停顿，新请求的首 token 紧跟在停顿结束后出现）。

端到端组是压测的加速比。所有数字都是 Inductor 相对 default，箭头左 default、右 Inductor。

| 指标                               | Qwen3-30B-A3B-W8A8       | Qwen3-8B-W8A8           | Qwen2.5-VL-7B-Instruct  | Qwen3.6-35B-A3B-W8A8-MXFP8 | Qwen3.8-27B-W8A8-TP2      |
| ---------------------------------- | ------------------------ | ----------------------- | ----------------------- | -------------------------- | ------------------------- |
| **profile**                        |                          |                         |                         |                            |                           |
| decode 步（batch 8）               | −3.7%                    | −3.0%                   | −2.5%                   | −0.3%                      | −1.0%                     |
| **压测（ShareGPT QPS16）**         |                          |                         |                         |                            |                           |
| decode 步（ITL 中位数）            | 15.6 → 15.05 ms（−3.5%） | 7.85 → 7.54 ms（−4.0%） | 8.14 → 7.62 ms（−6.4%） | 15.7 → 15.6 ms（−0.7%）    | 16.56 → 16.49 ms（−0.5%） |
| 混合步（单 prompt）                | 19 → 20～22 ms           | 14 → 14～15 ms          | 32 → 32 ms              | 51～52 → 47 ms             | 234～258 → 231～252 ms    |
| 混合步时间占比                     | 14%～16% → 12%～15%      | 18% → 17%～19%          | 6%～7% → 2%～7%         | 28% → 27%                  | 41%～43% → 39%～41%       |
| **端到端**                         |                          |                         |                         |                            |                           |
| TPOT 加速比（QPS16）               | 1.034（2 轮）            | 1.032（2 轮）           | 1.047（5 轮）           | 1.034（3 轮）              | 1.035（5 轮）             |
| 随机 8192 负载：吞吐 / TTFT 加速比 | 1.053 / 1.080            | 1.025 / 0.979           | 1.038 / 0.948           | 1.009 / 0.999              | 1.007 / 0.976             |

数据分析：

1. **decode 步变快的三个模型。** Qwen3-30B-A3B-W8A8、Qwen3-8B-W8A8、Qwen2.5-VL-7B-Instruct 的压测 decode 步快 3.5%、4.0%、6.4%，TPOT 就是 +3.4%、+3.2%、+4.7%。收益就是 decode 步本身
2. **decode 步没变、混合步变了的两个模型。** Qwen3.6-35B-A3B-W8A8-MXFP8 和 Qwen3.8-27B-W8A8-TP2 的 decode 步在 profile 里和压测里都在 ±1% 内，TPOT 却有 +3.4%、+3.5%。TPOT 的改善主要来自少量长 ITL，而非纯 decode 中位数。35B 表现为混合步尖峰缩短；27B 表现为尖峰总贡献下降。

### 收益点profling分析

#### Qwen2.5-VL-7B-Instruct 

比较两对形状相同的步:

- **Decode**：default `w0/step75` 对 Inductor `w0/step80`，均为 FULL replay，batch 32，28 层 QKV GEMM 输入均为 `[32,3584]`。
- **混合步**：default 与 Inductor 的 `w0/step62`，均为 PIECEWISE、29 次 replay，28 层 QKV GEMM 输入均为 `[128,3584]`。
- 两侧 attention 的 Q 形状也完全一致。KV cache 总分配块数不同，但它不是本步序列长度，因此匹配时忽略该容量字段。所选 decode 对的 attention 耗时仅差 0.003 ms，可尽量减少实际上下文长度差异的影响。

##### 整体结果

| 指标             | Decode default | Decode Inductor | 变化                  | 混合步 default | 混合步 Inductor | 变化                  |
| :--------------- | :------------- | :-------------- | :-------------------- | :------------- | :-------------- | :-------------------- |
| 整步时长         | 13.896 ms      | 13.764 ms       | **−0.132 ms，−0.95%** | 29.903 ms      | 28.393 ms       | **−1.510 ms，−5.05%** |
| Device 时间      | 8.387 ms       | 7.941 ms        | **−0.446 ms，−5.32%** | 11.240 ms      | 10.422 ms       | **−0.818 ms，−7.28%** |
| 非 Device 间隙   | 5.509 ms       | 5.823 ms        | **+0.314 ms**         | 18.663 ms      | 17.971 ms       | **−0.692 ms**         |
| Device kernel 数 | 636            | 552             | **−84，−13.2%**       | 812            | 616             | **−196，−24.1%**      |
| Replay 次数      | 1              | 1               | 0                     | 29             | 29              | 0                     |
| HCCL 通信        | 0              | 0               | 0                     | 0              | 0               | 0                     |

- Decode 的 Device 侧明确快了 **5.32%**，但这一个配对里 Host/调度间隙增加了 0.314 ms，所以整步只快 **0.95%**。
- 128-token 混合步不仅 Device 快了 **7.28%**，非 Device 间隙也缩短了 0.692 ms，最终整步快 **5.05%**。

##### 算子融合收益-MRoPE 相关 kernel 增减

| Kernel                    | default 次数 | Inductor 次数 | default 时间 | Inductor 时间 | 变化             |
| :------------------------ | :----------- | :------------ | :----------- | :------------ | :--------------- |
| `InplaceCopy_Slice`       | 196          | 56            | 0.633624 ms  | 0.159049 ms   | **−0.474575 ms** |
| `InplaceCopy_ViewCopy`    | 112          | 0             | 0.359129 ms  | 0             | **−0.359129 ms** |
| `InplaceCopy_Cast`        | 1            | 57            | 0.001862 ms  | 0.118808 ms   | +0.116946 ms     |
| `clone_npu_mrope_split_*` | 0            | 84            | 0            | 0.188891 ms   | +0.188891 ms     |
| `copy_split_with_sizes_*` | 0            | 28            | 0            | 0.092162 ms   | +0.092162 ms     |
| 最后一个 RMSNorm 替换     | 1 个原生     | 1 个 Triton   | 0.006460 ms  | 0.005575 ms   | −0.000885 ms     |
| **合计**                  |              |               |              |               | **−0.436590 ms** |

实际 Device 时间减少 **0.446330 ms**，与上述项目的 **0.436590 ms** 相差不到 0.010 ms。

kernel 数也能对应：

- default 减少：140 个 `Slice`、112 个 `ViewCopy`；
- Inductor 新增：84 个 clone、28 个写回、56 个额外 `Cast`；
- 合计每步净减少 **84 个 kernel，即每层净减少 3 个**。

对于128-token 混合步：Device 收益更大：

| Kernel                    | default 次数 | Inductor 次数 | default 时间 | Inductor 时间 | 变化             |
| :------------------------ | :----------- | :------------ | :----------- | :------------ | :--------------- |
| `InplaceCopy_Slice`       | 196          | 56            | 0.655655 ms  | 0.160461 ms   | **−0.495194 ms** |
| `InplaceCopy_ViewCopy`    | 112          | 0             | 0.385620 ms  | 0             | **−0.385620 ms** |
| `InplaceCopy_TensorMove`  | 113          | 1             | 0.392885 ms  | 0.004351 ms   | **−0.388534 ms** |
| `InplaceCopy_Cast`        | 1            | 57            | 0.002365 ms  | 0.126497 ms   | +0.124132 ms     |
| `clone_npu_mrope_split_*` | 0            | 84            | 0            | 0.211505 ms   | +0.211505 ms     |
| `copy_split_with_sizes_*` | 0            | 28            | 0            | 0.121196 ms   | +0.121196 ms     |
| 最后一个 RMSNorm 替换     | 1 个原生     | 1 个 Triton   | 0.006538 ms  | 0.005684 ms   | −0.000854 ms     |
| **合计**                  |              |               |              |               | **−0.813369 ms** |

实际 Device 时间减少 **0.818499 ms**，同样基本完全对应。

与 decode 相比，混合步还消除了 **112 个 `TensorMove`**，因此：

- 每步净减少 **196 个 kernel**；
- 相当于每层净减少 **7 个 kernel**；
- Device 净收益从 decode 的约 0.44 ms 增加到约 0.81 ms。

因此主要收益来自 Slice、ViewCopy、TensorMove 的消除，扣除新增 Triton 和 Cast 后形成净收益。

####   Qwen3-30B-A3B-W8A8

##### 整体结果

| 指标             | Decode default | Decode Inductor | 变化                  | 混合步 default | 混合步 Inductor | 变化                  |
| :--------------- | :------------- | :-------------- | :-------------------- | :------------- | :-------------- | :-------------------- |
| 整步时长         | 14.873 ms      | 14.412 ms       | **−0.461 ms，−3.10%** | 35.828 ms      | 35.104 ms       | **−0.724 ms，−2.02%** |
| Device 时间      | 14.605 ms      | 14.213 ms       | **−0.392 ms，−2.69%** | 20.141 ms      | 19.512 ms       | **−0.629 ms，−3.12%** |
| 非 Device 间隙   | 0.268 ms       | 0.199 ms        | −0.069 ms             | 15.687 ms      | 15.592 ms       | −0.096 ms             |
| Device kernel 数 | 1016           | 924             | **−92，−9.06%**       | 1141           | 998             | **−143，−12.53%**     |
| Replay 次数      | 1              | 1               | 0                     | 49             | 49              | 0                     |
| HCCL 通信        | 0              | 0               | 0                     | 0              | 0               | 0                     |

##### Kernel 增减

| Kernel                                                  | default 次数 | Inductor 次数 | default 时间 | Inductor 时间 | 变化             |
| :------------------------------------------------------ | :----------- | :------------ | :----------- | :------------ | :--------------- |
| `RmsNorm`，含最后一个 norm                              | 95           | 0             | 0.481430 ms  | 0             | **−0.481430 ms** |
| `Contiguous_Slice`                                      | 94           | 0             | 0.371208 ms  | 0             | **−0.371208 ms** |
| `triton_unk_fused_npu_rms_norm_split_with_sizes_view_*` | 0            | 94            | 0            | 0.377652 ms   | +0.377652 ms     |
| 最后一个 `triton_unk_fused_npu_rms_norm_1`              | 0            | 1             | 0            | 0.004543 ms   | +0.004543 ms     |
| **Q/K RMSNorm 路径净收益**                              |              |               |              |               | **−0.470443 ms** |

也就是 default 的：

```
QKV split → Q/K contiguous 拷贝 → 原生 RmsNorm
```

被替换为直接从 QKV 输出读取的 Triton RMSNorm kernel。每层的 4 个 kernel 变成 2 个，主要收益是消除两个连续化拷贝和两个原生 RMSNorm 调用。

| 步长变化项，负数表示更快                | Decode batch 32 | 128-token 混合步             |
| --------------------------------------- | --------------- | ---------------------------- |
| A：Q/K RMSNorm 与 split/contiguous 融合 | −0.470443 ms    | −0.443828 ms                 |
| B：MoE 输入 TensorMove 消除             | 无明显变化      | −0.179456 ms                 |
| MoE GroupedMatmul* 变化                 | +0.074793 ms    | +0.001606 ms，已包含在其他项 |
| 其他 Device kernel 合计                 | +0.003396 ms    | −0.005285 ms                 |
| 非 Device 间隙                          | −0.068526 ms    | −0.095681 ms                 |
| 整步变化                                | −0.460780 ms    | −0.724250 ms                 |

#### Qwen3-8B-W8A8

##### 整体结果

| 指标             | Decode default | Decode Inductor | 变化                    |
| :--------------- | :------------- | :-------------- | :---------------------- |
| 整步时长         | 11.962 ms      | 12.070 ms       | **+0.108 ms，慢 0.90%** |
| Device 时间      | 8.140 ms       | 7.849 ms        | **−0.292 ms，−3.58%**   |
| 非 Device 间隙   | 3.822 ms       | 4.221 ms        | **+0.400 ms**           |
| Device kernel 数 | 602            | 532             | **−70，−11.63%**        |
| HCCL 通信        | 0              | 0               | 0                       |

| 指标                   | Prefill default | Prefill  Inductor | 变化                 |
| ---------------------- | --------------- | ----------------- | -------------------- |
| 36 层 prefill 区间时长 | 19.007699 ms    | 18.446485 ms      | −0.561214 ms，−2.95% |
| Device 时间            | 17.412499 ms    | 17.013345 ms      | −0.399154 ms，−2.29% |
| 非 Device 间隙         | 1.595200 ms     | 1.433140 ms       | −0.162060 ms         |
| Device kernel 数       | 648             | 576               | −72，恰好每层 −2     |
| HCCL 通信              | 0               | 0                 | 0                    |

##### Kernel 增减

Decode：Q/K RMSNorm 融合净省 0.314 ms

| Kernel                     | default 次数 | Inductor 次数 | default 时间 | Inductor 时间 | 变化             |
| :------------------------- | :----------- | :------------ | :----------- | :------------ | :--------------- |
| `RmsNorm`，含最后一个 norm | 73           | 0             | 0.344357 ms  | 0             | **−0.344357 ms** |
| `Contiguous_Slice`         | 72           | 0             | 0.286977 ms  | 0             | **−0.286977 ms** |
| Q/K RMSNorm Triton kernel  | 0            | 72            | 0            | 0.311720 ms   | +0.311720 ms     |
| 最后一个 Triton RMSNorm    | 0            | 1             | 0            | 0.005810 ms   | +0.005810 ms     |
| **净收益**                 |              |               |              |               | **−0.313804 ms** |

36 层每层都是：

- default：Q/K 各一次 `Contiguous_Slice + RmsNorm`，共 4 个 kernel；
- Inductor：Q/K 各一个融合 Triton kernel，共 2 个。

实际 Device 只减少 0.291723 ms，原因是其他 kernel 合计增加了 0.022081 ms：

**Device 收益只有 Q/K RMSNorm 融合这一个明确来源**。这个模型是 dense，没有 Qwen3-30B 的 MoE 输入 clone 收益。

### 结论

1. Inductor 这次没有带来计算 kernel 层面的优化。
2. 在图捕获不能覆盖prefill 与decode混合步时，算子融合可以带来较为明显的节省host下发收益。

3. Inductor在较旧版本模型存在一定明显优化。vllm-ascend 已经把 Qwen3.5、Qwen3.6、Qwen3.8 一族的 split + QK-norm + MRoPE 做成了一个自定义算子，把 DeepSeek-V2-Lite 的每一层都做成了自定义算子，Inductor 能动的只剩小张量上的 `+1.0`、split/clone、index 这些，净效果不明显；Qwen3 系列和 Qwen2.5-VL-7B-Instruct 的 QK-norm、MRoPE 拷贝还是普通算子，有明显收益点。目前已知的收益点：
   1. Q/K RMSNorm 与 split 融合
   2. MoE 输入的 clone 消除
   3. MRoPE 切分与写回的拷贝重写

4. 在较新的模型上，Inductor的性能与default基本持平，略有浮动。

## deepseek v4.1 flash 1017 精度和性能分析

A5四卡部署方式如下：

| 并行   | DP 4 / TP 1 / EP 4                          |
| ------ | ------------------------------------------- |
| 量化   | --quantization deepseek_v4_fp8              |
| 图捕获 | FULL_DECODE_ONLY，捕获阶梯 1,2,4,8,16,24,32 |
| 上下文 | max-model-len 40960                         |

另外需要对两处代码进行适配方可运行。

### 精度

| 模型                     | PR 规则通过 | 首 Token 不同：失败输入数 | 首 Token logprob 最大误差（阈值 0.0689） | Decode logprob 最大误差（阈值 0.1378） | Decode Top-20 未找到：失败输入数 |
| ------------------------ | ----------- | ------------------------- | ---------------------------------------- | -------------------------------------- | -------------------------------- |
| DeepSeek-V4.1-Flash-1017 | 1/8         | 1                         | 0.296395                                 | 2.954152                               | —                                |

### 性能

| 模型                     | 轮次 | 负载              | 吞吐加速比 | TPOT 加速比 | TTFT 加速比 |
| ------------------------ | ---- | ----------------- | ---------- | ----------- | ----------- |
| DeepSeek-V4.1-Flash-1017 | 1    | sharegpt_qps_4    | 0.995      | 1.060       | 1.138       |
| DeepSeek-V4.1-Flash-1017 | 1    | sharegpt_qps_16   | 1.060      | 1.094       | 1.135       |
| DeepSeek-V4.1-Flash-1017 | 1    | sharegpt_qps_inf  | 0.926      | 0.910       | 0.930       |
| DeepSeek-V4.1-Flash-1017 | 1    | random_8192_1024  | 0.954      | 0.948       | 0.998       |
| DeepSeek-V4.1-Flash-1017 | 1    | random_32768_1024 | 0.957      | 0.939       | 1.005       |
| DeepSeek-V4.1-Flash-1017 | 2    | sharegpt_qps_4    | 1.000      | 1.101       | 1.190       |
| DeepSeek-V4.1-Flash-1017 | 2    | sharegpt_qps_16   | 0.956      | 0.951       | 0.970       |
| DeepSeek-V4.1-Flash-1017 | 2    | sharegpt_qps_inf  | 0.927      | 0.912       | 0.918       |
| DeepSeek-V4.1-Flash-1017 | 2    | random_8192_1024  | 0.956      | 0.954       | 0.977       |
| DeepSeek-V4.1-Flash-1017 | 2    | random_32768_1024 | 0.956      | 0.943       | 0.993       |

- 低并发短上下文（qps 4）两者相同，编译没有收益也没有损失。
- 高并发（qps_inf）稳定慢 **7.3%**，两遍一致，不是噪声。
- 长上下文（8192 / 32768 输入）稳定慢 **4.4%**，两遍一致。
- qps 16 的 Inductor 两遍相差 9.5%（1493.7 vs 1363.3），档位波动大

### 性能Profling分析

只在窗口尾部选 grouped matmul 全部落在 **48-token 档**的 burst，取跨度最小的一个（避免把两步合并），batch 8、捕获图 replay：

|                      | default                    | Inductor         |
| -------------------- | -------------------------- | ---------------- |
| kernel 次数          | 1789                       | 2371             |
| 步跨度               | 12.81 ms                   | 13.87 ms         |
| 设备忙时（各流求和） | 13.46 ms（105%，双流重叠） | 14.71 ms（106%） |

| 算子                                       | default           | Inductor                 |
| ------------------------------------------ | ----------------- | ------------------------ |
| HcPre                                      | 80 / 11.7         | 80 / 11.5                |
| mixed_quant_sparse_flash_mla（稀疏注意力） | 40 / 22.4         | 40 / 22.2                |
| GroupedMatmul（专家矩阵乘，48 档）         | 40 / 21.2         | 40 / 21.9                |
| QuantBatchMatmul                           | 40 / 19.8         | 40 / 19.8                |
| TransposeQuantBatchMatMul                  | 40 / 19.7         | 40 / 19.5                |
| MoeDistributeCombineV3（专家回传）         | 40 / 19.1         | 40 / 18.4                |
| MoeDistributeDispatchV3（专家分发）        | 40 / 15.7         | 40 / 17.1                |
| InplacePartialRotaryMul                    | 80 / 5.6          | 80 / 5.5                 |
| RmsNorm（融合）                            | 81 / 2.8          | —                        |
| triton 融合 rms_norm                       | —                 | 26 / 4.9                 |
| Rsqrt / Adds / Mul / ReduceMean / Cast     | 0 / 0 / 0 / 0 / 0 | 88 / 88 / 128 / 44 / 168 |

**多出来的 582 次 kernel 几乎全是 norm 拆解链**：`Rsqrt` 88 次、`Adds` 88 次、`Mul` 128 次、`ReduceMean` 44 次、`Cast` 168 次，加 26 次 triton 融合 rms_norm；它们替掉的是 default 里 81 次融合 `RmsNorm`（2.8 µs/次）

### 结论

存在性能bug，仍需进一步定位优化。

## A2 性能测试结果

| 模型                     | 负载                | 吞吐加速比中位数 | TPOT 加速比中位数 | TTFT 加速比中位数 |
| ------------------------ | ------------------- | ---------------- | ----------------- | ----------------- |
| Qwen3.6-35B-A3B-W8A8     | ShareGPT QPS1       | 1.000            | 0.997             | 1.006             |
| Qwen3.6-35B-A3B-W8A8     | ShareGPT QPS4       | 1.003            | 1.006             | 1.054             |
| Qwen3.6-35B-A3B-W8A8     | ShareGPT QPS16      | 1.010            | 1.010             | 1.017             |
| Qwen3.6-35B-A3B-W8A8     | ShareGPT QPSinf     | 1.015            | 1.009             | 1.025             |
| **Qwen3.6-35B-A3B-W8A8** | **随机 8192/1024**  | **1.041**        | **1.031**         | **1.171**         |
| **Qwen3.6-35B-A3B-W8A8** | **随机 32768/1024** | **1.103**        | **1.087**         | **1.200**         |
| Qwen3.6-35B-A3B          | ShareGPT QPS1       | 1.000            | 0.998             | 0.987             |
| Qwen3.6-35B-A3B          | ShareGPT QPS4       | 0.994            | 0.992             | 0.968             |
| Qwen3.6-35B-A3B          | ShareGPT QPS16      | 1.002            | 1.004             | 1.002             |
| Qwen3.6-35B-A3B          | ShareGPT QPSinf     | 1.009            | 1.007             | 1.015             |
| Qwen3.6-35B-A3B          | 随机 8192/1024      | 1.026            | 1.014             | 1.137             |
| **Qwen3.6-35B-A3B**      | **随机 32768/1024** | **1.069**        | **1.064**         | **1.146**         |
| Qwen3.8-27B              | ShareGPT QPS1       | 1.000            | 1.013             | 1.013             |
| Qwen3.8-27B              | ShareGPT QPS4       | 1.003            | 1.004             | 0.995             |
| Qwen3.8-27B              | ShareGPT QPS16      | 1.023            | 1.024             | 1.033             |
| Qwen3.8-27B              | ShareGPT QPSinf     | 1.021            | 1.023             | 1.025             |
| Qwen3.8-27B              | 随机 8192/1024      | 0.998            | 0.998             | 1.003             |
| Qwen3.8-27B              | 随机 32768/1024     | 1.000            | 0.999             | 1.002             |
| Qwen3.8-27B-W8A8         | ShareGPT QPS1       | 1.000            | 1.008             | 1.024             |
| Qwen3.8-27B-W8A8         | ShareGPT QPS4       | 1.009            | 1.009             | 1.021             |
| Qwen3.8-27B-W8A8         | ShareGPT QPS16      | 1.006            | 1.006             | 1.010             |
| Qwen3.8-27B-W8A8         | ShareGPT QPSinf     | 1.007            | 1.004             | 1.011             |
| Qwen3.8-27B-W8A8         | 随机 8192/1024      | 1.003            | 1.003             | 1.007             |
| Qwen3.8-27B-W8A8         | 随机 32768/1024     | 1.003            | 1.003             | 1.005             |
| Qwen3-30B-A3B-W8A8       | ShareGPT QPS1       | 1.000            | 1.019             | 1.025             |
| Qwen3-30B-A3B-W8A8       | ShareGPT QPS4       | 1.003            | 1.017             | 1.175             |
| Qwen3-30B-A3B-W8A8       | ShareGPT QPS16      | 1.019            | 1.021             | 1.026             |
| **Qwen3-30B-A3B-W8A8**   | **ShareGPT QPSinf** | **1.034**        | **1.029**         | **1.034**         |
| **Qwen3-30B-A3B-W8A8**   | **随机 8192/1024**  | **1.027**        | **1.021**         | **1.131**         |
| Qwen3-30B-A3B-W8A8       | 随机 32768/1024     | 1.006            | 1.006             | 1.006             |
| DeepSeek-V2-Lite         | ShareGPT QPS1       | 1.000            | 1.006             | 1.047             |
| DeepSeek-V2-Lite         | ShareGPT QPS4       | 1.004            | 1.005             | 1.024             |
| DeepSeek-V2-Lite         | ShareGPT QPS16      | 1.011            | 1.010             | 1.016             |
| DeepSeek-V2-Lite         | ShareGPT QPSinf     | 1.000            | 1.000             | 1.010             |
| **DeepSeek-V2-Lite**     | **随机 8192/1024**  | **1.004**        | **1.000**         | **1.125**         |
| DeepSeek-V2-Lite         | 随机 32768/1024     | 1.003            | 1.001             | 1.008             |
| Qwen3-8B-W8A8            | ShareGPT QPS1       | 1.000            | 1.015             | 1.022             |
| Qwen3-8B-W8A8            | ShareGPT QPS4       | 1.002            | 1.026             | 1.011             |
| Qwen3-8B-W8A8            | ShareGPT QPS16      | 1.022            | 1.022             | 1.039             |
| Qwen3-8B-W8A8            | ShareGPT QPSinf     | 1.029            | 1.027             | 1.032             |
| Qwen3-8B-W8A8            | 随机 8192/1024      | 1.007            | 1.008             | 1.004             |
| Qwen3-8B-W8A8            | 随机 32768/1024     | 1.003            | 1.003             | 1.004             |
| Qwen3.5-0.8B             | ShareGPT QPS1       | 1.000            | 1.016             | 1.027             |
| Qwen3.5-0.8B             | ShareGPT QPS4       | 1.001            | 1.017             | 1.030             |
| Qwen3.5-0.8B             | ShareGPT QPS16      | 1.023            | 1.025             | 1.051             |
| Qwen3.5-0.8B             | ShareGPT QPSinf     | 1.021            | 1.023             | 1.030             |
| **Qwen3.5-0.8B**         | **随机 8192/1024**  | **1.068**        | **1.047**         | **1.275**         |
| **Qwen3.5-0.8B**         | **随机 32768/1024** | **1.114**        | **1.092**         | **1.266**         |
| Qwen3-0.6B-W8A8          | ShareGPT QPS1       | 1.000            | 1.005             | 1.005             |
| Qwen3-0.6B-W8A8          | ShareGPT QPS4       | 1.000            | 1.001             | 0.991             |
| Qwen3-0.6B-W8A8          | ShareGPT QPS16      | 1.004            | 1.001             | 0.992             |
| Qwen3-0.6B-W8A8          | ShareGPT QPSinf     | 1.027            | 1.024             | 1.036             |
| **Qwen3-0.6B-W8A8**      | **随机 8192/1024**  | **1.049**        | **1.043**         | **1.178**         |
| **Qwen3-0.6B-W8A8**      | **随机 32768/1024** | **1.014**        | **1.013**         | **1.010**         |
| Qwen3-0.6B               | ShareGPT QPS1       | 1.000            | 1.006             | 1.038             |
| Qwen3-0.6B               | ShareGPT QPS4       | 1.000            | 1.009             | 1.024             |
| Qwen3-0.6B               | ShareGPT QPS16      | 0.972            | 0.972             | 0.897             |
| Qwen3-0.6B               | ShareGPT QPSinf     | 0.998            | 0.994             | 1.001             |
| Qwen3-0.6B               | 随机 8192/1024      | 1.027            | 1.019             | 1.226             |
| Qwen3-0.6B               | 随机 32768/1024     | 1.006            | 1.005             | 1.019             |
| Qwen2.5-VL-7B-Instruct   | ShareGPT QPS1       | 1.000            | 1.019             | 1.027             |
| Qwen2.5-VL-7B-Instruct   | ShareGPT QPS4       | 1.002            | 1.025             | 1.023             |
| Qwen2.5-VL-7B-Instruct   | ShareGPT QPS16      | 1.021            | 1.022             | 1.036             |
| Qwen2.5-VL-7B-Instruct   | ShareGPT QPSinf     | 1.020            | 1.020             | 1.015             |
| Qwen2.5-VL-7B-Instruct   | 随机 8192/1024      | 1.012            | 1.012             | 1.016             |
| Qwen2.5-VL-7B-Instruct   | 随机 32768/1024     | 1.008            | 1.008             | 1.010             |
| Qwen3.8-27B-W8A8-TP2     | ShareGPT QPS1       | 1.000            | 0.995             | 0.974             |
| Qwen3.8-27B-W8A8-TP2     | ShareGPT QPS4       | 0.991            | 0.993             | 0.968             |
| Qwen3.8-27B-W8A8-TP2     | ShareGPT QPS16      | 1.020            | 1.022             | 1.036             |
| Qwen3.8-27B-W8A8-TP2     | ShareGPT QPSinf     | 1.021            | 1.019             | 1.034             |
| Qwen3.8-27B-W8A8-TP2     | 随机 8192/1024      | 0.995            | 0.997             | 0.962             |
| Qwen3.8-27B-W8A8-TP2     | 随机 32768/1024     | 0.998            | 0.998             | 1.002             |

### 结论

性能基本持平，加速比>1， 略有加速效果，部分模型的长上下文场景加速效果明显。
