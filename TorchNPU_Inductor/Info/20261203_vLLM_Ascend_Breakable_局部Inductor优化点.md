# vLLM-Ascend Breakable 模型的局部 Inductor 优化点调研

> **调研日期**：2026 年 12 月 3 日  
> **代码范围**：vllm-ascend main、vLLM main、TorchNPU Inductor 当前实现  
> **调研方式**：静态代码路径、算子序列、shape/调用频率和现有融合覆盖分析  
> **重要限制**：本文未在 NPU 上执行编译、profiling 或端到端性能测试；所有优先级均表示建议实验顺序，不代表已测得的加速比。

---

## 1. 结论摘要

已接入 Breakable 的 vllm-ascend 模型中，仍存在未被 custom/CANN/Triton 融合覆盖、适合局部 Inductor 编译的区域，但高价值候选分布不均。

最值得优先验证的方向：

1. **DeepSeek V4/V4.1 HyperConnection 的 FP32 混合归约尾部**：最可能减少真实 HBM 流量，适合作为性能价值验证。
2. **Kimi 量化 MLA decode 的 q_pe 双除法与 cast**：特定量化配置下，每个 MLA decode 层执行，具有带宽优化空间。
3. **Kimi/GLM KDA 的 `float().sigmoid()`**：范围小、纯 elementwise、风险较低，适合作为局部 Inductor 接入正确性的首个 pilot。
4. **Step5 Add+RMSNorm fallback 与 MTP 双 Norm+concat**：配置命中时值得优化，但默认路径已有专用融合，不能无条件实施。

不建议重复优化：

- Qwen3 Dense 已融合的 RMSNorm、SwiGLU、RoPE 和 attention 主体；
- DeepSeek 默认 MoE router、GMM+SwiGLU+quant、compressor 和主要 indexer 路径；
- GLM5Next 已进入 CANN `key_pool` 的 KNorm；
- Step5 默认 fused router、QKNorm/RoPE 和稀疏更新专用 kernel。

---

## 2. 候选筛选标准

### 2.1 适合局部 Inductor 的区域

优先选择：

- 连续的纯 tensor 计算；
- 以 pointwise、broadcast、cast、reduction 为主；
- 存在中间 tensor 物化或重复 HBM 读写；
- 每层或每个 decode step 重复执行，或者单次 tensor 较大；
- 可用 `fullgraph=True` 捕获；
- 能在 ACLGraph capture 前完成编译和 warmup；
- 不需要跨越通信、host metadata、动态 Python 控制流或 opaque custom op。

### 2.2 不适合的区域

排除：

- 已有 NPU custom fused kernel 的区域；
- 只有 view/slice，没有实际 device 计算的区域；
- 只有一次 cast/copy、无法形成融合簇的区域；
- host metadata 构造、`.item()`、lazy import 和 Python 调度；
- attention/MoE/通信主体等专用 kernel；
- 需要跨多个 eager-break/custom-op 边界才能融合的区域；
- 数值微小变化可能改变 TopK expert 选择且没有明确收益的区域。

### 2.3 优先级定义

- **P0-性能验证**：最可能产生可测量的端到端收益，优先做性能实验。
- **P0-接入验证**：改造简单、边界清晰，适合先打通局部 Inductor 与 Breakable/ACLGraph。
- **P1**：配置相关或收益需要 profiling 佐证。
- **P2**：主要减少 launch，tensor 较小或 HBM 流量基本不减少，不宜作为性能重点。

---

## 3. 候选总表

| 优先级 | 模型/区域 | 原始算子序列 | 主要潜在收益 | 关键限制 |
|--------|-----------|--------------|--------------|----------|
| **P0-性能验证** | DeepSeek V4.1 `hc_collapse` | FP32 cast → 广播乘 → sum(C) → BF16 | 消除大型 FP32 中间结果和 HBM 读写 | FP32 reduction/FMA 数值差异 |
| **P0-性能验证** | DeepSeek V4 `hc_head` 尾部 | scale/base → sigmoid → +eps → 广播乘 → sum → cast | target/draft 复用，减少 FP32 中间结果 | DSpark 接受率和数值差异 |
| **P0（配置内）** | Kimi 量化 MLA q_pe | 两次 broadcast division → BF16 cast | 每个 decode 层执行，三个 memory-bound op 可融合 | 仅特定量化配置；strided view；位于 eager break 内 |
| **P0-接入验证** | Kimi KDA beta | FP32 cast → sigmoid | 2 个 kernel 有望变 1 个，消除中间 tensor | tensor 较小；部分路径位于辅助 stream/eager break |
| **P0-接入验证** | GLM5Next chunked-prefill beta | FP32 cast → sigmoid | upstream 已有直接局部编译先例 | 只覆盖 prefill，decode 已在 recurrent kernel 内处理 |
| **P1（条件命中时高价值）** | Step5 Add+RMSNorm fallback | residual add → RMSNorm → 必要 cast | 每个 decoder layer 可出现两次 | 默认 guard 命中时已有 fused Triton kernel |
| **P1** | Step5 MTP 双 Norm+concat | cast → enorm → hnorm → cat | 减少 cast/concat 中间结果 | 可能仍生成两个 reduction；已有专用 Triton kernel可对比 |
| **P1（配置内）** | GLM5Next INT8 indexer | abs/amax/div/clamp/round/cast | 较大的 pointwise+reduction 融合空间 | 仅显式 INT8 indexer 配置 |
| **P2/通用能力验证** | TP>1 VocabParallelEmbedding | 比较、布尔运算、offset、取反、long cast | 融合一串 `[T]` pointwise 小 kernel | 每次 forward 仅一次，TP1 不命中 |
| **P2** | Step5/GLM 小型 weight scaling | cast → scalar mul | 减少 launch | tensor 很小，端到端收益可能不可测 |
| **P2** | DeepSeek MLA K/V contiguous | 两个独立 contiguous | 可能合并 launch | 字节读写基本不减少 |
| **暂不优先** | DeepSeek MLA zero+slice 输出拼装 | zero → slice copy → custom linear → copy | 可能减少无效零写 | 动态边界、alias 和 capture 特化风险高 |

---

## 4. P0 性能候选：DeepSeek HyperConnection

### 4.1 DeepSeek V4.1 最终 `hc_collapse`

**位置**：`vllm_ascend/models/deepseek_v41/model.py:1098-1100`

```python
@staticmethod
def hc_collapse(x, pre_mix):
    return (pre_mix.unsqueeze(-1) * x.float()).sum(-2).to(x.dtype)
```

原始序列：

```text
x: [T,C,H] BF16
  → FP32 cast
  → pre_mix [T,C] 广播乘
  → 沿 C 维 reduction
  → BF16 cast
```

#### 当前融合边界

- decoder 内部 `hc_pre/hc_post` 已有 NPU custom op；
- 最终 collapse 未融合；
- 通常 `C=4`，`H` 可达 5120；
- 每个 target forward 一次，仅最后 PP rank 执行。

#### Inductor 优化机会

- 合并 cast、广播乘、reduction 和输出 cast；
- 避免物化完整 FP32 乘法结果；
- 减少中间 tensor 的 HBM 写入和读取；
- 将多个 launch 合成一个或少量 kernel。

#### 风险与验证

- FP32 reduction 顺序可能变化；
- FMA 使用可能改变数值；
- upstream Triton 实现对 FP fusion 有特殊限制，说明该区域对数值敏感；
- 必须比较 eager/compiled、capture/replay 和不同 TP/PP 配置下的输出。

**定位：最适合验证局部 Inductor 是否能带来真实性能收益的首个候选。**

### 4.2 DeepSeek V4 `hc_head` 的 GEMM 后尾部

**位置**：`vllm_ascend/models/deepseek_v4/model.py:937-944`

```python
x = x.flatten(1).float()
x_norm = self.hc_norm(x)
mixes = torch.nn.functional.linear(x_norm, hc_fn)
pre = torch.sigmoid(mixes * hc_scale + hc_base) + self.hc_eps
y = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=1)
return y.to(dtype)
```

#### 推荐 leaf 边界

只编译 `mixes` 之后：

```text
mixes
  → scale/base
  → sigmoid
  → +eps
  → 广播乘 x
  → 沿 C reduction
  → cast
```

保留在外部：

- `F.linear`；
- 已有 RMSNorm；
- 前置 FP32 cast。

#### 价值

- 与 V4.1 collapse 类似，可减少 FP32 中间 tensor；
- target 每 forward 一次；
- V4 DSpark draft forward 也执行，可复用同一 leaf。

#### 风险

除一般数值误差外，还需验证：

- DSpark draft 接受率；
- 平均接受长度；
- end-to-end TPOT，而不仅是 leaf 时间。

---

## 5. P0 配置候选：Kimi 量化 MLA q_pe

**位置**：`vllm_ascend/attention/mla_v1.py:3502-3521`

```python
decode_ql_nope, dequant_scale_q_nope = torch_npu.npu_dynamic_quant(
    decode_ql_nope, dst_type=torch.float8_e4m3fn
)
decode_q_pe = (
    decode_q_pe
    / dequant_scale_q_nope.unsqueeze(-1)
    / self.fak_descale_float
).to(torch.bfloat16)
```

### 5.1 推荐 leaf 边界

只编译：

```text
decode_q_pe
  → 按 dequant scale 广播除法
  → fak_descale 除法
  → BF16 cast
```

前面的 `npu_dynamic_quant` 保持在外部。

### 5.2 触发条件

```text
fa_quant_layer=True
support_fp8_attention=True
use_quant_flashmla=False
```

`use_quant_flashmla=True` 时走 `_quantize_flashmla_query`，不经过该序列。

### 5.3 价值

- 每个满足条件的 MLA decode 层、每个 decode step 执行；
- `decode_q_pe` 约为 `[N,H_local,R]`，其中 `R=qk_rope_head_dim`；
- 相比 beta `[N,H]`，多了 RoPE 维，中间读写更值得优化；
- 三个 memory-bound op 有望合成一个 kernel。

### 5.4 风险

- 位于 MLA eager-break/custom-op 内部，replay 时 compiled wrapper 仍会执行；
- 输入可能是 strided view，需要按真实 stride warmup；
- wrapper/guard 开销必须计入；
- 不应手工把两次除法改为一次 reciprocal multiply；
- 需检查 Inductor 是否做了非 bitwise 的代数重排。

**定位：目标部署固定命中该量化配置时，可提升为 P0；否则不是 Kimi 通用优化。**

---

## 6. P0 接入候选：KDA beta

### 6.1 Kimi K3 KDA beta

**主要位置**：

- `vllm_ascend/ops/kimi_kda.py:215-223`
- 同文件 `:642-657`
- RecoverSSM 分支 `:1033-1035`

基本序列：

```python
beta = beta[:, :num_actual_tokens]
return beta if is_preprocessed else beta.float().sigmoid()
```

推荐只编译：

```text
BF16 beta → FP32 cast → FP32 sigmoid
```

不要纳入：

- token 分组；
- metadata；
- Python 分支；
- recurrent/chunk KDA 主计算。

#### 价值

- 普通 KDA 层中稳定出现；
- 两个 eager kernel 有望合成一个；
- 消除 FP32 cast 中间 tensor；
- 纯 elementwise，便于 `fullgraph=True` 和数值验证。

#### 限制

- shape 通常约为 `[1,N,H]`，tensor 较小；
- 性能收益可能主要来自 launch；
- 更适合作为接入正确性 pilot，而非性能重点。

#### 风险

- 部分路径在辅助 stream BFG 后处理；
- 部分路径在 eager break 内；
- sigmoid 数值差异会进入 recurrent state 并累积；
- 必须在 capture 前完成编译、guard 和 warmup。

### 6.2 GLM5Next chunked-prefill beta

**位置**：`vllm_ascend/models/glm5next/ops/kda.py:73-86`

```python
raw_beta.float().sigmoid()
```

upstream 已有直接对应先例：

- `vllm/models/glm5next/common/kda.py:150-157`
- `_cast_sigmoid` 局部 Inductor leaf。

#### 价值

- 语义对应最直接；
- 改造范围最小；
- 适合验证 compile→warmup→ACLGraph capture→replay 全链路。

#### 限制

- 只覆盖 chunked prefill；
- GLM decode/recurrent 已在 kernel 内处理 beta sigmoid；
- 不要误编译 decode 路径；
- tensor 较小，主要收益来自 launch 和中间写消除。

**定位：如果目标是先证明 vllm-ascend 局部 Inductor 接入可行，优先选择 GLM/Kimi beta。**

---

## 7. Step5 条件候选

### 7.1 Add+RMSNorm fallback

**位置**：`vllm_ascend/models/step5/model.py:1175-1187`

```python
if can_use_fused_add_rms_norm_cast(...):
    return fused_add_rms_norm_cast(...)

if residual is not None:
    hidden_states = self._add_for_residual(hidden_states, residual)
return self._cast_for_param_op(norm(hidden_states)), hidden_states
```

#### 默认路径

guard 命中时已有 `fused_add_rms_norm_cast`，不需要 Inductor。

#### 候选路径

仅当 dtype、layout、residual 或 FP32 配置导致 guard 未命中时：

```text
residual add → RMSNorm → 必要 cast
```

该 fallback 每个 decoder layer 可出现两次，因此实际配置命中时价值较高。

#### 实施前置条件

先在目标配置上统计 fallback 比例。若 profiling 显示默认全部进入 fused path，则取消该候选。

#### 风险

- FP32 reduction；
- 双输出语义；
- BF16 舍入顺序；
- optional residual 应使用静态函数变体，避免动态 Python 分支进入 leaf。

### 7.2 MTP 双 RMSNorm+concat

**相关位置**：

- `vllm_ascend/models/step5/mtp.py:46-79`
- upstream `vllm/models/step5/nvidia/mtp.py:120-172`

Ascend 可能执行：

```text
必要的 BF16 casts → enorm → hnorm → torch.cat
```

每个活跃 MTP predictor layer、每个 speculation step 执行。

#### Inductor 机会

- 融合独立 cast；
- 减少 concat 中间结果；
- 合并部分 launch。

#### 限制

- 可能仍生成两个独立 reduction kernel；
- 必须保留“先 BF16 舍入、再 norm”的语义；
- upstream 已有 `norm_concat` Triton kernel，应与直接适配专用 kernel 做对比。

---

## 8. P1/P2 其他候选

### 8.1 GLM5Next INT8 indexer 量化

**位置**：`vllm_ascend/attention/indexer_kpool.py:909-913`，调用点约为 `:1118-1120`、`:1176-1180`。

存在：

```text
cast → abs → amax → div → clamp → cast
以及 div → round → clamp → cast
```

这是较大的 memory-bound/reduction 区域，但只服务显式 INT8 indexer 配置。

**建议**：如果目标部署固定使用 INT8 indexer，可单独提升为 P1 或 P0 配置候选；否则不进入通用实施批次。

### 8.2 TP>1 VocabParallelEmbedding 掩码链

**位置**：

- `vllm_ascend/ops/vocab_parallel_embedding.py:307-332`
- 标准 embedding 调用 `:422-449`

典型序列：

```text
input >= start
→ input < end
→ logical_and
→ bool * start
→ input - offset
→ bool * delta
→ bitwise_not
→ long cast
```

有 added vocab 时还有第二组比较和 offset 计算。

#### 价值

- 代码注释本身就预期由 `torch.compile` 融合；
- Breakable 跳过整模型编译后，该预期不再成立；
- 可减少一串 `[T]` pointwise kernel 和临时 tensor。

#### 限制

- 每次 forward 仅执行一次，不随层数放大；
- TP1 不命中；
- 主要是 launch/分配收益，不是大带宽优化。

**定位：通用 Inductor 能力验证，P2。**

### 8.3 小型 weight scaling

包括：

- Step5 indexer weights：`vllm_ascend/models/step5/model.py:505-540`
- GLM5Next indexer 残段：`vllm_ascend/attention/indexer_kpool.py:980-982`

通常只剩：

```text
cast → scalar mul
```

可能由两个 kernel 变一个，但 tensor 很小。适合作为简单 fusion 测试，不应声称有端到端收益。

### 8.4 DeepSeek MLA K/V contiguous

**位置**：`vllm_ascend/attention/mla_v1.py:1890-1901`

两个独立输出：

```text
key.contiguous()
value.contiguous()
```

Inductor 可能合并 launch或提高并行度，但字节读写量基本不减少。大 prefill 下原始 copy 已较高效，只有小 prefill 的 launch 场景可能受益。

### 8.5 DeepSeek MLA 输出暂存与切片写入

**位置**：`vllm_ascend/attention/mla_v1.py:3695-3698`、`:3790-3819`

```text
zeros → decode slice copy → prefill slice copy → custom o_proj → output copy
```

理论上有机会减少无效零写，但：

- decode/prefill 边界动态；
- graph padding 影响 shape；
- 依赖 in-place alias；
- custom linear 将区域断开。

**建议：暂不优先。更直接的静态 fast path 可能比 Inductor 更合适。**

### 8.6 DeepSeek vision/hash MoE router fallback

**位置**：`vllm_ascend/ops/fused_moe/router/fused_topk_router.py:38-83`、`:246-276`

仅特定 `bias_vl` 和硬件不支持 fused vision/hash 时进入。可拆分编译 TopK 前后的 pointwise，但微小分数差异可能改变近似并列 expert 的选择。

**建议：只有 profiling 证明该 fallback 是热路径时才投入。**

---

## 9. 明确排除的区域

### 9.1 Qwen3 Dense

已有：

- `npu_add_rms_norm` / `npu_add_rms_norm_bias`；
- `npu_rms_norm`；
- `npu_swiglu`；
- `npu_rotary_embedding`；
- NPU attention。

已验证的 Qwen3-0.6B TP=1 Breakable 配置，没有核心局部 Inductor 候选。TP>1 时仅考虑通用 vocab mask。

### 9.2 DeepSeek-V2-Lite

- 默认 MoE router 已走 `npu_moe_gating_top_k`；
- GMM+SwiGLU+quant 已融合；
- Add-RMSNorm+quant 已有 pattern/custom replacement；
- shared/routed 尾部通常只有一次 add；
- 剩余 MLA copy 类候选价值偏低。

### 9.3 GLM5Next sparse indexer

不能直接照搬 upstream `_INDEXER_COMPILE`：

| upstream leaf | Ascend 当前情况 | 结论 |
|---------------|-----------------|------|
| KNorm：float → layer_norm → type_as | 已进入 CANN `key_pool` | 不再做通用 KNorm leaf |
| weight scale：weights × q_scale × scalar | 只剩更小的 cast+scalar mul | P2，不是同一序列 |
| head padding：new_zeros → cat | CANN 直接消费原始 head 数 | 无优化对象 |

### 9.4 Step5

已有：

- QKNorm/RoPE 专用 kernel；
- region score/top-k/sort 融合；
- current-region append/count/copy 融合；
- GBSA 和 summary 更新专用 kernel；
- 默认非 310P MoE router `npu_moe_gating_top_k`；
- Dense/shared/routed MLP activation NPU/CANN 融合。

GBSA 输出处通常只是同 dtype 的一次 slice copy，不构成值得 Inductor 的算子簇。

### 9.5 DeepSeek V4/V4.1

已有：

- compressor custom/Triton；
- DSA/MLA attention custom op；
- indexer QW/RoPE/quant/cache scatter/TopK；
- MoE shared/routed 合并 `muls_add_triton`。

不要尝试把 attention、compressor、indexer 或 MoE 主体交给通用局部 Inductor。

---

## 10. vllm-ascend 局部 Inductor 接入要求

### 10.1 显式指定 backend

当前：

```python
NPUPlatform.simple_compile_backend = "eager"
```

因此不能使用：

```python
torch.compile(backend=current_platform.simple_compile_backend)
```

否则不会真正启用 Inductor。

首个 leaf 建议：

```python
compiled_leaf = torch.compile(
    leaf_fn,
    backend="inductor",
    dynamic=True,
    fullgraph=True,
)
```

初版建议：

- token 维动态；
- head/hidden/TP 等静态；
- 不开启 max-autotune；
- 不跨 custom attention、通信和 host metadata。

### 10.2 初始化时机

worker 当前在 `torch.npu.set_device(...)` 后才执行：

```python
import torch_npu._inductor
```

leaf 第一次编译必须发生在后端注册完成之后。

`TORCHINDUCTOR_NPU_BACKEND` 可在第一次 compile 前设置。先验证 `default`，再按算子覆盖情况比较 `dvm`/`ascendc`。

### 10.3 capture 前完成 warmup

目标流程：

```text
模型加载
  → leaf compile/warmup
  → ACLGraph capture
  → replay
```

不能在以下阶段首次编译或 autotune：

- `capture_begin()` 之后；
- 辅助 stream capture；
- 正常请求 replay；
- 新 BatchDescriptor 第一次出现时。

warmup 覆盖：

- dtype；
- 真实 stride；
- 动态 token 维；
- 预期 capture buckets；
- target/draft 调用路径。

### 10.4 普通图块与 eager break 内的区别

普通区域内的 leaf：

- compiled kernel 可随 ACLGraph 捕获；
- replay 不需要重新进入 Python wrapper；
- 更适合 HC、Step5 MTP、vocab mask 等候选。

eager break 内的 leaf：

- replay 仍会进入 compiled wrapper；
- 必须保证 guard/cache 永远热；
- wrapper/guard 开销必须计入；
- 临时结果若只在该 eager 区域内部使用，地址稳定性风险较小；
- Kimi q_pe 和部分 KDA beta 属于此类。

### 10.5 编译成功不等于融合成功

建议诊断：

```bash
INDUCTOR_ASCEND_FALLBACK_WARNING=1
INDUCTOR_ASCEND_DUMP_FX_GRAPH=1
TORCH_LOGS=output_code
```

检查：

- 实际生成几个 NPU kernel；
- 哪些 op 回退 ACLNN/AscendC；
- 中间 FP32 tensor 是否消失；
- capture 后 kernel 数是否一致。

`fullgraph=True` 只能防止 Dynamo graph break，不能保证 Inductor 不发生 ACLNN fallback。

### 10.6 初版避免 autotune

原因：

- capture/warmup 期间 tuning 不可控；
- 不同 TP rank 可能选择不同 reduction config；
- 已有局部 Inductor autotune 导致跨 rank 非 bit-identical 的案例。

先使用固定默认配置，确认正确性后再考虑 pinned config。

### 10.7 多 rank cache 隔离

建议每个 rank 使用独立 `TORCHINDUCTOR_CACHE_DIR`，避免：

- 临时文件冲突；
- device/rank 特定产物误复用；
- 不同 rank cache 命中不一致。

稳定后再使用 `INDUCTOR_ASCEND_FX_GRAPH_CACHE` 或 MegaCache 做预热分发。

---

## 11. 验证方案

### 11.1 Leaf 级验证

每个候选至少比较：

```text
eager
vs compiled eager
vs compiled + ACLGraph capture/replay
```

记录：

- kernel 数；
- ACLNN fallback 数；
- leaf p50/p99 latency；
- 中间 tensor 分配和峰值显存；
- 编译时间；
- 冷/热 cache 启动时间。

shape 使用真实 capture buckets，不只测单一理想 shape。

### 11.2 端到端验证

指标：

- TTFT；
- TPOT；
-吞吐；
- 启动时间；
- 显存；
- 输出精度；
- 不同 batch descriptor 下是否重编译。

DSpark 额外记录：

- draft 接受率；
- 平均接受长度；
- 接受率变化是否抵消 kernel 收益。

### 11.3 数值与确定性

重点候选：

| 候选 | 数值风险 |
|------|----------|
| HC collapse/head | FP32 reduction 顺序、FMA、BF16 舍入 |
| Kimi q_pe | 除法代数重排、strided view、attention 输入精度 |
| KDA beta | sigmoid 误差进入 recurrent state 并累积 |
| Step5 Norm | FP32 reduction、双输出和 BF16 舍入 |
| Router fallback | 微小分数差异改变 expert 选择 |

测试：

- eager vs compiled；
- capture vs eager；
- 不同 TP rank；
- 多次 replay；
- 不同 batch 组成；
- batch invariance（若启用）。

### 11.4 接受标准

候选只有同时满足以下条件才保留：

1. 生成代码证明实际发生融合，而非仅包装 ACLNN fallback；
2. leaf 收益大于 wrapper/guard 开销；
3. 端到端 TTFT 或 TPOT 有可复现改善；
4. 精度和确定性无不可接受回退；
5. capture/replay 不触发新编译；
6. 冷/热启动成本可接受；
7. 多 rank 行为一致。

若只在 microbenchmark 加速而端到端不可测，应标记为“融合验证用例”，不要作为模型性能优化合入。

---

## 12. 推荐实施顺序

### 第一步：接入正确性 pilot

**GLM/Kimi KDA beta `float().sigmoid()`**

目标：

- 打通显式 Inductor backend；
- 验证动态 token 维；
- 验证 warmup、capture、replay；
- 验证 eager/compiled 数值；
- 验证多 stream、多 rank；
- 确保 replay 无重编译。

### 第二步：真实性能验证

**DeepSeek V4.1 `hc_collapse`，随后复用到 V4 `hc_head` 尾部**

目标：

- 消除 FP32 中间 tensor；
- 降低 leaf HBM 流量；
- 获得可复现的 TTFT/TPOT 收益；
- 控制 reduction/FMA 数值差异。

### 第三步：配置相关带宽优化

**Kimi 量化 MLA q_pe 双除法+cast**

仅在目标配置命中时投入，覆盖真实 stride 和 eager-break replay 开销。

### 第四步：按部署配置选择

- Step5 Add+RMSNorm fallback；
- Step5 MTP norm+concat；
- GLM INT8 indexer；
- TP vocab mask。

---

## 13. 最终建议

如果目标是**尽快证明 vllm-ascend 局部 Inductor 可行**：

> 先做 KDA beta，链路最简单，最适合验证 compile/warmup/capture/replay。

如果目标是**证明 Inductor 能带来不可忽略的模型性能收益**：

> 优先做 DeepSeek V4.1 `hc_collapse` 和 V4 `hc_head` 尾部，它们比小型缩放链更可能减少真实 HBM 流量。

如果目标是**优化特定线上模型**：

> 先确认实际配置是否命中 Kimi q_pe、Step5 fallback、GLM INT8 indexer 等条件路径，再决定实施顺序，不要把条件候选当成通用优化。

---

## 关键代码来源

- [DeepSeek V4.1 hc_collapse](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/deepseek_v41/model.py#L1098-L1100)
- [DeepSeek V4 hc_head](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/deepseek_v4/model.py#L937-L944)
- [Kimi MLA q_pe 量化尾部](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/mla_v1.py#L3502-L3521)
- [Kimi KDA beta](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/kimi_kda.py#L215-L223)
- [Step5 Add+RMSNorm](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/step5/model.py#L1175-L1187)
- [Ascend 当前编译后端配置](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/platform.py)
- [Inductor-Ascend 架构与能力](https://github.com/Ascend/pytorch/blob/master/torch_npu/_inductor/docs/overview/overview.md)
- [Ascend Inductor 配置与 fallback/autotune 开关](https://github.com/Ascend/pytorch/blob/master/torch_npu/_inductor/config.py)

---

**文档版本**：v1.0  
**维护建议**：完成每个候选的 NPU 实测后，补充“实际 fusion 结果、leaf 加速、端到端加速、数值结论和合入状态”，避免长期把静态候选当作已验证优化。
