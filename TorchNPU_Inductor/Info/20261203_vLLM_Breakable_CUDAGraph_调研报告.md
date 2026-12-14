# vLLM Breakable CUDA Graph 机制深度调研报告

> **调研日期**：2026 年 12 月  
> **调研对象**：vLLM main 分支（2026 年 12 月）+ vllm-ascend（2026 年 12 月）  
> **核心议题**：Breakable CUDA Graph 机制、与传统 torch.compile 路径的关系、手工融合覆盖现状、vllm-ascend 适配情况

---

## 目录

1. [背景与动机](#1-背景与动机)
2. [Breakable CUDA Graph 核心机制](#2-breakable-cuda-graph-核心机制)
3. [与传统 torch.compile 路径的对比](#3-与传统-torchcompile-路径的对比)
4. [默认启用状态与模型覆盖](#4-默认启用状态与模型覆盖)
5. [局部 compile 的使用情况](#5-局部-compile-的使用情况)
6. [性能表现与官方数据](#6-性能表现与官方数据)
7. [手工融合覆盖现状](#7-手工融合覆盖现状)
8. [自动优化是否仍需要](#8-自动优化是否仍需要)
9. [vllm-ascend 适配情况](#9-vllm-ascend-适配情况)
10. [设计哲学与未来方向](#10-设计哲学与未来方向)
11. [总结与建议](#11-总结与建议)

---

## 1. 背景与动机

### 1.1 传统 torch.compile 路径的问题

vLLM 传统的 Piecewise CUDA Graph 路径依赖 full-graph `torch.compile`：

```
模型完整 forward
    ↓
Dynamo 捕获完整 FX Graph
    ↓
vLLM 按 attention 等 splitting_ops 拆图
    ↓
执行自定义 fusion passes
    ↓
Inductor 编译普通图块
    ↓
Piecewise CUDA Graph
```

这带来了一系列问题：

- **模型适配成本高**：Dynamo 必须能追踪整个模型，custom op 需要 fake/meta 实现
- **启动时间长**：Inductor 编译可能需要几十秒到几分钟
- **维护复杂**：编译器 pass 需要跟随 PyTorch 版本更新
- **调试困难**：编译器问题与模型问题难以区分
- **限制模型开发**：复杂控制流、pybind、多 stream 等难以被 Dynamo 处理

### 1.2 新模型的特点

现代 LLM（DeepSeek V4、GLM5Next、Kimi K3 等）的关键路径已经高度优化：

- **手工 fused kernel**：fused_rmsnorm_quant、fused_silu_mul_fp8 等
- **厂商专用 kernel**：FlashAttention、CUTLASS、DeepGEMM、TileLang
- **硬件专用实现**：NVIDIA、AMD、Intel 分别优化

这些模型不再需要 Inductor 的自动融合，反而被全图编译限制。

### 1.3 Breakable 的设计目标

RFC #42770 明确提出：

> "Removing full-graph `torch.compile` requirement"

> "we will keep using torch.compile to fuse adjacent ops locally"

Breakable 的目标是：

1. **保留 CUDA Graph 收益**：普通区域仍以 Graph replay 执行
2. **降低模型适配成本**：不再要求 Dynamo 全图追踪
3. **减少启动时间**：避免 Inductor 编译
4. **支持复杂模型**：允许 pybind、多 stream、复杂控制流

---

## 2. Breakable CUDA Graph 核心机制

### 2.1 核心思想

Breakable 把"在哪里拆开 CUDA Graph"从**编译期 FX 拆分**改成**运行时 stream capture 中断**：

```
模型直接执行 forward
    ↓
普通 GPU 操作被 CUDA capture 录下来
    ↓
遇到标记的 eager break → 暂停 capture → eager 执行 → 继续 capture
    ↓
得到 [Graph, Eager, Graph, Eager, ...] 序列
```

### 2.2 四个核心组件

#### 2.2.1 `BreakableCUDAGraphCapture`

这是整个机制的 capture context：

```python
with BreakableCUDAGraphCapture(pool=pool) as capture:
    output = model(*static_inputs)
```

内部会：
- 创建 `torch.cuda.CUDAGraph`
- 调用 `capture_begin()`
- 将自身记录为当前线程的 active capture
- 退出时结束最后一个 graph segment

**thread-local**：当前实现不支持嵌套。

#### 2.2.2 `add_eager(fn)`

最底层的断图操作：

```python
def add_eager(fn):
    end_current_graph_segment()
    result = fn()                 # eager 执行
    segments.append(fn)           # 记录给以后 replay
    begin_next_graph_segment()
    return result
```

**关键区别**：
- **capture 时**：`fn()` 真正执行，返回结果给后续 forward
- **replay 时**：只是再次调用记录的 `fn`，不传递返回值

#### 2.2.3 `@eager_break_during_capture`

模型或 custom op 使用的装饰器：

```python
@eager_break_during_capture
def some_custom_op(..., output):
    ...
```

行为：
- 不在 capture 中：正常执行
- 当前没有正在捕获的 segment：正常执行
- 当前是 `CUDAGraphMode.FULL`：正常执行，让外层 Full Graph 捕获
- 当前是 Breakable Piecewise capture：触发 `add_eager()`

**装饰器顺序重要**：

```python
@eager_break_during_capture   # 最外层
@maybe_transfer_kv_layer
def unified_attention_with_output(...):
    ...
```

#### 2.2.4 `BreakableCUDAGraphWrapper`

面向 model runner 的封装：

- 判断当前是否应该捕获或回放
- 按 `BatchDescriptor` 管理 graph
- 第一次遇到某个 descriptor 时 capture
- 后续遇到相同 descriptor 时 replay
- 保存静态输出
- DEBUG 模式检查输入 tensor 地址

### 2.3 关键理解：replay 不会重新执行 Python forward

**最容易误解的一点**：

- **Capture 阶段**：整个 Python `forward` 确实会执行
- **Replay 阶段**：只执行记录的 segments，普通 Python 代码不会重新执行

```
Capture 时：
    Python 控制流执行
    ATen/custom op 发出 GPU 工作
    普通 GPU 工作被记录进 Graph
    标记的 eager break 被记录成 Python callable

Replay 时：
    for segment in segments:
        segment()  # 只执行这些
```

因此：
- 普通 Python 分支被冻结
- 普通 ATen/custom op 不会重新走 Python dispatch
- 只有被显式记录为 eager break 的函数会重新执行

### 2.4 静态地址与内存管理

#### 输入

Replay 前，model runner 必须把新输入复制进 capture 时使用的静态输入 buffer。

Wrapper 在 DEBUG 模式下检查：

```python
capture 输入地址 == replay 输入地址
```

#### 输出

输出保留在 capture 时的地址。Wrapper 保存弱引用，避免生命周期延长。

#### 内存池

各个 graph segment 可以使用同一个 CUDA Graph memory pool。Capture 前后处理：
- GC 和 allocator cache 清理
- graph pool 选择
- offloader 预取 stream 同步
- forward 结束后的 stream join

### 2.5 BatchDescriptor

Breakable 仍需要按形状捕获：

```python
@dataclass
class BatchDescriptor:
    num_tokens: int
    num_active_loras: int
    # ... 其他 shape 相关信息
```

执行逻辑：
```
当前 descriptor 没有 graph → warmup / capture
当前 descriptor 已有 graph → 更新静态输入和运行时上下文 → replay
没有可兼容的捕获配置 → 根据运行模式回退 eager
```

---

## 3. 与传统 torch.compile 路径的对比

### 3.1 架构对比

| 维度 | 传统 Compiled Piecewise | Breakable Piecewise |
|------|------------------------|---------------------|
| **模型入口** | Dynamo 捕获完整 forward | 直接执行 forward 进行 capture |
| **拆图时间** | FX/Inductor 编译阶段 | Runtime stream capture 阶段 |
| **普通图块 kernel 来源** | Inductor codegen、ATen、Triton | 普通 eager ATen/custom op 发出的 kernel |
| **Inductor 自动融合** | 有 | 没有 |
| **vLLM compiler passes** | 可以执行 | 不经过该管线 |
| **Eager 区域** | 由 FX 拆分决定 | 由运行时 eager break 显式决定 |
| **动态 attention metadata** | 图外处理 | Eager break 中读取当前上下文 |
| **模型编译适配** | 需要 Dynamo/custom op/fake impl | 不需要 full-graph Dynamo 支持 |
| **启动成本** | 编译 + CUDA Graph capture | CUDA Graph capture，外加可能的 custom JIT |
| **主要正确性风险** | guard、fake kernel、编译器、缓存 | 静态地址、控制流冻结、stream、断点位置 |
| **性能优化方式** | 自动融合 + custom passes + kernel | 显式 fused op + 专用 kernel + CUDA Graph |

### 3.2 计算图优化的缺失

**Breakable 模式下，传统计算图优化全部不做**：

| 优化类型 | 传统 torch.compile | Breakable |
|---------|-------------------|-----------|
| **算子融合** (Fusion) | ✅ Inductor 自动融合 | ❌ 不做 |
| **死代码消除** (DCE) | ✅ FX/Inductor 消除 | ❌ 不做 |
| **常量折叠** (Constant Folding) | ✅ 编译期计算 | ❌ 不做 |
| **布局优化** (Layout Opt) | ✅ Inductor 选择 | ❌ 不做 |
| **代数简化** | ✅ 如 `x*1` → `x` | ❌ 不做 |

**原因**：Breakable 没有"图"，只有"操作序列"。它不知道 kernel1 和 kernel2 之间的数学关系，只知道"这两个 kernel 被连续发射了"。

### 3.3 优化 pass 的缺失

**Breakable 模式下，vLLM 的所有自定义 pass 全部跳过**：

| Pass | 功能 | Breakable 下状态 |
|------|------|------------------|
| **fuse_allreduce_rms** | AllReduce + RMSNorm + FP8 融合 | ❌ 不执行 |
| **fuse_act_quant** | SiLU + Mul + FP8/NVFP4 融合 | ❌ 不执行 |
| **fuse_attn_quant** | Attention 输出量化融合 | ❌ 不执行 |
| **fuse_rope_kvcache** | RoPE + KV cache 写入融合 | ❌ 不执行 |
| **fuse_norm_quant** | RMSNorm + FP8 量化融合 | ❌ 不执行 |
| **enable_qk_norm_rope_fusion** | QK Norm + RoPE 融合 | ❌ 不执行 |
| **fuse_mla_dual_rms_norm** | MLA 双 RMSNorm 融合 | ❌ 不执行 |

**原因**：这些 pass 需要 FX Graph 才能执行，Breakable 没有 FX Graph。

### 3.4 性能收益来源

既然不做图优化，Breakable 的性能收益来自哪里？

#### 3.4.1 消除 Launch Overhead（主要收益）

即使不做融合，把 100 个 kernel 录进一个 CUDA Graph，replay 时只需要一次 launch：

```
Eager 模式:  launch kernel1 → launch kernel2 → ... → launch kernel100
Breakable:   replay Graph（内含100个kernel）
```

#### 3.4.2 保留手工优化

模型作者已经在代码里写好了优化：

```python
fused_rmsnorm_quant(...)
fused_silu_mul_fp8(...)
flash_attention(...)
```

这些**显式的 fused op** 在 Breakable 下直接执行。

#### 3.4.3 避免编译器错误优化

有时 Inductor 的自动优化反而帮倒忙（如 FP32 residual 问题）。Breakable 完全绕过编译器，避免了这类"优化错误"。

---

## 4. 默认启用状态与模型覆盖

### 4.1 默认启用状态

**是的，Breakable 已经默认启用**，但只针对特定模型：

- **39 个模型架构**默认启用
- **ROCm 平台**：部分模型不默认启用（因为性能回退）
- **其他模型**：仍使用传统 `torch.compile` 路径

启用时日志：

```
Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. 
Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
```

### 4.2 默认启用的模型列表

当前 `DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES` 包含 **39 个模型架构**：

#### DeepSeek 系列
- `DeepseekV32MTPModel`
- `DeepseekV32ForCausalLM`
- `DeepseekV4ForCausalLM`
- `DeepseekV4ForConditionalGeneration`
- `DeepSeekV4MTPModel`
- `DeepseekV41ForCausalLM`

#### GLM 系列
- `Glm5NextForCausalLM`
- `Glm5NextForConditionalGeneration`
- `Glm5NextMTPModel`
- `GlmMoeDsaForCausalLM`

#### Kimi 系列
- `KimiK3ForConditionalGeneration`
- `KimiK3MTPModel`
- `KimiK31ForConditionalGeneration`
- `KimiLinearForCausalLM`

#### 其他
- `AliceAIForCausalLM`
- `BeamForCausalLM`
- `Dots3NoteForCausalLM` / `Dots3NoteMTPModel`
- `HYV4ForCausalLM` / `HYV4FlashForCausalLM` / `HYV4FlashVLForConditionalGeneration` / `HYV4MTPModel` / `HYV4DFlyModel`
- `InklingForCausalLM` / `InklingForConditionalGeneration` / `Inkling2ForConditionalGeneration` / `Inkling2LoopForConditionalGeneration`
- `MiniCPM5MoEForCausalLM`
- `MiniMaxM3SparseForCausalLM` / `MiniMaxM3SparseForConditionalGeneration`
- `MistralLarge4ForCausalLM`
- `MuseSparkForCausalLM` / `MuseSparkForConditionalGeneration`
- `Qwen4ExpForCausalLM` / `Qwen4ExpForConditionalGeneration` / `Qwen4ExpMTP`
- `Step5ForCausalLM` / `Step5ForConditionalGeneration`

### 4.3 平台差异

- **CUDA**：全部 39 个模型默认启用
- **ROCm**：部分模型不默认启用（因为性能回退）
- **XPU**：全部 39 个模型默认启用

---

## 5. 局部 compile 的使用情况

### 5.1 GLM5Next：确认使用局部 compile

在 `vllm/models/glm5next/common/attention.py` 中，**明确使用了局部 `torch.compile`**：

```python
_INDEXER_COMPILE = dict(
    dynamic=True,
    backend=current_platform.simple_compile_backend,
    options=maybe_disable_graph_partition(current_platform.simple_compile_backend),
)

@torch.compile(**_INDEXER_COMPILE)
def _fused_indexer_k_norm(x, weight, bias, dim, eps):
    # Fuse fp32 cast + layer_norm + cast-back (was 3 kernels) into one
    return F.layer_norm(x.float(), (dim,), weight, bias, eps).type_as(x)

@torch.compile(**_INDEXER_COMPILE)
def _fused_indexer_weight_scale(weights, q_scale, scale):
    # Fuse the weight-scaling muls (was 2 kernels) into one
    return (weights.unsqueeze(-1) * q_scale * scale).squeeze(-1)

@torch.compile(**_INDEXER_COMPILE)
def _pad_indexer_heads(x, pad):
    # Fuse new_zeros + cat (was 2 kernels) into one
    return torch.cat([x, x.new_zeros(x.shape[0], pad, *x.shape[2:])], dim=1)
```

**注释明确说明**：

> "The MLA indexer runs under breakable-CG (CompilationMode.NONE), which blocks FX-graph fusion of the surrounding eager ops; carving each cluster into its own @torch.compile leaf (backend==inductor) still fuses them."

也就是说：
- **全局**：Breakable CUDA Graph（无编译）
- **局部**：MLA indexer 的小 kernel 用 `@torch.compile` 融合

### 5.2 DeepSeek V4：未使用局部 compile

根据 Issue #51522：

> `DeepseekV4ForCausalLM` lacks `@support_torch_compile`, causing vLLM to auto-enable breakable CUDA graphs automatically and run decode as **unfused eager kernels** without `torch.compile`/Inductor fusion.

DeepSeek V4 **完全没有使用局部 compile**，所有 kernel 都是 eager 执行（被 CUDA Graph 录制）。

### 5.3 其他模型：未明确确认

对于 Kimi、Qwen、MiniMax 等其他默认启用 Breakable 的模型，**当前没有明确证据表明它们使用了局部 compile**。

根据 RFC #42770 的方向，这些模型主要依赖：
- **手工 fused kernel**（如 fused_rmsnorm_quant、fused_silu_mul_fp8）
- **厂商专用 kernel**（如 FlashAttention、CUTLASS、DeepGEMM）
- **Breakable CUDA Graph** 消除 launch overhead

而不是局部 `torch.compile`。

### 5.4 局部 compile 的风险

GLM5Next 的 `_fused_indexer_k_norm` 因 Inductor autotuning 导致 TP rank 间不确定性（Issue #58636）：

> "Inductor autotunes it into a persistent reduction with candidate configs (XBLOCK 1, 8, 32), and each TP rank benchmarks independently — so ranks can pick different configs, producing non-bit-identical keys."

**建议**：局部 compile 需要谨慎使用，避免 autotuning 导致的不确定性。

---

## 6. 性能表现与官方数据

### 6.1 官方原型测试（PR #42304）

| 硬件 | 模型 | Breakable | 传统编译 | 差异 |
|------|------|-----------|----------|------|
| B300 | DeepSeek-V2-Lite | 52.54 req/s | 51.33 req/s | **+2.4%** |
| GB200 | Qwen3-30B | 71.04 req/s | 70.46 req/s | **+0.8%** |
| GB200 | Qwen3-235B FP8 TP4 | 30.29 req/s | 28.17 req/s | **+7.5%** |

**在线测试（GB200, Qwen3-235B）**：
- **TTFT**：368.81 ms vs 424.88 ms（**快 13%**）
- **TPOT**：13.70 ms vs 13.84 ms（**快 1%**）

**作者 caveat**：
> "not fair comparison, because of custom compile pass"
> "offline test results are not stable"

### 6.2 用户实测（Issue #54677：H800, DeepSeek-V4-Flash）

**用户最初报告 v0.28.0 比 v0.26.0 慢 6-20 倍**，但后来发现是自己错误设置了 `VLLM_USE_BREAKABLE_CUDAGRAPH=0`：

| 指标 | v0.26.0 | v0.28.0（Breakable 启用） |
|------|---------|---------------------------|
| Single TTFT | 49 ms | **22 ms**（快 2.2 倍） |
| Conc-8 TTFT p50 | 58 ms | **32 ms**（快 1.8 倍） |
| Conc-32 TTFT p50 | 68 ms | **41 ms**（快 1.7 倍） |
| Conc-32 decode | 59.2 tok/s | **79.0 tok/s**（**+35%**） |

**结论**：Breakable 启用后，v0.28.0 实际上**更快**。

### 6.3 用户实测（Issue #49370：B300, DeepSeek-V4-Flash）

**相反的结果**：

| 配置 | 吞吐（batch 200） |
|------|-------------------|
| Breakable 启用（默认） | 773 tok/s |
| Breakable 禁用 | **1216 tok/s**（**快 1.57 倍**） |

**但用户后来澄清**：
> "92.5% of outputs are identical" to baseline, disagreements are benign sampling variations

**没有官方结论**，只有 maintainer 问如何复现。

### 6.4 性能结论：取决于场景

#### Breakable 更快的场景

- **DeepSeek-V4-Flash on H800**：TTFT 快 1.7-2.2 倍，decode 快 35%
- **Qwen3-235B on GB200**：吞吐高 7.5%，TTFT 快 13%
- **启动时间**：避免几十秒到几分钟的编译

#### Breakable 更慢的场景

- **DeepSeek-V4-Flash on B300**：吞吐低 1.57 倍（但正确性未确认）
- **ROCm 平台**：部分模型性能回退，所以不默认启用
- **依赖 Inductor 融合的模型**：失去自动融合收益

### 6.5 为什么结果不一致？

#### 硬件差异

- **H800 (SM90)**：Breakable 更快
- **B300 (SM100)**：Breakable 可能更慢
- **GB200 (SM100)**：Breakable 更快

#### 模型差异

- **DeepSeek-V4**：依赖手工 kernel（DeepGEMM/TileLang），Breakable 适配好
- **Qwen3**：依赖 Inductor 融合较少，Breakable 收益小
- **GLM5Next**：MLA indexer 需要局部 compile，Breakable + compile 混合

#### 配置差异

- **Batch size**：小 batch 时 Breakable 收益大（launch overhead 占比高）
- **TP 配置**：TP=4 时通信 overlap 更重要
- **量化格式**：FP8/NVFP4 模型更依赖手工 kernel

---

## 7. 手工融合覆盖现状

### 7.1 已完成（4/8 CUDA 融合）

根据 RFC #43224，目前只有 **4 个 CUDA 融合**完成手工移植：

- ✅ **allreduce + rms_norm[+quant]** (#43499)
- ✅ **rms_norm[+add] + quant** (#43500)
- ✅ **silu_mul + quant** (#43501)
- ✅ **minimax_qk_allreduce + norm** (PR #43410)

### 7.2 未完成（4/8 CUDA 融合）

- ❌ **attn + output_quant** (#43502)
- ❌ **mla_attn + output_quant** (#43498)
- ❌ **q_norm + k_norm + rope** (#43497)
- ❌ **rope + kv_cache_write** (#43503)
- ❌ **mla_rope + kv_cache_concat** (#43504)

### 7.3 ROCm 融合（全部未完成）

- ❌ allreduce + rms_norm[+add]
- ❌ rms_norm[+add] + fp8 quant
- ❌ silu_mul + fp8 quant
- ❌ add + rms_norm + router_pad
- ❌ mla_dual_rms_norm

### 7.4 模型覆盖情况

#### 已覆盖的模型

- **DeepSeek V4 (NVIDIA)**：作为参考实现，但仍有未完成的融合
- **Llama**：activation+quant 融合已移植
- **GLM4 / Qwen3 / Gemma**：q_norm+k_norm+rope 融合路径

#### 未覆盖的模型

RFC #42770 明确列出需要移植的模型：

> "Port more models (e.g., **Kimi, GLM, Qwen, Minimax, Nemotron**, etc.) to manual fusion"

这意味着这些模型**尚未完成手工融合**。

### 7.5 DeepSeek V4 的实际问题

Issue #51522 明确说：

> "decode runs as **unfused eager kernels** wrapped in a breakable CUDA graph"

> "on higher-bandwidth GPUs the **fusion win could matter**"

这意味着 DeepSeek V4 **并非所有 kernel 都已手工融合**，仍有优化空间。

---

## 8. 自动优化是否仍需要

### 8.1 官方承认手工融合不够的场景

#### ProExpertProg 的批评

在 RFC #42770 中，ProExpertProg 明确指出：

> "manual fusions **will not scale across quantization schemes and hardware platforms**"

> "there is **no plan for SP+AsyncTP**, a very intrusive transformation in eager mode"

#### BadrBasowid 的警告

> "with multiple providers for fused ops, manual selection **would likely require some kind of wrapper to automatically autotune the selection**"

这意味着即使有多个手工 fused kernel，仍需要**自动选择机制**。

### 8.2 哪些场景仍需要自动优化？

#### Sequence Parallelism (SP)

RFC #43224 承认：

> "originally 'opt-in' and described as 'a special case of all-reduce + rms_norm'"

虽然后来改为"eager forward pass 的属性"，但**通信与计算的 overlap 仍需自动调度**。

#### Async-TP

RFC #43224 明确说：

> "**Not sure if this is possible to port to manual fusion**"

虽然后来声称"portable"，但**自动 fallback 机制**仍是必需的。

#### 多硬件平台适配

手工 fused kernel 需要为每个平台单独实现：
- NVIDIA (CUDA)
- AMD (ROCm)
- Intel (XPU)

**自动选择最优 kernel** 的机制仍需要。

#### 动态 shape 和量化格式

不同 batch size、不同量化格式（FP8/NVFP4/INT8）需要不同的 fused kernel，**自动选择**仍需要。

### 8.3 结论：尚未充分覆盖

| 问题 | 答案 |
|------|------|
| **手工融合已充分覆盖了吗？** | ❌ **没有** |
| **CUDA 融合完成度** | 4/8（50%） |
| **ROCm 融合完成度** | 0/5（0%） |
| **模型覆盖度** | 仅 DeepSeek V4、Llama 等少数模型 |
| **是否需要自动优化？** | ✅ **是的**，SP、AsyncTP、多平台选择仍需要 |

---

## 9. vllm-ascend 适配情况

### 9.1 Breakable ACLGraph vs Breakable CUDA Graph

#### 9.1.1 实现差异

| 特性 | CUDA (upstream) | Ascend (vllm-ascend) |
|------|-----------------|----------------------|
| **实现文件** | `breakable_cudagraph.py` | `breakable_aclgraph.py` |
| **Graph 管理** | `CUDAGraphWrapper` | MRV2 graph managers (`aclgraph_utils.py`) |
| **额外功能** | 基础 segmentation/caching/replay | + FULL-capture flags + workspace handling + replay synchronization for NPU attention |
| **集成方式** | 直接替换 `CUDAGraphWrapper` | 连接到 MRV2 graph managers (MTP + autoregressive draft) |

#### 9.1.2 从代码确认的模型覆盖

需要区分“E2E 测试已验证”“代码中存在专属断点”和“RFC 提到但缺少直接代码证据”，不能把它们都写成默认支持。

**A. 有 E2E 测试直接验证的模型**

| 模型 | 代码证据 |
|------|----------|
| **Qwen3-0.6B（Qwen3 Dense）** | `tests/e2e/pull_request/one_card/model_runner_v2/test_qwen3_0_6B_basic.py` 的 `static_kernel_full_and_piecewise` 用例设置 `VLLM_USE_BREAKABLE_CUDAGRAPH=1`，并验证生成结果 |
| **DeepSeek-V2-Lite-W8A8** | `tests/e2e/pull_request/four_card/test_graph_mode.py` 定义并实际参数化执行 `CASE_DS_BREAKABLE_ACLGRAPH`，使用 `FULL_AND_PIECEWISE` 和 `VLLM_USE_BREAKABLE_CUDAGRAPH=1` |

**B. 当前 main 中有明确专属 Breakable 断点的模型路径**

| 模型/路径 | 断点实现 | 能确认的范围 |
|-----------|----------|--------------|
| **DeepSeek V4** | `models/deepseek_v4/model.py` 使用 `AscendDeepseekSparseAttention`；`ops/dsa.py:dsa_forward` 带 `@eager_break_during_capture` | DSA attention 路径已适配 |
| **DeepSeek V4.1** | `models/deepseek_v41/model.py` 调用 `dsa_v41_forward` / `dsa_v41_write_kv`；两者在 `attention/dsa_v41.py` 中标记为 eager break | V4.1 attention 和 KV 写入路径已适配；Engram 仍有 `TODO: Support breakable PIECEWISE`，不能认为所有配置均可用 |
| **GLM5Next** | `models/glm5next/kda.py:glm5next_kda_forward_with_output` 带 eager-break 标记 | KDA 路径已适配；另有供 unsplit FX graph 使用的无断点版本 |
| **Kimi K3** | `ops/kimi_kda.py` 的 KDA `_forward` 带 eager-break 标记；`ops/kimi_mla.py` 复用带断点的 Ascend MLA 路径 | KDA 和 MLA 两条关键路径存在适配 |
| **Step5** | `models/step5/model.py:step5_sparse_attention_forward` 带 eager-break 标记 | Step5 sparse attention 路径已适配 |

此外，`ops/mla.py:mla_forward` 是通用 Ascend MLA Breakable 断点，`utils.py` 将上游 `MultiHeadLatentAttentionWrapper` 替换为 `AscendMultiHeadLatentAttention`。DeepSeek-V2-Lite 的 E2E 测试就是这一通用路径得到验证的直接证据。

**C. 暂不能仅凭当前 main 归入“明确可用”的模型**

RFC #21118 还提到 **Qwen4Exp QSA/PLE** 和 **MiniMax M3**，但当前 main 的这两个模型目录中未找到专属 `eager_break_during_capture` 断点，也未找到与上述 Qwen3/DeepSeek-V2-Lite 等价的 Breakable E2E 用例。因此本文不把它们列入代码已确认清单；这也不等于断言它们不可用，只是需要补充测试或调用链证据。

**默认状态**：Ascend 在 `vllm_ascend/platform.py` 中执行：

```python
os.environ.setdefault("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")
```

所以以上能力均为 **opt-in**，不是 Ascend 默认启用。代码具备断点也不代表所有硬件、torch_npu 版本和模型特性组合都已验证可用。

### 9.2 关键问题：torch_npu 限制

#### 9.2.1 严重 Bug（Issue #182）

**错误信息**：
```
RuntimeError: Cannot register the state during capturing stage
ERR00007 PTA feature not supported
```

**原因**：
- `VLLM_USE_BREAKABLE_CUDAGRAPH=1` 时，vllm-ascend 将长 graph 分成 subgraphs
- 但 **torch_npu 不支持在 capture 阶段注册 state**
- 导致 engine 启动崩溃

**影响范围**：
- Ascend 950DT
- torch_npu 2.10.0.post7
- CANN 9.2.1
- vLLM 0.30.0 / vllm-ascend v0.30.0-a5
- **任何模型 + vllm-ascend v0.30.0-a5 镜像**

**Workaround**：
```bash
VLLM_USE_BREAKABLE_CUDAGRAPH=0  # 禁用 Breakable
```

**这是 Ascend 特有的问题**，CUDA 上没有这个限制。

#### 9.2.2 其他已知问题

**Issue #20051**：
- MC2 MoE operator vector core timeout (507034)
- A2 dual-HCCS-ring single-node EP16 during cudagraph capture
- **Workaround**：`VLLM_USE_BREAKABLE_CUDAGRAPH=0`

**Issue #19298**：
- Deterministic MTE error (errcode 95) at cudagraph capture size 32
- GLM-5.3-Flash on Ascend 950PR

**Issue #4426**：
- vLLM server fails with `"cudagraph_mode": "FULL_DECODE_ONLY"` on 910B2 chips

### 9.3 torch.compile / Inductor 在 Ascend 的现状

#### 9.3.1 Inductor 支持受限（Issue #8010, #2386）

**核心问题**：
> torch_npu **不支持 Inductor**，因为 **Triton 支持有限**

**影响**：
- 无法使用 Inductor 的 codegen
- 无法使用 Triton 的自动调优和融合
- 只能使用 FX graph（AOTAutograd 输出）

**RFC #8010 提议**：
- 适配 Inductor 编译模型为 Python graphs
- 添加 `use_triton` 开关（Triton 不可用时禁用）
- 添加 `use_inductor` 开关（fallback 到 FX-based 编译）

**状态**：RFC 仍在讨论中，未完成。

#### 9.3.2 替代方案：Inductor Pattern Matcher（Issue #4239）

**方法**：
- 使用 `torch.fx.graph` + Graph Rewriter API
- 自定义 `GraphFusionPassManager` 替换 `PostGradPassManager`
- 用 Inductor Pattern Match API 识别 subgraphs 并替换为 fused NPU kernels

**示例**：
```python
# 识别 pattern
npu_add_rms_norm + npu_quantize
    ↓ 替换为
npu_add_rms_norm_quant  # fused NPU kernel
```

**状态**：✅ **已完成**（2025 年 12 月合并，PR #4168）

### 9.4 手工融合在 Ascend 的覆盖情况

#### 9.4.1 RFC #21081：移除 model-level torch.compile

**核心动机**：
> "Upstream vLLM is abandoning model-level torch.compile to cut startup overhead and simplify optimization"

> "maintaining compiler-compatible adaptations for new upstream models has become burdensome"

**当前状态**：
- ✅ **可以解耦** static-kernel preparation 和 SuperKernel optimization
- ✅ **直接调用 fused kernels** 可以保留性能，不需要编译
- ❌ **通用编译器 passes 的价值** 已被维护成本抵消

**替换方案**：

| 融合类型 | 实现方式 |
|---------|---------|
| **Norm+Quant** | shared producer helper（upstream pre-quantized input contract） |
| **QK Norm+RoPE** | shared calls（覆盖 bias 和 VNorm variants） |
| **GEMM+ReduceScatter** | shared projection（owning its collective） |
| **MoE output combination** | shared scaling/addition helpers |

**Breakable ACLGraph**：
- 替代 compiled graphs 的 graph execution 机制
- 扩展覆盖模型：DeepSeek V4 Flash, GLM 5.2, GLM 5.3 Flash, Kimi K3, Qwen4Exp/Qwen3.8-Flash-Next, DeepSeek V4.1 Flash

**Static kernels 和 SuperKernel**：
- 保留但解耦
- Static-kernel preparation 集成到 warmup（cache reuse）
- SuperKernel optimization 在 FULL capture 和每个 Breakable segment 后运行

#### 9.4.2 RFC #21115：迁移 compiler fusions 到 explicit model calls

**覆盖的融合**：
- **AddRMSNormQuantFusionPass**：Add+RMSNorm with static/dynamic INT8/MX quantization
- **QKNormRopeFusionPass**：QKV splitting, Q/K normalization and rotary embedding
- **MatmulReduceScatterFusionPass**：Unquantized projection and ReduceScatter
- **MulsAddFusionPass**：Scalar multiplication followed by addition

**状态**：RFC 开放中，反馈期两周（2026 年 11 月 5 日起）

### 9.5 新模型使用 torch.compile 的情况

#### 9.5.1 仍在使用 torch.compile 的模型

根据 RFC #21081 和相关 Issue，以下模型**仍在使用 torch.compile**，但**正在移除**：

| 模型 | 使用场景 | 状态 | 代码路径 |
|------|---------|------|----------|
| **DeepSeek V4.1** | DSpark graph execution, shared-expert overlap | 仍在使用，正在移除 | `vllm_ascend/models/deepseek_v41/` |
| **GLM 系列** | 未明确具体场景 | 仍在使用，正在移除 | `vllm_ascend/models/glm5next/` |
| **Kimi K3** | DSpark graph execution, sequence parallelism | 仍在使用，正在移除 | `vllm_ascend/models/kimi_k3/` |
| **Step3.5 Flash MTP** | flashComm2 | 仍在使用，但有 bug | `vllm_ascend/models/step5/` |
| **Qwen3.8-27B-w8a8** | DSpark on dense DP | 仍在使用，但有 cache 问题 | `vllm_ascend/models/qwen3_dspark.py` |

**注意**：这里不是完整的 vllm-ascend 模型支持矩阵，仅列出与本次 compile 路径调研直接相关的模型。完整支持矩阵应以官方 `supported_models.md` 为准。

#### 9.5.2 如何从代码判断是否使用 Breakable

**结论：不能从 `vllm_ascend/models/<model>/` 的目录名判断。** 模型目录只说明模型实现位置，不编码运行路径；同一个模型可以同时具备 torch.compile 能力和 Breakable 断点，最终由配置和 GraphManager 在运行时选择。

应按下面三层检查：

**第一层：看模型代码中的能力标记，而不是目录名**

| 代码标记 | 能说明什么 | 不能说明什么 |
|----------|------------|--------------|
| `@support_torch_compile` | 模型类具备 full-graph compile 适配能力 | 不代表本次运行一定走 torch.compile，也不排除启用 Breakable |
| `@eager_break_during_capture` | 该函数是 Breakable capture 的 eager 断点 | 不代表整个模型只能走 Breakable；FULL 模式下可直接捕获 |

例如：

- `vllm_ascend/models/deepseek_v4/model.py` 中 `DeepseekV4Model` 仍带 `@support_torch_compile`，说明它**支持编译**，不能据此断定当前使用编译路径。
- `vllm_ascend/models/glm5next/kda.py` 中 `glm5next_kda_forward_with_output` 带 `@eager_break_during_capture`，说明 KDA 路径存在**显式 Breakable 断点**。
- 模型自身没有 `@eager_break_during_capture` 也不能排除 Breakable：它可能复用上游已标记的通用 `unified_attention_with_output`。

**第二层：看共享执行路径是否选择 Breakable wrapper**

Ascend 的 Breakable 实现不在各模型目录中，而在共享代码中：

```text
vllm_ascend/compilation/breakable_aclgraph.py
    └─ BreakableACLGraphWrapper

vllm_ascend/worker/v2/aclgraph_utils.py
    └─ init_breakable_cg_runner()
       创建 BreakableACLGraphWrapper
```

底层仍复用上游 `BreakableCUDAGraphWrapper` 的按 `BatchDescriptor` capture/replay 逻辑；`ModelCudaGraphManager` 在启用 Breakable 且存在 Piecewise Graph 时选择该 wrapper。因此模型目录下没有 `breakable` 字样是正常的。

**第三层：看最终运行配置，才能确定本次是否使用**

关键条件是：

```text
compilation_config.use_breakable_cudagraph == True
且
cudagraph_mode 包含 PIECEWISE
```

常见配置/日志证据：

```bash
VLLM_USE_BREAKABLE_CUDAGRAPH=1
```

```text
Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1
Breakable CUDA graph enabled
```

在 upstream 当前实现中，启用 Breakable 还会把 `compilation_config.mode` 设为 `NONE`；所以要同时看 `cudagraph_mode`，不能把 `CompilationMode.NONE` 误解为完全 eager。

**实用判断顺序**：

```text
1. 运行配置是否启用 Breakable？
   ├─ 否 → 本次不是 Breakable Piecewise
   └─ 是
      2. 是否请求 PIECEWISE？
         ├─ 否 → 可能是 FULL 或 eager
         └─ 是
            3. GraphManager 是否创建 BreakableACLGraphWrapper？
               └─ 是 → 本次走 Breakable
```

所以，**模型路径用于定位“断点在哪里”，共享 GraphManager 和运行配置才决定“是否走 Breakable”**。

#### 9.5.3 不使用 torch.compile 的替代方案

**Ascend 平台有多种替代方案来移除 torch.compile 依赖**：

1. **手工融合**（RFC #21081）：
   - Norm+Quant、QK Norm+RoPE、GEMM+ReduceScatter、MoE output combination
   - 直接调用 fused kernels，不需要编译

2. **Inductor Pattern Matcher**（Issue #4239，已完成）：
   - 使用 `torch.fx.graph` + Graph Rewriter API
   - 自动识别 subgraphs 并替换为 fused NPU kernels
   - 示例：`npu_add_rms_norm + npu_quantize` → `npu_add_rms_norm_quant`

3. **Static kernels 和 SuperKernel**：
   - 保留但解耦，不需要 model-level torch.compile
   - Static-kernel preparation 集成到 warmup
   - SuperKernel optimization 在 FULL capture 和每个 Breakable segment 后运行

**注意**：这些方案都是 **compile 优化替代方案**，不是 graph execution 方案。Ascend 的 graph execution 使用 ACLGraph（默认）或 Breakable ACLGraph（可选），与 compile 优化是两个不同的层面。

#### 9.5.4 torch.compile 的具体问题

**Step3.5 Flash MTP（Issue #9864）**：
> "torch.compile bakes in dynamic token count"
- MTP draft model 使用 torch.compile 时，动态 token count 被固化为静态 shape
- 导致运行时错误

**DSpark on dense DP（Issue #23952）**：
> "DSpark on dense DP (TP2-DP2) shares one torch.compile cache dir and fails on second start"
- 两个 DP 进程共享同一个 torch.compile cache 目录
- 第二次启动时失败

**DeepSeek V4.1 MTP（Issue #21942）**：
> "compile-mode failures caused by full-capacity tensor slicing"
- MTP hidden-state copies 导致 compile-mode 失败

### 9.6 局部 compile 在 Ascend 的使用情况

**没有发现明确的局部 compile 使用**，与 CUDA 的 GLM5Next 不同。

**原因可能是**：
1. **Inductor 支持受限**：torch_npu 不支持 Triton，Inductor 无法正常工作
2. **替代方案**：使用 Inductor Pattern Matcher（Issue #4239）自动融合
3. **手工融合**：RFC #21081 列出的 4 类融合直接调用 fused kernels

### 9.7 与 CUDA 的对比总结

| 特性 | CUDA (upstream) | Ascend (vllm-ascend) |
|------|-----------------|----------------------|
| **Breakable 默认启用** | ✅ 39 模型全部启用 | ⚠️ 部分模型支持，但不是默认启用 |
| **严重 Bug** | ❌ 无 | ✅ 特定硬件/版本下有（torch_npu） |
| **torch_npu 限制** | ❌ 不涉及 | ✅ capture 阶段不能注册 state |
| **torch.compile 支持** | ✅ 完整 | ⚠️ 部分模型使用，正在移除 |
| **Inductor 支持** | ✅ 完整 | ❌ 受限（Triton 不支持） |
| **局部 compile** | ✅ GLM5Next 使用 | ❌ 未发现 |
| **替代方案** | 手工融合 + 局部 compile | 手工融合 + Inductor Pattern Matcher |
| **手工融合覆盖** | 4/8 CUDA 融合（50%） | 未明确，RFC #21081 列出 4 类 |
| **SuperKernel** | ❌ 不涉及 | ✅ 保留，与 Breakable 集成 |
| **性能数据** | 有（H800 快 35%，B300 慢 1.57 倍） | 缺失 |

---

## 10. 设计哲学与未来方向

### 9.1 从"编译器驱动"到"显式优化"

Breakable 的设计哲学是：

> **"不要试图用编译器自动优化模型，而是让模型作者显式写出高性能代码，然后用 CUDA Graph 消除 launch overhead。"**

这是从 **"编译器驱动的优化"** 到 **"显式手工优化 + 运行时录制"** 的转变。

### 9.2 未来方向

RFC #42770 明确列出未来工作：

1. **完成手工融合移植**：Port more models (Kimi, GLM, Qwen, Minimax, Nemotron)
2. **解决 SP/AsyncTP 手工化**：Shared boundary helpers for sequence-parallel residual streams
3. **硬件分离**：DeepSeek V4 NVIDIA/AMD 分别实现
4. **模型接口**：定义明确的 ModelConfig 和 Model 接口
5. **局部 compile**：保留 `torch.compile` 用于小区域优化

### 9.3 不是"完全替代自动优化"

官方**没有**声称手工融合已充分覆盖，而是明确说：

> "Port more models to manual fusion"（还在移植中）

> "Not sure if this is possible to port to manual fusion"（某些场景不确定能否手工化）

> "would likely require some kind of wrapper to automatically autotune"（仍需要自动选择）

**Breakable 的设计目标不是"完全替代自动优化"，而是"降低对全图编译的依赖"**。

---

## 11. 总结与建议

### 11.1 核心结论

1. **Breakable 是运行时录制器，不是编译器**
   - 没有计算图优化（融合、DCE、常量折叠）
   - 没有 vLLM 自定义 pass
   - 只有 CUDA Graph 录制和 replay

2. **默认启用，但只针对特定模型**
   - 39 个模型架构默认启用（CUDA）
   - ROCm 平台部分模型不默认启用
   - Ascend 平台部分模型支持，但有 torch_npu bug
   - 其他模型仍使用传统 torch.compile 路径

3. **局部 compile 是可选的**
   - GLM5Next 使用局部 compile（MLA indexer，CUDA）
   - DeepSeek V4 完全不使用局部 compile（CUDA）
   - Ascend 未发现局部 compile 使用
   - 其他模型未明确确认

4. **性能取决于场景**
   - H800 上快 35%，B300 上可能慢 1.57 倍（CUDA）
   - Ascend 性能数据缺失
   - 没有统一的性能对比表
   - 设计目标是"性能持平"，不是"性能更好"

5. **手工融合尚未充分覆盖**
   - CUDA 融合完成度 4/8（50%）
   - ROCm 融合完成度 0/5（0%）
   - Ascend 融合覆盖未明确，RFC #21081 列出 4 类
   - 模型覆盖度仅 DeepSeek V4、Llama 等少数模型
   - SP、AsyncTP、多平台选择仍需要自动优化

6. **vllm-ascend 正在移除 torch.compile**
   - RFC #21081 明确方向
   - 部分模型仍在使用（DeepSeek V4.1、GLM、Kimi K3）
   - 替代方案已就绪：手工融合、XliteGraph、Inductor Pattern Matcher
   - torch.compile 有已知 bug（MTP、DSpark、cache）

### 11.2 对 TorchNPU 的启示

#### 11.2.1 是否采用 Breakable？

**建议**：
- **谨慎采用**：torch_npu 有严重 bug（Issue #182），Breakable 可能无法启动
- **优先解决 torch_npu 限制**：需要先支持 capture 阶段注册 state
- **考虑替代方案**：Inductor Pattern Matcher（Issue #4239）已完成，可以作为替代
- **新模型**：可以考虑 Breakable，降低适配成本
- **已有模型**：继续使用传统 torch.compile 路径，除非有明确的手工 fused kernel
- **性能敏感场景**：实测对比，不要盲目启用 Breakable

#### 11.2.2 手工融合策略

**建议**：
- **关键路径**：手工 fused kernel（如 fused_rmsnorm_quant）
- **小区域**：局部 torch.compile（如 GLM5Next 的 MLA indexer，CUDA）
- **Ascend 替代**：Inductor Pattern Matcher 自动融合
- **多平台**：需要自动选择机制，不能完全依赖手工
- **参考 RFC #21081**：Norm+Quant、QK Norm+RoPE、GEMM+ReduceScatter、MoE output combination

#### 11.2.3 性能评估

**建议**：
- **不要假设 Breakable 一定更快**：实测对比
- **关注启动时间**：Breakable 的主要收益是启动快，但 Ascend 上可能无法实现
- **关注正确性**：Breakable 的正确性风险（静态地址、控制流冻结）
- **关注 torch_npu bug**：Issue #182 导致 Breakable 无法启动

### 11.3 最终建议

对于 TorchNPU Inductor：

1. **不要完全放弃自动优化**：手工融合尚未充分覆盖，自动优化仍需要
2. **考虑混合策略**：Breakable + 局部 compile + 手工 fused kernel（CUDA）/ Inductor Pattern Matcher（Ascend）
3. **关注多平台适配**：NPU 需要自己的 fused kernel 实现
4. **解决 torch_npu 限制**：优先解决 capture 阶段注册 state 的问题
5. **实测性能**：不要盲目跟随 vLLM 的默认配置，实测对比
6. **参考 Ascend 经验**：RFC #21081 的 4 类手工融合、Inductor Pattern Matcher 替代方案

---

## 参考资料

### 官方文档
- [Breakable CUDA Graph 实现](https://github.com/vllm-project/vllm/blob/main/vllm/compilation/breakable_cudagraph.py)
- [官方 API 文档](https://docs.vllm.ai/en/latest/api/vllm/compilation/breakable_cudagraph/)
- [Model Runner 集成](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/cudagraph_utils.py)
- [配置及自动启用逻辑](https://github.com/vllm-project/vllm/blob/main/vllm/config/vllm.py)

### RFC 和 Issue（CUDA）
- [RFC #42770：Changes in vLLM Model Development](https://github.com/vllm-project/vllm/issues/42770)
- [RFC #43224：Porting compiler fusions to manual fusion](https://github.com/vllm-project/vllm/issues/43224)
- [PR #42304：原型实现](https://github.com/vllm-project/vllm/pull/42304)
- [Issue #51522：DeepSeek V4 unfused decode](https://github.com/vllm-project/vllm/issues/51522)
- [Issue #58636：GLM5Next 局部 compile 导致的 TP 不确定性](https://github.com/vllm-project/vllm/issues/58636)
- [Issue #54677：H800 实测快 35%](https://github.com/vllm-project/vllm/issues/54677)
- [Issue #49370：B300 实测慢 1.57 倍](https://github.com/vllm-project/vllm/issues/49370)

### RFC 和 Issue（Ascend）
- [RFC #21118：Expand Breakable ACLGraph coverage on Ascend](https://github.com/vllm-project/vllm-ascend/issues/21118)
- [RFC #21081：Remove model-level torch.compile dependency in vLLM Ascend](https://github.com/vllm-project/vllm-ascend/issues/21081)
- [RFC #21115：Migrate compiler fusions to explicit model calls on Ascend](https://github.com/vllm-project/vllm-ascend/issues/21115)
- [Issue #182：torch_npu bug blocking Breakable](https://github.com/Ascend/pytorch/issues/182)
- [RFC #8010：Support for Inductor](https://github.com/vllm-project/vllm-ascend/issues/8010)
- [RFC #4239：Ops fusion using Inductor Pattern Matcher](https://github.com/vllm-project/vllm-ascend/issues/4239)
- [Issue #2386：torch_npu not implementing Inductor](https://github.com/vllm-project/vllm-ascend/issues/2386)
- [Issue #9864：Step3.5 Flash MTP torch.compile bug](https://github.com/vllm-project/vllm-ascend/issues/9864)
- [Issue #23952：DSpark torch.compile cache issue](https://github.com/vllm-project/vllm-ascend/issues/23952)

### 模型实现
- [GLM5Next 局部 compile 实现](https://github.com/vllm-project/vllm/blob/main/vllm/models/glm5next/common/attention.py)
- [Attention 中的 eager break 标记](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/attention/attention.py)
- [Graph Mode Guide：XliteGraph](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/graph_mode.md)

---

**文档版本**：v2.0  
**最后更新**：2026 年 12 月  
**维护者**：TorchNPU Inductor 团队
