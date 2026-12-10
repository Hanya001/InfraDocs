# 第 1 章 为何推理服务需要 torch.compile：launch-bound 的 decode

大模型推理里最难加速、也最值得加速的阶段，是每步计算量最小的阶段。生成回答时，模型一个 token 一个 token 地输出，每输出一个 token，都要把几十层网络完整执行一遍。这一步花在矩阵乘法上的时间很少：几百个请求合在一起，单层的输入也只有几百行向量，GPU 把权重读取一遍就完成了计算。但是服务的延迟和吞吐都受限于这一步。原因在于 GPU 在这一步的大部分时间里不是在计算，而是在等待 CPU：CPU 用 Python 一个算子一个算子地解释、分发和启动，GPU 每执行完一个 kernel（GPU 上一次执行的最小单位），就要等 CPU 发出下一条命令。把 CPU 从每一步的执行路径上去掉，是后面各章所有机制共同服务的目标；为此付出的代价是一次性的编译，这笔代价可以放在服务的启动阶段。

本章在整条推理服务链上的位置如下。推理服务每个 step 循环一次，每次做四件事：V1 调度器把本步要处理的请求组成一个 batch，合计 `num_tokens` 行；模型对这份输入做一次 forward；采样并输出 token；KV cache（键值缓存）的读写贯穿整个 step。其中模型 forward 有两种执行方式。eager 模式由 Python 逐个算子调度，launch 开销（启动 kernel 的开销）占满 CPU（host）；`torch.compile` 消除 host 上的开销，代价是启动时间和缓存，后面各章讲的机制都是用这两项代价来换取 host 开销的消除。本章只分析 eager 模式下模型 forward 这一步的成本是怎样构成的。本章的输入是调度器交给执行器的调度结果，要得到的结论是这段时间由什么决定。

## prefill、decode 与 kernel 的启动开销

本章的论证用到五个概念。

推理分为 prefill（预填充）和 decode（解码）两个阶段。prefill 一次读入整个 prompt，做一次大规模并行的前向计算；decode 每一步为每个正在生成的请求只计算一个新 token。vLLM 的调度器把两类请求放进同一个 batch 连续执行，这种做法叫连续批处理（continuous batching），详见[第 2 章](02-vLLM-V1引擎最小背景.md)。

eager 模式下，Python 里每写一个 `torch` 算子，框架都要经过算子分发（dispatch）选出实现，再由驱动程序把相应的 kernel 启动（launch）起来。分发和启动都发生在 CPU 上，每一次都是不可忽略的微小开销。

一个 kernel 的耗时如果取决于搬运多少数据，而不是做了多少次乘加，它就是访存受限（memory-bound）的；反之是计算受限（compute-bound）的。小 batch 下的 GEMM、归一化、激活都属于访存受限的 kernel：GPU 的算力远没有用满，时间花在读写显存上。

CUDA Graph 分为捕获（capture）和重放（replay）两步。捕获是把一整段 GPU 工作录成一张静态图；之后每一步只需一次调用，就把整段工作原样重放。录制期间地址被固定下来，重放期间 CPU 不再逐个启动 kernel。这是消除 launch 开销的原生手段，详见[第 12 章](12-CUDA-Graph与运行时分派.md)。

融合（fusion）是 Inductor 的优化：它把相邻的逐元素算子和规约算子合并成一个 kernel，既减少 kernel 的数量，也减少中间结果在显存中的往返。本章只关心它对每步启动次数的削减，融合的细节详见[第 10 章](10-Pass流水线与算子融合.md)。

## decode 阶段受 CPU 和 kernel 启动的限制

本章的核心论断是：decode 是 CPU/launch bound 的阶段，也就是说瓶颈在 CPU 侧的算子分发和 kernel 启动，而不在 GPU 的计算。这个论断可以从 decode 步的输入规模推出来。decode 步的输入极小：在纯 decode 的 batch 里，每个请求恰好一个 token，所以本步的总 token 数 `num_tokens` 就等于请求数，在常见的并发度下是一个两位数或三位数的整数。输入这么小，这一步三百多次 dispatch 对应的 kernel 全部是访存受限的，单个 kernel 往往只需要微秒量级；而 CPU 侧一次 Python 解释、分发加启动的开销，与一个 kernel 的执行时间在同一量级。两侧的耗时同量级，又只能串行排队，于是在两个 kernel 之间 GPU 空转，等待 CPU 发出下一条命令。这种情况下换更强的 GPU 或更高的带宽都没有作用，唯一有效的方向是减少 CPU 侧动作的次数，并降低单个动作的开销。

消除 Python 开销要靠编译，而编译的代价是启动时间。这是全篇因果链的第一环，后面各章的机制都是这条链上的结论：decode 是 CPU/launch bound，所以必须消除 Python 开销；消除 Python 开销要靠编译，编译的代价是启动时间；所以把全部编译放到启动期，并配合缓存；也因此可以丢掉 guard、只做一次 trace、去掉泛函化。后几步能够成立，是因为推理服务的负载是封闭的：输入只有 token id、位置和少量元数据，没有任意的用户 Python 代码，模型结构在服务期间不会改变。“计算图不会变”这个在训练或通用场景里不成立的假设，在推理服务里天然成立。vLLM 用这个不变量换取性能，这就是命题 P2（不变量换性能）的含义。具体做法是一次 trace 之后把 guard 全部丢掉，把编译全部提前到启动期，并在运行期断言不会再发生编译，这就是命题 P1（compile once, run forever：只编译一次，之后一直运行编译产物）。第 14 章把这类取舍展开成完整的命题。

## fusion 减少启动次数，CUDA Graph 把启动合并成一次重放

`torch.compile` 提供了两种互相补充的手段。第一种是 Inductor 的 fusion，它把每层十余个小算子合并成少数几个 kernel，Python 动作数和 kernel 数同时减少。第二种是 CUDA Graph，它把 fusion 之后剩下的 kernel 的逐个启动合并成一次重放，CPU 侧的动作随之消失。两种手段作用的范围不同。fusion 既作用于 CPU 侧（动作变少），也作用于 GPU 侧（访存往返变少）；CUDA Graph 只作用于 CPU 侧，单个 kernel 在 GPU 上的耗时不变。因此两者是叠加的关系，不能互相替代。一方面，即使融合到极致，32 层乘以每层若干个 kernel，仍有成百次启动，只有 CUDA Graph 能把这些启动合并掉；另一方面，如果不做 fusion，被录进图里的大量小 kernel 也会白白消耗 GPU 时间。vLLM 的默认配置 `cudagraph_mode`（CUDA Graph 模式）是 `FULL_AND_PIECEWISE`，即整图（FULL）和分段（PIECEWISE）两种模式都启用，这是 v1 的默认值（`vllm/config/compilation.py:607-638`，`cudagraph_mode`）。两种手段同时使用，就体现在这个默认值上。

为什么不直接接受 eager 模式？vLLM 把这个权衡写进了优化级别的定义里（`vllm/config/vllm.py:104-116`，`OptimizationLevel`）。`O0` 是 "no compilation, no cudagraphs, no other optimization, just starting up immediately"；`O1` 加上 Dynamo 和 Inductor 的编译，以及 PIECEWISE 模式的 CUDA Graph；`O2` 再加上 FULL 模式的 CUDA Graph。默认级别是 `O2`。这说明在 vLLM 看来，用启动时间换取 decode 每一步稳定的低延迟，几乎总是划算的；而启动慢的代价又被第 13 章讲的缓存体系进一步摊薄。

## 一个 decode 步的执行过程

`execute_model`（`vllm/v1/worker/gpu_model_runner.py:4166`）是执行侧的总入口。调度器交给它的是 `SchedulerOutput`，即调度结果，其中的 `total_num_scheduled_tokens` 就是本步的 `num_tokens`，取值的位置在 `gpu_model_runner.py:4202`（调度的细节见第 2 章）。`execute_model` 依次做三件事：更新状态，准备输入，判定本步使用的 CUDA Graph 模式和 padding 桶（`gpu_model_runner.py:4271`，`_determine_batch_execution_and_padding`）。这些步骤产出一次模型 forward 的全部实参，交给 `_model_forward`，在 `set_forward_context` 上下文里调用模型（`gpu_model_runner.py:4432-4456`）。

模型本体返回 hidden states。此后只对每个请求最后一个 token 的位置计算 lm_head 并采样。因此在一个 decode 步的全部延迟里，占比最大的就是这一段由 Python 编排的 forward。下面统计它的开销。

## 一层 Llama decoder 的 launch 次数

以 Llama-7B（32 层）为例，逐行统计 `LlamaDecoderLayer.forward` 里的调用。统计所依据的代码如下：

```python
# vllm/model_executor/models/llama.py:310-327 (v0.27.1)
def forward(self, positions, hidden_states, residual):
    # Self Attention
    if residual is None:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
    else:
        hidden_states, residual = self.input_layernorm(hidden_states, residual)
    hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)

    # Fully Connected
    hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
    hidden_states = self.mlp(hidden_states)
    return hidden_states, residual
```

`self_attn` 和 `mlp` 内部各再展开一层：attention 支路有 5 个调用点（`llama.py:221-231`，`LlamaAttention.forward`），MLP 支路有 3 个（`llama.py:115-119`，`LlamaMLP.forward`）。按源码里的调用点清点，一层的调用如下表所示（这是按源码清点的示意结果，不是 profiler 的实测数据）：

| 序号 | 调用 | 位置 | 类型 |
|---|---|---|---|
| 1 | `input_layernorm`（`fused_add_rms_norm`） | `llama.py:319,321` | 归一化加 residual |
| 2 | `qkv_proj` | `llama.py:226` | GEMM |
| 3 | `split` | `llama.py:227` | view，零拷贝，但仍然是一次 Python 动作 |
| 4 | `rotary_emb` | `llama.py:228` | RoPE |
| 5 | `attn` | `llama.py:229` | attention（后端的 kernel） |
| 6 | `o_proj` | `llama.py:230` | GEMM |
| 7 | `post_attention_layernorm` | `llama.py:325` | 归一化加 residual |
| 8 | `gate_up_proj` | `llama.py:116` | GEMM（gate 和 up 已合并） |
| 9 | `act_fn`（`silu_and_mul`） | `llama.py:117` | 逐元素 |
| 10 | `down_proj` | `llama.py:118` | GEMM |

一层有 10 个 Python 级的调用。使用张量并行时，两个 `RowParallelLinear` 各再加一次 all_reduce；量化模型再加量化算子，一层的调用数很容易超过 10 个。乘以 32 层，再加上 `embed_tokens`、final norm 和 lm_head，每一步约有 320 次以上的 dispatch 和 launch。这些 kernel 无一例外是访存受限的，单个 kernel 只占 GPU 很短的时间，所以 GPU 的时间线被切成细碎的片段，片段之间的空隙全部是在等 CPU：

```text
        一个 decode 步的 launch 流水线(Llama-7B,32 层,示意图)
图例: N=rms_norm Q=qkv_proj R=rope A=attn O=o_proj
      G=gate_up_proj S=silu_and_mul D=down_proj [py]=Python 编排

CPU: [py]N Q R A O N G S D[py] N Q R A O N G S D[py] ...... x 32 层
       \_每 1 个 CPU 动作(dispatch+launch)紧跟 1 个 kernel_/
GPU:    n  q r a o n g s d    n  q r a o n g s d    ...
        ^^ kernel 极短, 算完即闲置, 空隙全在等 CPU 的下一条命令

+fusion:    每 2~3 个相邻算子并成 1 个 kernel, launch 次数近乎减半
+cudagraph: 320+ 次 launch 合并为 1 次 replay, CPU 只剩查表与拷贝
```

在这份统计上，fusion 的作用是把每 2～3 个相邻的算子合并成 1 个 kernel，launch 次数接近减半；CUDA Graph 的作用是把 320 次以上的 launch 合并成 1 次重放，CPU 只剩查表和拷贝。

prefill 阶段的情况不同。大 batch 下的 GEMM 是计算受限的，单个 kernel 占 GPU 数百微秒以上，launch 开销所占的比例自然很小，fusion 的收益也主要来自减少访存，而不是减少 launch。另外，v1 的调度器把长 prompt 切成块（chunked prefill，分块预填充），与 decode 请求放进同一个 batch。两类请求共用同一个模型 forward 和同一套编译产物，所以编译系统必须让一张图同时服务两类负载。默认策略“纯 decode 的 batch 走 FULL 模式，混合的 batch 走 PIECEWISE 模式”就是这样来的（`vllm/config/compilation.py:630-632`）。

## vLLM 为减少 CPU 开销所做的调整

fusion 由 Inductor 完成。vLLM 通过适配器调用 `compile_fx`（详见[第 9 章](09-逐range编译与Inductor对接.md)），得到融合后的 kernel 序列。融合把上表中 residual 加归一化、gate_up 加 silu、RoPE 变换这类相邻的逐元素算子合并进同一个 kernel；在 max_autotune 模式下，GEMM 还能把后继的小算子作为 epilogue 一并纳入。结果是更少的 launch 和更少的显存往返。

vLLM 还反过来为 fusion 重新设计了算子的边界，attention 层里的两段注释可以直接说明这一点：

```python
# vllm/model_executor/layers/attention/attention.py:514-524,533-541 (v0.27.1)
        if self.query_quant is not None:
            # quantizing with a simple torch operation enables
            # torch.compile to fuse this into previous ops
            # which reduces overheads during decoding.
            # Otherwise queries are quantized using custom ops
            # which causes decoding overheads
            ...
            query, _ = self.query_quant(query, self._q_scale)
        ...
        # Reshape the query, key, and value tensors.
        # NOTE(woosuk): We do this outside the custom op to minimize the
        # CPU overheads from the non-CUDA-graph regions.
        query = query.view(-1, self.num_heads, self.head_size)
```

第一段注释说的是 query 的量化：如果用自定义算子（custom op）来实现，它就融合不进前面的算子，decode 会因此多出开销，所以这里有意改用简单的 torch 算子。第二段注释说的是，custom op 之外的区域是 CPU 开销的来源，所以连一次 reshape 都放到 custom op 外面去做。此外，vLLM 还专门实现了 `direct_register_custom_op` 来绕开 `torch.library.custom_op` 的分发逻辑，后者的 docstring 写明它 "can have significant overhead because it needs to consider complicated dispatching logic"（`vllm/utils/torch_utils.py:901-913`）。vLLM 连一次 reshape 带来的 CPU 开销都要消除，这个事实本身就是 decode 受 CPU 限制这一论断在源码层面的证据。

CUDA Graph 的部分由运行时完成。`CUDAGraphWrapper` 在启动期按尺寸桶预先录制静态图。捕获尺寸默认从 1、2、4 起，以 8 为步长排到 256，再以 16 为步长排到上限（详见[第 4 章](04-配置体系与优化级别.md)）。服务期每一步把实际的 `num_tokens` 向上取整到桶的尺寸，把输入拷贝进静态缓冲，然后执行一次重放；Python 编排和逐个 kernel 的 launch 全部消失。除了 FULL 模式之外，vLLM 还有意把整图的捕获放在 FX 图之外进行，源码里的注释对原因的解释是 "reduce some cpu overhead when the runtime batch_size is not cudagraph captured"（`vllm/config/compilation.py:1147-1155`），也就是让没有命中捕获桶的 batch 也走一条开销较小的路径。三条路线的时间分解对比如下（示意性的定性对比）：

| 路线 | CPU 侧 | GPU 侧 | 一步的时延由谁决定 |
|---|---|---|---|
| eager 基线 | Python 逐算子解释；320 次以上的 dispatch；320 次以上的 launch | 间歇执行 | CPU |
| 加 fusion（Inductor 的融合产物） | Python 动作数与 kernel 数同时减少；launch 降至数十次 | kernel 之间的空隙缩小 | CPU（CPU 仍是瓶颈） |
| 加 CUDA Graph（静态录制） | 一步一次查表加重放；Python 与 launch 的开销为零 | 连续执行整段 | GPU |

## 官方博客给出的融合收益

vLLM 官方博客（vllm.ai/blog/2025-08-20-torch-compile）给出过在真实服务中测得的一组数字。这些数字来自博客而不是源码，只作为背景参考：

| 融合项 | 收益 | 配置 |
|---|---|---|
| SiLU+Quant fusion | 最高 +8% | Llama-3.1-405B FP8，8x MI300 |
| Attention+Quant | 最高 +7% | — |
| AllReduce+RMSNorm | 最高 +15% | — |
| AR+RMSNorm+Quant | FP8 最高 +8%，FP4 最高 +10% | — |
| Sequence Parallelism / Async-TP | 最高 +10% | — |

收益最大的几项（AllReduce+RMSNorm、SiLU+Quant）都是“多个小的访存受限算子串在 GEMM 或通信算子后面”的形态，正是前面一层 decoder 的调用表里那些被逐个 launch 的部分。这组数字支持了本章的诊断：decode 步同时受 CPU/launch 开销和碎片化的访存的支配。

## 原生 torch.compile 不能直接用于推理服务的三个原因

前面说明了 decode 的瓶颈在 CPU 侧，fusion 和 CUDA Graph 能够消除这个瓶颈。但不能简单地写成 `torch.compile(model)` 就用于推理服务，因为推理服务的运行方式与 `torch.compile` 的设计前提有三处冲突。这三个问题是全篇要解决的问题，后面的章节逐个处理。

第一，重编译（recompile）不可控制。推理的批大小每一步都在变，`num_tokens` 是一个近似随机的整数序列。在原生路径下，每一个新的形状都可能触发一次 Dynamo 重新 trace 和一次 Inductor 重编译，每次以秒计；而且编译发生在服务期，直接变成用户能感觉到的卡顿。解决办法是只做一次 trace，丢掉 guard，用 `fail_on_recompile` 做断言，并把形状限制在有限的尺寸表和区间之内（详见[第 5 章](05-Dynamo前端与一次捕获.md)、[第 9 章](09-逐range编译与Inductor对接.md)，缓存详见[第 13 章](13-编译缓存与AOT.md)）。

第二，动态形状（dynamic shape）带来性能退化。让 Dynamo 自动处理 dynamic 会使 kernel 带上符号形状，模板失去静态信息，性能明显差于按确切尺寸编译出的产物。解决办法是 `compile_sizes`（精确尺寸表）加 `compile_ranges`（区间表）：常出现的尺寸逐个做全静态编译并开启 max_autotune，其余较少出现的尺寸用一个带符号维的产物覆盖（详见[第 4 章](04-配置体系与优化级别.md)、[第 9 章](09-逐range编译与Inductor对接.md)）。这是命题 P7（shape 是推理编译的核心矛盾）第一次出现：模型里唯一会变的维度只有 `num_tokens`，连它也是由 `@support_torch_compile` 装饰器显式声明的（`vllm/model_executor/models/llama.py:334-343`，`dynamic_arg_dims`，把第 0 维标成符号维 `b`）。

第三，CUDA Graph 与 attention 后端不能共存。attention 由外部的 kernel 实现，它依赖每一步都在变化的 `attn_metadata`（注意力元数据，描述变长序列的信息），还有 CPU 侧的控制流。对整个 forward 做原生的整图捕获，要么失败，要么被迫退化。解决办法有两条。一条是按 attention 切分计算图，把 attention 留在图外，只对可编译的片段做捕获，即 PIECEWISE 模式（详见[第 6 章](06-Piecewise切分.md)）。另一条是在 FX 图之外、以 padding 到捕获桶的方式录制整图，并让 attention 后端满足捕获的约束，即 FULL 模式（详见[第 12 章](12-CUDA-Graph与运行时分派.md)）。前面引用的 `compilation.py:1147-1155` 处的注释对应的就是第二条路线。

再看因果链的中间一环：编译的代价是启动时间。vLLM 对冷启动时间很敏感，从一条注释可以看出。如果把各个 MoE 层的名字字符串硬编码进计算图，各层的编译产物就无法复用，冷启动会变慢，所以源码注释写道 "For torch.compile cold start times, we need to avoid hard-coding any strings into the graph"（`vllm/forward_context.py:161-185`）。为了缩短启动时间，连字符串都不允许写进计算图。“编译全部提前、产物全部缓存、服务期只剩查表与重放”是这条因果链的终点，第 3 章把它列为四条不变量中的第 (d) 条，而对启动时间的这种考虑就是它的出发点。

## 小结

decode 步的计算量最小，时延却最难降低，原因在于瓶颈是 CPU 侧的编排。以 Llama 为例，一层约有 10 个算子调用，32 层每步有 320 次以上的 dispatch 和 launch。fusion 减少启动的次数，CUDA Graph 把启动合并成一次重放，两者叠加使用；官方博客的数字显示小算子融合的收益最高为 +15%。原生 `torch.compile` 不能直接用于推理服务，原因有三个：重编译不可控制、动态形状的性能退化、CUDA Graph 与 attention 的冲突。本章的机制对应命题 P1、P2 和 P7。

## 参考资料

1. [vLLM blog — Introduction to torch.compile and How It Works with vLLM (2025-08-20)](https://vllm.ai/blog/2025-08-20-torch-compile) — 仅作背景叙述（融合收益表的全部数字来自这篇博客）
2. [vLLM design doc — torch_compile](https://docs.vllm.ai/en/latest/design/torch_compile/) — 仅作背景叙述
3. [vLLM design doc — optimization_levels](https://docs.vllm.ai/en/latest/design/optimization_levels/) — 仅作背景叙述（其中 `O0`～`O3` 的定义与 `vllm/config/vllm.py:104-116` 一致）
4. [vLLM design doc — cuda_graphs](https://docs.vllm.ai/en/stable/design/cuda_graphs/) — 仅作背景叙述（PIECEWISE 与 FULL 的语义与 `compilation.py:607-638` 一致）
5. [vLLM design doc — fusions](https://docs.vllm.ai/en/latest/design/fusions/) — 仅作背景叙述
6. [vLLM design doc — debug_vllm_compile](https://docs.vllm.ai/en/latest/design/debug_vllm_compile/) — 仅作背景叙述
7. [RFC issue #6378 — A Graph Optimization System in vLLM using torch.compile](https://github.com/vllm-project/vllm/issues/6378) — 仅作背景叙述
8. [PyTorch blog — PyTorch + vLLM](https://pytorch.org/blog/pytorch-vllm-%E2%99%A5%EF%B8%8F/) — 仅作背景叙述
9. [v0.8.1 历史 torch_compile 设计文档](https://docs.vllm.ai/en/v0.8.1/design/v1/torch_compile.html) — 仅作背景叙述，用于对比演进过程

## 源码锚点索引

| 锚点 | 内容 |
|---|---|
| `vllm/model_executor/models/llama.py:310-327`（`LlamaDecoderLayer.forward`） | 统计每层算子的依据 |
| `vllm/model_executor/models/llama.py:221-231`（`LlamaAttention.forward`） | attention 支路的 5 个调用点 |
| `vllm/model_executor/models/llama.py:115-119`（`LlamaMLP.forward`） | MLP 支路的 `gate_up_proj`、`silu_and_mul`、`down_proj` |
| `vllm/model_executor/models/llama.py:305-308` | 两个 RMSNorm 成员 |
| `vllm/model_executor/models/llama.py:334-343`（`support_torch_compile`） | 唯一符号维 `b` 的显式声明 |
| `vllm/model_executor/layers/attention/attention.py:514-524` | query 的量化有意使用简单的 torch 算子，以便融合 |
| `vllm/model_executor/layers/attention/attention.py:533-541` | 把 reshape 移到 custom op 之外，降低 CPU 开销 |
| `vllm/utils/torch_utils.py:901-913`（`direct_register_custom_op`） | 关于 custom op 分发开销的说明 |
| `vllm/config/vllm.py:104-116`（`OptimizationLevel`） | `O0`～`O3` 的定义（用启动时间换取性能） |
| `vllm/config/compilation.py:607-638`（`cudagraph_mode`） | `FULL_AND_PIECEWISE` 的默认值和语义 |
| `vllm/config/compilation.py:1147-1155` | FULL 模式的 CUDA Graph 在 FX 图之外捕获 |
| `vllm/v1/worker/gpu_model_runner.py:4166`（`execute_model`） | 一步 decode 的执行总入口 |
| `vllm/v1/worker/gpu_model_runner.py:4202` | `total_num_scheduled_tokens` 即 `num_tokens` |
| `vllm/v1/worker/gpu_model_runner.py:4271`（`_determine_batch_execution_and_padding`） | CUDA Graph 模式与 padding 桶的判定 |
| `vllm/v1/worker/gpu_model_runner.py:4432-4456` | `set_forward_context` 内的模型调用点 |
| `vllm/forward_context.py:161-185` | 避免把字符串硬编码进图，以缩短冷启动 |

