# Breakable 模型局部 Inductor 探索与性能验证

> **日期**：2026-12-04  
> **环境**：`a5-28-alt`（Ascend950DT 96 GB）容器 `inductor_master1120_z00896543_20261203`（CANN 9.3.0-beta.1、torch 2.13.0、torch_npu 2.13.0.post1+gitd48bd73 `triton_experimental`、vLLM 0.33.0、vllm-ascend `0e82ba342`）  
> **参考候选清单**：[20261203_vLLM_Ascend_Breakable_局部Inductor优化点.md](../Info/20261203_vLLM_Ascend_Breakable_局部Inductor优化点.md)

---

## 1. 做了哪些实验、结果如何

### 实验思路

Breakable 模型默认关闭了整图 `torch.compile`，模型里没有专用算子的 PyTorch 小计算会拆成多个独立 kernel 逐个下发。本次实验不改整体框架，只把这些零散函数抽出来挂上 `@torch.compile(backend="inductor", dynamic=True, fullgraph=True, options={"npu_backend": "triton_experimental"})`，让 Inductor 把每个函数融成 1 个 Triton-Ascend kernel，然后在相同高并发负载下对比「融合关闭（基线）」和「融合开启」的端到端速度。

报告里有两种开关，用途不同。

**实验用的按点开关。** 消融实验要一次只开一个融合点，所以各章实验里每个函数挂的是按名字开关的装饰器（`local_inductor_compile`）：环境变量 `VLLM_ASCEND_LOCAL_INDUCTOR` 未设置或为 `0` 时原样返回函数，设为逗号分隔的 tag 时只编译列出的 tag。各章代码清单里的 `@local_inductor_compile("…")` 和「开启：`VLLM_ASCEND_LOCAL_INDUCTOR=…`」说的都是它。

```python
def local_inductor_compile(name: str, *, dynamic=True, fullgraph=True, npu_backend="triton_experimental"):
    def decorator(fn):
        if not is_local_inductor_enabled(name):
            return fn
        return torch.compile(fn, backend="inductor", dynamic=dynamic, fullgraph=fullgraph,
                             options={"npu_backend": npu_backend})
    return decorator
```

**留在 vllm-ascend 里的改动不新增环境变量。** 最终代码里这三个位置用 `@torch_compile()`（`vllm_ascend/compilation/torch_compile.py`）编译，后端取引擎的启动配置：启动时带 `--compilation-config '{"backend": "inductor"}'` 时才编译，不带时按原样执行。Kimi 直接编译上游的 `SituAndMul.forward_native` 和带分支的原 `_apply_situ`，输出与本报告实验用的拆分版本逐位相同。各章代码清单里的 `@local_inductor_compile("…")` 和「开启：`VLLM_ASCEND_LOCAL_INDUCTOR=…`」是实验时的写法。最终代码、开关的几种情况、图捕获上限 1024 下的加速比和 token 一致性见 [20261207_Breakable局部Inductor最终代码在捕获上限1024下的加速比与token一致性.md](20261207_Breakable局部Inductor最终代码在捕获上限1024下的加速比与token一致性.md)。

实验用的开关和最终代码编出来的是同一批 kernel，区别只在怎么选点。

装饰器能直接和 Breakable ACLGraph 配合，不需要额外的初始化或手工 warmup：`vllm_ascend/worker/worker.py:689` 在 `set_device` 后已经导入了 `torch_npu._inductor`；v2 `ModelCudaGraphManager.capture()`（`vllm/v1/worker/gpu/cudagraph_utils.py:464-489`）在捕获每一档前都会先在图外跑一次 warmup，编译就发生在那一步。

这个做法对应的是上游 vLLM 为 Breakable 准备的「叶子函数」写法（给一小段 eager 计算挂 `@torch.compile`，GLM 上游的 `_cast_sigmoid` 就是这样），区别只在 backend 取什么值。上游在三个层面上怎么接 `torch.compile`、Breakable 和 NPU 平台各关掉了哪些，见 6.1 节。

### 实验结果一览

| # | 模型 | 开启的函数 | 吞吐加速比 | TPOT 加速比 | TTFT 加速比 |
|---|---|---|---:|---:|---:|
| 1 | Kimi-K3-100B（4 卡） | SituGLU + KDA beta + vocab_mask（全开） | **1.102x – 1.115x** | **1.112x – 1.129x** | 1.059x – 1.144x |
| 1a | Kimi-K3-100B（4 卡） | 只开 SituGLU | **1.102x – 1.105x** | **1.105x – 1.111x** | 1.060x – 1.119x |
| 1b | Kimi-K3-100B（4 卡） | 只开 KDA beta + vocab_mask | 0.992x – 1.000x | 0.991x – 1.001x | 0.985x – 0.995x |
| 2 | Step-5-Preview 92 层（2 卡，非原生配置） | Add+RMSNorm+Cast + AttnGate + vocab_mask | **1.052x – 1.065x** | **1.047x – 1.074x** | **1.123x – 1.349x** |
| 2a | Step-5-Preview 92 层（2 卡，非原生配置） | 只开 Add+RMSNorm+Cast（Norm 链） | **1.025x – 1.055x** | **1.016x – 1.065x** | 1.021x – 1.262x |
| 3 | DeepSeek-V4.1 40 层（2 卡） | hc_collapse + indexer weight scale | 未测端到端¹ | — | — |
| 4 | DeepSeek-V4-Flash 43 层（4 卡） | hc_head 尾部 | 未测端到端¹ | — | — |
| 5 | GLM-5.3-Flash 5 层（2 卡，fp8 KV） | KDA beta + vocab_mask | 未测端到端¹ | — | — |
| — | HY4-Flash | — | 跑不起来² | — | — |

¹ 只做了 kernel 级 profiling：这几个函数在各模型上都只占计算时间的 0.1% 以下，端到端测不出来，详见第 4、5 章。
² 上游 vLLM 的 HY4 只有 NVIDIA 和 AMD 两套后端实现，没有 NPU 的，详见第 6 章。

代码里保留的只有三处融合：Kimi 的 SituGLU（两个位置）和 Step-5 的 Norm 链，即表中 1a、2a 两行。其余函数只用于实验和对照，代码没有保留，见第 9 章。

每个模型都采了 trace，回答「还有没有别的融合点」：

| 模型 | 看了哪些阶段 | 还有没有别的点 |
|---|---|---|
| Kimi-K3-100B | decode 窗口、prefill 窗口 | **没有**。两份 trace 里 89% 以上的计算时间都在 5 个专用算子上；剩下的小算子逐个对到了代码，都是喂给自定义算子的布局转换（2.6 节） |
| Step-5（非原生配置） | prefill + decode 混合窗口 | **没有**。61.5% 在两个 GEMM 算子里，Norm 链是唯一成片的 eager 链。另外发现一个不属于 Inductor 的问题：拆 QKV + Norm + RoPE 的 kernel 解码时只用一个核（3.7 节） |
| DeepSeek-V4.1 | decode 窗口 | **没有**。MoE 激活已是融合算子 |
| DeepSeek-V4-Flash | prefill + decode 混合窗口 | **没有**。MoE 激活已是 `SwigluGroupQuant` 融合算子；剩下的 `FloorDiv` / `FloorMod` / `Neg` 是注意力 metadata 和 RoPE 里的单步计算（5.3 节） |
| Qwen4Exp / MiniMax-M3 | 只读了代码 | 没发现。Qwen4Exp 的 HC 小算子已是 Triton；MiniMax 的 MoE 激活在 MegaMoE 里 |
| GLM-5.3-Flash（5 层剪裁版） | prefill + decode 混合窗口 | **没有**。64% 在两个 GEMM 算子里，MoE 激活已是 `SwiGlu` 融合算子 |
| HY4-Flash | — | 没有 NPU 实现，跑不起来，没看 |

### 结论

1. **装饰器方式可行，而且接入成本很低。** 不需要调研文档第 10 节设计的那套手工初始化和外部 warmup：vLLM 自己的图捕获流程会在捕获前逐档做 warmup，编译就在那一步自动完成。代价是冷启动多 16 s（Kimi）/ 86 s（Step-5），热缓存启动与基线持平。Step-5 多得多的原因是带归约的 Norm kernel 被自动调优了 50 个分块配置，不是按 capture 档位重编（3.3 节）。这和调研文档的判断不同，文档假设首次编译可能落在 `capture_begin()` 之后，实测没有发生。

2. **收益能不能测出来，取决于被融合的函数是不是「每层都跑、张量大、原本拆成多步」。** 三个模型放在一起看很清楚：

   | 函数 | 执行频率 | 融合后 24 步总耗时 | 端到端 |
   |---|---|---:|---|
   | Kimi SituGLU | 92 层 × 2 处 | 39.4 ms（原来 239.6 ms） | **+11%** |
   | Step-5 Norm + AttnGate | 184 + 92 次/步 | 135 ms（原来 269 ms）¹ | **+5% ~ +6.5%** |
   | Step-5 只开 Norm 链 | 184 次/步 | 103 ms（原来约 207 ms）¹ | **+2.5% ~ +5.5%**，候选吞吐和上一行相同² |
   | Kimi KDA beta | 69 层 | 5.75 ms | 0% |
   | DeepSeek-V4.1 `hc_collapse` | 1 次/步 | 0.34 ms | 未测 |

   ¹ Step-5 的 profile 窗口是 prefill + decode 混合的 31 步，其他三个是 24 步纯 decode，绝对值不能直接和它们比。
   ² 两个实验的基线不同：三个全开那次的基线偏低，所以加速比显得高；比候选的绝对吞吐，两种配置是一样的（3.4 节）。

   SituGLU 一个函数就占了 Kimi-K3 每步计算时间的 16%，Step-5 的 Norm 链 + 门控占 8.1%。KDA beta 虽然也每层跑，但张量只有 `[1, T, 24]`，69 层 × 24 步加起来才 5.75 ms。

3. **调研文档里的候选点，大部分属于第二类。** 文档把 DeepSeek `hc_collapse` / `hc_head` 列为 P0-性能验证，把 KDA beta 列为 P0-接入验证。实测 `hc_collapse` 单算子融合比 5.9x，但每次前向只跑一次，24 步一共 0.34 ms；KDA beta 消融后端到端无变化。按文档自己的分类，「接入验证」的定位是准确的，但「性能验证」的预期偏高。真正有收益的 SituGLU 和 Step-5 的 Norm 链不在文档的候选表里。Step-5 的消融还说明门控那个函数端到端测不出：只开 Norm 链，候选的吞吐和三个全开时相同（3.4 节）。

   融合之后各模型的 trace 里还剩 1.6% ~ 9.6% 的通用小算子（按「所有非专用 aclnn 小算子加总」算）。这次把 Kimi、Step-5、DeepSeek-V4 三个模型里的这些逐个对到了代码：没有一个是夹在两段可融合计算之间的，全部是自定义算子要求的布局转换、dtype 转换，或者图外的 metadata 计算（2.6、3.7、5.3 节）。唯一例外是 GLM-5.3：它 3 层 dense 的 clipped-SwiGLU 是 7 个 eager 算子、可以融（`clipped_swiglu` 已挂好装饰器，默认关），但按层数算不到计算时间的 0.5%，没有测端到端。

4. **数值上，16 个融合函数里 9 个与 eager 逐位一致，5 个（SituGLU 的四个变体和 `clipped_swiglu`）只有个位数到十几个元素差 1 个 bf16 尾数位，2 个 bf16 乘加链有 20% ~ 35% 的元素与 eager 不同；Step-5 的 Norm 链和基线用的专用算子 `npu_gemma_rms_norm` 相比，残差流逐位一致，norm 输出有 0.0006% 的元素差 1 位。** 原因是 NPU 的 Inductor 后端在融合 kernel 里不保留 bf16 的中间舍入：显式写的 `.to(bfloat16)` 在 kernel 内部成了空操作，bf16 小算子链全程按 fp32 算、最后只舍入一次（6.3 节，有生成的 Triton 代码为证）。Inductor 的结果更接近 float64，但和基线不逐位一致。受影响的是 Step-5 的 `step5_attn_gate_mul`（占它融合收益的不到 8%）和 DeepSeek-V4 的 `hc_head_tail`。端到端的精度验证：Kimi 只有两轮共 6 条贪心 prompt（5 条逐字一致，1 条在第 44 个 token 后分叉）；Step-5 基线和候选的 3 条贪心 sanity 输出互不相同（剪裁权重，输出是退化文本，判断不了好坏）。没有跑 MMLU / GSM8K 这类任务集。

   **按官方 PR 的 logprob 判据（第 1 个 token 差 ≤0.0689、之后 ≤0.1378）衡量，两个模型的融合都不通过**，Kimi 官方 4 条输入 0/4、新增 4 条长文 0/4；Step-5 只开 Norm 链时官方 4 条 0/4、新增 4 条 0/4，其中 4 条的第 1 个 token 就变了。开图本身不改变数值：Step-5 在逐条请求下 `eager` 与「图 + 融合全关」逐字节相同。差异被放大的环节是 MoE 路由的 top-k 专家选择——千分之一量级的路由 logit 差异，碰到第 8、第 9 名分数接近的 token 就会换专家（Step-5 已用探针逐层验证，Kimi 没有单独验证）。详见第 7 章和[20261206_Breakable局部Inductor精度校验与误差来源.md](20261206_Breakable局部Inductor精度校验与误差来源.md)第 3、4 章。

5. **产品里推广，有一个比逐个函数打补丁更根本的改法没动。** 上游 vLLM 在三个层面上接 `torch.compile`：整个模型的编译模式、`CustomOp(compile_native=True)`、普通函数上的 `@torch.compile` 叶子（6.1 节）。Breakable 把第一种关成 `NONE`，第二种因此也不工作（GPU 上一样），只剩叶子函数；而 `vllm_ascend/platform.py:134` 把叶子函数用的 `simple_compile_backend` 写死成 `"eager"`，实测它们在 NPU 上等于没加装饰器。把这一行换成 `"inductor"`，上游所有叶子不用改就会编译，和 `local_inductor_compile` 生成的是同一个 kernel（6.1 节有实测）。但那一行一改，上游二十多处叶子会一起开始编译，其中有 bf16 乘加链，所以要先处理结论 4 里的数值问题，并逐个核对会被它打开的函数。

6. **顺带发现一个不属于 Inductor、但比这次所有融合点都大的问题（Step-5）。** 拆 QKV + Norm + RoPE 的手写 Triton kernel 因为网格按 16 个 token 一个 program 划分，token 数 ≤ 16 时只用一个核，每次固定 62–64 µs，占解码时每层 kernel 时间的 19%。对口的修法是改它的网格；用 Inductor 重写它解码能快 3 倍，但精度、prefill 速度、复杂度都不如原 kernel，没有采用（3.7 节）。按计算，修网格每个解码步最多能省约 16%，这个数没有测过。

7. **一个与 Inductor 无关、但会影响这台 NPU 上所有精度对比的现象：同一条请求的结果，取决于它和哪些请求被排进了同一步。** 在 NPU 上，同一个 token 的矩阵乘结果随矩阵的行数变化（路由门控 4096×16 fp32：行数 132~1000 与其余行数是两条执行路径，90.6% 的元素不同；专家 gate_up 4096×3072 bf16：行数 ≤256 与 ≥260 不同）。vLLM 把一步里所有请求的 token 拼成一个矩阵计算，哪些请求排进同一步由到达时机决定。所以混批发送时，同一条请求第 1 个 token 的 logprob 可以相差 0.33，个别输入的第 1 个 token 会变，而且基线也一样。做精度对比要一条一条发请求。矩阵乘库按行数选用不同的 kernel（例如专家层在行数 ≤256 与 ≥260 时是两个不同的 kernel）；库内部具体怎样分段求和没有查。详见[20261206_Breakable局部Inductor精度校验与误差来源.md](20261206_Breakable局部Inductor精度校验与误差来源.md) 4.1 节。

---

## 2. 实验 1：Kimi-K3-100B —— SituGLU 激活融合

**模型**：`/mnt/weight/Kimi-K3-expert16-top8-100B-CountBenchQA`，93 层 BF16（69 层 KDA + 24 层 MLA），16 专家 top-8 + 2 shared expert，197 GB。TP=4，未改任何模型配置。

### 2.1 改了什么代码

#### 2.1.1 `kimi_situ`：MoE 路由专家的激活（92 层，本次新发现）

Kimi-K3 的激活函数是 `situ`：`beta * tanh(gate/beta) * sigmoid(gate) * linear_beta * tanh(up/linear_beta)`。它作用在 GEMM 输出 `[T×topk, 2×moe_inter]` 上，原实现在 `vllm_ascend/ops/fused_moe/moe_mlp.py`，是 12 个独立的 eager kernel，中间还要落两份 FP32 的 gate/up：

```python
# 原代码
def _apply_situ(hidden_states, *, beta, linear_beta):
    gate, up = hidden_states.chunk(2, dim=-1)
    gate = gate.float()
    up = up.float()
    gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    if linear_beta is not None:
        up = linear_beta * torch.tanh(up / linear_beta)
    return (gate * up).to(hidden_states.dtype)
```

实验时把它拆成了两个不带分支的函数，原函数保留为分发入口。带分支的原函数本身也能在 `fullgraph=True` 下编译（`linear_beta` 有值和为 `None` 各编译一次，之后复用），最终代码直接在原函数上加装饰器、没有拆分，见上面提到的 12 月 7 日报告 2.2 节。实验用的写法是：

```python
# 改后
@local_inductor_compile("kimi_situ")
def _apply_situ_with_linear_beta(hidden_states, beta, linear_beta):
    gate, up = hidden_states.chunk(2, dim=-1)
    gate = gate.float()
    up = up.float()
    gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    up = linear_beta * torch.tanh(up / linear_beta)
    return (gate * up).to(hidden_states.dtype)


@local_inductor_compile("kimi_situ")
def _apply_situ_no_linear_beta(hidden_states, beta):
    gate, up = hidden_states.chunk(2, dim=-1)
    gate = gate.float()
    up = up.float()
    gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    return (gate * up).to(hidden_states.dtype)


def _apply_situ(hidden_states, *, beta, linear_beta):       # 签名不变
    if linear_beta is not None:
        return _apply_situ_with_linear_beta(hidden_states, beta, linear_beta)
    return _apply_situ_no_linear_beta(hidden_states, beta)
```

**这一处的影响面**：`_apply_situ` 住在公共的 MoE 文件里，但它是 situ 激活的专用分支（`_unified_apply_activation` 里只有 `activation == MoEActivation.SITU` 才走到），全仓只有 Kimi-K3 使用 situ 激活；量化路径走各自的融合算子，不经过它。所以改它对其他模型没有影响。它没法像 2.1.2 那样收进模型文件：路由专家的激活发生在公共 MoE 前向内部（gmm1 和 gmm2 之间），模型层只传一个激活名字，没有插入自己实现的位置。要做到公共文件零改动，只能在 Kimi 模型模块里替换这个公共函数的指针——那本质上仍是进程内改公共函数，只是换了个位置，这次没有采用。

#### 2.1.2 `kimi_situ`：shared expert 与 dense MLP 的激活（92 + 1 层）

同一个激活在 `shared_experts`（每层）和第 0 层 dense MLP 里走的是 vLLM 的 `SituAndMul`（一个 `CustomOp`）。上游给它声明了 `compile_native=True`，本意是用 `simple_compile_backend` 编译它的 `forward_native`；但 Breakable 下 `mode = NONE`、NPU 平台的 backend 又是 `"eager"`，这条路径不编译（GPU 上 Breakable 也一样，见 6.1 节），NPU 平台也没有给它注册 OOT 实现，所以它在 NPU 上一直是 eager 跑 12 个算子。

**这一处的实现只改 Kimi 自己的模型文件**（`vllm_ascend/models/kimi_k3/kimi_k3.py`），不新增子类、不注册 OOT、不改公共的 `ops/activation.py`。依据是 shared expert 的执行方式：MoE runner 并不是调 shared expert 模块的 `forward`，而是拆成三步调它的子模块（`vllm_ascend/ops/fused_moe/shared_experts.py`）：

```python
    def part1(self, hidden_states):
        shared_gate_up, _ = self.layer.gate_up_proj(hidden_states)
        return shared_gate_up

    def apply_activation(self, shared_gate_up):
        return self.layer.act_fn(shared_gate_up)      # 激活在这里，是 SituAndMul 实例

    def part2(self, hidden_states, down_input):
        shared_out, _ = self.layer.down_proj(down_input)
        ...
```

dense MLP 那边则是 `KimiMLP.forward` 里的 `x = self.act_fn(gate_up)`。两条路都经过各自模块上的 `act_fn` 实例，所以只要把 Kimi 自己这两个实例的 forward 指向带装饰器的函数就全覆盖了。`CustomOp.forward` 是 `return self._forward_method(*args, **kwargs)`（`vllm/model_executor/custom_op.py:133`），替换这个实例属性即可；实例的类型不变，runner 里 `isinstance(layer.act_fn, SituAndMul)` 这类判断不受影响。

```python
# vllm_ascend/models/kimi_k3/kimi_k3.py
@local_inductor_compile("kimi_situ")
def _kimi_situ_with_linear_beta(x, beta, linear_beta):
    d = x.shape[-1] // 2
    gate = x[..., :d].float()
    up = x[..., d:].float()
    gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    up = linear_beta * torch.tanh(up / linear_beta)
    return (gate * up).to(x.dtype)


@local_inductor_compile("kimi_situ")
def _kimi_situ_no_linear_beta(x, beta):
    d = x.shape[-1] // 2
    gate = x[..., :d].float()
    up = x[..., d:].float()
    gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    return (gate * up).to(x.dtype)


def _maybe_compile_kimi_situ(act_fn) -> None:
    if not isinstance(act_fn, SituAndMul) or not is_local_inductor_enabled("kimi_situ"):
        return                                   # tag 关：实例不动，走原来的 eager 路径
    beta, linear_beta = act_fn.beta, act_fn.linear_beta
    if linear_beta is not None:
        act_fn._forward_method = lambda x: _kimi_situ_with_linear_beta(x, beta, linear_beta)
    else:
        act_fn._forward_method = lambda x: _kimi_situ_no_linear_beta(x, beta)


class AscendKimiMLP(KimiMLP):                     # dense MLP
    def __init__(self, ...):
        super().__init__(...)
        self.use_sequence_parallel = use_sequence_parallel
        _maybe_compile_kimi_situ(self.act_fn)


class AscendKimiMoE(nn.Module):
    def __init__(self, ...):
        ...
        self.shared_experts = KimiMLP(...)         # shared expert 仍是上游模块，不换它的类
        if self.shared_experts is not None:
            _maybe_compile_kimi_situ(self.shared_experts.act_fn)
```

**为什么不用「新增子类 + 注册进 OOT 表」的写法**：那种写法要新增 `AscendSituAndMul` 子类，改动落在公共的 `ops/activation.py` 和 `utils.py`，而且是全局注册——一旦注册，进程里所有 `SituAndMul` 实例都会被换成子类，影响面超出 Kimi 一个模型。上面的写法只动 Kimi 的模型文件，`utils.py` 不改。单卡上核对过（`verify_narrowed_situ.py`）：tag 开时生成的 kernel 是 `triton_unk_fused__to_copy_mul_sigmoid_slice_tanh_0`，与 `forward_native` 的差异是个位数元素 1 个 bf16 尾数位；tag 关时实例不被触碰，输出与 `forward_native` 逐位一致。

**收窄之后重新验证过，两种实现等效**：

- **4 卡端到端输出完全相同**：只开 `kimi_situ` 起完整服务，3 条贪心 sanity 输出与旧 OOT 实现**逐字一致**（基线也与历史运行逐字一致）；编译产物数量相同（72 个 Python 缓存文件、36 个 TE、36 个 Triton kernel，0 编译错误）。
- **性能复测**（一轮，负载与只开 `kimi_situ` 的两轮相同）：

| 负载 | 基线吞吐 | 只改模型文件的写法：候选吞吐 | 加速比 | OOT 注册的写法：候选吞吐 | 加速比 |
|---|---:|---:|---:|---:|---:|
| `qps16_512_256` | 546.86 | 585.07 | 1.070x | 603.35 | 1.105x |
| `inf_c32_1024_256` | 358.34 | 395.22 | 1.103x | 394.95 | 1.102x |

并发 32 那档几乎完全复现（候选差 0.07%，TPOT 67.14 对 67.19 ms）。`qps16` 低 3%：基线复现良好（546.86 对历史 545.94），候选 585.07 对 603.35，这个差值和基线的轮间波动同量级（历史不同轮基线 545.94 ~ 563.84），而且这两次复测都有外来进程上卡的记录（`npu_run` 记为 `shared` / 中止），不能排除干扰；没有再补跑。第一次复测（`results/abab_kimi_narrowed_situ/`）在候选负载期间被明显干扰（并发 32 候选吞吐掉到 11.86 tok/s），数据已标注不可用；表里的数字来自第二次（`abab_kimi_narrowed_situ_v2/`）。

**结论 2 的 +11% 是 OOT 注册写法的两轮 ABAB 数字。** 只改模型文件的写法只改变了融合的接入位置，不改变被编译的函数和生成的 kernel；上表是它的一轮复测。

#### 2.1.3 `kimi_kda_beta`：KDA 的 beta 预处理（69 层，来自调研文档）

`vllm_ascend/ops/kimi_kda.py` 里 3 个调用点各写了一遍 `beta.float().sigmoid()`，统一改为调同一个函数：

```python
@local_inductor_compile("kimi_kda_beta")
def _kimi_cast_sigmoid(x):
    return x.float().sigmoid()
```

```diff
 # _prepare_beta()
-    return beta if is_preprocessed else beta.float().sigmoid()
+    return beta if is_preprocessed else _kimi_cast_sigmoid(beta)
 # 辅助流预处理
-            beta = beta.float().sigmoid()
+            beta = _kimi_cast_sigmoid(beta)
 # RecoverSSM 分支
-                beta_non_spec = beta_non_spec.float().sigmoid()
+                beta_non_spec = _kimi_cast_sigmoid(beta_non_spec)
```

#### 2.1.4 `vocab_mask`：TP=4 词表掩码（每次前向 1 次，来自调研文档）

`vllm_ascend/ops/vocab_parallel_embedding.py`。原函数用 `if` 决定是否计算 added vocab 掩码，同样拆成两个：

```python
@local_inductor_compile("vocab_mask")
def _mask_vocab_no_added(input_, org_vocab_start_index, org_vocab_end_index):
    org_vocab_mask = (input_ >= org_vocab_start_index) & (input_ < org_vocab_end_index)
    valid_offset = org_vocab_start_index * org_vocab_mask
    masked = org_vocab_mask * (input_ - valid_offset)
    return masked, ~org_vocab_mask


@local_inductor_compile("vocab_mask")
def _mask_vocab_with_added(input_, org_vocab_start_index, org_vocab_end_index,
                           num_org_vocab_padding, added_vocab_start_index, added_vocab_end_index):
    org_vocab_mask = (input_ >= org_vocab_start_index) & (input_ < org_vocab_end_index)
    added_vocab_mask = (input_ >= added_vocab_start_index) & (input_ < added_vocab_end_index)
    added_offset = added_vocab_start_index - (org_vocab_end_index - org_vocab_start_index) - num_org_vocab_padding
    valid_offset = (org_vocab_start_index * org_vocab_mask) + (added_offset * added_vocab_mask)
    vocab_mask = org_vocab_mask | added_vocab_mask
    masked = vocab_mask * (input_ - valid_offset)
    return masked, ~vocab_mask
```

#### 2.1.5 与 Inductor 无关的一处修复

`vllm_ascend/models/kimi_k3/kimi_k3.py`。`kimi_kda.py` 把派生参数 `ascend_conv1d_weight`（由 `conv1d.weight` 重排得到，不在 checkpoint 里）注册成了 `nn.Parameter`，但 `load_weights` 没把它算进已加载集合，vLLM 0.33 的加载校验因此报 69 个权重未初始化，模型起不来。两条路径都需要这行：

```diff
-        return loaded_params | standalone_gate_params
+        packed_conv_params = {n for n in params_dict if n.endswith(".ascend_conv1d_weight")}
+        return loaded_params | standalone_gate_params | packed_conv_params
```

### 2.2 怎么测的

- 启动参数：`--tensor-parallel-size 4 --max-model-len 4096 --max-num-seqs 64 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.90 --compilation-config '{"max_cudagraph_capture_size":64}' --tokenizer-mode kimi_k3 --trust-remote-code --language-model-only --no-enable-prefix-caching`
- 负载：`vllm bench serve --dataset-name random --seed 0 --temperature 0 --ignore-eos`，三组高并发：QPS 8（输入 512 / 输出 256，64 条）、QPS 16（同形状，96 条）、QPS inf + 并发 32（输入 1024 / 输出 256，96 条）。
- 两轮 ABAB：基线 → 局部 Inductor → 基线 → 局部 Inductor，第 2 轮复用编译缓存。每条路径独立缓存目录，每次停服后等 HBM 回落。
- 开启：`VLLM_ASCEND_LOCAL_INDUCTOR=kimi_situ,kimi_kda_beta,vocab_mask`。

### 2.3 结果

开启后编译出 120 个 `triton_experimental` kernel，0 编译错误，0 请求失败。基线 0 个。

| 负载 | 基线吞吐 (R1 / R2) | 局部 Inductor 吞吐 (R1 / R2) | **吞吐加速比** | 基线 TPOT (R1 / R2) | 局部 Inductor TPOT (R1 / R2) | **TPOT 加速比** | **TTFT 加速比** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qps8_512_256` | 572.05 / 616.69 | 633.93 / 676.19 | **1.102x** | 87.37 / 79.67 ms | 76.84 / 71.14 ms | **1.129x** | **1.144x** |
| `qps16_512_256` | 564.96 / 562.72 | 628.59 / 629.03 | **1.115x** | 80.12 / 80.50 ms | 72.25 / 72.18 ms | **1.112x** | **1.142x** |
| `inf_c32_1024_256` | 358.49 / 358.17 | 395.56 / 396.34 | **1.105x** | 74.61 / 74.68 ms | 67.02 / 66.93 ms | **1.114x** | **1.059x** |

- 吞吐 +10.2% ~ +11.5%，每 token 快约 8 ms。两轮之间波动 < 0.2%。
- 启动：冷启动 190.1 s vs 174.1 s（+16 s，即编译时间）；热缓存启动 148.0 s vs 146.0 s，与基线持平。
- 输出一致性：3 条贪心 prompt 中 2 条逐字一致，1 条前 44 个 token 一致、最后 2 个 token 因 1 ULP 舍入分叉。
- 第 2 轮启动切换时 `npu_run` 记录过一次瞬态外来进程（`18:44:52`），未影响数据。

**对结果的分析**：

- **三组负载的吞吐提升几乎一样（10.2% / 11.5% / 10.5%）**，说明收益不随并发变化。这符合预期：被融合的是每层每步固定执行的逐元素计算，耗时只和 token 数成正比，和请求调度方式无关。QPS 8 的基线两轮差了 8%（572 vs 617），是这一档请求数少（64 条）、Poisson 到达的随机性大；另外两档 96 条请求的基线两轮只差 0.1%，更可信。
- **TPOT 的提升（11.2% ~ 12.9%）比吞吐略大。** TPOT 是每个请求的平均值，对尾部不敏感；吞吐还受 prefill 和调度间隙影响，这部分没有加速。
- **TTFT 的提升和负载强相关。** `qps8` 和 `qps16` 都是 14%，`inf_c32` 只有 5.9%。2.5 节的 prefill trace 显示，纯 prefill 阶段 SituGLU 融合只省 6.8%（占比比 decode 小），和 `inf_c32` 的 5.9% 对得上——`inf_c32` 一上来就打满并发，TTFT 主要看 prefill 速度。`qps8` / `qps16` 持续到达、prefill 混在 decode 队列里，每个 decode 步快 11% 让新请求的排队等待变短，叠加 prefill 自身的 6.8%，最终 TTFT 降了 14%。
- **每 token 省下的 8 ms 和 profiling 对得上。** 2.5 节的 profile 窗口是 24 个 decode 步，融合净省 194 ms，折合每步 8.1 ms。端到端 TPOT 的差值是 8 ~ 10.5 ms，同量级，多出的部分来自 prefill 阶段的贡献。

### 2.4 消融：收益来自哪个函数

三个函数各开一份对照，同配置各跑 1 轮：

| 配置 | `qps16` 基线吞吐 | `qps16` 候选吞吐 | **`qps16` 吞吐加速比** | `qps16` TPOT 加速比 | `inf_c32` 基线吞吐 | `inf_c32` 候选吞吐 | **`inf_c32` 吞吐加速比** | `inf_c32` TPOT 加速比 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 全开（situ + KDA beta + vocab_mask，两轮均值） | 563.84 | 628.81 | **1.115x** | 1.112x | 358.33 | 395.95 | **1.105x** | 1.114x |
| **只开 `kimi_situ`** | 545.94 | 603.35 | **1.105x** | 1.105x | 358.31 | 394.95 | **1.102x** | 1.111x |
| 只开 KDA beta + vocab_mask | 546.82 | 542.71 | 0.992x | 0.991x | 358.48 | 358.46 | 1.000x | 1.001x |

三组的基线基本重合（`inf_c32` 三组都是 358.3 ~ 358.5），可以放在一起比。

**分析**：

- **+11% 全部来自 `kimi_situ`。** 只开它一个就是 1.105x / 1.102x，和全开（1.115x / 1.105x）的差距在 1% 以内，单轮测不出区别。
- **KDA beta 和 vocab_mask 既没帮忙也没拖后腿。** 它们单独开是 0.99x / 1.00x；加到 `kimi_situ` 上面，全开和只开 `kimi_situ` 的差也在噪声内。不存在「单独没用但一起开有负作用」的情况。
- **只开主因素、只开另外两个、全开、全关，四种情况都有数据。** 结论可以写成一句话：在这个模型上值得做局部 Inductor 的只有 SituGLU，另外两个留着没坏处但也不用指望。

**这一节的局限**：

- 只开 `kimi_situ` 和只开 KDA beta 这两组都是单轮，没有 ABAB 复测。只有全开那一组是两轮。单轮的噪声大约 ±1%，两组 1% 左右的差异不能当真。
- 第一次跑「只开 `kimi_situ`」时基线没起来：4 个 rank 同时在 `HcclAllreduce` 报内部错误，原因是别人的 4 卡任务在我们占位之后上了同一组卡。重跑后 `exclusive=1`，数据干净。
- 输出一致性：只开 `kimi_situ` 这一组 3 条贪心 prompt 里 2 条逐字一致，和全开时一样。

### 2.5 归因：kernel 级 profiling

并发 16 × 24 token 的 burst，`msprof` 导出 Rank 0。每个函数的变化：

| 被融合的函数 | 原来的 kernel | 原耗时 | 融合后 kernel | 融合后耗时 | 净变化 |
|---|---|---|---:|---|---:|
| `kimi_situ`（MoE `_apply_situ`） | `Cast` / `Slice` / `Tanh` / `Divs` / `Sigmoid` / `Mul` / `Muls` 的一部分 | 与下一行合计 239.64 ms | `triton_unk_fused__to_copy_mul_sigmoid_split_tanh_0` | 21.13 ms（2,392 次） | |
| `kimi_situ`（shared / dense 的 `SituAndMul` 实例） | 同上 | | `triton_unk_fused__to_copy_mul_sigmoid_slice_tanh_0` | 18.29 ms（2,418 次） | **合计 -200.22 ms** |
| `kimi_kda_beta` | `Cast` + `Sigmoid` 的一部分 | 无法单独拆出¹ | `triton_unk_fused__to_copy_sigmoid_0` | 5.75 ms（1,794 次） | 约 -3 ms² |
| `vocab_mask` | `Ge` / `Lt` / `And` / `Mul` / `Sub` | 无法单独拆出 | `triton_unk_fused_bitwise_and_bitwise_not_ge_lt_mul_sub_0` | 0.06 ms（25 次） | 可忽略 |

¹ 被消除的 `Cast`（-44.41 ms）和 `Sigmoid`（-24.42 ms）是 `kimi_situ` 和 `kimi_kda_beta` 共用的算子类型，trace 按算子类型聚合，分不出各占多少。
² 这是用消融结果反推的：只开 `kimi_kda_beta` + `vocab_mask` 时端到端没有可测变化，而融合后的 kernel 自身只有 5.75 ms，所以它原来最多也就几毫秒。

被消除的 eager 算子明细（24 步 burst 内）：

| 算子 | 基线 | 局部 Inductor | 变化 |
|---|---:|---:|---:|
| `aclnnInplaceCopy_CastAiCore_Cast` | 49.08 ms / 18,718 次 | 4.67 ms / 2,520 次 | -44.41 ms |
| `aclnnTanh_Tanh_Tanh` | 41.99 ms / 9,620 次 | 0 | -41.99 ms |
| `aclnnDivs_Muls_Muls` | 38.66 ms / 9,620 次 | 0 | -38.66 ms |
| `aclnnInplaceCopy_SliceAiCore_Slice` | 42.59 ms / 13,421 次 | 6.40 ms / 2,262 次 | -36.19 ms |
| `aclnnMuls_MulAiCore_Mul` | 28.46 ms / 9,646 次 | 0 | -28.46 ms |
| `aclnnMul_MulAiCore_Mul` | 25.51 ms / 9,646 次 | 0 | -25.51 ms |
| `aclnnSigmoid_SigmoidAiCore_Sigmoid` | 24.42 ms / 6,604 次 | 0 | -24.42 ms |

总体：计算 kernel 数 **138,651 → 72,581（-47.7%）**，NPU 计算总耗时 **1.534 s → 1.342 s（-12.5%）**，窗口总时长 2.073 s → 1.917 s（-7.5%，含约 0.5 s HCCL 通信）。

**对 profile 的分析**：

- **kernel 数减半，但耗时只减 12.5%。** 减少的 66,070 次调用全是 SituGLU 的 12 个小算子（每层每步 12 次，92 层 × 24 步 × 2 处 ≈ 53,000 次，加上 KDA beta 的约 3,600 次）。这些算子单次只要 2 ~ 4 µs，而 `QuantBatchMatmulV3`（566 ms）、`GroupedMatmul`（250 ms）这些大算子一次几十到几百 µs。所以调用次数减半不等于时间减半——真正的 GEMM 一个没动。
- **NPU 计算时间 -12.5% 对应端到端吞吐 +11%。** profile 窗口里通信占 0.5 s 没变，所以窗口只缩短 7.5%。但 decode 阶段通信和计算有重叠，端到端吞吐看到的更接近计算时间的变化。两个数字方向和量级一致，没有出现「profile 说省了、端到端没省」的情况。
- **SituGLU 在基线里占计算时间 16%。** 250.71 ms / 1,534 ms。这个比例事先不知道——如果只看代码，`_apply_situ` 是 12 行逐元素计算，很容易当成可忽略的小操作。它占比高是因为张量大：T=16 时是 `[128, 6144]`，每层每步要读写约 6 MB 的 FP32 中间结果。
- **融合后单次 8.8 µs，对比 eager 的 12 次合计约 35 µs**（微基准 T=16 时 32.7 µs）。融合 kernel 本身不是免费的：它要把 BF16 读进来、在片上升到 FP32 算完、再写回 BF16，所以下限由访存决定，4x 左右的融合比已经是这个 shape 下的合理水平。

这张表也解释了消融结果：`kimi_kda_beta` 虽然 69 层每步都跑，但融合后总共才 5.75 ms，只省约 3 ms，占窗口 0.15%。

#### Prefill 为主的窗口（8 个请求 × 3200 token 输入 × 2 token 输出）

上面的窗口以 decode 为主，另外单独采了一次 prefill 为主的窗口，检查 prefill 阶段有没有 decode 里看不到的融合机会：

| 指标 | 基线 | 局部 Inductor | 变化 |
|---|---:|---:|---:|
| 窗口总时长 | 8.920 s | 8.368 s | -6.2% |
| NPU 计算总耗时 | 6.033 s | 5.625 s | **-408 ms（-6.8%）** |
| 计算 kernel 总数 | 59,294 | 36,847 | -37.9% |
| SituGLU 消除的 7 个算子 | 608.93 ms | 32.83 ms | -576.1 ms |
| 替换的两个 SituGLU 融合 kernel | — | 92.96 + 70.92 ms | +163.9 ms |
| `kimi_kda_beta` 融合 kernel | — | 3.36 ms（621 次） | — |

- **prefill 阶段也没有别的融合点。** 剩下的计算时间 89% 集中在五个专用算子上：`MatMulV3`（2166 ms）、`ChunkKdaFwd`（1087 ms）、`GroupedMatmul`（804 ms）、`AttnResFwd`（614 ms）、`FusedInferAttentionScore`（318 ms）。小算子里最大的是 `Slice`（23.7 ms）、`Contiguous/Slice`（19.8 ms）、`Cat`（16.9 ms）、`ChunkKdaFwd_Transpose`（15.6 ms）、`TensorMove`（11.4 ms），都是单步访存。
- **SituGLU 在 prefill 里的占比反而比 decode 小**（9.5% vs 16%），所以计算时间降幅是 6.8% 而不是 12.5%——大 token 数下 GEMM 和 `ChunkKdaFwd` 变重了。这修正了 2.3 节里关于「TTFT 提升 14% 是因为 prefill 阶段融合节省多」的解释：端到端 TTFT 降 14%，不是因为 prefill 单步的融合占比更大，而是混合负载下每个 decode 步更快、排队等待减少，加上 prefill 本身快 6.8% 的叠加。
- `kimi_kda_beta` 在 prefill 阶段也只有 3.36 ms，依然可以忽略。

**结合 decode 和 prefill 两份 trace，可以确定 Kimi-K3 上没有其他适合局部 Inductor 的点了**（不深入 C++ 算子内部的前提下）。

融合后 trace 里还剩 `Contiguous/Slice`（11.2 ms / 2,325 次）、`AsStrided`（8.8 ms / 1,725 次）、`PadV3`（5.9 ms / 1,200 次）几类小算子。它们不是「单步」的——次数正好等于层数 × 步数（2,325 = 93 层 × 25 步），是每层每步都在跑的。它们是什么、为什么没融，见下面 2.6 节。

### 2.6 融合后剩下的小算子是什么

导出的 msprof 库里 `COMPUTE_TASK_INFO` 表带有每个 kernel 的输入输出 shape 和 dtype，可以按 shape 把 kernel 对回代码。再按时间顺序把一个 decode 步里每层的 kernel 序列打出来，KDA 层和 MLA 层各取一层，剩下的拷贝、转型、pad 就都能对上：

**KDA 层（69 层），每层每个 decode 步（T=16）各一次：**

| kernel | shape | 单次 | 来源 | 为什么留着 |
|---|---|---:|---|---|
| `Contiguous_Slice` | `[16,12448] → [16,9216]` | 4.8 µs | `mixed_qkv` 是混合投影输出按列切出来的视图（上游 `vllm/models/kimi_k3/nvidia/kda.py` 的 `forward` 里 `split` 的第一段），下一步 `causal_conv1d_update` 要求输入连续 | 下游是自定义算子 |
| `InplaceCopy_AsStrided` | → `[16,24,128]` | 4.6 µs | 紧跟在 `RecurrentKda` 之后、`o_norm` 之前。fla_npu 的 `npu_recurrent_kda` 用 `out = _empty_like(v)` 开输出（`fla_npu/ops/ascendc/_aclnn_ctypes.py:4500`），而 `v` 是 `chunk` 出来的带步长视图；具体是哪一行触发了拷贝没有继续追 | 在自定义算子的封装里 |
| `Cast` | `[16,8]` fp32 → bf16 | 1.8 µs | MoE 的 top-k 权重：`MoeGatingTopK` 输出 fp32，`MoeInitRoutingV3` 要 bf16 | 夹在两个自定义算子之间 |

**MLA 层（24 层），注意力部分每层每个 decode 步共约 32 µs 的小算子：**

```
MatMulV3  fused_qkv_a_proj           [16,7168] → [16,5184]      30.9 µs
Contiguous_Slice                      [16,5184] → [16,1536]      2.6 µs   q 给 q_a_layernorm
RmsNorm  q_a_layernorm                                           4.0 µs
InplaceCopy_Slice                     [16,5184] → [16,576]       2.3 µs   kv
MatMulV3  q_b_proj                    [16,1536] → [16,4608]      9.2 µs
BatchMatMul_AsStrided                 → [24,16,128]              4.7 µs   bmm 内部把 q_nope 转成连续
BatchMatMulV3  q_nope @ W_kc                                     5.0 µs
InplaceCopy_Slice                     [16,576] → [16,512]        2.0 µs   kv_c 给 kv_a_layernorm
RmsNorm  kv_a_layernorm                                          3.5 µs
InplaceCopy_Slice                     [16,576] → [16,64]         2.3 µs   k_pe 写 KV cache
ScatterPaKvCache                                                3.5 µs
InplaceCopy_Transpose                 [24,16,512] → [16,24,512]  5.8 µs   bmm 输出转回 token 在前
ConstantPadNd_Slice                  [16,24,192] → [16,24,64]    2.9 µs   q_pe
PadV3                                 [16,24,1,64] → [16,32,1,64]  4.7 µs
PadV3                                 [16,24,1,512] → [16,32,1,512] 5.1 µs
FusedInferAttentionScore                                        10.3 µs
```

其中两个 `PadV3` 是把 24 个注意力头补到 32 个，位置在 `vllm_ascend/attention/mla_v1.py:2840-2842` 和 `2866-2868`（`F.pad(q_pe, ...)`、`F.pad(q_nope, ...)`）。那段代码上方有一条 TODO：CANN 预计 2026 年 Q2 支持非 2 的幂的头数，到时这些 pad 都可以删掉。

**每个 decode 步加起来**（按各类 kernel 的平均耗时 × 次数算）：KDA 层 69 × (4.8 + 4.6) ≈ 0.65 ms，MLA 层 24 × 32 ≈ 0.77 ms，MoE 的 `Cast` 92 × 1.8 ≈ 0.17 ms，合计约 1.6 ms，占一个 decode 步 kernel 时间（约 40 ms）的 4%。

**结论：这些都不是 Inductor 能融掉的。** 每一个都是因为下一个消费者是自定义算子、对输入的内存布局有要求（要连续、要头数是 2 的幂、要指定 dtype）。没有一个是夹在两段可融合计算之间的。要减少它们得改自定义算子的接口（比如让 `causal_conv1d_update` 接受带步长的输入），或者等 CANN 支持非 2 的幂的头数。

这些 `Slice` / `Cast` / `Pad` 融不掉。依据不是算子的名字，而是逐个看过的位置和下游：

---

## 3. 实验 2：Step-5 —— Add+RMSNorm+Cast 与注意力门控融合

**模型**：`/mnt/weight/Step-5-Preview-BF16-top16e`，92 层 BF16，`fp32_residual_connection=true`、`norm_dtype=float32`、`use_head_wise_attn_gate=true`，16 专家。TP=2。

**环境限制**：CANN 9.3.0-beta.1 的 `aclnnGenericBlockSparseAttentionMetadata` 只支持 `headDim=128`，而 `/mnt/weight` 下所有 Step-5 权重都是 `head_dim=192`，原生启动在图捕获时报 `EZ1001`。本实验用 `--hf-overrides '{"text_config":{"sparse_config":{"enabled":false}}}'` 关掉稀疏注意力，走标准 GQA 路径跑全部 92 层。因此这个结果是「92 层主干上的融合收益」，不是 Step-5 原生配置的结果。

### 3.1 改了什么代码

均在 `vllm_ascend/models/step5/model.py`。

#### 3.1.1 `step5_add_rmsnorm_cast`（每层 2 次，共 184 次/步）

这个模型残差流是 FP32、norm 权重是 FP32、GEMM 输入是 BF16。原路径每处 norm 是 3 个 kernel 外加 FFN 末尾一次 `.to(float32)`，中间要落 FP32 的加法结果和 norm 结果：

```python
# 原代码（AscendStep5DecoderLayer.forward）
        hidden_states = self._add_for_residual(hidden_states, residual)     # x.float() + residual.float()
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)         # npu_gemma_rms_norm（FP32）
        hidden_states = self._cast_for_param_op(hidden_states)               # .to(bfloat16)
```

改成 1 个融合函数，一次算完并返回两个结果：

```python
@local_inductor_compile("step5_add_rmsnorm_cast")
def _step5_add_rmsnorm_cast(x, residual, weight, eps):
    res = x.float() + residual.float()
    var = res.pow(2).mean(dim=-1, keepdim=True)
    normed = res * torch.rsqrt(var + eps) * (weight + 1.0)      # zero-centered RMSNorm 用 (w + 1)
    return normed.to(torch.bfloat16), res


@local_inductor_compile("step5_add_rmsnorm_cast")               # 第 0 层没有残差可加
def _step5_rmsnorm_cast(x, weight, eps):
    compute = x.float()
    var = compute.pow(2).mean(dim=-1, keepdim=True)
    normed = compute * torch.rsqrt(var + eps) * (weight + 1.0)
    return normed.to(torch.bfloat16)
```

调用点只在 `fp32_residual_connection`、`zero_centered`、权重为 FP32 时启用，其余走原路径：

```python
    def _use_fused_norm_cast(self, norm) -> bool:
        return (
            is_local_inductor_enabled("step5_add_rmsnorm_cast")
            and self.fp32_residual_connection
            and getattr(norm, "zero_centered", False)
            and norm.weight.dtype == torch.float32
        )

    # forward() 内，两处 norm 写法相同：
        if self._use_fused_norm_cast(self.post_attention_layernorm):
            hidden_states, residual = _step5_add_rmsnorm_cast(
                hidden_states, residual,
                self.post_attention_layernorm.weight,
                self.post_attention_layernorm.variance_epsilon,
            )
        else:
            hidden_states = self._add_for_residual(hidden_states, residual)
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = self._cast_for_param_op(hidden_states)
```

**这一处改动不只是加装饰器**：`_forward_ffn` 末尾的 `.to(float32)` 也跳过了，因为 FFN 输出可以直接进下一层的融合 norm（里面会 `.float()`）。FP32 加法仍然在融合函数里做，数值等价；但如果以后只启用其中一部分，或者改了调用顺序，这里会出错。

```diff
     def _forward_ffn(self, hidden_states, padding=None):
         if self.use_moe:
             ffn_output = self.moe(hidden_states, input_is_sequence_parallel=self.use_sequence_parallel)
             if self.moe.experts.moe_config.is_sequence_parallel:
                 return ffn_output
+            if is_local_inductor_enabled("step5_add_rmsnorm_cast") and self.fp32_residual_connection:
+                return ffn_output
             return self._cast_for_residual(ffn_output)
```

#### 3.1.2 `step5_attn_gate_mul`（每层 1 次，共 92 次/步，本次新发现）

注意力输出按 head 乘一个 sigmoid 门，作用在 `[T, 64/TP, 192]` 上。`AscendStep5DSAAttention` 和 `AscendStep5Attention` 两个调用点写法相同：

```python
@local_inductor_compile("step5_attn_gate_mul")
def _step5_attn_gate_mul(attn_output, gate):
    return attn_output * gate.unsqueeze(-1).sigmoid()
```

```diff
-            attn_output = (
-                attn_output.view(num_tokens, self.num_heads, self.head_dim) * gate.unsqueeze(-1).sigmoid()
+            attn_output = _step5_attn_gate_mul(
+                attn_output.view(num_tokens, self.num_heads, self.head_dim), gate,
             ).view(num_tokens, -1)
```

这个函数的输出和 eager 不逐位一致（20.8% 的元素差 1 个 bf16 尾数位，原因见 6.3 节）。Norm 链的两个函数和基线用的 `npu_gemma_rms_norm` 相比：fp32 残差流逐位一致，norm 输出有约 0.0006% 的元素差 1 个 bf16 尾数位（6.3 节）。

#### 3.1.3 `vocab_mask`（TP=2）

与 2.1.4 同一份代码，TP=2 时每次前向 1 次。

### 3.2 怎么测的

- 启动参数：`--tensor-parallel-size 2 --max-model-len 8192 --max-num-seqs 64 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.88 --compilation-config '{"max_cudagraph_capture_size":128}' --trust-remote-code --language-model-only --no-enable-prefix-caching --hf-overrides '{"text_config":{"sparse_config":{"enabled":false}}}'`
- 负载与 ABAB 流程同 2.2。
- 开启：`VLLM_ASCEND_LOCAL_INDUCTOR=step5_add_rmsnorm_cast,step5_attn_gate_mul,vocab_mask`。

### 3.3 结果

0 编译错误，0 请求失败。缓存里 Norm 融合 kernel 有 71 个二进制（候选源码 100 个，29 个在编译期被拒），注意力门控 6 个，`vocab_mask` 9 个。

| 负载 | 基线吞吐 (R1 / R2) | 局部 Inductor 吞吐 (R1 / R2) | **吞吐加速比** | 基线 TPOT (R1 / R2) | 局部 Inductor TPOT (R1 / R2) | **TPOT 加速比** | **TTFT 加速比** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qps8_512_256` | 756.62 / 779.19 | 807.24 / 808.82 | **1.052x** | 61.31 / 59.05 ms | 56.41 / 55.61 ms | **1.074x** | **1.349x** |
| `qps16_512_256` | 754.45 / 795.33 | 833.70 / 816.92 | **1.065x** | 61.07 / 57.90 ms | 55.29 / 56.82 ms | **1.061x** | **1.123x** |
| `inf_c32_1024_256` | 549.10 / 556.09 | 586.24 / 585.68 | **1.060x** | 49.02 / 50.23 ms | 47.37 / 47.45 ms | **1.047x** | **1.150x** |

- 吞吐 +5.2% ~ +6.5%，每 token 快约 3–4 ms。
- 启动：冷启动 264.1 s vs 178.1 s（+86 s）；热缓存启动 140.0 s vs 142.0 s，与基线持平。
- **未做端到端的精度对比**：`top16e` 是剪枝权重，加上关了 `sparse_config`，基线本身的贪心输出就是重复文本（`' LLm decoding = LLm decoding = ...'`），两边都无法作为精度依据。本实验只能说明性能收益。函数级的数值对比做了（见 6.3 节）：Norm 链的两个函数和基线的 `npu_gemma_rms_norm` 比，fp32 残差流逐位一致，norm 输出约 0.0006% 的元素差 1 个 bf16 尾数位（T=16 的样本里没有）；`step5_attn_gate_mul` 有 20.8% 的元素与 eager 差 1 个 bf16 尾数位。端到端的贪心输出：基线和候选的 3 条 sanity 输出互不相同（3.4 节）。

**对结果的分析**：

- **收益比 Kimi 小一半（5% ~ 6.5% vs 11%）。** 3.5 节的 trace 给出了直接原因：Step-5 的时间有 61.5% 在两个 GEMM 算子里（`GroupedMatmul` 1075 ms + `MatMulV3` 971 ms），还有 17.4% 在 attention 相关的两个融合 kernel 里，这些都不受影响；能省的只有 Norm 链和门控那 288 ms。Kimi 的 GEMM 占比相近，但它的 SituGLU 一个函数就占了计算时间的 16%。
- **TTFT 的提升比吞吐大得多（12% ~ 35% vs 5%）。** 尤其 `qps8` 的 TTFT 快了 35%，而 TPOT 只快 7.4%。Kimi 也有同样的现象（TTFT +14% vs 吞吐 +11%），原因一样：Norm 链的耗时和 token 数成正比，prefill 一次几百个 token，融合省下的访存时间在 prefill 阶段比 decode 阶段多得多。Step-5 的差距比 Kimi 更大，为什么更大没有数据能说明。
- **两轮之间 `qps16` 有点波动**（基线 754 vs 795，候选 834 vs 817），但两轮都是候选更快，方向一致。另外两档两轮很稳。
- **冷启动多 86 s，比 Kimi 的 16 s 长。原因是自动调优。** Norm 融合 kernel 带一个 4096 宽的归约，`triton_experimental` 后端给它搜了 50 个分块配置（两个 Norm 函数各 50 个，缓存里 100 个候选源码、71 个编出了二进制，分块常量是 128 / 256 / 512 / 1024 / 2048）。这 71 个产物的修改时间都在第 1 轮冷启动的两分钟内；热启动命中缓存不重搜，所以和基线持平。不是按 capture 档位重编——token 数 T 是运行时参数（kernel 签名里的 `%x0numel`）。Kimi 的 SituGLU 是纯逐元素、没有归约，只搜出 8 个产物，所以只多 16 s。关掉或收窄自动调优能省多少冷启动，没有做实验。

### 3.4 消融：只开 Norm 链；以及这个实验的局限

`VLLM_ASCEND_LOCAL_INDUCTOR=step5_add_rmsnorm_cast`（只开 Norm 链那两个函数，不开门控和 `vocab_mask`），其余配置同 3.2，两轮 ABAB，`npu_run` 记录 `exclusive=1`，0 编译错误。缓存里只有 Norm 融合 kernel（71 个二进制、100 个候选源码），没有门控和 `vocab_mask` 的。

| 负载 | 基线吞吐 (R1 / R2) | 只开 Norm 链吞吐 (R1 / R2) | **吞吐加速比** | 基线 TPOT (R1 / R2) | 只开 Norm 链 TPOT (R1 / R2) | **TPOT 加速比** | **TTFT 加速比** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qps8_512_256` | 777.72 / 775.87 | 806.63 / 807.39 | **1.037x / 1.041x** | 59.27 / 59.60 ms | 56.33 / 55.95 ms | **1.052x / 1.065x** | **1.086x / 1.262x** |
| `qps16_512_256` | 793.38 / 795.30 | 818.22 / 814.92 | **1.031x / 1.025x** | 58.15 / 57.54 ms | 56.53 / 56.61 ms | **1.029x / 1.016x** | **1.037x / 1.039x** |
| `inf_c32_1024_256` | 556.21 / 551.89 | 583.71 / 582.14 | **1.049x / 1.055x** | 50.16 / 50.51 ms | 47.60 / 47.71 ms | **1.054x / 1.059x** | **1.021x / 1.030x** |

启动：冷 256.1 s（基线 192.1 s，多 64 s），热缓存 140.0 s。

**和三个函数全开时放在一起看**（两轮的候选吞吐）：

| 负载 | 三个全开 | 只开 Norm 链 | 差 |
|---|---:|---:|---:|
| `qps8_512_256` | 807.24 / 808.82 | 806.63 / 807.39 | 只开 Norm 链低 0.1% ~ 0.2% |
| `qps16_512_256` | 833.70 / 816.92 | 818.22 / 814.92 | 两轮有重叠，分不出 |
| `inf_c32_1024_256` | 586.24 / 585.68 | 583.71 / 582.14 | 只开 Norm 链低 0.4% ~ 0.6% |

**分析**：

- **只开 Norm 链，吞吐 +2.5% ~ +5.5%，两轮都成立。** 这次两轮的基线很稳（三档各自两轮相差不到 0.8%），候选也稳。
- **门控那个函数端到端测不出。** 只开 Norm 链的候选吞吐和三个全开时基本相同。3.3 节「三个全开 1.052x ~ 1.065x」比这里的 1.025x ~ 1.055x 高，是因为那次的基线偏低（`qps8` 第一轮 756.62、`qps16` 第一轮 754.45），不是门控的作用；trace 里门控也只省 8.6 ms，占融合省下时间的 8%。
- **所以 Step-5 建议只开 `step5_add_rmsnorm_cast`。** 收益一样，少一个 20.8% 元素与 eager 不同的函数（6.3 节）。
- **贪心输出：基线和候选的 3 条 sanity 输出互不相同，两个实验都是 0/3 一致。** 同一配置的两轮输出则完全相同（基线两轮 3/3，候选两轮 3/3），说明单次运行内部是确定的，差异来自计算本身。只开 Norm 链时 Norm 输出和基线差 0.0006% 的元素（6.3 节），92 层累积之后输出走到了另一条路上。这个剪裁模型的输出本身是退化文本（基线是 `' LLm decoding = LLm decoding = ...'`，候选是 `' the second memory bandwidth matters of the second...'`），两边都不能当精度依据，但「开了 Norm 链，贪心输出会变」这件事是确定的。

**这个实验的局限**：

- **不是 Step-5 的原生配置。** 关掉 `sparse_config` 之后，23 层 full-attention 层走的是标准 GQA。在原生配置下这个融合能拿到多少收益，本实验回答不了——原因见 3.6 节。
- **Norm 链的收益没有在原生配置下验证，精度也没有在正常权重上验证。** 输出对比只能说明「有差异」，不能说明「变好还是变坏」。
- **`_forward_ffn` 的改动改变了数据流**（跳过一次 `.to(float32)`，见 3.1.1）。数值上等价，但如果把这个改动单独拿出来用、不同时启用融合 norm，残差流的 dtype 会错。

### 3.5 Kernel 级 profiling

16 个请求 × 1601 token 输入 × 24 token 输出（合成 prompt，400 个 `w{i}x{j}` 形式的词，每个词切成 4 个 token），`msprof` 导出 Rank 0。这个窗口是 prefill 和 decode 混合的（31 个前向步，其中 prefill 按 `max_num_batched_tokens=4096` 分块），不是纯 decode。

| 被融合的函数 | 原来的 kernel | 原耗时 | 融合后 kernel | 融合后耗时 | 净变化 |
|---|---|---|---:|---|---:|
| `step5_add_rmsnorm_cast`（184 次/步） | `Add` + `Adds` + `RmsNorm` + `Cast` 的一部分 | 79.46 + 11.64 + 57.96 + 一部分 Cast | `triton_unk_fused__to_copy_add_mean_mul_pow_rsqrt_0` | 103.37 ms（5,704 次） | **-103.7 ms** |
| `step5_attn_gate_mul`（92 次/步） | `Mul` + `Sigmoid` | 31.37 + 8.90 | `triton_unk_fused_mul_sigmoid_unsqueeze_0` | 31.72 ms（2,852 次） | **-8.6 ms** |
| `vocab_mask` | `Ge` / `Lt` / `And` 等 | 可忽略 | `triton_unk_fused_bitwise_and_bitwise_not_ge_lt_mul_sub_0` | 0.07 ms（30 次） | 可忽略 |

`Add`、`Adds`、`RmsNorm` 三个算子基本被完全消除（5,704 → 31 次，剩下的是模型首尾两处不走融合的 norm）。`Cast` 从 98.63 ms 降到 26.41 ms，但剩下的 26 ms 不是 Norm 链的，是别处的 cast，拆不出来。

**总体**：计算 kernel 数 89,689 → 63,861（-28.8%），计算总耗时 3.326 s → 3.190 s（**-136 ms，-4.1%**），窗口 4.283 s → 4.294 s（没变，这个窗口里通信和调度间隙占了大头）。

**分析**：

- **时间都在哪。** 基线的 3.326 s 里：`GroupedMatmul` 32%、`MatMulV3` 29%、`_split_qkv_norm_rope_192_kernel` 9.3%、`FusedInferAttentionScore` 8.1%、`_swiglustep_kernel` 3.9%、MoE 路由和重排 5.7%。前五项加起来 82%，全是有专用实现的算子。其中 `_split_qkv_norm_rope_192_kernel` 虽然已经是融合 kernel，解码时的耗时却不正常，见 3.7 节。
- **Norm 链占计算时间 8.7%，融合后还剩 3.1%。** 这是 Step-5 和 Kimi 最本质的差别：Kimi 的 SituGLU 一个函数占 16%，融合后剩 1.6%；Step-5 的 Norm 链只占 8.7%。能省的上限就在那，所以端到端是 5% 而不是 11%。
- **Norm 链和 AttnGate 的贡献比是 12 : 1。** 微基准估的是 7 : 1；trace 是逐步的实际耗时，给出的 Norm 占比更高。AttnGate 融合前后只差 8.6 ms——它的 eager 版本本来就只有 40 ms，融合 kernel 自己就要 31.7 ms，省不了多少。这个函数单独拿出来不值得做。
- **`_swiglustep_kernel` 129 ms 是 MoE 的 SwiGLU，已经是 Triton 融合的**（`AscendSwigluStepAndMul`），不是候选。
- **`FusedInferAttentionScore` 269 ms 是关掉 `sparse_config` 之后的 GQA attention。** 原生配置下这 23 层走 GBSA，耗时不同。但 `GroupedMatmul`、`MatMulV3`、`_swiglustep_kernel`、MoE 路由、Norm 这些在原生配置下不变，它们的占比在原生配置下会**更高**（因为 GQA attention 比 GBSA 慢）。
- **剩下没有可融合的东西。** 融合后的 trace 里，除上面列的专用算子外，最大的小算子是 `ForeachAddListV2`（29.9 ms，MoE 输出累加）、`TensorMove`（21.8 ms）、`ScatterPaKvCache`（21.6 ms）、`MoeGatingTopK`（19.4 ms），都是单次访存或已有专用实现。

**结论：Step-5 在这个配置下，按「每层跑 + 多步」的标准能找的只有 Norm 链一处，已经做了。** AttnGate 顺带做了但贡献很小。

### 3.6 为什么跑不了原生配置

Step-5 的全注意力层依赖 CANN 的 `GenericBlockSparseAttention`（GBSA）算子。查了 CANN 9.3.0-beta.1 的安装目录：

- GBSA 的内核源码（`opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/generic_block_sparse_attention/`）里写死了 `HEAD_DIM = 128U`，是常量不是参数。
- 编译好的 4 个 GBSA 内核，tilingKey 里 head_dim 那一位全是同一个值。
- 同目录下的 `block_sparse_attention` 和 `sparse_flash_attention` 支持多种 head_dim（tilingKey 里 head_dim 那一位有 3/4/5/6 几种取值），但接口不同，vllm-ascend 没有接。
- `/mnt/weight` 下 6 个 Step-5 权重全是 `head_dim=192`。

vllm-ascend 这边 `model.py:275` 接受 `head_dim in (128, 192)`，说明它是按 192 设计的。引入 Step-5 的 PR（vllm-ascend `#20946`）在描述里写了：验证用的私有镜像「运行时 `ascendc.py` 映射在重装原始 wheel 后本地恢复了，此环境调整未包含在 PR 中，也不是对其他 CANN 9.3 安装的通用兼容性声明」。vllm-ascend 仓库里也没有 Step-5 的端到端集成测试配置（`tests/SIT/.../Step/` 下只有 Step3.7）。

所以：**PR 作者的私有环境能跑，公开的 CANN 9.3.0-beta.1 + vllm-ascend `0e82ba342` 跑不了。** 要在原生配置下验证，需要 CANN 提供 192 的 GBSA 内核，或者 vllm-ascend 换用支持 192 的算子。

### 3.7 顺带发现：拆 QKV + Norm + RoPE 的 kernel 在解码时只有一个核在工作

这一条不是 Inductor 的融合点（它已经是一个写好的融合 Triton kernel），但它比这次融合掉的东西都大，记在这里。

每个 dense / 滑动窗口层在注意力之前调一次 `fused_qknorm_rope`（`vllm_ascend/ops/triton/step5/fused_qknorm_rope.py`），一个 kernel 里做完拆 QKV、q/k 的 RMSNorm、RoPE 和 V 的透传。把 trace 里这个 kernel（`_split_qkv_norm_rope_192_kernel`）的耗时按 token 数分组（`db_by_T.py`，T 取自紧挨在它前面的 QKV 投影 GEMM 的行数）：

| T | 次数 | 平均每次 |
|---:|---:|---:|
| 1 | 92 | 61.6 µs |
| 4 | 92 | 62.5 µs |
| 8 | 184 | 63.1 µs |
| 16 | 1,840 | 64.0 µs |
| 1604 | 92 | 139.2 µs |
| 3622 | 92 | 280.7 µs |
| 4096 | 460 | 281.2 µs |

从 1 个 token 到 16 个 token 都是 62–64 µs，和 token 数无关。原因在它的启动方式（`fused_qknorm_rope.py:189-190`）：

```python
    BLOCK_M = 16
    grid = (triton.cdiv(tokens, BLOCK_M),)
```

一个 program 处理 16 个 token，32 个 q 头和 2 个 kv 头（每个 kv 头同时处理 k 和 v 的透传）在 program 内部循环。T ≤ 16 时网格只有 1 个 program，整个 kernel 跑在一个 AI core 上。解码时（T=16）每层全部 kernel 约 336 µs，它一个占 19%；92 层每个解码步 5.9 ms。它也是整个窗口里第三大的 kernel（309 ms，占计算时间 9.3%），仅次于两类 GEMM。

**试过用 Inductor 重写，放弃了。** 把同样的计算写成纯 PyTorch（norm 之后先舍入到 bf16 再做旋转，按原 kernel 的约定）挂 Inductor，在单卡上按 profiler 统计的设备时间对比（`bench_qknorm_rope.py`，shape 同 TP=2：32 个 q 头、2 个 kv 头、头维 192、96 对旋转）：

| T | 原 Triton kernel（1 个 kernel） | Inductor 版（9 个 kernel） |
|---:|---:|---:|
| 1 | 57.4 µs | 13.7 µs |
| 16 | 59.6 µs | 19.3 µs |
| 64 | 60.1 µs | 26.5 µs |
| 128 | 60.3 µs | 31.8 µs |
| 256 | 60.5 µs | 40.7 µs |
| 512 | 61.1 µs | 58.0 µs |
| 1024 | 62.3 µs | 96.3 µs |
| 4096 | 268.0 µs | 404.6 µs |

- 解码（T ≤ 256）快 1.5–4 倍；T ≥ 1024 后反过来变慢（1.5 倍）。所以要同时保 prefill 速度只能按 token 数分流。
- 数值上不如原 kernel：和 float64 参考比，Inductor 版的相对误差是 2.7e-3，原 kernel 约 1e-5。原因是 6.3 节说的那件事——原 kernel 在 norm 之后先把结果舍入到 bf16 再做旋转，Inductor 把这次中间舍入丢了。
- 第一次微基准是逐个下发计时的，得到「Inductor 版慢 3 倍、183 µs 且不随 T 变」的结论。那是 10 个 kernel 的下发开销，不是设备时间；这个函数在图里回放时只有设备时间算数。**带多个 kernel 的候选做微基准要看设备时间。**

所以这件事对口的做法是改原 kernel 的网格（比如让头也占一维 program，T 很小时也有几十个 program 同时跑），数值不变、prefill 不受影响。但那是改一个已有的 Triton kernel，不属于这次 Inductor 实验，没有做。

按 T=16 算，如果这个 kernel 能降到和其他融合 kernel 一个量级（约 5 µs），每层每步省约 59 µs，92 层每个解码步省约 5.4 ms，约 16%。**这个数是算出来的，没有测。** 原生配置下 69 层滑动窗口层走这个 kernel，23 层全注意力层走 `AscendStep5DSAAttention` 的另一条路径，所以原生配置下的上限要乘 69/92。

Step-5 融合后剩下的两个 cast 也顺带对上了：`[T,8]` fp32 → bf16 是 MoE 的 top-k 权重（同 Kimi），`[T,4096]` bf16 → fp32 是路由 GEMM 的输入——`AscendStep5MoE.forward` 把 `hidden_states` 同时当作 `router_logits` 传给 runner（`model.py:886`，内部路由的 fp32 gate 要 fp32 输入）。解码时每层合计 4.9 µs，占每层 kernel 时间的 1.4%；两端都是自定义算子，同样融不掉。prefill 步里注意力输出之后还有两个 `TensorMove [T,32,192]`（每层 36 µs，占 0.5%），基线和候选里都有，不是这次改动引入的。

---

## 4. 只做了单算子微基准、没测端到端的函数

下面这些函数在单张卡上单独测过（捕获进 NPUGraph，100 次回放取稳态），全部 0 次 ACLNN 回退、融合成单 kernel。微基准的 shape 是按真实模型估的，不是从模型里抓的。

| 函数 | 代码位置 | 张量 | T=1 | T=8 | T=16 | T=64 | 与 eager 最大误差 |
|---|---|---|---:|---:|---:|---:|---:|
| `kimi_apply_situ`（见 2.1.1） | — | `[8T, 4096]` BF16 | 11.55x | 10.22x | 9.24x | 7.03x | 7.8e-3 |
| `clipped_swiglu`（Step-5 的 `SiluAndMulWithClamp` 回退路径） | 未挂到模型上 | `[8T, 3072]` | 5.14x | 6.30x | 5.72x | 4.14x | 0 |
| `dsv41_hc_collapse`（见第 5 章） | `models/deepseek_v41/model.py` | `[T, 4, 5120]` | 5.92x | 5.16x | 4.76x | 3.93x | 0 |
| `dsv4_hc_head_tail` | `models/deepseek_v4/model.py` | `[T, 4, 4096]` FP32 | 6.49x | 5.86x | 5.28x | 4.00x | 0 |
| `kimi_qpe_div_cast` | `attention/mla_v1.py` | `[T, 64, 64]` | 4.69x | 4.72x | 4.84x | 4.52x | 2.5e-1（大值处 1 ULP） |
| `vocab_mask`（见 2.1.4） | — | `[T]` int64 | 4.12x | 5.51x | 5.58x | 4.19x | 0 |
| `kda_cast_sigmoid`（见 2.1.3） | — | `[1, T, 64]` | 2.20x | 1.97x | 2.07x | 2.01x | 0 |

另外两个挂了装饰器但没测的：

```python
# vllm_ascend/models/step5/model.py —— 关闭 sparse_config 后这条路径不执行
@local_inductor_compile("step5_indexer_weight_scale")
def _step5_indexer_weight_scale(weights, scale):
    return weights.to(dtype=torch.float32) * scale

# vllm_ascend/models/glm5next/ops/kda.py —— 与上游 vllm/models/glm5next/common/kda.py 的 _cast_sigmoid 一致
@local_inductor_compile("glm5_kda_beta")
def _cast_sigmoid(x):
    return x.float().sigmoid()
```

**GLM-5.3：一开始以为跑不起来，实际是我漏了启动参数。** 量化版和 BF16 版两个剪裁版起初都在 `capture_model` 时报 `ValueError: Sparse MLA plan must contain 1024 int32 values, got 2048`（`vllm_ascend/attention/sfa_v1.py:154`）。查下来是两件事叠在一起：

- vllm-ascend 在 `sfa_v1.py:88` 把 SMLA plan 的缓冲写死成 1024（注释说是「算子的固定 [1024] 契约」），而 CANN 9.3.0-beta.1 的 `aclnnSparseFlashMlaMetadata` 在卡上实测**不管传什么参数都返回 2048**（batch 1–64、topk 512–2048、序列长度 512–65536、decode 和 prefill 都试过）。
- 但这段代码只在 **BF16 KV cache** 的路径上（`sfa_v1.py:1786`：`if qk_rope_head_dim == 0 and not enable_sparse_sfa_c8`）。vllm-ascend 自己的 GLM-5.3 集成测试配置（`tests/SIT/.../GLM-5.3-Flash-W8A8-MXFP8-A5-PD.yaml`）带的是 `--kv-cache-dtype fp8`，走 C8 量化算子，不经过它。我两次都是从 Kimi 的启动参数照搬的，漏了这个。

加上 `--kv-cache-dtype fp8` 后 BF16 剪裁版一次通过：启动 164 s，Breakable 图捕获正常，编译出 36 个 `triton_experimental` kernel。输出是乱码（`' világ stets Incorrect Nevilleеним hearts...'`），这是 5 层剪裁版权重本身的问题，只能看性能。

**GLM-5.3 的 trace（5 层剪裁版，TP=2，fp8 KV，16 请求 × 约 500 token × 24 输出）**：

| 被融合的函数 | 融合后 kernel | 融合后耗时 |
|---|---|---:|
| `glm5_kda_beta` | `triton_unk_fused__to_copy_sigmoid_0` | 0.06 ms（12 次） |
| `vocab_mask` | `triton_unk_fused_bitwise_and_bitwise_not_ge_lt_mul_sub_0` | 0.06 ms（26 次） |

两个加起来 0.12 ms，计算总时间 142 → 141 ms，没有变化。

时间在哪：`GroupedMatmul` 47 ms（33%）+ `MatMulV3` 44 ms（31%），合计 64%；`HcPre` + `HcPost` 9.4 ms；`KvQuantSparseFlashAttention` 4.5 ms；`RecurrentKda` + `ChunkKdaFwd` 8.8 ms。MoE 激活是 `SwiGlu`（融合算子，0.53 ms）。剩下的小算子最大的是 `Clamp_Slice` 2.0 ms、`Clamp_ClipByValueV2` 1.5 ms、`Mul` 1.3 ms，每类都不到计算时间的 1.5%。

**结论：GLM-5.3 上没有可做的点。** 这个窗口只有 27 个前向步（5 层剪裁版），绝对数字小，但算子结构清楚。没有做端到端 ABAB，理由同 DeepSeek。这次 `npu_run` 记录为 `shared`（运行中有外来进程上过卡），两侧的算子级数字一致，不影响结论。

---

## 5. 实验 3：DeepSeek-V4.1 —— `hc_collapse` 与 indexer weight scale

**模型**：`/mnt/weight/DeepSeek-V4.1-Flash-1017-2card-sim`，40 层，32 专家，FP8/FP4，含两张各 94 GB 的 Engram 表。DP2/EP2，`FULL_DECODE_ONLY`，capture 32。

**先决条件**：这个模型的 A5 packed cache 路径（`vllm_ascend/ops/packaged_attention.py:26`）要 `import ops.mixed_quant_sparse_flash_mla`，这是一个外部 DSL 包，`vllm-ascend/Dockerfile.a5:93` 里从华为云 Ascend 源装的两个 wheel：

```
cannbotdsl===0.6.0+g91e7c8f
cannbot-arena-net-ops===0.1.0
```

装之前报 `ModuleNotFoundError: No module named 'ops'`。用 `--no-deps` 装上后导入正常，`torch`/`torch_npu`/`triton` 版本未变。另外 Engram 表需要 `/dev/shm` 扩到 512G（容器默认 16G），跑完已恢复。

### 5.1 改了什么代码

```python
# vllm_ascend/models/deepseek_v41/model.py
# hc_collapse：把 4 路 Hyper-Connection 残差流按权重合并回单流，每次前向 1 次
@local_inductor_compile("dsv41_hc_collapse")
def _dsv41_hc_collapse(x, pre_mix):
    return (pre_mix.unsqueeze(-1) * x.float()).sum(-2).to(x.dtype)


# vllm_ascend/models/deepseek_v41/indexer.py
@local_inductor_compile("dsv41_indexer_weight_scale")
def _dsv41_scale_weights(w, scale):
    return w.float() * scale
```

### 5.2 结果：只做了 kernel 级 profiling

2 卡冒烟通过（启动 464 s，主要是首次从 NFS 读 Engram 表；每卡 22.4 GB；编译出 30 个 `triton_experimental` kernel）。并发 16 × 24 token 的 burst，`msprof` 导出 Rank 0：

| 被融合的函数 | 原来的 kernel | 原耗时 | 融合后 kernel | 融合后耗时 | 净变化 |
|---|---|---|---:|---|---:|
| `dsv41_indexer_weight_scale` | `aclnnMuls_MulAiCore_Mul` | 1.29 ms / 464 次 | `triton_unk_fused__to_copy_0` | 0.92 ms / 464 次 | -0.37 ms |
| `dsv41_hc_collapse` | `Cast` + `Mul` + `ReduceSum` | 无法单独拆出¹ | `triton_unk_fused__to_copy_mul_sum_unsqueeze_0` | 0.34 ms / 58 次 | 最多 -1.9 ms² |

¹ 基线里 `Cast` 从 11.76 ms 降到 9.89 ms（-1.87 ms），但 `Cast` 是通用算子，这个变化不全是 `hc_collapse` 的。
² 这是把 `Cast` 的减少全部算给它的上限。

计算 kernel 总数 106,584 → 105,833（-0.7%），计算总耗时 0.990 s → 0.960 s。两个函数加起来省的时间不超过 2 ms，占窗口不到 0.1%。

**分析**：

- **这个模型上没有找到值得融合的点。** 耗时排前面的全是专用算子：`QuantBatchMatmulV3`（189 ms）、`GroupedMatmul`（142 ms）、`HcPre` + `HcPost`（88 ms）、`MoeDistributeDispatch` + `Combine`（98 ms）、`DynamicMxQuant`（55 ms）、`mixed_quant_sparse_flash_mla`（38 ms）。这八项合计 609 ms，占计算时间的 62%。剩下的小算子里最大的是 `ForeachAddListV2`（12.8 ms）和 `Cast`（11.8 ms），都是单次访存，融不出东西。
- **和 Kimi 的对比说明了「每层跑」这个条件有多重要。** `hc_collapse` 的单算子融合比是 5.9x（T=16），张量是 `[T, 4, 5120]`，比 KDA beta 大得多；但它每次前向只跑 1 次，24 步总共 0.34 ms。SituGLU 的融合比是 9.2x，但它跑 92 层 × 24 步，融合后还有 39 ms。
- **没做端到端 ABAB。** 理由是不超过 2 ms 的差异端到端测不出来——Kimi 的 KDA beta 融合后还有 5.75 ms，消融出来都是 0。但这是判断，不是实测。如果要给这个结论加证据，跑一轮 ABAB 大约需要 25 分钟（启动慢，Engram 表要 3 分钟加载）。
- **这个 profile 只看了 Rank 0（DP2 的一个 rank）。** 两个 rank 的负载是均衡的，应该一致，但没检查。

### 5.3 DeepSeek-V4（非 V4.1）：`hc_head` 尾部

```python
# vllm_ascend/models/deepseek_v4/model.py —— hc_head 里 F.linear 之后的部分
@local_inductor_compile("dsv4_hc_head_tail")
def _dsv4_hc_head_tail(mixes, hc_scale, hc_base, x_fp32, hc_eps, out_dtype):
    pre = torch.sigmoid(mixes * hc_scale + hc_base) + hc_eps
    return torch.sum(pre.unsqueeze(-1) * x_fp32, dim=1).to(out_dtype)
```

**模型**：`/mnt/weight/DeepSeek-V4-Flash-FP8`，43 层，256 专家 top-6，FP8，149 GB，没有 Engram 表。DP4/EP4，`FULL_DECODE_ONLY`，capture 32，`--block-size 128 --kv-cache-dtype fp8`。4 卡。

**结果：和 V4.1 一样，没有值得做的点。**

32 个请求 × 约 500 token 输入 × 24 token 输出，并发 16，`msprof` 导出 Rank 0：

| 问题 | trace 里的答案 |
|---|---|
| MoE 的 SwiGLU 走哪条路径 | `SwigluGroupQuant`（5,074 次，30.1 ms，每次 5.9 µs）。激活和量化已经融成一个算子，**不是 eager，不是候选** |
| `hc_head_tail` 融合后 | 0.36 ms / 58 次（6.2 µs 一次），占计算时间 **0.024%** |
| 时间都花在哪 | 前 18 个算子占计算时间 90.2%。4 个 GEMM 类算子 658 ms（44%）；`Compressor` 88 ms、`HcPre` + `HcPost` 105 ms、`MixedQuantSparseFlashMla` 71 ms、MoE 分发 86 ms，全是专用实现 |
| 还剩什么小算子 | `Muls` + `FloorDiv` + `FloorMod` + `Neg` 合计约 25 ms（0.8%），位置都对上了，见下表之后 |

**剩下的小算子是什么**（`db_shapes_compact.py`，按 shape 对回代码）：

| kernel | shape | 次数规律 | 来源 |
|---|---|---|---|
| `FloorDiv` / `FloorMod` | int32，1–8 个元素 | 每步若干净次，元素数等于请求数 | `vllm_ascend/attention/dsa_v1.py:2008-2009`（`AscendDSAIndexerMetadataBuilder._build_qli_metadata`）的 `seq_lens // 4` 和 `seq_lens % 4`，注意力 metadata 构造，在图外 |
| `Neg` | `[T,1,1,64]` fp32 | 每层每步一次 | RoPE 旋转里的取负 |
| `Muls` | `[T,128]` / `[T,64]` bf16 | 约为每层每步一次的一半 | 没有追到具体行 |

这四类不能按「各约 2,537 次 = 43 层 × 59 步」估算：按 shape 看，2,537 那个次数只对 `Neg` 成立，整除和取余是每步几次的小张量。四类合计占 0.8%，没有可融的链。

**关于「窗口变长 5%」**：基线窗口 3.015 s、局部 Inductor 3.167 s。这个差别**不能当作「融合让它变慢」**，原因是两个窗口里完成的工作量不一样：基线做了 2,279 次 MoE dispatch，候选只做了 2,193 次（差 3.8%），`comm` 也从 0.149 s 跳到 0.226 s（+52%）。32 个请求并发 16 的 burst，哪一步落在 profiler 窗口里有随机性。

但反过来我也**不能声称「没有变慢」**——这需要端到端 ABAB，没做。能确定的只有：`hc_head_tail` 融合后只有 0.36 ms，它不可能造成 150 ms 的差别。

**没做端到端 ABAB**。理由和 V4.1 相同：占计算时间 0.024% 的函数，端到端测不出来。

**代码扫描留下的一个疑问，这里有了答案**：第 6 章写过「DeepSeek-V4 的 MoE 路由专家走 `moe_mlp.py` 的 `swiglu_limit > 0` 分支（`clamp_` × 2 + `npu_swiglu`）还是 MegaMoE，取决于运行时配置，从代码读不出来」。trace 里没有 `clamp` 和 `npu_swiglu`，只有 `SwigluGroupQuant`，说明走的是融合算子。shared expert 的激活也在这 5,074 次里（43 层 × 约 58 步 + shared），没有单独的 eager `clamp` 出现。

### 5.4 DeepSeek 系列的结论

V4.1 和 V4 两个模型都采了 trace，结论一致：**按局部 Inductor 的选点标准，没有值得做的点。** 调研文档把 `hc_collapse` / `hc_head` 列为 P0-性能验证，实测它们各占计算时间的 0.02%——融合比 5.9x 是真的，但每次前向只跑一次。

两个模型的共同点是时间高度集中在专用算子上（前 8 个算子占 62%，前 18 个占 90%），剩下的小算子是注意力 metadata 构造里的整除和取余、RoPE 里的取负，合计不到计算时间的 1%。DeepSeek 系列的适配比 Kimi 和 Step-5 彻底得多，留给通用编译器的空间很小。

---

## 6. vLLM 上游的接入方式，以及怎么选点

### 6.1 vLLM 上游是怎么接入 torch.compile 的

这次实验里自己写的 `local_inductor_compile` 不是新做法，它对应的是上游 vLLM 已经有的做法。下面把上游在三个层面上接 `torch.compile` 的方式说清楚，再说 Breakable 和 NPU 平台各关掉了哪些，最后对上这次的做法。引用的都是容器里安装的 vLLM 0.33.0 的代码。

#### 6.1.1 第一层：整个模型

由启动参数 `-O` 控制：`optimization_level` 高于 `O0` 时取 `VLLM_COMPILE`，否则取 `NONE`（`vllm/config/vllm.py`）。`CompilationMode` 一共定义了四种（`vllm/config/compilation.py:37`）：

| `mode` | 含义 |
|---|---|
| 0 `NONE` | 不做 `torch.compile`，整个模型按 eager 跑 |
| 1 `STOCK_TORCH_COMPILE` | PyTorch 标准的 `torch.compile` 流程 |
| 2 `DYNAMO_TRACE_ONCE` | Dynamo 只追一次整图，去掉 guard 来避免重编译 |
| 3 `VLLM_COMPILE` | vLLM 自己的 Inductor 后端：带缓存、分段编译、按 shape 特化、自定义 pass。V1 引擎的默认值 |

配套有一个 `backend` 字段（`compilation.py:461`），留空时取 `current_platform.get_compile_backend()`（`vllm/config/vllm.py:1081`），而这个方法返回的就是平台常量 `simple_compile_backend`（`vllm/platforms/interface.py:254-256`，上游默认值 `"inductor"` 在 172 行）。

这一层还决定 `CustomOp` 的默认开关（`vllm/config/vllm.py`）：

```python
        if all(s not in self.compilation_config.custom_ops for s in ("all", "none")):
            if (
                self.compilation_config.backend == "inductor"
                and self.compilation_config.mode != CompilationMode.NONE
            ):
                self.compilation_config.custom_ops.append("none")
            else:
                self.compilation_config.custom_ops.append("all")
```

`custom_ops` 字段的注释（`compilation.py:480`）说明了意图：默认情况下，不用 Inductor 时所有自定义算子都开着；用 Inductor 时都关着，由 Inductor 给关掉的自定义算子生成融合的 Triton kernel。也就是整图编译开着的时候，上游让 `forward_native`（纯 PyTorch 写法）直接进整张图，和前后的算子一起融合；整图编译关着的时候，才用各平台手写的 kernel。

#### 6.1.2 第二层：`CustomOp` 的 `forward_native`

`CustomOp` 是上游给「同一个算子有多种实现」准备的基类（`vllm/model_executor/custom_op.py:102`）。子类写 `forward_native`（纯 PyTorch）和 `forward_cuda` 之类的平台实现，基类在构造时决定走哪一个：

```python
    # custom_op.py:172
    def dispatch_forward(self, compile_native: bool):
        ...
        enabled = self._enforce_enable or self.enabled()
        ...
        if not enabled:
            # Compile forward_native to avoid eager torch ops if inside
            # opaque torch custom op (e.g. fused_moe, unified_attention, etc.)
            return self.maybe_compile(self.forward_native, enable=compile_native)

        if current_platform.is_rocm():
            return self.forward_hip
        ...
        elif current_platform.is_out_of_tree():
            return self.forward_oot
        else:
            return self.forward_cuda

    # custom_op.py:207
    def maybe_compile(self, fn, *, enable: bool = True):
        """Compile fn if compilation enabled.
        Useful for CustomOp instances called from within a torch custom op,
        meaning the forward call is hidden from the model-level torch.compile.

        NOTE: this does not enable fusion across ops, so opaque custom ops
        should still be unwrapped wherever possible.
        """
        if not enable:
            return fn

        # Do not compile if global compilation disabled
        compilation_config = get_cached_compilation_config()
        if compilation_config.mode == CompilationMode.NONE:
            return fn

        # If eager backend is used, do not compile either
        if compilation_config.backend == "eager":
            return fn
        compile_options = maybe_disable_graph_partition(current_platform.simple_compile_backend)
        backend = current_platform.simple_compile_backend
        ...
        # dynamic=True to avoid recompilations
        return torch.compile(fn, dynamic=True, backend=backend, options=compile_options)
```

`compile_native=True` 的用途写在注释里：算子被关掉时走 `forward_native`；如果这个算子是在一个不透明的自定义算子内部被调用（比如 `fused_moe`、统一的 attention 算子内部），模型级的编译看不到它，那就单独把它的 `forward_native` 编译一遍，免得留下一串 eager 小算子。`vllm/model_executor/layers/activation.py` 里这样声明的有四个：`SiluAndMul`（128 行）、`SituAndMul`（176 行，Kimi 的 SituGLU）、`SiluAndMulWithClamp`（230 行）、`ReLUSquaredActivation`（659 行）。

它有三道闸，任何一道关着都不编译：算子是开着的（那就走平台实现）、`mode == NONE`、`backend == "eager"`。

#### 6.1.3 第三层：普通函数上的 `@torch.compile`（上游代码里叫 leaf）

这是和这次实验直接对应的做法：把一小段 eager 计算单独抽成函数，挂上

```python
@torch.compile(
    dynamic=True,
    backend=current_platform.simple_compile_backend,
    options=maybe_disable_graph_partition(current_platform.simple_compile_backend),
)
```

`maybe_disable_graph_partition`（`vllm/model_executor/utils.py:190`）只在 backend 是 `"inductor"` 且 PyTorch 不低于 2.9 时返回 `{"graph_partition": False}`，其他情况返回 `{}`。

上游为什么这么做，GLM-5.3 的代码里有现成的说明（`vllm/models/glm5next/common/attention.py:42-46`）：

```python
# Shared torch.compile config for the indexer's small-kernel leaves. The MLA
# indexer runs under breakable-CG (CompilationMode.NONE), which blocks FX-graph
# fusion of the surrounding eager ops; carving each cluster into its own
# @torch.compile leaf (backend==inductor) still fuses them. Matches the
# grouped_topk / _cast_sigmoid leaf pattern.
```

翻过来就是：Breakable 下整图编译是关的，周围那些 eager 算子没法靠整图融合；那就把每一簇小算子单独切成一个挂 `@torch.compile` 的叶子函数，照样能融。**所以「给小函数挂装饰器」正是上游为 Breakable 准备的接入方式**，这次实验做的就是这个。

上游现在用这个写法的地方（在 vllm 包里搜 `backend=current_platform.simple_compile_backend`，共 29 行：4 行在两个 `CustomOp` 基类里，其余都是下面这种叶子函数）：

| 位置 | 函数 | 融合什么 |
|---|---|---|
| `vllm/models/glm5next/common/kda.py:127` | `_cast_sigmoid` | `x.float().sigmoid()`，2 个 kernel 变 1 个 |
| `vllm/models/glm5next/common/attention.py:54 / 62 / 71` | `_fused_indexer_k_norm`、`_fused_indexer_weight_scale`、`_pad_indexer_heads` | indexer 里 fp32 cast + layer_norm + cast 回去（3 变 1）；权重缩放的两个乘法（2 变 1）；`new_zeros` + `cat`（2 变 1） |
| `vllm/model_executor/layers/fused_moe/router/grouped_topk_router.py:77` | `grouped_topk` | DeepSeek-V2 / V3 的分组路由 |
| `vllm/model_executor/layers/vocab_parallel_embedding.py:176` | `get_masked_input_and_mask` | 词表掩码的一串逐元素算子，注释写「会融成一个 kernel」 |
| `vllm/model_executor/layers/fused_moe/utils.py:584` | `_swiglu_limit_torch` | 带 limit 的 SwiGLU |
| `vllm/models/kimi_k3/nvidia/mla.py:121` | `_gate_sigmoid_mul` | `attn_out * gate.sigmoid()` |
| `vllm/utils/deep_gemm.py:1026` | `per_block_cast_to_fp8` | FP8 分块量化 |
| 其余 | `models/commandr.py`、`models/cohere2_moe.py`、`models/diffusion_gemma.py`、`models/parakeet.py`、`models/kimi_k25_vit.py`、`transformers_utils/processors/nano_nemotron_vl.py`、`v1/sample/ops/logprobs.py`、`v1/spec_decode/utils.py` | 多模态、采样、投机解码里的小计算 |

这些装饰器在模块导入时就生效，里面没有任何地方检查 `compilation_config`，所以不受 `mode` 影响——这是读代码得出的，GPU 上没有实测。能决定它们编译不编译的只有平台常量 `simple_compile_backend`。

#### 6.1.4 Breakable 关掉了什么，NPU 平台又关掉了什么

**Breakable**（`vllm/config/vllm.py:842`，`_maybe_enable_breakable_cudagraph`）：

```python
        enabled = is_breakable_cudagraph_enabled()
        if enabled:
            self.compilation_config.mode = CompilationMode.NONE
        return enabled
```

连锁反应：`mode = NONE` → `custom_ops` 默认变成 `"all"`（所有 `CustomOp` 开着，走平台实现）→ `maybe_compile` 在第一道闸就返回不编译的函数。所以 **Breakable 下第二层（`CustomOp(compile_native=True)`）在 GPU 上也是不工作的**，只剩第三层的叶子函数。

**NPU 平台**（`vllm_ascend/platform.py:134`）：

```python
    simple_compile_backend: str = "eager"  # Disable torch.compile()
```

这一行同时关掉两处：第三层叶子的 `backend` 变成 `"eager"`；`compilation_config.backend` 留空时取的也是它，于是 `maybe_compile` 的第二道闸也关着。今天在容器里实测（`cast_sigmoid_decorators.py`）：`current_platform` 是 `NPUPlatform`，`simple_compile_backend = 'eager'`，`maybe_disable_graph_partition('eager') = {}`。

**上游装饰器在 NPU 上是什么效果，实测过。** 上游 GLM 的 `_cast_sigmoid` 用的就是这种写法（`vllm/models/glm5next/common/kda.py:127`）：

```python
@torch.compile(
    dynamic=True,
    backend=current_platform.simple_compile_backend,
    options=maybe_disable_graph_partition(current_platform.simple_compile_backend),
)
def _cast_sigmoid(x: torch.Tensor) -> torch.Tensor:
    """Fuse the fp32 cast + sigmoid into one Inductor kernel."""
    return x.float().sigmoid()
```

它在 NPU 上等于 `torch.compile(backend="eager")`，不编译。同一份代码四种写法的实测（设备时间，每次）：

| 写法 | kernel 数 | `[1,16,24]` | `[1,16,64]` | `[1,64,64]` |
|---|---:|---:|---:|---:|
| 不加装饰器 | 2（`Cast` + `Sigmoid`） | 2.01 µs | 2.06 µs | 2.36 µs |
| 上游写法，原样 | 2（`Cast` + `Sigmoid`） | 1.99 µs | 2.07 µs | 2.36 µs |
| 上游写法，backend 换成 `"inductor"` | 1 | 0.77 µs | 0.91 µs | 1.08 µs |
| `local_inductor_compile` | 1 | 0.78 µs | 0.90 µs | 1.07 µs |

四种写法的输出都与 eager 逐位一致。后两种生成的是同一个 kernel（`triton_unk_fused__to_copy_sigmoid_0`），所以两种写法没有优劣，区别只在开关的范围：换平台常量是所有模型一起生效，`local_inductor_compile` 是按函数、按 tag 开关。

这个函数本身的收益很小：张量只有 T × 64 个元素，每个 KDA 层每个解码步跑一次，融合一次省约 1.2 µs。GLM-5.3-Flash 45 层版有 34 个 KDA 层，每个解码步最多省约 0.04 ms（按上表算的，没测端到端）；Kimi 上同一个函数的消融是 0.992x ~ 1.000x（2.4 节）。

把 Kimi 的 `SituAndMul` 走一遍这套逻辑，就能解释 2.5 节 trace 里那 12 个 eager 小算子：上游给它声明了 `compile_native=True`（`activation.py:176`），但 Breakable 的 `mode = NONE` 和 NPU 平台的 `"eager"` 让 `maybe_compile` 不编译（前者在 GPU 上也一样）；`custom_ops = all` 又让它作为「开着的算子」去走平台实现 `forward_oot`；NPU 平台没有给 `SituAndMul` 注册 OOT 子类，`forward_oot` 的默认实现就是 `forward_native`（`custom_op.py:167-170`）。所以它在 NPU 上一直是 eager，`simple_compile_backend` 这一个开关只是其中一环。

vllm-ascend 自己的 GLM KDA 实现是单独一份（`vllm_ascend/models/glm5next/ops/kda.py`），里面直接写 `raw_beta.float().sigmoid()`，没有上游这个叶子；MoE 路由用的也是 NPU 的 `MoeGatingTopK` 算子而不是上游的 `grouped_topk`。两边共用的只有 `get_masked_input_and_mask`（词表掩码，在 vLLM 的公共层里），对应这次实验里 `vocab_mask` 那个 tag。

#### 6.1.5 这次的做法和上游做法的对应关系

**产品里推广，有一个比逐个函数打补丁更根本的改法：把 `vllm_ascend/platform.py:134` 的 `simple_compile_backend` 从 `"eager"` 换成 `"inductor"`。** 那样上游的叶子函数（6.1.3 的表）不用改就会编译。但它管不到第二层：Breakable 下 `mode = NONE` 这道闸还在，`CustomOp(compile_native=True)` 仍然不编译，所以 `SituAndMul` 这类仍然要像 2.1.2 节那样在模型侧处理。这个改动这次没碰，原因在本节最后。

这次用的装饰器：

```python
def local_inductor_compile(name: str, *, dynamic=True, fullgraph=True, npu_backend="triton_experimental"):
    def decorator(fn):
        if not is_local_inductor_enabled(name):
            return fn
        return torch.compile(fn, backend="inductor", dynamic=dynamic, fullgraph=fullgraph,
                             options={"npu_backend": npu_backend})
    return decorator
```

和上游叶子写法的差别：

| | 上游叶子写法 | `local_inductor_compile` |
|---|---|---|
| 编译机制 | `torch.compile(dynamic=True, backend=..., options=...)` | 相同，多一个 `fullgraph=True` |
| backend | 平台常量 `simple_compile_backend`，NPU 上是 `"eager"` | 直接写 `"inductor"` |
| NPU 后端选项 | 不写，靠环境变量 `TORCHINDUCTOR_NPU_BACKEND` | 显式写 `options={"npu_backend": "triton_experimental"}` |
| 生效范围 | 所有引用这个常量的地方一起变 | 一个函数一个 tag，`VLLM_ASCEND_LOCAL_INDUCTOR` 按名字开，默认全关 |

关于 `npu_backend`：torch_npu 的 Inductor 有几套 NPU 后端，不指定时取环境变量 `TORCHINDUCTOR_NPU_BACKEND`，缺省是 `"default"`（旧后端；`torch_npu/_inductor/__init__.py:90`）。这个容器的 `env.sh` 把它默认设成 `triton_experimental`，所以上面表里「上游写法，backend 换成 `"inductor"`」那一行没有显式写选项，编出来的也是 Triton kernel；换一个没设这个环境变量的环境就不一定。装饰器里显式写上是为了不依赖环境。

把 `simple_compile_backend` 换成 `"inductor"` 的效果今天验证过（上表第三行）：和 `local_inductor_compile` 生成的是同一个 kernel。但那一行一改，6.1.3 表里的叶子会一起开始编译（`CustomOp` 那一层在 Breakable 下仍被 `mode = NONE` 挡着，不受影响），其中有 bf16 的乘加链——比如上游 Kimi-K3 的 `_gate_sigmoid_mul` 和 Step-5 的 `attn_gate_mul` 是同一个式子，后者在 6.3 节测出有 20.8% 的元素与 eager 差 1 位；任何一处编译失败也是所有模型一起受影响。所以这次实验选了按函数开关的做法，把那一行留作产品里推广时的方案，前提是 6.3 节的数值问题先有结论，并且逐个核对会被它打开的函数。

### 6.2 选点的三条标准

从三个模型的对照看，一个函数值不值得做局部 Inductor，看三条：

| 条件 | SituGLU（+11%） | Step-5 Norm + AttnGate（+5%，合并测） | KDA beta（0%） | `hc_collapse`（未测端到端） |
|---|---|---|---|---|
| 执行频率 | 92 层 × 2 处（MoE 路由专家 + shared expert） | 184 次 + 92 次 / 步 | 69 层 | 1 次 / 步 |
| 张量 | `[T×8, 6144]` | `[T, 4096]`、`[T, 32, 192]` | `[1, T, 24]` | `[T, 4, 5120]` |
| 原本 kernel 数 | 12 | 3–4 | 2 | 3 |
| 融合后单次耗时（trace 实测） | 8.8 µs / 7.6 µs | 18.1 µs / 11.1 µs¹ | 3.2 µs | 5.9 µs |
| 融合后在计算时间里的占比 | 1.6% | 4.2%¹ | — | — |

¹ Step-5 的窗口是 prefill + decode 混合，单次耗时含 prefill 步的大张量，和另外三列的纯 decode 不可比。

KDA beta 每层都跑、也有 2 个 kernel 可融，但张量太小，融合后一次只要 3 µs，69 层 × 24 步加起来才 5.75 ms。`hc_collapse` 张量不小、单算子融合比 5.9x，但每次前向只跑一次，24 步总共 0.34 ms。两者都省不出端到端能测出的时间。

Step-5 的两个函数，trace 里能分开看：Norm 链省 104 ms，AttnGate 只省 9 ms（它的 eager 版本本来就只有 40 ms）。AttnGate 这一类「2 个算子、小张量」的门控，不值得单独做。消融也确认了：只开 Norm 链，候选的吞吐和三个全开时相同（3.4 节）。

**三条里最硬的是执行频率。** 四个例子里，融合比从 2x 到 9x 都有，张量从 `[1, T, 24]` 到 `[T, 4, 5120]` 跨了三个数量级，但只有「每层跑」的两个测出了收益。原因是单个融合 kernel 的耗时下限由访存决定，再怎么融也省不到 0；只有执行的次数多，省下来的时间才会累积到毫秒级。

**所以找点的顺序应该是：先看每层执行的代码，再看里面有没有多步的逐元素或归约计算，最后才看张量大小。** 反过来——先按算子融合比排序——会把 `hc_collapse`（5.9x）排到 Norm 链（3.15x）前面，而实测后者有用前者没用。

按这个顺序，我把 `/mnt/weight` 下其他 Breakable 模型的代码扫了一遍（只读代码，没起服务）：

| 模型 | 扫到的情况 | 结论 |
|---|---|---|
| Qwen4Exp（Qwen3.8-Flash-Next，48 层） | Hyper-Connection 的 5 个小算子（`hc_gate_mix`、`hc_combine`、`grouped_gemma_rmsnorm` 等）在 `models/qwen4_exp/ops.py` 里是纯 PyTorch 写法，但 `model.py:30` 实际接进去的是 `ops/triton/qwen4_exp/hc.py` 里的手写 Triton kernel | 已有 Triton，不是候选 |
| MiniMax-M3.1-Flash（60 层） | 60 层里 3 层 dense、57 层 MoE。dense 层的 SwiGLU-OAI（`MiniMaxM3SwiGLUOAI`，A5 分支）是纯 eager，微基准 6x – 10x，但只有 3 层。MoE 用 `activation="swigluoai_uninterleave"`，走 MegaMoE，激活在算子内部做 | dense 太少，MoE 没有 Inductor 的空间 |
| HY4-Flash（42 层） | 上游 vLLM 的 `vllm/models/hy_v4/` 下只有 `nvidia/` 和 `amd/` 两个后端实现，`__init__.py` 写明只支持 NVIDIA 和 ROCm；注册表里只有 `HYV4ForCausalLM` 和 `HYV4MTPModel`，权重的架构 `HYV4FlashForConditionalGeneration` 没注册 | 没有 NPU 实现，跑不了 |
| GLM-5.3-Flash（5 层剪裁版） | 采了 trace（见第 4 章）：64% 在两个 GEMM 里，MoE 激活已是 `SwiGlu` 融合算子，KDA beta + vocab_mask 融合后合计 0.12 ms | 已采 trace，无候选 |
| DeepSeek-V4-Flash（43 层） | 激活是 `SiluAndMulWithClamp(10.0)`。MoE 路由专家和 shared expert 的激活在 trace 里都是 `SwigluGroupQuant`（激活 + 量化融合算子），没有 eager 的 `clamp` / `npu_swiglu` | 已采 trace，无候选，见 5.3 节 |

`DeviceOperator.clipped_swiglu` 有三份实现，按设备族分发。基础实现调 `npu_clipped_swiglu` 专用算子；`A5DeviceAdaptor` 和 310P 的是 7 个 eager 算子。A5 的硬件 profile 落在 `FP8_OPTIMIZED` 族，对应 `A5DeviceAdaptor`——**所以在 A5 上，凡是走 `AscendSiluAndMulWithClamp` 的地方（dense MLP、shared expert），clipped SwiGLU 是 eager 的。** 单算子微基准里 `clipped_swiglu` 5x – 6x 就是它。但 MoE 路由专家不走这条，走的是 `moe_mlp.py` 那两个分支。

给 `AscendSiluAndMulWithClamp.forward_oot` 加 tag 为 `clipped_swiglu` 的融合分支（`_clipped_swiglu_fused`）也量过，数值上与 eager 只有十几个元素差 1 位（6.3 节）；这段试验代码没有保留。用 trace 核对后，确认走这条 eager 路径的只有 GLM-5.3 的 dense 层；DeepSeek-V4 的 shared expert 不走（激活在 `SwigluGroupQuant` 里，5.3 节），所以它在这一项上没有收益。从代码看到「构造了某个类」不等于运行时走它的那条 forward，量化配置会把激活合进融合算子；打补丁前要先在 trace 里找这条路径的算子（这里是 `Clamp` 和 `Sigmoid` 的调用次数）。

**另一条限制：Inductor 处理 stride-2 切片很差。** `x[..., ::2]` 这种交错切分，Inductor 生成的 kernel 会把整行 3072 个元素作为一个 tile、一次处理 16 行，在 64 宽的向量单元上效率极低。微基准里这个模式比 eager 慢 2 – 20 倍（MiniMax 的 interleaved 变体）。所以候选函数在端到端之前一定要先跑单算子微基准，不然会把「Inductor 不适合这个函数」误判成「不适合这个模型」。

其余还没扫的候选：
- **激活函数的 eager 回退路径。** vLLM 的 `vllm/model_executor/layers/activation.py` 里有 16 个 `CustomOp` 激活类。NPU 平台上 `SiluAndMul`（`npu_swiglu`）、`SwigluStepAndMul`（Triton）、`QuickGELU`（`npu_fast_gelu`）有专用实现；`SiluAndMulWithClamp` 在 A5 上是 eager；`SwigluOAIAndMul` 的 `AscendSwigluOAIAndMul` 直接调 `forward_native`，是 eager；`SituAndMul` 原本 eager，这次加了 `AscendSituAndMul`。剩下的 `XIELU`、`MulAndSilu`、`GELUTanh`、`ReLUSquaredActivation` 等是否有模型在用、是不是每层跑，没有查。
- **带 FP32 残差或 FP32 norm 的模型里的 add + norm + cast 链**（Step-5 这种配置）。
- 注意力输出门控（`attn_out * sigmoid(gate)`）：Step-5 测了。Kimi 的 MLA 层虽然有同样的数学，但走的是 `vllm_ascend/ops/triton/flash_attention_output` 里已有的 Triton kernel，不需要再做。

不值得优先的：每次前向只跑一次的收尾计算（`hc_collapse`、`hc_head`、最终 `norm`、`lm_head` 前的处理），以及只处理 `[T]` 或 `[T, H]` 小张量的索引计算（`vocab_mask`、KDA beta、各种 metadata 准备）。

### 6.3 Inductor 生成的 kernel 和 eager 的数值差在哪

这一节回答「融合之后数值和原来一样吗」。做法：每个函数从容器里的 vllm-ascend 源码原样取出来（去掉装饰器），同一份输入跑一遍 eager、一遍 `torch.compile(backend="inductor", dynamic=True, fullgraph=True, options={"npu_backend": "triton_experimental"})`，逐元素比较；另在 CPU 上用 float64 算一份参考。

**fp32 计算本身没有精度问题。** 把 `rsqrt`、`mean`、`mul`、`add`、`tanh`、`sigmoid`、`exp`、`div` 逐个单独编译（fp32 进、fp32 出），和 float64 比的相对误差：

| 计算 | eager | Inductor |
|---|---:|---:|
| `rsqrt(v)` | 4.0e-8 | 4.3e-8 |
| `mean(x², dim=-1)`（192 宽归约） | 5.1e-8 | 5.5e-8 |
| `a*b + c*d` | 2.1e-9 | 2.1e-9 |
| `tanh(x)` | 2.2e-8 | 3.5e-8 |
| `sigmoid(x)` | 3.8e-8 | 3.8e-8 |
| RMSNorm 一整步 `x * rsqrt(mean(x²)+eps) * (w+1)` | 5.8e-8 | 6.0e-8 |

**但融合 kernel 里不保留 bf16 的中间舍入。** 这是从一个反常现象查出来的：把 Step-5 的「Norm + RoPE」用 Inductor 重写（3.7 节），单独的 Norm 和单独的 RoPE 都和 float64 对得上，合在一个函数里就差了 2.7e-3。拆开看是两件事：

1. **显式写的 `x.to(bfloat16).float()` 在同一个 kernel 里成了空操作。** `x.to(bf16).float()` 这个函数，Inductor 输出的值根本不是 bf16 能表示的；后面接乘法、接求和，结果都等于「没舍入」的版本。fp16 同样。
2. **bf16 的小算子链在 kernel 里全程用 fp32 算，只在写回时舍入一次。** eager 是每个算子各舍入一次。

证据在生成的 Triton 代码里。`x.to(bf16).float() * 0.5`（fp32 进、fp32 出）生成的 kernel，源节点是 `[to, float_1, mul]`：

```python
        tmp0 = tl.load(in_ptr0 + (x0), x0mask)
        tmp1 = tmp0.to(tl.float32)      # 这一行对应源码里的 .to(bf16)
        tmp2 = tmp1.to(tl.float32)      # 对应 .float()
        tmp3 = tl.full([1], 0.5, tl.float32)
        tmp4 = tmp2 * tmp3
```

`to` 节点的目标 dtype 应该是 `tl.bfloat16`，生成出来的是 `tl.float32`。bf16 链的例子是 Step-5 的注意力门控 `attn_output * gate.unsqueeze(-1).sigmoid()`，源节点 `[unsqueeze, sigmoid, mul]`：

```python
        tmp0 = tl.load(in_ptr0 + (...), x0mask & x1mask, eviction_policy='evict_last').to(tl.float32)
        tmp1 = tl.load(in_ptr1 + (x1), x1mask, eviction_policy='evict_last').to(tl.float32)
        tmp2 = tl.sigmoid(tmp1)
        tmp3 = tmp0 * tmp2
        tl.store(out_ptr0 + (...), tmp3, x0mask & x1mask)
```

两个 bf16 输入一进来就升到 fp32，sigmoid 和乘法之间没有回 bf16。

一组最小复现（`precision_downcast.py`，随机输入，eager 与 Inductor 逐位相同的元素比例）：

| 写法 | 逐位相同 |
|---|---:|
| `(x_f32).to(bf16)`，作为输出 | 100% |
| `(x_f32).to(bf16).float()` | 0.03% |
| `(x_f32).to(bf16).float() * 0.5` | 和「不舍入的 `x * 0.5`」100% 相同 |
| `y_bf16 * (x_f32).to(bf16)` | 75.0% |
| `(x_f32).to(fp16).float()` | 0.17% |
| `attn_bf16 * gate_bf16.sigmoid()` | 77.7% |
| `(x_f32).sigmoid().to(bf16)`，作为输出 | 100% |

只有直接作为输出（要写进 bf16 内存）的舍入会保留；被 kernel 内部后续计算消费的舍入都丢了。

**16 个融合函数逐个核对**（`fusion_points_equality.py`，输入是按真实 shape 造的随机数）：

| 融合函数 | 输出 dtype | 元素数 | 与 eager 不同 | 最大差值 |
|---|---|---:|---:|---:|
| Step-5 `add_rmsnorm_cast` | bf16 + fp32 | 131,072 | 0 | 0 |
| Step-5 `rmsnorm_cast`（无残差） | bf16 | 65,536 | 0 | 0 |
| **Step-5 `attn_gate_mul`** | bf16 | 98,304 | **20,442（20.8%）** | 1.56e-2 |
| Step-5 `indexer_weight_scale` | fp32 | 102,656 | 0 | 0 |
| Kimi `situ`（shared / dense，有 linear_beta） | bf16 | 65,536 | 1 | 4.9e-4 |
| Kimi `situ`（shared / dense，无 linear_beta） | bf16 | 65,536 | 1 | 1.5e-5 |
| Kimi `situ`（路由专家，有 / 无 linear_beta） | bf16 | 98,304 | 各 1 | 4.8e-7 |
| `clipped_swiglu` | bf16 | 196,608 | 12 | 1.25e-1 |
| Kimi `kda_beta`、GLM5 `kda_beta` | fp32 | 384 | 0 | 0 |
| `vocab_mask`（两个变体） | int64 + bool | 128 | 0 | 0 |
| DSv4.1 `hc_collapse` | bf16 | 32,768 | 0 | 0 |
| DSv4.1 `indexer_weight_scale` | fp32 | 1,024 | 0 | 0 |
| **DSv4 `hc_head_tail`** | bf16 | 32,768 | **11,596（35.4%）** | 6.25e-2 |

分三类（表里的「与 eager 不同」是和**同一份代码的 eager 版本**比；Step-5 的 Norm 链基线用的是另一个实现，单独比，见下一张表）：

- **逐位一致（9 个）。** 中间计算全是 fp32 或整型，只有最后一步转 bf16。
- **个位数到十几个元素差 1 个 bf16 尾数位（5 个：SituGLU 的四个变体和 `clipped_swiglu`）。** 它们的 `tanh` / `sigmoid` 的 fp32 结果和 aclnn 差最后几位（单独比 `tanh`：fp32 输出只有 61.9% 逐位相同），极少数刚好落在 bf16 舍入边界上的元素就差 1 位。
- **20% ~ 35% 的元素差 1 个 bf16 尾数位（`attn_gate_mul`、`hc_head_tail`）。** 两个都是 bf16 乘加链。Inductor 的结果少舍入两次、更接近 float64，但和 eager 不逐位一致。

**Step-5 的 Norm 链要单独比。** 它的基线不是同一份代码的 eager 版本，而是 `_add_for_residual`（`x.float() + residual.float()`）→ `AscendStep5RMSNorm` → `DeviceOperator.npu_gemma_rms_norm`（fp32 进、fp32 出）→ `.to(bfloat16)`，融合函数换掉的是这个专用算子。拿真实的这条路径和融合函数逐元素比（`step5_norm_vs_baseline.py`）：

| T | fp32 残差：不同元素 | norm 输出：不同元素 / 总数 | 最大差值 |
|---:|---:|---:|---:|
| 1 | 0 | 0 / 4,096 | 0 |
| 16 | 0 | 0 / 65,536 | 0 |
| 64 | 0 | 1 / 262,144 | 7.8e-3 |
| 512 | 0 | 12 / 2,097,152 | 7.8e-3 |
| 1604 | 0 | 37 / 6,569,984 | 7.8e-3 |
| 4096 | 0 | 98 / 16,777,216 | 1.6e-2 |

残差流逐位一致；norm 输出约 0.0006% 的元素差 1 个 bf16 尾数位（T=512 时两百多万个里 12 个），无残差的那个函数比例相同（T=512 时 10 个）。两者对 float64 的相对误差是同一水平（1.5e-5 对 1.4e-5），只是 4096 宽求和的次序或 `rsqrt` 的实现不同，落在 bf16 舍入边界上的极少数元素差了 1 位。所以 Norm 链的准确描述是「残差流逐位一致，norm 输出约 0.0006% 的元素差 1 位」，不是「与基线逐位一致」。

**这对这次的结果意味着什么**：

- Kimi 的 +11% 来自 SituGLU，它每次调用有个位数元素差 1 位，数值上与 eager 等价。两轮里那 1 条在第 44 个 token 后分叉的贪心输出，原因没有查；这种 1 位的差异累积几十层后让某个 token 的前两名翻转，是可能的解释之一，没有验证。
- Step-5 的 Norm 那两个函数：残差流逐位一致，norm 输出 0.0006% 的元素差 1 位（上一张表）；`attn_gate_mul` 有 20.8% 的元素差 1 位，而它在融合省下的时间里只占不到 8%。想把和基线的差异压到最小，就只开 `step5_add_rmsnorm_cast`（3.4 节），只开它时候选的吞吐和三个全开时相同；做不到完全逐位一致，除非保留 `npu_gemma_rms_norm` 不换。还要知道的一点是：只开 Norm 链，基线和候选的 3 条贪心 sanity 输出也互不相同（同一配置的两轮输出完全相同）。0.0006% 的差异在 92 层里累积之后足以改变输出；这个剪裁模型的输出本身是退化文本，不能据此判断是变好还是变坏。
- DeepSeek 的 `hc_head_tail` 本来就不值得用（占 0.02%），数值上也有差异。
- 这是 NPU Inductor 后端的行为，不是模型代码写错了。上游 CUDA 上的 Inductor 是逐算子保留 bf16 的——这是我的理解，这次没有在 GPU 上验证。算不算缺陷、要不要修，需要 torch_npu Inductor 的维护者判断。

### 6.4 这次用上的三个查 trace 的办法

导出的 msprof 库（`msprof_*.db`）除了按算子聚合，还能这样用（脚本都在 `server-scripts/20261204_breakable_local_inductor/`）：

| 想知道什么 | 怎么查 | 脚本 |
|---|---|---|
| 一个 kernel 在处理哪个张量 | `COMPUTE_TASK_INFO` 表有每个 kernel 的输入输出 shape、dtype、格式；和 `STRING_IDS` 关联后按 shape 分组 | `db_shapes_compact.py` |
| 一个 kernel 的耗时是不是不随 token 数下降 | 用紧挨在前面的 GEMM 的行数当 token 数，按 T 分组统计 | `db_by_T.py`、`db_scan_floor.py` |
| 一个 kernel 夹在哪两个算子之间 | 按时间顺序打印某个 kernel 前后 N 个 kernel | `db_sequence.py` |

「按 T 分组」是找到 3.7 节那个问题的办法。六份 trace 都用 T 最小对 T 最大扫了一遍：Step-5 的 `_split_qkv_norm_rope_192_kernel` 是其中绝对值最大的（T=1 时 61.6 µs，T=4096 时 281.5 µs）；比值超过 0.2 的还有 DeepSeek-V4.1 的 `TransposeQuantBatchMatMul`（18.3 对 85.8 µs）和 Kimi 的 `RecurrentKda`（10.0 对 11.1 µs），都小得多。这个扫法只比较了两档，T 最小那一档在有的 trace 里样本很少，只能当粗筛。

---

## 7. 按官方 PR 判据的精度校验

前面各章的精度判断用的是「函数级逐元素对比 + 几条贪心输出是否一致」。本章按 vllm-ascend 官方 PR 的判据衡量：**两个模型的融合都不满足官方判据**。本章先讲 Kimi-K3（7.3），再讲 Step-5-Preview（7.4），最后是两者共同的结论（7.5）；每张表都写明为什么做这个实验、结果说明什么。完整的逐条明细表、探针记录和分析见[20261206_Breakable局部Inductor精度校验与误差来源.md](20261206_Breakable局部Inductor精度校验与误差来源.md)。

### 7.1 判据与输入

判据来自官方 `tests/e2e/pull_request/utils.py` 的 `compare_logprobs()`：

- 采样：`temperature=0`、`top_p=1.0`、`top_k=0`、`logprobs=20`；
- 第 1 个 token（prefill 产生）：token id 必须相同，logprob 绝对差 ≤ 0.0689；
- 之后的 token（decode）：两边 token 相同就直接比 logprob，阈值 0.1378；token 不同时，基线那个 token 必须出现在候选的 top-20 里，且候选给它的 logprob 与基线之差 ≤ 0.1378。

实现与输入直接复用 `tests/benchmark/correctness.py`（用它的快照，未改动）。它的 `pr_rule_failure()` 把这套规则应用到**每一个生成位置**并返回第一个失败位置；官方原版只检查前 3 个 token。两种判定范围的结果下面都给出。

输入 8 条，分两组：

- **官方 4 条**（idx 0-3）：与官方 `utils.py:18-23` 的 `PROMPTS_SHORT` 一字不差（"Hello, my name is" 等）；
- **新增 4 条长文**（idx 4-7）：`correctness.py` 里的疫苗、个人信息、气候、印刷术，各 8 段加一个问题。

8 条输入的 token 数依次是 6、8、6、6、321、318、317、316。

### 7.2 配置与发送方式

启动参数与性能实验一致（同权重、同 TP、同 capture 档位，Step-5 同样关 `sparse_config`）。每次请求 `max_tokens=64`、`ignore_eos=True`，每个配置**自身重复生成 2 次**。

| 配置 | 含义 |
|---|---|
| `eager` | `enforce_eager=True`，完全不开图，官方判据的基线方式（仍是 vllm-ascend 的 NPU 实现，不是原生 PyTorch） |
| `graph_off` | Breakable 图 + 所有 tag 关（性能实验的基线） |
| `graph_off_b` | 与 `graph_off` 相同的配置再启动一次 |
| `graph_situ` | Breakable 图 + 只开 Kimi SituGLU |
| `graph_norm` | Breakable 图 + 只开 Step-5 Norm 链 |

**发送方式**：Kimi 的主结果是整批 8 条一起发（重复 2 次都逐 token 相同，所以差异不是采样随机性），另有一组逐条发送的采集。Step-5 只用逐条发送的结果——整批发送时同一条请求的结果会随同批的请求变化，原因见 7.4.1 节。

### 7.3 Kimi-K3

Kimi 分三步：按官方判据看结果（7.3.1），确认误差来源是不是 SituGLU 融合（7.3.2），量出融合函数本身差多少（7.3.3）。

#### 7.3.1 按官方判据的结果

**为什么做**：判断 SituGLU 融合后的输出分布是否满足官方判据。前三组对比各回答一个问题——图捕获本身改不改数值（`eager` vs `graph_off`，两者只差是否开图）；SituGLU 融合本身带来多大差别（`graph_off` vs `graph_situ`，两者只差融合是否开启）；按官方判据的整体判定（`eager` vs `graph_situ`）。第四组去掉「同批请求」这个因素，看融合的偏移是否还在。

**怎么做**：前三组整批 8 条一起发，64 个 token；第四组一次只发一条，16 个 token。

| 对比 | 发送方式 | 回答的问题 | 官方 4 条通过 | 新增 4 条通过 | 只查前 3 个 token 时通过 | token 序列完全相同 |
|---|---|---|---:|---:|---:|---:|
| `eager` vs `graph_off` | 整批 | 图捕获本身 | 2/4 | 4/4 | 7/8 | 7/8（其中 6 条的 logprob 差全为 0.0） |
| `graph_off` vs `graph_situ` | 整批 | SituGLU 融合本身 | 0/4 | 0/4 | 1/8 | 1/8 |
| `eager` vs `graph_situ` | 整批 | 整体判定 | 0/4 | 0/4 | 2/8 | 0/8 |
| `graph_off` vs `graph_situ` | 逐条，16 个 token | 去掉发送方式的影响 | 0/4 | 1/4 | 4/8 | 5/8 |

**结果说明什么**：

- **图捕获本身基本不改变数值**：8 条里 6 条 64 个 token 完全相同且 logprob 差为 0.0，只查前 3 个 token 时 7/8 通过。另外 2 条在 decode 位置超差，原因没有查；一个可能的原因是整批发送时两个实例的请求排批不同（7.4.1 节），因为 Step-5 上开图与不开图两种模式的 216 条结果逐字节相同。
- **SituGLU 融合不通过**：整批发送时 8 条全部超差，官方 4 条 0/4、新增 4 条 0/4；prefill logprob 差 0.07 ~ 0.24，prompt 0 第 1 个 token 就不同。「token 序列一致」不等于「logprob 达标」：prompt 1 的 64 个 token 完全一致，但 logprob 最大差 1.47。
- **偏移在一次前向里就产生**：第 1 个 token 的 top-20 logprob 平均差就有 0.11 ~ 0.29（最大 0.73）；在 token 序列保持一致的输入上，后续位置稳定在 0.11 ~ 0.40，不随步数放大。所以原因要到单次前向的计算里去找。
- **逐条发送时偏移变小但没有消失**：prefill logprob 差从整批的 0.19 ~ 0.24 降到 0.11 ~ 0.17，仍高于 0.0689。所以 Kimi 的不通过来自融合本身，不是发送方式造成的。
- **发送方式本身也会带来差别**：同一个配置（融合全关），整批 8 条和逐条发送两种方式下，prefill 第 1 个 token 的 logprob 平均差 0.067 ~ 0.135。它说明官方阈值对这类 MoE 模型非常苛刻，但不能用来证明融合的偏移是合理的；原因见 7.4.1 节。

#### 7.3.2 误差来源是不是 SituGLU 融合：消融

**为什么做**：偏移随着 SituGLU 融合出现，要从两个方向确认它是来源——关掉它，误差应当消失；只开一个不改变数值的函数，误差应当为零。另外 SituGLU 在 Kimi 里有两个执行位置（MoE 路由专家 `kimi_situ_moe`、shared expert + dense MLP `kimi_situ_shared`），要分别看各自的贡献，以及少融一处能不能减小偏移。

**怎么做**：基线都是 `graph_off`（整批发送、64 个 token，判据与 7.3.1 相同）。

| 配置 | 目的 | 官方 4 条通过 | 新增 4 条通过 | 只查前 3 个 token 时通过 | token 序列完全相同 | 各输入的平均 logprob 差 |
|---|---|---:|---:|---:|---:|---|
| 只开 `kimi_kda_beta` | 阴性对照：该函数与 eager 逐位一致，误差必须为 0 | 4/4 | 4/4 | 8/8 | 8/8 | 全为 0.0 |
| 只开 MoE 路由专家 | 这一处单独的贡献 | 1/4 | 0/4 | 3/8 | 2/8 | 0.089 ~ 0.253 |
| 只开 shared/dense | 这一处单独的贡献 | 0/4 | 0/4 | 1/8 | 3/8 | 0.127 ~ 0.204 |
| 两处都开 | 检验两处的贡献是否相加 | 1/4 | 0/4 | 2/8 | 1/8 | 0.049 ~ 0.202 |

**结果说明什么**：

- **误差确实来自 SituGLU。** 阴性对照恰好为 0，说明测量方法有分辨力，而且「融合」这个动作本身不带来误差；两处各自单独开启就产生与全开同量级的偏移。
- **两处一起开，偏移没有变大。** 所以「偏移随启用范围线性增长、少融几层就按比例减小」不成立，要消除偏移只能把 SituGLU 融合全部关闭。
- **端到端偏移不是「每处小差异简单相加」。** 一个合理的推断是存在放大并趋于饱和的机制；这个放大过程在 Step-5 上用探针看到了（7.4.1、7.4.3 节），Kimi 没有单独验证。

#### 7.3.3 SituGLU 融合函数本身差多少

**为什么做**：量出 eager 版本与融合版本的输出差多少，看这个差异能不能解释 0.1 ~ 0.3 的 logprob 偏移。

| 测法 | 为什么这样测 | 与 eager 不同的元素 | 每个不同的元素差多少 | 结果说明什么 |
|---|---|---|---|---|
| 随机合成输入：扫各种输入形状和数值分布（`situ_diff_scan.py`） | 先在单卡上直接比较两个版本的输出 | 0.001% ~ 0.015% | 1 个 bf16 尾数位 | 相对误差约 1e-5，解释不了 0.1 ~ 0.3 的偏移；随机输入低估了差异 |
| 真实前向：在开着融合的服务里，对每次 MoE 路由激活同时算 eager 版与融合版（`debug_situ_real.py`） | 用真实激活再量一次 | 0.105%（8,832 次调用、约 113 亿元素） | 1 个 bf16 尾数位 | 是随机输入的 7 ~ 100 倍。按每层约 1e-4 相对误差、93 层 × 2 处累积到 logits 约 1e-2，乘几十量级的 logits 就是 0.1 ~ 0.3 的 logprob 偏移，与实测一致 |

**结果说明什么**：量级自洽，但累积过程是按量级推算的，没有直接测量。融合 kernel 与 eager 不逐位一致的原因是 Inductor 的融合 kernel 不保留 bf16 的中间舍入（6.3 节）。

### 7.4 Step-5-Preview

Step-5 分三步：先说明整批发送的数据为什么不能用、结果为什么必须逐条发送（7.4.1），再给出按官方判据的结果（7.4.2），最后解释 Norm 链融合为什么改变输出（7.4.3）。

#### 7.4.1 前提：一条请求的结果取决于同批的请求

**为什么做**：Step-5 的整批发送采集里，同一个服务实例把同一批请求原样再发一次，`graph_off` 有 6 条输入的结果不同、`graph_norm` 有 2 条不同——而 `graph_off` 没有开任何融合。连逐位一致的 `vocab_mask` 单独开启，8 条里也只有 2 条的 token 完全相同。数据里有一个与融合无关的变化来源，在它弄明白之前无法比较两个配置。

**怎么做与结果**：

| 实验 | 为什么做 | 结果 | 说明什么 |
|---|---|---|---|
| 同一个离线引擎里只改「和哪些请求一起发」，每个请求集合重复 3 次；graph 模式和 eager 模式各跑一遍（`step5_composition.py`） | 两次重复之间代码、权重、请求内容都没变，可能变的只有引擎每一步把哪些请求排在一起 | 请求集合不变时结果逐位相同；两种模式的 216 条结果逐字节相同；同一条输入单独发与 8 条一起发相比，第 1 个 token 的 logprob 最多差 0.33，2 条输入的第 1 个 token 改变 | 变化来自「和谁同批」，不来自随机性，也不来自图捕获 |
| 单独测矩阵乘：行数不同时同一行的结果是否相同（`matmul_m_families.py` 等） | 请求排批改变的是每一步矩阵乘的行数 | 同一个 token 的结果随总行数变化，与行的位置无关；路由层（fp32，4096×16）在行数 132~1000 时与其余行数是两条执行路径，90.6% 的元素不同；专家层（bf16，4096×3072）在行数 ≤256 与 ≥260 时是两个不同的 kernel | 直接原因是矩阵乘库按行数选用不同的实现。`torch.use_deterministic_algorithms(True)` 和 `allow_hf32` 都不能消除它 |
| 探针记录每个 MoE 层的路由分数和选中的专家，比较单独发与同一步的记录（`step5_router_probe.py`） | 矩阵乘的差异很小，要弄清它怎样变成 0.33 的 logprob 差 | 第 3 层路由 logit 只差 0.0008 ~ 0.003；第 8、第 9 名专家分数接近的 token（分差 1.9e-5 ~ 6e-4）换了一个专家；最终 15%~32% 的「token × 层」专家集合不同 | 放大环节是路由的 top-8 专家选择：换了专家的 token 表示变了不少，后面各层的选择跟着变，注意力再把差别传给其他 token |

**结果说明什么**：整批发送时一条请求的结果取决于它和谁同批。这是平台性质，基线也一样有，与融合、开图无关。所以 Step-5 的对比必须逐条发送：一条请求的 prefill 步里只有它自己的 token，每个解码步只有 1 个 token。还没有弄清的两点：引擎为什么那样排批，是从两次运行推断的（请求到达晚于第一步开始就排到下一步），没有读调度器代码；8 条倒序发（总行数不变）也有 5 条结果不同，普通矩阵乘和 MoE 分组矩阵乘已排除，注意力等算子没有测。

#### 7.4.2 按官方判据的结果（逐条发送）

**为什么做**：固定每步的请求组成后，回答与 Kimi 相同的问题，并用同配置两次启动验证逐条发送确实可复现。

**怎么做**：四个独立启动的服务 `eager`、`graph_off`、`graph_off_b`（与 `graph_off` 相同的配置再启动一次）、`graph_norm`（只开 Norm 链）。每次只发一条，`max_tokens=64`，每条重复 2 次。

| 对比 | 回答的问题 | 官方 4 条通过 | 新增 4 条通过 | 只查前 3 个 token 时通过 | token 序列完全相同 |
|---|---|---:|---:|---:|---:|
| `graph_off` vs `graph_off_b` | 逐条发送的结果能否复现 | 4/4 | 4/4 | 8/8 | 8/8 |
| `eager` vs `graph_off` | 图捕获本身改不改数值 | 4/4 | 4/4 | 8/8 | 8/8 |
| `graph_off` vs `graph_norm` | Norm 链融合带来多大差别 | 0/4 | 0/4 | 0/8 | 2/8 |
| `eager` vs `graph_norm` | 整体判定 | 0/4 | 0/4 | 0/8 | 2/8 |

**结果说明什么**：逐条发送的结果可以复现；`eager`、`graph_off`、`graph_off_b` 三个服务的输出文件逐字节相同，所以**图捕获本身不改变数值**。Norm 链融合不通过：4 条输入的第 1 个 token 改变，另外 4 条第 1 个 token 不变但 logprob 差 0.091 ~ 0.254（阈值 0.0689）。

`graph_off vs graph_norm` 明细：

| 输入 | 组 | token 数 | 基线第 1 个 token（id，logprob，第 1、2 名分差） | 融合后第 1 个 token | token 相同到第几个 | 首个不通过位置与原因 |
|---|---|---:|---|---|---:|---|
| Hello, my name is | 官方 | 6 | 95，-2.0384，0.250 | 18，-2.1549，0.875 | 0 | 0，第 1 个 token 就不同 |
| The president of the United States is | 官方 | 8 | 270，-1.7039，1.250 | 270，-1.6125，0.938 | 30 | 0，prefill logprob 差 0.0913 / 0.0689 |
| The capital of France is | 官方 | 6 | 270，-2.5925，0.875 | 9375，-2.5838，1.000 | 0 | 0，第 1 个 token 就不同 |
| The future of AI is | 官方 | 6 | 3988，-1.7281，0.625 | 3988，-1.5864，0.750 | 64 | 0，prefill logprob 差 0.1417 / 0.0689 |
| 疫苗（长文） | 新增 | 321 | 3343，-1.4901，1.750 | 3343，-1.7444，1.000 | 2 | 0，prefill logprob 差 0.2543 / 0.0689 |
| 个人信息（长文） | 新增 | 318 | 3343，-3.3907，0.125 | 3355，-3.3447，0.125 | 0 | 0，第 1 个 token 就不同 |
| 气候（长文） | 新增 | 317 | 455，-3.0643，0.313 | 8787，-3.0349，0.063 | 0 | 0，第 1 个 token 就不同 |
| 印刷术（长文） | 新增 | 316 | 57384，-3.4920，0.125 | 57384，-3.3844，0.188 | 64 | 0，prefill logprob 差 0.1077 / 0.0689 |

4 条换了第 1 个 token 的输入里，基线的第 1 个 token 仍然在融合结果的 top-20 里，只是不再排第一。

#### 7.4.3 Norm 链融合为什么改变输出

**为什么做**：Norm 链融合的函数级差异只有「残差流逐位一致、norm 输出约 0.0006% 的元素差 1 个 bf16 尾数位」，却让 4 条输入换了第 1 个 token。

**怎么做与结果**：用同样的探针在只开 Norm 链的配置下采集（逐条发送），和不带融合的记录比较。融合作用在每一层，第一个 MoE 层的路由 logit 就差千分之一量级（第 3 层的最大差，"Hello, my name is" 是 0.0018，"印刷术" 是 0.0050）；短输入在第 10~23 层、长输入在第 3 层就有 token 换专家；最终 15%~32% 的「token × 层」专家集合不同。

**结果说明什么**：和 7.4.1 节请求排批变化时是同一个放大过程。所以在 Step-5 上任何不逐位一致的改动都会改变输出，不是这次融合特别差。

### 7.5 如何控制与验收

1. **融合本身**。Kimi 消除偏移只能整体关闭 SituGLU 融合，减少层数无效，代价是吞吐 +11% 的收益。Step-5 只能融合逐位一致的函数：它的路由对千分之一的差异就会换专家；Norm 链融合和门控函数融合都不满足，门控函数可以直接去掉（它端到端没有收益，见 3.4 节）。通用的一条是：含 `tanh` / `sigmoid` 的函数无法与 eager 逐位一致，若必须过官方 logprob 判据，这类函数不能融合；哪些函数逐位一致，以 6.3 节的核对表为筛选依据。
2. **测量方法**。做精度对比时一条一条发请求，或者用别的办法固定每步的请求组成（7.4.1 节）。混批发送时同一条请求的结果会随同批的请求变化，两次运行之间的差别不能算到被测改动上。
3. **平台层面**。矩阵乘库按行数选用不同的实现，从 PyTorch 这一层关不掉（7.4.1 节）；要彻底消除得从算子层面入手。
4. **验收**。官方的绝对 logprob 阈值验收不了这类 MoE 模型上任何不逐位一致的改动。应补任务集分数（GSM8K / MMLU）判断能力是否退化。

---

## 8. 后续可以做的

按价值排序：

1. **改 Step-5 拆 QKV + Norm + RoPE kernel 的网格**（3.7 节）。它不属于 Inductor 实验，但按计算是这次见到的最大一个收益（解码每步最多约 16%，没有测过）。做法是让头也占一维 program，改完先在单卡上看 T=16 和 T=4096 的设备时间，数值应当逐位不变，再跑 ABAB。要不要纳入这次的工作，需要先定。
2. **把「融合 kernel 不保留中间 bf16 舍入」交给 torch_npu Inductor 的维护者判断**（6.3 节）。在那之前不建议动 `simple_compile_backend` 开关。
3. **试 `simple_compile_backend` 开关**（上一条有结论之后）。6.1 节已经验证了把 backend 换成 `"inductor"` 之后单个函数能编出和 `local_inductor_compile` 相同的 kernel；这一步指的是真正把 `NPUPlatform.simple_compile_backend` 改掉之后，起一个模型看所有上游叶子一起编译时能不能起来、数值核对一遍。注意 Breakable 下它管不到 `CustomOp` 那一层，shared/dense 的 SituGLU 融合仍需要模型侧的处理（2.1.2 节）。
4. **给 Kimi 跑一次任务集精度**（MMLU / GSM8K）。目前只有 6 条贪心 prompt 的对比，1 条在第 44 个 token 后分叉。
5. Step-5 的原生配置要等 CANN 的 `GenericBlockSparseAttention` 出 192 的内核（见 3.6 节）。

**本环境跑不了的两个模型**：

| 模型 | 挡在哪 | 哪边的问题 |
|---|---|---|
| Step-5（原生配置） | GBSA 内核只有 `headDim=128`，权重是 192 | CANN |
| HY4-Flash | 上游只有 NVIDIA / AMD 两套实现 | vLLM 上游 |

GLM-5.3 不属于这一类：带上 `--kv-cache-dtype fp8` 就能跑（第 4 章）。

**启动参数以 vllm-ascend 自己的集成测试配置为准**：各模型的启动配置在 `tests/SIT/cases/models/configs/` 下。判断一个模型能不能跑，先查那里的启动参数，再怀疑版本配套。

---

## 9. 产物

- 脚本：`server-scripts/20261204_breakable_local_inductor/`（`verify_leaves.py` 单算子微基准、`apply_*_patches.py` 打补丁、`run_breakable_bench.py` ABAB 压测、`profile_breakable.py` profiling；查 trace 的 `db_shapes_compact.py` / `db_by_T.py` / `db_scan_floor.py` / `db_sequence.py`；数值核对的 `precision_inductor_fp32.py` / `precision_roundtrip.py` / `precision_downcast.py` / `fusion_points_equality.py` / `step5_norm_vs_baseline.py`；`cast_sigmoid_decorators.py` 是 6.1 节上游装饰器对比；`bench_qknorm_rope.py` 是 3.7 节的 Inductor 重写尝试）
- 原始数据：`server-results/breakable-local-inductor/20261204_a5-28-alt/`（各实验的 JSON、`analysis.txt`、`vllm_ascend_local_inductor.patch`；`r4/` 是 2.6、3.4、3.7、6.3 节的日志和小算子 shape 明细）
- 服务器：`work_local_inductor/results/`（`abab_*`、`ablation_*`、`profile_*`、`precision_inductor_fp32/`、`bench_qknorm_rope/`）
- 代码：只保留有收益的三处融合和开关本身，见下表。其余试验代码（Step-5 的门控函数和 indexer 权重缩放、`vocab_mask`、`kimi_kda_beta`、DeepSeek-V4、V4.1、GLM 的融合函数、`clipped_swiglu`）只用于第 3 ~ 7 章的实验和对照，没有保留。容器里的 `vllm-ascend` 工作区和本地的 `inductor-meta-worktree/vllm-ascend` 是同一份改动。本地仓库里 `load_weights` 这两行已经单独提交（`0d775c74f`），提交说明里写了原因；其余改动在两边都没有提交。最终补丁是 `server-results/breakable-local-inductor/20261207_sync/vllm_ascend_torch_compile_final.patch`，相对 `0d775c74f` 共 6 个文件。
- `/dev/shm` 已恢复 16G；NPU 上没有残留进程。

**保留下来的改动及其覆盖范围**（不带后端参数时不编译，行为与上游一致）：

| 文件 | 改动 | 开关 | 实际能影响谁 |
|---|---|---|---|
| `compilation/torch_compile.py` | 新增文件：`torch_compile` 装饰器和 `torch_compile_requested()`。后端取 `compilation_config.backend`；整图编译开启、后端是 `eager` 或平台默认值时不编译 | `--compilation-config '{"backend": "inductor"}'` | 不改任何现有行为 |
| `models/kimi_k3/kimi_k3.py` | 构造时把 SituAndMul 实例的 `forward_native` 换成编译后的版本（新增 18 行）。另有一处 `load_weights` 把名字以 `.ascend_conv1d_weight` 结尾的参数也计入已加载集合；这一处与融合无关，不受开关控制。上游加载器在加载完权重后会检查有没有参数没从权重文件加载（`vllm/model_executor/model_loader/default_loader.py:566-571`），而这类参数是加载完才由 `conv1d.weight` 转换出来的（`ops/kimi_kda.py:557`），所以去掉这两行时 Kimi-K3 无法启动，实测 4 个 worker 都报 `Following weights were not initialized from checkpoint` 并退出（`kimi_load_check.py`）。不改代码的替代办法是启动时加 `--model-loader-extra-config '{"enable_weights_track": false}'` 关掉这项检查，实测可以启动；代价是真正的漏加载也不再报错 | 同上 | 只有 Kimi-K3 |
| `ops/fused_moe/moe_mlp.py` | `_apply_situ` 加装饰器（新增 2 行），函数本身不改 | 同上 | 只有用 situ 激活的非量化模型，这台机器上是 Kimi K3 / K3.1 系列 |
| `models/step5/model.py` | Norm 链收进两个带装饰器的函数，解码层的 forward 按开关调用它们（新增 76 行） | 同上 | 只有 Step-5 |
| `platform.py` | Breakable 加 inductor 时的警告文字补一句（1 行） | — | 只影响日志 |
| `tests/ut/compilation/test_torch_compile.py` | 单元测试 | — | — |

shared expert 和 dense MLP 的 SituGLU 融合完全在 `models/kimi_k3/kimi_k3.py` 里实现，没有采用「新增子类 + 注册进 OOT 表」的写法（2.1 节）。
- 容器里补装的包：`orjson`、`zstandard`、`model-hosting-container-standards`（起 API server 需要）、`cannbotdsl`、`cannbot-arena-net-ops`（DeepSeek-V4.1 需要）
