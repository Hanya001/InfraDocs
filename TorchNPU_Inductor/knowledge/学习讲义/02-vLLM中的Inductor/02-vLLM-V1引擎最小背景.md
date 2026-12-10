# 第 2 章 vLLM V1 引擎最小背景：编译所服务的运行时

要理解 vLLM 怎样使用 `torch.compile`，先要回答一个问题：编译出来的代码运行在一个什么样的运行时里。[第 1 章](01-为何推理服务需要torch-compile.md)已经说明，生成式推理的 decode 阶段每步只计算一两个 token，计算量小，GPU 用不满，瓶颈在 CPU 侧的 Python 编排和 kernel 启动。`torch.compile` 消除的正是 Python 开销，但它只优化被捕获的那一段代码。如果每一步执行时还要现场创建输入张量、现场查询请求状态、走一串 if/else 分支，那么计算图之外的开销会原样存在，优化等于没有做。

本章说明 vLLM 的 V1 引擎把每一步执行归结为三件事：查一次表，决定本步调度哪些 token；往几块固定不变的显存 buffer 里写一份数据；调用一个预先编译好的函数。在这个运行时里，唯一随时间变化的量是一个整数，即本步的 token 总数。后面各章的编译机制都由这个运行时的形态决定：为什么只编译一次（[第 5 章](05-Dynamo前端与一次捕获.md)），为什么在 attention 处切分计算图（[第 6 章](06-Piecewise切分.md)、[第 7 章](07-自定义算子边界与vllm-ir.md)），为什么尺寸要建表分桶（[第 4 章](04-配置体系与优化级别.md)），为什么 CUDA Graph 能整段重放（[第 12 章](12-CUDA-Graph与运行时分派.md)）。也就是说，vLLM 不是在现有的运行时上加上编译，而是先把运行时本身改造成了适合编译的形态。本章只讲运行时，输入是一个推理请求，要说明的是一次 forward 的全部输入是怎样准备出来的；编译栈从第 3 章开始讲。

## V1 运行时的三条设计决定

**第一条设计决定：把“每步都不一样”变成“每步只有一个整数不一样”。** 传统推理引擎按阶段组织执行，prefill 的 batch 和 decode 的 batch 走两条路径，用两套形状。V1 的调度器不区分阶段（见“调度”一节），它每步只产出一个映射：每个请求本步计算几个 token。因此，不管一个请求正在做什么，是第一块 prompt、第几十块 prompt、第一个生成的 token，还是推测解码的草稿 token，对执行侧来说都只是“一个一维展平的 token 序列加一个总数”。这是命题 P7（shape 是推理编译的核心矛盾）在运行时里的根源：形状的问题没有被消除，而是被收敛到 `num_tokens` 这一个维度上，于是它可以枚举、可以建表、可以分桶预编译。

**第二条设计决定：不在运行期分配内存，buffer 是静态的。** 如果每步都要用 `torch.empty` 创建新的输入、重建 batch 的结构，那么内存分配器和 Python 对象创建销毁的开销就会回到热路径上；而且地址每步都变，CUDA Graph 的捕获也就无法进行，因为录制时记下的指针下一步就失效了。V1 的做法相反：所有输入张量在启动时按上限一次性分配，每步只往里写数据，并按 `[:num_tokens]` 切片使用（见“常驻 buffer 与持久 batch”一节）。这是命题 P2（不变量换性能）的一个典型例子。“buffer 的地址和形状永不改变”这条不变量，换来了每步不分配内存、不需要拷贝编排的性能，也使编译出的计算图可以直接引用这些 buffer。

**第三条设计决定：图内与图外的边界是显式确定的。** 哪些计算进入编译图、哪些留在图外，不是由编译器临时决定的，而是在运行时的结构里就已经确定：lm_head（语言模型头）和采样器永远在图外，attention 永远处在图内的边界上（见“lm_head 与采样器留在图外”和“ForwardContext”两节）。这体现了命题 P5（显式优于隐式）：边界由运行时的结构决定，编译只是遵循这个边界。它也关系到命题 P3（custom op 既是墙也是桥）：attention 算子是图内的边界，它既是隔开静态计算图和动态元数据的墙，也是两者之间传递信息的桥。

这三条设计决定与第 1 章的因果链直接相关。decode 是 CPU/launch bound，所以要消除 Python 开销；要消除得彻底，运行时自己必须先是静态的；运行时静态化之后，编译才可以只做一次，产物一直重放，这就是命题 P1（compile once, run forever）。[第 5 章](05-Dynamo前端与一次捕获.md)丢掉 guard、[第 12 章](12-CUDA-Graph与运行时分派.md)整图重放，都以本章描述的静态运行时为前提。

## 进程结构：AsyncLLM 与 EngineCore

vLLM V1 把对外服务和引擎核心拆成两个操作系统进程。前端是 `AsyncLLM`（异步推理前端），后端是 `EngineCore`（引擎核心进程），两者通过 ZMQ（一种轻量级的消息队列）通信。编译发生在 `EngineCore` 一侧，本章介绍的组件都在这个进程里。

## 一次请求的调用链与 step 函数

从一个请求到 GPU 的完整链路有五站：`AsyncLLM`、`EngineCore`、`Scheduler`（调度器）、`GPUModelRunner`（GPU 模型执行器）、编译后的模型。

在前端进程里，`AsyncLLM.generate`（`vllm/v1/engine/async_llm.py:544`）从 API server 收到 prompt 和采样参数，调用 `add_request`（`async_llm.py:579`）做校验和打包，产出一条 `EngineCoreRequest` 消息，经 ZMQ 发往 `EngineCore` 进程。同时，后台的 `output_handler` 任务（`async_llm.py:676`）持续把 `EngineCore` 回传的输出分发到各个请求的输出流。

在 `EngineCore` 进程里，`EngineCore`（`vllm/v1/engine/core.py:103`）由 executor、scheduler 和结构化输出处理三部分组成，`EngineCoreProc`（`core.py:1008`）是它的 ZMQ 进程包装。`EngineCoreProc.run_busy_loop`（`core.py:1378`）循环处理输入队列，有请求时就调用 `step`。一次 `step` 内完成调度、执行、更新三件事，产出 `EngineCoreOutputs`，经 ZMQ 回到前端。busy loop 里没有定时器轮询，常规的路径上也不 sleep（`core.py:1420`）：有请求时立刻推进下一步，空闲时才阻塞在输入队列上等待新请求。唯一的例外是“本步没有执行模型，但调度器里仍有请求”这种情况，此时让出 1 ms，让后台的传输线程继续推进。GPU 一旦忙起来，就总有下一步可以做。

`step` 是理解 V1 引擎的关键函数。V1 把“一步”定义为一个原子的推进：查表决定本步为哪些请求计算，调用编译产物算出结果，采样并更新状态。这三件事必须在同一个函数里完成；任何一件拆出去单独编排，Python 开销就会回到热路径上。一步的流程是调度、执行、采样，核心只有下面几行：

```python
# vllm/v1/engine/core.py:584-614 (v0.27.1,节选)
scheduler_output = self.scheduler.schedule(...)  # 调度:本步每请求算几个 token
future = self.model_executor.execute_model(scheduler_output, non_block=True)
model_output = future.result()
if model_output is None:  # 编译产物只算 hidden_states,采样是后置阶段
    model_output = self.model_executor.sample_tokens(grammar_output)
outputs = self.scheduler.update_from_output(scheduler_output, model_output)
return outputs, scheduler_output.total_num_scheduled_tokens > 0
```

这段代码里有两个细节。其一，`execute_model(non_block=True)` 返回一个 future，所以调度和输入准备可以与上一步的收尾重叠。其二，采样被拆成独立的 `sample_tokens` 阶段：编译产物只计算 hidden_states，采样在它之后进行，这是后面“图外采样”在控制流上的体现。`step` 返回值的第二项表示本步是否真的执行了模型，busy loop 根据它决定是等待还是推进。`step` 最重要的中间产物是 `SchedulerOutput`，调度器怎样在没有阶段概念的情况下产出这份结果，是下一节的内容。一次完整调用的时序如下图。

```mermaid
sequenceDiagram
    autonumber
    box 前端进程
        participant A as AsyncLLM
    end
    box EngineCore 进程
        participant E as EngineCore
        participant S as Scheduler
        participant R as GPUModelRunner
        participant M as compiled model
    end
    A->>E: EngineCoreRequest 经 ZMQ 入队
    E->>S: schedule 每步一次
    S-->>E: SchedulerOutput 含 num_scheduled_tokens
    E->>R: execute_model 经 executor 转发
    R->>R: _update_states 增删改持久批
    R->>R: _prepare_inputs 展平 ragged batch
    R->>M: set_forward_context 之内调用编译产物
    M-->>R: hidden_states 形状 num_tokens × hidden
    R-->>E: 先返回 None 采样推迟
    E->>E: sample_tokens 再 update_from_output
    E-->>A: EngineCoreOutputs 经 ZMQ 回前端
    A-->>A: output_handler 分发到各请求输出流
```

## 调度：不区分 prefill 阶段和 decode 阶段

先说明几个相关的概念。第 1 章已经介绍过 prefill、decode 和连续批处理，这里补充与调度有关的几点。推理服务采用的批处理方式是连续批处理（continuous batching），它没有固定的迭代边界：请求随到随加入同一个 batch，每算完一个 token 前进一步，请求结束就退出，不必等整个 batch 凑齐或者算完。vLLM 的调度器每一步都在决定“这个 batch 此刻应当包含哪些请求”。

自回归推理传统上分为两个阶段。prefill（预填充）一次读入整段 prompt 并填充 KV cache（键值缓存），是计算密集的大矩阵乘；decode（解码）每步为每个请求只计算一个新 token，是访存和启动密集的小 kernel。分块预填充（chunked prefill）把长 prompt 切成多块、分多步调度，使两类负载可以混在同一个 batch 里，把开销摊平。

`Scheduler.schedule`（`vllm/v1/core/sched/scheduler.py:439-459`）从 `EngineCore` 拿到待调度的请求集合，即 waiting 队列和 running 队列；在 `token_budget = max_num_scheduled_tokens` 的预算内，为每个请求分配本步计算的 token 数，运行中的请求优先；产出 `SchedulerOutput`（`vllm/v1/core/sched/output.py:193-208`），交回 `step` 去执行。对本章而言，调度器的产出是本 step 的输入张量（`num_tokens` 行）和 KV 写入计划，`num_tokens` 从这里开始成为整个计算图里唯一的动态维。

V1 调度的关键想法写在源码的一条 NOTE 里，大意是：每个请求只有两个数字，已经计算了多少、总共要计算多少，调度就是让前者追上后者。按这个看法，prefill 的请求是“差得多”，decode 的请求是“差一个”，chunked prefill 的请求是“差得多，但本步只分给它一块”，推测解码的请求是“一次追好几个”。同一个算法自然地覆盖了全部情形。对编译来说，这是一个很大的简化：执行侧不需要为任何“阶段”准备不同的计算图，一条执行路径处理所有情况。

`SchedulerOutput` 里最重要的两个字段是 `num_scheduled_tokens: dict[str, int]`（请求号到本步 token 数的映射）和 `total_num_scheduled_tokens`（全部请求的本步 token 数之和）。另外，`scheduled_new_reqs` 和 `scheduled_cached_reqs` 只传新请求或者增量：请求的完整状态缓存在 worker 一侧，不逐步重发，所以通信上也没有冗余。

## 例子：把 ragged batch [2, 5, 3] 展平成一维

这个例子在全篇反复使用。设本步调度了 3 个请求，`num_scheduled_tokens = [2, 5, 3]`：请求 0 计算 2 个 token（prefill 的一块），请求 1 计算 5 个（另一块），请求 2 计算 3 个（可能是 decode 加上推测解码）。GPU 侧要把这份长度参差不齐的调度结果（ragged batch）变成一次标准的 forward。

`_prepare_inputs`（`vllm/v1/worker/gpu_model_runner.py:1960-2079`）从 `SchedulerOutput` 拿到每个请求的 token 数数组，用 `np.repeat` 和 `cumsum` 把“请求 × token”的二维结构展平成一维，产出三组下标（`req_indices`、`query_start_loc`、`positions`），写入常驻 buffer，供 `_preprocess` 组装成编译图的输入：

```python
# vllm/v1/worker/gpu_model_runner.py:1981-1989 (v0.27.1)
# Get request indices.
# E.g., [2, 5, 3] -> [0, 0, 1, 1, 1, 1, 1, 2, 2, 2]
req_indices = np.repeat(self.arange_np[:num_reqs], num_scheduled_tokens)

# cu_num_tokens: [2, 5, 3] -> [2, 7, 10]
# self.query_pos.np[:10]: [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
cu_num_tokens = self._get_cumsum_and_arange(
    num_scheduled_tokens, self.query_pos.np
)
```

这段代码的注释本身就是例子。把它展开成图（示意）：

```text
num_scheduled_tokens = [2, 5, 3]            ← 3 个请求, 各调度 2/5/3 个
       │ np.repeat(arange[:3], [2,5,3])     ← 请求编号展开到每个 token
       ▼
req_indices   = [0 0 | 1 1 1 1 1 | 2 2 2]
query_pos     = [0 1 | 0 1 2 3 4 | 0 1 2]   ← cumsum + arange, 组内相对位置
cu_num_tokens = [2 7 10]                    ← cumsum, 每个请求的右边界
       │ 展平为一维, 顺序即显存布局
       ▼
flat batch    | r0:t0 r0:t1 | r1:t0 … r1:t4 | r2:t0 r2:t1 r2:t2 | 共 10 个
query_start_loc = [0 2 7 10 10 10 …]        ← 尾部非递减, FA kernel 要求
positions     = num_computed_tokens[req_indices] + query_pos   ← 绝对位置
```

几个下标各有用途。`req_indices` 让每个 token 知道自己属于哪个请求。`positions` 由“该请求已经计算完的 token 数加上组内的位置”得到，是 token 的绝对位置。`query_start_loc` 的长度是 `num_reqs + 1`，表示每个请求在展平序列里的边界；它的尾部用 `cu_num_tokens[-1]` 填满，保持非递减，源码注释说明这是 FlashAttention 一类 kernel 的要求。token 本身用 `torch.index_select` 取出并写进常驻 buffer，注释解释了为什么不用 `np.take`：在大张量上 `index_select` 快得多。到这里，“3 个请求各计算几个”的调度决策变成了一个规整的一维 batch，共 10 个 token：`input_ids[10]`、`positions[10]`，外加一份描述参差结构的 attention 元数据。

## 常驻 buffer 与持久 batch

展平的结果之所以可以“写入”而不是“创建”，是因为目标内存在启动时就已经存在。`GPUModelRunner` 在初始化时按上限一次性预分配全部输入 buffer（`gpu_model_runner.py:764` 起）：`input_ids`、`positions`、`query_start_loc`、`seq_lens`、`req_indices` 等各一块，长度是 `max_num_reqs` 或者 `max_num_tokens`。每步只做两件事：CPU 侧往 `buffer.cpu[:total]` 写入，GPU 侧按 `buffer.gpu[:num_input_tokens]` 切片（`_preprocess`，`gpu_model_runner.py:3545-3690`）。这样，交给编译图的输入张量的地址永远不变。

请求的状态同样是持久的。`InputBatch`（持久输入批状态，`vllm/v1/worker/gpu_input_batch.py:92`）常驻内存，保存 batch 内全部请求的 token 表、块表（block table）、采样参数等。每步的 `_update_states`（`gpu_model_runner.py:1192`）拿到 `SchedulerOutput` 之后只做增删改：结束的请求移出，新请求写入空位，留下来的请求原地更新，不重建任何容器。

这种“内存静态、内容动态”的做法也体现在 attention 后端的细节里。`vllm/v1/attention/backends/flash_attn.py:294-295` 处的注释解释了为什么在 `build()` 里预先分配一个形状为 `[1]` 的 int32 张量（窗口张量）：这样 forward() 在 CUDA graph capture 期间就不需要 CPU 到 GPU 的拷贝。

这些做法是第 12 章的前提。CUDA Graph 的捕获与重放在第 1 章介绍过：把一段 GPU 工作录成图，此后每步一次调用就整段重放，省掉逐个 kernel 的启动。捕获一张 CUDA Graph，要求图内读写过的每块显存地址在重放时仍然有效，不在运行期分配内存的做法保证了这一点。启动完成后执行 `set_cudagraph_capturing_enabled(False)`（`gpu_model_runner.py:6900`），此后任何在运行期捕获计算图的行为都会直接报错。捕获一旦结束就锁定，这条不变量由断言来维护。

## lm_head 与采样器留在图外

模型 forward 的输出是全部 token 的 `hidden_states`，但自回归推理的下一步只需要每个请求最后一个 token 的 logits。这个缩减发生在编译图之外。`_prepare_inputs` 产出 `logits_indices`（logits 下标）：不做推测解码时，它就是 `query_start_loc[1:] - 1`（`gpu_model_runner.py:2239`），即每个请求的右边界减一；做推测解码时，改由 `spec_decode_metadata` 提供。forward 返回之后，`execute_model` 执行 `hidden_states[logits_indices]`（`gpu_model_runner.py:4484-4485`），再调用 `model.compute_logits`，得到的 logits 交给后置的 `sample_tokens`（`gpu_model_runner.py:4553`）完成采样。

lm_head（`compute_logits`）和采样器不进入编译图，有三个原因。第一，从形状上看不划算。lm_head 的输出是 `[num_reqs, vocab]`，词表有数万个，请求数每步在变，这是整个模型里最大的张量之一，而真正需要的只有每个请求一行。先在图外用 `logits_indices` 把 `hidden_states` 缩到 `[num_reqs, hidden]` 再做投影，计算量小几个数量级。第二，采样器是分支密集的 Python 代码，温度、top-p、top-k、惩罚项、结构化输出各走各的路径；如果把它放进计算图，图会被切分成很多片段，这与“整张图编译一次”的目标相违背。第三，采样需要 CPU 上的调度信息，即每个请求的采样参数，这部分本来就属于编排逻辑。因此，边界自然落在“final norm 之后的 `hidden_states`”处：图内是纯张量到张量的变换，图外是一切形状和控制流随请求集合变化的部分。

```mermaid
flowchart TB
    classDef vllm fill:#DBEAFE,stroke:#3B82F6,color:#1E3A8A
    classDef torch fill:#FEF3C7,stroke:#F59E0B,color:#78350F
    classDef artifact fill:#D1FAE5,stroke:#10B981,color:#064E3B
    classDef ext fill:#E5E7EB,stroke:#6B7280,color:#374151
    classDef danger fill:#FEE2E2,stroke:#EF4444,color:#7F1D1D

    subgraph F[前端进程]
        A[AsyncLLM generate]:::vllm
    end
    subgraph C[EngineCore 进程]
        E[EngineCore step]:::vllm
        S[Scheduler schedule]:::vllm
        U[update_from_output]:::vllm
    end
    subgraph W[GPUModelRunner 一步]
        P[_update_states 与 _prepare_inputs 展平参差批]:::vllm
        B[图外 compute_logits 与 sample_tokens]:::vllm
        X[ForwardContext 每步动态注入]:::vllm
    end
    subgraph G[编译图 边界之内 全静态]
        EMB[embedding 查表]:::torch
        LAY[decoder layer × N 含 attention 与 mlp]:::torch
        NRM[final norm]:::torch
    end
    BUF[(GPU 常驻缓冲 input_ids positions query_start_loc)]:::ext

    A -.-> E
    E -.-> S
    S -.-> P
    P -.-> BUF
    BUF -.-> EMB
    EMB ==> LAY
    LAY ==> NRM
    NRM -.-> B
    B -.-> U
    X -.-> LAY
```

图中虚线是运行时的调用与数据流，粗线表示展平后的 token 流经编译图内部的静态路径。`ForwardContext` 指向图内每一层 attention 的虚线表示每步向图内注入的动态信息，这是下一节的内容。

## ForwardContext：计算图是静态的，元数据是动态的

attention 层把历史 token 的 key 和 value 缓存下来，避免重复计算，这些缓存就是 KV cache。vLLM 按块（block）组织 KV cache，用块表记录每个请求的逻辑块到显存块的映射。`seq_lens`（每个请求当前的序列长度）和块表一起，构成 attention kernel 每步需要的动态信息。

由此产生一个问题。attention 是图内的算子，但它每步需要的信息，包括 `query_start_loc`、`seq_lens`、`block_table`、`slot_mapping`，都是随 batch 内容变化的动态数据。这些数据如果编进计算图，图就得每步重新编译；如果不传进图，attention 又无法计算。V1 的做法是把它们放进一个每步重建、但对计算图不可见的侧信道。

`GPUModelRunner.execute_model` 在调用模型之前，把本步的 attention 元数据和执行模式装进 `ForwardContext`（前向上下文，`vllm/forward_context.py:132`）。它的字段包括：

- `attn_metadata`（注意力元数据）：按 attention 层的名字索引，值是 `FlashAttentionMetadata`（`flash_attn.py:243-258`）等类型，字段有 `num_actual_tokens`、`max_query_len`、`query_start_loc`、`seq_lens`、`block_table`、`slot_mapping`；
- `cudagraph_runtime_mode` 和 `batch_descriptor`（`forward_context.py:148-149`）。

`set_forward_context`（`forward_context.py:260`）是一个上下文管理器，它把 `ForwardContext` 写入进程级的全局变量，并且只包住 `_model_forward` 这一次调用。图内的 attention 算子执行时，通过 `get_forward_context()`（`forward_context.py:199`）取回当步的元数据。

```text
「示意图」gpu_model_runner.py:4432-4456 的包裹结构
set_forward_context( 图外一次性装配: attn_metadata,
    vllm_config, num_tokens_padded, cudagraph_runtime_mode,
    batch_descriptor )
   │ 精确包住, 且仅包住这一次调用
   ▼
_model_forward( input_ids, positions, ... )
   └─ self.model( ... )  ← torch.compile 编译入口, 见下
```

被包住的 `_model_forward`（`gpu_model_runner.py:3879-3909`）只有一行 `self.model(input_ids, positions, ...)`。这个 `model` 就是 `torch.compile` 的编译入口，第 3 章从这里开始展开整条编译栈。这里关键的一点是：Dynamo trace 时，attention 是一个不透明的符号（命题 P3：custom op 既是墙也是桥），变长信息根本不进入计算图；运行时每次执行时，算子通过侧信道取得当步的数据。所以计算图是静态的，而信息是动态的，这两件事同时成立。`cudagraph_runtime_mode` 和 `batch_descriptor` 也经由这条侧信道传递，第 12 章会说明 CUDA Graph 的包装器怎样在图内读取它们，决定本步重放哪一张图。在实现上，0.27.1 用模块级的全局变量加上下文管理器来保存 `ForwardContext`，因此同一进程在同一时刻只有一个 forward 在执行。

## num_tokens：全篇 shape 机制的根源

把本章的内容归结起来：从 `Scheduler` 分配 token 预算，到 `GPUModelRunner` 展平、切片、注入上下文，全部动态信息最终都被压缩进一个整数，即 `total_num_scheduled_tokens`。它就是编译图唯一的符号维 `num_tokens`。请求的个数 `num_reqs` 只影响图外的采样和元数据，不影响图内的 shape。

第 4 章的 `compile_sizes`（精确编译尺寸表）和 `compile_ranges`（区间编译表）就是围绕 `num_tokens` 建立的：小的尺寸逐个编译，完全静态，并开启 max_autotune；大的尺寸按区间编译，每个区间用一个带符号维的产物覆盖。第 12 章会继续用本章的例子：`[2, 5, 3]` 展平出的 10 个 token 会被向上补齐到 16。`execute_model` 调用 `_determine_batch_execution_and_padding`（`gpu_model_runner.py:3932`），按 CUDA Graph 的捕获桶计算出 `num_tokens_padded`（`gpu_model_runner.py:3975-3990`）；连同 query 的 padding 行一起，这些输入被交给一张按 16 捕获的 CUDA Graph 重放。

`num_tokens` 之外的一切都已经静态化。这就是 vLLM 能够一次编译、永不重新编译、服务期没有 Python 编排的全部前提。

## 小结

V1 引擎的调用链有五站，前端经 ZMQ 驱动独立的引擎进程，后者在 busy loop 中推进每一步。调度不区分阶段，只按 token 预算让“已经计算的”追上“需要计算的”。长度参差不齐的 batch 经 `np.repeat` 和 `cumsum` 展平成一维的 token 流。输入使用常驻 buffer，请求使用持久的 batch 状态，内存是静态的。lm_head 与采样在图外；attention 在图内，经 `ForwardContext` 取得当步的元数据。全部动态信息最终都收敛到 `num_tokens` 这一个维度上。本章的机制对应命题 P7（把 shape 的问题收敛到单一维度）、P2（用静态的不变量换取每步的性能）和 P5（图的边界显式确定），同时它也是命题 P1（compile once, run forever）成立的前提。

## 参考资料

1. [vLLM design doc — torch.compile](https://docs.vllm.ai/en/latest/design/torch_compile/) — 已与 0.27.1 源码核对一致（其中关于 V1 执行路径与编译边界的描述与本章引用的源码相符）
2. [vLLM design doc — CUDA Graphs](https://docs.vllm.ai/en/stable/design/cuda_graphs/) — 已与 0.27.1 源码核对一致（常驻 buffer 与捕获尺寸的机制）
3. [vLLM blog — Introduction to torch.compile and How It Works with vLLM (2025-08-20)](https://vllm.ai/blog/2025-08-20-torch-compile) — 仅作背景叙述
4. [RFC issue #6378 — A Graph Optimization System in vLLM using torch.compile](https://github.com/vllm-project/vllm/issues/6378) — 仅作背景叙述
5. [PyTorch blog — PyTorch + vLLM](https://pytorch.org/blog/pytorch-vllm-%E2%99%A5%EF%B8%8F/) — 仅作背景叙述

## 源码锚点索引

| 锚点 | 内容 |
|---|---|
| `vllm/v1/engine/async_llm.py:544`（`generate`） | 前端入口：接收请求，回流输出 |
| `vllm/v1/engine/async_llm.py:579`（`add_request`） | 打包 `EngineCoreRequest`，经 ZMQ 发往引擎进程 |
| `vllm/v1/engine/async_llm.py:676`（`output_handler`） | 后台任务，把引擎的输出分发到各个请求的输出流 |
| `vllm/v1/engine/core.py:103`（`EngineCore`） | 引擎核心：executor、scheduler 和结构化输出处理 |
| `vllm/v1/engine/core.py:584-614`（`step`） | 调度、执行、采样的单步主循环 |
| `vllm/v1/engine/core.py:1008`（`EngineCoreProc`） | `EngineCore` 的 ZMQ 进程包装 |
| `vllm/v1/engine/core.py:1378`（`run_busy_loop`） | 独立进程内的忙循环 |
| `vllm/v1/engine/core.py:1420` | busy loop 没有轮询和 sleep，只在“未执行模型但仍有请求”时让出 1 ms |
| `vllm/v1/core/sched/scheduler.py:439-459`（`schedule`） | 不区分阶段的调度与 token 预算 |
| `vllm/v1/core/sched/output.py:193-208`（`SchedulerOutput`） | `num_scheduled_tokens` 与 `total_num_scheduled_tokens` |
| `vllm/v1/worker/gpu_model_runner.py:764` 起 | 按 `max_num_tokens` 预分配常驻 buffer |
| `vllm/v1/worker/gpu_model_runner.py:1192`（`_update_states`） | 持久 batch 的增删改 |
| `vllm/v1/worker/gpu_model_runner.py:1960-2079`（`_prepare_inputs`） | ragged batch 的展平：`np.repeat`、`cumsum`、`index_select` |
| `vllm/v1/worker/gpu_model_runner.py:2239` | `logits_indices = query_start_loc[1:] - 1` |
| `vllm/v1/worker/gpu_model_runner.py:3545-3690`（`_preprocess`） | 组装图的输入，按 `gpu[:num_input_tokens]` 切片 |
| `vllm/v1/worker/gpu_model_runner.py:3879-3909`（`_model_forward`） | 编译入口：`self.model(...)` |
| `vllm/v1/worker/gpu_model_runner.py:4166`（`execute_model`） | 一步执行的编排总入口 |
| `vllm/v1/worker/gpu_model_runner.py:4433-4456` | `set_forward_context` 包住 `_model_forward` |
| `vllm/v1/worker/gpu_model_runner.py:4484-4485` | 在图外取 `hidden_states[logits_indices]` 并计算 lm_head |
| `vllm/v1/worker/gpu_model_runner.py:4553`（`sample_tokens`） | 后置的采样阶段 |
| `vllm/v1/worker/gpu_model_runner.py:6900` | `set_cudagraph_capturing_enabled(False)`：捕获结束即锁定 |
| `vllm/forward_context.py:132`（`ForwardContext`） | 前向上下文的字段（`attn_metadata` 等） |
| `vllm/forward_context.py:148-149` | `cudagraph_runtime_mode` 与 `batch_descriptor` 字段（第 12 章的侧信道） |
| `vllm/forward_context.py:199`（`get_forward_context`） | 图内算子取当步的上下文 |
| `vllm/forward_context.py:260`（`set_forward_context`） | 上下文管理器，写入和恢复全局变量 |
| `vllm/v1/worker/gpu_input_batch.py:92`（`InputBatch`） | 持久的输入批状态 |
| `vllm/v1/attention/backends/flash_attn.py:243-258` | `FlashAttentionMetadata` 的字段 |
| `vllm/v1/attention/backends/flash_attn.py:294-295` | 预先分配一个小张量，避免捕获期间的 CPU 到 GPU 拷贝 |

