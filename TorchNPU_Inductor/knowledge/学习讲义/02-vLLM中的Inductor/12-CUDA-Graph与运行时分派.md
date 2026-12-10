# 第 12 章 CUDA Graph：捕获与重放、FULL 与 PIECEWISE 两种模式与运行时分派

[第 11 章](11-代码生成与可序列化产物.md)把服务期每一步执行的程序压缩成一段几十行的纯 Python 源码，它按下标取用预编译的产物。这段源码仍然有与程序长度成正比的开销：decode 一步只有几百微秒，而源码里有几十次函数调用，每个 Triton kernel 都要提交一次 launch，CPU 侧的解释和驱动侧的提交都要花时间。本章要回答的问题是：能不能让执行一段固定程序的成本与程序的长度无关。

答案是 CUDA Graph。启动期，vLLM 对每一个批尺寸档位，把整段 forward 会发生的全部 GPU 工作各录制成一张图。服务期每一步只做三件事：查一次表选出本步该用的图，把本步的数据写进录制时就已固定的显存地址，重放一次。录制有一条必须满足的要求：图内读写过的每一块显存地址，重放时必须原样有效。为此，前面几章的三项安排在这里一起用上：第 2 章的常驻 buffer，第 7 章 attention 由调用方分配输出，第 11 章的 `copy_and_call`。

本章讲三件事：录制与重放对地址的要求，以及图使用的内存怎样安排；整图和分片两种录制粒度怎样在同一个进程里嵌套共存；每一步的批到来时，分派器怎样用一张桶表选出本步走哪条路径。

本章处在全篇五层模型的最后一层，即运行时执行层。五层指模型层、Dynamo 前端、vLLM 中端、Inductor 后端和运行时执行层，见[第 3 章](03-编译栈全景架构.md)。本章的输入是第 11 章的 execution_fn 和每个片段的编译产物；启动期把它连同 attention 和全部 kernel launch 录成一组静态图；输出是服务期每一步"查表、拷贝、replay"的执行方式。它在整条流程中的位置如下：

```text
torch.compile(model)
│
├─ dynamo 一次捕获 ─▶ 整图 FX
├─ 切分 ─▶ submod_0..N
├─ 全量预编译(片段 × range;捕获桶即「尺寸点」)▶ 静态产物
├─ 造外壳
│
└─ serve 期 ◄== 本章
     ├─ warmup:eager 空跑几轮,惰性初始化完成
     ├─ capture:按捕获档位逐尺寸录下静态图
     ├─ replay:查桶 → 一次 replay 提交整段
     └─ 常驻 buffer / copy_and_call,保证地址不变
```

## 捕获与重放、图内存池、图模式、捕获尺寸表与 copy_and_call

**CUDA Graph 的捕获（capture）与重放（replay）**。把一段 GPU 工作录制成图，重放时一次调用就把整段提交给驱动，省掉逐个 kernel 的 launch 开销（见[第 1 章](01-为何推理服务需要torch-compile.md)和[第 2 章](02-vLLM-V1引擎最小背景.md)）。本章反复用到它的一个隐含约束：图记录的是一串地址，不是一串值。

**图内存池（graph pool）**。torch 为 CUDA Graph 分配中间显存的专用内存池。同一个池里的多张图可以复用彼此的地址段。vLLM 用平台一级的全局单例池，让所有的图共用同一块内存。

**`cudagraph_mode`（图模式）与组合状态的拆解**。配置里有五种取值：`NONE`、`PIECEWISE`、`FULL`、`FULL_DECODE_ONLY`、`FULL_AND_PIECEWISE`。后两种是组合状态，运行时经 `decode_mode()` 和 `mixed_mode()` 拆成单个模式使用：配置里写的是组合，运行时见到的是单个模式。详见[第 4 章](04-配置体系与优化级别.md)。

**`cudagraph_capture_sizes`（捕获尺寸表）**。预先录制图的一组固定的 token 数档位，例如 [1, 2, 4] 加上 8 到 256（步长 8），再加上直到上限（步长 16）。它与 `compile_sizes` 的包含关系见第 4 章和[第 9 章](09-逐range编译与Inductor对接.md)。

**`copy_and_call`**。把符号 shape 的运行时输入拷进地址固定的常驻 buffer，再调用编译产物，见[第 11 章](11-代码生成与可序列化产物.md)。`cudagraph_copy_inputs` 默认关闭；默认路径下地址的稳定由 model runner 的常驻 buffer 保证，见第 2 章。

## 三个设计决定

**决定一：分派的判断集中在一个对象里，wrapper 只负责执行。** "哪些图是合法的、本步该用哪张图"这个判断，完整地放在一个独立的对象 `CudagraphDispatcher`（图分派器，`vllm/v1/cudagraph_dispatcher.py:15`）里。它的 docstring（`:23-24`）说明，分派器里的键集合是"运行时可分派图的唯一事实源"；wrapper 从 `ForwardContext` 拿到模式和键之后，直接按它们执行 capture 或 replay，docstring 的说法是 "blindly trust"。判断和执行完全分开，服务路径上没有任何一处需要重新判断"现在能不能用图"。这是命题 P5（显式优于隐式：影响行为的决定写成代码里可以读到的事实，或者写成被违反时会报错的断言）在运行时的体现。这也是命题 P2（不变量换性能：用一条启动期可以证明的不变量，换掉一类运行时的检查、拷贝或决策，并且在不变量被破坏时直接报错）的一个方面：复杂性留在了服务路径之外。

**决定二：两种录制粒度互相补充，靠"模式精确匹配、不匹配则透传"嵌套共存。** PIECEWISE 模式用于混合批：attention 留在图外，经 `ForwardContext` 读取当步的元数据，见第 2 章和[第 6 章](06-Piecewise切分.md)。FULL 模式用于纯 decode 批：整段 forward 是一张图，launch 开销最小，但要求 attention 后端支持整图捕获。v1 默认的 `FULL_AND_PIECEWISE` 同时持有两套图：FULL wrapper 包在模型的最外层，PIECEWISE wrapper 包在每个片段的外面。两层 wrapper 各绑定一个运行时模式，运行时按 `ForwardContext` 里的 `cudagraph_runtime_mode` 精确比较，模式匹配的 wrapper 工作，不匹配的原样透传。第 4 章说的"组合状态拆成两个运行时模式"在这里实现。FULL 模式还在 FX 图之外捕获，同时保留 piecewise 的结构，这是有意的安排（`vllm/config/compilation.py:1147-1155` 的 NOTE，PR #20059）。这样，当运行时的批超过捕获尺寸的上限、整图用不上时，分片图这条路径仍然完整存在，CPU 开销仍然比较低。

**决定三：地址要求由前面三章的安排共同满足。** capture 要求三件事：输入必须在捕获时的地址上，输出的地址也被固定，图内不做任何分配。这三件事都不是本章新提出来的。第 2 章的常驻 buffer 和持久 batch 保证了输入的地址不变。第 7 章的 `unified_attention_with_output` 由调用方分配输出，图内最大的一处动态分配因此消失。第 11 章 execution_fn 的活性分析把中间显存的释放写进了源码。CUDA Graph 检验这三项是否都做到了：任何一处没有做到，录下的图在重放时读到的就是无效的地址。

**四条不变量换四项性能。** 这是命题 P2 在运行时执行层的具体内容。四条运行时不变量是：输入地址不变（第 2 章）；图内不做分配（第 7、11 章）；capture 结束之后全局锁定（`vllm/v1/worker/gpu_model_runner.py:6900`，即第 3 章四条不变量里的 (c)）；启动期把所有档位的图全部录完（第 3 章不变量 (b)"启动期编完一切"在捕获上的对应）。换来的四项性能是：每一步没有拷贝和编排；每个片段不提交 launch，一次 replay 代替几十次；运行时不做任何决定，只查一张桶表；不会有意外的捕获，锁定之后任何捕获的尝试直接抛 `RuntimeError`（`vllm/compilation/monitor.py:90-99`）。把全篇的因果链放到 GPU 侧再看一遍：decode 是 CPU/launch bound 的，所以消除 Python 开销，代价是编译和录制，这笔代价在启动期一次付清，服务期只剩下查表和重放。它是命题 P1（compile once, run forever：只编译一次，之后一直运行编译产物）在 GPU 侧的对应，可以叫"capture once, replay forever"。

## 捕获对地址的要求与共享的图内存池

capture 期间，PyTorch 把流上发生的 kernel 调用连同它们的指针参数录进 `torch.cuda.CUDAGraph`。replay 就是把这串调用原样重放。因此输入必须还在捕获时的地址上：数据可以变，地址不能变。输出的地址也被固定。图内发生的任何分配都从图内存池里支出，由图持有。图内不做分配是一条硬性要求：如果图内用 `torch.empty` 新建一个张量，内存池会为它保留一段显存，并且每次 replay 都复用这段显存，轻则浪费，重则地址漂移，直接算错。

内存安排的关键是共享。`CUDAGraphWrapper`（CUDA Graph 包装器，`vllm/compilation/cuda_graph.py:145`）在构造时取 `current_platform.get_global_graph_pool()`（`cuda_graph.py:200`）。这是平台接口惰性创建的单例（`vllm/platforms/interface.py:1152-1159`）。全部 wrapper 实例共用同一个池，包括整图的 wrapper、每个片段的 wrapper 和推测解码的 drafter 的 wrapper。同一个池里的图可以交错地复用地址段：大尺寸的图先录，小尺寸的图复用大图释放出来的段。捕获按尺寸降序进行，动机就在这里。

capture 之前还有一次登记。`set_graph_pool_id(self.graph_pool)`（`cuda_graph.py:304`）把当前的池告诉 pynccl allocator（`vllm/distributed/device_communicators/pynccl_allocator.py:63-65`、`:169-198`）。捕获期间遇到 NCCL symmetric memory 的分配时，可以临时在这个池之外分配，完成之后再回来，这样录制才合法。

输出的内存单独处理。`weak_ref_tensors`（弱引用张量）把输出张量的强引用换成弱引用，内存池里的输出段在使用者释放之后就可以立即被复用。这种做法只对一段 forward 的最后一张图是安全的：中间的图，它的输出还要被后面的图使用，地址必须固定；最后一张图的输出此后不再被任何图引用（`cuda_graph.py:325-332` 的注释）。第 6 章提到的 `weak_ref_output`（弱引用输出）选项，即 `is_last_graph`，含义就是这里说的。

## `CUDAGraphWrapper`：图的键、四个分支、捕获与重放

wrapper 的输入有四项：被包装的可调用对象 runnable（整图路径下是模型本身，分片路径下是 `PiecewiseBackend`）、`vllm_config`、`runtime_mode` 和 `cudagraph_options`。它们来自模型加载期的 `load_model` 和编译期的 `wrap_with_cudagraph_if_needed`。wrapper 每次被调用时，按运行时的上下文选择透传、capture 或 replay，捕获的结果存进 `concrete_cudagraph_entries` 字典。wrapper 本身就是服务期使用的 callable。

### 图的键：`BatchDescriptor`

图的键是 `BatchDescriptor`（批描述符，`vllm/forward_context.py:29-58`），一个冻结的 dataclass，字段取得尽可能少：

| 字段 | 含义 |
|---|---|
| `num_tokens` | 补齐之后的 token 数 |
| `num_reqs` | 请求数，可以为 None；分片图不关心请求数 |
| `uniform` | 是否等长批 |
| `has_lora`、`num_active_loras` | LoRA 状态 |

每个键对应一个 `CUDAGraphEntry`（图条目，`vllm/compilation/cuda_graph.py:127-135`），包含三项：cudagraph 本体；输出（弱引用）；`input_addresses`，即捕获时逐个实参记录的 `data_ptr` 列表，用于调试时对地址做断言。`CUDAGraphOptions`（`:138-142`）有三个开关：`debug_log_enable`（是否输出捕获日志）、`gc_disable`（捕获期间屏蔽 gc 和 `empty_cache`）、`weak_ref_output`。

### wrapper 不持有输入 buffer

wrapper 的 docstring（`:161-167`）有一段声明：它不持有静态输入 buffer，也不负责把运行时的输入拷进去。把输入拷进地址固定的 buffer 是 model runner（常驻 buffer）或 `make_copy_and_call`（可选开关）的职责。wrapper 不对输入的动态 shape 做任何假设，换来的是它与编译逻辑互不依赖。类上还有一个 `__getattr__`（`:211`），把属性访问透传给 runnable，包装后的模型在外界看来仍然是原来的模型。

### `__call__` 的四个分支

```python
# vllm/compilation/cuda_graph.py:233-256 (v0.27.1,节选,注释为中译)
    def __call__(self, *args, **kwargs):
        if not is_forward_context_available():
            # 无 ForwardContext = 不在正常推理路径(如视觉编码器),直跑底层函数
            return self.runnable(*args, **kwargs)
        forward_context = get_forward_context()
        batch_descriptor = forward_context.batch_descriptor
        cudagraph_runtime_mode = forward_context.cudagraph_runtime_mode
        if (
            cudagraph_runtime_mode == CUDAGraphMode.NONE
            or cudagraph_runtime_mode != self.runtime_mode
        ):
            # NONE=profile/warmup/本步不用图;模式不匹配即透传,嵌套仍正确分派
            return self.runnable(*args, **kwargs)
        assert batch_descriptor is not None  # :257 起按键查表 缺则捕获有则重放
```

`ForwardContext`（`vllm/forward_context.py:131-149`）里的 `cudagraph_runtime_mode`（运行时图模式）和 `batch_descriptor` 两个字段，由 `execute_model` 在 `set_forward_context` 里注入，见第 2 章。另有一条便捷路径：只要给出 `num_tokens`，就构造一个默认的描述符（`forward_context.py:312-316`）。`__call__` 一共有四个分支：

1. 没有 `ForwardContext`，直接调用 runnable。这时不在正常的推理路径上，例如视觉编码器。
2. 模式为 `NONE`，直接调用 runnable。这对应 profile、warmup，或者本步不使用图。
3. 模式与本 wrapper 绑定的单个模式不同，直接调用 runnable。嵌套时，由模式匹配的那一层 wrapper 接手。
4. 模式匹配，按 `batch_descriptor` 查表（`:257` 起）：键不存在就捕获，存在就重放。

### 捕获分支

四个分支里只有捕获分支做实际的工作，顺序是先准备环境，再录制，录制完做记录。

进入捕获分支，先调用 `validate_cudagraph_capturing_enabled` 做全局检查。图集已经锁定时，它直接抛 `RuntimeError`，这是对不变量 (c) 的检查。然后做校验（`:277`），记录输入地址（`:279`），构造一张空的图。准备环境做三件事。

第一，屏蔽 gc 和 `empty_cache`（`:286-301`）。`gc_disable` 打开时，`gc.collect` 和 `empty_cache` 被替换成空操作。分片模式下一次 forward 要捕获几十张小图，每张图都运行一次 gc 会让捕获慢到不能接受，所以只让第一张图运行。

第二，登记 graph pool，供 pynccl allocator 使用。

第三，同步 offloader 的权重搬运流，录制在它完成之后才开始。

然后进入录制（`:313`）：在 `torch.cuda.graph` 上下文里把 runnable 原样执行一遍，offloader 在 forward 之后的后续工作（`join_after_forward`）也一起录进去。如果打开了 `weak_ref_output`，在出口处把输出张量的强引用换成弱引用（`:325-332`）。这一步只对一段 forward 的最后一张图安全，理由在讲弱引用输出时已经说明。

```text
【示意】capture 分支的顺序(伪代码)
validate_cudagraph_capturing_enabled()            # 全局检查:锁定期直接 RuntimeError
记录输入地址,构造空图                             # 记入 entry.input_addresses
with ExitStack[gc 屏蔽, graph pool 登记, offloader 同步]:
    with torch.cuda.graph(cudagraph, pool, stream):
        output = runnable(*args)                   # 整段录进图
        offloader.join_after_forward()             # 搬运流在 forward 之后的工作一并录制
        if weak_ref_output: output = weak_ref_tensors(output)
```

### 重放分支

重放分支（`:346-361`）是全篇最短的执行路径之一。`VLLM_LOGGING_LEVEL=DEBUG` 时，它先断言本次实参的 `data_ptr` 列表与捕获时记录的完全相同，然后调用 `entry.cudagraph.replay()`，一次提交整段，返回缓存的弱引用输出。

类还有一项用于清理的设施：`_all_instances` 是一个弱引用集合，`clear_all_graphs`（`:170-176`）清空它。ROCm 上引擎关闭时用它提前释放图，避免延迟析构时报 HSA fault（`gpu_model_runner.py:6558-6562`）。

一张图从产生到结束的状态如下：

```mermaid
stateDiagram-v2
    direction LR
    [*] --> 未捕获 : 启动期 wrapper 就位
    未捕获 --> 捕获中 : 模式匹配且键缺失
    捕获中 --> 可重放 : 录完整段 存 entry 记 input_addresses
    可重放 --> 可重放 : 每步 DEBUG 断言地址一致后 replay
    未捕获 --> 捕获被拒 : 全局锁定 set False 之后
    捕获被拒 --> [*] : RuntimeError
    可重放 --> [*] : serve 期只重放 不再变化
```

## 两层 wrapper 的嵌套：FULL 在外，PIECEWISE 在内

两层的安装时间一早一晚。

外层在模型加载时安装。`load_model`（`gpu_model_runner.py:5449-5478`）的末尾，如果 `cudagraph_mode.has_full_cudagraphs()` 成立并且没有开启 ubatching，就执行 `self.model = CUDAGraphWrapper(self.model, self.vllm_config, runtime_mode=CUDAGraphMode.FULL)`（`:5463-5469`，安装位置 `:5467`）。在更靠前的分支里，启用了 breakable cudagraph 时改装 `BreakableCUDAGraphWrapper`（`:5452`，见下文"两条替代路线"），开启了 ubatching 时安装 `UBatchWrapper`（`:5470`）。

内层在编译期安装。第 6 章的 `wrap_with_cudagraph_if_needed`（`vllm/compilation/backends.py:633-684`）给每个可编译片段包上一个同类的 wrapper，`runtime_mode=PIECEWISE`，三个选项是：`debug_log_enable` 只对第一个片段打开，`gc_disable` 对第一个以外的片段打开，`weak_ref_output` 只对最后一个片段打开。可编译片段从此既是编译单元，也是捕获单元。

```text
【示意图】两层 CUDAGraphWrapper 的嵌套包裹 (v0.27.1)
_model_forward 调用的 self.model
└─ CUDAGraphWrapper  runtime_mode=FULL     ← load_model :5467 安装
   └─ execution_fn   第 11 章生成的拼接源码
      ├─ submod_0 = CUDAGraphWrapper PIECEWISE   ← backends.py:633 包装
      │    └─ PiecewiseBackend → 全静态产物 Range(16,16)
      ├─ attention 内联函数  eager 经 ForwardContext 取当步元数据
      ├─ submod_2 = CUDAGraphWrapper PIECEWISE
      └─ submod_4 = CUDAGraphWrapper PIECEWISE   weak_ref_output
运行时按 cudagraph_runtime_mode 三选一:
  FULL      外层 replay 一整张图 内层全体透传 Python 不再执行
  PIECEWISE 外层透传 内层各 replay 各的图 attention 每次 eager
  NONE      两层全透传 片段产物按 range 查表直接调用
```

嵌套的工作方式如下。FULL 捕获时，上下文里的模式是 FULL，外层匹配，内层全部透传，于是整段 forward 被录进一张图，其中既有每个片段的产物 kernel，也有 eager 执行的 attention。FULL 重放时，内层 wrapper 的 Python 一行都不执行。PIECEWISE 捕获时，模式是 PIECEWISE，外层透传，内层逐个片段各自录制，attention 夹在片段的图之间，每次都真正执行。两套图同时存在于同一个进程里，由每一步的分派结果决定用哪一套。

## 捕获的时序：warmup、录制、锁定

这一步的输入是定稿的 `cudagraph_mode` 和捕获尺寸表，它们来自第 4 章的降级链。处理过程是：按注意力后端的支持程度协调出最终的模式，预先生成全部合法的键，再按清单逐个档位录制。输出是两个键集合，它们是分派的依据；另有一份捕获清单，清单用完就全局锁定。

按第 3 章的启动时间轴，初始化注意力后端时，按后端的支持程度协调出最终的模式，并预先生成全部合法的键（`gpu_model_runner.py:7115`、`:7200-7202`；`_check_and_update_cudagraph_mode` 定义在 `:7161`）。全部编译完成之后，才轮到 `capture_model`（`:6814-6918`）。它分三段。

**第一段，warmup。** 每个描述符先做若干次不使用图的空跑，次数由 `cudagraph_num_of_warmups` 决定，非 eager 模式下强制恰好为一次（`vllm/config/vllm.py:1432`）。空跑时上下文里的模式是 `NONE`，全部 wrapper 透传，模型以普通方式执行。这一步是必要的：各个后端要在这几次运行里完成惰性初始化、确定工作区、完成 autotune。这些一次性的副作用如果发生在录制期间，会被当作 kernel 序列录进图，重放时会重复执行，甚至地址漂移。warmup 之后立即 synchronize，把可能用到的辅助流上的工作全部完成。`_warmup_and_capture`（`:6920-6966`）的顺序是：不使用图的 warmup（`NONE`），synchronize，然后是 capturing run。

**第二段，录制。** synchronize 之后，以目标模式执行一次 capturing run，该捕获的 wrapper 在这一次运行里录图，也就是 `__call__` 的第四个分支。整个过程外面套着 `_freeze_gc` 上下文（`:6538-6548`）：先运行一次 `gc.collect`，再用 `gc.freeze` 冻结已有的对象。捕获期间 gc 移动对象会破坏录制的结果，除非显式打开 `VLLM_ENABLE_CUDAGRAPH_GC`。

录什么、按什么顺序录，由分派器的 `get_capture_descs()`（`vllm/v1/cudagraph_dispatcher.py:326-350`）给出的清单决定：PIECEWISE 的图先录，FULL 的图后录；每种模式内部按 `(num_tokens, num_active_loras)` 降序（`gpu_model_runner.py:6876-6885`；`:6829-6831` 的注释说明了原因：大尺寸先捕获，小尺寸复用池里的地址段）。大图先录，小图复用大图释放的地址段，这就是前面一节讲共享 graph pool 的原因。每个描述符之间再 synchronize 一次。tqdm 进度条上的 "Capturing CUDA graphs (decode, FULL)" 就来自这里。逐个描述符捕获的函数是 `_capture_cudagraphs`（`:6968-7018`），其中 ubatch 的阈值条件在 `:7001-7010`。

**第三段，锁定。** 全部录完之后，`set_cudagraph_capturing_enabled(False)` 全局锁定（`:6900`）。此后任何代码路径如果想再捕获，`validate_cudagraph_capturing_enabled` 直接抛 `RuntimeError`，这就是不变量 (c)。`lock_workspace()`（`:6907`）再把工作区的尺寸固定下来。锁定前后空闲显存的差就是这组图占用的显存，它与 "Graph capturing finished in %.0f secs, took %.2f GiB" 这条日志一起输出。锁定与第 8 章"一个实例只调用一次"是同一个想法：既然一切都已提前，服务期再进入捕获分支一定是 bug，不如直接报错。捕获开关的检查函数在 `vllm/compilation/monitor.py:87-105`，`capture_model` 里的检查在 `:6832`。

## `CudagraphDispatcher`：桶表与两种键

分派器的输入是本步的 `num_tokens`、是否等长 decode 批、LoRA 状态，以及本步允许和禁止的模式，它们来自 `execute_model` 对批的判断。分派器查桶表算出补齐后的尺寸，构造 `BatchDescriptor`，先尝试 FULL 的精确键，再尝试 PIECEWISE 的松弛键。输出是 `(runtime_mode, batch_descriptor)` 二元组，经 `set_forward_context` 交给 wrapper 层。

### 桶表：把任意 batch size 补齐到捕获档位

补齐（bucket padding）的核心是一张启动期预先计算的数组 `_compute_bs_to_padded_graph_size`（`vllm/v1/cudagraph_dispatcher.py:72-109`）。它把"任意 batch size 应当补齐到哪个档位"变成运行期的一次数组下标查询。构造规则是：捕获档位把数轴切成一段段左闭右开的区间，区间内的 batch size 一律向上取整到右端的档位，档位本身对应它自己。运行期不需要计算，也没有分支。

```text
【示意图】补齐表(设捕获档位 1 2 4 8 16 24 … max)
bs:      1  2  3  4  5  6  7  8  9 10 … 16 17 …
padded:  1  2  4  4  8  8  8  8 16 16 … 16 24 …
```

同一个函数里还有一条启动期的校验（`:93-109`）：`compile_sizes` 里每个不超过上限的尺寸，经补齐之后必须仍然是它自己，否则抛出 `ValueError`，并提示 "Use values from cudagraph_capture_sizes"。这条校验保证第 9 章为各个档位编译的全静态产物，恰好对应这里为同样的档位录制的图，编译用的尺寸表与捕获用的尺寸表严格对齐。

### LoRA 维度的档位

LoRA 维度同样按"值得区分的档位数"而不是"可能的取值数"来安排。`_get_lora_cases`（`:111-130`）在没有 LoRA 时只录 [0] 一档。打开 `cudagraph_specialize_lora` 时，录 [0]、2 的幂（直到 `max_loras`）以及 `max_loras+1` 各档，分派时用 bisect 向上取整到已经录制的档位（`:283-300`）。否则只录 [`max_loras+1`] 一档，分派时直接用它查键。

### 松弛键与精确键

两种键的松紧是本章分派语义的关键。它们由 `initialize_cudagraph_keys`（`:166-233`）生成，混合批的键对每个档位和每个 LoRA 档各构造一个。

| | 松弛键（PIECEWISE） | 精确键（FULL） |
|---|---|---|
| 键的形式 | `num_reqs=None`、`uniform=False` | `num_reqs` 和 `uniform` 原样写进键 |
| 原因 | 分片图的 kernel 只依赖 token 的总数，不关心这些 token 属于几个请求 | 源码注释（`:199-200`）说明，FA3 的 scheduler_metadata 计算依赖 num_reqs：请求数错了，注意力的调度就错 |
| decode 专用的补充 | 无 | 组合状态下（`separate_routine()` 成立，例如 `FULL_AND_PIECEWISE`）另外补一组 FULL 键（`:207-231`）：`uniform=True`，并且 `num_reqs=min(padded//query_len, max_num_seqs)`；档位裁剪到 [uniform_decode_query_len, query_len×max_num_seqs] 区间。等长 decode 批的请求数被精确地写进了键 |

松弛键换来的是键可以复用，精确键换来的是调度正确。键的松紧不是风格上的选择，它由 attention 后端需要的信息决定。松弛键在 `:201-202` 赋给 PIECEWISE。补齐后的描述符由 `_create_padded_batch_descriptor`（`:132-156`）构造，其中 FULL 等长批的 `num_reqs` 写在 `:143-148`。

### `dispatch` 的旁路条件与查键顺序

`dispatch`（`:235-324`）先检查旁路条件（`:274-281`）：键还没有初始化、模式为 `NONE`、`num_tokens` 超过 `max_cudagraph_capture_size`、允许的模式集合里只剩下 `NONE`。任何一个成立，就返回 `(NONE, BatchDescriptor(num_tokens))`。调用的一侧还会收紧允许的模式：profile run 和 force_eager 被限制为 `valid_modes={NONE}`；cascade attention 和 encoder-decoder 的第一步被排除 `FULL`，即 `invalid_modes={FULL}`，这两类批做 FA 的整图捕获不安全。

然后按"先 FULL，后 PIECEWISE"的顺序查键（`:307-318`）。FULL 用原来的键查；没有命中，就把键松弛成 `num_reqs=None, uniform=False`，再查 PIECEWISE。这个顺序就是优先级：能走整图就不走分片。

## 一步 decode 的例子

接着第 2 章的例子。有 3 个请求，分别调度 2、5、3 个 token，展平后一共 10 个 token。另外设一组对照：纯 decode 批，10 个请求各有 1 个 token，总数同样是 10。判断两种批的函数是 `_is_uniform_decode`（`gpu_model_runner.py:3912-3930`）：后一种批满足 `max_num_scheduled_tokens == 1 == uniform_decode_query_len` 并且总数吻合，是等长 decode 批；前一种不是。

```mermaid
sequenceDiagram
    autonumber
    participant R as GPUModelRunner
    participant D as CudagraphDispatcher
    participant B as 常驻输入buffer
    participant W as CUDAGraphWrapper
    participant P as PiecewiseBackend
    participant G as GPU
    R->>D: dispatch 10 个 token 混合批 [2 5 3]
    D-->>R: PIECEWISE 加 BatchDescriptor num_tokens=16 松弛键
    R->>R: pad_attn 仅 FULL 才补齐 注意力元数据仍描述 10 个真 token
    R->>B: 有效 10 行写入常驻 buffer 地址从未改变
    R->>W: set_forward_context 之内调用模型
    W->>W: 外层 FULL 模式不匹配 直接透传
    W->>P: 内层 PIECEWISE 匹配 逐片段查键
    P->>G: 各片段 replay 按 16 录制的图 attention 真跑
    G-->>R: hidden_states 16 行
    R->>R: logits_indices 取回 3 个请求各自的有效行
```

**混合批。** dispatch 查桶表，10 落在 (8, 16] 区间，补齐到 16。松弛键 `(16, None, False, False, 0)` 命中 PIECEWISE 的键集合，返回 `PIECEWISE`。分派的调用和补齐数的处理在 `execute_model` 里（`:4265-4299`），整体的编排是 `_determine_batch_execution_and_padding`（`:3932-4044`）。

随后 model runner 按补齐后的数准备输入。`_preprocess` 按 16 切片常驻 buffer（`:4401-4403`）：前 10 行是本步的数据，第 10 到 15 行是上一轮留下的数据。投机解码开启时这些行可能是 -1 占位，`clamp_(min=0)` 保证嵌入查表不越界（`:3562-3564`）。`pad_attn = cudagraph_mode == FULL`（`:4318`）为假，所以注意力元数据不做补齐，仍然精确描述 3 个请求、10 个 token。attention 是图外的算子，它经 `ForwardContext` 拿到的是真实的元数据，补齐行算出的结果没有人使用。构造注意力元数据的调用在 `:4378-4392`：FULL 传入补齐后的值，PIECEWISE 传入 None。

进入 `set_forward_context(num_tokens=16, cudagraph_runtime_mode=PIECEWISE, batch_descriptor=…)` 之后（`:4432-4456`），外层的 FULL wrapper 模式不匹配，透传；execution_fn 顺序执行；每个片段的内层 wrapper 查到键 `(16, None, False, …)` 命中，DEBUG 级别先断言输入地址与捕获时一致，然后各自 replay。每个片段提交一次，attention 真正执行两次。输出是 16 行 hidden_states，图外按 `logits_indices`（[1, 6, 9]，第 2 章）取出各请求的最后一行去算 lm_head。

**等长 decode 批。** 这条路径更短。dispatch 判定是等长批，构造精确键 `(16, 16, True, False, 0)`，其中 `num_reqs=min(16//1, max_num_seqs)=16`，补齐出来的 6 个请求被显式写进了键。它直接命中 FULL 的键集合，返回 `FULL`。这时 `pad_attn` 为真，注意力元数据也补齐到 16 个请求：块表的补齐行填 `NULL_BLOCK_ID`（保留的空块，`:2338-2340`），这些补齐出来的请求的 KV 读写指向空块，用一点算力换取形状完全静态。执行时外层的 FULL wrapper 匹配，一次 replay 提交整段 forward。内层 PIECEWISE wrapper 的 Python 一行都不执行，几十个片段的 launch 合成一次。

**超过捕获上限的批。** 这是第三条路径。如果 `num_tokens` 超过 `max_cudagraph_capture_size`，dispatch 返回 `NONE`。这时不补齐，两层 wrapper 都透传，片段的产物按第 9 章的方式查 range 表直接调用，区间产物本身覆盖任意大小。这就是 FULL 模式保留 piecewise 结构的用处：捕获上限之外的批仍然有编译产物可用，CPU 开销低于纯 eager。

`_determine_batch_execution_and_padding` 里还有几处相关的处理：对 force_eager、cascade attention、encoder 的模式限制在 `:3977-3989`；序列并行的补齐在 `:3975`；`CUDAGraphStat` 每步采样在 `:4029-4036`；数据并行下的协同在 `:4001-4027`。

## 两条替代路线

### breakable cudagraph

breakable cudagraph（可断开的捕获）解决的问题是：有些模型架构还没有接入 torch.compile 的流程，但同样需要消除 launch 开销。这条路线完全绕开 torch.compile，用一个 capture 上下文驱动整个 forward。

做法如下。遇到用 `eager_break_during_capture`（`vllm/compilation/breakable_cudagraph.py:59-117`）装饰的算子时，也就是 attention 和 KV cache 的 custom op，结束当前的捕获段，以弱引用的实参用 eager 方式执行这个算子，把这个 callable 记录到段表里，然后开始新的捕获段。捕获的产物是一个混合的列表，其中既有各段的 `CUDAGraph.replay`，也有各段之间的 eager callable；replay 就是按顺序执行这个列表。模块的 docstring 说明灵感来自 sglang#19102。捕获上下文是 `BreakableCUDAGraphCapture`（`:125-230`），按顺序执行的 replay 在 `:212-214`。

这条路线有两条硬性约束。第一，被装饰的算子必须写调用方传入的 `out=` buffer；如果它返回新分配的张量，返回值的地址每次都会变，后面的段就接不上。第二，装饰器必须放在最外层；否则像 PD 分离场景下的 `maybe_transfer_kv_layer` 这类宿主侧的副作用会被录进图，重放时卡住。约束的说明在 `:70-81`。

它和标准的 `CUDAGraphWrapper` 用同一套分派约定，但有两点不同：`BreakableCUDAGraphWrapper`（`:246`）接受任意非 `NONE` 的模式（`:310-324`）；每个描述符只运行一次 gc，而不是每段一次（`:368-376`）。

什么时候选用它：开关 `VLLM_USE_BREAKABLE_CUDAGRAPH` 默认关闭；对 DeepseekV4、KimiK3、MiniMaxM3Sparse 等没有接入 torch.compile 的架构自动打开，并且把 compilation mode 设为 `NONE`（`vllm/config/vllm.py:1211-1241`）。

### `use_inductor_graph_partition`

`use_inductor_graph_partition`（由 Inductor 一侧做分区）解决的问题是：第 6 章的切分发生在 vLLM 的 FX 层，切分算法和 wrapper 的安装这两部分逻辑都要 vLLM 自己维护。这条路线把"在哪里切"全部交给 Inductor。

做法如下。编译期通过 `inductor_partition_rule_context`（`vllm/compilation/partition_rules.py:41-74`）把 `torch._inductor.config.custom_should_partition_ops` 设为 splitting_ops。于是 Inductor 的调度器在代码生成阶段，也就是全部图 pass 和融合都完成之后，按这些算子分区；docstring 说明的正是这个时机。Inductor 里的图划分见 [17-端到端-编译流程回顾与完整追踪](../01-Inductor编译器/17-端到端-编译流程回顾与完整追踪.md)。同时注册 `set_customized_partition_wrappers`（`maybe_use_cudagraph_partition_wrapper`，`vllm/compilation/decorators.py:724-780`），让每个 Inductor 分区自动得到与上文两层 wrapper 相同的静态图 wrapper：PIECEWISE 模式，0 号分区输出日志，0 号以外的分区屏蔽 gc，最后一个分区使用弱引用输出。

代价是，切分被推迟到全部 pass 和融合之后才发生，vLLM 对"图在 pass 阶段是什么样"和"最终在哪里切"不再有统一的控制；换来的是少维护一套切分逻辑。

什么时候选用它：配置项打开就切换到这条路线。这时 `wrap_with_cudagraph_if_needed` 原样返回（`:655-659`），安装 wrapper 的职责全部交给 Inductor 分区。捕获机制是同一种，安装的位置有两处。

## 统计与日志：补齐的浪费有多大

补齐不是没有代价的：10 补到 16，这一步 GPU 多算 60% 的行。`CUDAGraphStat`（`vllm/compilation/cuda_graph.py:32-37`）把这项代价记成四个字段：`num_unpadded_tokens`、`num_padded_tokens`、`num_paddings`、`runtime_mode`，每一步在批的判断处采样一次。`CUDAGraphLogging`（`:40-124`）再把它们聚合成一张 markdown 表，四个字段加上观测次数共五列，按观测频次降序排列，表头附上当前的模式和捕获档位。打开的方式是命令行的 `--cudagraph-metrics`（`vllm/engine/arg_utils.py:1438`），由 metrics logger 周期性地输出（`vllm/v1/metrics/loggers.py:119-123`）。

这张表可以直接回答"捕获档位配得是否合适"：如果大量的步从 9、10、11 补到 16，就应该把档位加密到步长 4。DEBUG 级别的 replay 地址断言是另一部分可观测性。静态地址这条不变量一旦被违反，结果不是性能下降，而是计算错误，所以用断言而不是用指标来检查。

## 小结

- capture 记录的是地址而不是值：输入拷进固定的地址，输出的地址被固定。（P2）
- 所有的图共用平台一级的 graph pool，大图先录，小图复用地址段。（P2）
- 两层 wrapper 按运行时模式精确匹配，不匹配就透传。（P5）
- 分派器用一张桶表和两种键，FULL 用精确键，PIECEWISE 用松弛键。（P7）
- 录完就全局锁定，服务期没有捕获、没有决定、没有分配。（P1、P2）

本章的机制主要服务于 P2：第 2、7、11 章的三项安排（输入地址固定、图内不分配、中间显存及时释放）在这里换成"每一步一次查表，一次 replay"。它同时是 P1 在 GPU 侧的对应。P7（shape 是推理编译的核心矛盾）在本章的结果是，shape 的变化最终归结为一张档位有限的桶表。编译产物可以由 FxGraphCache 和 handle 缓存，见[第 13 章](13-编译缓存与AOT.md)；捕获本身不能持久化，每次启动都要重新录制，缓存的作用是让重新录制之前的编译全部省掉。

## 参考资料

1. [vLLM design doc — CUDA Graphs](https://docs.vllm.ai/en/stable/design/cuda_graphs/) — 仅作背景叙述（静态 buffer 的语义、捕获尺寸与补齐）
2. [vLLM design doc — torch.compile](https://docs.vllm.ai/en/latest/design/torch_compile/) — 仅作背景叙述（piecewise 捕获与编译的关系，`config/compilation.py:1147-1155` 的注释）
3. [vLLM design doc — Optimization Levels](https://docs.vllm.ai/en/latest/design/optimization_levels/) — 仅作背景叙述（`cudagraph_mode` 的组合状态，见第 4 章）
4. [vLLM blog — Introduction to torch.compile and How It Works with vLLM (2025-08-20)](https://vllm.ai/blog/2025-08-20-torch-compile) — 仅作背景叙述
5. [RFC issue #6378 — A Graph Optimization System in vLLM using torch.compile](https://github.com/vllm-project/vllm/issues/6378) — 仅作背景叙述
6. [PyTorch blog — PyTorch + vLLM](https://pytorch.org/blog/pytorch-vllm-%E2%99%A5%EF%B8%8F/) — 仅作背景叙述
7. [vLLM v0.8.1 设计文档 — torch_compile（历史版）](https://docs.vllm.ai/en/v0.8.1/design/v1/torch_compile.html) — 仅作背景叙述（演进对比：早期是单个 wrapper 捕获，现在是两层嵌套）

## 源码锚点索引

| 锚点 | 内容 |
|---|---|
| `vllm/compilation/cuda_graph.py:32-37`（`CUDAGraphStat`） | 每步补齐统计的四个字段 |
| `vllm/compilation/cuda_graph.py:40-124`（`CUDAGraphLogging`） | 聚合成 markdown 指标表，按频次降序 |
| `vllm/compilation/cuda_graph.py:127-135`（`CUDAGraphEntry`） | 图条目：cudagraph、output、input_addresses |
| `vllm/compilation/cuda_graph.py:138-142`（`CUDAGraphOptions`） | `debug_log_enable`、`gc_disable`、`weak_ref_output` |
| `vllm/compilation/cuda_graph.py:145`（`CUDAGraphWrapper`） | 按 `BatchDescriptor` 为键的 capture 和 replay 包装 |
| `vllm/compilation/cuda_graph.py:161-167` | docstring：wrapper 不持有静态输入 buffer |
| `vllm/compilation/cuda_graph.py:170-176` | `_all_instances` 弱引用集合与 `clear_all_graphs` |
| `vllm/compilation/cuda_graph.py:200` | 取平台全局的 graph pool |
| `vllm/compilation/cuda_graph.py:211`（`__getattr__`） | 属性透传给 runnable |
| `vllm/compilation/cuda_graph.py:233-263`（`__call__`） | 四个分支：没有上下文、`NONE`、模式不匹配、匹配 |
| `vllm/compilation/cuda_graph.py:265-344`（capture） | 校验 `:277`；记录地址 `:279`；gc 的替换 `:286-301`；登记池 `:304`；录制 `:313`；弱引用 `:325-332` |
| `vllm/compilation/cuda_graph.py:346-361`（replay） | DEBUG 级地址断言之后一次 replay，返回弱引用输出 |
| `vllm/forward_context.py:29-58`（`BatchDescriptor`） | 图的键：`num_tokens`、`num_reqs`、`uniform`、两个 LoRA 字段 |
| `vllm/forward_context.py:131-149`（`ForwardContext`） | `cudagraph_runtime_mode` 与 `batch_descriptor` 字段 |
| `vllm/forward_context.py:312-316` | 便捷路径：给出 `num_tokens` 就构造默认的描述符 |
| `vllm/v1/cudagraph_dispatcher.py:15`（`CudagraphDispatcher`） | 分派器：键集合是"运行时可分派图的唯一事实源"（docstring `:23-24`） |
| `vllm/v1/cudagraph_dispatcher.py:72-109`（`_compute_bs_to_padded_graph_size`） | 补齐表；`compile_sizes` 不被补齐改变的校验 `:93-109` |
| `vllm/v1/cudagraph_dispatcher.py:111-130`（`_get_lora_cases`） | LoRA 捕获档：[0]；[0] 加 2 的幂与 `max_loras+1`；[`max_loras+1`] |
| `vllm/v1/cudagraph_dispatcher.py:132-156`（`_create_padded_batch_descriptor`） | FULL 等长批的 `num_reqs` 写法 `:143-148` |
| `vllm/v1/cudagraph_dispatcher.py:166-233`（`initialize_cudagraph_keys`） | 松弛键给 PIECEWISE `:201-202`；FA3 精确键的注释 `:199-200`；decode 的 FULL 键 `:207-231` |
| `vllm/v1/cudagraph_dispatcher.py:235-324`（`dispatch`） | 旁路条件 `:274-281`；LoRA 的 bisect `:283-300`；先 FULL 后 PIECEWISE `:307-318` |
| `vllm/v1/cudagraph_dispatcher.py:326-350`（`get_capture_descs`） | PIECEWISE 先、FULL 后，各按 `(num_tokens, num_active_loras)` 降序 |
| `vllm/v1/worker/gpu_model_runner.py:2338-2340` | 块表的补齐行填 `NULL_BLOCK_ID`，补齐出来的请求指向空块 |
| `vllm/v1/worker/gpu_model_runner.py:3562-3564` | 投机解码开启时 `input_ids` 做 `clamp(min=0)`，防止查表越界 |
| `vllm/v1/worker/gpu_model_runner.py:3912-3930`（`_is_uniform_decode`） | 等长 decode 批的判断 |
| `vllm/v1/worker/gpu_model_runner.py:3932-4044`（`_determine_batch_execution_and_padding`） | 分派的编排：对 force_eager、cascade、encoder 的模式限制 `:3977-3989`；序列并行的补齐 `:3975`；`CUDAGraphStat` 每步采样 `:4029-4036`；数据并行的协同 `:4001-4027` |
| `vllm/v1/worker/gpu_model_runner.py:4265-4299` | `execute_model` 里的分派调用与补齐数的处理 |
| `vllm/v1/worker/gpu_model_runner.py:4318` | `pad_attn = cudagraph_mode == FULL`：只有 FULL 才补齐元数据 |
| `vllm/v1/worker/gpu_model_runner.py:4378-4392`（`_build_attention_metadata` 的调用） | FULL 传入补齐后的值，PIECEWISE 传入 None |
| `vllm/v1/worker/gpu_model_runner.py:4401-4403` | `_preprocess` 按补齐数切片常驻 buffer |
| `vllm/v1/worker/gpu_model_runner.py:4432-4456` | `set_forward_context` 包住 `_model_forward` |
| `vllm/v1/worker/gpu_model_runner.py:5449-5478`（`load_model`） | 外层的安装：breakable `:5452`、FULL `:5463-5469`、UBatch `:5470` |
| `vllm/v1/worker/gpu_model_runner.py:6538-6548`（`_freeze_gc`） | 捕获期的 `gc.freeze`，由 `VLLM_ENABLE_CUDAGRAPH_GC` 控制 |
| `vllm/v1/worker/gpu_model_runner.py:6558-6562` | ROCm 上引擎关闭时 `clear_all_graphs` 提前释放图，避免延迟析构报 HSA fault |
| `vllm/v1/worker/gpu_model_runner.py:6814-6918`（`capture_model`） | 检查 `:6832`；降序捕获 `:6876-6885`；锁定 `:6900`；`lock_workspace` `:6907` |
| `vllm/v1/worker/gpu_model_runner.py:6829-6831` | 注释：大尺寸先捕获，小尺寸复用池里的地址段 |
| `vllm/v1/worker/gpu_model_runner.py:6920-6966`（`_warmup_and_capture`） | 不使用图的 warmup（`NONE`），synchronize，capturing run |
| `vllm/v1/worker/gpu_model_runner.py:6968-7018`（`_capture_cudagraphs`） | tqdm 逐个描述符；ubatch 的阈值条件 `:7001-7010` |
| `vllm/v1/worker/gpu_model_runner.py:7115`、`:7200-7202` | 按注意力后端协调模式之后初始化分派键（`_check_and_update_cudagraph_mode` 定义在 `:7161`） |
| `vllm/compilation/backends.py:633-684`（`wrap_with_cudagraph_if_needed`） | 内层的 PIECEWISE 包装和首末片段的选项（见第 6 章） |
| `vllm/compilation/monitor.py:87-105` | 捕获开关：`validate_cudagraph_capturing_enabled`、`set_cudagraph_capturing_enabled` |
| `vllm/compilation/partition_rules.py:41-74`（`inductor_partition_rule_context`） | 设置 `custom_should_partition_ops`，交给 Inductor 分区 |
| `vllm/compilation/decorators.py:724-780`（`maybe_use_cudagraph_partition_wrapper`） | 每个 Inductor 分区自动包上同类的 wrapper |
| `vllm/compilation/breakable_cudagraph.py:59-117`（`eager_break_during_capture`） | 断点装饰器：结束当前段，eager 执行，记录，开始新段；约束 `:70-81` |
| `vllm/compilation/breakable_cudagraph.py:125-230`（`BreakableCUDAGraphCapture`） | 段表 capture 上下文；replay 就是按顺序执行 `:212-214` |
| `vllm/compilation/breakable_cudagraph.py:246`（`BreakableCUDAGraphWrapper`） | 接受任意非 `NONE` 的模式 `:310-324`；每个描述符一次 gc `:368-376` |
| `vllm/config/compilation.py:53-103`（`CUDAGraphMode`） | 组合状态，以及 `decode_mode` 和 `mixed_mode` 的拆解 |
| `vllm/config/compilation.py:607-659` | `cudagraph_mode`、`cudagraph_num_of_warmups`、`cudagraph_copy_inputs` 字段 |
| `vllm/config/compilation.py:1147-1155` | NOTE：FULL 在 FX 图之外捕获，但保留 piecewise 结构（PR #20059） |
| `vllm/config/compilation.py:1368`（`resolve_cudagraph_mode_and_sizes`） | 按注意力后端的支持程度降级（见第 4 章） |
| `vllm/config/vllm.py:1211-1241` | breakable 对没有接入 torch.compile 的架构自动启用，并把 mode 设为 `NONE` |
| `vllm/config/vllm.py:1432` | 非 eager 模式强制 `cudagraph_num_of_warmups=1` |
| `vllm/platforms/interface.py:1152-1159`（`get_global_graph_pool`） | 平台一级的单例图内存池 |
| `vllm/distributed/device_communicators/pynccl_allocator.py:63-65`、`:169-198` | `set_graph_pool_id`：捕获期 NCCL 的分配进出池的管理 |
| `vllm/engine/arg_utils.py:1438` | `--cudagraph-metrics` 开关 |
| `vllm/v1/metrics/loggers.py:119-123` | `CUDAGraphLogging` 的装配 |
