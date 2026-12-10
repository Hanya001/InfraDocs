# 附录 A 术语表中英对照

本附录收录本篇用到的 99 个术语，按主题分成十一组：引擎与调度、编译模式与配置、Dynamo 前端、图与切分、算子层、后端编译、Shape 机制、Pass 与融合、运行时执行、缓存、调试。每组一张表，给出术语的英文名、中文名、讲解它的章节和一段说明。各组之后是几组容易混淆的词的辨析，以及原书七条命题的编号对照。

本篇对术语的写法有统一的约定：类名、函数名、字段名、环境变量名和文件名保持英文原样，用等宽字体排印；一个术语第一次出现时写成“中文（English）”，之后使用原文更常见的叫法。“讲解章节”一栏给出系统讲解这个术语的章节；有的术语在第 3 章的全景图里先出现，后面才有专门的讲解，这一栏把两处都列出来。

## 引擎与调度（vLLM V1）

| 术语 | 中文名 | 讲解章节 | 说明 |
|---|---|---|---|
| `AsyncLLM` | 异步推理前端 | [第 2 章](02-vLLM-V1引擎最小背景.md) | API server 一侧的入口。它接收请求，经 `add_request` 校验并打包，生成 `EngineCoreRequest` 消息，通过 ZMQ 发给 `EngineCore` 进程；同时由后台的 `output_handler` 任务把引擎回传的输出发回各个请求的输出流。 |
| `EngineCore` | 引擎核心进程 | [第 2 章](02-vLLM-V1引擎最小背景.md) | 与前端分开的独立进程，编译发生在这一侧。它在 `run_busy_loop` 里循环处理输入队列：有请求时立即调用一次 `step`，完成调度、执行、更新三件事，产出 `EngineCoreOutputs` 并经 ZMQ 回传前端；空闲时阻塞在输入队列上等待新请求。 |
| `Scheduler` | 调度器 | [第 2 章](02-vLLM-V1引擎最小背景.md) | 每一步在 `token_budget`（等于 `max_num_scheduled_tokens`）的预算内，为每个请求决定本步计算多少个 token，产出一份 `SchedulerOutput` 交给 `step` 去执行。运行中的请求优先于等待队列中的请求。 |
| `SchedulerOutput` | 调度器输出 | [第 2 章](02-vLLM-V1引擎最小背景.md) | 调度器每一步产出的结果。其中两个重要的字段是 `num_scheduled_tokens: dict[str, int]`（请求号到本步 token 数的映射）和 `total_num_scheduled_tokens`（全部请求的 token 数之和，也就是编译图唯一的符号维 `num_tokens`）。 |
| continuous batching | 连续批处理 | [第 2 章](02-vLLM-V1引擎最小背景.md) | 推理服务没有固定迭代边界的批处理方式。请求随到随加入同一个 batch，算完一个 token 就走一步，请求结束就退出，不必等整批凑齐或算完。 |
| chunked prefill | 分块预填充 | [第 2 章](02-vLLM-V1引擎最小背景.md) | 把长 prompt 切成多块、跨多步调度，使 prefill 和 decode 两种负载可以混在同一个 batch 里。 |
| ragged batch | 参差批 | [第 2 章](02-vLLM-V1引擎最小背景.md) | 一个 batch 里各个请求的 token 数互不相同。`_prepare_inputs` 用 `np.repeat` 和 `cumsum` 把“请求 × token”的二维结构展平成一维的 token 流，并产出 `req_indices`、`query_start_loc`、`positions` 三组下标。 |
| `GPUModelRunner` | GPU 模型执行器 | [第 2 章](02-vLLM-V1引擎最小背景.md) | 执行侧的总入口：构造输入、调用编译后的模型、采样。每一步由它的 `execute_model` 驱动。 |
| `InputBatch` | 持久输入批状态 | [第 2 章](02-vLLM-V1引擎最小背景.md) | 常驻内存的结构，保存当前在批的全部请求的 token 表、块表、采样参数等状态。每一步的 `_update_states` 只做增删改：结束的请求移出，新请求写入空位，其余请求原地更新，不重建任何容器。 |
| `ForwardContext` | 前向上下文 | [第 2 章](02-vLLM-V1引擎最小背景.md) | `vllm/forward_context.py` 里用模块级全局变量保存的运行时元数据。`GPUModelRunner` 在调用模型之前通过 `set_forward_context` 把本步的 `attn_metadata`、`cudagraph_runtime_mode`、`batch_descriptor` 等装进去，attention 层在运行时用 `get_forward_context()` 读取。计算图因此可以保持静态，每步变化的信息从图外传入。 |
| `attn_metadata` | 注意力元数据 | [第 2 章](02-vLLM-V1引擎最小背景.md) | 每层 attention 计算所需要的变长序列信息，例如 `num_actual_tokens`、`max_query_len`、`query_start_loc`、`seq_lens`、`block_table`、`slot_mapping`。它每步都变，也不是模型 forward 的参数，所以不进入计算图，而是在运行时经 `ForwardContext` 传给 attention。 |
| `logits_indices` | logits 下标 | [第 2 章](02-vLLM-V1引擎最小背景.md) | 每个请求的最后一个 token 在展平序列中的位置。不做推测解码时它就是 `query_start_loc[1:] - 1`，做推测解码时由 `spec_decode_metadata` 提供。`execute_model` 在 forward 返回之后执行 `hidden_states[logits_indices]`，再调用 `compute_logits`（语言模型头，lm_head）；lm_head 和采样因此留在编译图之外。 |

## 编译模式与配置

| 术语 | 中文名 | 讲解章节 | 说明 |
|---|---|---|---|
| `OptimizationLevel` | 优化级别 | [第 1 章](01-为何推理服务需要torch-compile.md)、[第 4 章](04-配置体系与优化级别.md) | 命令行 `-O0` 到 `-O3` 对应的枚举，默认是 O2。它决定开启哪些融合（通过 `pass_config` 里的各个开关）以及使用哪种 CUDA Graph 模式：O0 不编译、不用 CUDA Graph；O1 加上编译、分段的 CUDA Graph 和基础融合；O2 再加上整图 CUDA Graph 和通信融合；O3 目前与 O2 相同。 |
| `CompilationMode` | 编译模式 | [第 4 章](04-配置体系与优化级别.md) | 决定走哪条编译流水线的枚举，共四个取值。`NONE`（0）完全用 eager 方式执行；`STOCK_TORCH_COMPILE`（1）使用标准的 `torch.compile`，把一张整图直接交给上游；`DYNAMO_TRACE_ONCE`（2）只做一次 Dynamo trace，丢掉 guards 之后不再重编译，CPU 平台默认使用这一档；`VLLM_COMPILE`（3）走 vLLM 自定义的 `VllmBackend`。 |
| `VLLM_COMPILE` | vLLM 自定义编译 | [第 4 章](04-配置体系与优化级别.md) | `CompilationMode` 的取值 3。计算图按 attention 切分成片段，再逐个片段交给 Inductor 编译，也就是 `VllmBackend` 的 piecewise 流水线。 |
| `enforce_eager` | 强制 eager | [第 4 章](04-配置体系与优化级别.md) | 设为 True 时等价于 `mode=NONE` 加 `cudagraph_mode=NONE`，关闭全部编译和 CUDA Graph 捕获；worker 侧只有在它为 False 时才会调用 `capture_model()`。它优先于一切默认值。 |
| `CompilationConfig` | 编译配置 | [第 4 章](04-配置体系与优化级别.md) | 存放全部编译相关字段的容器类，定义在 `vllm/config/compilation.py`。用户通过 `-cc` 传入的值在这里由 `VllmConfig.__post_init__` 按固定顺序处理，最后得到一份所有字段都已确定的配置，交给 `VllmBackend`。 |
| `-cc` / `--compilation-config` | 编译配置参数 | [第 4 章](04-配置体系与优化级别.md) | 用来覆写 `CompilationConfig` 字段的命令行参数。既可以传一段 JSON，也可以用点路径只写单个字段，例如 `-cc.pass_config.fuse_norm_quant=true`。 |
| `CUDAGraphMode` | CUDA Graph 模式 | [第 1 章](01-为何推理服务需要torch-compile.md)、[第 4 章](04-配置体系与优化级别.md) | 运行时实际使用的单态有 `NONE`、`PIECEWISE`、`FULL` 三种。配置时还可以取两种组合态，`FULL_DECODE_ONLY = (FULL, NONE)` 和 `FULL_AND_PIECEWISE = (FULL, PIECEWISE)`；组合态是一个二元组，分别给出纯 decode 批和混合批各自使用的单态。v1 的默认值是 `FULL_AND_PIECEWISE`，即 decode 批用整图、混合批用分段的图。 |

## Dynamo 前端

| 术语 | 中文名 | 讲解章节 | 说明 |
|---|---|---|---|
| guard | 守卫条件 | [第 5 章](05-Dynamo前端与一次捕获.md) | Dynamo 在 trace 时记录下来的一组断言，例如输入张量的 dtype、device 和形状。此后每次调用先对这些断言求值：全部成立就复用已有的编译产物，任何一条不成立就重新 trace 并重新编译。 |
| `skip_all_guards_unsafe` | 跳过全部 guards | [第 5 章](05-Dynamo前端与一次捕获.md) | torch 2.10 及以上版本提供的 `guard_filter_fn`（guard 过滤函数）。vLLM 把它写进 `torch.compile` 的 options，Dynamo 生成的 guard 列表于是被过滤成空列表：只 trace 一次，此后不再评估任何 guard。旧版 torch 没有这个函数时，用一个对每条 guard 都返回 False 的 lambda 做等价的替代。函数名里的 unsafe 表示它不做任何检查，正确性依靠“负载封闭、不存在需要第二次 trace 的输入”这条不变量。 |
| `fail_on_recompile` | 重编译即失败 | [第 5 章](05-Dynamo前端与一次捕获.md) | 用 `torch.compiler.set_stance("fail_on_recompile")` 设置的编译姿态（stance）：一旦发生重新 trace 就直接抛错。它只在为调试保留的路径上使用（`evaluate_guards` 打开、没有使用字节码钩子），从第二次调用起包住每一次调用，把“永不重新捕获”从约定变成运行时断言。 |
| `mark_dynamic` | 标注动态维 | [第 5 章](05-Dynamo前端与一次捕获.md) | `torch._dynamo.mark_dynamic(arg, dims)`，把输入张量的指定维度声明为符号维（`SymInt`）。vLLM 的 `support_torch_compile` 装饰器在默认的 BACKED 方式下用它标注动态输入。 |
| `mark_unbacked` | 标注无界符号维 | [第 5 章](05-Dynamo前端与一次捕获.md) | `torch._dynamo.decorators.mark_unbacked`，把某一维声明为无界符号（UNBACKED）。这样的符号不产生 guard，Dynamo 也不会按 0、1 这样的具体取值去特化它；`hint_override` 参数把当前的具体尺寸作为提示传给 fake tensor 传播。符号没有上界，实际的尺寸由按区间编译的产物来覆盖。 |
| BACKED / UNBACKED symbol | 有界符号 / 无界符号 | [第 5 章](05-Dynamo前端与一次捕获.md) | 符号维 `SymInt` 的两种形态。BACKED 符号带有由真实张量推出的上下界，Dynamo 默认会把取值为 0、1 的情形特化，guard 里因此会出现 `s0 >= 2` 这样的断言；UNBACKED 符号没有界，Dynamo 保证不为它加 guard。vLLM 由 `DynamicShapesConfig` 的 `type` 字段在两者之间选择，默认是 BACKED。 |
| `traced_files` | 被 trace 的源文件集 | [第 5 章](05-Dynamo前端与一次捕获.md) | 一个集合，记录本次 trace 经过的全部 Python 源文件。`forward` 所在的文件先被记入；vLLM 再用 `unittest.mock.patch` 包住 Dynamo 的内联入口 `InliningInstructionTranslator.inline_call_`，每个被内联函数所在的文件也随之记入。进入缓存哈希的是这些文件的内容而不是路径，所以改了模型代码，缓存就自动失效。 |
| bytecode hook | 字节码钩子 | [第 5 章](05-Dynamo前端与一次捕获.md) | 用 `torch._dynamo.convert_frame.register_bytecode_hook` 注册的钩子。Dynamo 完成字节码变换之后回调它，它把变换后的字节码保存到 `self._compiled_bytecode`；此后每次调用由 `_dispatch_to_compiled_code` 在进入时把 `cls.forward.__code__` 换成这份变换后的字节码，退出时再换回。运行时的调用链因此不再经过 Dynamo，也不评估 guard。 |
| `fullgraph` | 全图模式 | [第 5 章](05-Dynamo前端与一次捕获.md) | `torch.compile(..., fullgraph=True)`：禁止 graph break，捕获必须一次成功。vLLM 用 `fullgraph=True, dynamic=False` 发起编译，保证只得到一张整图，并且动态性只来自显式标注。 |

## 图与切分

| 术语 | 中文名 | 讲解章节 | 说明 |
|---|---|---|---|
| FX `GraphModule` | FX 图模块 | [第 3 章](03-编译栈全景架构.md) | Dynamo 捕获的计算图，也是后续所有变换的中间表示。它的节点是 aten 算子或自定义算子的调用，每个节点的 `meta` 里保存着 `example_value`。 |
| `splitting_ops` | 切分算子表 | [第 4 章](04-配置体系与优化级别.md)、[第 6 章](06-Piecewise切分.md) | FX 图在这些算子处被切成片段。默认值是 `_attention_ops` 列出的 13 个注意力算子，再加上 `unified_kv_cache_update` 和 `unified_mla_kv_cache_update`；传空表 `[]` 表示不切分，做整图编译；用户也可以显式写出算子名。 |
| piece / piecewise graph | 片段 | [第 3 章](03-编译栈全景架构.md)、[第 6 章](06-Piecewise切分.md) | 计算图按切分算子切开之后得到的子图。以 Llama 为例，切分后只有三类可编译片段：第一处 attention 之前的、相邻两处 attention 之间的（出现 N−1 次）、最后一处 attention 之后的；同构的片段共用同一份编译产物。 |
| splitting piece | 切分点片段 | [第 6 章](06-Piecewise切分.md) | 切分算子（attention）本身所在的片段。它不进入 Inductor，保持原来的源码形态，运行时以 eager 方式执行；其余片段是可编译的 piece，交给 Inductor 编译。 |
| `split_module` | FX 切分工具 | [第 6 章](06-Piecewise切分.md) | `torch.fx.passes.split_module.split_module`，torch 自带的按分区函数切图的工具。vLLM 传给它的分区函数只是一次查表（`lambda node: node_to_subgraph_id[node]`）：切在哪里由 vLLM 的算法决定，怎样切由这个工具执行。调用时传入 `keep_original_order=True`，因为图里有原地修改，重排节点会改变语义。 |
| `PiecewiseCompileInterpreter` | 逐片段编译解释器 | [第 6 章](06-Piecewise切分.md) | 由 `torch.fx.passes.shape_prop.ShapeProp` 改造而来的 `fx.Interpreter`。它让 fake 值沿图流动一遍，在每个待编译的 `call_module` 处得到这个片段的实参（哪些位置是张量、哪些位置是 `SymInt`），就地构造 `PiecewiseBackend`，并把这个片段在全部区间上的编译一次做完。 |
| fake tensor | 假张量 | [第 3 章](03-编译栈全景架构.md) | 只携带元数据（shape、stride、dtype）、不分配真实数据的张量。编译期各阶段之间传递的都是 fake tensor，不做真实计算。 |
| `example_value` | 示例值 | [第 6 章](06-Piecewise切分.md) | Dynamo 为每个 FX 节点保存在 `node.meta["example_value"]` 里的 fake 值。解释器依靠它传播 fake 值：`call_module` 的输出直接取自输出节点的 `example_value`，不真正执行子模块。 |

## 算子层

| 术语 | 中文名 | 讲解章节 | 说明 |
|---|---|---|---|
| `unified_attention_with_output` | 统一注意力算子 | [第 7 章](07-自定义算子边界与vllm-ir.md) | vLLM 把各家 attention 后端统一成的一个不透明自定义算子。它的输出张量由调用方先分配好再传进来，算子在 schema 里声明自己会原地写入这个输出。对编译器来说它是一个普通的算子节点，所以能被 Dynamo trace，并留在一张整图里。 |
| `direct_register_custom_op` | 直注册自定义算子 | [第 7 章](07-自定义算子边界与vllm-ir.md) | vLLM 自己写的算子注册函数（`vllm/utils/torch_utils.py`）。它不使用官方的 `torch.library.custom_op`，因为后者要考虑复杂的分发逻辑，开销明显；它用 `infer_schema` 推出 schema，然后直接执行 `lib.define`、`lib.impl`、`lib._register_fake` 三步注册。注册出来的算子在 FX 图里是普通的 `call_function` 节点，运行时没有额外的 Python 包装层。 |
| fake impl | 假实现 | [第 7 章](07-自定义算子边界与vllm-ir.md) | 注册自定义算子时用 `_register_fake` 提供给 Dynamo 的假实现。它只说明输出的元数据，不做真实计算。`unified_attention_with_output` 的 fake impl 是彻底的空操作，直接返回 None，因为输出的形状已经由调用方传入的 `output` 张量携带；Dynamo 得到它就不再进入算子内部。 |
| `mutates_args` | 可变参数声明 | [第 7 章](07-自定义算子边界与vllm-ir.md) | 在自定义算子的 schema 中声明哪些参数会被原地写入。functionalization 据此判断这个算子的副作用，这是自定义算子能被正确编译的前提。 |
| `vllm_ir` | vLLM 自定义 IR 命名空间 | [第 7 章](07-自定义算子边界与vllm-ir.md) | 用 `Library("vllm_ir", "FRAGMENT")` 注册的算子库。`rms_norm` 这类适合融合的算子以整块节点的形态留在 FX 图里：注册时刻意使用 `CompositeExplicitAutograd` 这个 dispatch key，使它不被 AOTAutograd 的 ATen 归一化分解。这类算子在进入代码生成之前总会被替换成某个具体实现（lowering）。 |
| `maybe_inplace` | 可选原地修改的 overload | [第 7 章](07-自定义算子边界与vllm-ir.md) | vLLM 为支持原地修改的 `vllm_ir` 算子额外生成的 overload。它与 default overload 的签名完全相同，区别是 schema 里声明 `mutates_args=op.activations`，并且直接调用实现，不先 clone 激活。模型层调用 `maybe_inplace`，等于向编译器声明“这些激活我之后不再使用”。 |
| activation donation | 激活捐赠 | [第 7 章](07-自定义算子边界与vllm-ir.md) | 如果编译期能证明某个激活在被原地写入之后再没有使用者，它的旧内容就是死数据，这块缓冲可以给输出复用，防御性的 clone 可以删掉。具体做法是：一个 pre-grad pass 对每个 `maybe_inplace` 节点断言它的激活输入没有后继使用者，然后把节点改写成 default overload，让 AOTAutograd 照常做泛函化；到了 post-grad 阶段，lowering pass 选出具体实现，clone 消除 pass 再把防御性的 clone 删掉。 |
| provider | 实现提供者 | [第 7 章](07-自定义算子边界与vllm-ir.md) | 同一个 `vllm_ir` 算子的一种实现。native 实现永远存在，各平台还可以注册自己的 Triton 或厂商实现。`IrOp.dispatch(*args)` 按优先级顺序逐个检查 `supports_args`，返回第一个支持的实现；优先级由 `set_default`（进程级）和 `set_priority`（作用域内）设定。 |
| `auto_functionalized` | 自动泛函化形态 | [第 10 章](10-Pass流水线与算子融合.md) | AOTAutograd 把原地修改的算子改写成的纯函数等价形态：算子返回一个元组，被改写的参数通过 `operator.getitem` 取回。vLLM 的融合 pass 都在这种泛函化之后的图上运行，替换进去的融合算子也写成这个形态。 |
| defunctionalization | 去泛函化 | [第 10 章](10-Pass流水线与算子融合.md) | 故意把 `auto_functionalized` 形态的融合算子还原成原地修改的调用，由固定顺序中的最后一步 `FixFunctionalization` 完成。这样做是因为 Inductor 的代码生成直接消费原地修改风格的图，而 `auto_functionalized` 每次调用都要为被改写的输入克隆一份新的缓冲。去泛函化之后不能再做死代码消除，因为原地修改节点的返回值经常被丢弃，看起来是死代码，实际承载着计算。 |

## 后端编译

| 术语 | 中文名 | 讲解章节 | 说明 |
|---|---|---|---|
| `VllmBackend` | vLLM 编译后端 | [第 3 章](03-编译栈全景架构.md)、[第 8 章](08-VllmBackend总编排.md) | 作为 `backend` 参数传给 `torch.compile` 的自定义后端。vLLM 的整条编译流水线都写在它的 `__call__` 里，共六步：计算缓存哈希，配置两个钩子，按切分算子切分 FX 图，逐片段构造 `PiecewiseBackend`，生成并编译拼接代码，组装可序列化的产物。 |
| `PiecewiseBackend` | 片段后端 | [第 6 章](06-Piecewise切分.md)、[第 9 章](09-逐range编译与Inductor对接.md) | 每个可编译片段各有一个的后端对象。它的构造函数把这个片段在全部区间（range）上的编译一次做完，运行时的 `__call__` 只按区间查表并调用。构造完成之后，`split_gm` 里对应子模块的属性被换成它，后面的代码生成直接引用。 |
| `CompilerInterface` | 编译器接口 | [第 8 章](08-VllmBackend总编排.md)、[第 9 章](09-逐range编译与Inductor对接.md) | 编译器的抽象基类，约定 `compile`、`load`、`compute_hash`、`initialize_cache` 四个方法。它有三个可以互换的实现：`InductorAdaptor`、`InductorStandaloneAdaptor`、`EagerAdaptor`，平台还可以提供自己的实现。`make_compiler` 按 `backend` 字段决定用哪一个，编译流水线的其余步骤不需要知道底下是哪个编译器。 |
| `InductorAdaptor` | Inductor 适配器 | [第 9 章](09-逐range编译与Inductor对接.md) | 通过 `compile_fx` 对接 Inductor 的实现。它在 Dynamo 的编译上下文之外调用 `compile_fx`，所以要用一叠 monkey-patch 包住这次调用，逐条弥补上游的隐含假设与 vLLM 的用法之间的差异；类的 docstring 自述适用的 torch 版本是 2.5、2.6、2.7。 |
| `InductorStandaloneAdaptor` | standalone 适配器 | [第 9 章](09-逐range编译与Inductor对接.md) | 走 torch 2.8 及以上版本的 `standalone_compile` 的实现。`standalone_compile` 是为“脱离 Dynamo 使用 Inductor”设计的官方入口，缓存 key 由它自己计算，序列化也由它自己管理，不需要 `InductorAdaptor` 的那叠补丁。环境变量 `VLLM_USE_STANDALONE_COMPILE` 默认开启，所以这是当前的默认路径。 |
| `EagerAdaptor` | eager 适配器 | [第 9 章](09-逐range编译与Inductor对接.md) | 不做编译的实现：`compile` 直接返回原图，handle 为 None。调试时用它判断一个问题是不是编译引入的。 |
| `compile_fx` | Inductor 入口函数 | [第 9 章](09-逐range编译与Inductor对接.md) | `torch._inductor.compile_fx.compile_fx`，Inductor 的主编译入口。AOTAutograd 求梯度前的图、post-grad 自定义 pass、Triton 代码生成、FxGraphCache 落盘都发生在它内部。`InductorAdaptor` 通过它的 `config_patches` 参数把 vLLM 的两个钩子传进去。 |
| `AlwaysHitShapeEnv` | 永真 shape 环境 | [第 9 章](09-逐range编译与Inductor对接.md) | `InductorAdaptor` 用来替换 `FxGraphCache._get_shape_env` 和 `AOTAutogradCache._get_shape_env` 的假 shape env。在正常的 `torch.compile` 里，每次 Inductor 编译都在 Dynamo 字节码编译的上下文内进行，shape env 由这个上下文提供；在 vLLM 里 Dynamo 只运行一次而 Inductor 要按尺寸编译多次，编译搬到了上下文之外，没有 shape env 可用，按 guard 查找缓存必然落空。这个假 shape env 让 `evaluate_guards_expression` 恒为 True、`produce_guards_expression` 恒为空串，缓存查找总是命中。 |
| `pre_grad_custom_pass` | 前置自定义 pass 钩子 | [第 8 章](08-VllmBackend总编排.md) | Inductor 的一个配置键。vLLM 只占用了两个这样的官方配置键，这是第一个。挂在这里的 pass 在 AOTAutograd 之前运行；目前挂的是 `VllmIRInplaceFunctionalizationPass`，因为 activation donation 的前置证明必须赶在泛函化之前完成。 |
| `post_grad_custom_post_pass` | 后置自定义 pass 钩子 | [第 8 章](08-VllmBackend总编排.md)、[第 10 章](10-Pass流水线与算子融合.md) | 两个配置键中的第二个。整个 `PostGradPassManager`（vLLM 的融合 pass 和 lowering pass 的编排器）挂在这里，在泛函化之后、代码生成之前运行。 |
| monkey-patch | 运行时补丁 | [第 9 章](09-逐range编译与Inductor对接.md) | 在运行时临时替换另一个库的内部函数的做法。这里指用 `unittest.mock.patch` 的上下文管理器包住 Inductor 的内部函数，退出时自动还原。它是 vLLM 不修改 torch 的代码却要改变其内部行为所付出的代价：torch 一升级，这些补丁就可能失效。 |

## Shape 机制

| 术语 | 中文名 | 讲解章节 | 说明 |
|---|---|---|---|
| `compile_sizes` | 精确编译尺寸表 | [第 4 章](04-配置体系与优化级别.md)、[第 9 章](09-逐range编译与Inductor对接.md) | `CompilationConfig` 的字段，列出需要单独编译一份全静态产物的 `num_tokens` 取值。每个尺寸折成一个单尺寸区间 `Range(n, n)`，编译时形状完全确定，并打开 `max_autotune`。它还接受字面量 `"cudagraph_capture_sizes"`，意思是每个捕获桶尺寸都编一份全静态产物。 |
| `compile_ranges` | 区间编译表 | [第 4 章](04-配置体系与优化级别.md)、[第 9 章](09-逐range编译与Inductor对接.md) | 把 1 到调度上限之间的 token 数划分成若干首尾相接的双闭区间，每个区间用一份带符号维的产物覆盖。配置里的字段名是 `compile_ranges_endpoints`（区间端点表），由 `get_compile_ranges` 折成 `Range` 列表；端点除了用户给出的，还会按各个融合 pass 的适用范围自动追加。 |
| `Range` | 尺寸区间 | [第 9 章](09-逐range编译与Inductor对接.md) | 一对闭区间的端点 `[start, end]`，`PiecewiseBackend` 以它为键保存和查找编译产物。`Range(n, n)` 是只含一个尺寸的区间，对应全静态的产物。 |
| `cudagraph_capture_sizes` | 捕获尺寸表 | [第 4 章](04-配置体系与优化级别.md)、[第 12 章](12-CUDA-Graph与运行时分派.md) | CUDA Graph 捕获时使用的 `num_tokens` 档位。默认由 `_set_cudagraph_sizes` 生成：先是 1、2、4，然后从 8 到 256 以 8 为步长，再从 256 到上限以 16 为步长，并保证 `max_num_batched_tokens` 在上限之内时一定被捕获。 |
| `max_cudagraph_capture_size` | 最大捕获尺寸 | [第 4 章](04-配置体系与优化级别.md)、[第 12 章](12-CUDA-Graph与运行时分派.md) | 捕获尺寸的上限。默认先按 `min(max_num_seqs * (1 + num_speculative_tokens) * 2, 512)` 估算候选上限，再与 `max_num_batched_tokens` 取较小值。`num_tokens` 超过它的 batch 不使用 CUDA Graph，由区间编译的带符号维产物执行。 |
| bucket padding | 桶填充 | [第 12 章](12-CUDA-Graph与运行时分派.md) | 运行时把实际的 `num_tokens` 向上取整到最近的捕获尺寸，然后按这个尺寸去捕获或重放，这样只需要为有限的几个档位录制图。它由启动期预先算好的数组 `_compute_bs_to_padded_graph_size` 完成，运行时只做一次数组下标查询。 |
| `max_autotune` | 最大自动调优 | [第 9 章](09-逐range编译与Inductor对接.md) | Inductor 的编译期搜索开关，对候选的 Triton kernel 配置做穷举搜索，用编译时间换 kernel 性能。vLLM 只在单尺寸的 `Range`（全静态产物）上打开它：尺寸确定之后搜索空间小而且固定，穷举一次可以一直复用；区间产物保持启发式的默认配置。 |
| `coordinate_descent_tuning` | 坐标下降调优 | [第 9 章](09-逐range编译与Inductor对接.md) | Inductor 的另一个编译期搜索开关，在 `max_autotune` 的基础上对参数做进一步的搜索。它和 `max_autotune` 一样，只在单尺寸的 `Range` 上打开。 |

## Pass 与融合

| 术语 | 中文名 | 讲解章节 | 说明 |
|---|---|---|---|
| `PostGradPassManager` | 后置 pass 管理器 | [第 8 章](08-VllmBackend总编排.md)、[第 10 章](10-Pass流水线与算子融合.md) | vLLM 自定义 pass 的编排器，挂在 `post_grad_custom_post_pass` 钩子上。它按固定的顺序执行配置的融合 pass（每个 pass 先按区间判断是否适用）和四个位置固定的收尾 pass。所有 pass 都运行在泛函化之后的 post-grad 图上，交给 Inductor 的是一张原地修改风格的图。 |
| `InductorPass` | vLLM pass 基类 | [第 10 章](10-Pass流水线与算子融合.md) | 所有 vLLM 自定义 pass 的基类。它的 `uuid` 默认是 `hash_source(self)`，也就是对 pass 类的源码（`inspect.getsource` 的结果）取 sha256。这个 uuid 参与 Inductor FxGraphCache 的缓存键，所以改一行 pass 的源码，对应的缓存就自动失效。 |
| `VllmPatternMatcherPass` | 模式匹配 pass 基类 | [第 10 章](10-Pass流水线与算子融合.md) | 基于模式匹配的融合 pass 的基类。它把 pattern 和 replacement 两个闭包在 fake mode 下各 trace 成一张 FX 子图，交给 torch 的 `torch._inductor.pattern_matcher.register_replacement` 生成匹配规则；调用时执行 `pm_pass.apply(graph)`，一次完成全图的匹配和替换，并把命中数累加到 `match_table`。 |
| pattern / replacement | 模式 / 替换体 | [第 10 章](10-Pass流水线与算子融合.md) | 一次融合替换的两侧。pattern 是图中等待被匹配的子图，即未融合的 aten 算子序列；replacement 是替换之后的子图，即融合后的算子。两者在 `VllmPatternReplacement` 子类里是两个 property 闭包。 |
| `is_applicable_for_range` | 区间适用门控 | [第 10 章](10-Pass流水线与算子融合.md) | `InductorPass` 的方法，参数是当前的编译区间 `compile_range`，返回这个 pass 是否参与本次编译。它默认恒为 True，少数 pass 覆写它，使同一个片段在不同的区间下运行不同的 pass 集合。 |
| range gating | 区间门控 | [第 10 章](10-Pass流水线与算子融合.md) | 让不同的尺寸区间启用不同融合的机制。同一个片段会被多个区间各编译一次，每个 pass 通过 `is_applicable_for_range` 决定自己在哪些区间生效，不同的区间因此得到不同的 pass 集合和不同的编译产物。 |
| `FixFunctionalization` | 修复泛函化 pass | [第 10 章](10-Pass流水线与算子融合.md) | 固定顺序中最后一步的 `FixFunctionalizationPass`。它用一条 if/elif 链把特定的融合算子从 `auto_functionalized` 形态还原成原地修改的调用，并把 `getitem` 的使用者直接改接到被写入的参数上。不在链上的算子保持 `auto_functionalized` 形态，交给 Inductor 自带的 reinplacing 处理。它运行之后不能再做死代码消除。 |

## 运行时执行

| 术语 | 中文名 | 讲解章节 | 说明 |
|---|---|---|---|
| CUDA Graph capture / replay | 捕获 / 重放 | [第 1 章](01-为何推理服务需要torch-compile.md)、[第 12 章](12-CUDA-Graph与运行时分派.md) | 捕获是把一段 GPU 工作录成一张静态的 CUDA Graph，重放是之后用一次调用把整段工作原样执行一遍。录制期间缓冲区的地址固定下来，重放期间 CPU 不再逐个启动 kernel。 |
| `CUDAGraphWrapper` | CUDA Graph 包装器 | [第 3 章](03-编译栈全景架构.md)、[第 12 章](12-CUDA-Graph与运行时分派.md) | 包在模型或片段外层的 wrapper，以 `BatchDescriptor` 为键管理捕获和重放。运行时它从 `ForwardContext` 取出 `cudagraph_runtime_mode`：与本 wrapper 绑定的模式一致时，按键查表，键不存在就捕获，存在就重放；不一致时原样透传。 |
| `execution_fn` | 执行函数 | [第 3 章](03-编译栈全景架构.md)、[第 11 章](11-代码生成与可序列化产物.md) | 按顺序调用各个片段、在片段之间传递结果的纯 Python 函数。vLLM 用 `generate_execution_code` 把 `split_gm` 生成一段 Python 源码，再用 `compile_execution_fn`（`exec` 加上 `functools.partial`）得到可调用的函数。它取代了逐节点解释执行 FX GraphModule 的方式，运行时没有 FX 解释的开销。 |
| liveness 分析 | 活性分析 | [第 11 章](11-代码生成与可序列化产物.md) | 编译器的一种前置分析，回答的问题是每个值一直存活到哪一条语句。生成 `execution_fn` 的源码时，第一遍扫描为每个值找出最后一个使用它的位置，第二遍在这个位置之后插入一行 `del`，使片段之间传递的中间张量及时释放显存。 |
| `BatchDescriptor` | 批描述符 | [第 12 章](12-CUDA-Graph与运行时分派.md) | CUDA Graph 的键，一个冻结的 dataclass。字段有 `num_tokens`（padding 之后的 token 数）、`num_reqs`（分段的图不关心请求数，可以为 None）、`uniform`（是否为等长批）、`has_lora` 和 `num_active_loras`（LoRA 状态）。每个键对应一个 `CUDAGraphEntry`。 |
| `cudagraph_runtime_mode` | 运行时图模式 | [第 12 章](12-CUDA-Graph与运行时分派.md) | `ForwardContext` 携带的一个字段，取值是 `NONE`、`PIECEWISE` 或 `FULL`，由 `execute_model` 在 `set_forward_context` 里写入。它是本步实际使用的单态；各层 `CUDAGraphWrapper` 把它与自己的模式比较，决定是执行捕获或重放，还是原样透传。 |
| FULL cudagraph | 整图 CUDA Graph | [第 4 章](04-配置体系与优化级别.md)、[第 12 章](12-CUDA-Graph与运行时分派.md) | 用一张图包住整个 forward 的模式，只在纯 decode 批上使用，要求 attention 后端支持整图捕获。 |
| PIECEWISE cudagraph | 分段 CUDA Graph | [第 4 章](04-配置体系与优化级别.md)、[第 12 章](12-CUDA-Graph与运行时分派.md) | 每个可编译片段单独捕获一张图的模式，attention 所在的片段留在图外执行；混合批使用这种模式。 |
| `CudagraphDispatcher` | 图分派器 | [第 3 章](03-编译栈全景架构.md)、[第 12 章](12-CUDA-Graph与运行时分派.md) | 独立于 wrapper 的分派对象（`vllm/v1/cudagraph_dispatcher.py`）。每一步它根据本步的 `num_tokens`、是否为等长 decode 批、LoRA 状态以及本步允许的模式，查桶表算出 padding 之后的尺寸，构造 `BatchDescriptor`，先尝试 FULL 的精确键，再尝试 PIECEWISE 的宽松键，返回 `(runtime_mode, batch_descriptor)`。 |
| graph pool | 图内存池 | [第 12 章](12-CUDA-Graph与运行时分派.md) | torch 为 CUDA Graph 分配中间显存用的专用内存池。vLLM 使用平台级的全局池，让所有图共享同一片地址空间：同一个池里的多张图可以复用彼此的地址段，大图先录制，小图复用大图释放出来的地址，从而节省显存。 |
| `weak_ref_output` | 弱引用输出 | [第 12 章](12-CUDA-Graph与运行时分派.md) | `CUDAGraphOptions` 的开关之一，只对一段 forward 的最后一张图打开。打开之后，图的输出张量在出口处被降为弱引用，输出在内存池中占用的那段空间，在使用它的代码放手之后就可以被复用。中间图的输出还要被后面的图使用，地址必须保持不变，所以不能打开。 |
| `copy_and_call` | 拷贝后调用 | [第 11 章](11-代码生成与可序列化产物.md) | `VllmSerializableFunction` 的可选包装层，由 `make_copy_and_call` 构造。每次调用先把形状带符号维的输入张量拷贝进常驻的静态 buffer（`input_buffers[i][:runtime_shape].copy_(runtime_tensor)`），再把静态 buffer 换进实参表去调用编译产物。带动态形状的输入因此每次都落在同一块地址上，这是 CUDA Graph 捕获得以成立的前提。 |

## 缓存

| 术语 | 中文名 | 讲解章节 | 说明 |
|---|---|---|---|
| `VLLM_CACHE_ROOT` | vLLM 缓存根目录 | [第 13 章](13-编译缓存与AOT.md) | vLLM 缓存的根目录，默认是 `~/.cache/vllm`；编译缓存在它下面的 `torch_compile_cache/<hash10>/` 里。这个目录的位置本身不进入缓存哈希，目录搬了家，缓存不会全部失效。 |
| cache hash | 缓存哈希 | [第 8 章](08-VllmBackend总编排.md)、[第 13 章](13-编译缓存与AOT.md) | 决定缓存目录名的哈希。四个因素（环境变量、vLLM 配置、`traced_files` 中各个源文件的内容、编译器相关的因素）各算一个哈希，拼在一起之后取 sha256 的前 10 位十六进制数字。 |
| `VllmSerializableFunction` | 可序列化函数 | [第 11 章](11-代码生成与可序列化产物.md) | vLLM 编译的最终交付物。它把 FX 图、示例输入、`execution_fn` 的源码、常量表、子模块名清单和运行时入口 `optimized_call` 等装在一个对象里，可以整体 pickle 成一份 bytes 写到盘上，之后每次启动直接加载。 |
| `GraphPickler` | FX 图序列化器 | [第 11 章](11-代码生成与可序列化产物.md) | torch 提供的、专门用于 FX 的 pickler，能把 `GraphModule` 连同节点的 meta 一起序列化。vLLM 在它的 reducer 上加了两条定制：sympy 的 Function 按名字重建，FakeTensorMode 直接降为 None。 |
| `vllm_compile_cache.py` | 编译缓存的记录文件 | [第 13 章](13-编译缓存与AOT.md) | 缓存目录下的一个文件，是 `CompilerManager.cache` 在盘上的形式：键是 `(Range, graph_index, compiler_name)` 三元组，值是 `{"graph_handle": handle, "cache_key": cache_key}`。它用 `pprint.pformat` 写成 Python 文件，用 `ast.literal_eval` 读回来，可以直接打开查看。 |
| handle | 缓存句柄 | [第 9 章](09-逐range编译与Inductor对接.md)、[第 13 章](13-编译缓存与AOT.md) | `compile` 返回的二元组：`InductorAdaptor` 路线是 `(hash_str, file_path)`，standalone 路线是 `(key, path)`。`CompilerManager` 把它记进 `vllm_compile_cache.py`；之后的 `load` 凭它直接取出产物，不再进入编译路径。 |
| AOT compile | 前置编译 | [第 13 章](13-编译缓存与AOT.md) | 开启 `VLLM_USE_AOT_COMPILE`（默认关闭）之后的路线：把整个编译函数 pickle 到盘上，下次启动用 `torch.compiler.load_compiled_function` 直接装载，连 Dynamo trace 都省掉。常规缓存只省掉 Inductor 编译，Dynamo trace 和六步流水线仍然要走。 |
| `VLLM_DISABLE_COMPILE_CACHE` | 关闭编译缓存 | [第 13 章](13-编译缓存与AOT.md) | 关闭编译缓存的环境变量，用来排查缓存问题。关闭之后一切照常编译，只是不写到盘上，也不装载。 |

## 调试

| 术语 | 中文名 | 讲解章节 | 说明 |
|---|---|---|---|
| `debug_dump_path` | 调试转储目录 | [第 15 章](15-动手实践与调试.md) | `CompilationConfig` 的字段。给定一个目录，vLLM 就把各个阶段的 FX 图、Dynamo 变换后的字节码（经 depyf 反编译）和 pattern 源码写进去。环境变量 `VLLM_DEBUG_DUMP_PATH` 与它等价，并且优先生效。 |
| `computation_graph.py` | 计算图转储 | [第 13 章](13-编译缓存与AOT.md) | 缓存目录下的一个文件，内容是切分之后整张图的 `print_readable()` 输出。 |
| `transformed_code.py` | 变换字节码转储 | [第 5 章](05-Dynamo前端与一次捕获.md)、[第 15 章](15-动手实践与调试.md) | 字节码钩子捕获的、Dynamo 变换后的 forward 字节码经 depyf 反编译得到的 Python 文件，写在 `debug_dump_path` 目录下。 |
| depyf | Dynamo 反编译工具 | [第 15 章](15-动手实践与调试.md) | 把 Dynamo 的内部产物（变换后的字节码、各个阶段的图）转成可读的 Python 源码的工具。vLLM 检测到设置了 `debug_dump_path` 并且模式为 `VLLM_COMPILE` 时，调用 `depyf.prepare_debug`，此后 Dynamo 的每张捕获图、AOT 图和编译产物都被写成文件。 |
| tlparse | 时间线解析器 | [第 15 章](15-动手实践与调试.md) | torch 的结构化编译日志查看器。设置 `TORCH_TRACE=<dir>` 之后，`torch.compile` 按 rank 把日志写到文件，`tlparse <file>` 把日志渲染成 HTML。vLLM 为它专门输出了四个结构化的 artifact。 |
| match table | 匹配统计表 | [第 10 章](10-Pass流水线与算子融合.md)、[第 15 章](15-动手实践与调试.md) | `VllmPatternMatcherPass.match_table`，一个类级的计数表，每次 `__call__` 把本 pass 的命中数累加进去；`get_match_table()` 返回它的快照。用它回答“融合有没有发生”。 |
| `compilation_counter` | 编译计数器 | [第 8 章](08-VllmBackend总编排.md) | `vllm/compilation/counter.py` 里的一个单例，用 16 个字段分别统计各种编译事件，例如见过的图、切出的片段、Inductor 编译的次数、CUDA Graph 捕获的数量。它的 `expect(**deltas)` 上下文管理器在进入和退出时各取一次计数并断言差值，编译测试用它声明“这段代码应当触发恰好 N 次编译”。 |

## 易混词辨析

下面几组词意思相近或者经常一起出现，含义并不相同。

| 词组 | 区别 |
|---|---|
| capture size / compile size | capture size 是 `cudagraph_capture_sizes` 里的值，即 CUDA Graph 捕获时使用的 `num_tokens` 档位；compile size 是 `compile_sizes` 里的值，即要单独编一份全静态产物的尺寸。第 12 章要求 compile size 里不超过上限的每个值经过桶填充之后仍然是它自己，这样为某个档位编译的全静态产物正好对应为同一档位录制的图。关于两者的默认关系，原书有两处说法不一致：一处说 v1 默认捕获尺寸表包含在精确编译尺寸表里；第 9 章则说用户不配置时 `compile_sizes` 默认为空、只有区间产物，要让每个捕获桶各有一份全静态产物，需要在配置里显式写字面量 `"cudagraph_capture_sizes"`。 |
| compile size / compile range | size 是一个单独的尺寸，编出一份全静态产物并开启 `max_autotune`；range 是一个区间，用一份带符号维的产物覆盖区间内的所有尺寸，不做调优。 |
| splitting op / custom op / vllm_ir 算子 | splitting op 是切分点所在的算子（attention 类），它所在的片段不编译。custom op 是一般的自定义算子，可以通过 `custom_ops` 配置禁用，禁用后回退到 native 实现，由 Inductor 为它生成融合的 Triton kernel。vllm_ir 算子是为了融合而设置的 IR 载体，总会被 lowering 成具体的实现。 |
| piece / submodule / graph | piece 是切分之后的子图。在实现上，每个 piece 是挂在 `split_gm` 上的一个 submodule（`submod_0` 到 `submod_N`）。graph 这个词既用来指整张 Dynamo 图，也用来指单个片段自己的 FX 图。 |
| guard 评估 / shape guard | 前者指 Dynamo 在每次调用时对 guards 求值，用来判断是否需要重新 trace。后者是关于符号形状的断言，属于 `SHAPE_ENV` 类的 guard；vLLM 在调试开关 `evaluate_guards` 打开时可以只保留这一类，用来在 tlparse 里观察动态形状的约束。 |

## 七条命题的编号

原书用 P1 到 P7 给七条设计命题编号，各章用这些编号指代反复出现的设计取舍。下表列出每条命题的内容，完整的讨论见[第 14 章](14-设计哲学总结.md)。

| 编号 | 名称 | 含义 |
|---|---|---|
| P1 | compile once, run forever | 只编译一次，之后一直运行编译产物。所有只有在编译期才需要付出的成本（编译、自动调优、捕获）一次性提前到启动期，并把结果缓存到盘上；服务期对编译只剩查表和调用。 |
| P2 | 不变量换性能 | 用一条在编译期或启动期可以证明的不变量，换掉一类运行时的检查、拷贝或决策；配套的要求是一旦这条不变量被破坏就必须报错，不能悄悄变慢，更不能悄悄出错。 |
| P3 | custom op 既是墙也是桥 | 每个自定义算子都在划定编译器的控制范围到哪里为止。墙是编译器不必也不应理解的复杂性，内部不可见；桥是编译器应当接手的融合机会，可以被模式匹配、替换和 lowering。一个算子做成墙还是桥，取决于它内部是否存在跨实现的公共模式。 |
| P4 | 最小侵入上游 | 针对 vLLM 对 torch 和 Inductor 上游的侵入方式。侵入分三类：官方的配置钩子，升级时兼容；对私有 API 的 monkey-patch，升级就可能失效，每一处都要标明版本条件、上游 issue 和移除条件；把需求推回上游，换一个官方入口。 |
| P5 | 显式优于隐式 | 凡是影响行为的决定，要么写成代码里可以读到的事实（类型注解、源码、记录文件），要么写成会报错的断言，不依赖注释、文档或记忆。 |
| P6 | 平台与后端可插拔 | 可以替换的部分收敛为少数几个显式接口。平台（硬件）、后端（编译器）、算子实现（provider）三层各自可以替换，主流水线不需要知道底下是哪一个。 |
| P7 | shape 是推理编译的核心矛盾 | 推理的形状每步都在变（`num_tokens`），而编译的最优条件是形状静态。vLLM 不消除这个矛盾，而是把动态性收敛到一个维度，划分成少数静态尺寸加区间，并给每个区间配置不同的优化。 |

