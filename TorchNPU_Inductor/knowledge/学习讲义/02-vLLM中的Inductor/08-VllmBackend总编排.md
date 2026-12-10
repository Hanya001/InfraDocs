# 第 8 章 VllmBackend：编译流水线的总编排

前面的章节各自准备好了一个部件。[第 5 章](05-Dynamo前端与一次捕获.md)得到了一张图，也就是 dynamo 只 trace 一次得到的整模型 FX 图；[第 6 章](06-Piecewise切分.md)给出了切分计算图的算法；[第 7 章](07-自定义算子边界与vllm-ir.md)给出了两类自定义算子的边界和两个 pass；[第 4 章](04-配置体系与优化级别.md)给出了配置。本章讲把这些部件按固定的顺序组织起来的一个函数：`VllmBackend`。它接收 dynamo 交来的整图，返回启动之后可以直接用于服务的 callable。

在 torch.compile 里，backend 只是满足“接收图与示例输入，返回 callable”这个协议的一个函数。dynamo 把整张图连同首次调用的真实输入交给它，之后就不再回来。这意味着切分、逐段逐尺寸的编译、缓存的读写、执行代码的生成、返回值的组装，全部要在这一次调用里完成；这些工作的顺序也要由这个函数自己保证，没有外部的力量再来管理。`VllmBackend` 把这些工作组织成六个步骤，每个步骤回答一个问题：这次的编译成果凭什么被下一次复用（①缓存身份）；vLLM 的 pass 在 Inductor 流水线的哪个时刻运行（②钩子）；图在哪里切（③切分）；编多少、怎么编（④全量预编译）；编译产物怎样变成一个可执行的函数（⑤执行代码）；怎样把它封装成可以返回的对象（⑥组装）。

本章的输入是 dynamo 经 `TorchCompileWithNoGuardsWrapper` 交来的一张 FX GraphModule（唯一的符号维是 `num_tokens`）和 `example_inputs`（第一次 `_dummy_run` 得到的真实张量）。输出是一个 `VllmSerializableFunction`（可序列化函数，`vllm/compilation/caching.py:166`），经 dynamo 原路返回，之后被 CUDA Graph 的捕获流程录制。六个步骤与前几章成果的对应关系如下表。

| 前几章的成果 | 用在哪个步骤 |
|---|---|
| 第 5 章：一次捕获的整图和 `traced_files` 源文件清单 | 整图是③的输入；清单是①的组成部分 |
| 第 7 章：donation 的前置证明；第 10 章：整列融合 pass | ②把它们挂进 Inductor 的流水线 |
| 第 6 章：切分算法和替换 `__dict__` 的位置 | ③执行切分；④用这个位置把产物放回原处 |
| 第 9 章：sizes 与 ranges 的逐尺寸机制 | ④在每个 piece 内部运行 |
| 第 11 章：代码生成 | ⑤生成执行函数 |
| 第 12 章：静态地址；第 13 章：缓存目录树 | ⑥的地址转换和①的目录分别以它们为基础 |

```text
torch.compile(model) ◄== 本章:VllmBackend 负责这条流水线的总编排
│
├─ 步骤① 计算缓存身份:四要素 sha256,凭它复用整套产物
├─ 步骤② 注入钩子:pre_grad / post_grad 两个钩子
├─ 步骤③ 切分:split_graph ─▶ submod_0..N
├─ 步骤④ 全量预编译(片段 × range):AOT → pass → Inductor
├─ 步骤⑤⑥ 生成执行函数和 copy_and_call
│    └─ 检查:只此一次,serve 期再触发编译即报警
└─ serve 期:查 range 执行
```

## backend 协议、fake tensor 与四条不变量

**torch.compile 的 backend 协议。** 任何接收 `(graph, example_inputs)` 并返回 callable 的函数都可以充当 dynamo 的编译后端（详见[第 3 章](03-编译栈全景架构.md)、[第 5 章](05-Dynamo前端与一次捕获.md)）。`VllmBackend` 的 `__call__` 实现的就是这个协议。

**fake tensor 与 `example_value`。** fake tensor 是只带有 shape、stride、dtype 元数据、不占用数据的张量。dynamo 在每个 FX 节点的 `node.meta["example_value"]` 里存好它，它是编译期使用的值（详见第 6 章）。

**`inductor_compile_config`。** 它是 `CompilationConfig` 里会被透传给 Inductor 的 dict 字段（详见第 4 章）。步骤②的全部工作就是往这份 dict 里写两个键。

**Inductor 的 `compile_fx` 流水线。** 它是上游 Inductor 的主编译 API，内部依次是 AOTAutograd、post-grad pass、lowering 和代码生成（详见[第 9 章](09-逐range编译与Inductor对接.md)）。

**四条不变量。** 它们是第 3 章确立的四条约束，尤其是 (a) dynamo 只 trace 一次和 (b) 启动期编完一切。本章是把这两条写进代码的那个函数。

## `VllmBackend` 的三个设计决定

**一个实例只被调用一次。** `VllmBackend`（`vllm/compilation/backends.py:805`）的全部工作发生在 `__call__`（`backends.py:1020`）这一次调用里。类属性 `_called` 在进入 `__call__` 时断言为 False，在退出时置为 True（`backends.py:1168`、`:1274`），所以一个实例只被 dynamo 调用一次。这与不变量 (a) 相对应：dynamo 只 trace 一次，backend 只编译一次。第 1 章的因果链是，decode 受 CPU 和 kernel 启动的限制，所以必须消除 Python 开销；消除开销要靠编译，编译的代价是启动时间，所以全部编译提前并缓存，也因此可以丢掉 guard、只做一次 trace。这条因果链的最后一个环节由这个断言落实：既然一切编译都已经提前，运行期再进入这个函数一定是 bug，不如直接报错。多模型场景（例如 backbone 与 eagle_head 各有一张图）不复用实例，而是各用一个独立的实例，各占一个缓存前缀（`set_model_tag`，`backends.py:785`）。

**同一条流水线可以更换编译器。** vLLM 自己不写编译器，而是使用现有的编译器。被使用的编译器被抽象成 `CompilerInterface`（编译器接口，`vllm/compilation/compiler_interface.py:27`），它约定四个方法：接收图与 range，返回 callable 与缓存句柄（handle）。`make_compiler`（`backends.py:96`）按配置分发到四种编译器：standalone 版的 Inductor、标准版的 Inductor、不编译的 eager，以及按平台 qualname 解析出的第三方编译器。六个步骤不知道底下是哪一个编译器。命题 P6（平台与后端可插拔：硬件平台、编译器后端、算子实现这三层各自通过显式的接口替换，主流水线不关心底下是哪一个实现）在这里不是一个配置项，而是类型上的边界。

**对上游只占用两个钩子。** vLLM 要把自己的图变换放进 Inductor，只占用两个官方 config 键。放进去的是不可 pickle 的 pass 对象，于是用 `_cache_config_ignore_prefix` 把它们排除在上游缓存 key 之外。第 7 章讲的 `vllm/env_override.py` 则是一组对私有 API 的 monkey-patch。命题 P4（最小侵入上游：把对 torch 和 Inductor 上游的侵入分级记录，用颜色标记；白色是官方的配置钩子，升级时保持兼容；红色是私有 API 的 monkey-patch，torch 升级时就会失效，每个补丁必须带有版本条件和移除条件）就是对这两类侵入的区分。本章也有一处红色的补丁：为了做同构子图的去重，`CompilerManager` 接管了 `autograd_cache_key`（`backends.py:329-350`）。这种补丁说明上游还没有提供对应的扩展点。

## 六个步骤总览

六个步骤每个回答一个问题，交出一份中间产物：

| 步骤 | 回答的问题 | 交出什么 |
|---|---|---|
| ① 缓存身份 | 这次的编译成果凭什么被下一次复用？ | 一个目录路径（这次编译的全部产物存放在这里） |
| ② 注入钩子 | vLLM 的 pass 在 Inductor 流水线的哪个时刻运行？ | 一份带两个钩子的 inductor config |
| ③ 切分 | 图在哪里切开，切开之后得到什么？ | 调度壳和待编译的清单 |
| ④ 全量预编译 | 编多少、怎么编、编完放在哪里？ | 每个 piece 的全部尺寸产物，已经放回原位 |
| ⑤ 执行代码 | 编译产物怎样串成一个可执行的函数？ | `runtime_callable` |
| ⑥ 组装 | 怎样让它可以序列化、可以被捕获？ | 最终的 callable |

```mermaid
sequenceDiagram
    autonumber
    box 编译期 一次调用内
        participant D as dynamo 上游
        participant V as VllmBackend
        participant M as CompilerManager
        participant I as Inductor compile_fx
        participant F as 磁盘缓存目录
    end
    D->>V: 整图 graph 与 example_inputs
    V->>V: ① 四要素 sha256 定位 local_cache_dir
    V->>M: initialize_cache
    M->>F: 读 vllm_compile_cache.py
    V->>V: ② configure_post_pass 注入两个钩子
    V->>V: ③ split_graph 切成 submod 0 到 4
    V->>V: ④ interpreter 逐 piece 构造 PiecewiseBackend
    V->>M: compile 逐 piece 逐 range 下发
    M->>F: 先按 handle 查缓存 未命中才编译
    M->>I: compile_context 内调 compile_fx
    I-->>M: 编译产物与 handle
    M-->>V: 返回产物与 handle
    V->>V: 替换 split_gm 的 __dict__ 属性
    V->>M: save_to_file 写回 vllm_compile_cache.py
    V->>V: ⑤ generate_execution_code 生成 compile_execution_fn
    V-->>D: ⑥ VllmSerializableFunction 内含 execution_fn
```

六个步骤的共同目的是把几十秒的编译全部放在启动期完成，让服务期只剩查表和重放。下面逐个步骤说明，每个步骤先说它为什么必须存在，再说它怎么做，最后说它把什么交给下一个步骤。

## 步骤①：计算缓存身份

这一步的输入是 `vllm_config` 和 `traced_files` 清单（第 5 章通过替换 dynamo 的内联机制记下的源文件集合）。它对四类要素各算一个 hash，拼接之后做 sha256，取 10 位（`backends.py:1031-1079`）。输出是缓存目录路径，交给 `CompilerManager` 初始化。

编译的代价是几十秒的启动时间，唯一的解决办法是编一次、以后一直复用。复用的前提是每次编译有一个唯一而且正确的身份。身份算错有两种后果：该命中的缓存没有命中，结果是白白重新编译，启动变慢；不该命中的命中了，结果是改动没有生效，服务期运行的是旧代码。所以这一步的关键在于身份由什么构成。

身份由四类要素的哈希组成：环境变量、vllm 配置、编译器自身，以及 `traced_files` 里每个源文件的完整内容。前三类回答“在什么环境下编译”，第四类回答“编译的是哪份代码”。路径没有变但内容改了一行，hash 就会变，旧的目录自动作废。这是用代码的内容作为缓存 key 的做法，也是第 5 章记录下来的文件清单发挥作用的地方；没有这份清单，身份只能用模型名这样的粗略信息。产物目录的结构如下：

```text
VLLM_CACHE_ROOT/torch_compile_cache/<hash10>/rank_<rank>_<dp>/<prefix>/
├── vllm_compile_cache.py   (Range, graph_index, compiler) → handle 的映射表
├── computation_graph.py    切分后整图的转储(调试与 AOT 校验)
├── transformed_code.py     变换后字节码的 depyf 产物
└── cache_key_factors.json  四要素的原始值
```

这一步交给下一步的是一棵已经初始化的缓存目录树。步骤④的读写都落在这棵树上；第 13 章的 AOT 加载读的也是它。缓存的三个总开关（`is_compile_cache_enabled`），以及使用 ngram 投测时强制关闭缓存等细节，见章末索引。

## 步骤②：注入两个钩子

这一步的输入是从用户配置 deepcopy 而来的 `inductor_config` dict（`backends.py:868`）。它向这份 dict 写入两个钩子键。输出是完整的 inductor config，在步骤④的每次编译请求中下发。

第 7 章给出的两个 pass 各有一个唯一合法的运行时刻：donation 的前置证明 `VllmIRInplaceFunctionalizationPass`，以及第 10 章整列融合 pass 的编排器 `PostGradPassManager`。捐赠证明必须在泛函化之前进行，因为 maybe_inplace 的声明一旦被防御性 clone 覆盖，就无从证明。融合和 lowering 必须在泛函化之后、代码生成之前进行。这两个时刻都在 Inductor 流水线内部，所以要挂进 Inductor 的流水线。

Inductor 官方预留了两个 config 键，分别对准这两个时刻。vLLM 不修改 Inductor，也不改一行上游源码，涉及上游的部分只有这两个键：

```python
# vllm/compilation/backends.py:934-953 (v0.27.1,节选)
def configure_post_pass(self) -> None:
    self.inductor_config["pre_grad_custom_pass"] = VllmIRInplaceFunctionalizationPass(...)
    # pass 对象不可 pickle,排除在上游缓存 key 之外
    ignore = inductor_config._cache_config_ignore_prefix + ["pre_grad_custom_pass"]
    self.inductor_config["_cache_config_ignore_prefix"] = ignore
    self.pass_manager.configure(self.vllm_config)   # post_grad 钩子挂整个 manager
```

```mermaid
flowchart LR
    classDef vllm fill:#DBEAFE,stroke:#3B82F6,color:#1E3A8A
    classDef torch fill:#FEF3C7,stroke:#F59E0B,color:#78350F

    A[单个 piece 的 FX 图]:::torch ==> B[钩子一 pre_grad<br/>AOTAutograd 之前]:::vllm
    B ==> C[AOTAutograd 泛函化]:::torch
    C ==> D[钩子二 post_grad<br/>lowering 之前]:::vllm
    D ==> E[Inductor 后段 融合 调优 codegen]:::torch
```

配套的处理有三件。config 是 deepcopy 出来的，带有 pass 对象的 dict 与用户的配置相互独立。`_cache_config_ignore_prefix` 把不可 pickle 的 pass 对象排除在上游缓存 key 之外。钩子的位置本身可以由平台改挂（`current_platform.pass_key`，默认值在 `vllm/platforms/interface.py:177`）。

这一步交给下一步的是一份已经写入钩子的 config。步骤④每次调用 `compile_fx` 都带着它。

## 步骤③：切分整图

这一步的输入是整图和切分算子表（第 4 章）。它调用第 6 章的切分算法（`backends.py:1173-1228`）。输出是 `split_gm`（调度壳）和 `SplitItem` 清单，清单标记哪些片段保留源码执行、哪些片段需要编译。

第 6 章给出了三个切分的理由：attention 是 Inductor 写不出来的手写 kernel；CUDA Graph 需要可控的捕获边界；缓存的粒度可以从整图细化到子图。本章不重复这些理由，`VllmBackend` 在这一步只做一件事，就是在正确的位置调用切分算法。

默认使用第 6 章的 FX 级切分。配置 `use_inductor_graph_partition` 时，切分算子表被置空，同一个切分改由 Inductor 的 scheduler 在代码生成期完成。这是同一个决定的两种实现方式，也是命题 P6 的一个例子。对 2 层 Llama，切分的结果是五个 piece：submod_0、submod_2、submod_4 需要编译，submod_1 和 submod_3（attention 所在）保留源码执行。

这一步交给下一步的是一份清单。步骤④按清单逐件处理，不碰保留源码执行的那些片段。

## 步骤④：全量预编译

这一步的输入是 `split_gm` 和 fake_args，fake_args 是把真实输入逐个替换成对应 placeholder 的 `example_value` 得到的。它为每个 piece 构造 `PiecewiseBackend`，把全部尺寸区间一次编完。输出是每个可编译 piece 的全部产物，已经放回 `split_gm` 的原位；缓存写回步骤①建立的目录树（`save_to_file`）。

不变量 (b) 要求启动期编完一切，这一步就是它的执行点。服务期没有编译，意味着在这一步必须把每个 piece 以后可能遇到的每一个尺寸区间都编出来。少编一个，服务期就会有一个新的形状落在产物的覆盖范围之外。

做法分三层。

第一层，让 fake 值沿图流动，由 `PiecewiseCompileInterpreter` 完成。每个待编译的 piece 在构造时必须知道自己的输入实参是什么样：哪些位置是张量，哪些位置是 SymInt。这只能通过运行一次假的前向、在每个子模块处现场得到，静态地遍历图做不到。SymInt 出现的位置就是唯一的动态维 `num_tokens` 进入每个片段的入口，也是第 9 章 sizes/ranges 机制的挂点（`backends.py:746-748`）。

第二层，每个 piece 一个 `PiecewiseBackend`，构造时调用 `compile_all_ranges`（`vllm/compilation/piecewise_backend.py:189-190`）。所有的 range 在这个时候一次编完，这是“启动期编完一切”在片段这一层的字面执行。

第三层，所有的编译请求经 `CompilerManager` 中转（`backends.py:124`）。它是 L3 通向 L4 的唯一通道，做三件事。第一，先 load 后 compile：用 (Range, graph_index, compiler) 三元组查缓存，命中就直接返回，不进入编译路径。第二，同构子图去重：只差节点名的同构图得到同一个 key，已经编过的立即中断并复用，所以 32 层 Llama 的同构 piece 只编一次。第三，编译器的分发：经 `CompilerInterface` 把请求交给 Inductor 或平台编译器，六个步骤对此不知道任何细节（命题 P6）。

编译完成后，interpreter 用第 6 章预留的替换位置，即 `split_gm.__dict__[submod_name] = 编译产物`，把产物放回原位，图里的节点没有任何改动。此外，`backends.py:1240-1272` 还做 BACKED 0/1 区间的修正，并把切分后的整图转储为 `computation_graph.py`。

这一步交给下一步的是一个看起来仍然是 FX 图、实际上每个子模块已经是编译产物的 `split_gm`。步骤⑤要做的只是为它生成一个执行函数。

## 步骤⑤⑥：生成执行函数并封装成可序列化的对象

这一步的输入是替换后的 `split_gm` 和 `example_inputs`（`backends.py:1279-1326`）。步骤⑤生成纯 Python 的组装代码，并用 `exec` 变成函数。步骤⑥把它封装成可序列化的对象，必要时再包一层输入转换。输出是最终的 callable，经 dynamo 返回到服务路径。

步骤④的产物是一组各自能计算的函数，服务需要的是一个没有 Python 编排的整体入口。这个入口还要满足两个要求：能被序列化写到磁盘上，重启后可以直接启动（[第 13 章](13-编译缓存与AOT.md)）；能被 CUDA Graph 捕获，整图重放（[第 12 章](12-CUDA-Graph与运行时分派.md)）。

步骤⑤由 `generate_execution_code` 为调度壳生成一段纯 Python 的组装代码，把各个 piece 的输入输出按图接线（细节见[第 11 章](11-代码生成与可序列化产物.md)），再用 `exec` 变成函数，得到 `runtime_callable`。取产物用的是第 6 章预留的第二个替换位置：`getattr(split_gm, name)` 先查 `__dict__`，也就是步骤④放入的产物；查不到再退回 `_modules`，也就是原图中的子模块。所以得到的是编译产物。步骤⑥组装 `VllmSerializableFunction`，它包含 FX 图、执行代码、产物名单和常量，可以用 pickle 写到磁盘。

步骤⑥还有一件小而关键的事：当 cudagraph 开启时，先包一层 `copy_and_call`（`make_copy_and_call`，`backends.py:59-94`）。它把符号维的输入（第一维是当步的 `num_tokens`，位置由 `sym_tensor_indices` 给出）拷贝到一块地址永久固定的常驻静态 buffer 里，再调用编译产物。必须拷贝的原因是，编译产物和之后捕获的 CUDA Graph 都依赖固定的地址，张量换了地方，图就不能再用。这一层包装把符号维的输入转换成静态地址的输入；第 12 章整章都建立在这块 buffer 上。

这一步交给下游的是一个 callable。它经 dynamo 原路返回给包装器，最终被 `capture_model` 录进静态图集。到这里，编译这一侧的工作完成：从第 5 章的一次捕获，到本章的一次编完。步骤④内部的逐尺寸机制见第 9 章，两个钩子里挂的 pass 见[第 10 章](10-Pass流水线与算子融合.md)，步骤⑤⑥生成的执行函数、捕获和缓存分别见第 11、12、13 章。

## 例：2 层 Llama 在六个步骤上的产物变化

沿用第 6 章 2 层 Llama 的 5-piece 图，六个步骤上产物的变化如下：

| 步骤 | 输入（类型） | 处理 | 输出（类型与去向） |
|---|---|---|---|
| ① | `VllmConfig` 与 `traced_files` 清单（配置与文件） | 四要素 sha256 取 10 位 | `local_cache_dir`（路径，交 `CompilerManager`） |
| ② | inductor_config dict（deepcopy） | 写入两个钩子键 | 带 vLLM pass 的 config（dict，随④每次 compile 下发） |
| ③ | 整图（FX GraphModule） | `split_graph` 切分 | `split_gm` 和 5 个 `SplitItem`（交④） |
| ④ | `split_gm` 和 fake_args（fake tensor） | 逐 piece 构造 `PiecewiseBackend`，编完全部 range | submod_0、submod_2、submod_4 的 `__dict__` 属性被产物和 cudagraph 包装替换；`vllm_compile_cache.py` 写到磁盘 |
| ⑤ | 替换后的 `split_gm`（GraphModule） | `generate_execution_code` 加 `exec` | `runtime_callable`（Python 函数） |
| ⑥ | `runtime_callable` 和 `example_inputs` | 组装，包 `copy_and_call` | `VllmSerializableFunction`（callable，经 dynamo 返回到服务路径） |

## 三处检查与编译计数器

六个步骤的顺序和“只发生一次”不是靠约定维持的，而是由三处检查和一套计数器保证的。第一处是 `assert not self._called`：一个实例只调用一次，违反就直接报错（`backends.py:1168`、`:1274`）。第二处是 `monitor_profiling_run`（`vllm/compilation/monitor.py:62-104`），它在 profiling run 前后断言编译计数的增量为零，这是对不变量 (b) 的检查，启动后期任何悄悄发生的编译都会在这里被发现。第三处是 capture 结束之后立即锁定，锁定期内任何捕获尝试直接抛出 RuntimeError，这是对不变量 (c) 的检查。

这些检查依赖 `compilation_counter`（`vllm/compilation/counter.py:58` 的单例）。它有 16 个字段，把全书里的每一种编译事件各记一笔，包括见过的图、切出的 piece、Inductor 编译的次数、cudagraph 捕获的次数等；六个步骤在沿途设置计数点。它的 `expect(**deltas)` 上下文管理器在进入和退出时各克隆一份计数，然后断言差值。vLLM 的编译测试普遍用它声明“这段代码应当触发恰好 N 次编译”，把性能上的承诺写成可以回归验证的断言。

## 小结

`VllmBackend` 用六个步骤把一张图变成一个 callable：计算缓存身份、注入钩子、切分、全量预编译、生成执行代码、组装。一个实例只被调用一次，由断言和计数器两处保证。`CompilerManager` 用 (Range, graph_index, compiler) 作为缓存的键，对同构子图去重，先 load 后 compile。编译器通过 `CompilerInterface` 可以替换成四种，流水线不因此改动。对上游只占用两个钩子；配置钩子和私有 API 的补丁是两类不同的侵入，分别记录。本章的机制集中对应命题 P1（compile once, run forever：一切编译成本移出请求路径，编译成果靠缓存复用）与 P2（不变量换性能：用可证明的不变量省掉运行时的检查，不变量被破坏时直接报错）：六个步骤把全部编译压进一次调用，断言和计数器保证它真的只有一次。命题 P4 回答的是怎样对待上游，命题 P6 回答的是怎样更换编译器。

## 参考资料

1. [vLLM design doc — torch.compile](https://docs.vllm.ai/en/latest/design/torch_compile/) — 与 0.27.1 源码一致（自定义 backend 与 piecewise 编排的总体描述与本章锚点相符）
2. [vLLM blog — Introduction to torch.compile and How It Works with vLLM (2025-08-20)](https://vllm.ai/blog/2025-08-20-torch-compile) — 仅作背景叙述
3. [vLLM design doc — Optimization Levels](https://docs.vllm.ai/en/latest/design/optimization_levels/) — 与 0.27.1 源码一致（`cudagraph_copy_inputs` 等 config 字段，详见第 4 章）
4. [vLLM design doc — CUDA Graphs](https://docs.vllm.ai/en/stable/design/cuda_graphs/) — 与 0.27.1 源码一致（静态输入 buffer 与拷贝的动机，详见第 12 章）
5. [vLLM design doc — Debug vLLM Compile](https://docs.vllm.ai/en/latest/design/debug_vllm_compile/) — 与 0.27.1 源码一致（`vllm_compilation_config` 与 `computation_graph.py` 转储）
6. [vLLM design doc — Fusions](https://docs.vllm.ai/en/latest/design/fusions/) — 仅作背景叙述（两个钩子挂载的 pass 详见第 10 章）
7. [RFC issue #6378 — A Graph Optimization System in vLLM using torch.compile](https://github.com/vllm-project/vllm/issues/6378) — 仅作背景叙述
8. [PyTorch blog — PyTorch + vLLM](https://pytorch.org/blog/pytorch-vllm-%E2%99%A5%EF%B8%8F/) — 仅作背景叙述
9. [vLLM v0.8.1 设计文档 — torch_compile（历史版）](https://docs.vllm.ai/en/v0.8.1/design/v1/torch_compile.html) — 仅作背景叙述，用于对比演进过程（早期的 vllm backend 已经具备切分和逐尺寸编译的雏形，`CompilerManager` 与两个钩子的注入是后来才有的）

## 源码锚点索引

| 锚点 | 内容 |
|---|---|
| `vllm/compilation/backends.py:59-94`（`make_copy_and_call`） | 把符号维的输入拷贝进常驻静态 buffer 的闭包（步骤⑥的输入转换） |
| `vllm/compilation/backends.py:96-122`（`make_compiler`） | 四种编译器的分发（P6） |
| `vllm/compilation/backends.py:124-404`（`CompilerManager`） | 编译管理器：缓存键 `:140`、`compile_context` `:149-161`、pprint/ast 读写 `:191`、`:215-221`、先 load 后 compile 与 `StopCompiling` 去重 `:263-399`（`:329-362`）、同构同 hash `:346` |
| `vllm/compilation/backends.py:329-350` | 接管 `autograd_cache_key`（私有 API 的补丁，注释说明等待上游提供扩展点） |
| `vllm/compilation/backends.py:785-802`（`set_model_tag`） | 多模型各用一个实例时的标签上下文 |
| `vllm/compilation/backends.py:805-870`（`VllmBackend`） | 编排的类与 `__init__`（`pass_manager` `:851`、deepcopy `:868`） |
| `vllm/compilation/backends.py:934-971`（`configure_post_pass`） | 步骤②：两个钩子的注入与 `ignore_prefix` |
| `vllm/compilation/backends.py:973`、`:1027`（`_log_compilation_config`） | tlparse 产物 `vllm_compilation_config` |
| `vllm/compilation/backends.py:1020-1339`（`__call__`） | 六个步骤的全部代码 |
| `vllm/compilation/backends.py:1031-1079` | 步骤①：四要素 hash 与目录树 |
| `vllm/compilation/backends.py:1085-1101` | ngram 强制关闭缓存；`initialize_cache` |
| `vllm/compilation/backends.py:1149-1164` | `num_graphs_seen` 与 Dynamo 时长报告 |
| `vllm/compilation/backends.py:1168`、`:1274` | `assert not self._called` 与置位 |
| `vllm/compilation/backends.py:1173-1228` | 步骤③④：Inductor 分区旁路、`split_graph`、清单、fake_args、interpreter、`save_to_file` |
| `vllm/compilation/backends.py:1240-1272` | BACKED 0/1 区间修正；`computation_graph.py` 转储 |
| `vllm/compilation/backends.py:1279-1326` | 步骤⑤⑥：codegen、getattr 取产物、`sym_tensor_indices` 与 `copy_and_call` |
| `vllm/compilation/compiler_interface.py:27-114`（`CompilerInterface`） | compile、load、compute_hash、initialize_cache 四个方法 |
| `vllm/compilation/compiler_interface.py:193-207`（`is_compile_cache_enabled`） | 缓存的三个开关 |
| `vllm/compilation/monitor.py:62-104` | profiling run 的零编译断言；capture 的检查 |
| `vllm/compilation/counter.py:13-55` | 16 个计数器字段与 `expect` 的差值断言 |
| `vllm/compilation/piecewise_backend.py:189-190`（`compile_all_ranges`） | 构造时完成全量预编译（不变量 b 的执行点） |
| `vllm/compilation/passes/pass_manager.py:91`（`PostGradPassManager`） | 挂在 post_grad 钩子上的编排器 |
| `vllm/compilation/caching.py:166`（`VllmSerializableFunction`） | 返回值的封装 |
| `vllm/platforms/interface.py:177`、`:248` | `pass_key` 的默认值与平台编译器的 qualname |

