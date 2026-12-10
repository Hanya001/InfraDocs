# 第 5 章 Dynamo 前端：@support_torch_compile 与「一次捕获」

“把模型编译一次，然后永远复用”听起来理所当然，做起来却与 `torch.compile` 自带的一个机制正面冲突：每次调用之前的 guard 核对。原生设计中，每次调用都要先核对一批前提：输入的形状、dtype、设备、Python 全局状态是否都和捕获时一致。全部一致才复用编译产物，否则当场重新捕获、重新编译。这套机制是为训练循环设计的：训练循环里形状几乎不变，检查很便宜，这份保险很值得。但推理服务里每步的 token 数都在变。如果每个新的数值都可能触发一次以秒计的重新编译，而且发生在服务期，服务等于不可用。

本章回答的问题是：vLLM 凭什么可以把这套机制整个拆掉，承诺整个服务生命周期只捕获一次、只编译一次。答案由三部分组成。第一部分是一个装饰器，它把模型类改造成自我编译的模块。第二部分是一套标注机制，它把形状信息全部显式化，动态性靠声明，不靠猜。第三部分是三个互相配合的手段：拆掉 guard，把编译产物直接写进函数的字节码，让任何试图重新捕获的行为当场报错。三者合起来，把“一次捕获”从一个愿望变成一个被运行时断言保护的不变量。

本章在整条编译管线里处在 `torch.compile(model)` 之后的“dynamo 一次捕获”一步。输入是模型本身，也就是被装饰器改写过的模型类；输出是一张整图 FX，它唯一的符号维是 num_tokens。捕获内部做四件事：用 fake tensor 推演，把字节码变成 FX 图，不做真实计算；丢掉全部 guard，用结构不变量保证正确；用字节码替换让 eval-frame 退场，dynamo 不再参与；处理动态 shape。此后的步骤是切分、全量预编译、生成外壳，以及服务期查 range 执行。

```text
torch.compile(model)
│
├─ dynamo 一次捕获 ◄== 本章
│    ├─ fake tensor 推演:字节码 → FX 图(不做真实计算)
│    ├─ guard 全部丢弃 + 结构不变量兜底
│    ├─ 字节码替换:eval-frame 退场,dynamo 不再参与
│    └─ 动态 shape:收敛到 num_tokens / 声明符号 / 退出编译
│         └──▶ 整图 FX(唯一符号维 num_tokens)
│
├─ 切分 split_graph ─▶ submod_0..N
├─ 全量预编译(片段 × range):AOT → pass → Inductor
├─ 生成外壳
└─ serve 期:查 range 执行
```

## 本章用到的概念

- dynamo 逐条解释执行 Python 字节码，把可以符号化的计算录成一张 FX 图。这张图由 `GraphModule`（FX 图模块）承载。全图模式（`fullgraph=True`）禁止中途发生 graph break，捕获必须一次成功，见[第 3 章](03-编译栈全景架构.md)。
- guard（守卫条件）是 dynamo 捕获时记录的一组断言，内容包括张量的 shape、dtype、device 以及 Python 值等。下一次调用时先逐条评估，全部通过才复用产物，任何一条失败就触发重新 trace（re-trace）。第 1 章已经用它解释过重新编译为什么不可接受。
- `torch._dynamo.mark_dynamic`（标注动态维）把某一维变成符号 `SymInt`。符号分两种：BACKED（有界，可能被特化成 0 或 1）和 UNBACKED（无界，保证不加 guard），见下文“标注动态维”一节和[第 9 章](09-逐range编译与Inductor对接.md)。
- `CompilationConfig.mode`（见[第 4 章](04-配置体系与优化级别.md)）：四档编译模式决定本章的机制是否激活。`NONE` 与 `STOCK_TORCH_COMPILE` 两档下，装饰器整体旁路。
- ForwardContext（前向上下文）是 `vllm/forward_context.py` 里的模块级全局状态，由 `set_forward_context` 上下文管理器设置，由 `get_forward_context()` 读取（`vllm/forward_context.py:196-209`，详见[第 2 章](02-vLLM-V1引擎最小背景.md)）。本章用它解释 encoder-decoder 模型为什么走旁路。

## 计算结构在服务期内不变，所以 guard 可以丢掉

vLLM 对自己的运行时有一个原生 `torch.compile` 不具备的观察：在服务生命周期内，计算结构是不变量。权重冻结，控制流固定，每层调用的算子集合固定，唯一变化的量是一个整数，即本步的 token 数；而这个整数已经被区间编译和尺寸桶覆盖（第 4、9 章）。原生 guard 换来的是“任意输入下的正确性”，这是一个无限的承诺，所以每次调用都要付费。vLLM 只需要“推理输入下的正确性”，这是一个有限的承诺，可以由别的东西担保。

丢弃 guard 是命题 P2（不变量换性能：用推理服务里成立的不变量换取性能）最激进的一次交换。丢掉的是两项开销：guard 评估是每步都要支付的 Python 开销，重新编译是不可控的秒级尾延迟。代价是正确性要靠一条不变量来担保，即合法输入中不存在任何一个会要求第二次 trace。这并不是赌运气，而是用三道防线把“不会发生”变成“发生了就当场报错”。第一道，guard 全部丢弃，连评估的通道都拆掉。第二道，默认路径用字节码替换把 dynamo 整个移出运行时，第二次 trace 在结构上无处发生。第三道，调试路径用 `set_stance("fail_on_recompile")` 把重新 trace 变成运行时断言。再加上“启动期编完一切”：monitor 断言 profiling run 期间编译次数为零（`vllm/compilation/monitor.py:63`）。于是正确性的保障从“每次检查”移到了“一次性证明加永久断言”。

这也是全篇因果链的一个环节。decode 是 CPU/launch bound，所以要消除 Python 开销；guard 评估与 eval-frame 机制都是 Python 开销；编译的代价是启动时间，所以全部前置、全部缓存，于是可以丢 guard、只 trace 一次。

## 动态维写在类型注解里

哪一维是动态的，不看运行时数据，也不靠 dynamo 自动推断，而是写在 `forward` 的类型注解里。注解为 `torch.Tensor`、`torch.Tensor | None` 或 `IntermediateTensors`（中间张量字典，是 Pipeline Parallel 的层间载体）的参数，第 0 维就是动态维。这是命题 P5（显式优于隐式）在前端的体现：代码就是文档，函数签名就是双方约定的内容。与之配套的是 `torch.compile(..., dynamic=False)`，它关闭 dynamo 的自动动态化，动态性唯一的来源就是显式标注。这也是对命题 P7（shape 是推理编译的核心矛盾）的直接回应：shape 既然是矛盾所在，就必须显式声明、集中管理，而不是散落在运行时的猜测里。

## 装饰器对模型类的三处改写

这一节回答的问题是：怎样让一个普通的 `nn.Module` 模型类，在不改模型代码的前提下变成自我编译的模块。要做到这一点，编译能力必须注入继承链，运行时入口必须由 vLLM 自己掌握。`@support_torch_compile` 接收模型类 `cls`，即 `models/*.py` 里的 `nn.Module` 子类，对应第 3 章五层全景里 L1 层的产物。它改写 `cls` 的三个部件：`__bases__`、`__init__` 和 `__call__`。改写之后得到的类，运行时入口是 `cls.__call__`，编译能力来自注入的基类。

### 把编译 wrapper 注入基类

`@support_torch_compile`（`vllm/compilation/decorators.py:118`）的第一步，是把 `TorchCompileWithNoGuardsWrapper`（无 guard 的编译 wrapper）追加到基类元组里。关键只有四行：

```python
# vllm/compilation/decorators.py:340-351 (v0.27.1,节选)
    if TorchCompileWithNoGuardsWrapper in cls.__bases__:
        return cls                                        # 幂等:重复装饰不叠基类
    cls.__bases__ = cls.__bases__ + (TorchCompileWithNoGuardsWrapper,)  # 追加到元组末尾
    setattr(cls, IGNORE_COMPILE_KEY, False)              # 编译忽略标记复位
```

这一步有两个要点。一是幂等：重复装饰时直接返回，不会再叠加基类。二是不干扰 MRO：新基类追加到元组末尾，模型原有的继承链，也就是 `super().__init__` 的走向，完全不受影响。同时，`IGNORE_COMPILE_KEY`（编译忽略标记，值为 `"_ignore_compile_vllm"`）被置为 False。如果某个子类不想继承父类的编译行为，用 `ignore_torch_compile`（`vllm/compilation/decorators.py:58`）把它置为 True 即可。装饰器体系因此对继承开放。

### 包装 `__init__`

第二步是包装 `__init__`。包装后的 `__init__` 接收原来的构造参数，其中可以带一个可选的 vllm_config，缺省时从当前上下文取。它先调用原来的 `__init__` 把模块建好，再记录 `self.vllm_config` 与 compilation_config，计算 `do_not_compile`（是否跳过编译），最后调用 `TorchCompileWithNoGuardsWrapper.__init__`，由它构造 VllmBackend 并发起 `torch.compile`。`do_not_compile` 为 True 的条件只有三个：`mode` 属于 {NONE, STOCK_TORCH_COMPILE}，前者不编译，后者由上层的 model runner 统一处理；类被 ignore；`enable_if`（条件启用回调，类型是 `VllmConfig → bool`）返回 False。

### 安装 `cls.__call__`

第三步把 `cls.__call__`（`vllm/compilation/decorators.py:719`）安装为运行时入口。这里有一个结构上的选择：vLLM 不让 `torch.compile` 包住整个模型调用。被 compile 的只是 `self.forward`，即 `vllm/compilation/wrapper.py:127` 的 `compiled_ptr`。`cls.__call__` 始终由 vLLM 自己控制，编译与否、走哪条路径，都由 vLLM 决定。改写后的类平时与普通模型没有区别，直到第一次调用 forward 才进入下文的分诊与标注。

## 装饰器的参数与动态维的推断

装饰器从 `cls.forward` 的 `inspect.signature` 出发。`cls_decorator_helper` 在用户没有显式给参数时按类型注解推断，把结果整理成 `dynamic_arg_dims`（动态维表），交给 `_support_torch_compile`（`vllm/compilation/decorators.py:331`）。推断规则是：参数的注解属于 {`torch.Tensor`, `torch.Tensor | None`, `torch.FloatTensor`, `torch.FloatTensor | None`, `IntermediateTensors`, `IntermediateTensors | None`} 之一时，该参数的第 0 维是动态维（`vllm/compilation/decorators.py:201-231`，其中注解白名单在 `:211-219`）。如果推断结果为空，用户也没有显式给出，装饰器直接 raise。要编译，就必须声明动态维；不存在“默认全静态”这条路径。

显式给参数时，完整的参数如下表。前四行决定动态维，后两行是编译开关。

| 参数 | 取值形态 | 效果 |
|---|---|---|
| `dynamic_arg_dims={"x": 0}` | int | x 的第 0 维动态 |
| `dynamic_arg_dims={"x": [0, 1]}` | `list[int]` | 多个维度动态 |
| `dynamic_arg_dims={"x": {0: "b"}}` | `dict[int, str]` | 从维度到 shape_id（形状标识）的映射。UNBACKED 下 shape_id 相同的维度共享同一个符号。需要 torch 2.11 及以上版本（`vllm/compilation/decorators.py:36`） |
| `mark_unbacked_dims={"x": 0}` | `dict[str, int]` 或 `list[int]` | 强制该维为 UNBACKED，避免 dummy 输入被特化成 0 或 1。视觉 encoder 常用 |
| `enable_if=...` | Callable | 按运行时配置决定是否编译，例如 `should_torch_compile_mm_encoder`（`vllm/compilation/decorators.py:53`） |
| `is_encoder=True` | bool | 编译区间的上限用 MAX_INT32，而不是 max_num_batched_tokens，因为 encoder 的输入形状不可预测 |

## 第一次调用

第一次 forward 的全过程如下图所示。下面四小节依次说明四条快速分诊路径、动态维的标注、源文件的登记和 guard 的过滤。

```mermaid
sequenceDiagram
    autonumber
    participant RUN as GPUModelRunner
    participant MODEL as cls.__call__
    participant WRAP as Wrapper
    participant DYN as dynamo
    participant INL as inline_call_ 的 vLLM 包装
    participant BACK as VllmBackend

    RUN->>MODEL: 首次 forward 调用
    MODEL->>MODEL: _mark_dynamic_inputs 标注动态维
    MODEL->>MODEL: forward 所在文件写入 traced_files
    MODEL->>INL: 用 unittest.mock.patch 包装 InliningInstructionTranslator
    MODEL->>WRAP: 调用 torch.compile 包装的 forward
    WRAP->>DYN: eval_frame 启动捕获
    DYN->>INL: 每内联一个被调函数
    INL-->>MODEL: 该函数的源文件写入 traced_files
    DYN->>BACK: 捕获完成，提交整张 FX 图
    BACK-->>WRAP: 逐个 piece 编译并返回产物
    WRAP-->>MODEL: bytecode_hook 保存变换后的字节码
    MODEL-->>RUN: 返回首步输出
```

### 四条快速分诊路径

`cls.__call__`（`vllm/compilation/decorators.py:502-520`，第四条在 `:576-581`）先做四条快速分诊。命中任何一条，都不走首次编译路径。

1. `do_not_compile` 为 True，或者 `torch.compiler.is_compiling()` 为 True，直接调用 `forward`。后者表示当前已经在某一次编译的内部，例如 TPU 在 runner 层编译。
2. ForwardContext 携带 `skip_compiled`，走旁路。encoder-decoder 模型第一次 forward 的形状和类型多变，捕获不出一张单一的图。
3. `aot_compiled_fn` 已经就绪，直接调用它。典型的情况是从磁盘加载，见[第 13 章](13-编译缓存与AOT.md)。
4. `self.compiled` 已经置位，走 `TorchCompileWithNoGuardsWrapper.__call__` 的快路径。

四条都不命中，才进入首次编译路径。

### 标注动态维

首次编译路径的第一步是 `_mark_dynamic_inputs`（标注动态输入，`vllm/compilation/decorators.py:414-500`）。它的输入是用 `inspect.signature(mod.__class__.forward).bind` 绑定之后的实参。它按归一化后的 `dynamic_arg_dims` 逐个参数做标注；归一化是把 int、list、dict 三种写法统一成 `dict[int, str|None]`。输出是带符号维的输入张量，交给 dynamo。

标注的具体动作由 `DynamicShapesConfig`（动态 shape 配置，`vllm/config/compilation.py:355`）的 `type` 字段决定，有三种取值。

- BACKED（默认）：调用 `torch._dynamo.mark_dynamic(arg, dims)`，维度变成有界的符号，shape_id 被忽略。此时 `{0: "b"}` 等价于 `0`。
- UNBACKED：调用 `mark_unbacked`（标注无界符号维），即 `torch._dynamo.decorators.mark_unbacked(arg, dim, hint_override=arg.size()[dim], shape_id=shape_id)`。符号无界，保证不加 guard。`hint_override`（提示覆写）把当前的具体尺寸作为提示传给 fake tensor 传播，使符号化不牺牲数据无关推理的精度。shape_id 相同的维度共享同一个符号，`input_ids` 与 `positions` 因此被识别为同一个 token 数。
- BACKED_SIZE_OBLIVIOUS（实验性）：符号名义上有界，但对待方式与无界相同。首次编译的路径会据此打开 `torch.fx.experimental` 的 `backed_size_oblivious` 开关。它介于“有界、可以特化”与“无界、不加 guard”之间，设计动机与丢弃 guard 相同。

此外，`mark_unbacked_dims` 表不受 ds_type（即前文的 `type` 字段）影响，单独生效；负数下标用 `arg.ndim + d` 归一。参数类型只接受 Tensor 与 `IntermediateTensors`，其余 raise。

### 被追踪的源文件进入缓存键

接着把源文件登记进缓存键。`original_code_object()`（`vllm/compilation/wrapper.py:206-208`）返回 `cls.forward` 变换前的原始 code 对象，它的 `co_filename` 被记入 `traced_files`（`vllm/compilation/decorators.py:585-604`）。然后 vLLM 接管 dynamo 的内联入口，把每个被内联函数的文件也记入（`vllm/compilation/decorators.py:610-615`）。得到的 `traced_files`（被 trace 的源文件集合）进入编译缓存 key。

```python
# 接管 InliningInstructionTranslator.inline_call_(示意图,非逐行源码)
inline_call = InliningInstructionTranslator.inline_call_      # 原实现

def patched_inline_call(self_):                              # vLLM 的包装层
    traced_files.add(self_.f_code.co_filename)               # 被内联者的源文件入集合
    return inline_call(self_)                                # 照常内联
```

dynamo 遇到函数调用时，由 `InliningInstructionTranslator.inline_call_` 执行内联。vLLM 用 `unittest.mock.patch` 给它包一层，凡是被内联的函数，它的源文件都进入集合：模型的、attention backend 的，以及任何被 trace 经过的 Python 文件。关键的设计在缓存一侧，见[第 8 章](08-VllmBackend总编排.md)和[第 13 章](13-编译缓存与AOT.md)：进哈希的是这些文件的内容，不是路径。改一行模型代码，内容变了，cache hash 变了，缓存自动失效并重编；文件没动，缓存直接加载。AOT 加载路径也用这个集合做校验：`_verify_source_unchanged`（`vllm/compilation/decorators.py:265-281`）逐个文件比较磁盘上的内容与序列化时记录的校验和，不一致就拒绝加载。

### guard 的过滤：guard_filter_fn 的三种状态

最后是 guard 的处理。vLLM 在 `torch.compile` 的 options 里安装 `guard_filter_fn`（guard 过滤函数）。dynamo 生成的 guard 列表经过它过滤之后才保存，默认结果是空列表。

```python
# vllm/compilation/wrapper.py:105-125 (v0.27.1)
        if mode != CompilationMode.STOCK_TORCH_COMPILE:
            # Drop all the guards.
            if self.evaluate_guards:
                # ... 前置断言:必须 VLLM_USE_BYTECODE_HOOK=0 且非 UNBACKED
                options["guard_filter_fn"] = lambda x: [
                    entry.guard_type == "SHAPE_ENV" for entry in x
                ]
            else:
                if hasattr(torch.compiler, "skip_all_guards_unsafe"):
                    options["guard_filter_fn"] = torch.compiler.skip_all_guards_unsafe
                else:
                    # Equivalent fallback for older PyTorch: skip all guards
                    options["guard_filter_fn"] = lambda x: [False for _ in x]
```

`guard_filter_fn` 有三种状态。

- `mode` 是 STOCK_TORCH_COMPILE 时不安装过滤函数，guard 交给上游的语义处理。
- `evaluate_guards`（调试开关，`vllm/config/compilation.py:368`）为 True 时，只保留 SHAPE_ENV 类的 guard。这种模式用来在 tlparse 里观察动态 shape 的断言，并在重新编译发生时把它暴露出来。它要求 `VLLM_USE_BYTECODE_HOOK=0`，并且与 UNBACKED 互斥，因为 UNBACKED 根本不产生 guard。
- 生产环境的默认状态是 `torch.compiler.skip_all_guards_unsafe`，意思是“不安全地跳过全部 guard”，由 torch 2.10 及以上的版本提供。旧版本的 torch 用“每条 guard 置为 False”的等价写法兜底。

原生 `torch.compile` 与 vLLM 的 `TorchCompileWithNoGuardsWrapper` 在 guard 上的差别如下图。

```mermaid
flowchart LR
    classDef torch fill:#FEF3C7,stroke:#F59E0B,color:#78350F
    classDef vllm fill:#DBEAFE,stroke:#3B82F6,color:#1E3A8A
    classDef artifact fill:#D1FAE5,stroke:#10B981,color:#064E3B
    classDef danger fill:#FEE2E2,stroke:#EF4444,color:#7F1D1D

    subgraph NAT[原生 torch.compile]
        A[每次调用] -.-> G{逐条评估 guards}
        G -.->|全部通过| C[复用产物]
        G -.->|任一失败| R[重新 trace 并重编译]
        R -.-> D1[服务期秒级卡顿<br/>次数超限后退回 eager]
    end

    subgraph VLM[vLLM TorchCompileWithNoGuardsWrapper]
        V([首次调用编译一次]) ==> S[skip_all_guards_unsafe<br/>guards 全部丢弃]
        S --> Z[(唯一的编译产物)]
        N2[后续每次调用] -.->|不评估 不判断| Z
        S -.-> H[字节码替换<br/>或 fail_on_recompile 断言]
    end

    class A,G,C,R,D1 torch
    class D1 danger
    class V,S,Z,N2,H vllm
    class Z artifact
```

原生 `torch.compile` 保留的 guard 大致是下面这种样子（示意图，不是真实的 dump）。经过 `guard_filter_fn = skip_all_guards_unsafe` 之后，列表变空，每次调用不再求值、不再分支，也没有了重新编译的通道。正确性不再由 guard 担保，改由不变量担保。

```text
[ TENSOR_MATCH  input_ids   dtype=int64  device=cuda ]
[ TENSOR_MATCH  positions   dtype=int64  device=cuda ]
[ SHAPE_ENV     s0 >= 2                  ← 0/1 特化  ]
[ ...           数十条,每次调用逐条求值 ...           ]
        │  vLLM: guard_filter_fn = skip_all_guards_unsafe
        ▼
[ ]  ← 空列表:不求值、不分支、没有重新编译的通道
```

同一处还有两个收尾动作。第一个与 BACKED 的 0/1 特化有关。dynamo 对有界的符号默认特化为 0、1 和不小于 2 三种情况，所以 guard 里会出现 `s0 >= 2` 这类断言。在 evaluate_guards 调试模式下，num_tokens=1 的 decode 批会让这条 guard 必然失败。修复在 `vllm/compilation/backends.py:1240-1257`：BACKED 加 evaluate_guards 时，把 shape env 里 `var_to_range` 下界为 2 的符号统一放宽为 0，把这条本来必然失败的 guard 去掉。第二个是，既然 guard 反正要丢，C++ 符号 shape guard 的编译也一并关掉，节省编译时间（`enable_cpp_symbolic_shape_guards=False`，`vllm/compilation/decorators.py:621-682`）。

最终发起的编译是 `torch.compile(compiled_ptr, fullgraph=True, dynamic=False, backend=backend, options=options)`（`vllm/compilation/wrapper.py:148-154`）。`fullgraph=True` 保证一次捕获必须完整；`dynamic=False` 保证 dynamo 不做自动动态化，动态性唯一的入口是前面讲的显式标注。

## 第二次调用起：字节码替换与重新编译断言

首次编译之后的调用路径由 `VLLM_USE_BYTECODE_HOOK`（字节码钩子开关，默认 1，`vllm/envs.py:766-767`）决定。两条路径的入口都在 `TorchCompileWithNoGuardsWrapper.__call__`（`vllm/compilation/wrapper.py:171-201`）。

### 默认路径：替换 `forward.__code__`

替换字节码的目的是让 eval-frame 整体退场。即使 guard 已经全部丢掉，dynamo 的 eval-frame 机制仍然会在每次调用时走一遍“查缓存、核对代码对象、进入帧转换”的流程，这些都是 Python 开销。默认的钩子路径只为一个目标服务：首次编译完成后，服务的热路径上不再有 dynamo 的任何部分。没有 guard 评估，没有缓存查找，没有帧转换，只剩一次代码对象的替换。

整个链路分三步：钩子截获，保存字节码，进出时替换代码。钩子的注册发生在 wrapper 的构造期：`TorchCompileWithNoGuardsWrapper.__init__`（`vllm/compilation/wrapper.py:72-160`）用 `torch._dynamo.convert_frame.register_bytecode_hook` 注册 `bytecode_hook`（字节码钩子）。首次调用时先强制做一次全新的编译，把旧条目用 `remove_from_cache` 移除。dynamo 完成变换时回调钩子，`bytecode_hook`（`vllm/compilation/wrapper.py:210-264`）核对 frame 的归属之后，把变换后的字节码存进 `self._compiled_bytecode`。此后每次调用走 `_dispatch_to_compiled_code`（`vllm/compilation/wrapper.py:273-290`）：进入时把 `cls.forward.__code__` 换成变换后的字节码，退出时换回来。这样做是合法的，理由写在 docstring 里：dynamo 保证变换后的字节码与原字节码有完全相同的参数、cell 变量和 free 变量。

于是完整的运行时调用链收敛为四步：`cls.__call__` 的快路径，`TorchCompileWithNoGuardsWrapper.__call__`，`_dispatch_to_compiled_code` 替换代码，然后变换后的字节码直接执行并进入编译产物。这条链上有两级 Python 入口，没有 dynamo，没有编译。这是第 3 章 L5 运行时执行层“零 Python 编排”在前端的那一半，另一半在[第 11 章](11-代码生成与可序列化产物.md)和[第 12 章](12-CUDA-Graph与运行时分派.md)。

钩子还顺带做两件事。一是用 `depyf` 把变换后的字节码反编译，存成 `transformed_code.py` 供调试，见[第 15 章](15-动手实践与调试.md)。二是做一项检查：如果开启了 cudagraph，并且变换后字节码的 `co_names` 里含有 `"update"`，钩子当场 raise。`co_names` 里有 `"update"` 意味着 forward 里原地修改了 nn.Module 的 buffer，在图捕获下这会造成静默的错误。这是又一道把隐患挡在启动期的断言。

### 非 hook 路径

非 hook 路径为调试或旧版本的 torch 保留。每次调用都包在 `_compilation_context`（`vllm/compilation/wrapper.py:26-44`）里，它临时把 dynamo 的 cache_size_limit 提高到 2048、accumulated 提高到 8192；qwen2_5_vl 这类模型需要这么大的上限。从第二次调用起，如果 evaluate_guards 开启，调用还包在 `torch.compiler.set_stance("fail_on_recompile")` 里。`set_stance`（设置编译姿态）让任何重新 trace 直接抛错，把“永不重新捕获”升级为运行时断言。另有 `reset_compile_wrapper`（`vllm/compilation/wrapper.py:293-346`），它在 elastic EP 场景下把整套编译状态归零后重走。

## LlamaModel 的一次捕获，以及不丢 guard 会怎样

`LlamaModel` 的装饰是整个仓库里最典型的写法（`vllm/model_executor/models/llama.py:334-343`）。四个输入参数 input_ids、positions、intermediate_tensors、inputs_embeds 显式给出 `{0: "b"}`：第 0 维动态，并且共享 shape_id "b"。对应的 `forward` 签名（`vllm/model_executor/models/llama.py:400-407`）的类型注解本来就可以推断出同样的集合，显式写出的增量只在 shape_id。

在默认配置（BACKED 加 hook 开启）下推演第一次调用，分三步。第一步，`_mark_dynamic_inputs` 把四个张量的第 0 维标为有界符号，权重和其余维度保持静态。第二步，dynamo 以 fullgraph 捕获，得到一张 FX GraphModule，唯一的符号维是 num_tokens。这是 L2 的产物，见第 3 章；它交给 VllmBackend 走六步流水线，见第 8 章。第三步，guard 全部丢弃，变换后的字节码被钩子截获。此后在服务期，num_tokens 无论是 1 还是 4096，都复用同一份入口，由[第 9 章](09-逐range编译与Inductor对接.md)的区间产物和第 12 章的图分派接住。

再看如果不丢 guard 会怎样。在原生的 `dynamic=False` 下，shape 全部静态特化，guard 里是具体尺寸的断言。num_tokens 从 7 变成 8，guard 失败，触发重新 trace，VllmBackend 的六步流水线整体重跑，每个片段乘以每个 range 重新编译，秒级的卡顿落在服务期。decode 的 num_tokens 序列几乎每步都不同，重新编译会一直持续，直到撞上 dynamo 默认的 cache_size_limit（上游默认只有 8）才停。之后它静默地退回 eager 模式，性能消失，而且没有报错。改用 `dynamic=True` 的自动动态化也不行：首次仍然按静态捕获，看到变化才升级为符号，升级本身就是一次重新编译；再加上 0/1 特化，num_tokens=1 会自成一份产物。所以 vLLM 的答案不是“更聪明的 guard”，而是把动态性提前声明、把 guard 这条通道整个拆掉，再用断言保证没有人能把它装回去。

## 小结

装饰器对模型类做三处改写：注入基类，包装构造函数，安装入口。这与命题 P5 有关，[第 14 章](14-设计哲学总结.md)讨论命题 P4 的边界时对此有说明。动态维写在类型注解里，这一点同时与 P5 和 P7 有关。guard 全部丢弃，guard 的评估和重新编译的通道一并拆除。字节码替换让 dynamo 退出运行时。`traced_files` 按文件内容关联缓存，改了代码缓存就失效。

本章的机制主要体现命题 P2（不变量换性能）：用“计算结构不变”这个推理侧的不变量，换掉了每步的 guard 评估和重新编译带来的尾延迟。P1（compile once, run forever）和 P5（显式优于隐式）是它的两个侧面。本章捕获的单张图是[第 6 章](06-Piecewise切分.md)切分的输入。

## 参考资料

1. [vLLM design doc — torch.compile（Dynamic shapes & guard dropping 一节）](https://docs.vllm.ai/en/latest/design/torch_compile/) — BACKED、UNBACKED、SIZE_OBLIVIOUS 与 `guard_filter_fn` 的语义与 0.27.1 源码一致
2. [vLLM design doc — Optimization Levels](https://docs.vllm.ai/en/latest/design/optimization_levels/) — mode 的四档与 0.27.1 源码一致，见[第 4 章](04-配置体系与优化级别.md)
3. [vLLM design doc — Debug vLLM Compile](https://docs.vllm.ai/en/latest/design/debug_vllm_compile/) — `transformed_code.py`、tlparse 与 0.27.1 源码一致，见[第 15 章](15-动手实践与调试.md)
4. [vLLM blog — Introduction to torch.compile and How It Works with vLLM (2025-08-20)](https://vllm.ai/blog/2025-08-20-torch-compile) — 仅作背景叙述
5. [PyTorch blog — PyTorch + vLLM](https://pytorch.org/blog/pytorch-vllm-%E2%99%A5%EF%B8%8F/) — 仅作背景叙述（`skip_all_guards_unsafe` 与 bytecode hook 由上游配合提供）
6. [RFC issue #6378 — A Graph Optimization System in vLLM using torch.compile](https://github.com/vllm-project/vllm/issues/6378) — 仅作背景叙述
7. [v0.8.1 历史 torch_compile 设计文档](https://docs.vllm.ai/en/v0.8.1/design/v1/torch_compile.html) — 仅作背景叙述，用于对比演进过程：早期没有类型注解推断，也没有 bytecode hook

## 源码锚点索引

表中的行号都以 vLLM 0.27.1 为准。

| 锚点 | 内容 |
|---|---|
| `vllm/compilation/decorators.py:48` | `IGNORE_COMPILE_KEY = "_ignore_compile_vllm"` |
| `vllm/compilation/decorators.py:58` | `ignore_torch_compile`：子类不参与编译 |
| `vllm/compilation/decorators.py:36` | `_SUPPORTS_SHAPE_ID`（torch 2.11 及以上才有 shape_id） |
| `vllm/compilation/decorators.py:85-125` | `support_torch_compile` 的重载与实现 |
| `vllm/compilation/decorators.py:201-231` | `cls_decorator_helper`：按类型注解推断动态维 |
| `vllm/compilation/decorators.py:211-219` | 注解白名单：Tensor、FloatTensor、IntermediateTensors |
| `vllm/compilation/decorators.py:331` | `_support_torch_compile` 主流程 |
| `vllm/compilation/decorators.py:340-351` | 基类注入（幂等，不影响 MRO） |
| `vllm/compilation/decorators.py:353-412` | 包装 `__init__`：记录 vllm_config，计算 `do_not_compile` |
| `vllm/compilation/decorators.py:390-395` | `do_not_compile` 的三个条件（`mode` 属于 {NONE, STOCK}、被 ignore、`enable_if`） |
| `vllm/compilation/decorators.py:414-500` | `_mark_dynamic_inputs`：BACKED 与 UNBACKED 的标注 |
| `vllm/compilation/decorators.py:502-520` | `cls.__call__` 的四条快速分诊路径（第四条在 `:576-581`） |
| `vllm/compilation/decorators.py:585-604` | 首次编译路径：标注，并把 forward 所在的文件记入 `traced_files` |
| `vllm/compilation/decorators.py:610-615` | 接管 `inline_call_`：被内联的文件记入 `traced_files` |
| `vllm/compilation/decorators.py:621-682` | 关闭 C++ guard 的编译，三组 config patch，AOT 与 JIT 的分叉 |
| `vllm/compilation/decorators.py:719` | `cls.__call__` 的安装点 |
| `vllm/compilation/decorators.py:265-281` | `_verify_source_unchanged`：AOT 加载时校验源文件 |
| `vllm/compilation/wrapper.py:26-44` | `_compilation_context`：cache 上限 2048 与 8192 |
| `vllm/compilation/wrapper.py:72-160` | `TorchCompileWithNoGuardsWrapper.__init__` |
| `vllm/compilation/wrapper.py:105-125` | `guard_filter_fn` 的三种状态 |
| `vllm/compilation/wrapper.py:148-154` | `torch.compile(fullgraph=True, dynamic=False)` |
| `vllm/compilation/wrapper.py:171-201` | `__call__`：hook 与非 hook 两条路径 |
| `vllm/compilation/wrapper.py:206-208` | `original_code_object`：取变换前的原始 code 对象 |
| `vllm/compilation/wrapper.py:210-264` | `bytecode_hook`：截获字节码，用 depyf 落盘，检查 `update` |
| `vllm/compilation/wrapper.py:273-290` | `_dispatch_to_compiled_code`：替换 `forward.__code__` |
| `vllm/compilation/wrapper.py:293-346` | `reset_compile_wrapper`：elastic EP 场景下的重置 |
| `vllm/config/compilation.py:334-351` | `DynamicShapesType`：BACKED、UNBACKED、SIZE_OBLIVIOUS |
| `vllm/config/compilation.py:355-394` | `DynamicShapesConfig`：type、evaluate_guards、32bit |
| `vllm/compilation/backends.py:1240-1257` | BACKED 下界从 2 放宽为 0（evaluate_guards 调试） |
| `vllm/compilation/monitor.py:63-80` | `monitor_profiling_run`：断言编译次数为零 |
| `vllm/forward_context.py:196-209` | ForwardContext 的模块级全局状态与 `get_forward_context` |
| `vllm/envs.py:766-767` | `VLLM_USE_BYTECODE_HOOK`，默认 1 |
| `vllm/model_executor/models/llama.py:334-343` | `LlamaModel` 的装饰（`dynamic_arg_dims` 显式给出 shape_id） |
| `vllm/model_executor/models/llama.py:400-407` | `LlamaModel.forward` 的签名 |

