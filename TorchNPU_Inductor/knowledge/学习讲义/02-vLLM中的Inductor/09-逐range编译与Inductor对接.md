# 第 9 章 逐 range 编译：PiecewiseBackend 与 Inductor 的对接

[第 6 章](06-Piecewise切分.md)把每个可编译片段替换成了一个片段后端对象，当时只说明它会编译，没有说明怎样编译。本章讲这个问题。每个片段的图里，除了一个随每步批大小变化的维度之外，其余的形状都是确定的。这个维度使编译器面临一个选择。按固定的大小编译，形状可以写进生成的 kernel，调优器还可以针对这一个形状找出最好的配置；但服务期的批大小各不相同，不可能每个都编一份。按可变的大小编译，一份产物可以处理任何批大小，但每个 kernel 都要带着运行时的边界计算和掩码，也无法针对形状调优。

vLLM 的做法是同时使用两种策略。少数高频的尺寸各编一份形状确定的产物；其余所有可能的尺寸收进少数几个区间，每个区间编一份带符号的产物。启动时全部编完，运行时按到来的批大小查表取用。[第 3 章](03-编译栈全景架构.md)五层结构里的第四层（L4）由此完整。但是“一个片段编多份”与上游 Inductor 的一个假设冲突：Inductor 假定一次 trace 对应一次编译，它的缓存查找、缓存 key 的计算和 fake tensor 的一致性检查，都假定编译发生在 dynamo 的上下文之内。本章的后半部分列出这个冲突的全部表现，以及 vLLM 加在中间的适配层：一组运行时补丁，每一条都有存在的理由；以及上游为“在 dynamo 之外使用 Inductor”提供的入口 `standalone_compile`。

本章位于[第 8 章](08-VllmBackend总编排.md)六个步骤中第④步的内部。`PiecewiseCompileInterpreter.run`（`vllm/compilation/backends.py:1222`）逐个片段构造 `PiecewiseBackend`，构造函数里把所有的 range 编完，随后第⑤步的代码生成直接引用这些产物。本章的输入是每个片段的 FX 图和定稿的 `compilation_config`，输出是服务期按 `num_tokens` 查表取用的编译产物。

```text
torch.compile(model)
│
├─ dynamo 一次捕获 ─▶ 整图 FX(唯一符号维 num_tokens)
├─ 切分 ─▶ submod_0..N
│
├─ 全量预编译 ◄== 本章
│    for 片段 in 可编译段:
│      for range in [尺寸点…, 区间…]:
│        └─ compile_fx(这个片段, 这个 range)
│             ├─ AOTAutograd(泛函化 + shape 参数化)
│             ├─ pass 流水线
│             └─ Inductor lowering/codegen ─▶ kernel
│        产物登记进该片段的 range_entries[range]
│
├─ 生成执行函数
└─ serve 期:PiecewiseBackend 按 num_tokens 查 range 取产物
```

## `PiecewiseBackend`、两张 shape 表与 `compile_fx`

**`PiecewiseBackend` 与 `sym_shape_indices`。** `PiecewiseBackend`（片段后端）在第 6 章里由 `PiecewiseCompileInterpreter` 为每个可编译片段构造，它同时记下该片段输入中所有 SymInt 实参的位置，即 `sym_shape_indices`（符号维下标表，`vllm/compilation/backends.py:746-748`）。它的作用是“主要处理静态形状的编译与按运行时形状分派”（`vllm/compilation/piecewise_backend.py:86`，详见第 6 章）。

**`compile_sizes` 与 `compile_ranges_endpoints`。** 它们是 `CompilationConfig` 的两个 shape 字段：`compile_sizes`（精确编译尺寸表）除整数外支持字面量 `"cudagraph_capture_sizes"`；`compile_ranges_endpoints`（区间端点表）被折成区间列表。字段的定义在 `vllm/config/compilation.py:575` 和 `:580`，语义详见[第 4 章](04-配置体系与优化级别.md)。

**`compile_fx`。** 它是 torch 上游 Inductor 的主入口 `torch._inductor.compile_fx.compile_fx`。AOTAutograd 求梯度之前的图、post-grad 的自定义 pass、Triton 代码生成和 FxGraphCache 落盘，都发生在它内部。

**monkey-patch。** 它是在运行时临时替换另一个库的内部函数的技术。本章使用 `unittest.mock.patch` 的上下文管理器，精确地包住 Inductor 的内部函数，退出时自动还原。

**`max_autotune` 与 `coordinate_descent_tuning`。** 它们是 Inductor 的两个编译期搜索开关：`max_autotune`（最大自动调优）和 `coordinate_descent_tuning`（坐标下降调优），对候选的 Triton kernel 配置做穷举搜索和迭代搜索，用编译时间换取 kernel 性能。

## 两种 shape 策略并存

第 4 章的两张 shape 表在这里各有位置。`compile_sizes` 里的每个整数 n 折成一个单点的区间，得到全静态产物：每个自由的 SymInt 都被替换成常量 n，整张图没有任何符号维度。`compile_ranges_endpoints` 折出的每个区间得到一份符号产物：一份产物覆盖 `[start, end]` 内的所有取值。两类条目最后存进同一个字典，运行时先查精确的尺寸，查不到再由区间覆盖。

“互斥”一词在本章有两个不同的所指。`PiecewiseBackend` 类有一对互斥的模式：编译模式（有图、没有产物）和预编译模式（没有图、有产物），分别服务冷启动和温启动（`piecewise_backend.py:108-116` 的 docstring）。两套 shape 策略则不是互斥的，它们并存互补。真正互斥的是，每个运行时的形状只对应一份产物，这是查表的前提。

命题 P7（shape 是推理编译的核心矛盾：形状每步变化，而编译的最优条件是形状静态；vLLM 不消除这个矛盾，而是把它收缩到一个维度、划分成少数静态点和区间，并给每个区间不同的优化投入）在这里的处理方式是按需要编多份产物。全静态产物的价值不只是省掉几个运行时的判断。N 写死之后，循环的边界、掩码和展开系数都在编译期折叠；更重要的是，`max_autotune` 的搜索目标从“对所有可能的形状都还可以”变成“对这一个形状最优”，穷举一次，以后一直受益。这对应命题 P1（compile once, run forever：一切编译成本移出请求路径，编译成果靠缓存复用）。全静态产物本来就是为 cudagraph 的捕获尺寸准备的：捕获桶（`cudagraph_capture_sizes`）是一小把固定的值，正是静态产物适合服务的对象，[第 12 章](12-CUDA-Graph与运行时分派.md)的整图捕获就建立在这批产物上。区间产物则覆盖其余的尺寸：不可能为无穷多的形状各编一份，于是编一份对这个区间内所有形状都正确、性能也不差的符号产物。

第 1 章的因果链在这里继续成立：decode 受 CPU 和 kernel 启动的限制，所以必须消除 Python 开销；消除开销要靠编译，编译的代价是启动时间，所以全部编译提前并缓存。两种策略把编译量从“随形状的数量无限增长”压到“每个片段乘以（几个点加几个区间）”，启动时间才能被[第 13 章](13-编译缓存与AOT.md)的缓存体系摊薄。`PiecewiseBackend.__init__` 把所有的 range 一次编完，是不变量 b（启动期编完一切）在片段这一层的执行；服务期的 `__call__` 只剩查表和调用。

本章后半部分的主角 `InductorAdaptor`（Inductor 适配器）是一组对 torch 内部函数的 monkey-patch。每一条补丁都对应上游的一个隐含假设与 vLLM 的一种用法之间的冲突，缺少任何一条都会出错。这是命题 P4（最小侵入上游：把对 torch 和 Inductor 上游的侵入分级记录；配置钩子可以直接使用，私有 API 的补丁必须带有版本条件和移除条件，能推回上游的就换成官方入口）在实现上的代价：不改 torch 的一行代码，就要在运行时把它的内部行为调整到恰好可用，并随着 torch 版本的变化持续维护。`InductorStandaloneAdaptor`（standalone 适配器）走的是另一条路：把“在 dynamo 之外使用 Inductor”这个需求推回上游，换来 torch≥2.8 的 `standalone_compile` 这个官方入口，同样的编译不再需要这一组补丁。命题 P6（平台与后端可插拔：可替换的部分收敛为少数几个显式的接口，主流水线不关心底下是哪一个实现）体现在更外的一层：两个适配器都实现同一个 `CompilerInterface`（编译器接口），与 `EagerAdaptor`（eager 适配器）和平台自定义的后端处于同等的位置，`backend` 字段一换，本章的整套机制可以整体替换。

## `range_entries` 字典：两张表折成同一个字典

这一步的输入是定稿的 `compilation_config`，也就是 `compile_sizes` 和 `compile_ranges_endpoints` 两张表。`PiecewiseBackend.__init__` 把两张表折进同一个字典。输出是 `range_entries: dict[Range, RangeEntry]`：键是 `Range`（尺寸区间，双闭区间，`vllm/config/utils.py:387`），值是 `RangeEntry`（区间条目，`piecewise_backend.py:80`），它带有 `compile_range`、`compiled`、`runnable` 三个字段。

两张表记录的是两件不同的事。`compile_sizes` 记录哪些尺寸值得单独编一份全静态产物，`compile_ranges_endpoints` 记录其余的尺寸怎样分区。折算的规则有三条。

第一，区间一侧由端点表折成首尾相接的双闭区间：首段从 1 开始，此后每段从前一段的端点加一开始，即 `[1,e0]`、`[e0+1,e1]`、……、`[e_{last-1}+1,e_last]`（`get_compile_ranges`，`vllm/config/compilation.py:1565`）。端点表由 `VllmConfig._set_compile_ranges`（`vllm/config/vllm.py:1945-2053`）按调度上限计算生成，其中包含 `max_num_batched_tokens`，所以折出的区间没有缝隙地覆盖从 1 到调度上限的每一个整数，一个也不漏。

第二，尺寸一侧的每个整数 n 折成单点区间 `Range(n, n)`（`piecewise_backend.py:165-184`）。字符串字面量 `"cudagraph_capture_sizes"` 在这里被明确拒绝（`:167-172`）：它应当在配置解析期就展开成捕获桶的整数（`post_init_cudagraph_sizes`，`vllm/config/compilation.py:1106-1131`），编译期还能见到字符串，说明配置的流程出了问题，所以直接报错。`None` 被归一成空表，保证拿到的一定是 list。用户没有配置时，`compile_sizes` 默认为空，只有区间产物；要为捕获桶各编一份静态产物，必须显式写出这个字面量。

第三，有两个特例。encoder 编译时，最后一个区间的 end 被拉到 `2**31-1`，因为帧数不受 `max_num_batched_tokens` 的约束（`piecewise_backend.py:137-149`）。构造参数 `graph` 和 `compiled_runnables` 必须恰好提供一个（断言，`:108-120`），对应前面说的两个互斥模式。

这些规则的目的可以用一句话说明：运行时查表的前提是表覆盖所有可能的取值，折算规则就是这种覆盖性在编译期的保证。

```text
同一个片段的两类条目(示意图,设 max_num_batched_tokens = 8192)
配置: compile_sizes = [1, 2, 4, 8]   compile_ranges_endpoints = [8, 512, 8192]

  compile_sizes 逐个折成单点 Range        get_compile_ranges 折成区间
  ───────────────────────────────        ───────────────────────────────
  Range(1,1)  全静态 n=1                 Range(1,8)     符号 1<=s0<=8
  Range(2,2)  全静态 n=2                 Range(9,512)   符号 9<=s0<=512
  Range(4,4)  全静态 n=4                 Range(513,8192) 符号 513<=s0<=8192
  Range(8,8)  全静态 n=8
        │  两类条目合并进同一个 range_entries 字典  │
        ▼
  查表顺序: 先精确 → 再包含(线性扫区间表)
  命中点产物 → 全静态 artifact(开 max_autotune)
  命中区间   → 符号 artifact(默认启发式配置)
  都未命中   → AssertionError 属启动期漏编
```

## `compile_all_ranges`：构造时编完所有 range

这一步的输入是片段的 FX 图（来自 interpreter 的构造调用）和 `range_entries`。`compile_all_ranges`（`piecewise_backend.py:245-277`）逐个条目编译。输出是每个条目一个 runnable，服务期只被 `__call__` 查表调用。

关键的分岔在每个条目的示例输入怎样构造（`:259-264`）。单尺寸的条目走 `create_concrete_args`（`piecewise_backend.py:37-76`）：遍历片段的 placeholder，把每个自由的 SymInt 替换成常量 size。`concretize` 对 SymInt 的符号表达式做代入，表达式里所有的自由符号都绑到 size；张量则用 `as_strided` 逐个字段原样重建。区间的条目走 `get_fake_args_from_graph`（`piecewise_backend.py:26`），直接取 placeholder 的 meta 里的 `example_value`，符号维保持为 SymInt。两种输入随后汇入同一次调用（`:266-275`）：`compiler_manager.compile(self.graph, args_list, self.vllm_backend.inductor_config, …, compile_range=…)`。编译的始终是同一张片段图，变化的只是输入被具体化的程度。

```python
# vllm/compilation/piecewise_backend.py:61-75 (v0.27.1)
            val = node.meta["example_value"]
            if isinstance(val, torch.SymInt):
                args.append(concretize(val))          # 符号 → 常量 size
            elif isinstance(val, torch.Tensor):
                new_shape = tuple(concretize(d) for d in val.shape)
                new_strides = tuple(concretize(s) for s in val.stride())
                new_storage_offset = concretize(val.storage_offset())
                needed_size = compute_required_storage_length(
                    new_shape, new_strides, new_storage_offset
                )
                t = torch.empty(needed_size, dtype=val.dtype, device=val.device)
                t = t.as_strided(new_shape, new_strides, new_storage_offset)
                args.append(t)
```

必须用 `as_strided`，而不能简单地 `empty(new_shape)`，原因如下。切片后的激活、转置的视图这类非连续的输入，它们的 stride 和 storage_offset 也是编译器需要知道的形状信息。如果不逐个字段保持一致，Inductor 推导出的访存布局就与真实运行时不一致，静态优化的前提被破坏。这是命题 P5（显式优于隐式：影响行为的决定要么写成代码里可以读到的事实，要么写成会报错的断言）的一个例子：输入在内存里怎样存放也被显式地重现出来，而不是让编译器推测。

## `set_inductor_config`：只对单尺寸 range 开启调优

这一步的输入是 `compile_range` 和当前的 config 字段。`set_inductor_config`（`compiler_interface.py:753-760`）只对单尺寸的 range 打开两个搜索开关。输出是 `current_config` 里的 `max_autotune` 和 `coordinate_descent_tuning`，传给 `compile_fx` 的 `config_patches` 参数。

这个函数的逻辑可以用一句话说完：当 `compile_range` 是单尺寸的区间时，把 `max_autotune` 和 `coordinate_descent_tuning` 两个键写进 `current_config`；区间条目不做任何改动，保持启发式的默认配置。两个开关各有环境变量可以设置（`vllm/envs.py:1899-1906`），但默认全开，所以是否调优的真正决定因素是 range 的形状，而不是环境变量。

区间产物不值得调优。同一份 kernel 要服务 `[9, 512]` 内的每一个取值，编译期面对的不是一个单一的形状，穷举出的最优配置对区间内的其他形状可能更差，只能采用启发式的默认配置。静态产物正相反：N 写死之后，搜索空间又小又确定，一次穷举可以一直复用。同一个片段里的 `rms_norm` 在两种产物中的样子如下（示意图，不是真实的 dump）：

```text
同一个 rms_norm kernel 在两种产物中的签名(示意图,非真实 dump)
全静态产物(Range(8,8),max_autotune 已开)
  def rms_norm_kernel(x_ptr, w_ptr, out_ptr,
                      N: tl.constexpr = 8,         # N 写死,编译期折叠
                      BLOCK: tl.constexpr = 8):    # 调优器为 N=8 实测选出
      # 循环边界是常量,掩码可以整体省略,没有运行时分支
符号区间产物(Range(9,512))
  def rms_norm_kernel(x_ptr, w_ptr, out_ptr,
                      n,                           # num_tokens,运行时标量
                      BLOCK: tl.constexpr = 128):  # 启发式默认,需要掩码
      # 每次调用按 n 现算边界与掩码
```

设某个片段只含 `rms_norm` 和 MLP，`compile_sizes=[1,2,4,8]` 会为它编出 4 个全静态产物（每个的 BLOCK 配置都可能不同），再加上各个区间的产物。decode 的批经过第 12 章的桶填充落到 1、2、4、8 之一时，用到的正是调优过的那几份产物。

## `CompilerManager`：缓存、去重与编译上下文

这一步的输入有五项：graph、args_list、inductor_config（从用户配置 deepcopy 而来、已经在第 8 章步骤②注入 `pre_grad` 和 `post_grad` 两个钩子的那份 config）、compile_range 和 graph_index。`CompilerManager`（编译管理器）的 `compile`（`backends.py:263-399`）先查磁盘上的缓存，未命中时在 `compile_context` 里调用适配器。输出是 runnable 和 handle，写入以 (compile_range, graph_index, compiler) 为键的缓存表，最后写到 `vllm_compile_cache.py`（详见[第 13 章](13-编译缓存与AOT.md)）。

`compile_context`（`backends.py:149-161`）做两件事。`pass_context(compile_range)`（`vllm/compilation/passes/inductor_pass.py:44`）把当前的 range 放进模块级的 PassContext。`use_inductor_graph_partition` 开启时，再叠一层 `inductor_partition_rule_context`。于是同一个片段在不同的 range 下可以走到不同的 pass 集合和不同的缓存 key。range 与 pass 的联系在这里建立，展开见[第 10 章](10-Pass流水线与算子融合.md)。

另一个编译期的优化是内存里的去重。`CompilerManager` 替换 `autograd_cache_key`（`backends.py:328-362`）以取得 cache key；如果这个 key 已经在 `loaded_artifacts` 里，就抛出 `StopCompiling` 提前退出，直接复用内存里已有的产物。同构的片段（名字不同、结构相同；`autograd_cache_normalize_inputs=True` 把它们归一）因此省掉了整段磁盘 IO。这是第 6 章“3 类唯一子图”的结论得到实现的地方之一。

## `make_compiler`：选择适配器

`make_compiler`（`backends.py:96`）按 `backend` 字段分派。取值 `"inductor"`，并且 `VLLM_USE_STANDALONE_COMPILE` 打开（默认 1，`vllm/envs.py:168`），并且本版 torch 存在 `standalone_compile` 符号时，选 `InductorStandaloneAdaptor`；否则选 `InductorAdaptor`（docstring 自述 “version 2.5, 2.6, 2.7”）。取值 `"eager"` 时选 `EagerAdaptor`。其余的值经 `resolve_obj_by_qualname` 解析成平台自定义的后端（`:114-121`）。命题 P6 的可替换性在这里实现。

## `InductorAdaptor`：七个必须存在的补丁

这一步的输入是 graph（片段的 FX 图）、example_inputs（静态的或带符号的）和 current_config。`InductorAdaptor.compile`（`vllm/compilation/compiler_interface.py:482-658`）用一组 patch 包住一次 `compile_fx` 调用。输出是编译产物和 handle `(hash_str, file_path)`，交给 `CompilerManager` 的缓存表。

对接的主要代码只有一行：`compile_fx(graph, example_inputs, inner_compile=hijacked_compile_fx_inner, config_patches=current_config)`（`:637-642`）。current_config 就是第 8 章注入两个钩子之后的 inductor_config，vLLM 的 pass 通过 `config_patches` 进入 Inductor，post_grad 钩子在 post-grad 阶段被调用（详见第 10 章）。补丁逐条列出如下：

| # | 补丁 | 锚点 | 为什么必须有 |
|---|---|---|---|
| 1 | `AlwaysHitShapeEnv`（永真 shape 环境）替换 `FxGraphCache._get_shape_env` 与 `AOTAutogradCache._get_shape_env` | `:558-587` | 正常的 torch.compile 每次编译都在 dynamo 字节码编译的上下文内进行，shape env 由这个上下文提供。vLLM 的 dynamo 只运行一次，Inductor 却按 shape 编多次；编译搬到上下文之外后没有 shape env 可用，按 guard 的缓存查找必然不命中。永真的 env 让 `evaluate_guards_expression` 恒为 True、`produce_guards_expression` 恒返回空串、`var_to_hint_override` 为空表（`:142-156`），查找恒命中。docstring 写明这些方法是 “obtained by trial-and-error” |
| 2 | `_check_can_cache` 置为 no-op | `:549-556` | Inductor 拒绝缓存两类图：在 dynamo 上下文之外编译的图，以及含 high-order op 的图。vLLM 的图正是这两类，却都需要缓存 |
| 3 | `hijack_compiled_fx_graph_hash` 与 `hijacked_compile_fx_inner` | `:517-547` | torch 没有暴露只计算缓存 key 的公共 API。前者包住 key 的计算并取出返回值；后者作为 `inner_compile` 进入编译流水线，从产物里取出 `_fx_graph_cache_key` 和 `co_filename`（不在 base_cache_dir 下时到 closure 里查找，`:524-539`）。取出的 hash 就是 handle，温启动时 `load`（`:660-727`）凭它直接调用 `FxGraphCache._lookup_graph`（`:698-700`） |
| 4 | `copy.deepcopy(graph)` | `:507` | `compile_fx` 会原地修改图（pytorch#138980）。同一张片段图要按多个 range 编多次，不深拷贝的话，第二遍编译的是已经被改过的图 |
| 5 | 清空 `torch._guards._TLS.tracing_context` | `:628-635` | interpreter 运行在 dynamo 的 tracing context 之下，其中的 FakeTensorMode 与片段的 fake 张量来自不同的 mode。`compile_fx` 的 `detect_fake_mode` 断言全部 mode 一致，否则直接报错（与 pytorch#176562 同类）。清空之后让 `compile_fx` 自己建立 |
| 6 | 关闭 autograd cache 与远程缓存 | `:606-618` | 这些缓存开着的时候，被 patch 的函数根本不会被调用，hash 拿不到。缓存开着而 hash 为 None 时会直接 RuntimeError，并建议删除 `~/.cache/vllm/torch_compile_cache`（`:645-654`）。源码注释写明 standalone 适配器已经修好了这个问题 |
| 7 | `metrics_context` | `:598`，定义在 `:729-750` | torch 的公共 API 本不应依赖手工设置的内部 metrics 上下文，但 vLLM 依赖的非公共 API 依赖它，所以代为设置 |

另有一项编译期之外的安排：`initialize_cache`（`:463-480`）把 `TORCHINDUCTOR_CACHE_DIR` 和 `TRITON_CACHE_DIR` 重定向到 `base_cache_dir` 下的两个子目录。整个编译缓存因此是自包含的，拷贝目录就带走了缓存（详见第 13 章）。

```mermaid
flowchart LR
    classDef vllm fill:#DBEAFE,stroke:#3B82F6,color:#1E3A8A
    classDef torch fill:#FEF3C7,stroke:#F59E0B,color:#78350F
    classDef artifact fill:#D1FAE5,stroke:#10B981,color:#064E3B
    classDef danger fill:#FEE2E2,stroke:#EF4444,color:#7F1D1D

    ALL([compile_all_ranges<br/>每个片段、每个 range 一次]):::vllm ==> CM[CompilerManager.compile<br/>compile_context 设置 PassContext]:::vllm
    CM ==> IA[InductorAdaptor.compile<br/>deepcopy 防止 Inductor 原地改图]:::vllm
    IA ==> FX[compile_fx 主入口<br/>config_patches 携带 vLLM 两个钩子]:::torch
    FX --> TC[先清 tracing_context<br/>防止 FakeTensorMode 断言报错]:::danger
    FX --> AOT[AOTAutograd 求梯度之前的图]:::torch
    AOT --> AC[enable_autograd_cache 关闭<br/>否则被 patch 的函数不会被调用]:::danger
    AOT --> INN[compile_fx_inner<br/>post_grad 钩子在此触发]:::torch
    INN --> HN[inner_compile 已被替换<br/>取出缓存 key 与产物路径作为 handle]:::danger
    FX --> HG[compiled_fx_graph_hash<br/>计算 Inductor 缓存 key]:::torch
    HG --> HJ[hash 被 hijack 取走]:::danger
    INN --> CC[(FxGraphCache 落盘)]:::artifact
    CC --> C1[_check_can_cache 置 no-op<br/>允许缓存]:::danger
    CC --> C2[_get_shape_env 换成永真 env<br/>查找恒命中]:::danger
    CC --> ART[编译产物]:::artifact
    ART -.-> SRV([serve 期查表调用]):::vllm
```

`InductorAdaptor.compile` 的对接骨架如下面的伪代码所示（`compiler_interface.py:606-642`）：

```text
with ExitStack() as stack:                    # 一组 patch 各自入栈,退出时自动还原
    stack.enter_context(patch(fx_graph_remote_cache=False))   # 远程缓存关闭
    stack.enter_context(patch(enable_autograd_cache=False))   # autograd 缓存关闭
    # ...清 tracing_context 与其余 patch(对应表中 #5-#7)...
    compiled_graph = compile_fx(graph, example_inputs,
                                inner_compile=hijacked_compile_fx_inner,
                                config_patches=current_config)  # 对接的主要代码
```

## `InductorStandaloneAdaptor`：官方入口与补丁的减少

这一步的输入与 `InductorAdaptor` 相同。`InductorStandaloneAdaptor.compile`（`compiler_interface.py:251-446`）调用 `standalone_compile(graph, example_inputs, dynamic_shapes=…, options={"config_patches": current_config})`（`:375-414`）。输出是编译产物和 handle `(key, path)`，产物保存到 `cache_dir/key`。

torch≥2.8 可以使用，`VLLM_USE_STANDALONE_COMPILE` 默认开启，所以这是现在的默认路径。`standalone_compile` 本来就是为“脱离 dynamo 使用 Inductor”设计的官方入口：同样的编译不再需要前面那组补丁，缓存 key 由它自己计算，序列化由它自己管理，加载时用 `CompiledArtifact.load` 按路径直接读取。shape 策略映射成 `dynamic_shapes` 参数（`:296-299`）：单尺寸的 range 用 `"from_example_inputs"`（把 example inputs 当作静态形状），区间用 `"from_graph"`（从图里的 SymInt 推出符号形状）。

这个官方入口之内还剩下两处针对性的补丁。第一处，torch<2.12 且 `VLLM_ENABLE_PREGRAD_PASSES=0` 时，把 `_recursive_pre_grad_passes` 换成恒等函数（`:330-341`）。Inductor 的 pre-grad pass 对 vLLM 没有作用，却即使缓存命中也要消耗 O(1s) 的时间；torch 2.12 已经修复（pytorch#174502）。第二处，`from_example_inputs` 会新建一个 FakeTensorMode，与 `create_concrete_args` 造出的输入的 mode 不一致，触发断言；补丁让它复用输入自带的 mode（`:343-373`，pytorch#176562）。此外，torch<2.10 时对 `CompiledArtifact.save` 做原子写的回填（`:210-248`，pytorch#162432），防止并发编译时写坏缓存文件。官方入口也不是一次建成的：补丁的数量从七条减少到两三条，并且随着 torch 版本的更新还在减少。

## 运行时：只有查表

运行时的输入是服务期每一步片段的实参，符号维的位置上是一个具体的整数。`__call__`（`piecewise_backend.py:358-380`）取出 `runtime_shape = args[sym_shape_indices[0]]`，交给 `_find_range_for_shape`（`:343-356`）。输出是对 `range_entry.runnable(*args)` 的直接调用。

`_find_range_for_shape` 先查精确的尺寸：`runtime_shape in compile_sizes` 成立时取单点的条目。否则线性扫描 `compile_ranges`，找包含它的区间。都没有找到时返回 None，`__call__` 的断言随即报错。报错的信息直说 “out of considered ranges”，意思是启动期漏编了某个 range，或者配置漏了，而不是运行时应当去编译。输入全部是静态的片段（`sym_shape_indices` 为空）则要求恰好有一个已编译的条目。

每条路径上的第二条断言把不变量 b 变成运行时的约束：所有的 range 应当在 `__init__` 里编完。更外一层，warmup 结束之后才激活的 JIT monitor（`vllm/utils/jit_monitor.py:129`）会把服务期的任何 kernel 编译变成告警或 RuntimeError，这是对不变量 d 的检查。

```mermaid
stateDiagram-v2
    direction LR
    [*] --> 分派 : serve 期片段被调用
    分派 --> 读形状 : 存在符号维
    分派 --> 静态输入 : sym_shape_indices 为空
    读形状 --> 查精确表
    查精确表 --> 点产物 : 等于某个 compile_size
    查精确表 --> 查区间表 : 精确未命中
    查区间表 --> 区间产物 : 某区间包含该形状
    查区间表 --> 断言报错 : 无区间包含,属于漏编
    静态输入 --> 唯一产物 : 断言恰有一个已编条目
    点产物 --> 调用
    区间产物 --> 调用
    唯一产物 --> 调用
    调用 --> [*] : runnable 直接执行,零编译,零捕获
    断言报错 --> [*]
```

剩下三个与运行时和启动期有关的部件。

`EagerAdaptor`（`compiler_interface.py:796-810`）返回原图，handle 为 None，不做编译。它用来把“问题是否由编译引入”从排查范围里排除出去（调试详见[第 15 章](15-动手实践与调试.md)）。

`trigger_inductor_lazy_init`（`:768-793`）在 warmup 的末尾被调用（`vllm/v1/worker/gpu_worker.py:827-830`），紧接着才激活 JIT monitor。Inductor 有若干进程级的惰性初始化包含 CUDA 同步。如果 warmup 全程命中磁盘上的缓存、没有真正编译，这些初始化就不会被触发，推迟到服务期第一次缓存未命中时才出错。主动提前触发，是对“启动期编完一切”的补充。

`to_bytes`（`piecewise_backend.py:209-243`）和 `load_all_ranges`（`:319-341`）为温启动和 AOT 产物服务。前者在 `bundled_autograd_cache` 上下文里逐个条目地序列化。后者把缓存里的 `compiled_runnables` 按 `str(Range)` 为键包成 wrapper，一次装载完毕；温启动时的包装由 `get_compiled_graph_wrapper`（`:194-207`）完成，它按 `returns_tuple` 决定返回值是否解包。两者与 `compile_all_ranges` 完全对称，机制详见第 13 章。

## 小结

精确尺寸与区间两种策略并存，查表时精确优先，其余尺寸由区间覆盖。`__init__` 编完所有的 range，服务期只剩查表和调用。只有单尺寸的 range 才开启 `max_autotune` 和 `coordinate_descent_tuning`。`InductorAdaptor` 的七条补丁每一条都有存在的理由，都是对上游隐含假设的修正。`standalone_compile` 是 torch 提供的官方入口，使用它之后补丁减少到两三条。

本章的机制集中对应命题 P7（shape 是推理编译的核心矛盾）和 P4（最小侵入上游）。两种策略把这个矛盾拆成“少数尺寸点用全静态产物、其余尺寸用符号产物”的组合，编译量可以控制。适配器一层展示了对待上游的两种方式：不修改上游代码的做法，代价是维护一组精确的补丁；把这些需求推回上游之后，换来的是官方入口。本章只说明两个钩子键（`pre_grad_custom_pass` 与 `post_grad_custom_post_pass`）怎样经 `config_patches` 传入 Inductor；post_grad 钩子里面挂的 pass 由第 10 章讲。

## 参考资料

1. [vLLM design doc — torch.compile](https://docs.vllm.ai/en/latest/design/torch_compile/) — 与 0.27.1 源码一致（compile sizes 与 ranges 两种机制，以及查表的优先级规则）
2. [vLLM design doc — Optimization Levels](https://docs.vllm.ai/en/latest/design/optimization_levels/) — 与 0.27.1 源码一致（shape 字段的语义，详见第 4 章）
3. [vLLM design doc — CUDA Graphs](https://docs.vllm.ai/en/stable/design/cuda_graphs/) — 与 0.27.1 源码一致（捕获尺寸与静态产物的对应，详见第 12 章）
4. [vLLM blog — Introduction to torch.compile and How It Works with vLLM (2025-08-20)](https://vllm.ai/blog/2025-08-20-torch-compile) — 仅作背景叙述
5. [vLLM design doc — Debug vLLM Compile](https://docs.vllm.ai/en/latest/design/debug_vllm_compile/) — 仅作背景叙述（调参和排障的入口，详见第 15 章）
6. [RFC issue #6378 — A Graph Optimization System in vLLM using torch.compile](https://github.com/vllm-project/vllm/issues/6378) — 仅作背景叙述
7. [PyTorch blog — PyTorch + vLLM](https://pytorch.org/blog/pytorch-vllm-%E2%99%A5%EF%B8%8F/) — 仅作背景叙述（与上游协作的背景）
8. [vLLM v0.8.1 设计文档 — torch_compile（历史版）](https://docs.vllm.ai/en/v0.8.1/design/v1/torch_compile.html) — 仅作背景叙述，用于对比演进过程（补丁的早期形态）

## 源码锚点索引

| 锚点 | 内容 |
|---|---|
| `vllm/compilation/piecewise_backend.py:26`（`get_fake_args_from_graph`） | 区间条目的输入：直接取 placeholder 的 `example_value` |
| `vllm/compilation/piecewise_backend.py:37-76`（`create_concrete_args`） | 单尺寸条目的输入：SymInt 全部替换为 size；`as_strided` 原样重建 fake 张量 |
| `vllm/compilation/piecewise_backend.py:80`（`RangeEntry`） | 区间条目：`compile_range`、`compiled`、`runnable` |
| `vllm/compilation/piecewise_backend.py:86`（`PiecewiseBackend`） | 片段后端；两个互斥模式的断言 `:108-120` |
| `vllm/compilation/piecewise_backend.py:137-149` | 取 `compile_ranges`；encoder 把最后一个区间拉到 `2**31-1` |
| `vllm/compilation/piecewise_backend.py:165-184` | `compile_sizes` 折成 Range；拒绝字符串 `:167-172` |
| `vllm/compilation/piecewise_backend.py:194-207`（`get_compiled_graph_wrapper`） | 温启动时的包装：按 `returns_tuple` 解包 |
| `vllm/compilation/piecewise_backend.py:209-243`（`to_bytes`） | 逐条目序列化（`bundled_autograd_cache` 上下文） |
| `vllm/compilation/piecewise_backend.py:245-277`（`compile_all_ranges`） | 一次编完所有 range；分岔 `:259-264`；调用 `:266-275` |
| `vllm/compilation/piecewise_backend.py:319-341`（`load_all_ranges`） | 温启动时与 `compile_all_ranges` 对称的路径 |
| `vllm/compilation/piecewise_backend.py:343-356`（`_find_range_for_shape`） | 先查精确，再查包含 |
| `vllm/compilation/piecewise_backend.py:358-380`（`__call__`） | `runtime_shape` 取自 `sym_shape_indices[0]`；两处断言 |
| `vllm/compilation/compiler_interface.py:117-156`（`AlwaysHitShapeEnv`） | 永真 shape env；docstring 说明 dynamo 一次、Inductor 多次之间的冲突 |
| `vllm/compilation/compiler_interface.py:210-248` | torch<2.10 时 `CompiledArtifact.save` 的原子写回填（pytorch#162432） |
| `vllm/compilation/compiler_interface.py:251-446`（`InductorStandaloneAdaptor`） | 官方入口：`dynamic_shapes` 分岔 `:296-299`；pre-grad 补丁 `:330-341`；FakeTensorMode 补丁 `:343-373`；调用与 save `:375-414` |
| `vllm/compilation/compiler_interface.py:463-480`（`InductorAdaptor.initialize_cache`） | 把 `TORCHINDUCTOR_CACHE_DIR` 和 `TRITON_CACHE_DIR` 重定向到 `base_cache_dir` |
| `vllm/compilation/compiler_interface.py:482-658`（`InductorAdaptor.compile`） | 补丁与 `compile_fx` 的对接（`:637-642`）；hash 缺失时的报错 `:645-654` |
| `vllm/compilation/compiler_interface.py:660-727`（`InductorAdaptor.load`） | 凭 hash 直接查 `FxGraphCache`；把接收 list 的函数转成 `f(*args)` |
| `vllm/compilation/compiler_interface.py:753-760`（`set_inductor_config`） | 只对单尺寸 range 开启 `max_autotune` 和 `coordinate_descent_tuning` |
| `vllm/compilation/compiler_interface.py:768-793`（`trigger_inductor_lazy_init`） | warmup 时提前触发 Inductor 的惰性初始化 |
| `vllm/compilation/compiler_interface.py:796-810`（`EagerAdaptor`） | 返回原图，不编译，用于隔离调试 |
| `vllm/compilation/backends.py:96`（`make_compiler`） | 适配器的选择：standalone 优先，backend 可替换 |
| `vllm/compilation/backends.py:149-161`（`compile_context`） | `pass_context(compile_range)` 加可选的分区规则上下文 |
| `vllm/compilation/backends.py:328-362` | 替换 `autograd_cache_key` 取得 cache key；命中 `loaded_artifacts` 时抛出 `StopCompiling`，在内存里去重 |
| `vllm/compilation/backends.py:263-399`（`CompilerManager.compile`） | 查磁盘缓存 → `compile_context` → 去重 → 写缓存 |
| `vllm/compilation/passes/inductor_pass.py:44`（`pass_context`） | PassContext 装入 `compile_range`（range 与 pass 的联系） |
| `vllm/config/compilation.py:575`、`:580` | `compile_sizes` 和 `compile_ranges_endpoints` 字段 |
| `vllm/config/compilation.py:1106-1131`（`post_init_cudagraph_sizes`） | 展开字面量；把 None 归一为空表 |
| `vllm/config/compilation.py:1565`（`get_compile_ranges`） | 把端点折成区间：`[1,e0]`、`[e0+1,e1]`、…、`[e_{last-1}+1,e_last]`；端点表由 `VllmConfig._set_compile_ranges` 生成，其中包含 max |
| `vllm/config/vllm.py:1945-2053`（`_set_compile_ranges`） | 计算 `compile_ranges_endpoints`：首端点即 `max_num_batched_tokens`（`:1953-1955`） |
| `vllm/config/utils.py:387`（`Range`） | 双闭区间；`is_single_size` `:396`；`__contains__` `:399` |
| `vllm/envs.py:168`、`:1899-1906` | `VLLM_USE_STANDALONE_COMPILE` 与两个 autotune 环境变量的默认值 |
| `vllm/v1/worker/gpu_worker.py:827-830` | warmup 末尾触发 lazy_init，随后激活 JIT monitor |
| `vllm/utils/jit_monitor.py:129` | serve 期的 kernel 编译变成告警或 RuntimeError |

