# 第 6 章 Piecewise 切分：为什么 attention 是图的边界

第 5 章结束时，流水线手里有了一张图：dynamo 只 trace 一次，丢掉全部 guard，把整个模型捕获成一张 FX 图。一个自然的想法是，把这张图整个交给 Inductor 就可以了。但 vLLM 的默认做法相反：它在每一层 decoder 的 attention 处把图切开，一个几十层的模型因此散成上百个片段。每切一刀，就多出一批子图的输入和输出要管理，多一份编译产物要缓存，看起来全是成本。

本章回答三个问题：为什么在 attention 处切分；在哪里切、按什么规则切；切出来的片段怎样在不改动整张图结构的前提下，被逐个替换成编译产物。本章在整条编译管线里处在 dynamo 一次捕获之后、全量预编译之前。输入是一张整图 FX，唯一的符号维是 num_tokens。输出是一个带 `submod_0..N` 子模块的 GraphModule，以及一份标明哪些子模块要编译的清单。

```text
torch.compile(model)
│
├─ dynamo 一次捕获 ──▶ 整图 FX(唯一符号维 num_tokens)
│
├─ 切分 split_graph ◄== 本章
│    ├─ should_split:按算子名单做字符串匹配
│    ├─ 线性扫描编号:名单里的算子独占一个分区
│    ├─ getitem 跟随输入所在分区 / 只含空分配的分区并入前一个分区
│    └─ torch split_module 按分区号表切开整图
│         └──▶ submod_0..N(可编译 piece + splitting piece)
│
├─ 全量预编译(片段 × range):AOT → pass → Inductor
├─ 生成外壳
└─ serve 期:查 range 执行
```

## 在 attention 处切分的三个原因

vLLM 在每处 attention 的前后把计算图切开，原因有三个。

第一，推理引擎里的 attention 由 FlashAttention、FlashInfer 等项目的手写 kernel 实现，Inductor 既不能把它分解，也不能替它生成代码。这些 kernel 对 KV cache 的布局、变长序列的组织、tensor core 的占用各有一套专门的设计。Inductor 的代码生成面向由逐元素算子、规约算子和线性代数组合出来的规则图。对 attention 这类算子，如果强行把它留在编译区里，Inductor 只能把它当作一个原子节点，还要为它引入的变长语义扰乱整个 shape 系统。把 attention 连同它周围的动态信息挡在编译区之外，让它以源码的方式执行，是对编译器能力边界的承认。算子一侧怎样配合这条边界，见[第 7 章](07-自定义算子边界与vllm-ir.md)。

第二，attention 依赖的 `attn_metadata`（注意力元数据）每一步都在变，而且它不是模型 forward 的参数。CUDA Graph 捕获的本质是把一段 GPU 工作录下来，之后原样重放。`attn_metadata` 里的 `query_start_loc`、`seq_lens` 这些变长信息如果和整张图一起被捕获，重放时读到的就是录制那一刻的旧值。这些信息是这样传给 attention 的：每步 forward 之前，`set_forward_context` 上下文管理器把 ForwardContext（前向上下文）写进模块级全局状态（`vllm/forward_context.py`）；attention 的实现在运行时通过 `get_forward_context()` 读取。切分之后，attention 段留在捕获之外，以源码执行，两侧的可编译片段各自成为一个干净的捕获单元。编译的基本单位和捕获的基本单位落在同一个位置。

第三，一个几十层模型的整图有数千个节点，任何配置变化都会让整份编译缓存失效，编译时间也随时可能膨胀到分钟级。切开之后，同构层的同构片段是相同的子图，共享同一份 Inductor 编译缓存。Llama 全模型切完之后，实际上只有 3 类唯一的子图，见下文的手推示例。编译时间和缓存体积从“随层数线性增长”变成“按片段的种类数计”。

## 切分同时是编译的边界和缓存的边界

命题 P3 的说法是 custom op 既是墙也是桥，切分就是这条命题落实到计算图上的动作。attention 以不透明算子的形态留在 splitting piece（切分点片段）里。splitting piece 不进 Inductor，以源码内联执行，它内部的复杂性对编译器关闭。切分点之外的可编译区整段交给 Inductor，融合、调优和代码生成都在这一侧进行。同时，片段化让缓存键从“整图一份”细化到“子图一份”，同构的片段全部命中同一份产物。切分既是编译的边界，也是缓存的边界。

切分处在全篇因果链的中间环节。decode 是 CPU/launch bound，所以必须消除 Python 开销；消除 Python 开销要靠编译，编译的代价是启动时间；所以全部编译提前并缓存；也因此可以丢 guard、只做一次 trace、去掉泛函化。一次 trace 换来的整张图，经过切分拆成可以缓存、可以去重、可以与捕获对齐的单元。没有切分，[第 9 章](09-逐range编译与Inductor对接.md)的逐 range 编译和第 12 章的分段捕获都没有作用对象。

## 切分依赖的五个概念

- FX 图与节点的线性顺序。dynamo 捕获的产物是 `GraphModule`（FX 图模块），节点按拓扑序线性排列在 `graph.nodes` 里，每个 `call_function` 节点是一次算子调用，见[第 3 章](03-编译栈全景架构.md)和[第 5 章](05-Dynamo前端与一次捕获.md)。本章的切分本质上是对这条线性序列做一次扫描和编号。
- `splitting_ops`（切分算子表）。它是 `CompilationConfig` 的字段，是一组 `namespace::name` 格式的算子名字符串。默认值 None 展开为 13 个注意力算子加 2 个 KV cache 写入算子；`[]` 表示整图不切。归一规则见[第 4 章](04-配置体系与优化级别.md)。
- fake tensor（假张量）与 example_value（示例值）。fake tensor 只携带 shape、stride、dtype 元数据，不占真实数据。dynamo 给每个 FX 节点在 `node.meta["example_value"]` 里存好一个 fake tensor，它是编译期在各处传递的载体，见第 3 章。
- AOTAutograd 与子模块的边界。每个切出来的可编译片段都各自走一遍 AOTAutograd 与 Inductor，见第 9 章。片段之间传递的值必须是这条流水线能接受的形态：张量和 `SymInt` 可以，`torch.Size` 元组不行。
- PIECEWISE cudagraph（分段 CUDA Graph）。每个可编译片段单独捕获一张 CUDA Graph，attention 段以源码执行。模式的选择见第 4 章，捕获与重放的细节见[第 12 章](12-CUDA-Graph与运行时分派.md)。

## 切分的输入、输出与 Inductor 分区旁路

切分由 `split_graph`（`vllm/compilation/backends.py:553`）完成。它的输入是 `VllmBackend.__call__` 六步流水线第③步传来的整图 `graph`，这是一张 FX GraphModule，唯一的符号维是 num_tokens。`split_graph` 沿节点的线性顺序扫描，在 `should_split` 命中的位置切开。输出有两个。`split_gm` 是带 `submod_0..N` 子模块的 GraphModule。`piecewise_graphs` 是一个 `SplitItem` 清单。两者交给 `PiecewiseCompileInterpreter`（逐片段编译解释器）做后续的替换。

`SplitItem`（切分条目，`vllm/compilation/backends.py:406`）是一个 dataclass，只有四个字段：`submod_name`、`graph_id`、`is_splitting_graph` 和 `graph`。`is_splitting_graph` 为 True 的条目是 attention 所在的 splitting piece，不进 Inductor。其余条目是等待编译的可编译片段（piece），在实现上挂在 `split_gm` 的 submodule 属性上。

另有一条旁路。配置 `use_inductor_graph_partition=True` 时，切分表被置空，FX 一级的预切分被跳过，分区改由 Inductor 的 scheduler 在代码生成期完成：`inductor_partition_rule_context`（`vllm/compilation/partition_rules.py:41`）把同一份切分名单注册进 `torch._inductor.config.custom_should_partition_ops`。这是同一份名单的两种用法，也是命题 P6（平台与后端可插拔）的一个例子，两个入口见章末索引。本章以下讲默认的 FX 级切分。

下图是含两层 decoder 的整图被切分之后的结果。

```mermaid
flowchart LR
    classDef torch fill:#FEF3C7,stroke:#F59E0B,color:#78350F
    classDef vllm fill:#DBEAFE,stroke:#3B82F6,color:#1E3A8A
    classDef artifact fill:#D1FAE5,stroke:#10B981,color:#064E3B

    BEFORE([切分前的整图<br/>两层 decoder 同在一张 FX 图里,含 2 个 attention 节点]):::torch ==> SG[split_graph 线性扫描<br/>在 should_split 命中处切开]:::vllm
    SG ==> P0[submod_0 可编译片段<br/>rms qkv rope<br/>产物是逐 range 编译的 Inductor 产物]:::torch
    P0 ==> A1[submod_1 splitting piece<br/>attention 0 与 KV 写入<br/>产物是源码内联、eager 执行]:::vllm
    A1 ==> P2[submod_2 可编译片段<br/>o_proj add rms MLP add<br/>产物是 Inductor 产物]:::torch
    P2 ==> A3[submod_3 splitting piece<br/>attention 1]:::vllm
    A3 ==> P4[submod_4 可编译片段<br/>末层残差与输出<br/>产物是 Inductor 产物]:::torch
    P4 ==> OUT[split_gm 与 piecewise_graphs<br/>SplitItem 清单用 is_splitting_graph 标记]:::artifact
    OUT ==> NEXT[PiecewiseCompileInterpreter<br/>把可编译片段替换成编译产物]:::vllm
    NEXT -.-> SERVE([服务期查表,调用各个片段]):::vllm
```

## should_split：按算子全名匹配字符串名单

`should_split`（`vllm/compilation/partition_rules.py:14`）判断一个节点是否命中切分名单。它的输入有两个。一个是 FX 节点，来自 `split_graph` 的扫描循环。另一个是定稿的 splitting_ops 字符串表：它来自 `vllm/config/compilation.py:517` 的字段，并经过 `set_splitting_ops_for_v1`（`vllm/config/compilation.py:1133`）归一，见第 4 章。输出是一个布尔值，用来驱动 `split_graph` 的分区编号（`vllm/compilation/backends.py:578`）。

`should_split` 只认 `call_function` 节点，并且只对 torch 的两种算子对象做匹配：

```python
# vllm/compilation/partition_rules.py:21-38 (v0.27.1)
    if node.op != "call_function":
        return False
    target = node.target
    if isinstance(target, torch._ops.OpOverloadPacket):   # 如 aten::add
        return target._qualified_op_name in splitting_ops
    if isinstance(target, torch._ops.OpOverload):         # 如 aten::add.default
        packet_name = target.name()
        op_overload_name = f"{packet_name}.{target._overloadname}"
        return op_overload_name in splitting_ops or packet_name in splitting_ops
    return False
```

也就是说，配置里写的 `vllm::unified_attention_with_output` 这类字符串，匹配的是 FX 节点 target 的算子全名。如果 target 是没有选 overload 的 `OpOverloadPacket`，取它的 `_qualified_op_name`。如果 target 是已经选了 overload 的 `OpOverload`，取 `name()`，并且额外容忍带 `.overload` 后缀的写法。`call_method`、`get_attr` 等其他类型的节点一律不匹配。普通 Python 函数也不是 `OpOverload`，同样不匹配，例如 `operator.getitem`。最后这个细节马上会在下一步算法的第③步被用到。

## split_graph 的六步算法

`split_graph` 的输入是整图 `graph` 和切分表。它先解引用 size，再线性扫描并编号、合并异常的分区，最后调用 torch 的 `split_module` 真正切开。输出是 `(split_gm, piecewise_graphs)`，在 `vllm/compilation/backends.py:627` 返回。

六步之中，只有第⑤步真正改动图。第①步整理节点，第②③步记录分区号，第④步修正分区号，这三部分都不改变图的节点和连接。第⑤步调用 torch 自带的通用工具 `split_module` 物理地切开整图，vLLM 传给它的只有一张“节点到分区号”的查询表。切在哪里由本算法决定，怎样切由 torch 的工具执行，两者由此分离。第⑥步为切出来的片段建立清单。

| 步 | 动作 | 此时整图的状态 |
|---|---|---|
| ① | 拆掉 `torch.Size` | 仍是一张图，所有的值都能跨片段边界 |
| ②③ | 线性扫描，写入分区号 | 仍是一张图，每个节点多了一个分区号 |
| ④ | 并入只含空分配的分区 | 分区号被修正，不会产生空的片段 |
| ⑤ | `split_module` 切开图 | 图被物理切开，产出 `submod_0..N` |
| ⑥ | 收集，按整数排序 | 附加 `SplitItem` 清单 |

### ① `_decompose_size_nodes`：拆掉 `torch.Size`

片段之间的边界只接受两种类型的值：Tensor 和 `SymInt`。dynamo 会把 `x.size()` 这种无参调用捕获成一个 `call_method` 节点，target 是 `"size"`，它的输出是一个 `torch.Size` 元组。元组不能跨边界。源码注释（`vllm/compilation/backends.py:482-483`）写道：“torch.Size objects cannot cross split boundaries because aot_autograd cannot handle them as submodule outputs”。原因是每个片段要各自经过 AOTAutograd，元组不能作为子模块的输出跨过边界。

`_decompose_size_nodes`（`vllm/compilation/backends.py:479`）因此先把元组拆成单个的值。它借助 `tensor_node.meta["example_value"]` 逐维检查：动态维（`SymInt`）改写成一个新的 `aten.sym_size.int` 节点；静态维（普通的 int）直接内联成字面量。对于下游的使用者，如果它对 size 取下标（`operator.getitem`），就把它换成对应那一维的结果；如果它把整个元组作为参数消费，例如 `view(x, size)`，就把参数展开成逐维传入（`vllm/compilation/backends.py:525-549`）。

下面是改写前后的对照。例子里的张量第 0 维动态，第 1 维是静态的 4096。

```text
【示意图】_decompose_size_nodes 改写前后
改写前:                              改写后:
  s = x.size()      # Size 元组节点    d0 = sym_size.int(x, 0)  # 动态维 → SymInt 节点
  h = x.view(s)     # 整元组作参数      h  = view(x, d0, 4096)   # 逐维展开,静态维内联字面量
  n = s[0]          # 从元组取一维      n  = d0                  # 直接引用那一维
```

### ② 线性扫描编号

这一步只记录分区号，不动图。扫描器沿 `graph.graph.nodes` 的线性顺序走一遍，给每个节点写一个分区号，记录在 `node_to_subgraph_id` 里（`vllm/compilation/backends.py:562-576`）；`placeholder` 和 `output` 节点跳过。普通节点沿用当前的分区号。`should_split` 命中的算子把分区号加一，独占一个新的分区：`subgraph_id` 先加一，这个 id 同时记入 `split_op_graphs`（切分点分区表）。然后看一眼 `node.next`。如果后继节点也命中，就把 `subgraph_id` 减回来（`vllm/compilation/backends.py:585-587`），因为后继节点自己的“加一”会把它送回同一个 id。这样，连续的切分算子合并在同一个分区里。如果后继不命中，就再加一，开启一个新的分区来容纳后继节点。

```text
【伪代码】② 线性扫描编号的核心分支(vllm/compilation/backends.py:578-591)
对 graph.nodes 按线性顺序逐节点处理:
  if should_split(node, splitting_ops):            # 命中切分算子
      subgraph_id += 1;记 node→新 id;该 id 记入 split_op_graphs
      if should_split(node.next): subgraph_id -= 1 # 后继也命中 → 抵消,合并同区
      else:                       subgraph_id += 1 # 否则加一,开新区容纳后继
  else:
      记 node→当前 id                              # 普通节点沿用当前的号
```

必须合并的原因是这样的。KV cache 写入（`unified_kv_cache_update`）默认也在切分表里，见第 4 章；它通常紧挨在 attention 调用之前。如果两个切分算子各占一个分区，它们之间没有任何节点，就会凭空产生一个空的片段、一个空的子模块，乃至一次空的 cudagraph 捕获。

### ③ `operator.getitem` 跟随它的输入所在的分区

这是同一个边界规则在取下标操作上的处理。target 是 `operator.getitem` 的 `call_function` 节点，直接被赋成它的输入（即元组的生产者）所在的分区 id（`vllm/compilation/backends.py:570-576`）。如果不这样做，某个返回多个值的算子的 tuple 输出就可能跨过边界，整个元组都要作为子模块的输入传出去。这与 standalone_compile 和 AOTAutograd 对输入的要求不符，注释见 `vllm/compilation/backends.py:566-569`。让取下标的操作跟随生产者，跨边界流动的就只剩单个张量。

### ④ `_merge_empty_only_subgraphs`：并入只含空分配的分区

有些分区里唯一的节点是一次 `torch.empty` 或 `new_empty`，判定函数是 `_is_empty_allocation_node`（`vllm/compilation/backends.py:414`）。这样的分区如果真的切出来，只会得到一个空的片段、一个空的子模块，乃至一次空的 cudagraph 捕获。`_merge_empty_only_subgraphs`（`vllm/compilation/backends.py:437`）把它并入前面最近的非切分分区。docstring 写明了动机：“avoid generating standalone empty submodules, which can lead to empty cudagraph captures”。

并入有一项安全检查（`vllm/compilation/backends.py:465-473`）：该分配节点的每一个输入，要么是图的 placeholder，要么产自分区号不大于目标分区的节点。也就是说，移动之后，分配不会越过它任何一个输入的生产者。不满足这个条件就放弃合并。

### ⑤ 真正切开图：`split_module`

切分的工具是 torch 的 `torch.fx.passes.split_module.split_module`，调用处在 `vllm/compilation/backends.py:599-608`。vLLM 只传给它分区号，分区函数就是查表：`lambda node: node_to_subgraph_id[node]`（`:602-608`）。

有两个参数必须说明。第一个是 `keep_original_order=True`。源码注释（`vllm/compilation/backends.py:595-598`）警告，不加这个参数，pytorch 可能重排节点，“the semantics of the graph will change when we have mutations in the graph”。vLLM 的图必然含有原地修改：attention 写 output，KV 写 cache。第二个是 `tuple_return=True`，它让子模块以元组返回多个值；torch 2.12 及以上才传入这个参数（`vllm/compilation/backends.py:600-601`）。外层再包一层 `_use_lazy_graph_module(True)`（`vllm/compilation/backends.py:599`），只是为了提速。

分区 id 只是中间的记号。`split_module` 按实际产出的子模块重新编号为 `submod_0..N`，外层图随之变成只剩一串 `call_module` 的调用序列。两层例子的结果如下，节点一级的编号推演见下文的手推示例：

```text
【示意图】split_gm:外层图只剩一串 call_module
 ├─ submod_0  [rms qkv rope]                     可编译片段
 ├─ submod_1  [★attention 与 KV 写入]            splitting piece(不进 Inductor)
 ├─ submod_2  [o_proj…add + 次层 rms qkv rope]   可编译片段(跨层相连,机制见下文手推示例)
 ├─ submod_3  [★attention]                       splitting piece
 └─ submod_4  [o_proj…add]                       可编译片段
```

### ⑥ 收集与排序

最后遍历 `split_gm.named_modules()`，跳过根模块和嵌套的子模块。`graph_id` 取自 `int(name.replace("submod_", ""))`；`is_splitting_graph` 根据这个 id 是否在 `split_op_graphs` 里判断。由此构造出 `SplitItem`。最后按整数排序，而不是按字符串排序（`vllm/compilation/backends.py:610-625`）；否则 `submod_10` 会排在 `submod_2` 之前。

两份产物的分工到这里就清楚了。`split_gm` 留在原地作为调度的链条，外层 `call_module` 的顺序没有变。`piecewise_graphs` 是交给下一步的清单：`is_splitting_graph` 标明哪几个片段留在源码里执行，其余的条目等待被替换成编译产物。

## PiecewiseCompileInterpreter：图不变，子模块换成编译产物

这一步的输入有三个。第一个是 `split_gm`，带着 `submod_N` 子模块。第二个是 `submod_names_to_compile`，只包含不是 splitting 的子图名。第三个是 `fake_args`，它把每个真实的输入张量替换成对应 placeholder 的 `example_value`。后两个的构造在 `vllm/compilation/backends.py:1202-1216`。整个过程只用 fake 值，不做真实计算。`PiecewiseCompileInterpreter`（`vllm/compilation/backends.py:687`）以 `fx.Interpreter` 的方式逐节点跑一遍 fake 前向，在每个待编译的子模块处构造 `PiecewiseBackend` 并做全量预编译，调用点在 `vllm/compilation/backends.py:1222`。输出是替换后的 `split_gm`：它的 submodule 属性已经是编译产物，供第⑤步的 `generate_execution_code` 直接引用。

为什么用 `PiecewiseCompileInterpreter`，而不用静态遍历？它改造自 `torch.fx.passes.shape_prop.ShapeProp`。原因是编译每个片段时必须知道这个片段的输入实参是什么：哪些位置是张量，哪些位置是 `SymInt`，顺序如何。只有让 fake 值沿着图实际流动，才能在每个 `call_module` 处拿到这些信息。静态遍历拿不到“运行到这一步时实参是什么样子”。

`call_module`（`vllm/compilation/backends.py:730`）并不真正执行子模块。输出直接取自输出节点的 `node.meta["example_value"]`（`:739-740`）。待编译的子模块在这里被就地替换，核心的几行如下：

```python
# vllm/compilation/backends.py:742-772 (v0.27.1,节选)
        if target in self.compile_submod_names:
            submod = self.fetch_attr(target)
            sym_shape_indices = [i for i, x in enumerate(args)  # 输入里 SymInt 的位置
                                 if isinstance(x, torch.SymInt)]
            piecewise_backend = PiecewiseBackend(submod, self.vllm_config, index,
                                                 ..., sym_shape_indices, ...)
            self.module.__dict__[target] = wrap_with_cudagraph_if_needed(
                piecewise_backend, ...)  # 替换:getattr 从此拿到编译产物
```

这段代码有三处要点。

第一，`sym_shape_indices`（`:746-748`）记下该片段的输入里所有 `SymInt` 的位置。num_tokens 这个唯一的符号维就是从这里进入每个片段的。它交给 `PiecewiseBackend`（片段后端，`vllm/compilation/piecewise_backend.py:86`）做逐 range 编译，见[第 9 章](09-逐range编译与Inductor对接.md)。`PiecewiseBackend` 的构造函数把所有 range 一次编完，这是“启动期编完一切”在片段这一层的执行。

第二，`index` 和片段总数决定 `is_first_graph` 和 `is_last_graph`（`vllm/compilation/piecewise_backend.py:131-132`）。docstring 说明清单的顺序不能弄错（`vllm/compilation/backends.py:693-696`）：首图负责日志，末图有特殊的 cudagraph 输出处理。

第三，就是本节标题的那句话：`self.module.__dict__[target] = ...`（`:766`）。FX 的属性查找先查 `__dict__`，再退回到 `_modules`，注释见 `vllm/compilation/backends.py:1280-1286`。因此，在不改动 `split_gm` 任何节点和调用顺序的前提下，`getattr(split_gm, "submod_2")` 拿到的已经是包装好的编译产物。这条查找规则正是第⑤步 `generate_execution_code` 取产物的接缝。

后续的序列化也有对应的安排。`VLLM_USE_MEGA_AOT_ARTIFACT` 开启时，解释器动手之前会先 deepcopy 一份还没有被替换的 `split_gm`，专门用于落盘（`vllm/compilation/backends.py:1181-1185`）。`use_inductor_graph_partition` 的分流和 `split_graph` 的调用点在 `vllm/compilation/backends.py:1173-1179`。

`PiecewiseBackend` 构造完成之后，还要经过 `wrap_with_cudagraph_if_needed`（`vllm/compilation/backends.py:633`）。如果没有分段 CUDA Graph，或者走的是 Inductor 分区的旁路，它原样返回（`:655-659`）。否则，它用 `current_platform.get_static_graph_wrapper_cls()` 取得平台相关的静态图 wrapper 类，以下面的选项把 `PiecewiseBackend` 包起来（`:675-683`）：`runtime_mode=PIECEWISE`；`debug_log_enable` 只对首图为 True；`gc_disable` 对首图以外的片段为 True；`weak_ref_output` 只对末图为 True。从这里起，可编译片段同时是编译单元和捕获单元，编译期的捕获选项也在此时一次性确定。

交给下一步的，是一个 `split_gm`：每个可编译的子模块都已经被替换成编译产物，splitting piece 原封不动。

## 手推示例：2 层 LlamaDecoderLayer

取每层主干节点的顺序如下。这是示意图，不是真实的 dump；残差路径简化为显式的张量传递，lm_head 本来就在编译图之外，见[第 2 章](02-vLLM-V1引擎最小背景.md)。

```text
rms → qkv → rope → unified_attention_with_output → o_proj → add → rms → gate_up → silu_and_mul → down → add
```

两层一共 22 个节点。按第②步的规则推编号，★ 表示 `should_split` 命中：

```text
【示意图 · 非真实 dump】2 层 LlamaDecoderLayer,★ = should_split 命中
节点序(按图内线性顺序)                       id   piece
--------------------------------------------------------------------
L0 rms qkv rope                              0    submod_0  可编译
L0 ★unified_attention_with_output            1    submod_1  splitting
L0 o_proj add rms gate_up silu down add      2    submod_2  可编译
L1 rms qkv rope                              2      ‖ 与 post_0 同区合并
L1 ★unified_attention_with_output            3    submod_3  splitting
L1 o_proj add rms gate_up silu down add      4    submod_4  可编译

计数器演化:  起始 id=0
  命中 attn_0 → id=1 且记入 split_op_graphs,后继非切分 → id=2
  (L1 的 rms qkv rope 仍落 id=2,与 post_0 并入同一分区)
  命中 attn_1 → id=3 且记入 split_op_graphs,后继非切分 → id=4
若 KV 写入紧邻 attention → 第二次命中不增加 id,两者同区(:585-587)
```

注意 `submod_2`。第一层的后处理与第二层的前处理之间没有任何切分算子，扫描器不会在那里把分区号加一，它们自然落在同一个分区里。“相邻 attention 之间的区域各自成为一个片段”这个现象，机制来源就在这里。每个片段的输入输出张量如下表。所有张量都以 num_tokens 为第一维；输入里 `SymInt` 实参出现的位置，由解释器记入 `sym_shape_indices`。

| 片段 | is_splitting_graph | 输入 | 输出 |
|---|---|---|---|
| `submod_0` | 否 | hidden_states | q_rope、k_rope、v |
| `submod_1` | 是 | q_rope、k_rope、v | attn_output。attn_metadata 在运行时从 ForwardContext 取 |
| `submod_2` | 否 | attn_output、residual | q1_rope、k1_rope、v1 |
| `submod_3` | 是 | q1_rope、k1_rope、v1 | attn_output_1 |
| `submod_4` | 否 | attn_output_1、residual_1 | hidden_states_out |

推广到 N 层，可编译片段只有三类：首层 attention 之前的 pre-attention 片段（`submod_0`）；相邻 attention 之间的 per-layer 片段（出现 N−1 次的 `submod_2`）；最后一个 attention 之后的 post-attention 片段（`submod_4`）。attention 本身各自成为一个 splitting piece。这与官方文档的说法一致：Llama 全模型切分之后只有 3 类唯一的子图，同构的片段共享同一份 Inductor 编译缓存。

还有一个与缓存有关的细节。KV cache 写入算子进入切分表，除了捕获边界上的原因，还因为它携带字符串参数（层名），会阻碍 Inductor 复用分段的图。`vllm/config/compilation.py:1157-1161` 的注释记录了这一点。

## 小结

切分的三个原因是：attention 是手写 kernel，它依赖的元数据每步都在变，整图太大。`should_split` 只匹配 `call_function` 节点的算子全名。`split_graph` 的六步里，改写、编号、并入空分区都只是记录，只有 `split_module` 真正切图；产物有两份，`split_gm` 是调用序列，`piecewise_graphs` 是 `SplitItem` 清单。连续的切分算子合并到同一个分区，只含空分配的分区并入前一个分区。解释器靠 fake 值沿图流动来还原每个片段的输入和输出。替换 `__dict__` 里的属性之后，图没有变，子模块已经是编译产物。

本章的机制主要体现命题 P3（custom op 既是墙也是桥）和 P1（compile once, run forever：只编译一次，之后一直运行编译产物）。切分把编译器不必处理的部分和编译器应当尽力优化的部分分到两侧，又把缓存键细化到子图一级，让同构的片段全部去重。

## 参考资料

1. [vLLM design doc — torch.compile](https://docs.vllm.ai/en/latest/design/torch_compile/) — “Llama 有 3 类唯一子图”的说法与 0.27.1 源码一致
2. [vLLM design doc — Optimization Levels](https://docs.vllm.ai/en/latest/design/optimization_levels/) — `splitting_ops` 的归一规则与 0.27.1 源码一致，见[第 4 章](04-配置体系与优化级别.md)
3. [vLLM design doc — CUDA Graphs](https://docs.vllm.ai/en/stable/design/cuda_graphs/) — PIECEWISE 的捕获边界与 0.27.1 源码一致，见[第 12 章](12-CUDA-Graph与运行时分派.md)
4. [vLLM blog — Introduction to torch.compile and How It Works with vLLM (2025-08-20)](https://vllm.ai/blog/2025-08-20-torch-compile) — 仅作背景叙述
5. [vLLM design doc — fusions](https://docs.vllm.ai/en/latest/design/fusions/) — 仅作背景叙述，融合需要可编译区，见[第 10 章](10-Pass流水线与算子融合.md)
6. [vLLM design doc — Debug vLLM Compile](https://docs.vllm.ai/en/latest/design/debug_vllm_compile/) — 仅作背景叙述。`computation_graph.py` 就是切分后整图的转储，见 `vllm/compilation/backends.py:1259`
7. [RFC issue #6378 — A Graph Optimization System in vLLM using torch.compile](https://github.com/vllm-project/vllm/issues/6378) — 仅作背景叙述
8. [PyTorch blog — PyTorch + vLLM](https://pytorch.org/blog/pytorch-vllm-%E2%99%A5%EF%B8%8F/) — 仅作背景叙述
9. [v0.8.1 历史 torch_compile 设计文档](https://docs.vllm.ai/en/v0.8.1/design/v1/torch_compile.html) — 仅作背景叙述，用于对比演进过程：piecewise 切分的想法在这里最早公开表述

## 源码锚点索引

表中的行号都以 vLLM 0.27.1 为准。

| 锚点 | 内容 |
|---|---|
| `vllm/compilation/backends.py:406`（`SplitItem`） | 切分条目的四个字段：submod_name、graph_id、is_splitting_graph、graph |
| `vllm/compilation/backends.py:414`（`_is_empty_allocation_node`） | 判定只含一次空分配（`torch.empty`、`new_empty` 一类）的节点 |
| `vllm/compilation/backends.py:437`（`_merge_empty_only_subgraphs`） | 把只含空分配的分区并入前一个分区；安全检查在 `:465-473` |
| `vllm/compilation/backends.py:479`（`_decompose_size_nodes`） | 把 `torch.Size` 逐维解引用为 `sym_size.int` 节点或字面量 |
| `vllm/compilation/backends.py:553`（`split_graph`） | 切分的入口；在 `:627` 返回 `(split_gm, piecewise_graphs)` |
| `vllm/compilation/backends.py:562-576` | 线性扫描；`operator.getitem` 跟随它输入所在的分区，见 `:570-576` |
| `vllm/compilation/backends.py:578-591` | `should_split` 命中时把分区号加一；连续的切分算子合并，见 `:585-587` |
| `vllm/compilation/backends.py:599-608`（`split_module` 调用） | `keep_original_order=True` 必须设置；`tuple_return`；lazy graph module |
| `vllm/compilation/backends.py:610-625` | 收集 `submod_N`，按整数 graph_id 排序 |
| `vllm/compilation/backends.py:633`（`wrap_with_cudagraph_if_needed`） | 平台相关的静态图 wrapper 类；旁路时原样返回，见 `:655-659`；PIECEWISE 模式与首末图的选项，见 `:675-683` |
| `vllm/compilation/backends.py:687`（`PiecewiseCompileInterpreter`） | 改造自 `ShapeProp`；清单的顺序不能变，见 `:693-696` |
| `vllm/compilation/backends.py:730`（`call_module`） | fake 输出在 `:739-740`；`sym_shape_indices` 在 `:746-748`；替换在 `:766` |
| `vllm/compilation/backends.py:1173-1179` | `use_inductor_graph_partition` 的分流；`split_graph` 的调用点 |
| `vllm/compilation/backends.py:1181-1185` | `VLLM_USE_MEGA_AOT_ARTIFACT`：替换之前 deepcopy 一份未改动的 `split_gm`，用于落盘 |
| `vllm/compilation/backends.py:1222` | `PiecewiseCompileInterpreter.run`，逐片段构造的调用点 |
| `vllm/compilation/backends.py:1202-1216` | `submod_names_to_compile` 只含非 splitting 的子图；`fake_args` 的构造 |
| `vllm/compilation/backends.py:1280-1286` | “`__dict__` 优先于 `_modules`”的注释，`generate_execution_code` 在这里取产物 |
| `vllm/compilation/partition_rules.py:14`（`should_split`） | 只认 `call_function`；匹配 `OpOverloadPacket` 和 `OpOverload` 两种算子全名 |
| `vllm/compilation/partition_rules.py:41`（`inductor_partition_rule_context`） | Inductor 分区的旁路：注册 `custom_should_partition_ops` |
| `vllm/config/compilation.py:517`（`splitting_ops` 字段） | docstring 说明它的两类用途：FX 切分与 Inductor 分区规则 |
| `vllm/config/compilation.py:1133`（`set_splitting_ops_for_v1`） | 归一规则与连带降级；KV 写入算子进表的缓存动机，见 `:1157-1161` |
| `vllm/compilation/piecewise_backend.py:86`（`PiecewiseBackend`） | 片段后端；`is_first_graph`、`is_last_graph` 在 `:131-132` |
| `vllm/forward_context.py`（`set_forward_context` 与 `get_forward_context`） | 模块级全局状态加上下文管理器，是 `attn_metadata` 在运行时的通道 |

