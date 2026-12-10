# 第 7 章 自定义算子边界：unified_attention、vllm_ir 与 activation donation

第 6 章把 attention 算子当作切分计算图时的边界，但没有讨论编译器被允许看到算子内部到什么程度。一个推理引擎里有几百个算子，其中有的算子设法把自己对编译器隐藏起来，有的算子则是专门为编译器设计的。这条边界画在哪里、依据什么来画，决定了融合能做到多大的范围、CUDA Graph 能捕获到多深、decode 每一步要付出多少 Python 开销。

vLLM 把自定义算子（custom op）分成作用相反的两类。attention 这一类算子被封装成编译器看不到内部的不透明自定义算子（opaque custom op），在全书里也称为“墙”。RMSNorm 这一类适合融合的算子则注册在 vLLM 自己定义的 IR 命名空间 `vllm_ir` 里，作为透明 IR 算子（transparent IR op）保留在计算图中，用来连接模型代码和 Inductor 的融合能力，在全书里也称为“桥”。两类算子回答的是同一个问题的两个方向：不透明算子表示这里的复杂性编译器不必理解，透明 IR 算子表示这里的融合需要编译器理解。一个编译栈两者都需要：全部做成不透明算子，融合就无从谈起；全部做成透明 IR 算子，编译器就要理解所有算子的实现。除了这两类算子，本章还讲一套激活捐赠（activation donation）机制，它用编译期的证明代替运行时的防御性拷贝。

本章的内容位于 `compile_fx` 内部的两个位置。第一个位置是 AOTAutograd 阶段，两类算子在这里要能原样通过泛函化（functionalization）：原地修改的算子被改写成 `auto_functionalized`；`vllm_ir` 的 `IrOp` 拒绝 ATen 的分解，整块节点的语义保留到 AOT 之后。第二个位置是 vLLM 挂进 Inductor 的 pass 流水线：`VllmIRLowering` pass 在使用处把整块的 `IrOp` 内联展开，`UnsafeCloneElimination` pass 根据 donation 的证明结果删除防御性拷贝。本章最后讲 vLLM 对 PyTorch 运行时所做的补丁（`vllm/env_override.py`），其中与自定义算子关系最直接的是 `FALLBACK_ALLOW_LIST` 的补丁。

本章的每一个机制都对应第 1 章那条因果链上的一环：decode 受 CPU 和 kernel 启动的限制，所以必须消除 Python 开销；消除开销要靠编译，编译的代价是启动时间，所以全部编译提前到启动期并缓存。直接注册算子省掉的是每次调用的一层 dispatch；把 reshape 移到算子之外省掉的是 CUDA Graph 之外区域里的 Python 张量操作；删除防御性拷贝省掉的是每次前向的显存带宽。每一处单独看都只是微秒级的开销，但 decode 每秒运行几十步，每步有几十层，这个开销乘上调用频率，就是可以观测到的时延。

```text
torch.compile(model)
│
├─ dynamo 一次捕获(自定义算子作为普通节点进入整图)──▶ 整图 FX
│
├─ 切分 ─▶ submod_0..N
│
├─ 全量预编译(片段 × range)
│    └─ compile_fx
│         ├─ AOTAutograd ◄== 本章上半部分:两类算子在这里接受检查
│         │    ├─ 泛函化:mutating op → auto_functionalized
│         │    └─ IrOp 拒收 ATen 分解 → 整块语义保留到 AOT 之后
│         ├─ pass 流水线 ◄== 本章下半部分
│         │    ├─ VllmIRLowering:整块 IrOp 在使用处内联展开
│         │    └─ UnsafeCloneElimination:donation 删防御性拷贝
│         └─ Inductor
│
├─ 生成执行函数
└─ serve 期:查 range 执行
```

## custom op、泛函化与前向上下文

本章的讨论用到下面几个概念。

custom op 是通过 `torch.library` 注册进 torch dispatch 体系的算子。注册时的 schema（算子签名）用 `mutates_args`（可变参数声明）显式声明哪些参数会被原地写入，这是泛函化判断副作用的唯一依据。注册时还要提供 fake impl（假实现），它告诉 dynamo 和 Inductor 这个算子输出的 shape 和 dtype，不暴露真实的计算。

泛函化是 AOTAutograd 把含副作用的图改写成等价的纯函数形态的变换。原地修改的算子被转成 `auto_functionalized`（自动泛函化形态），并且在被写的输入上插入防御性的 clone 来保住原值（详见[第 10 章](10-Pass流水线与算子融合.md)）。

FX 图是 dynamo 捕获结果的表示，`call_function` 节点是它的基本单元，每个节点对应一次算子调用。自定义算子在 FX 图里就是普通的 `call_function` 节点（详见[第 3 章](03-编译栈全景架构.md)和[第 6 章](06-Piecewise切分.md)）。`splitting_ops`（切分算子表）列出作为切分点的算子；attention 类算子所在的片段不进 Inductor，以源码内联的方式执行（详见第 6 章）。

`ForwardContext`（前向上下文）和 `attn_metadata`（注意力元数据）是运行时的信息。model runner 在每步前向之前，通过 `set_forward_context` 上下文管理器把它们写入模块级的全局状态，编译期看不到它们（详见[第 2 章](02-vLLM-V1引擎最小背景.md)）。

## attention 为什么做成不透明算子

attention 是 LLM 推理中最不适合被编译器理解的算子，原因有三点。第一，它读写的 KV cache 是模型执行器持有的、跨层存在的状态。第二，它依赖 `attn_metadata`（`query_start_loc`、`seq_lens` 等变长信息），这些信息每一步都在变化，也不是模型 forward 的参数。第三，它的实现有 FlashAttention、FlashInfer、Triton、MLA 等数十种后端 kernel，各有不同的限制和调优空间。如果让 dynamo trace 进其中任何一处，guard 的数量会急剧增加，重新编译无法控制，后端也不再可以替换。

所以 vLLM 把整个 attention 注册成一个不透明自定义算子：schema 之内的内容都可见，schema 之外的内容一行都不可见。dynamo 拿到 fake impl 就不再深入，Inductor 把它当作一个原子的节点来处理，第 6 章的切分器把它作为切图的锚点。这样做的代价是，这个算子是 Inductor 融合的硬边界，它内部的代码得不到任何融合机会。

因此 vLLM 设计了第二类算子，即 `vllm_ir` 命名空间（`Library("vllm_ir", "FRAGMENT")`）下的透明 IR 算子（transparent IR op）。`rms_norm` 这类适合融合、而且融合收益大的算子，以整块节点的形态留在 FX 图里，等 pattern matcher 和 lowering pass（第 10 章）来处理，最终它会被替换成某个具体的实现。不透明算子拒绝分解，透明 IR 算子等待被分解。

这就是命题 P3（custom op 既是墙也是桥：算子边界划分了编译器的控制范围到哪里为止）所说的内容。“墙”保护的是编译器不必理解、也不应该理解的复杂性，包括后端 kernel、KV cache 和运行时元数据；“桥”引入的是编译器应该理解的融合机会。判断一个算子走哪条路的依据不是技术上的可行性，而是对这个算子内部的判断：它的内部是否存在跨实现的公共模式。attention 没有，各家 kernel 连抽象都不相同；`rms_norm` 有，加减、归一化、量化这些运算可以首尾相接。

## activation donation：用编译期证明代替运行时拷贝

激活捐赠是本章的第二个设计点，它是命题 P2（不变量换性能：先用编译期或启动期能够证明的不变量证明某个做法是安全的，然后省掉运行时的检查和拷贝；不变量被破坏时直接报错）的一个例子。泛函化的规则是，哪个输入可能被原地写，就先为它拷贝一份。这是用运行时的拷贝换取正确性，而且不区分这份输入在原地写之后是否还会被用到。vLLM 的做法是反过来在编译期证明：如果某个激活张量在这次原地写之后再没有使用者，那么它的旧内容就是死数据，为它做的拷贝是浪费，这个缓冲区可以“捐赠”给输出。正确性的保证于是从“每次运行都付出一次拷贝”变成了“编译期一次性证明”。这种证明能够成立，是因为 vLLM 只做一次 trace、把全部编译提前到启动期（详见[第 5 章](05-Dynamo前端与一次捕获.md)），编译期拥有整张图的完整视野。一次捕获换来了全局的别名信息，全局的别名信息又换掉了运行时的拷贝。

## 图保持静态，信息保持动态

`attn_metadata`、KV cache、slot mapping 这些每步都变化的信息一律不进图，而是在运行时从 `ForwardContext`（`vllm/forward_context.py` 中的模块级全局状态，通过上下文管理器设置）读取；图里只有静态的算子拓扑。这样做有两个效果。一方面，变长元数据引起的 shape 特化问题被避开了，这是命题 P7（shape 是推理编译的核心矛盾：形状每步变化，而编译的最优条件是形状静态）涉及的一个问题。另一方面，同一份编译产物可以服务任意的 batch 组合。

## `unified_attention_with_output` 的六个设计决定

先看模型层。L1 模型层的 `Attention.forward`（`vllm/model_executor/layers/attention/attention.py:488`）接收 QKV projection 输出的 query、key、value 张量。它分配输出缓冲，整理输入，然后调用统一的注意力算子。调用的结果是 dynamo 生成的 FX 图中的一个 `call_function` 节点，这个节点之后流向 L3 的 `split_graph`（`vllm/compilation/backends.py:1179`），成为切分的锚点（详见第 6 章）。

这个算子名为 `unified_attention_with_output`（统一注意力算子），它的注册只有六行（`attention.py:862-867`），这六行对应六个相互关联的设计决定。要理解这六个决定共同解决的问题，需要先回顾一个矛盾。第 5 章决定整个模型只 trace 一次，所以 attention 必须在图里；而它又是全模型最不可编译的算子。解决的办法是把 attention 整个封装成一个算子。对编译器来说，它表现为一个普通的算子：接收这些张量，写那个张量，形状都写在 schema 里。对运行时来说，它保留了全部的自由：实现用的是哪一家 kernel、元数据是什么，编译器都不干预。六个决定分成三对。b 和 f 决定编译器能看到什么、看不到什么。a 和 e 处理副作用：如实声明哪个参数被写，并把副作用的先后顺序表达成数据流。c 和 d 降低每次调用的开销：每次调用不额外经过一层 dispatch，也不额外包一层 Python 包装。下面按这六个决定逐个说明。

**a. 输出由调用方分配后传入。** `output = torch.empty(...)` 在 `Attention.forward` 里分配（`attention.py:531`），然后作为参数传进算子（`:554` 处直接调用函数，或 `:574` 处经 `torch.ops.vllm.*` 调用）；注册时声明 `mutates_args=["output", "output_block_scale"]`（`:865`）。这样做的收益有三点。图内零分配，Inductor 不必为它做内存规划。schema 如实声明了副作用，泛函化有据可依。CUDA Graph 对静态缓冲区的要求自然得到满足，因为输出地址每次都相同，捕获和重放（详见[第 12 章](12-CUDA-Graph与运行时分派.md)）可以直接使用。

**b. fake impl 是彻底的空操作。** `unified_attention_with_output_fake`（`attention.py:849-859`）只返回 None，不做任何模拟。输出的 shape 由调用方传入的 `output` 张量携带，不需要推断。dynamo 在 trace 时不查看算子内部，编译器只需要知道这里有一个算子，它读这些张量、写那个张量。

**c. reshape 有意放在算子之外。** 源码注释（`attention.py:534-535`）写道：“We do this outside the custom op to minimize the CPU overheads from the non-CUDA-graph regions.” reshape 是只改动元数据的操作。如果把它放进算子内部，它会被算作算子调用的一部分，失去被 Inductor 融合或者被 CUDA Graph 捕获的机会；如果让它留在不参与 CUDA Graph 的区域里由 Python 执行，开销又太大。把它放在算子的边界上，让它以 `aten.view` 节点进图，是开销最小的位置。

```python
# vllm/model_executor/layers/attention/attention.py:531-541 (v0.27.1)
        output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
        hidden_size = output_shape[-1]
        # Reshape the query, key, and value tensors.
        # NOTE(woosuk): We do this outside the custom op to minimize the
        # CPU overheads from the non-CUDA-graph regions.
        query = query.view(-1, self.num_heads, self.head_size)
        output = output.view(-1, self.num_heads, self.head_size_v)
        if key is not None:
            key = key.view(-1, self.num_kv_heads, self.head_size)
        if value is not None:
            value = value.view(-1, self.num_kv_heads, self.head_size_v)
```

**d. 用 `direct_register_custom_op` 绕过包装开销。** vLLM 没有使用官方推荐的 `torch.library.custom_op`，而是使用自己写的 `direct_register_custom_op`（`vllm/utils/torch_utils.py:901`）。它的 docstring（`:911-913`）写明，`torch.library.custom_op` “can have significant overhead because it needs to consider complicated dispatching logic”。`direct_register_custom_op` 的输入是算子名、Python 实现函数、`mutates_args` 和 `fake_impl`，也就是 `attention.py:862-867` 处的注册调用传入的内容。它用 `infer_schema` 从函数签名推出 schema，然后直接做三次注册：`lib.define`、`lib.impl` 和 `lib._register_fake`（`torch_utils.py:933-939`），目标库是模块级的 `Library("vllm", "FRAGMENT")`（`:898`）。注册的结果是 `vllm` 命名空间下的一个正规 torch 算子：dynamo trace 时使用它的 fake 实现，运行时使用它的 eager 实现；它在 FX 图里是普通的 `call_function` 节点，运行时没有额外的 Python 包装层。

**e. 用人为的数据依赖保证 KV 写入与 attention 在图内的先后顺序。** KV cache 的写入被拆成一个独立的算子 `unified_kv_cache_update`（`attention.py:775`），它返回 `key.new_empty(0)`（`:798`），这是一个零元素的张量。返回值的唯一用途是作为 `kv_cache_dummy_dep` 传进 attention 算子（`:560`），在 FX 图里连出一条边。没有这条边，torch.compile 完全有权重排这两个互不依赖的节点；有了这条边，先后顺序成为图拓扑的一部分。副作用的排序问题就这样只用 schema 之内的手段解决了。

```python
# vllm/model_executor/layers/attention/attention.py:775-798 (v0.27.1,节选)
def unified_kv_cache_update(key, value, layer_name) -> torch.Tensor:
    """
    Returns a dummy that is passed to unified_attention to signal a side effect and
    the data dependency between them to ensure torch.compile preserves ordering.
    """
    layer_name = _resolve_layer_name(layer_name)
    _, attn_layer, kv_cache, layer_slot_mapping = get_attention_context(layer_name)
    if layer_slot_mapping is not None:
        attn_layer.impl.do_kv_cache_update(   # 真实副作用:写 KV cache
            attn_layer, key, value, kv_cache, layer_slot_mapping)
    return key.new_empty(0)                   # 零元素张量,纯为制造数据依赖
```

**f. 运行时从 `ForwardContext` 取动态信息。** 真实的实现（`attention.py:817-846`）带有两个装饰器。`@eager_break_during_capture` 配合可以中断捕获的 CUDA Graph 模式，让这个算子在捕获期成为一个按 eager 方式执行的断点。`@maybe_transfer_kv_layer` 在 PD 分离部署时按需传输 KV。函数体先通过 `get_attention_context(layer_name)`（`:732`）从 `ForwardContext` 取出 attn_metadata、层实例和 KV cache 张量，再调用 `impl.forward(..., output=output)`（`:836-846`）。图是静态的，信息是动态的：层名是图内的常量，内容在每一步通过 `ForwardContext` 的模块级全局状态送到。

三对决定缺少任何一对，都会有具体的后果。缺少决定可见范围的一对（b 和 f），dynamo 会 trace 进实现，guard 的数量会急剧增加，或者元数据进入图里，导致每一步都重新编译。缺少处理副作用的一对（a 和 e），重放时会读写已经失效的地址，或者 KV 写入被重排之后读到旧的值。缺少降低开销的一对（c 和 d），每次调用都要多付一层 Python 开销。

这个算子从调用到运行的完整过程如下：

```text
unified_attention_with_output 的完整生命线(示意图)
模型代码里的一次调用 (attention.py:554)
   → FX 图里的一个 call_function 节点 (dynamo 不查看内部,b)
   → 第 6 章的切分锚点:命中 splitting_ops 名单,自成一个片段
     (splitting piece,不进 Inductor)
   → 两侧的可编译 piece 各自走 Inductor;它自己按源码执行
   → 运行时:节点携带层名常量 → get_attention_context 从 ForwardContext
     取出当步的 attn_metadata 和 KV cache → 调用真实的后端 kernel (f)
   → KV 写节点通过 new_empty(0) 返回的张量固定在它前面 (e)
```

## `vllm_ir` 与 `IrOp`

两类算子的差别可以这样概括。不透明算子的做法是把最不可编译的算子作为一个整体放进编译流程，代价是它永远得不到融合。透明 IR 算子的做法是把最适合融合的算子以整块、可替换、可插拔的节点形态放进 FX 图，于是同一张图里既有手写 kernel 的实现，又有编译器生成的融合。如果 `rms_norm` 也做成不透明算子，它两侧的融合区域就被切断；第 1 章引用的实测数字（AllReduce+RMSNorm 最高 +15%、SiLU+Quant 最高 +8%）全部来自小算子与相邻算子的融合。`rms_norm` 不需要做成不透明算子的理由已经在上一节说过：它的内部存在跨实现的公共模式，包括归一化、残差加减和量化，都是可以首尾相接的规则运算，适合交给编译器。

`IrOp`（IR 算子，`vllm/ir/op.py:155`）是透明 IR 算子在 vLLM 内部的表示。它的输入是 L1 模型层用 `@register_op(allow_inplace=True)` 装饰的 native 实现，例如 `vllm/ir/ops/layernorm.py:43` 的 `fused_add_rms_norm`；同文件 `:9` 的 `rms_norm` 没有开启 `allow_inplace`。注册流程 `register_op` 做四件事：推断 schema、注册 torch 算子、登记多个实现。注册的结果是 `IrOp` 对象和 `torch.ops.vllm_ir.*` 算子（`vllm/ir/op.py:219`、`:521`），供模型层调用，供编译 pass 识别和替换。这四件事具体是：

1. 用 `infer_schema` 从 native 函数的签名推出 schema。
2. 用 `lib.define` 把算子定义进 `vllm_ir_torch_lib = Library("vllm_ir", "FRAGMENT")`（`vllm/ir/op.py:21`）。
3. 以 `CompositeExplicitAutograd` 这个 dispatch key 注册实现。源码注释说明了原因：“CompositeExplicitAutograd is not decomposed by ATen IR normalization in AOTAutograd”。也就是说，这个算子有意不被 ATen 的归一化过程分解，在 FX 图里保持为整块节点（`:222`）。
4. 调用 `_register_fake`，并解析出对应的 `torch_op`。

两类算子在这里的区别是：不透明算子没有分解可言；透明 IR 算子有分解可用，但拒绝使用。拒绝的目的是把融合的决策权留在 vLLM 自己的 pass 手里（第 10 章）。

`IrOp` 还有几处为推理场景设计的机制。

- 激活按参数名的约定识别。名字以 “x” 开头的参数默认视为激活（`vllm/ir/op.py:179-185`），据此算出 `activation_indices`（`:192`）。donation 机制完全依赖这份清单。
- 按 provider 的优先级选择实现。provider（实现提供者）是同一个算子的一种实现：native 实现总是存在，平台可以再注册 Triton 实现或厂商实现。`dispatch(*args)`（`vllm/ir/op.py:327`）按 `_priority_impls` 的顺序对实现做 `supports_args` 检查，返回选中的 `IrOpImpl`；函数的 docstring 直接标注 “THIS FUNCTION IS ON THE HOT PATH”。优先级由 `set_default`（进程级，在 worker 启动期设定，`:415`）和 `set_priority`（作用域上下文管理器，`:429`）设定。命题 P6（平台与后端可插拔：硬件平台、编译器后端、算子实现这三层各自通过显式的接口替换，主流水线不关心底下是哪一个实现在运行）在这里的实现就是这两个设定优先级的函数。
- `maybe_inplace` overload。`IrOpInplace`（可原地修改的 IR 算子，`vllm/ir/op.py:481`）在注册时额外生成一个 `maybe_inplace` overload（或就地 overload，由 `IrOpInplaceOverload` 实现，`:500`）。它使用与 default overload 完全相同的签名，区别只在 schema 里声明 `mutates_args=op.activations`，并且直接调用 `impl.impl_fn` 而不是 `func_impl_fn`，不做 clone。它约定的语义是：调用方使用 `maybe_inplace`，就是在向编译器声明这些激活它不再需要。
- `IrOpImpl` 与函数语义的保证。`IrOpImpl`（IR 算子实现，`vllm/ir/op.py:542`）记录 provider 和是否 inplace。当它以函数式（default）的方式被调用、而实现本身是 inplace 的时候，它的 `func_impl_fn`（`:650`）先把激活 clone 一份，再交给实现，用一次拷贝恢复函数语义。它的 `uuid`（`:638`）把实现源文件的内容哈希进缓存键，由 lowering pass 统一汇入（见下一节）；实现源码一改，缓存自动失效。这对应命题 P1（compile once, run forever：一切编译成本移出请求路径，编译成果靠缓存复用）。
- eager 模式的快捷通道。`_ENABLE_TORCH_WRAP` 关闭时，`IrOp.__call__` 绕过 torch dispatch，直接调用 `_inner_call`（`vllm/ir/op.py:50`、`:368`），为不使用 Inductor 的平台省掉 eager 模式下的 dispatch 开销。

模型一侧的使用只有一行代码：`RMSNorm.forward_native` 里调用 `ir.ops.fused_add_rms_norm.maybe_inplace(x, residual, weight, eps, variance_size_override)`（`vllm/model_executor/layers/layernorm.py:88`）。`maybe_inplace` overload 的注册和直接调用的过程如下面的伪代码所示（`vllm/ir/op.py:514-539`）：

```text
maybe_inplace overload 的注册与直调(伪代码)
注册(与 default 同签名,schema 声明激活可写):
  schema = infer_schema(native 实现签名, mutates_args = op.activations)
  vllm_ir_torch_lib.define("op.maybe_inplace" + schema)
  vllm_ir_torch_lib.impl(..., dispatch_key = "CompositeExplicitAutograd")
  # fake 注册与 torch_ops 解析同 default,略
直调 _inner_call(*args):
  impl = op.dispatch(*args)        # 按 provider 优先级选实现
  return impl.impl_fn(*args)       # 就地实现直接用,不 clone
```

两类算子在类体系中的关系如下图所示。左半部分是不透明算子：`AttentionLayerBase` 派生出 `Attention`，`Attention` 调用注册进 torch `Library` 的 `unified_attention_with_output`。右半部分是透明 IR 算子：从 `CustomOp` 派生的模型层（如 `RMSNorm`）调用 `IrOp` 家族，一个 `IrOp` 关联多个 provider 的 `IrOpImpl`。两类算子共用同一个 torch 注册机制，也就是 `Library`。

```mermaid
classDiagram
  classDef vllm fill:#DBEAFE,stroke:#3B82F6,color:#1E3A8A
  classDef torch fill:#FEF3C7,stroke:#F59E0B,color:#78350F
  classDef artifact fill:#D1FAE5,stroke:#10B981,color:#064E3B

  class Library {
    +String ns
    +define schema
    +impl dispatch_key
  }
  class AttentionLayerBase {
    <<abstract>>
    +bind_kv_cache 绑定 KV cache
  }
  class Attention {
    +forward qkv
    +kv_cache
    +layer_name
  }
  class unified_attention_with_output {
    mutates_args = output 与 output_block_scale
    fake impl = no-op
  }
  class IrOp {
    +String name
    +dispatch 按优先级选 impl
    +torch_op default overload
  }
  class IrOpInplace {
    +maybe_inplace overload
    +allow_inplace = True
  }
  class IrOpImpl {
    +String provider
    +bool inplace
    +func_impl_fn 恢复函数语义
    +uuid 源码哈希进缓存键
  }
  class CustomOp {
    +dispatch_forward 按平台选择
    +forward_native
  }
  class RMSNorm {
    +forward_native 调 maybe_inplace
  }
  AttentionLayerBase <|-- Attention
  CustomOp <|-- RMSNorm
  Attention ..> unified_attention_with_output : 调用
  RMSNorm ..> IrOpInplace : 调用
  IrOp <|-- IrOpInplace
  IrOp o-- IrOpImpl : 多 provider 实现
  unified_attention_with_output ..> Library : 注册于 vllm 命名空间
  IrOp ..> Library : 注册于 vllm_ir 命名空间

  class Library:::torch
  class AttentionLayerBase:::vllm
  class CustomOp:::vllm
  class RMSNorm:::vllm
  class Attention:::vllm
  class unified_attention_with_output:::vllm
  class IrOp:::vllm
  class IrOpInplace:::vllm
  class IrOpImpl:::artifact
```

## activation donation 的四个阶段

donation 的流程分布在 pre-grad 和 post-grad 两个钩子上（钩子的注入见[第 8 章](08-VllmBackend总编排.md)，`configure_post_pass`，`vllm/compilation/backends.py:934`）。一个激活张量（下面以 `x` 为例）依次经过四个阶段。

第一个阶段是 pre-grad 的 `VllmIRInplaceFunctionalizationPass`（`vllm/compilation/passes/ir/inplace_functionalization.py:21`）。它的输入是 dynamo 捕获的 FX 图，其中含有 `vllm_ir.*.maybe_inplace` 节点，此时还没有经过 AOTAutograd。这个 pass 对每个 maybe_inplace 节点做三件事（`:68-90`）：(a) 按节点顺序断言激活输入没有任何后继使用者，违反时抛出错误并说明激活已经被捐赠、它的内存可能被输出复用；(b) 如果激活是图的输入，把它记入 `pass_context.donated_input_ids`；(c) 把 `node.target` 改写为 default overload。它的输出是一张可以正确泛函化的图，以及一份 `donated_input_ids`（已捐赠的输入编号集合，`PassContext` 上的字段，见 `vllm/compilation/passes/inductor_pass.py:29-37`）；后者通过 PassContext 在阶段之间传递。

第二个阶段是 AOTAutograd，由 torch 完成。图在此时已经是纯函数的形态（maybe_inplace 已经改写为 default），AOTAutograd 照常做泛函化和前向、反向的拆分，vLLM 不改动它的内部。

第三个阶段是 post-grad 的 `VllmIRLoweringPass`（`vllm/compilation/passes/ir/lowering_pass.py:25`）。它的输入是泛函化之后的 post-grad FX 图，其中仍然含有整块的 `vllm_ir` 节点。这个 pass 注册覆盖全部 IR op 的 `CallFunctionVarArgs` 图模式（`:38-41`），按 fake 参数调用 `ir_op.dispatch` 选出实现并记录 `selected_impls`（`lower_matched_op`，`:43`；`selected_impls`，`:54-55`），然后用 `replace_by_example(ir_op_impl.func_impl_fn, ..., run_functional_passes=False)` 把实现内联进图（`:67-69`）。它的输出是只剩具体实现的图。如果选中的是 inplace 实现，`func_impl_fn` 会 trace 出“先 clone 激活、再原地写 clone”的防御性代码，这是下一个阶段要删除的对象。另外，`uuid` 把全部 IR op 的优先级和实现源码的哈希并入 Inductor 的缓存键（`:115`）。

第四个阶段是 `UnsafeCloneEliminationPass`（`vllm/compilation/passes/ir/clone_elimination.py:72`）。它的输入是 lowering 之后的图和 `donated_input_ids`。这个 pass 遍历保留下来的 `aten.clone.default` 节点，每个节点依次通过三项检查：clone 必须保持 layout（`:19-36`）；对 clone 的写入按 schema 的 `is_write` 做只写一次的分析，即恰好有一次写入（`:39-69`）；原值在原地修改之后不再被使用，并且原值如果是图的输入，就必须在捐赠名单里（`:120-144`）。通过检查之后，这个 clone 被删除，inplace 实现直接写入捐赠的缓冲区。此后图交给 `FixFunctionalizationPass`；post-grad 的固定执行顺序是 post_cleanup → ir_lowering → clone_elimination → post_cleanup → fix_functionalization（`vllm/compilation/passes/pass_manager.py:123-138`）。

名字里的 “Unsafe” 是如实的说明：docstring（`:74-81`）写明这个 pass 不做别名分析，只为 vLLM 已知的图形态保证正确性，不承诺在一般的图上可靠。这是 vLLM 用边界清晰的不变量（图的形态受控、provider 的行为受控）换取激进做法的又一个例子，属于命题 P2 的做法。以 `fused_add_rms_norm(x, residual, weight, eps)` 为例，donation 前后的对照如下（示意图，不是真实的 dump）：

```text
donation 前:泛函化的结果——先 clone 再原地写(示意图,非真实 dump)
  %x_cl = call_function[aten.clone.default](%x)         # 防御性拷贝 1
  %r_cl = call_function[aten.clone.default](%residual)  # 防御性拷贝 2
  %kern = call_function[triton_fused_add_rms_norm_](%x_cl, %r_cl, %w, %eps)
  #       ↑ 原地写 %x_cl 与 %r_cl,原 %x %residual 得以保全
  return (%x_cl, %r_cl)
  ── 防御性 clone 2 个 · 每层多出 2 份 hidden 大小的显存流量

donation 后:已证明 %x 与 %residual 没有后继使用者(示意图)
  %kern = call_function[triton_fused_add_rms_norm_](%x, %residual, %w, %eps)
  #       ↑ 原地写回捐赠的缓冲区,输出直接复用输入的内存
  return (%x, %residual)
  ── 防御性 clone 0 个 · 没有额外流量,等价于手写 fused kernel 加缓冲区复用
```

这四个阶段的关系如下图所示：

```mermaid
flowchart LR
  classDef vllm fill:#DBEAFE,stroke:#3B82F6,color:#1E3A8A
  classDef torch fill:#FEF3C7,stroke:#F59E0B,color:#78350F
  classDef artifact fill:#D1FAE5,stroke:#10B981,color:#064E3B
  classDef ext fill:#E5E7EB,stroke:#6B7280,color:#374151
  classDef danger fill:#FEE2E2,stroke:#EF4444,color:#7F1D1D

  A([模型层调用 maybe_inplace<br/>声明激活可以捐赠]):::vllm ==> B[pre-grad pass<br/>VllmIRInplaceFunctionalizationPass]:::vllm
  B --> C{激活在这个 op 之后<br/>还有使用者吗}:::vllm
  C -- 有 --> D[编译期报错<br/>donation 不成立]:::danger
  C -- 没有 --> E[记录 donated_input_ids<br/>改写为 default overload]:::vllm
  E --> F[AOTAutograd<br/>标准泛函化]:::torch
  F --> G[VllmIRLoweringPass<br/>dispatch 选出 inplace impl<br/>func_impl_fn 插入 clone]:::vllm
  G --> H[UnsafeCloneEliminationPass<br/>三项检查通过后删除 clone]:::vllm
  H --> I[FixFunctionalizationPass<br/>固定顺序收尾]:::vllm
  I --> J([Inductor 代码生成<br/>inplace kernel 直接写捐赠的缓冲区]):::artifact
  J -.-> K([serve 期重放<br/>没有拷贝,没有 Python 编排]):::ext
```

## 对上游的补丁：`env_override` 与 `FALLBACK_ALLOW_LIST`

vLLM 与 PyTorch 之间的边界不仅划在算子上，也划在运行时补丁上。`vllm/env_override.py` 在 import vllm 的时候（也就是进程初始化的时候，入口是 `vllm/__init__.py:14`）开始工作：它设置若干环境变量，并且对 Inductor 和 dynamo 的内部函数打一组受版本条件限制的 monkey-patch（运行时补丁）。结果是得到一个对 vLLM 的用法恰好可用的上游运行时；这些补丁随 import 在整个进程生命周期内保持有效。

把全书对上游的侵入方式排成一列，可以看到它们分成两级。命题 P4（最小侵入上游：把对 torch 和 Inductor 上游的侵入分级记录；配置钩子可以直接使用，私有 API 的补丁必须带有版本条件和移除条件，能推回上游的就换成官方入口）用颜色标记这两级。白色的一级是配置钩子：使用上游公开承诺的扩展点，不改动任何内部函数。本章决定 d 就是一个例子，`direct_register_custom_op` 只用 `torch.library` 的公开原语（`lib.define`、`lib.impl`、`lib._register_fake`）完成注册；第 8 章将要讲到的两个 Inductor config 键也属于这一级。红色的一级是 monkey-patch：替换上游模块的内部函数，torch 一升级就可能失效。`env_override.py` 是这一级补丁集中的地方。这些补丁逐条列出如下，每条说明解决什么问题、对应哪个上游 PR、什么时候可以移除（各补丁的行号见章末索引）：

| 补丁 | 解决的问题 | 上游修复与移除条件 |
|---|---|---|
| `memory_plan_reuse` | torch 2.9 的 `PythonWrapperCodegen` 在多个 piece 输出的场景下内存规划出错，补丁换掉它 | 上游修复见 pytorch#165514 |
| `get_graph_partition_signature` | Inductor 分区与 attention-nvfp4 量化融合的冲突 | 上游修复见 pytorch#165815 |
| `Scheduler.should_partition` | `unified_attention_with_output` 这类带原地修改的 splitting op 会触发 Inductor 的 `origin_node` 断言；补丁为这类 splitting op 绕开该断言，由 vLLM 自己的分区函数决定分区 | 补丁经 `_update_scheduler_patched` 注入 |
| `get_raw_stream` | `compile_sizes>1` 时 Inductor autotune 调用了未定义的 `get_raw_stream()` | 只打在 torch 2.9.0/2.9.1 上（vllm issue #30905） |
| `GraphCaptureOutput.get_runtime_env` | torch<2.12 的 AOT 路径漏收 builtins，transformers 的代码会触发 “Missing required external references” | 镜像上游 pytorch#177558；torch≥2.12 成为最低支持版之后可以移除 |
| `FxGraphCachePickler.dumps` | torch 2.10 序列化非标准布局的张量（如 blocked-layout 的预打包权重）时缓存失败 | 上游 mainline 已修（pytorch#176557）；这是给 2.10 用户的薄回填，弃用 2.10 后移除 |

与本章关系最密切的是 `FALLBACK_ALLOW_LIST`（fallback 白名单）的 fast-path 补丁（`vllm/env_override.py:793-858`），分三点说明。第一点是慢路径的代价：当 Inductor 遇到没有注册 lowering 的自定义算子（如 `vllm::all_reduce`）时，如果这个算子的 base_name 不在白名单里，`GraphLowering.call_function` 会走慢路径，对整个输入 IR 树做代价很高的字符串化日志；对深层的 TP/MoE 图，这会消耗数分钟的编译时间。第二点是补丁的做法：补丁把白名单换成一个只有一层的代理集合（代理类在 `:796`），让所有以 `vllm::`、`vllm_aiter::` 为前缀的算子在成员判断里恒为真（`:804-807`），一律进入 fast-path。第三点是其余行为不变：代理只接管成员判断这一件事，add、迭代和其余成员判断仍然委托给原集合（`:815-825`）。补丁的改动面因此最小，只修改开销大的那一步。

命题 P4 在这里表现为一种做法。补丁有现实的原因，上游的发版节奏跟不上 vLLM 的需要；但每个补丁都用版本条件限定范围，并且附上上游 PR 号和移除条件。PyTorch 官方博客已经提到，guard dropping、custom op 的 CUDA Graph 分区等能力正在进入上游。这些语义一旦被上游接纳，vLLM 一侧的补丁和私有机制就可以逐个移除。

## 两类算子的对照

| 维度 | 不透明自定义算子（opaque custom op） | 透明 IR 算子（transparent IR op） |
|---|---|---|
| 对编译器 | 内部不可见，只有 schema 之内的内容可见 | 可见，但保持为整块节点；最终被内联替换，内容全部参与编译，包括与两侧节点的融合 |
| 代表 | `unified_attention_with_output` | `vllm_ir::fused_add_rms_norm` |
| 注册 | `direct_register_custom_op` → `Library("vllm")` | `register_op` → `Library("vllm_ir")` |
| 编译期的结果 | 不进 Inductor，作为 splitting point 切图（第 6 章） | 整块节点保留到 post-grad，被 lowering 替换 |
| fake impl | no-op，dynamo 不查看内部 | 默认路由到 native 实现 |
| dispatch key | 平台 dispatch key（如 CUDA） | `CompositeExplicitAutograd`，拒绝 ATen 分解 |
| 可变参数 | `mutates_args=["output", ...]`，输出由调用方分配 | `maybe_inplace` overload，`mutates_args=activations` |
| 实现选择 | 静态：构建期选定 attention backend | 动态：`dispatch` 按 provider 优先级和 `supports_args` 选择 |
| 服务于 | CUDA Graph 的静态语义、后端可插拔 | pattern 融合、activation donation、平台实现可插拔 |

两类算子的区别可以归结为一点。不透明算子内部的复杂性不交给编译器。透明 IR 算子的内容交给编译器，但它何时被替换、与谁融合，由 vLLM 自己的 pass 决定。

## 小结

vLLM 把自定义算子分成两类。attention 注册为不透明自定义算子，内部对编译器不可见；它的输出由调用方分配并写进 `mutates_args`，图内零分配，便于 CUDA Graph 捕获；一个零元素张量构成的人为数据依赖，固定了 KV 写与 attention 的先后顺序。它的六个设计决定分成三对：决定可见范围（fake impl 不查看内部、运行时从 `ForwardContext` 取信息）、处理副作用（外部分配、人为依赖）、降低调用开销（reshape 外提、直接注册）。`vllm_ir` 算子拒绝 ATen 分解，整块保留到 lowering 替换；activation donation 用编译期的证明删除运行时的防御性 clone。本章的机制对应命题 P3（custom op 既是墙也是桥）、P2（不变量换性能）和 P6（平台与后端可插拔），并为第 10 章的融合流水线提供了可以匹配的整块节点。

## 参考资料

1. [vLLM design doc — torch.compile](https://docs.vllm.ai/en/latest/design/torch_compile/) — 与 0.27.1 源码一致
2. [vLLM design doc — fusions](https://docs.vllm.ai/en/latest/design/fusions/) — 与 0.27.1 源码一致
3. [vLLM blog — Introduction to torch.compile and How It Works with vLLM (2025-08-20)](https://vllm.ai/blog/2025-08-20-torch-compile) — 仅作背景叙述
4. [vLLM design doc — cuda_graphs](https://docs.vllm.ai/en/stable/design/cuda_graphs/) — 仅作背景叙述
5. [vLLM design doc — optimization_levels](https://docs.vllm.ai/en/latest/design/optimization_levels/) — 仅作背景叙述
6. [vLLM design doc — debug_vllm_compile](https://docs.vllm.ai/en/latest/design/debug_vllm_compile/) — 仅作背景叙述
7. [RFC issue #6378 — A Graph Optimization System in vLLM using torch.compile](https://github.com/vllm-project/vllm/issues/6378) — 仅作背景叙述
8. [PyTorch blog — PyTorch + vLLM](https://pytorch.org/blog/pytorch-vllm-%E2%99%A5%EF%B8%8F/) — 仅作背景叙述（上游化的趋势）
9. [v0.8.1 历史 torch_compile 设计文档](https://docs.vllm.ai/en/v0.8.1/design/v1/torch_compile.html) — 仅作背景叙述，用于对比演进过程

## 源码锚点索引

| 锚点 | 内容 |
|---|---|
| `vllm/model_executor/layers/attention/attention.py:488`（`Attention.forward`） | 不透明算子的调用侧：分配 output、reshape 外提、调用 op |
| `vllm/model_executor/layers/attention/attention.py:531`（`torch.empty`） | 输出由调用方分配 |
| `vllm/model_executor/layers/attention/attention.py:534-535` | reshape 移出 op 的 CPU 开销注释 |
| `vllm/model_executor/layers/attention/attention.py:775`（`unified_kv_cache_update`） | 返回 `key.new_empty(0)`（`:798`）制造数据依赖 |
| `vllm/model_executor/layers/attention/attention.py:817-846`（`unified_attention_with_output`） | 真实实现：`@eager_break_during_capture` + `get_attention_context` |
| `vllm/model_executor/layers/attention/attention.py:849-859`（`..._fake`） | no-op fake impl |
| `vllm/model_executor/layers/attention/attention.py:862-867` | 注册：`mutates_args=["output","output_block_scale"]` |
| `vllm/utils/torch_utils.py:901`（`direct_register_custom_op`） | 绕过 `torch.library.custom_op` 的 dispatch 开销 |
| `vllm/ir/op.py:21`（`vllm_ir_torch_lib`） | `Library("vllm_ir","FRAGMENT")` |
| `vllm/ir/op.py:155`（`IrOp`） | schema 推断、注册、拒绝分解（`:222`）；激活参数名约定（`:179-185`）与 `activation_indices`（`:192`） |
| `vllm/ir/op.py:327`（`dispatch`） | provider 优先级选择（hot path） |
| `vllm/ir/op.py:415`、`:429` | `set_default`（进程级）和 `set_priority`（作用域）设定 provider 优先级 |
| `vllm/ir/op.py:50`、`:368` | `_ENABLE_TORCH_WRAP` 关闭时 `__call__` 绕过 dispatch 直接调用（eager 快捷通道） |
| `vllm/ir/op.py:481`、`:500`（`IrOpInplace`、`IrOpInplaceOverload`） | `maybe_inplace` overload（`:515-517`，不做 clone `:536-539`） |
| `vllm/ir/op.py:542`（`IrOpImpl`） | `func_impl_fn`（`:650`）恢复函数语义；`uuid`（`:638`） |
| `vllm/ir/ops/layernorm.py:9`、`:43` | `rms_norm` 和 `fused_add_rms_norm` |
| `vllm/model_executor/layers/layernorm.py:88` | 模型侧调用 `maybe_inplace` |
| `vllm/compilation/backends.py:934`（`configure_post_pass`） | pre-grad 钩子注入（`:939`） |
| `vllm/compilation/passes/ir/inplace_functionalization.py:21` | donation 证明与 `donated_input_ids`（`:68-90`） |
| `vllm/compilation/passes/ir/lowering_pass.py:25`（`VllmIRLoweringPass`） | 模式注册（`:38-41`）、`lower_matched_op`（`:43`）与 `selected_impls`（`:54-55`）、`replace_by_example`（`:67-69`）、`uuid`（`:115`） |
| `vllm/compilation/passes/ir/clone_elimination.py:72`（`UnsafeCloneEliminationPass`） | 三项检查与 clone 删除：layout 保持（`:19-36`）、只写一次的分析（`:39-69`）、死值与捐赠名单（`:120-144`）；docstring 写明不做别名分析（`:74-81`） |
| `vllm/compilation/passes/pass_manager.py:123-138` | post-grad 的固定执行顺序 |
| `vllm/compilation/passes/inductor_pass.py:29-37` | `PassContext.donated_input_ids` |
| `vllm/__init__.py:14` | import vllm 即执行 env_override |
| `vllm/env_override.py:130` | 补丁 `memory_plan_reuse`（pytorch#165514） |
| `vllm/env_override.py:198` | 补丁 `get_graph_partition_signature`（pytorch#165815） |
| `vllm/env_override.py:360` | 补丁 `should_partition`（`:443` 经 `_update_scheduler_patched` 注入） |
| `vllm/env_override.py:468` | 补丁 `get_raw_stream`（issue #30905，仅 torch 2.9.0/2.9.1） |
| `vllm/env_override.py:582` | 补丁 `get_runtime_env`（pytorch#177558，torch≥2.12 可移除） |
| `vllm/env_override.py:606` | 补丁 `dumps`（pytorch#176557，弃用 2.10 后移除） |
| `vllm/env_override.py:793-858`（`FALLBACK_ALLOW_LIST`） | `vllm::*`、`vllm_aiter::*` 的 fast-path 代理（代理类 `:796`、恒真判断 `:804-807`、委托原集合 `:815-825`） |

