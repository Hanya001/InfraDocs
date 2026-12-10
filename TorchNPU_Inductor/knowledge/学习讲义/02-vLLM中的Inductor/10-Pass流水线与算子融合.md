# 第 10 章 Pass 流水线与算子融合：PostGradPassManager 与自定义 fusion

[第 9 章](09-逐range编译与Inductor对接.md)结束时，每个片段（piece，指[第 6 章](06-Piecewise切分.md)切分得到的一段子图）的图都已经带着一个编译区间送进了 Inductor。Inductor 是通用编译器，它不知道 vLLM 手里有一批为推理场景调过的融合算子，例如归一化接量化、激活接量化、注意力输出接量化；把相邻算子换成这些融合算子的工作只能由 vLLM 自己完成。本章讲 vLLM 怎样把这批图变换接进 Inductor 的编译过程。Inductor 在配置里留了一个钩子 `post_grad_custom_post_pass`，vLLM 在上面挂了一个管理器 `PostGradPassManager`。管理器按固定的顺序运行：先用模式匹配把相邻的算子替换成单个融合算子，哪些融合被启用由当前编译的 token 数区间决定；再把没有被替换掉的中间表示算子换成具体实现；最后去掉图的泛函化形态，以消除多余的防御性拷贝。这条流水线上每个成员的身份就是它自己源码的哈希值，代码一改，Inductor 的缓存自动失效，不需要任何人记得去升版本号。

这些变换的动机仍然是[第 1 章](01-为何推理服务需要torch-compile.md)给出的那条因果链：decode 是 CPU/launch bound 的，所以必须消除 Python 开销；消除 Python 开销要靠编译，编译的代价是启动时间，所以全部编译提前到启动期并缓存。融合在这条链上带来两方面的收益。一方面，它减少 kernel 的数量，也就减少了 launch 的次数，直接缓解 CPU 侧的瓶颈。另一方面，它省掉中间张量在显存中的往返：归一化、量化这类算子受显存带宽限制，少读写一次就少一份时延。模式匹配、按区间选择 pass、去泛函化这些分析全部发生在启动期，服务期的每一步不再为它们付出开销。

本章的输入是 AOTAutograd 泛函化之后的 post-grad FX 图，它经 Inductor 的 `post_grad_custom_post_pass` 钩子送达；管理器对它依次执行配置的融合 pass 和四个固定 pass；输出是一张融合算子直接原地写输入张量的 FX 图，随后进入 Inductor 的 post-grad lowering 和代码生成。`compile_fx` 内部的这段过程如下：

```text
torch.compile(model)
│
├─ dynamo 一次捕获 ─▶ 整图 FX(唯一符号维 num_tokens)
├─ 切分 ─▶ submod_0..N
│
├─ 全量预编译(片段 × range)
│    └─ compile_fx
│         ├─ AOTAutograd(泛函化 + shape 参数化)
│         │
│         ├─ post_grad pass 流水线 ◄== 本章(六步,range 门控)
│         │    ├─ ① 配置的融合 pass(逐个按区间门控)
│         │    ├─ ②⑤ PostCleanup:两遍清理
│         │    ├─ ③ VllmIRLowering ④ UnsafeCloneElimination
│         │    └─ ⑥ FixFunctionalization 永远排最后
│         │
│         └─ Inductor lowering / codegen ─▶ kernel
│
├─ 造外壳
└─ serve 期:查 range 执行
```

## 钩子、编译区间、两种 IR 形态与 uuid

**`post_grad_custom_post_pass`（后置自定义 pass 钩子）**是 Inductor 配置里的一个键，它允许在 AOTAutograd 之后、Inductor 后端编译之前对 FX 图做任意变换。vLLM 在 `VllmBackend` 六步流水线的第②步 `configure_post_pass`（`vllm/compilation/backends.py:934`）里把整个 pass 管理器写进这个键（`:971`）；同一个函数在 `:939` 处还向另一个键 `pre_grad_custom_pass` 注入了一个 pass。注入和调用的细节见[第 8 章](08-VllmBackend总编排.md)。Inductor 自己在 FX 图上运行的 post-grad pass 见 [06-FX图级优化-pass-模式匹配与算子分解](../01-Inductor编译器/06-FX图级优化-pass-模式匹配与算子分解.md)。

**`PassContext`（pass 上下文）与 `compile_range`（编译区间）**。`PassContext`（`vllm/compilation/passes/inductor_pass.py:29-54`）是一个线程级的全局状态，携带当前编译的 token 数区间 `compile_range` 和 `donated_input_ids`。它由 `CompilerManager.compile_context`（`backends.py:150-154`）在每次 Inductor 编译之前设置，见[第 9 章](09-逐range编译与Inductor对接.md)。`donated_input_ids` 是已捐赠的输入张量的编号集合，来自第 7 章的激活捐赠机制（activation donation），后面的 `UnsafeCloneEliminationPass` 要用它。

**`auto_functionalized`（自动泛函化形态）**是 AOTAutograd 把原地修改的算子改写成的纯函数等价形态：它返回一个元组，各个被改写的参数经 `operator.getitem` 取回。本章所有融合 pass 的替换结果都写成这个形态，见[第 7 章](07-自定义算子边界与vllm-ir.md)。

**vllm_ir 算子**是用 `Library("vllm_ir","FRAGMENT")` 注册的透明中间表示算子，例如 `rms_norm`。它们不接受 ATen 的分解，以整块节点的形态存活到 post-grad 阶段，是本章的 pattern 要匹配的节点，见第 7 章。

**pass 的 uuid（身份哈希）**。torch 的 custom graph pass 机制要求每个写进配置的 pass 提供一个 uuid。uuid 参与 Inductor `FxGraphCache` 的缓存键，uuid 一变，对应的缓存自动失效。vLLM 的编译缓存见[第 13 章](13-编译缓存与AOT.md)，Inductor 自己的缓存见 [17-端到端-编译流程回顾与完整追踪](../01-Inductor编译器/17-端到端-编译流程回顾与完整追踪.md)。

## 所有 pass 都运行在泛函化图上

`PostGradPassManager`（后置 pass 管理器，`vllm/compilation/passes/pass_manager.py:91`）的 docstring（`:98-103`）最后一句写明 "This way, all passes operate on a functionalized graph"，即所有 pass 都运行在泛函化图上。这是一条前提，它带来三个结果。

第一，在纯函数图上每个节点都是值语义，每个值只有唯一的定义，模式匹配简化为简单的子图同构，不需要做别名分析。第二，副作用已经被 `auto_functionalized` 显式表达出来，"删掉一个节点是否安全"可以由死代码消除（dead code elimination，下文写 DCE）机械地判定。第三，替换的结果同样写成 `auto_functionalized`，与 Inductor 后续的处理兼容。合起来的效果是自定义 pass 可以组合、可以分析：任何一个融合 pass 的加入或移除，都不需要重新审查其余 pass 的正确性。

## FixFunctionalization 去泛函化，并且必须排在最后

泛函化保证正确性的方式是拷贝。`auto_functionalized` 的每次调用都要为被改写的输入克隆一份新的缓冲，以保住原值；而 Inductor 的代码生成可以直接使用原地修改风格的图，也就是直接对输入张量原地写、不做克隆。所以流水线的最后一步 `FixFunctionalizationPass`（修复泛函化 pass，`vllm/compilation/passes/utility/fix_functionalization.py:19`）用一条很长的 if/elif 链（`:48-232`）把特定的融合算子去泛函化（defunctionalization），还原成原地调用的形态。

这一步的代价写在 docstring 里（`:22-24`）：此 pass 之后绝不能再运行 DCE。去泛函化之后，原地修改节点的返回值经常被丢弃，这些节点在 DCE 看来没有被使用，实际上承载着真正的计算。固定顺序把它排在最后一步，原因就在这里：它是流水线的终点，此后的图不能再做基于使用关系的分析。

这一步是命题 P2（不变量换性能：用一条编译期可以证明的不变量，换掉一类运行时的检查、拷贝或决策，并且在不变量被破坏时直接报错）在本章的体现。换掉的是每个融合算子每次调用中的一份隐藏的缓冲拷贝。decode 每秒几十步，每步几十层，这份拷贝乘上调用频率就是可观的显存带宽。它依赖的不变量是"FixFunctionalization 之后没有任何 pass 再修改这张图"。这条不变量不是靠全局分析保证的，而是由固定的执行顺序显式写死的。这是命题 P5（显式优于隐式：影响行为的决定写成代码里可以读到的事实，或者写成被违反时会报错的断言）在本章的第一处体现。vLLM 能这样做的前提是编译全部提前、图的形态全程受控（[第 5 章](05-Dynamo前端与一次捕获.md)）：图只编译一次、形态可以枚举，去掉这类运行时保护才是安全的。

## PostGradPassManager 的固定顺序

`PostGradPassManager` 的 `__call__`（`pass_manager.py:109-141`）按不可重排的顺序执行下面六步：

```python
# vllm/compilation/passes/pass_manager.py:113-141 (v0.27.1,节选)
        compile_range = get_pass_context().compile_range
        for pass_ in self.passes:                     # ① 配置的 pass(fusion 为主)
            if pass_.is_applicable_for_range(compile_range):
                pass_(graph)                          #    逐个按区间门控
            else:
                logger.debug("Skipping %s with compile range %s", ...)
        self.post_cleanup(graph)     # ② PostCleanup:先清理,免得死 IR op 被 lowering
        self.ir_lowering(graph)      # ③ VllmIRLowering:DCE 能正确处理 mutating ops
        self.clone_elimination(graph)  # ④ UnsafeCloneElimination
        self.post_cleanup(graph)     # ⑤ PostCleanup(lowering 之后再清一次)
        self.fix_functionalization(graph)  # ⑥ 永远最后
        VllmPatternMatcherPass.log_match_summary()   # 全局命中统计
```

第①步遍历配置的 pass 列表（以融合 pass 为主）。每个 pass 先经过 `is_applicable_for_range` 的区间判断，成立才对图执行，不成立就以 DEBUG 级别记录一条 `Skipping %s with compile range %s`，然后处理下一个。后面五步是四个固定的 pass，其中 `PostCleanupPass` 执行两次。`PostCleanupPass`（清理 pass，`vllm/compilation/passes/utility/post_cleanup.py:8`）做两件事：调用 torch 的 `stable_topological_sort`，再调用 `graph.eliminate_dead_code()`。需要它的原因是，模式匹配既不保证产出的图拓扑有序，也不保证图里没有死节点。

第②③④⑤步的先后关系由两处源码注释说明。第一遍 `post_cleanup` 排在 IR lowering 之前，注释是 "clean up fusion artifacts and make sure no dead IR ops are lowered"（`:121-122`）：先清掉模式匹配留下的残留，已经死掉的 vllm_ir 节点就不会被 lowering 展开。`ir_lowering` 排在第二遍 `post_cleanup` 之前，注释是 "so DCE can clean up lowered ops. DCE handles mutating ops correctly as well"（`:126-127`）：先做 lowering，后面的 DCE 才能清掉 lowering 之后变成死节点的部分，并且 DCE 能正确处理原地修改的算子。第③④步分别是 `VllmIRLoweringPass` 和 `UnsafeCloneEliminationPass`，即[第 7 章](07-自定义算子边界与vllm-ir.md)讲的 vllm_ir lowering 和激活捐赠的后半程，本章不重复。

```mermaid
flowchart LR
  classDef vllm fill:#DBEAFE,stroke:#3B82F6,color:#1E3A8A
  classDef torch fill:#FEF3C7,stroke:#F59E0B,color:#78350F
  classDef artifact fill:#D1FAE5,stroke:#10B981,color:#064E3B
  classDef danger fill:#FEE2E2,stroke:#EF4444,color:#7F1D1D

  A([泛函化 post-grad 图<br/>auto_functionalized 加整块 vllm_ir 节点]):::artifact
  B{每个融合 pass<br/>is_applicable_for_range<br/>对当前 range 是否成立}:::vllm
  C[执行该融合 pass<br/>模式匹配替换]:::vllm
  D[跳过 换下一个 pass]:::vllm
  E[② PostCleanup<br/>拓扑排序加 DCE]:::vllm
  F[③ VllmIRLowering]:::vllm
  G[④ UnsafeCloneElimination]:::vllm
  H[⑤ PostCleanup]:::vllm
  I[⑥ FixFunctionalization<br/>去泛函化 此后不能运行 DCE]:::danger
  J([原地修改风格的图<br/>交 Inductor 后端编译]):::torch

  A ==> B
  B -- 是 --> C --> B
  B -- 否 --> D --> B
  B ==> E --> F --> G --> H --> I --> J
```

每一步要处理的对象如下。第②步处理的是模式匹配留下的死节点。第③步处理的是幸存的整块 vllm_ir 节点。第④步处理的是 lowering 在插入就地实现时带进来的防御性 clone。第⑤步处理的是 lowering 之后新产生的死节点。第⑥步的输入是 `auto_functionalized` 形态的融合算子。

### `configure` 对配置的 pass 的排序

`configure`（`pass_manager.py:143-224`）负责"配置的 pass"这一段：按 `pass_config` 的各个开关和平台条件组装 `self.passes` 列表，并实例化四个固定 pass（`:221-228`）。pass 的导入也按平台分组（`:21-57`，ROCm/aiter、CUDA、XPU 各有一个 import 块）。列表的顺序是有意安排的，原则只有一条：更特异的 pattern 先运行。具体有下面几处（`:169-183`、`:197-219`）：

- `RocmAiterTritonAddRMSNormPadFusionPass` 排在 AR+RMS（all-reduce 接 RMSNorm 的融合）之前。两者都匹配 `fused_add_rms_norm`，带 padding 的这个更特异的版本必须先匹配。
- `AllReduceFusionPass` 排在 `RMSNormReshapeFusionPass` 之前，让 AR+RMS 先匹配，然后由 reshape 前移把剩下的 RMSNorm 暴露给 RMS+Quant 的 pattern。
- `SplitCoalescingPass` 与 `ScatterSplitReplacementPass` 成对地排在 QkNormRopeKvCache 与 RopeKVCache 之前，`SplitCoalescingPass` 还单独排在 QKNormRoPE 之前。先把 split 和 getitem 产生的零散结果合并起来，RoPE 系列的 pattern 才能匹配上。

六步层面的顺序（先在泛函化图上匹配替换，清理之后再 lowering，去泛函化永远在最后）由前面两节的设计理由决定：泛函化让匹配可以分析，FixFunctionalization 之后不能运行 DCE，所以它必须放在最后。

用户通过 `inductor_compile_config` 传入的 `post_grad_custom_post_pass` 如果不是管理器本身，会被 `add` 追加到列表的尾部、`FixFunctionalization` 之前（注入处的约束见 `backends.py:955-969`）。这样自定义 pass 和内置 pass 走同一个区间判断循环和同一个固定顺序。

## uuid 怎样进入 Inductor 缓存键

pass 的身份就是它的内容，这是命题 P5 在本章的第二处体现。`InductorPass`（vLLM 的 pass 基类）的 `uuid`（`vllm/compilation/passes/inductor_pass.py:72-79`）默认是 `hash_source(self)`（`:81-97`）：对 pass 类调用 `inspect.getsource`，再对源码取 sha256（`_hash_source_cached`，`:57-63`，经 `functools.cache` 每个类型只计算一次）。pass 源码的任何一行被修改，uuid 就会变，Inductor 缓存随之失效，不需要版本号，也不需要维护变更记录。

单 pass 之上还有两层。融合 pass 扩大了哈希的范围：`VllmFusionPatternMatcherPass.uuid`（`vllm/compilation/passes/vllm_inductor_pass.py:319-323`）把所有已注册的 pattern 类的类型一并哈希，新增一个 pattern 等同于修改了 pass 的内容，缓存同样失效。管理器再包一层：`PostGradPassManager.uuid`（`pass_manager.py:230-252`）把 `pass_config.compute_hash()`、列表中每个 pass 的 uuid、四个固定 pass 的 uuid（`post_cleanup` 计两次）和 `str(compile_range)` 组成一个字典，再对字典取 sha256。把 `compile_range` 也纳入的注释（`:248-249`）写得很直接：这样 Inductor 会为新的动态编译区间重新编译。这和第 9 章的逐 range 编译是一致的：range 决定 pass 集合，pass 集合和 range 一起决定身份。最后得到的 sha256 字符串经 `backends.py:971` 进入 Inductor 配置，成为 `FxGraphCache` 缓存键的一部分。`backends.py:865-867` 的注释解释了管理器为什么不能放进 `CompilationConfig` 的序列化内容：uuid 必须在每次执行时计算，不能作为一个静态值携带。这一点也可以看作命题 P1（compile once, run forever：只编译一次，之后一直运行编译产物）对缓存键的要求。

## `is_applicable_for_range`：按编译区间选择 pass

命题 P7（shape 是推理编译的核心矛盾）说的是：推理的形状逐步变化，而编译的最优条件是形状静态。这条矛盾在本章的表现是，最优的融合组合随形状变化。同一份子图，小 batch 的 decode 受带宽限制，融合的收益很大；大 batch 的 prefill 受计算限制，拆成两个各自调优的 kernel 反而更快。vLLM 的做法是让每个 pass 自己声明适用的区间，这种做法叫区间门控（range gating）：同一个片段在不同的 range 下运行不同的 pass 集合，产出不同的编译产物。

参与判断的 `compile_range` 来自 `PassContext.compile_range`，由 `CompilerManager.compile_context` 设置（`backends.py:150`、`:309`）。`is_applicable_for_range`（`inductor_pass.py:110-111`）默认恒为 True，少数 pass 覆写它：

- `RopeKVCacheFusionPass`（`vllm/compilation/passes/fusion/rope_kvcache_fusion.py:461-465`）返回 `compile_range.end <= self.max_token_num`。源码注释给出的理由是，这个融合对小 batch 的 decode 收益最大；大 batch（prefill）是 compute bound，拆成两个分别调优的 kernel 更好。
- `QkNormRopeKvCacheFusionPass`（`qk_norm_rope_kvcache_fusion.py:488`）和 `AllReduceFusionPass`（`allreduce_rms_fusion.py:1134`，ROCm 版 `:1636`）是同一判据的变体，后者还叠加了对 disabled 状态的检查。
- `SequenceParallelismPass`（`sequence_parallelism.py:592-618`）的方向相反：`compile_range.start >= self.min_token_num`。序列并行只在 batch 足够大、通信开销被摊薄时才划算。它同时断言整图编译（`use_inductor_graph_partition or not splitting_ops`），因为 allgather 和 reduce-scatter 的融合不能跨片段边界。`AsyncTPPass`（`collective_fusion.py:976-983`）有同样的整图断言。
- `AddRMSNormFusionPass`（`add_rms_fusion.py:140`，pattern 在 `:17`）是一个不看 range 的例子。它只在 Transformers modeling backend 下启用（`pass_manager.py:146-167`），把 Hugging Face 风格的 add 加 norm 改写成 vllm_ir 节点，让后面的融合 pass 有可以匹配的节点。

第 9 章讲过同一个片段会被多个 range 各编译一份。不同 range 通过的区间判断不同，uuid 也不同，结果自然落在不同的缓存条目里。

shape 的矛盾在这里没有被消除。它的处理方式是按区间分别对待：每个区间有自己的 pass 集合，也就有自己的优化组合。

## 模式匹配框架：`VllmPatternReplacement` 与 `VllmFusionPatternMatcherPass`

这个框架要解决的问题是：几十个融合机会，怎样用一套统一的写法表达出来，既能被 torch 的模式匹配器识别，又不需要把"图里实际出现的形态"和"融合之后的形态"在两处各写一遍。它把这件事拆成三部分：注册哪些 pattern、怎样匹配、命中之后怎样替换。框架的输入是 `VllmPatternReplacement` 子类提供的 pattern（模式，待匹配的子图）闭包、replacement（替换体，替换后的子图）闭包和示例输入；处理过程是在 fake mode 下把两侧各 trace 成 FX 子图，交给 torch 的 `register_replacement` 建成匹配规则；输出是注册进 `PatternMatcherPass` 的规则集，pass 的 `__call__` 调用 `pm_pass.apply(graph)` 一次性完成全图的匹配和替换，命中数累加到全局的 match_table（命中统计表）。torch 的模式匹配引擎见 [06-FX图级优化-pass-模式匹配与算子分解](../01-Inductor编译器/06-FX图级优化-pass-模式匹配与算子分解.md)。

**注册哪些 pattern。** 每个融合机会是一个 `VllmPatternReplacement`（模式替换对，`vllm_inductor_pass.py:197-249`）的子类。pattern 和 replacement 是两个 property 闭包，源码注释说明这是受 bound method tracing 限制而采取的做法。`get_inputs` 提供示例张量；一组 `empty_bf16`、`empty_fp32` 这样的静态 helper 把张量的设备绑定到当前平台的 `device_type`，所以平台可插拔在 pattern 这一层就已经生效。平台可插拔是命题 P6（平台与后端可插拔：平台、后端、算子实现三层各自可以替换，主流水线不依赖具体是哪一层实现）。

**怎样匹配。** `VllmFusionPatternMatcherPass`（融合模式匹配 pass 的基类，`vllm_inductor_pass.py:296-335`）的 `register`（`:308-317`）在 `enable_fake_mode`（`inductor_pass.py:133-146`）下工作。pattern 和 replacement 是闭包形式的普通 Python 函数，它们在没有一张真实张量的环境里被 trace 成图，示例输入只提供形状。trace 出的子图还要经过 `_trace_fn`（`:325-330`）的处理：只 trace 前向，把 view 统一改写成 reshape，删掉恒等的 permute。框架另外提供 `fold_consecutive_reshapes`（`:258-282`）来折叠 `reshape(a,b).reshape(c,d)` 这样的 reshape 链。这一步处理是匹配能够发生的前提：真实编译图里的 view 已经被统一成 reshape，恒等的 permute 也已经被删除，pattern 如果保持原始写法就永远匹配不上。处理过的两侧交给 torch 的 `register_replacement` 建成规则。

**命中之后怎样替换。** 匹配和替换共用同一套算子描述，由 `MatcherCustomOp`（`vllm/compilation/passes/fusion/matcher_utils.py:52-83`）提供。同一个 matcher 对象被 pattern 和 replacement 两侧共用，构造时按 `enabled`（`:59`）在两个 forward 之间选一个：`forward_native` 产生未融合的 aten 算子序列，这是匹配侧，也就是图里实际出现的形态；`forward_custom` 产生融合后的 custom op 形态，即经 `auto_functionalized` 包装的 `_C.*` 算子。`enabled` 由算子自己按平台和配置判断，例如 `MatcherQuantFP8` 按 `QuantKey` 查表，分发到 `_C.static_scaled_fp8_quant`、`_C.per_token_group_fp8_quant` 等（`matcher_utils.py:307`），`MatcherSiluAndMul` 的 `enabled` 判定在 `:458`。匹配侧和替换侧因此来自同一处代码，修改一处，两侧同时变化。

```mermaid
flowchart LR
  classDef vllm fill:#DBEAFE,stroke:#3B82F6,color:#1E3A8A
  classDef torch fill:#FEF3C7,stroke:#F59E0B,color:#78350F
  classDef artifact fill:#D1FAE5,stroke:#10B981,color:#064E3B

  A([VllmPatternReplacement 子类<br/>pattern 与 replacement 闭包来自同一处]):::vllm ==> B[register 在 fake mode 下<br/>把两侧各 trace 成 FX 子图]:::vllm
  B --> C[_trace_fn 处理<br/>view 改 reshape 删恒等 permute]:::vllm
  C ==> D[torch register_replacement<br/>建成匹配规则]:::torch
  E{MatcherCustomOp<br/>按平台与配置选 enabled}:::vllm
  E -- forward_native --> F[pattern 侧<br/>未融合的 aten 序列]:::vllm
  E -- forward_custom --> G[replacement 侧<br/>融合后 custom op 形态]:::artifact
  D ==> H[__call__ 时 pm_pass.apply<br/>全图一次性匹配替换]:::vllm
  H ==> I([match_table 命中统计<br/>log_match_summary 汇总]):::artifact
```

框架提供了几种观察融合是否发生的手段。`match_table` 是类一级的计数表（`vllm_inductor_pass.py:104`），`__call__` 每执行一次就累加一次，`log_match_summary`（`:120`）在管理器的末尾汇总，`get_match_table`（`:90-92`）供外部读取当前的统计，[第 15 章](15-动手实践与调试.md)的调试直接使用它们。开启了 `debug_dump_path` 时，`dump_patterns`（`:125`）用 torch 的 `PatternPrettyPrinter` 把每个 pattern 反向导出成可读的 `patterns.<PassName>.<i>.py` 文件。每个 pass 都经 `time_and_log`（`:60-79`）包装，它在 pass 执行前后各导出一次图，并记录耗时；图的导出交给 depyf 处理。这些手段回答的是同一个问题：融合有没有发生，发生在哪里。

## 融合 pass 清单

下表是 `configure` 可能启用的主要 pass。是否启用由平台和 `pass_config` 的开关决定。

| Pass | 替换的内容 | 作用 |
|---|---|---|
| `AddRMSNormFusionPass`（`add_rms_fusion.py:140`） | Hugging Face 风格的 add 加 norm 替换为 `vllm_ir.fused_add_rms_norm` | 为后面的融合提供可匹配的节点（仅 Transformers backend） |
| `RMSNormReshapeFusionPass`（`add_rms_fusion.py:152`） | 把输出的 reshape 前移到 RMSNorm 之前 | 让剩下的 norm 能被 RMS+Quant 匹配 |
| `RMSNormQuantFusionPass`（`rms_quant_fusion.py:613`） | `rms_norm` 或 `fused_add_rms_norm` 接 static、per-token 或 group quant，替换为 `_C.*` 融合算子 | 归一化加量化只读写一次显存 |
| `ActivationQuantFusionPass`（`act_quant_fusion.py:283`） | `silu_and_mul` 接 FP8、NVFP4 或 block quant | 激活加量化合并 |
| `AttnQuantFusionPass` / `MLAAttnQuantFusionPass`（`attn_quant_fusion.py:362` / `mla_attn_quant_fusion.py:574`） | 注意力输出接 quant | 量化并入 attention 的边界 |
| `QKNormRoPEFusionPass`（`qk_norm_rope_fusion.py:197`） | Q、K 的 RMSNorm 加 RoPE 替换为 `fused_qk_norm_rope` | QK 的预处理一次完成 |
| `QkNormRopeKvCacheFusionPass`（`qk_norm_rope_kvcache_fusion.py:415`，区间判断 `:488`） | QK norm、RoPE、KV 写入和 quant | attention 之前的整段合并 |
| `RopeKVCacheFusionPass`（`rope_kvcache_fusion.py:412`，区间判断 `:461`） | RoPE 接 KV cache 写入 | 只用于 decode（小 range） |
| `MLARoPEKVCacheCatFusionPass`（`mla_rope_kvcache_cat_fusion.py:240`） | MLA 的 RoPE 接 KV cat | MLA 吸收式路径 |
| `AllReduceFusionPass`（`allreduce_rms_fusion.py:992`，区间判断 `:1134`） | all-reduce 接 norm（可再接 quant） | TP 通信与 norm 重叠 |
| `SequenceParallelismPass`（`sequence_parallelism.py:498`，区间判断 `:592`） | all-gather 或 reduce-scatter 接 norm 或 quant | 大 batch 下摊薄通信开销 |
| `AsyncTPPass`（`collective_fusion.py:900`，断言 `:976`） | GEMM 接 collective | 异步 TP，要求整图编译 |
| `RocmAiter*` 系列（`rocm_aiter_fusion.py` 等） | 上面各类融合在 aiter 中的实现 | ROCm 专用的 kernel |

## 例子：RMSNorm 接 per-token-group FP8 quant

以 `RMSNormGroupQuantPattern`（`rms_quant_fusion.py:395`）为例，走完从 pattern 定义到单个 kernel 的全过程。

**第一步，注册一组 pattern。** `RMSNormQuantFusionPass.__init__`（`:619-671`）在 `@enable_fake_mode` 下批量构造 pattern：取 ε ∈ {1e-5, 1e-6}、group_size ∈ {128, 64}、col_major、e8m0、tma_aligned 的全组合，再加上 static 与 dynamic-per-token 四族，一次注册数十个 pattern。`fused_add` 的一族有意先注册，源码注释是 "as the latter is a subset of the former"（`:627-628`）：先匹配更特异的形态，防止子集形态占掉融合机会。

**第二步，pattern 闭包。** 待匹配的子图就是模型里实际出现的形态，归一化和量化是两个节点：

```python
# vllm/compilation/passes/fusion/rms_quant_fusion.py:423-449 (v0.27.1,节选)
        def pattern(input, weight, scale):
            result_rms = vllm.ir.ops.rms_norm(input, weight, self.epsilon)
            result = torch.empty(result_rms.shape, device=result_rms.device,
                                 dtype=self.quant_matcher.quant_key.dtype)
            fp8_min, fp8_max = get_fp8_min_max()
            _, result, scale = auto_functionalized(
                self.quant_matcher.QUANT_OP,   # _C.per_token_group_fp8_quant
                input=result_rms, output_q=result, output_s=scale,
                group_size=..., eps=1e-10, fp8_min=fp8_min, fp8_max=fp8_max,
            )
            return result, scale
```

```text
【pattern:待匹配的子图】归一化与量化是两个节点(示意图,非真实 dump)
   input ──┐
   weight ─┴─► vllm_ir.rms_norm(x, w, eps)
                    │  result_rms —— bf16 中间张量,整份写显存再读回
                    ▼
              auto_functionalized(_C.per_token_group_fp8_quant)
                    │
                    ▼  result(fp8) + scale(f32)

【replacement:替换后的子图】合并为一个融合节点
   input ──┐
   weight ─┴─► auto_functionalized(_C.rms_norm_per_block_quant)
   scale ──┘         │
                    ▼  result(fp8) + scale(f32) —— 中间值只存在于寄存器里
```

**第三步，匹配之前的清理和匹配。** 匹配能否发生，先看图里有没有多余的节点。`NoOpEliminationPass`（无操作消除 pass，`vllm/compilation/passes/utility/noop_elimination.py:18`）的 docstring 写明 "It is required for RMSNorm-quant fusion to work properly"：`apply_fp8_linear` 在二维输入的情形下会多插入一个多余的 reshape，不删掉它 pattern 就对不上。这个 pass 折叠 reshape 链，删除恒等的 reshape 和 slice，化简 slice_scatter；比较维度时使用 `statically_known_true`（`:124`），以支持 SymInt。之后 `patterns.apply(graph)` 逐个 pattern 匹配。命中之后还要通过一项 extra_check（额外校验）`_rms_input_weight_dtype_match`（`rms_quant_fusion.py:47-60`）。匹配只看结构，dtype 这类取值上的约束由这个回调检查，防止在混合精度下误融合。

**第四步，其余节点的处理与最后几步。** 没有被任何 pattern 命中的 `vllm_ir.rms_norm`（例如某一层后面接的不是量化而是别的算子）由 `VllmIRLoweringPass` 按第 7 章的方式选择实现并内联。两遍 `PostCleanup` 清掉替换留下的死节点。最后 `FixFunctionalization` 用 if/elif 链把命中的融合算子逐个去泛函化：经 `defunctionalize`（`fix_functionalization.py:257`）还原成原地调用，并把读取 getitem 结果的用户直接改为读取被写的参数。这条链（`:48-232`）覆盖旋转位置编码、`fused_add_rms_norm` 及其 `_static_fp8_quant` 变体、`rms_norm` 系列、`silu_and_mul` 和 `silu_and_mul_quant`、`fused_qk_norm_rope`、`fused_rope_*`。没有列入这条链的算子保持 `auto_functionalized` 形态，由 Inductor 自带的 reinplacing 处理。源码注释（`:90-94`）承认理想的方案是上游的 `auto_functionalization_v2`。vLLM 现在的处理方式与上游的官方入口之间的这个差距，就是命题 P4（最小侵入上游：对 torch 和 Inductor 的修改分成官方配置项、私有补丁、推动上游提供官方入口三级；私有补丁升级时就会失效，要记录版本条件和移除条件）所说的张力。

到这一步图交给 Inductor：原来两个（或三个）受显存带宽限制的 kernel 合成一个，归一化的结果不再写进显存。这类自定义 pass 的实测收益，vLLM 博客给出的数字是 SiLU+Quant 融合最高 +8%（Llama-3.1-405B FP8，8×MI300；这个数字来自博客而不是源码，只作为背景）。

## 小结

本章的结论有以下几条。

- 管理器按固定顺序执行六步：按区间选择融合 pass，清理，lowering，删除冗余 clone，再清理，去泛函化。
- 所有 pass 运行在泛函化图上，因此可以组合、可以分析。
- `FixFunctionalization` 排在最后，它之后不能运行 DCE，因为原地修改的节点看上去没有被使用。
- pass 的身份是它的源码的 sha256，修改代码就会让 Inductor 缓存自动失效。
- 区间门控按 shape 区间选择 pass 集合，同一个片段在不同的 range 下有不同的缓存条目。

这些机制对应四条命题。P5（身份和顺序都是显式的）和 P7（按 range 处理 shape 矛盾）是本章主要服务的两条；P2 落实在去泛函化上，用不变量换掉拷贝；P3（custom op 既是墙也是桥：算子边界划分编译器的掌控范围，编译器不必理解的部分是不透明的墙，应当利用的融合机会是可以匹配、可以替换的桥）在本章的体现是，vllm_ir 算子作为桥在这里被 pattern 匹配，替换成了融合算子。

## 参考资料

1. [vLLM design doc — torch.compile](https://docs.vllm.ai/en/latest/design/torch_compile/) — 仅作背景叙述
2. [vLLM design doc — fusions](https://docs.vllm.ai/en/latest/design/fusions/) — 仅作背景叙述
3. [vLLM design doc — optimization_levels](https://docs.vllm.ai/en/latest/design/optimization_levels/) — 仅作背景叙述
4. [vLLM design doc — debug_vllm_compile](https://docs.vllm.ai/en/latest/design/debug_vllm_compile/) — 仅作背景叙述（pattern 导出与 match table 的用法）
5. [vLLM blog — Introduction to torch.compile and How It Works with vLLM (2025-08-20)](https://vllm.ai/blog/2025-08-20-torch-compile) — 仅作背景叙述（SiLU+Quant 融合最高 +8%，Llama-3.1-405B FP8，8×MI300）
6. [RFC issue #6378 — A Graph Optimization System in vLLM using torch.compile](https://github.com/vllm-project/vllm/issues/6378) — 仅作背景叙述
7. [PyTorch blog — PyTorch + vLLM](https://pytorch.org/blog/pytorch-vllm-%E2%99%A5%EF%B8%8F/) — 仅作背景叙述（这些能力在上游逐步提供的趋势）
8. [vLLM design doc — cuda_graphs](https://docs.vllm.ai/en/stable/design/cuda_graphs/) — 仅作背景叙述
9. [v0.8.1 历史 torch_compile 设计文档](https://docs.vllm.ai/en/v0.8.1/design/v1/torch_compile.html) — 仅作背景叙述（用于对比演进过程）

## 源码锚点索引

| 锚点 | 内容 |
|---|---|
| `vllm/compilation/passes/pass_manager.py:91`（`PostGradPassManager`） | 固定顺序的管理器，挂在 post_grad 钩子上 |
| `vllm/compilation/passes/pass_manager.py:98-103`（docstring） | "all passes operate on a functionalized graph" |
| `vllm/compilation/passes/pass_manager.py:109-141`（`__call__`） | 六步固定顺序和 range 判断循环；②③④⑤ 先后顺序的理由在注释 `:121-122`、`:126-127` |
| `vllm/compilation/passes/pass_manager.py:143-224`（`configure`） | 按平台分组的导入（`:21-57`，ROCm/aiter、CUDA、XPU 各自的 import 块）和有意安排的 pass 顺序（`:169-183`、`:197-219`） |
| `vllm/compilation/passes/pass_manager.py:221-228` | 四个固定 pass 的实例化；用户自定义的 pass 经 `add` 追加在 `FixFunctionalization` 之前（注入处的约束 `backends.py:955-969`） |
| `vllm/compilation/passes/pass_manager.py:230-252`（`uuid`） | `pass_config` 的哈希、全部 pass 的 uuid、`str(compile_range)` |
| `vllm/compilation/passes/pass_manager.py:146-167` | `AddRMSNormFusionPass` 只在 Transformers backend 下启用 |
| `vllm/compilation/passes/inductor_pass.py:29-54`（`PassContext`） | `compile_range` 和 `donated_input_ids` 的线程级上下文 |
| `vllm/compilation/passes/inductor_pass.py:57-97` | `_hash_source_cached`、`hash_source`：源码的 sha256 |
| `vllm/compilation/passes/inductor_pass.py:110-111`（`is_applicable_for_range`） | 默认 True 的区间判断 |
| `vllm/compilation/passes/inductor_pass.py:133-146`（`enable_fake_mode`） | 没有真实张量的 pattern trace |
| `vllm/compilation/passes/vllm_inductor_pass.py:60-79`（`time_and_log`） | pass 前后各导出一次图，并记录耗时 |
| `vllm/compilation/passes/vllm_inductor_pass.py:95-190`（`VllmPatternMatcherPass`） | `get_match_table`（`:90-92`）、`match_table`（`:104`）、`log_match_summary`（`:120`）、`dump_patterns`（`:125`） |
| `vllm/compilation/passes/vllm_inductor_pass.py:197-249`（`VllmPatternReplacement`） | pattern 与 replacement 闭包，绑定平台的 helper |
| `vllm/compilation/passes/vllm_inductor_pass.py:258-282`（`fold_consecutive_reshapes`） | 折叠 `reshape(a,b).reshape(c,d)` 链 |
| `vllm/compilation/passes/vllm_inductor_pass.py:296-335`（`VllmFusionPatternMatcherPass`） | `register`（`:308-317`）、`uuid`（`:319`）、`_trace_fn`（`:325-330`，只 trace 前向、view 改写为 reshape、删除恒等 permute）、`__call__`（`:332-335`） |
| `vllm/compilation/passes/fusion/rms_quant_fusion.py:613-671`（`RMSNormQuantFusionPass`） | 注册的组合：ε × group_size × col_major × e8m0 × tma_aligned |
| `vllm/compilation/passes/fusion/rms_quant_fusion.py:395`（`RMSNormGroupQuantPattern`） | 本章的例子（pattern 在 `:423-449`） |
| `vllm/compilation/passes/fusion/rms_quant_fusion.py:47-60` | extra_check：dtype 匹配 |
| `vllm/compilation/passes/fusion/matcher_utils.py:52-83`（`MatcherCustomOp`） | 两种模式：`:59` 按 `enabled` 选择 forward |
| `vllm/compilation/passes/fusion/matcher_utils.py:307`、`:458` | `MatcherQuantFP8` 按 `QuantKey` 查表分发；`MatcherSiluAndMul` 的 `enabled` 判定 |
| `vllm/compilation/passes/utility/noop_elimination.py:18`（`NoOpEliminationPass`） | RMSNorm-quant 融合之前的清理；支持 SymInt（`:124`） |
| `vllm/compilation/passes/utility/post_cleanup.py:8`（`PostCleanupPass`） | `stable_topological_sort` 加 DCE |
| `vllm/compilation/passes/utility/fix_functionalization.py:19`（`FixFunctionalizationPass`） | 去泛函化；docstring 禁止之后的 DCE（`:22-24`）；链 `:48-232` 覆盖 `rotary_embedding`、`fused_add_rms_norm` 及其 `_static_fp8_quant` 变体、`rms_norm` 系列、`silu_and_mul`（含 `_quant`）、`fused_qk_norm_rope`、`fused_rope_*`；`defunctionalize`（`:257`）；关于 `auto_functionalization_v2` 的注释（`:90-94`） |
| `vllm/compilation/passes/fusion/rope_kvcache_fusion.py:461-465` | `compile_range.end <= max_token_num`（只用于 decode） |
| `vllm/compilation/passes/fusion/sequence_parallelism.py:592-618` | `start >= min_token_num` 和整图断言 |
| `vllm/compilation/passes/fusion/collective_fusion.py:976-983` | `AsyncTPPass` 的整图断言 |
| `vllm/compilation/passes/fusion/allreduce_rms_fusion.py:1134`、`qk_norm_rope_kvcache_fusion.py:488` | 同样形式的区间上限判断 |
| `vllm/compilation/passes/fusion/add_rms_fusion.py:140`（`AddRMSNormFusionPass`） | 只在 Transformers backend 下把 norm 改写成 vllm_ir 节点 |
| `vllm/compilation/backends.py:934`（`configure_post_pass`） | 钩子的注入（`:939` pre-grad、`:971` pass_manager） |
| `vllm/compilation/backends.py:150-154`（`compile_context`） | `pass_context(compile_range)` 的设置位置 |
| `vllm/compilation/backends.py:865-867` | 管理器不进入 `CompilationConfig` 序列化的原因 |

