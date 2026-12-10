# 02 代码地图：inductor 目录的文件与关键机制

本章回答的问题是：`torch/_inductor/` 目录下有哪些文件，每个文件负责什么，在编译管线里处在什么位置。它覆盖整条管线：从 Dynamo 和 AOTAutograd 交来的 FX GraphModule 开始，到 Inductor 交还给用户一个可执行的 Python callable 为止。正文分三层：先按功能分类列出文件，再走读几个贯穿管线的函数，最后逐项说明这些文件协同实现的机制。每个机制这里只讲它是什么、在哪个文件，内部细节用链接指向专门讲解的章节。

本章的内容依据以下资料。下文标注"论文第 X 节"的说法都出自第一份。

- PyTorch 2 论文（ASPLOS 2024）：*PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*，[PDF](https://docs.pytorch.org/assets/pytorch2-2.pdf)，[ACM](https://dl.acm.org/doi/10.1145/3620665.3640366)。
- TorchInductor 的原始设计帖：[TorchInductor: a PyTorch-native Compiler with Define-by-Run IR and Symbolic Shapes](https://dev-discuss.pytorch.org/t/torchinductor-a-pytorch-native-compiler-with-define-by-run-ir-and-symbolic-shapes/747)。
- 讨论 Inductor 文件结构的帖子：[Inductor file structure explanation](https://dev-discuss.pytorch.org/t/inductor-file-structure-explanation/1860)。
- PyTorch 2.0 的会议报告：[PyTorch 2.0: TorchInductor](https://www.youtube.com/watch?v=ppWKVg-VxmQ)。
- 编译原理部分参照的教材：Keith D. Cooper 和 Linda Torczon 的 *Engineering a Compiler*（第三版，下文简称 EaC3）。

## Inductor 的四项设计原则

PyTorch 2 论文（Section 4.1）提出了四项设计原则，`torch/_inductor/` 的文件组织可以对照这四项来理解。

| 原则 | 含义 |
|---|---|
| PyTorch Native | Inductor 的 IR 与 PyTorch eager 模式共享相似的抽象：张量的 strides 是暴露出来的，带别名（alias）的视图是常态，数据和元数据都可以原地修改。因此编译器的翻译层很薄 |
| Python First | Inductor 用 Python 实现。PyTorch 社区贡献的 Python 代码远多于 C++ 代码，Python 实现让 PyTorch 用户容易理解和修改 |
| Breadth First | Inductor 早期就专注于覆盖广泛的算子、硬件和优化，而不是只针对少数模型（例如 ResNet、BERT）。这也是 Inductor 优先支持训练的原因，训练比推理更难 |
| Reuse State-Of-The-Art Languages | Inductor 不发明自己的 kernel 语言，而是把 Triton（GPU）和 C++/OpenMP（CPU）作为输出语言。这样可以直接利用这些项目已有的优化，生成的代码 PyTorch 用户也读得懂 |

论文给出的实验数据是：TorchInductor 在 180 多个真实模型上取得 2.27 倍推理和 1.41 倍训练的几何平均加速，硬件为 NVIDIA A100 GPU。

## Inductor 管线与经典编译器结构的对应

### 为什么 Inductor 是多遍编译器

经典编译器采用"前端、中间表示、优化、后端"的多遍结构（EaC3 第 4 章 "Intermediate Representations"、第 7 章 "The Back End"、第 8 章 "Introduction to Optimization"）。多遍设计要达到的是关注点分离：每一遍只做一类工作，可以独立地设计、测试和替换。

PyTorch 的 eager 模式下，每个算子独立调度、独立执行，做不了跨算子的优化。Inductor 要把一段用户代码整体编译成少量融合的 kernel，这就需要一个多遍管线：先收集完整的计算图，再在全图上分析和优化，最后生成高效的目标代码。

Inductor 的各个阶段与经典编译器的结构有下面的对应关系。多遍编译、前端与后端、IR 这些基本概念在 [00-导览](00-导览-一个例子走完编译全流程.md) 中讲过。

```text
经典编译器              Inductor 管线
─────────              ──────────────
前端 (Frontend)    ←→  torch._dynamo（字节码追踪）
IR 构建            ←→  FX Graph + Define-by-Run IR
优化 (Optimizer)   ←→  fx_passes/ + Inlining + Fusion
指令选择 (ISel)     ←→  lowering.py（算子 → IR 原语）
调度 (Scheduling)  ←→  scheduler.py（依赖分析 + 融合 + 排序）
代码生成 (Codegen)  ←→  codegen/（Triton / C++ / CUTLASS ...）
```

下面的图把这条管线画成一条流程。`torch._dynamo` 对应前端，FX Graph 对应 IR 构建，`fx_passes/` 对应优化，`lowering.py` 对应指令选择，`scheduler.py` 对应调度，`codegen/triton.py` 和 `codegen/cpp.py` 对应代码生成。

```mermaid
graph LR
    D["torch._dynamo<br/>字节码追踪"] --> FX["FX Graph<br/>图 IR"]
    FX --> FP["fx_passes/<br/>图优化"]
    FP --> LOW["lowering.py<br/>算子到 IR 原语"]
    LOW --> SCH["scheduler.py<br/>融合与排序"]
    SCH --> TRITON["codegen/triton.py<br/>GPU kernel"]
    SCH --> CPP["codegen/cpp.py<br/>CPU kernel"]
```

### 各阶段对应的编译原理

下表列出 Inductor 每个阶段对应的编译原理知识领域、EaC3 的章节，以及两者的核心概念是怎样对应起来的。各阶段与教材章节更完整的对照见 [21-附录B](21-附录B-EngineeringACompiler对照与阅读笔记.md)。

| Inductor 阶段 | 编译原理领域 | EaC3 章节 | 核心概念映射 |
|---|---|---|---|
| Dynamo 追踪 | 程序分析与字节码解释 | Ch.6 "The Front End" | 字节码解释器加 guard 机制，相当于增量式的程序分析，保证编译结果在安全条件下正确 |
| FX Graph（IR） | 中间表示设计 | Ch.4 "Intermediate Representations" | FX Graph 是图 IR（有向无环图）；Inductor IR 是线性 IR 加闭包嵌套（Define-by-Run） |
| FX Passes（优化） | 优化理论 | Ch.8 "Introduction to Optimization"、Ch.9 "Scalar Optimizations" | 模式匹配相当于窥孔（peephole）优化；conv-bn 融合相当于常量折叠加算术简化 |
| Lowering | IR 翻译与指令选择 | Ch.4、Ch.10 "Instruction Selection" | 算子分解相当于基于树重写的指令选择；lowering 注册表相当于目标机器描述 |
| Scheduling | 指令调度与循环优化 | Ch.9、Ch.11 "Instruction Scheduling" | 融合相当于循环融合（loop fusion）；依赖分析相当于反依赖与真依赖分析；内存规划相当于生命周期分析 |
| Codegen | 代码生成与寄存器分配 | Ch.10、Ch.12 "Register Allocation" | Triton block 相当于基本块；CSE 相当于公共子表达式消除；wrapper 相当于过程抽象 |

### 三个贯穿始终的设计原则

下面三项原则出自编译教材，Inductor 的设计决策处处可以对照它们。读代码时可以用它们来预判一个设计的意图。

**抽象层次分离（Separation of Levels）。** EaC3 第 4 章强调编译器应在多个抽象层次上操作。Inductor 在三个层次上工作：FX Graph 是高层 IR，保留 PyTorch 的语义；Inductor IR 是低层 IR，暴露循环和索引；生成的 Triton 和 C++ 代码是目标层。每一层只做本层该做的事，避免跨层耦合。

**数据流分析驱动优化。** EaC3 第 8 章开篇指出优化必须建立在分析之上。Inductor 的融合决策依赖 `torch/_inductor/dependencies.py` 的依赖分析，由它判断两个节点能否安全合并；内存规划依赖 `torch/_inductor/memory.py` 的活跃性分析（liveness analysis）；CSE（公共子表达式消除）依赖表达式等价性分析。分析是优化的前提，不是优化本身。

**Phase Ordering 问题。** EaC3 第 8.5 节讨论优化 pass 的执行顺序这个经典难题：不同的 pass 之间可能互相创造或者破坏优化机会。Inductor 的 pass 执行顺序是靠经验调优确定的，例如算子分解（decomposition）在 lowering 之前，融合在调度阶段；执行顺序由 `torch/_inductor/compile_fx.py` 中的编排逻辑严格管理。

## Inductor 在 PyTorch 编译栈中的位置

从用户代码到可执行的 kernel，中间经过三个系统。Inductor 是其中最后一个，它接收 FX Graph，内部再分成六个步骤。

```text
用户 Python 代码
    │
    ▼
torch._dynamo          ── 字节码追踪，生成 FX Graph + Guards
    │
    ▼
AOTAutograd            ── 用 fake tensor 运行 eager autograd，
                          录制联合前向/反向图，用 min-cut 算法
                          拆分为独立的前向图和反向图，
                          优化重计算以减少内存占用
    │
    ▼
torch._inductor        ── 本目录：FX Graph → 优化 → 后端代码生成
    │
    ├── Decomposition  ── 算子分解（191 个分解，387 含重载）
    ├── FX Passes      ── 图级优化（融合、模式匹配、量化等）
    ├── Lowering       ── FX 算子 → Define-by-Run IR（含 Inlining）
    ├── Scheduler      ── IR 节点调度 + Fusion（贪心融合算法）
    ├── Codegen        ── IR → 目标后端代码（Triton / C++ / MPS 等）
    └── Runtime        ── 编译产物的运行时支撑
    │
    ▼
优化的可执行 Kernel（Triton GPU kernel / CPU C++ kernel / ...）
```

## 编译管线的数据流总览

上图里的六个步骤落实到具体文件之后，数据在编译过程中的形态变化如下。

```text
FX GraphModule（前向图，来自 Dynamo + AOTAutograd）
    │
    ▼  compile_fx.py (入口)
    │
    ▼  decomposition.py (算子分解：191 个分解，将复杂算子拆为简单组合)
    │
    ▼  fx_passes/ (图优化 Pass：模式匹配、attention 融合、conv-bn 融合等)
    │
    ▼  graph.py :: GraphLowering (FX Interpreter)
    │       └── lowering.py (逐算子翻译：433 个算子 → IR)
    │       └── 内联（inlining）：将逐元素操作的函数体复制到消费者中
    │
    ▼  ir.py (Define-by-Run Loop-Level IR：TensorBox/Buffer/Pointwise/Reduction)
    │       └── 54 个 ops.* 原语操作
    │       └── SymPy 符号形状
    │
    ▼  scheduler.py (调度 + 融合决策)
    │       └── can_fuse() / score_fusion() 贪心融合
    │       └── dependencies.py (依赖分析：MemoryDep/StarDep/WeakDep)
    │       └── memory.py (内存规划：生命周期分析 + 复用)
    │
    ▼  select_algorithm.py (Autotuning：为 GEMM/Conv 选择最优算法)
    │
    ▼  codegen/ (后端代码生成)
    │       ├── triton.py    → Triton GPU kernel (@pointwise/@reduction 装饰器)
    │       ├── cpp.py       → C++/OpenMP CPU kernel (向量化/非向量化两种变体)
    │       ├── cutlass/     → CUTLASS GEMM 模板 (Jinja + 手写 Triton 混合)
    │       ├── rocm/        → AMD Composable Kernel 模板
    │       └── wrapper.py   → Python/C++ wrapper 代码 + CUDA Graph 支持
    │
    ▼  output_code.py (编译产物封装：CompiledFxGraph)
    │
    ▼  可执行的 Python Callable
```

这张图里有三点需要先说明，后文还会展开。第一，算子分解这一步排在入口之后、FX 图优化之前，而分解表所在的 `decomposition.py` 在文件依赖关系里挂在 `GraphLowering` 之下。第二，lowering 阶段产出的是定义在 `ir.py` 里的 IR 节点，外加它在这一阶段做的内联（inlining）。第三，调度阶段同时完成依赖分析、融合和内存规划，autotuning 排在调度之后、代码生成之前。

## `torch/_inductor/` 下的文件分类

下面按功能把 `torch/_inductor/` 下的文件分为十三类，每一类先说明它在管线里的位置和输入输出，再逐个列出文件。表格里的路径都相对于 `torch/_inductor/`，子目录下的文件只写目录内的相对路径。"行数"一列给出文件的规模，只有部分文件标了行数。

### 编译入口与编排

这一层的输入是 Dynamo 和 AOTAutograd 产出的 `GraphModule`（一张 FX GraphModule 形式的前向图）和 `example_inputs`。`compile_fx_inner()` 的返回类型是 `OutputCode`，标准编译模式下返回的是 `CompiledFxGraph` 的实例。这一层的文件负责决定一次编译怎样进行：查找缓存、选择编译所在的进程、创建 lowering、触发调度和代码生成、做 CUDA Graph 封装。

| 文件 | 行数 | 职责 |
|---|---|---|
| `__init__.py` | ~30 | 模块入口。暴露 `compile()` 函数，它是 Inductor 对外的主 API，接受 FX GraphModule 和 `example_inputs`，返回优化后的 callable |
| `compile_fx.py` | ~3800 | 编译主流程的核心编排器，包含 `compile_fx_inner()`。它协调 FX pass 的执行、`GraphLowering` 的创建、AOT 编译、CUDA Graph 封装、缓存查找等 |
| `compile_fx_async.py` | ~450 | 异步编译版本。把编译任务提交到后台线程池，不阻塞主线程，适用于训练场景中让编译和计算重叠执行 |
| `compile_fx_ext.py` | ~750 | 扩展的编译功能。支持子图编译、自定义后端注册、region-based 编译（一部分图编译，另一部分用 eager 执行） |
| `compile_fx_subproc.py` | ~100 | 子进程编译。把编译过程放到独立子进程中执行，用来隔离编译环境的内存和状态 |
| `standalone_compile.py` | ~550 | 独立编译接口。支持 AOT 编译导出（`torch._export` 路径），生成可序列化的编译产物 `CompiledArtifact` |
| `subgraph_lowering.py` | ~220 | 子图 lowering。处理 region-based 编译中独立子图的 lowering 和代码生成 |

### FX 图优化（`fx_passes/`）

这一组 pass 在 lowering 之前运行，输入和输出都是 FX Graph：它们操作的是 FX Node 级别的图结构。按运行时机，`pre_grad.py` 里的 pass 最先执行，`joint_graph.py` 处理前向和反向的联合图，`post_grad.py` 在 AOTAutograd 把联合图拆成前向图和反向图之后执行。其余的文件各实现一项具体的优化。pass 的注册机制在 `pre_grad.py` 和 `post_grad.py` 里。三个阶段各包含哪些 pass、按什么顺序执行，见 [06-FX图级优化](06-FX图级优化-pass-模式匹配与算子分解.md)。

| 文件 | 职责 |
|---|---|
| `pre_grad.py` | 梯度计算之前的优化 pass 集合，包含 conv-bn 融合、split-cat 优化、normalization 优化、shape 传播等，是最先执行的一批 pass |
| `post_grad.py` | 梯度计算之后的优化 pass。在 AOTAutograd 分离出前向图和反向图之后，对反向图执行额外的优化 |
| `joint_graph.py` | 联合图优化，处理前向加反向的联合图上的优化机会 |
| `fuse_attention.py` | Scaled Dot-Product Attention（SDPA）融合。把手动实现的 attention 子图替换成高效的 `flash_attention` 或 `memory_efficient_attention` kernel |
| `efficient_conv_bn_eval.py` | 推理模式下的 conv 与 batchnorm 融合。利用结合律把 BN 的参数折叠进 conv 的权重，从而消除 BN 计算 |
| `binary_folding.py` | 二元算子（add、sub、mul）与矩阵乘法的融合。把逐元素（pointwise）操作折叠进 GEMM kernel，减少内存带宽开销 |
| `b2b_gemm.py` | Back-to-Back GEMM 融合。把 `(A @ B) @ C` 形式的连续矩阵乘法融合成单个优化过的 kernel |
| `pad_mm.py` | 矩阵乘法的 padding 优化。把尺寸没有对齐的 matmul 补齐到对齐的尺寸，提高 GEMM 效率 |
| `decompose_mem_bound_mm.py` | 分解受内存限制的 matmul。对小尺寸的 matmul，分解成逐元素操作可能比调用 GEMM 更快 |
| `group_batch_fusion.py` | 组批融合。把多个小算子合并成批量执行，提高 GPU 利用率 |
| `fusion_regions.py` | 融合区域识别。检测可融合的算子区域，供重叠调度（overlap scheduling）使用 |
| `ddp_fusion.py` | DDP 通信融合。合并分布式训练中的 allreduce 通信 |
| `fsdp.py` | FSDP 通信优化。针对 Fully Sharded Data Parallel 的 all_gather 和 reduce_scatter 做分桶优化 |
| `bucketing.py` | 通信操作分桶。把多个小的通信操作合并成大块通信，减少延迟 |
| `quantization.py` | 量化模式优化。处理量化和反量化相关的图模式 |
| `reinplace.py` | 原地操作转换。把 out-of-place 的操作转换成 in-place 的操作，节省内存 |
| `split_cat.py` | split/cat 模式优化。消除冗余的 split-cat 操作链 |
| `misc_patterns.py` | 杂项优化模式，收集了各种小规模的模式匹配优化 |
| `control_dependencies.py` | 控制依赖管理。为需要精确排序的操作（例如集合通信）插入显式的依赖 |
| `overlap_scheduling.py` | 重叠调度优化。让计算和通信重叠执行 |
| `overlap_preserving_bucketer.py` | 保持重叠的分桶器。在重叠调度中保证分桶策略正确 |
| `overlap_manual_scheduling.py` | 手动重叠调度。支持用户手动指定的重叠调度策略 |
| `micro_pipeline_tp.py` | 微流水线张量并行。支持 pipeline parallelism 中计算和通信的重叠 |
| `memory_estimator.py` | 内存估算。估算图节点的内存使用量 |
| `node_runtime_estimation.py` | 节点运行时估算。估算各节点的执行时间，辅助调度决策 |
| `graph_view.py` | 图视图。提供层次化的图结构视图，用于分析和调试 |
| `auto_chunker/` | 自动分块。把大的操作拆分成适合缓存的小块（tiling），提高内存局部性 |
| `serialized_patterns/` | 预序列化的模式匹配规则。包含 SDPA（28 种以上模式）、mm、bmm、addmm 的模式 |

### 图解释与 lowering

这一层的输入是经过前面的 pass 优化过的 FX GraphModule 和 `example_inputs`，输出是一张 Inductor IR 图，保存在 `GraphLowering` 对象的 `graph.operations` 和 `graph.buffers` 两个数据结构里。`graph.py` 负责逐个节点地解释 FX Graph，`lowering.py` 为每个 ATen 算子提供翻译成 IR 的函数，`decomposition.py` 在 lowering 之前把复杂算子拆成基础算子的组合。

| 文件 | 行数 | 职责 |
|---|---|---|
| `graph.py` | ~3300 | `GraphLowering`：FX 解释器加状态管理器。它继承 `torch.fx.Interpreter`，逐节点执行 FX Graph，把每个 FX Node 翻译成 Inductor IR 节点；同时管理图的输入和输出、设备信息、layout 优化决策（channels-last）、常量处理、子图缓存等。它是 FX Graph 到 Inductor IR 的桥梁 |
| `lowering.py` | ~8300 | 算子 lowering 注册表。为每个 ATen 算子登记"怎样翻译成 Inductor IR"的函数，包含数百个算子的 lowering 实现，从简单的逐元素算子到复杂的 matmul、conv、attention。它使用 `@lowering_registry.register` 装饰器模式 |
| `decomposition.py` | ~1300 | 算子分解。在 lowering 之前把复杂算子分解成更基础的算子的组合，例如把 `torch.addmm` 分解成 `mm + add`。它使用 `core_aten_decompositions`，并添加 Inductor 特有的分解规则 |
| `ops_handler.py` | ~1100 | 操作处理器。定义 `OpsHandler` 基类，为 Inductor IR 中的各类操作提供默认实现。lowering 过程通过 `V.ops` 这个虚拟化接口调用这些操作 |
| `inductor_prims.py` | ~400 | Inductor 原语操作。定义 Inductor 内部使用的底层 prim 算子，它们区别于 ATen 算子 |

### IR 层

`ir.py` 定义 IR 的节点类型。它本身不是一个编译阶段：lowering 阶段创建这些节点，调度和代码生成阶段读取它们。

| 文件 | 行数 | 职责 |
|---|---|---|
| `ir.py` | ~10600 | Inductor IR 节点定义。这是 `torch/_inductor/` 下最大的单个文件，定义了所有 IR 节点类型 |

它的关键类层次如下：

```text
IRNode (基类)
├── Operation            ── 计算操作基类
│   └── Loops            ── 循环类操作
│       ├── Pointwise    ── 逐元素操作（add, relu, ...）
│       ├── Scatter      ── scatter 操作
│       ├── Reduction    ── 规约操作（sum, max, ...）
│       ├── Scan         ── 扫描操作（cumsum, ...）
│       └── Sort         ── 排序操作
├── BaseView             ── 视图操作（零拷贝）
│   ├── ExpandView       ── 广播扩展
│   ├── PermuteView      ── 维度重排
│   ├── SqueezeView      ── 维度压缩
│   └── GenericView      ── 通用视图（reshape, slice, ...）
├── BaseConstant         ── 常量
├── Buffer               ── 命名存储的 buffer
│   ├── OperationBuffer  ── 计算产生的 buffer
│   ├── InputBuffer      ── 输入 buffer
│   ├── ComputedBuffer   ── 已计算的 buffer
│   └── TemplateBuffer   ── 模板 kernel 的 buffer
├── ExternKernel         ── 外部 kernel 调用（cuBLAS, cuDNN 等）
├── MutableBox           ── 可变容器（lazy evaluation）
│   ├── TensorBox        ── 张量容器（延迟 realize）
│   └── StorageBox       ── 存储容器
└── Subgraph             ── 嵌套子图
```

其中有四个抽象需要先知道名字。

- `TensorBox` 和 `StorageBox` 是延迟求值的容器。`TensorBox` 包装数据，到需要的时候才 realize（物化成 `Buffer`），Inductor 用这个机制实现延迟求值（lazy evaluation）。
- `Buffer` 是命名的存储单元，对应最终生成的代码里的一个变量。
- Layout 描述数据在内存中的排布，包括 strides、dtype 和 device，分为 `FixedLayout`（固定的 layout）和 `FlexibleLayout`（可优化的 layout）。
- `ExternKernel` 封装对 ATen、cuBLAS、cuDNN 等外部库的调用。

`TensorBox`、`StorageBox`、`Buffer`、`Layout` 之间的层次关系和延迟 realize 的机制，是 Inductor 能够避免不必要计算的基础。这些类的字段和 realize 的递归过程见 [05-中间表示](05-中间表示-数据结构与设计思想.md)。

### 调度与融合

这一层的输入是 lowering 产出的 IR 图，也就是一组带读写信息的 IR 节点和它们之间的依赖关系。输出是分好组、排好序、确定了内存复用方案的调度节点，代码生成也由这一层触发。

| 文件 | 行数 | 职责 |
|---|---|---|
| `scheduler.py` | ~9500 | 调度器。它把 IR 节点分组为可融合的 kernel group，决定执行顺序、融合策略和 kernel 选择。核心类 `Scheduler` 管理所有的 `SchedulerNode`，依次做四件事：依赖分析、融合决策、内存规划、触发代码生成 |
| `dependencies.py` | ~1000 | 依赖分析。分析 IR 节点之间的读写依赖，定义了 `MemoryDep`（内存依赖）、`StarDep`（通配依赖）、`WeakDep`（弱依赖）等依赖类型，是调度器判断能否融合的基础 |
| `memory.py` | ~1200 | 内存规划。分析 buffer 的生命周期并复用内存，决定哪些 buffer 可以共用同一块物理内存，减少总内存占用 |
| `select_algorithm.py` | ~6800 | 算法与模板的选择，以及 autotuning。为 GEMM、卷积等操作选择最优算法：对多个候选实现（Triton kernel、cuBLAS、CUTLASS 等）做 benchmark，选最快的。文件里包含 `TritonBenchmarkRequest`、`ExternKernelRequest` 等类 |
| `choices.py` | ~850 | 候选算法管理。管理同一个操作可能有的多种实现选择（choices），配合 autotuning 使用 |
| `tiling_utils.py` | ~850 | 分块工具。计算规约和逐元素操作的最优分块参数（block size、num warps 等） |

### 后端代码生成（`codegen/`）

这一层的输入是调度器输出的节点，即融合后的 `FusedSchedulerNode` 连同它们的优化决策，以及目标平台（GPU 还是 CPU）、优化级别、内存 layout 这些信息。输出是两份代码：各后端的 kernel 代码，以及把这些 kernel 调用串起来、负责分配内存的 wrapper 代码。

#### 代码生成框架

| 文件 | 职责 |
|---|---|
| `common.py` | 代码生成的基类与注册框架。定义 `Kernel`（kernel 基类）、`KernelTemplate`（模板基类）、`DeviceOpOverrides`（设备操作覆盖）、`BackendFeature`（后端能力声明），提供 `register_backend_for_device()` 接口供各后端注册。所有后端共享的 CSE（公共子表达式消除）、索引计算等逻辑也在这里 |
| `wrapper.py` | Python wrapper 的生成器。生成最终运行的 Python 函数代码，负责分配内存、调用 kernel、处理输入和输出。`PythonWrapperCodegen` 是所有后端共用的 wrapper 层 |
| `wrapper_fxir.py` | 生成 FX IR 形式的 wrapper 代码，也就是 FX Graph 格式的 wrapper |
| `memory_planning.py` | 内存分配规划。分析 buffer 的生命周期，生成内存分配和释放的代码，实现了活跃区间分析（Live Range Analysis）和内存池复用 |
| `block_analysis.py` | 块级分析。分析代码块之间的依赖和调度 |
| `debug_utils.py` | 代码生成的调试工具 |
| `simd.py` | CPU SIMD 向量化。生成使用 AVX、AVX2、AVX-512 等 SIMD 指令的 CPU kernel。`SIMDKernel` 是 CPU 向量化 kernel 的基类 |
| `simd_kernel_features.py` | SIMD kernel 的特征分析。提取 kernel 所需的 SIMD 操作特征 |
| `multi_kernel.py` | 多 kernel 选择。为同一个操作生成多个 kernel 版本，运行时根据输入选择最优的版本 |
| `segmented_tree.py` | 分段树调度。管理多个 kernel 的分段执行 |
| `subgraph.py` | 子图代码生成。把子图编译成独立的可调用单元 |
| `custom_extern_kernel_codegen.py` | 对自定义外部 kernel 的代码生成支持 |

#### Triton 后端（GPU）

| 文件 | 职责 |
|---|---|
| `triton.py` | Triton GPU kernel 生成器。`TritonKernel` 把 IR 翻译成 Triton kernel 代码，`TritonScheduling` 管理融合和调度的决策。它处理逐元素、规约、扫描等所有 IR 类型 |
| `triton_combo_kernel.py` | 组合 Triton kernel。把多个相互独立的操作合并到一次 Triton kernel launch 里，减少 kernel launch 的开销 |
| `triton_utils.py` | Triton 的工具函数，包括类型映射、配置生成等 |
| `triton_split_scan.py` | 分离扫描（split scan）的 Triton 实现 |

#### C++ 后端（CPU）

| 文件 | 职责 |
|---|---|
| `cpp.py` | C++ CPU kernel 生成器。`CppKernel` 和 `CppScheduling` 生成 OpenMP 并行的 C++ kernel，支持三种 kernel 类型：`CppVecKernel`（向量化）、`CppTile2DKernel`（二维分块）、`OuterLoopFusedKernel`（外层循环融合） |
| `cpp_template.py` | CPU 模板抽象。定义 CPU kernel 模板的基类 |
| `cpp_gemm_template.py` | CPU GEMM 模板。生成优化过的 CPU 矩阵乘法 kernel |
| `cpp_bmm_template.py` | CPU 批量矩阵乘法（BMM，Batch MatMul）模板 |
| `cpp_grouped_gemm_template.py` | CPU 分组 GEMM 模板 |
| `cpp_flex_attention_template.py` | CPU Flex Attention 模板 |
| `cpp_micro_gemm.py` | CPU 微型 GEMM，针对小矩阵乘法的特化优化 |
| `cpp_utils.py` | C++ 代码生成的工具函数 |
| `cpp_wrapper_cpu.py` | CPU 上的 C++ wrapper 生成 |
| `cpp_wrapper_cpu_array_ref.py` | CPU 的数组引用（Array Ref）wrapper |
| `cpp_wrapper_gpu.py` | GPU 上的 C++ wrapper 生成，用于 CUDA C++ kernel |
| `cpp_wrapper_mps.py` | MPS 的 C++ wrapper 生成 |
| `cpp_template_kernel.py` | C++ 模板 kernel |
| `cpu_device_op_overrides.py` | CPU 设备的操作覆盖 |

#### CUTLASS 后端（NVIDIA GEMM 模板）

| 文件 | 职责 |
|---|---|
| `cutlass/gemm_template.py` | CUTLASS GEMM 模板。使用 NVIDIA 的 CUTLASS 库生成高性能的 GEMM kernel |
| `cutlass/kernel.py` | CUTLASS kernel 的封装 |
| `cutlass/scheduling.py` | CUTLASS 的调度策略 |
| `cutlass/template.py` | CUTLASS 模板基类 |
| `cutlass/cache.py` | CUTLASS 的编译缓存 |
| `cutlass/utils.py` | CUTLASS 的工具函数 |
| `cutlass/serialization.py` | CUTLASS 配置的序列化 |
| `cutlass/python_evt.py` | 对 CUTLASS 的 Python EVT（Epilogue Visitor Tree）的支持 |
| `cutlass/lib_extensions/` | CUTLASS 库扩展，包含 mock import，用于在没有 CUTLASS 的环境里编译 |

#### ROCm 后端（AMD GPU）

| 文件 | 职责 |
|---|---|
| `rocm/ck_template.py` | Composable Kernel（CK）模板，AMD GPU 上的高性能 GEMM 模板 |
| `rocm/ck_conv_template.py` | CK 卷积模板 |
| `rocm/ck_tile_template.py` | CK Tile 模板（新的架构） |
| `rocm/rocm_kernel.py` | ROCm kernel 基类 |
| `rocm/rocm_template.py` | ROCm 模板基类 |
| `rocm/rocm_cpp_scheduling.py` | ROCm 的 C++ 调度 |
| `rocm/rocm_utils.py` | ROCm 的工具函数 |
| `rocm/compile_command.py` | ROCm 编译命令的构建 |

#### 其他后端

| 目录或文件 | 职责 |
|---|---|
| `mps.py` | Apple MPS（Metal）后端。为 Apple Silicon 的 GPU 生成 Metal shader 代码 |
| `mps_device_op_overrides.py` | MPS 设备的操作覆盖 |
| `halide.py` | Halide 后端。编译成 Halide DSL 的 CPU 优化代码 |
| `pallas.py` | TPU Pallas 后端。编译成 JAX/Pallas 格式，用于 Google TPU |
| `xpu/` | Intel XPU（GPU）后端，SYCL 与 Triton 混合调度 |
| `mtia/` | MTIA（Meta Training and Inference Accelerator）后端 |
| `cuda/` | CUDA 设备的辅助工具，包括环境检测和编译选项 |
| `cutedsl/` | CuTe DSL 后端，NVIDIA 的高级 GPU 编程 DSL |
| `nv_universal_gemm/` | NVIDIA 通用 GEMM。用统一的 GEMM 接口支持多种 GEMM 变体 |
| `cuda_combined_scheduling.py` | CUDA 组合调度。把 Triton、CUTLASS 和 C++ 三者的调度统一管理 |

### 运行时支撑（`runtime/`）

这个目录里是编译产物的运行时辅助代码。它们在编译好的 kernel 被调用的时候执行，而不是在编译期间执行，负责的事情包括加载和启动 kernel、按输入大小选出 kernel 的启动配置、运行 benchmark。

| 文件 | 职责 |
|---|---|
| `runtime_utils.py` | 运行时的通用工具，包括 buffer 分配、dtype 处理等 |
| `triton_helpers.py` | Triton 的运行时辅助，负责 kernel 的加载和调用 |
| `triton_heuristics.py` | Triton 的启发式参数。根据输入的大小选择最优的 kernel 配置（block size、num warps 等） |
| `triton_compat.py` | 处理 Triton 的兼容性问题 |
| `triton_lazy_compile.py` | Triton 的延迟编译。kernel 在第一次使用时才编译 |
| `static_triton_launcher.py` | 静态的 Triton 启动器，即预编译好的 kernel 的启动器 |
| `benchmarking.py` | benchmark 工具。运行 kernel 的 benchmark，供 autotuning 使用 |
| `coordinate_descent_tuner.py` | 坐标下降调优器。用坐标下降法搜索最优的 kernel 配置 |
| `autotune_cache.py` | autotune 结果的缓存，避免重复做 benchmark |
| `hints.py` | 运行时提示。`ReductionHint`、`DeviceProperties` 等定义在这里，用来辅助调度决策 |
| `compile_tasks.py` | 负责编译任务的管理 |
| `halide_helpers.py` | Halide 的运行时辅助 |
| `debug_utils.py` | 运行时的调试工具 |
| `proton_utils.py` | 与 Proton profiler 的集成 |
| `cache_dir_utils.py` | 管理缓存目录 |
| `caching/` | 缓存框架。包含缓存配置、上下文、编码器、接口、锁等子模块 |

### 编译缓存与 autotuning

这一组文件处理两件事。一是编译缓存：同一段代码第二次编译时直接加载上次的编译产物，不再重新编译。二是 autotuning 的基础设施：把 kernel 的编译任务和 benchmark 任务分别放到线程池和子进程里执行。

| 文件 | 行数 | 职责 |
|---|---|---|
| `codecache.py` | ~5500 | 代码缓存系统。管理编译产物的缓存和加载。`PyCodeCache` 把生成的 Python 代码缓存到磁盘，下次遇到相同的输入时直接加载；`FxGraphCache` 缓存整个 FX Graph 的编译结果。它是 Inductor 增量编译的核心 |
| `cache.py` | ~450 | 编译缓存的辅助部分，负责 cache key 的计算和缓存有效性的检查 |
| `autotune_process.py` | ~1500 | autotune 的子进程管理。`TuningProcess` 在独立的子进程里运行 kernel 的 benchmark，避免影响主进程；它支持并行地 benchmark 多个 kernel 变体 |
| `async_compile.py` | ~900 | 异步编译框架。把 kernel 的编译任务分发到线程池，与主流程并行执行。`AsyncCompile` 管理编译任务的队列 |
| `select_algorithm.py` | ~6800 | 算法选择，见"调度与融合"一节 |
| `remote_cache.py` | ~400 | 远程缓存。支持把编译缓存放到远程存储里，在多台机器之间共享 |
| `mock_cache.py` | ~250 | 模拟缓存，用于测试 |
| `triton_bundler.py` | ~500 | Triton 打包器。把 Triton kernel 及其依赖打包成可以独立分发的单元 |

### 分析与传播

这些文件提供编译期间用到的各种分析：值范围、dtype、形状和索引的传播，设备信息和 profile 数据的分析。Inductor 里有一些分析是以 handler 的形式接入 IR 的执行过程的，接入方式见 [04-基础设施](04-基础设施-Virtualized与Handler协议.md)。

| 文件 | 职责 |
|---|---|
| `analysis/` | 分析工具目录 |
| `analysis/device_info.py` | 设备信息分析。收集 GPU 和 CPU 的能力信息 |
| `analysis/profile_analysis.py` | profile 数据的分析 |
| `bounds.py` | 值范围分析。用 `sympy` 对 IR 表达式做上下界分析，用于优化索引计算和消除边界检查 |
| `dtype_propagation.py` | 数据类型传播。在 IR 中传播 dtype 信息，保证类型一致 |
| `shape_propagation.py` | 形状传播。在 lowering 过程中传播张量的形状信息 |
| `index_propagation.py` | 索引传播。分析和传播数组的索引表达式 |
| `invert_expr_analysis.py` | 表达式求逆分析。用于 view 操作的反向映射 |
| `analyze_preserves_zero_mask.py` | 零掩码保持分析。判断一个操作是否保持零值掩码不变 |

### 辅助基础设施

这些文件不归属于某一个编译阶段，而是被各个阶段共同使用。其中 `virtualized.py` 和 `sizevars.py` 承载的机制贯穿整条管线：前者提供 `V` 这组线程局部的全局上下文，后者处理符号形状（symbolic shapes）。

| 文件 | 行数 | 职责 |
|---|---|---|
| `config.py` | ~3200 | 配置系统。`config` 对象提供数百个配置项来控制 Inductor 的行为，可以用 `torch._inductor.config.patch()` 临时修改。它包含 triton、cpp、debug、优化等各方面的配置 |
| `config_comms.py` | ~100 | 分布式通信的配置 |
| `virtualized.py` | ~500 | 虚拟化全局变量系统。`V` 对象提供线程局部、动态作用域的全局变量，核心的有三个：`V.ops`（操作处理器）、`V.graph`（当前的图）、`V.kernel`（当前的 kernel）。代码通过 `V.set_*` 安装处理器，通过 `V.*` 访问。它是 Inductor 中 define-by-run IR 的基础：loop body 是可以调用的函数，替换 `V.ops` 就能改变执行的语义 |
| `utils.py` | ~4600 | 通用工具函数集，各处都要用到。包含 `sympy` 工具、条件表达式的化简、dtype 处理、设备检测、内存对齐等 |
| `sizevars.py` | ~1350 | 符号大小变量的管理。`SimplifyIndexing` 处理动态形状，用 `sympy` 化简索引表达式、生成长度断言。它是 Inductor 支持动态形状的核心组件 |
| `loop_body.py` | ~800 | 循环体的表示。`LoopBody` 把 IR 的循环体表示成可以调用的函数，通过 `V.ops` 挂接执行的语义（代码生成、分析、优化等） |
| `fx_utils.py` | ~400 | FX Graph 的工具函数，包括 FLOP 计算、节点分析等 |
| `pattern_matcher.py` | ~2650 | 模式匹配引擎。在 FX Graph 上做子图的模式匹配，支持多行模式和自定义的检查函数。它是 `fx_passes` 里大多数优化的基础工具 |
| `constant_folding.py` | ~470 | 常量折叠。在编译时计算常量表达式的值 |
| `freezing.py` | ~340 | 模型冻结。把训练模式下的参数固定成常量，用于推理优化 |
| `freezing_utils.py` | ~40 | 冻结的工具函数 |
| `custom_graph_pass.py` | ~330 | 自定义图 pass 的接口，允许用户注册自己的图优化 pass。`CustomGraphModulePass` 和 `CustomInferenceAwareGraphPass` 是留给用户的扩展点 |
| `debug.py` | ~1400 | 调试工具。提供图的可视化、编译日志、中间产物的保存等 |
| `metrics.py` | ~440 | 性能指标的收集。统计编译时间、kernel 数量、fusion 的命中率等 |
| `exc.py` | ~150 | Inductor 的异常定义，包括 `InvalidCxxDeviceError`、`GPUTooOldForTriton`、`TritonMissing` 等 |

### kernel 模板库（`kernel/`）

这个目录里是预先写好的高性能 kernel 模板（template），为矩阵乘、批量矩阵乘、卷积、attention 等特定的操作提供专门的实现。矩阵乘等操作的候选实现（包括这里的模板）由 `select_algorithm.py` 通过 benchmark 来选择。

| 文件 | 职责 |
|---|---|
| `mm.py` | 矩阵乘法的 kernel 模板，是矩阵乘的 Triton kernel 实现 |
| `mm_common.py` | 矩阵乘的公共逻辑 |
| `mm_grouped.py` | 分组矩阵乘 |
| `mm_plus_mm.py` | `A @ B + C @ D` 的融合模板 |
| `bmm.py` | 批量矩阵乘的模板 |
| `conv.py` | 卷积的 kernel 模板 |
| `custom_op.py` | 自定义操作的 kernel |
| `kernel_inputs.py` | kernel 输入的管理 |
| `kernel_template_choice.py` | kernel 模板的选择 |
| `flex/` | Flex Attention 的 kernel 系列 |
| `flex/flex_attention.py` | Flex Attention 的主要实现 |
| `flex/flex_flash_attention.py` | Flash Attention 的变体 |
| `flex/flex_decoding.py` | 解码阶段的 attention |
| `flex/flex_cpu.py` | CPU 上的 Flex Attention |
| `vendored_templates/` | 第三方的 kernel 模板 |

### 分布式通信

这几个文件处理集合通信操作。`comms.py` 负责把通信操作翻译成 IR，`comm_lowering.py` 是它的辅助部分，`comm_analysis.py` 估算通信的运行时间，其余两个文件提供调试手段和多卡环境下的 autotuning。

| 文件 | 行数 | 职责 |
|---|---|---|
| `comms.py` | ~3200 | 分布式通信的 lowering。把 `all_reduce`、`all_gather`、`reduce_scatter` 等集合通信操作翻译成 Inductor IR，同时处理通信与计算之间的调度 |
| `comm_lowering.py` | ~870 | 通信 lowering 的辅助部分 |
| `comm_analysis.py` | ~440 | 通信的性能分析。估算 NCCL 集合通信的运行时间 |
| `comms_debug.py` | ~130 | 通信的调试工具 |
| `distributed_autotune.py` | ~370 | 分布式 autotuning。在多卡的环境下做 kernel 调优 |

### 其他专用模块

剩下的文件各自服务于一项专门的功能，没有归入前面的类别。

| 文件 | 职责 |
|---|---|
| `cudagraph_trees.py` | CUDA Graph 的树状管理（约 3200 行）。CUDA Graph 把多个 kernel 调用录制成一次 GPU 提交，减少 launch 开销；这个文件管理 CUDA Graph 的缓存、复用和更新 |
| `cudagraph_utils.py` | CUDA Graph 的工具函数 |
| `cpp_builder.py` | C++ 编译器的构建器（约 2800 行）。管理 C++ kernel 编译命令的构建和执行，支持跨平台 |
| `cpu_vec_isa.py` | CPU 向量指令集的检测。检测 CPU 是否支持 AVX、AVX2、AVX-512 等 ISA |
| `mkldnn_lowerings.py` | oneDNN 的 lowering（约 1700 行）。把操作翻译成对 oneDNN（MKLDNN）的调用，用于 Intel CPU 的优化 |
| `mkldnn_ir.py` | oneDNN 的 IR 节点定义 |
| `quantized_lowerings.py` | 量化算子的 lowering |
| `jagged_lowerings.py` | Jagged tensor（不规则张量）的 lowering |
| `rocm_multiarch_utils.py` | ROCm 多架构的工具 |
| `output_code.py` | 编译产物的封装。`CompiledFxGraph` 和 `CompiledAOTI` 把编译结果封装起来，管理缓存的序列化、CUDA Graph 的配置、常量的绑定等 |
| `compile_worker/` | 编译的工作进程 |
| `compile_worker/subproc_pool.py` | 子进程池的管理 |
| `compile_worker/tracked_process_pool.py` | 带追踪的进程池 |
| `autoheuristic/` | 自动启发式学习。用历史数据学习最优的 kernel 配置，包含 A100 和 H100 上矩阵乘的排名模型 |
| `template_heuristics/` | 模板的启发式规则。为 GEMM、Conv 等模板操作提供启发式的配置选择，包含 Triton、CUTLASS、CuteDSL 等后端的规则 |
| `lookup_table/` | 查找表优化。把计算替换成预先计算好的查找表 |
| `package/` | AOT 编译的打包。把编译产物打包成可以分发的文件 |
| `hooks.py` | 编译钩子。提供插入自定义逻辑的扩展点 |
| `fuzzer.py` | fuzzer 工具。生成随机的 IR，用来测试代码生成的正确性 |
| `wrapper_benchmark.py` | wrapper 的 benchmark 工具 |
| `await_utils.py` | 异步等待的工具 |
| `augmented_graph_helper.py` | 增强图的辅助工具 |
| `stream_utils.py` | CUDA stream 的管理工具 |
| `stream_constants.py` | stream 的常量 |
| `extern_node_serializer.py` | 外部节点的序列化 |
| `aoti_eager.py` | AOTI 的 eager 模式 |
| `compiler_bisector.py` | 编译器的二分法调试。自动定位导致编译失败的具体 pass |
| `test_case.py` | Inductor 测试的基类 |
| `test_operators.py` | Inductor 的算子测试 |

### 文件依赖关系

从编译入口出发，各个文件之间的依赖关系可以简化成下面这棵树。它是上面管线图的另一种读法：`compile_fx.py` 直接用到 FX 图优化、`GraphLowering`、调度器、代码生成和产物封装，另外还依赖缓存、配置和 CUDA Graph 的管理；`GraphLowering` 自己又依赖 lowering 注册表、分解表、IR 定义和 `V.ops`。

```text
compile_fx.py
    ├── fx_passes/* (图优化)
    ├── graph.py :: GraphLowering
    │       ├── lowering.py (算子翻译)
    │       ├── decomposition.py (算子分解)
    │       ├── ir.py (IR 节点)
    │       └── virtualized.py (V.ops)
    ├── scheduler.py
    │       ├── dependencies.py
    │       ├── memory.py
    │       └── select_algorithm.py
    ├── codegen/*
    │       ├── common.py (框架)
    │       ├── triton.py (GPU)
    │       ├── cpp.py (CPU)
    │       ├── cutlass/ (NVIDIA GEMM)
    │       ├── rocm/ (AMD GPU)
    │       └── wrapper.py (封装)
    ├── output_code.py
    ├── codecache.py
    ├── config.py
    └── cudagraph_trees.py
```

## 编译入口：`compile_fx_inner`

`compile_fx_inner` 在 `torch/_inductor/compile_fx.py:787`。Dynamo 和 AOTAutograd 完成之后，产出的 `GraphModule` 交给这个函数，它被称为 Inductor 对外暴露的唯一编译 API。本章的文件表里则把 `__init__.py` 的 `compile()` 称为 Inductor 对外的主 API，两者之间的调用路径见 [17-端到端](17-端到端-编译流程回顾与完整追踪.md)。

```python
def compile_fx_inner(
    gm: GraphModule,
    example_inputs: Sequence[InputType],
    compile_region_name: str | None = None,
    **kwargs: Unpack[_CompileFxKwargs],
) -> OutputCode:
```

它的流程分三步。第一步设置参数的默认值（L793-802）：

```python
kwargs.setdefault("cudagraphs", None)
kwargs.setdefault("is_backward", False)
...
```

第二步建立上下文环境（L808-822）：

```python
with ExitStack() as stack:
    stack.enter_context(_disable_current_modes())    # 禁用 dispatch 代理
    stack.enter_context(_use_lazy_graph_module())    # 延迟图模块编译
    stack.enter_context(dynamo_timed(...))            # 计时
    stack.enter_context(DebugContext())               # 调试上下文
```

第三步调用实际做编译的函数（L827）：

```python
return wrap_compiler_debug(_compile_fx_inner, compiler_name="inductor")(...)
```

### `_compile_fx_inner` 的四个步骤

`_compile_fx_inner` 在 `torch/_inductor/compile_fx.py:836`，它执行实际的工作。

```text
Step 1: 初始化 autotune 进程池 (L850-857)
    if use_pipelined_autotuning():
        AutotuneProcessPool.get_instance().warm_up()

Step 2: 空图快速路径 (L863-882)
    if count_calls(gm.graph) == 0 and not aot_mode:
        return make_boxed_func(gm.forward)  # 无需编译，直接返回

Step 3: FX 缓存三路分支 (L919-1096)
    ├── CACHE HIT  → 直接使用缓存的 CompiledFxGraph
    ├── CACHE MISS → 调用 fx_codegen_and_compile()，结果写入缓存
    └── CACHE BYPASS → 调用 fx_codegen_and_compile()，不写缓存

Step 4: 后处理 (L1146)
    compiled_graph.post_compile(example_inputs, constants, graph_kwargs)
    # 包括 CUDA Graph 封装等
```

启用了流水线化的 autotuning 时，先让 `AutotuneProcessPool` 预热。图里一个调用节点都没有、并且不是 AOT 模式时，不需要编译，直接把 `gm.forward` 包成 boxed function 返回。其余情况走 FX 缓存的三路分支：缓存命中就直接使用缓存下来的 `CompiledFxGraph`；缓存未命中时调用 `fx_codegen_and_compile()` 并把结果写入缓存；旁路缓存时同样调用 `fx_codegen_and_compile()`，但不写缓存。最后一步是 `post_compile` 后处理，其中包括 CUDA Graph 的封装。

## `fx_codegen_and_compile`：选择编译模式

`fx_codegen_and_compile` 在 `torch/_inductor/compile_fx.py:1772`。缓存没有命中的时候，`_compile_fx_inner` 调用它。它负责选择编译模式，然后调用实际的编译器：

```python
def fx_codegen_and_compile(gm, example_inputs, inputs_to_check, ...) -> OutputCode:
    scheme: FxCompile

    if fx_compile_mode == FxCompileMode.NORMAL:
        scheme = _InProcessFxCompile()        # 标准模式：当前进程编译
    elif fx_compile_mode == FxCompileMode.SERIALIZE:
        scheme = _DebugSerdeFxCompile()       # 序列化模式：用于调试
    elif fx_compile_mode == FxCompileMode.SUBPROCESS:
        scheme = _SubprocessFxCompile()       # 子进程模式：隔离编译

    return scheme.codegen_and_compile(gm, example_inputs, inputs_to_check, graph_kwargs)
```

三种模式对应 `FxCompile` 的三个实现类。`NORMAL` 是标准模式，在当前进程里编译；`SERIALIZE` 是序列化模式，用于调试；`SUBPROCESS` 是子进程模式，把编译放到单独的进程里，与主进程隔离开。

## `_InProcessFxCompile.codegen_and_compile`：标准模式的四个阶段

`codegen_and_compile` 在 `torch/_inductor/compile_fx.py:1234`，是标准编译模式的实际执行者。下面是它的关键步骤和源码行号：

```python
def codegen_and_compile(self, gm, example_inputs, inputs_to_check, graph_kwargs):
    # ── Phase 1: 前处理 ──

    # L1334: view → reshape 转换（layout 优化的前提）
    view_to_reshape(gm)

    # L1343: 用 FakeTensor 传播形状和类型
    with torch.no_grad():
        fake_mode = fake_tensor_prop(gm, example_inputs)

    # L1365: 执行 post-grad FX 优化 Pass
    with V.set_fake_mode(fake_mode):
        _recursive_post_grad_passes(gm, is_inference=is_inference)

    # ── Phase 2: IR 构建（GraphLowering） ──

    # L1473: 创建 GraphLowering（FX Interpreter + IR 状态管理器）
    graph = GraphLowering(
        gm, example_inputs, shape_env,
        graph_id, cpp_wrapper, aot_mode,
        ...
    )

    # L1503-1508: 运行 GraphLowering，逐节点将 FX Node 翻译为 IR
    with V.set_graph_handler(graph), V.set_extern_kernel_nodes([]):
        graph.run(*example_inputs)
        # 此时所有 FX Node 都已翻译为 Inductor IR（TensorBox/Buffer/Pointwise/...）
        # graph.operations 和 graph.buffers 已填充

    # ── Phase 3: 调度 + 代码生成 ──

    # L1535: 将 IR 编译为可执行函数
    compiled_fn = graph.compile_to_fn()
    # 内部流程：Scheduler(operations) → scheduler.codegen() → Wrapper 代码

    # ── Phase 4: 封装 ──
    return CompiledFxGraph(compiled_fn, ...)
```

四个阶段各做一件事。前处理阶段先把 view 转换成 reshape，这是 layout 优化的前提；再用 FakeTensor 传播形状和类型；然后执行 post-grad 的 FX 优化 pass。IR 构建阶段创建 `GraphLowering` 并运行它，`graph.run()` 返回时所有的 FX Node 都已经翻译成 Inductor IR。调度和代码生成阶段由一句 `graph.compile_to_fn()` 完成，内部先构造 `Scheduler`，再由 `scheduler.codegen()` 产生 wrapper 代码。最后的封装阶段用 `CompiledFxGraph` 把编译出来的函数包装起来。

从 `compile_fx_inner` 到可执行模块的完整过程，以及 `GraphLowering.run()` 的内部逻辑，见 [01-全景](01-全景-编译生命周期与数据流.md)。

## `GraphLowering`：从 FX Graph 到 IR 图

`GraphLowering` 在 `torch/_inductor/graph.py:356`。它继承 `torch.fx.Interpreter`，通过重写 `call_function()` 方法拦截每个 FX Node 的执行，把 FX Node 翻译成 Inductor IR。它的输入是 FX GraphModule 和 `example_inputs`，附带形状环境（shape_env）和缓存管理器；形态上，输入是一张 Python 计算图，具有动态执行的语义，节点之间通过参数传递连接。输出是一张 IR 图。理解 FX 节点怎样经 lowering 注册表翻译成 IR，入口是 `GraphLowering` 的 `run_node()` 和 `call_function()` 两个方法。

### `call_function` 的四个分支

```python
def call_function(self, target, args, kwargs):
    # 1. getitem 等简单操作直接处理
    if target is operator.getitem:
        return super().call_function(target, args, kwargs)

    # 2. 模式匹配注册的 passthrough lowering
    if hasattr(target, "_inductor_lowering_function"):
        return target(*args, **kwargs)

    # 3. 如果算子没有 lowering，尝试创建 fallback
    if target not in lowerings:
        make_fallback(target, ...)

    # 4. 核心路径：调用已注册的 lowering 函数
    if target in user_lowerings:
        out = user_lowerings[target](*args, **kwargs)

    if out is None:
        out = lowerings[target](*args, **kwargs)
```

`getitem` 这类简单操作交给父类处理。target 带有 `_inductor_lowering_function` 属性时，它是模式匹配注册的 passthrough lowering，直接调用 target 本身。算子不在 `lowerings` 表里时，先用 `make_fallback` 为它创建 fallback。其余情况调用注册过的 lowering 函数：先查用户注册的 `user_lowerings`，没有得到结果再查 `lowerings`。

### lowering 的返回值的三个包装层次

一个 FX Node 经过 `call_function` 之后，得到的不是一个直接的计算结果，而是经过三层包装的 IR 对象。

第一层是 `TensorBox`。lowering 函数的返回值被包成 `TensorBox`，这一层带来三项能力：延迟求值，即不立即执行计算；对 view 操作的支持，包括 permute、expand、squeeze 等；符号形状的传播。有了这一层，后面的 layout 优化和 inlining 才有可能。

第二层是 `StorageBox`。`TensorBox` 里的 IR 节点再包成 `StorageBox`。这一层管理物化的状态（是否已经 realize）和内存分配策略，把一个计算描述变成一个存储单元，供后面的内存规划和复用使用。

第三层是具体的 IR 节点，例如 `Pointwise`、`Reduction`、`ExternKernel`。它用经过 lowering 处理的参数创建。到这里，动态的 Python 执行语义变成了静态的 IR 表示，节点上带有计算域的描述（ranges、`inner_fn`）以及设备、类型、layout 的信息，成为可以优化的计算单元。

`GraphLowering` 的输出因此是一张由 `TensorBox`、`Buffer`、`Pointwise`、`Reduction` 组成的计算 DAG。这张图可以被用来做融合和内存规划，支持延迟求值和动态形状，并且带有完整的依赖信息。

### 一个 FX Node 的翻译过程：`aten.add`

下面以 `aten.add` 为例，它是 `exp(A + B)` 这个例子里做加法的那一步。翻译过程中的四次形态变化如下：

```text
FX Node: aten.add(TensorProxy, TensorProxy)
    │  输入是两个动态张量代理
    │
    ▼ call_function(aten.add, [a, b], {})
    │  call_function 拦截这个节点
    │
    ▼ lowerings[aten.add](a, b)
    │  调用注册的 lowering
    │  └── lowering.py 中的 add lowering:
    │      └── make_pointwise(ops.add)(a, b)
    │          创建 Pointwise 节点:
    │          └── ir.Pointwise.create(
    │                  device=..., dtype=...,
    │                  inner_fn=lambda idx: ops.add(load_a(idx), load_b(idx)),
    │                  ranges=[s0, s1]    # 符号形状
    │              )
    │          包装成延迟求值的对象:
    │          └── 返回 TensorBox(StorageBox(ComputedBuffer(...)))
    │
    ▼
存入 graph 的中间变量
    │  此时的状态:
    │  ├── 计算尚未执行（延迟求值）
    │  ├── 形状已确定（符号形状已解析）
    │  ├── 内存位置待定（FlexibleLayout）
    │  └── 依赖关系已建立（可进行优化）
    │
    ▼ 交给下一阶段：调度与融合
```

前两次变化发生在 `call_function` 里：先拦截节点，再调用 lowering 注册表里为 `aten.add` 登记的函数。第三次变化是创建 IR 节点：`add` 的 lowering 调用 `make_pointwise(ops.add)`，后者用 `ir.Pointwise.create` 创建一个 `Pointwise` 节点，它的 `inner_fn` 是 `lambda idx: ops.add(load_a(idx), load_b(idx))`，`ranges` 是符号形状 `[s0, s1]`。第四次变化是延迟求值的包装，返回值是 `TensorBox(StorageBox(ComputedBuffer(...)))`。

这个中间变量存进 graph 之后有四个特点：计算尚未执行；形状已经确定，符号形状已经解析；内存位置待定，layout 还是 `FlexibleLayout`；依赖关系已经建立，可以进行优化。它接着被交给调度与融合阶段。

## lowering 注册表：`mul` 和 `mm` 的 lowering

lowering 注册表在 `torch/_inductor/lowering.py`，它是一本"FX 算子到 Inductor IR"的翻译字典。文件表里说它使用 `@lowering_registry.register` 装饰器模式；下面两个示例代码里出现的装饰器是 `@register_lowering`，两种写法分别照录。注册和分发机制的细节见 [07-Lowering](07-Lowering-从FX图到Inductor-IR.md)。

简单算子 `mul` 的 lowering：

```python
@register_lowering([aten.mul], broadcast=True)
def mul(a, b):
    both_bool = is_boolean_type(a) and is_boolean_type(b)
    if both_bool:
        return logical_and(a, b)
    else:
        fn = ops_wrapper(aten.mul.__name__)
        return make_pointwise(fn)(a, b)
        # make_pointwise 做了什么？
        # 1. 为 a, b 创建 loader 函数（从 buffer 加载数据）
        # 2. 构造 inner_fn = lambda idx: fn(load_a(idx), load_b(idx))
        # 3. 返回 TensorBox(Pointwise.create(device, dtype, inner_fn, ranges))
```

两个输入都是布尔类型时，`mul` 的 lowering 直接调用 `logical_and`。其他情况下，先用 `ops_wrapper` 把 `aten.mul` 包成一个函数 `fn`，再交给 `make_pointwise`。`make_pointwise` 做三件事：为 `a`、`b` 各创建一个 loader 函数，负责从 buffer 加载数据；构造 `inner_fn = lambda idx: fn(load_a(idx), load_b(idx))`；返回 `TensorBox(Pointwise.create(device, dtype, inner_fn, ranges))`。

复杂算子 `mm` 的 lowering 只给出了注释，没有给出函数体：

```python
@register_lowering([aten.mm])
def mm(self, other):
    # 1. realize 输入（确保 layout 已确定）
    # 2. 冻结 layout（将 FlexibleLayout → FixedLayout）
    # 3. 注册多个候选实现（Triton mm template, cuBLAS, CUTLASS 等）
    # 4. 返回 TensorBox(ExternKernel 或 TemplateBuffer)
```

它分四步：先 realize 输入，确保 layout 已经确定；再把 layout 冻结，将 `FlexibleLayout` 变成 `FixedLayout`；然后注册多个候选实现，包括 Triton 的 mm 模板、cuBLAS、CUTLASS 等；最后返回包装了 `ExternKernel` 或 `TemplateBuffer` 的 `TensorBox`。

## `Scheduler`：从 IR 图到调度节点

`Scheduler` 在 `torch/_inductor/scheduler.py:3078`。它是 IR 到代码生成之间的桥梁，职责是把 IR 节点分组、融合、排优先级，然后触发代码生成。

它的输入是 IR DAG，其中包含 `Pointwise`、`Reduction`、`ExternKernel` 等节点。形态上，这是一组带依赖关系的计算单元，每个单元有明确的读写访问，附带的信息有内存 layout 约束、设备类型和优化标志。输出是 Triton 或 C++ 的 kernel 代码加 wrapper 代码。`Scheduler.run()` 是主流程，节点的创建、依赖分析、融合和内存规划都在 `Scheduler._init()` 里完成。`_init()` 各阶段的源码见 [10-调度器代码走读](10-调度器代码走读-Scheduler初始化与融合过程.md)。

### 第一步：节点包装

`Scheduler` 为每个 `ir.Operation` 创建一个 `SchedulerNode`：

```python
def create_scheduler_node(self, op):
    return SchedulerNode(
        op,                                # 原始 IR 节点
        op.get_reads(),                    # 读访问模式
        op.get_writes(),                   # 写访问模式
        op.get_dtype(),                    # 数据类型
        op.get_layout(),                   # 内存 layout
        op.ranges,                         # 计算域
    )
```

经过这一步，原来的纯计算节点变成了带调度信息的节点，新增的是读和写的访问模式、设备类型和数据类型，后续的决策都以这些信息为依据。

### 第二步：依赖分析与拓扑排序

所有 `SchedulerNode` 建好之后，由 `extract_read_writes()` 分析它们的读写访问。这一步新增两样结果：节点之间的依赖边，类型有 `MemoryDep`、`StarDep`、`WeakDep`；以及拓扑排序之后的执行顺序。原来孤立的节点由此连成一张带约束的依赖图，调度器据此确定哪些节点可以并行、哪些可以融合。

### 第三步：贪心融合

```python
# 以下为简化伪代码，展示核心逻辑。实际实现见 scheduler.py
# 涉及 can_fuse 的 backend dispatch、score_fusion 的 LookupTableChoices
# 以及 FusedSchedulerNode 的多种子类型
while True:
    # 1. 找到所有融合机会
    fusion_candidates = []
    for i, node1 in enumerate(self.nodes):
        for node2 in self.nodes[i+1:]:
            if can_fuse(node1, node2):
                score = score_fusion(node1, node2)
                fusion_candidates.append((score, i, node2))

    # 2. 按分数从高到低尝试融合
    for score, i, node2 in sorted(fusion_candidates, reverse=True):
        if can_fuse(self.nodes[i], node2):  # 再次验证
            apply_fusion(self.nodes[i], node2)
            break
    else:
        break
```

每轮循环先在所有的节点对里找出 `can_fuse` 允许的融合机会，并用 `score_fusion` 给每个机会打分。然后按分数从高到低尝试，对第一个仍然合法的机会应用融合。没有任何机会可以应用时循环结束。这一步的输入是依赖图和候选的融合对，`can_fuse` 负责检查合法性，`score_fusion` 负责评分。结果是多个小节点合并成少量的 `FusedSchedulerNode`，融合后的节点带有新的内存访问模式和 kernel 内部结构信息。融合减少了 kernel 启动的开销，提高了硬件利用率。实际实现涉及 `can_fuse` 的后端分派、`score_fusion` 的 `LookupTableChoices` 以及 `FusedSchedulerNode` 的多种子类型，见 [09-融合策略与调度](09-融合策略与调度.md) 和 [10-调度器代码走读](10-调度器代码走读-Scheduler初始化与融合过程.md)。

### 第四步：内存规划与重排序

融合完成后，`memory_planning()` 算法根据融合后的 DAG 和 buffer 的读写模式做出决定：最优的内存 layout，buffer 的重排序和复用策略，以及内存分配的地址。目的是减少内存流量，提高数据的局部性。算法本身见 [12-内存管理](12-内存管理.md)。

到这里，`Scheduler` 的输出是一张调度图，其中带有融合决策、内存规划和执行顺序。它支持 kernel 的融合与组合，优化了内存访问模式，并最大化计算的并行度。

### 触发代码生成：`scheduler.codegen()`

调度图接着由 `scheduler.codegen()` 变成可执行代码。这一步的输入是 `FusedSchedulerNode` 连同它们的优化决策，形态上是高层次的计算单元描述，附带的信息有目标平台（GPU 还是 CPU）、优化级别和内存 layout。

先是 kernel 代码生成，`_codegen` 对每个节点生成对应后端的代码：

```python
def _codegen(self, nodes):
    for node in nodes:
        if node.is_fusion:
            # 融合节点生成组合 kernel
            backend = get_backend_for_device(node.device)
            kernel_code = backend.codegen(node)
            # 生成特定后端代码
            if node.device == "cuda":
                generate_triton_kernel(node, kernel_code)
            else:
                generate_cpp_kernel(node, kernel_code)
        else:
            # 单节点生成
            node.codegen()
```

融合节点按设备类型取到对应的后端，生成组合的 kernel，`cuda` 设备走 Triton，其他设备走 C++；没有融合的单个节点各自调用 `node.codegen()`。

然后是 host 侧的代码生成。它以 kernel 的接口和内存管理的需求为输入，生成数据传输、同步和异常处理的代码。经过这一步，纯计算的 kernel 变成了一个完整的程序，增加了内存管理逻辑和错误处理机制，并提供了标准化的调用接口。

### 整个过程的数据流

最终产物是 Triton 或 C++ 的 kernel 代码加 wrapper 代码，带有硬件特化的高性能实现、完整的错误处理和同步机制。从 IR 到最终产物的数据流如下：

```text
IR: 多个 Pointwise 节点
    │  输入是小粒度的计算单元
    │
    ▼ Scheduler._init()
SchedulerNode 列表
    │  节点包装：带调度信息的节点
    │
    ▼ 依赖分析 + 融合
FusedSchedulerNode (融合后)
    │  依赖分析 + 贪心融合：大粒度的计算单元
    │
    ▼ 内存规划
优化后的调度图
    │  内存优化：带内存决策的调度图
    │
    ▼ scheduler.codegen()
Triton/C++ Kernel 代码
    │  kernel 代码生成 + host 代码生成
    │
    ▼ CompiledFxGraph
可调用的 Python 对象
    │  包含：编译后的函数 + 源代码 + 缓存信息
```

## 依赖分析

依赖分析在 `torch/_inductor/dependencies.py`，它回答的核心问题是：两个 IR 节点能否融合？依赖有三种类型：

```text
MemoryDep(name, index, var_names, size)  ── 精确的内存区域读写依赖
    │ 例：节点 A 写 buf0[0:s0, 0:s1]，节点 B 读 buf0[0:s0, 0:s1]
    │ → B 依赖 A（必须 A 先执行）
    │ → 但如果 A 和 B 操作不重叠的内存区域，则可以并行

StarDep(name)  ── 整个 buffer 的读写依赖（不跟踪具体索引）
    │ 用于无法精确分析内存访问模式的操作

WeakDep(name)  ── 弱依赖（仅影响排序，不阻止融合）
    │ 用于 mutation 排序约束
```

`MemoryDep` 记录的是精确的内存区域。节点 A 写 `buf0[0:s0, 0:s1]`、节点 B 读同一区域时，B 依赖 A，必须 A 先执行；如果 A 和 B 操作的是不重叠的内存区域，两者可以并行。`StarDep` 作用于整个 buffer，不跟踪具体的索引，用于无法精确分析内存访问模式的操作。`WeakDep` 只影响排序，不阻止融合，用于原地修改（mutation）的排序约束。

读写信息由 `extract_read_writes()` 函数收集，它的做法是先安装一个分析用的 handler，再运行 loop body 函数。依赖的层次体系、`extract_read_writes()` 收集到的信息的字段，以及依赖图的建立过程见 [08-依赖分析](08-依赖分析.md)。

## `CompiledFxGraph`：编译产物的封装

`CompiledFxGraph` 在 `torch/_inductor/output_code.py:445`，是整条管线的最后一个环节。它把编译得到的函数连同调试和缓存需要的信息包装成一个可以调用的对象：

```python
class CompiledFxGraph(OutputCode):
    """
    编译完成后的可调用对象。包装了：
    - current_callable: 实际运行的 Python 函数
    - source_code: 生成的源代码（用于调试）
    - cache_key: 缓存键
    - constants: 编译时固定的常量
    """

    def __call__(self, *args):
        # 1. 输入对齐检查
        # 2. 调用 compiled function
        # 3. 返回结果
```

调用它时做三件事：检查输入是否对齐，调用编译出来的函数，返回结果。`output_code.py` 里还有 `CompiledAOTI`，它与 `CompiledFxGraph` 一起封装编译结果，管理缓存的序列化、CUDA Graph 的配置和常量的绑定。

## IR 的执行方式：原语操作、延迟求值与 `V.ops`

前面走读的几个函数之所以能协同工作，靠的是下面这些机制。它们不局限于某一个编译阶段，所以单独列出。这一组的四个机制回答的是 IR 怎样表示、怎样执行。

### Define-by-Run IR：用 Python 函数定义循环体

Inductor 的 IR 是边执行边定义的（Define-by-Run），与 TensorFlow 的静态图（static graph）不同：IR 在 Python 解释器里逐步构建，每执行一个算子就立即生成对应的 IR 节点，构建过程因此可以利用 Python 的全部控制流能力。

下面是 `torch.log2(x)` 的 Inductor IR 中的循环体函数（论文 Figure 2）：

```python
def inner_fn_buf0(index):
    i0, i1 = index
    tmp0 = ops.load("arg0_1", i0 * s1 + i1)      # 从输入 buffer 加载
    tmp1 = ops.log(tmp0)                            # 计算 log
    tmp2 = ops.constant(1.4426950408889634, torch.float32)  # 1/ln(2)
    tmp3 = ops.mul(tmp1, tmp2)                      # log(x) * (1/ln(2)) = log2(x)
    return tmp3
```

关于这段代码有五点需要说明。

- `inner_fn_buf0` 是一个普通的 Python 函数，这就是 define-by-run 的含义：IR 就是用可以执行的 Python 代码定义的循环体。
- `s0`、`s1` 是 SymPy 符号变量，代表动态的 tensor 大小。
- `ops.load`、`ops.log`、`ops.mul` 等是 Inductor 的 54 个原语操作。
- `TensorBox`、`StorageBox`、`ComputedBuffer` 是延迟求值的三层包装。
- 这个函数最初不是作为一个平坦的单一函数构建的，而是由多个小函数闭包组合而成：`ops.mul` 所在的函数调用 `ops.log` 所在的函数，后者又调用加载输入的函数。

完整的 IR 结构（`TensorBox`、`StorageBox`、`ComputedBuffer` 的包装）见 [05-中间表示](05-中间表示-数据结构与设计思想.md)，`V.ops` 虚拟化机制见 [04-基础设施](04-基础设施-Virtualized与Handler协议.md)。

### 54 个原语操作

论文第 4.3 节列出了 Inductor loop-level IR 的全部原语操作，共 54 个，按用途分成下面几类：

| 类别 | 操作 | 说明 |
|---|---|---|
| 内存访问 | `ops.load`、`ops.store` | 按 buffer 名加 SymPy 索引读写 Tensor 内存 |
| 规约 | `ops.reduction` | 类似 `ops.store`，写入时隐式地做规约。支持 argmin、argmax、any、max、min、prod、sum、xor_sum、welford_combine |
| 索引转换 | `ops.index_expr` | 把 SymPy 表达式转换成计算值，用于从索引到计算的转换 |
| 间接索引 | `ops.indirect_indexing` | 把计算值转换成 SymPy 表达式，为此引入动态绑定的符号变量，用于 gather 和 scatter |
| 条件执行 | `ops.masked` | 接受一个条件和一个 Python 函数，映射成 Triton 的 mask 或者 C++ 的条件语句 |
| 随机数 | `ops.load_seed`、`ops.rand`、`ops.randn`、`ops.randint64` | 生成随机数 |
| 逐元素数学 | 40 个以上 | abs、sin、cos、exp、log、sqrt、div、mul、add 等 |

这些操作都通过 `V.ops` 虚拟化机制分发，换一个 handler 就得到另一种语义，例如代码生成、分析、优化。

### 延迟求值：`TensorBox`、`StorageBox`、`Buffer`

Inductor 在 lowering 时不生成代码，而是构建一张延迟求值的 IR 图，计算发生的时点因此与 eager 模式不同：

```text
传统 eager 执行：
┌─────────────────────────────────────────────────────┐
│  用户代码: result = a + b                           │
│         │                                          │
│         ▼ 立即计算                                 │
│  计算: tmp = a + b                                 │
│         │                                          │
│         ▼ 返回                                      │
│  返回: result (已占用内存)                           │
└─────────────────────────────────────────────────────┘

Inductor 延迟执行：
┌─────────────────────────────────────────────────────┐
│  用户代码: result = a + b                          │
│         │                                          │
│         ▼ 包装 (不计算)                             │
│  包装: TensorBox(StorageBox(Pointwise(...)))       │
│         │                                          │
│         ▓ 返回                                      │
│  返回: result (描述对象，未计算)                    │
│         │                                          │
│         ▓ 当需要时 (realize())                      │
│  计算: 实际执行 Pointwise inner_fn                 │
└─────────────────────────────────────────────────────┘
```

在 eager 模式下，`result = a + b` 这行代码立即计算，返回的 result 已经占用了内存。在 Inductor 里，`a + b` 在 lowering 阶段只被包装成 `TensorBox(StorageBox(Pointwise(...)))`，返回的 result 是一个描述对象，没有计算。到需要的时候调用 `realize()`：TensorBox 被物化成 `Buffer`，这个节点从此时起才进入调度和代码生成，它描述的计算由调度器统一安排执行。

延迟求值由三层包装实现：

1. `TensorBox` 包装一个数据引用。它支持 view 操作（reshape、permute 等），而不实际生成代码。
2. `StorageBox` 管理存储，记录这个对象是否已经 realize（物化）。
3. `Buffer` 是实际的命名存储单元，对应生成的代码里的一个变量。

三层包装里，`ComputedBuffer` 是 `Buffer` 的一种，指由计算产生的 buffer。

延迟求值把计算的描述和计算的执行分开了：描述分散地产生，执行则等到调度器看到完整的 IR 图之后统一安排。Inductor 需要延迟求值有三个原因。

- inlining 依赖它。如果 lowering 时就物化，就没有办法把逐元素操作的函数体复制到消费者里。
- layout 优化依赖它。`FlexibleLayout` 允许到调度阶段才决定最终的 layout。
- 内存优化依赖它。调度器看到完整的 IR 图之后，才能做全局的内存规划。

除此之外，延迟求值的 IR 图还支持动态形状的传播。

`realize()` 的递归过程见 [05-中间表示](05-中间表示-数据结构与设计思想.md)，`FlexibleLayout` 与 `FixedLayout` 的区别见 [07-Lowering](07-Lowering-从FX图到Inductor-IR.md)。

### `V.ops`：给同一个循环体换 handler

`V` 定义在 `torch/_inductor/virtualized.py`，它提供线程局部、动态作用域的全局变量。其中 `V.ops` 的作用是让同一个循环体函数在不同阶段有不同的语义：

```python
from torch._inductor.virtualized import V, ops

# 编译时：安装代码生成 handler
with V.set_ops_handler(codegen_handler):
    loop_body()  # 生成代码

# 分析时：安装分析 handler
with V.set_ops_handler(analysis_handler):
    loop_body()  # 收集信息

# 传播时：安装传播 handler
with V.set_ops_handler(dtype_prop_handler):
    loop_body()  # 传播 dtype
```

这里的 `loop_body` 是循环体的函数。`loop_body.py` 里的 `LoopBody` 把 IR 的循环体表示成可以调用的函数，并通过 `V.ops` 挂接执行的语义。同一个 `loop_body` 函数通过替换 `V.ops` 得到不同的语义，可以分别用来生成代码、收集信息、传播 dtype。这就是 define-by-run IR 的含义。

`V` 的实现是 `Virtualized` 类。它用一个线程局部的变量来实现策略的动态切换，handler 因此不必在所有函数的签名里显式传递：

```python
class Virtualized(Generic[T]):
    """线程局部、动态作用域的全局变量"""
    def __init__(self, vname, default):
        self._key = f"__torchinductor_{vname}"  # 存储在 threading.local() 上
        self._default = default

    def _set_handler(self, value):
        prior = self._get_handler()
        setattr(threadlocal, self._key, value)

        @contextmanager
        def ctx():
            try:
                yield
            finally:
                # 退出 with 块时恢复之前的 handler
                self._set_handler(prior)
        return ctx()

    def _get_handler(self):
        return getattr(threadlocal, self._key, self._default)
```

`_set_handler` 先记下当前的 handler，再把新的 handler 写到线程局部存储上，然后返回一个上下文管理器；退出 `with` 块时，上下文管理器恢复之前的 handler。

`V` 有三种使用模式（源码注释原文）：

1. 隐式参数传递：`V.current_node`，避免在所有函数签名中传递当前节点。
2. 编译期全局状态：`V.graph`，在整个编译期间不变，但不适合做真正的全局变量。
3. Define-by-Run 解释切换：`V.ops`，替换不同的 handler，实现代码生成、分析、传播等不同的语义。

`V` 上各属性的追踪、`OpsHandler` 协议、各个 handler 的实现，以及编译的各阶段分别安装什么 handler，见 [04-基础设施](04-基础设施-Virtualized与Handler协议.md)。

## 算子分解与融合

### 算子分解示例：`log2`

分解的设计思想是把复杂算子拆成更基础的算子的组合，让优化在更细的粒度上进行。实现在 `torch/_inductor/decomposition.py`。论文第 4.2 节给出的例子是 `log2`：

```python
log2_scale = 1 / math.log(2)

@register_decomposition(torch.ops.aten.log2)
def log2(x):
    return torch.log(x) * log2_scale
```

`log2` 被分解成 `log` 加 `mul`。分解的过程是递归的：分解出来的算子被继续追踪并归一化，可能触发更多的分解，直到达到不动点，因此分解的集合不能有环。分解之后，前面的 `inner_fn_buf0` 里的 `ops.log` 和 `ops.mul` 对应的就是这两个基础算子。

分解带来的好处是：不需要为每个算子实现独立的 kernel，分解后的基础算子可以被融合，也更容易被 inlining 和 fusion 优化。代价是，分解出来的碎片如果没有被重新融合，性能会变差，这也是 inlining 与 fusion 必不可少的原因。

论文写作时，Inductor 使用了 191 个分解（算上重载是 387 个），433 个 lowering（算上重载是 1605 个）。未知算子，也就是没有注册 lowering 的算子，自动转成 fallback kernel，运行原始的 PyTorch 代码。分解表的内容和选择见 [06-FX图级优化](06-FX图级优化-pass-模式匹配与算子分解.md)，`log2` 的分解在 lowering 中怎样被使用见 [07-Lowering](07-Lowering-从FX图到Inductor-IR.md)。

### inlining 与 fusion 的区别

论文 Table 4 的消融实验说明，把 kernel 组合起来这件事发生在两个不同的阶段。

inlining 发生在 lowering 阶段，涉及 `graph.py` 和 `lowering.py`。当阈值满足时，它把逐元素 kernel 的函数体复制到所有消费者里，避免中间结果被物化（realize），让多个操作在同一个函数闭包里执行。

融合（fusion）发生在调度阶段，涉及 `scheduler.py`。它把剩下的相互独立的 kernel 组合成单个 kernel，由 `can_fuse()` 和 `score_fusion()` 两个函数控制。

两者的关系，论文的原话是：

> "The biggest speedups in TorchInductor come from combining pointwise, reduction, and scatter kernels together into a smaller number of fused kernels. Without both of those passes, TorchInductor generates slowdowns rather than speedups."
>
> TorchInductor 最大的加速来自把逐元素、规约和 scatter kernel 组合成数量更少的融合 kernel。没有这两个 pass，TorchInductor 得到的就不是加速，而是减速。

也就是说，fusion 加 inlining 是加速的最大来源：去掉它们之后，推理的加速比从 1.91 倍变成 0.80 倍，反而比 eager 模式更慢。原因在于，分解已经把大的、优化过的算子拆成了许多小算子，必须靠融合把它们重新组合起来，性能才能恢复。完整的消融实验数据见 [01-全景](01-全景-编译生命周期与数据流.md) 和 [10-调度器代码走读](10-调度器代码走读-Scheduler初始化与融合过程.md)，inlining 的实现见 [07-Lowering](07-Lowering-从FX图到Inductor-IR.md)。

### 融合算法概览

论文第 4.4 节描述了调度器（`torch/_inductor/scheduler.py`）的融合算法。它是一个贪心算法，按评分排序决定融合的顺序：`can_fuse()` 控制融合的合法性，`score_fusion()` 控制优先级，在最多 10 轮贪心循环里迭代融合直到收敛。

```text
while 还有融合机会:
    1. 找到所有融合机会 (can_fuse 检查合法性)
    2. 按 score_fusion 评分排序
    3. 对每个机会（从高到低）:
        if 仍然合法:
            应用融合
            更新相关融合机会
```

`can_fuse` 检查三件事：

- 依赖边是否允许融合；
- 后端是否支持这种融合类型，例如 Triton 支持规约-广播-规约（reduction-broadcast-reduction）这种模式，C++ 后端不支持；
- 启发式规则，例如 `aggressive_fusion` 标志。

`score_fusion` 的评分依据有三项：

- 融合的类别，逐元素融合的优先级高于规约，规约高于模板；
- 估计节省的内存流量字节数；
- 两个节点在原始图中的距离，距离近的优先融合。

`can_fuse()` 的多阶段检查和 `score_fusion()` 的计算见 [09-融合策略与调度](09-融合策略与调度.md) 与 [10-调度器代码走读](10-调度器代码走读-Scheduler初始化与融合过程.md)。

## 后端的注册、选择与代码生成

### 后端注册机制

每个后端通过 `codegen/common.py` 提供的 `register_backend_for_device()` 注册自己，登记的内容是这个后端的调度策略类（`Scheduling`）和 wrapper 生成类：

```python
# codegen/triton.py 中
register_backend_for_device("cuda", TritonScheduling, PythonWrapperCodegen)
register_backend_for_device("xpu", XPUScheduling, PythonWrapperCodegen)

# codegen/cpp.py 中
register_backend_for_device("cpu", CppScheduling, PythonWrapperCodegen)
```

调度器根据张量的设备类型，自动选用对应后端的 `Scheduling` 类和 kernel 类。注册机制在调度和代码生成两侧是怎样分派的，见 [10-调度器代码走读](10-调度器代码走读-Scheduler初始化与融合过程.md) 和 [16-代码生成代码走读与调试](16-代码生成代码走读与调试.md)。

### autotuning 流程

autotuning 为 GEMM、卷积这类有多个候选实现的操作选出最快的实现。整个过程分布在四个文件里：

1. `torch/_inductor/lowering.py` 为 GEMM、Conv 等操作注册多个候选实现。
2. `torch/_inductor/select_algorithm.py` 为每个候选创建一个 benchmark request。
3. `torch/_inductor/autotune_process.py` 在子进程里运行 benchmark。
4. 最快的实现被选中，结果缓存到 `autotune_cache`（`runtime/autotune_cache.py`）。

### 规约代码生成的两种模式

论文第 4.5 节描述了规约 kernel 的两种代码生成策略，它们由 Triton 后端（`codegen/triton.py`）实现：

1. Persistent Reduction，用于小规模的规约：整个规约维度在单个 block 里加载，数据保持在寄存器或共享内存里，直接映射到 Triton 的规约操作符。
2. Loop-Based Reduction，用于大规模的规约：用整个 block 作为累加器，在循环中迭代，循环结束时调用一次 Triton 的规约操作。

两种策略的生成代码见 [14-Kernel代码生成](14-Kernel代码生成.md) 和 [16-代码生成代码走读与调试](16-代码生成代码走读与调试.md)。

### C++ 后端的两种变体

论文第 4.6 节描述了 CPU 后端（`codegen/cpp.py`）的两种代码生成变体：

1. 向量化变体：先做分块，把大多数操作映射到 `at::vec::Vectorized` 类，每次处理 16 个元素。这与标准 PyTorch kernel 的向量化方式相同，支持多种 SIMD 指令集。
2. 非向量化变体：生成标准的 C++ 代码，使用大量的 STL 函数。

两种变体都用 `#pragma omp for` 做 OpenMP 并行化，由启发式逻辑决定并行化多少层循环。

### wrapper 的两种变体

论文第 4.7 节描述了 wrapper 代码生成的两种实现：

1. Python wrapper：更灵活，支持一些 C++ wrapper 不支持的边界情况。生成器在 `codegen/wrapper.py`。
2. C++ wrapper：开销更低。生成器在 `codegen/cpp_wrapper_cpu.py`、`cpp_wrapper_gpu.py` 和 `cpp_wrapper_mps.py`。

启用 `mode="reduce-overhead"` 时，Inductor 使用 CUDA Graphs，在 CUDA driver 层面录制和重放 kernel launch，开销比 C++ wrapper 还低。CUDA Graphs 只在安全条件满足时自动启用，遇到动态形状、非 CUDA 的 tensor 等情况会自动禁用。CUDA Graph 的管理代码在 `cudagraph_trees.py`。两种 wrapper 的生成过程和启用方式见 [15-Wrapper代码生成](15-Wrapper代码生成.md)。

### 生成的 Triton 代码：`torch.log2` 的最终输出

论文 Figure 3 是 `torch.log2` 最终生成的 Triton kernel：

```python
@pointwise(...)
@triton.jit
def kernel(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + x0, xmask)    # 加载输入
    tmp1 = tl.log(tmp0)                      # log
    tmp2 = 1.4426950408889634                 # 1/ln(2)
    tmp3 = tmp1 * tmp2                       # log2 = log * (1/ln(2))
    tl.store(out_ptr0 + x0, tmp3, xmask)     # 存储输出
```

`@pointwise` 装饰器编码了三部分样板代码：block size 的启发式选择、autotuning 和 AOT 编译。kernel 的 body 与前面的 `inner_fn_buf0` 逐行对应：`tl.load` 对应 `ops.load`，`tl.log` 对应 `ops.log`，`tl.store` 对应 `ops.store`；此外，常量 `1.4426950408889634` 对应 `ops.constant`，`tmp1 * tmp2` 对应 `ops.mul`。

这段代码有三个要点。

- 二维的 strided load 被化简成了 contiguous load，因为索引分析发现访问是连续的。对照两段代码可以看到这一点：`inner_fn_buf0` 按 `i0 * s1 + i1` 访问一个二维的索引，生成的代码里只有一维的 `x0 = xindex`。
- CSE 在打印代码行时通过缓存实现，中间变量依次命名为 `tmp0`、`tmp1` 等。
- block size 不能整除大小时，末尾的元素用 mask 屏蔽，即 `xmask = xindex < xnumel`。

从 SymPy 表达式到指针算术的索引计算过程见 [14-Kernel代码生成](14-Kernel代码生成.md) 和 [16-代码生成代码走读与调试](16-代码生成代码走读与调试.md)，分块的原理见 [11-Tiling专题](11-Tiling专题.md)。

## 动态形状

论文第 5 节专门讨论动态形状（dynamic shapes）的支持。Inductor 用符号形状表示张量的大小：大小用 SymPy 符号变量（例如 `s0`、`s1`）表示，而不是具体的数值。相关的机制有五项：

| 机制 | 说明 |
|---|---|
| SymPy 符号变量 | 张量大小用 SymPy 符号表示（如 `s0`、`s1`），所有索引和形状计算都在符号域进行 |
| 0/1 特化 | 输入大小为 0 或 1 时直接视为常数并添加 guard，不做符号推理。PyTorch 的代码经常判断 size 是否等于 0（例如空张量总是 contiguous），0/1 特化因此大幅简化了符号推理 |
| Size Hint | 每个符号变量有一个 hint，即首次 JIT 编译时的具体值，用来确定控制流的分支：只选择一个分支并添加 guard，不需要表示条件表达式 |
| Hint-Free（Unbacked）符号整数 | 来自数据依赖操作（如 `.nonzero()`、`.item()`）的大小变量，实际值未知。不能对它做控制流，必须 graph break |
| Meta Functions | 为所有算子定义 meta 函数，在输入的符号形状上传播输出的形状，覆盖 2657/3028 个算子 |

动态形状推理的核心实现是 `torch/_inductor/sizevars.py` 里的 `SimplifyIndexing`，它在编译过程中增量地化简 SymPy 表达式。除此之外，`sizevars.py` 还用 `sympy` 化简索引表达式、生成长度断言，是 Inductor 支持动态形状的核心组件。

符号形状在 Dynamo 一侧怎样产生（`ShapeEnv` 与 `SymInt`）见 [03-前端与周边系统](03-前端与周边系统-Dynamo-guard与符号形状.md)；符号形状进入 Inductor 之后对索引表达式和依赖分析的影响见 [05-中间表示](05-中间表示-数据结构与设计思想.md) 和 [08-依赖分析](08-依赖分析.md)。

## 小结

这一章的主要结论有四条。

1. `torch/_inductor/` 下的文件按功能分为十三类。编译的主线是 `compile_fx.py`（入口与编排）、`fx_passes/`（FX 图优化）、`graph.py` 加 `lowering.py`（lowering，产出由 `ir.py` 定义的 IR）、`scheduler.py`（调度与融合）、`codegen/`（kernel 与 wrapper 的代码生成）、`output_code.py`（封装成 `CompiledFxGraph`）。
2. 这条主线的各个阶段与经典编译器的前端、IR 构建、优化、指令选择、调度、代码生成一一对应。Inductor 采用多遍结构，换来的是每个阶段可以独立地设计、测试和替换。
3. 几个贯穿各阶段的机制都建立在"同一段 Python 代码换一种解释"之上：IR 是可以执行的 Python 闭包（Define-by-Run），`V.ops` 给这段闭包换 handler，延迟求值让 IR 节点在 realize 之前仍然可以被复制到消费者里。
4. 加速的最大来源是 lowering 阶段的 inlining 加上调度阶段的 fusion。分解把大的算子拆成小的算子之后，要靠这两个 pass 把它们重新组合起来。
