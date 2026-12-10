# 附录 E：术语表

本附录收录第四篇出现的术语。E.1 说明两级 IR 的标注约定，这是读 IR 和源码时随时要用到的。之后是五张术语表：编译器通用术语、MLIR 术语、GPU 与并行计算术语、Triton 术语、Ascend 与 NPU 术语，最后是缩写速查。每张表的组内按英文字母顺序排列，"讲解章节"一列指出讲义中讲解这个术语的章节。

关于译名有两点约定。第一，"中文"一列给出术语的中文译名，供对照使用；正文对 lowering、pass、layout、kernel、buffer 这几个词保留英文写法，表里对应的译名（layout 的"布局"、kernel 的"内核函数"）不用于正文。第二，Triton 的 tile 在本讲义中译作"块"，tiling 译作"分块"；"基本块"指 basic block，"线程块"指 thread block，它们和 tile 的"块"不是同一个概念。

## E.1 两级 IR 的标注约定

Triton 有两级 IR：TTIR 是硬件无关的数据流 IR，TTGIR 是 GPU 硬件感知的并行化 IR。读 IR 时先看操作名的前缀，前缀表明这个操作属于哪一级：

- 讨论 TTIR 时，操作用 `tt.` 前缀，例如 `tt.load`、`tt.reduce`。
- 讨论 TTGIR 时，操作用 `ttg.` 前缀，例如 `ttg.local_load`、`ttg.async_copy_global_to_local`。

前缀就是方言的命名空间：`tt` 是 TTIR 方言，`ttg` 是 TTGIR（TritonGPU）方言。layout 系统只存在于 TTGIR 一层；在 TTIR 一层，类型上只有一个 `tt.encoding` 属性作为占位符。

两级 IR 的区别汇总如下：

| | TTIR | TTGIR |
|---|---|---|
| 定位 | 硬件无关的数据流 IR | GPU 硬件感知的并行化 IR |
| 方言前缀 | `tt` | `ttg` |
| 操作举例 | `tt.load`、`tt.store`、`tt.reduce`、`tt.dot`、`tt.func`、`tt.call`、`tt.return` | `ttg.local_alloc`、`ttg.local_load`、`ttg.local_store`、`ttg.async_copy_global_to_local`、`ttg.convert_layout`、`ttg.barrier` |
| layout | 只有 `tt.encoding` 占位符 | layout（encoding）系统只出现在这一层 |
| 方言定义的位置 | `triton/include/triton/Dialect/Triton/IR/` | `triton/include/triton/Dialect/TritonGPU/IR/` |
| 讲解章节 | [06](06-MLIR基础设施与TTIR.md) | [07](07-TTGIR设计.md) |

## E.2 编译器通用术语

这一组是编译器领域的通用概念。编译器的基本结构（前端、优化器、后端）和 IR 在第 04 章介绍，完整的编译管线在导论第 01 章走一遍。循环优化在第 10 章；指令选择、指令调度、寄存器分配的理论分别在第 12、13、14 章；JIT 编译和自动调优在第 16、17 章。MLIR 特有的概念单列在 E.3。

| 术语 | 中文 | 释义 | 讲解章节 |
|---|---|---|---|
| Abstract Syntax Tree (AST) | 抽象语法树 | 源代码经过语法分析之后生成的树状中间表示，每个节点代表源码中的一个语法结构。Triton 以 Python `ast` 模块生成的 AST 作为编译的起点。 | [05](05-Triton编程语言设计.md)、[08](08-语义分析与类型系统.md)、[16](16-JIT编译系统与缓存.md) |
| Ahead-Of-Time Compilation (AOT) | 预编译 / 静态编译 | 在程序运行之前把源代码编译成机器码的编译模式，与即时编译（JIT）相对。 | [16](16-JIT编译系统与缓存.md) |
| Alias Analysis | 别名分析 | 分析程序里的多个指针是否指向同一个内存地址。Triton 用它判断 buffer 之间能否共用内存空间。 | [14](14-寄存器分配与内存管理.md) |
| Autotuning | 自动调优 | 搜索不同的编译配置参数（例如 `BLOCK_SIZE`、`num_warps`、`num_stages`、`num_ctas`），从中找出性能最好的一组。Triton 的 `autotuner.py` 实现了这个功能。 | [17](17-Autotuning.md) |
| Back-End | 后端 | 编译器中把优化后的 IR 翻译成目标机器码的阶段。Triton 的后端包括 TTGIR → LLVM IR → PTX → CUBIN 这几步。 | [04](04-编译器导论与Triton全景.md)、[15](15-后端代码发射.md) |
| Basic Block | 基本块 | 只有一个入口和一个出口的线性指令序列，是控制流图（CFG）的基本构建单元。MLIR 中 Block 的结构见 E.3 的 Block 一条。 | [06](06-MLIR基础设施与TTIR.md)、[附录 B](附录B-MLIR速查.md) |
| Calling Convention | 调用约定 | 规定函数调用时参数怎样传递、返回值怎样返回、哪些寄存器需要保存和恢复的一组规则。 | [16](16-JIT编译系统与缓存.md) |
| Code Generation (Codegen) | 代码生成 | 编译器后端把高层 IR 翻译成目标机器码（或汇编）的过程。 | [12](12-指令选择.md)、[15](15-后端代码发射.md) |
| Common Subexpression Elimination (CSE) | 公共子表达式消除 | 一种编译器优化：同一个表达式被计算多次时，只计算一次，之后复用结果。 | [10](10-循环优化.md)、[06](06-MLIR基础设施与TTIR.md) |
| Compilation Pipeline | 编译管线 | 编译器的各个阶段按顺序组成的处理链条。Triton 的管线是 TTIR → TTGIR → LLVM IR → PTX → CUBIN。 | [01](01-导论-kernel全流程.md)、[04](04-编译器导论与Triton全景.md) |
| Compiler | 编译器 | 把用一种编程语言（源语言）写的程序翻译成另一种语言（目标语言）的等价程序的软件。 | [04](04-编译器导论与Triton全景.md) |
| Constant Folding | 常量折叠 | 在编译期计算常量表达式的值，避免运行时重复计算。Triton 用 `constexpr` 机制实现常量折叠。 | [08](08-语义分析与类型系统.md) |
| Control Flow Graph (CFG) | 控制流图 | 以基本块为节点、以控制流转移为边的有向图，表示程序的执行路径。 | [06](06-MLIR基础设施与TTIR.md)、[12](12-指令选择.md) |
| Dead Code Elimination (DCE) | 死代码消除 | 删除对程序输出没有影响的代码，也就是计算结果从未被使用的操作。 | [04](04-编译器导论与Triton全景.md)、[06](06-MLIR基础设施与TTIR.md) |
| Dependence Analysis | 依赖分析 | 分析程序中语句之间的数据依赖关系（读后写、写后读、写后写），它是循环优化等变换的前置条件。 | [10](10-循环优化.md) |
| Dominator Tree | 支配树 | 描述基本块之间支配关系的树结构。基本块 A 支配基本块 B，是指从入口到 B 的每条路径都经过 A。 | — |
| Front-End | 前端 | 编译器中把源代码翻译成中间表示（IR）的阶段。Triton 的前端把 Python 写的 Triton DSL 翻译成 TTIR。 | [04](04-编译器导论与Triton全景.md)、[05](05-Triton编程语言设计.md) |
| Graph Coloring | 图着色 | 一种寄存器分配算法（Chaitin-Briggs），它把"将变量映射到寄存器"的问题转化成对干涉图做 k-着色的问题。 | [14](14-寄存器分配与内存管理.md) |
| Inline Expansion | 内联展开 | 把被调用函数的函数体复制到调用点，从而消除函数调用的开销。Triton 中 Python 函数的调用被 inline 成一条 TTIR 操作序列。 | [08](08-语义分析与类型系统.md) |
| Instruction Selection | 指令选择 | 把编译器 IR 中的操作映射成目标机器指令的过程。在 Triton 中，它表现为 TTGIR → LLVM IR 的转换。 | [12](12-指令选择.md) |
| Instruction Scheduling | 指令调度 | 重新排列指令的执行顺序，使硬件单元的利用率更高、流水线停顿更少。Triton 的软件流水线（software pipelining）是一种指令调度技术。 | [13](13-软件流水线与Warp-Specialization.md) |
| Interference Graph | 干涉图 | 寄存器分配中使用的图：节点是变量，边表示两个变量同时活跃，因此不能分配到同一个寄存器。 | [14](14-寄存器分配与内存管理.md) |
| Intermediate Representation (IR) | 中间表示 | 编译器中连接前端和后端的程序表示形式，抽象层次在源代码和目标代码之间。Triton 使用两级 IR：TTIR 和 TTGIR。 | [04](04-编译器导论与Triton全景.md)、[06](06-MLIR基础设施与TTIR.md)、[07](07-TTGIR设计.md) |
| Just-In-Time Compilation (JIT) | 即时编译 | 在程序运行时（而不是运行之前）进行编译的模式。Triton 默认使用 JIT 编译，每次 kernel launch 之前编译，或者从缓存里加载编译结果。 | [16](16-JIT编译系统与缓存.md) |
| Liveness Analysis | 活跃范围分析 | 一种数据流分析，确定每个变量在程序的哪些点上活跃，也就是它的值还可能被后面的代码使用。它是寄存器分配的基础。 | [14](14-寄存器分配与内存管理.md) |
| Loop Peeling | 循环剥离 | 把循环的前几次或后几次迭代分离出来，成为独立的基本块，以消除边界条件检查，或者为后续的优化创造条件。 | [10](10-循环优化.md) |
| Loop Tiling (Strip-Mining) | 循环分块 | 把一个大循环分解成两层嵌套的循环：外层遍历各个块（tile），内层在块内迭代。Triton 的 tile 编程模型与这种形式直接对应。 | [10](10-循环优化.md) |
| Loop Unrolling | 循环展开 | 把循环体复制多份，减少循环控制的开销，同时增加指令级并行度。 | [10](10-循环优化.md) |
| Lowering | 保留英文 | 把高层 IR 的操作翻译成低层 IR 操作序列的过程，例如 TTIR → TTGIR 的 lowering。 | [09](09-TTIR到TTGIR的lowering.md) |
| Optimizer | 优化器 | 编译器中对 IR 做变换、提高最终代码运行效率的阶段。 | [04](04-编译器导论与Triton全景.md) |
| Peephole Optimization | 窥孔优化 | 在一个小的指令窗口（"窥孔"）内做局部替换的优化技术。 | [12](12-指令选择.md) |
| Register Allocation | 寄存器分配 | 把活跃变量映射到处理器上数量有限的物理寄存器的过程。Triton 把这项工作交给 LLVM 后端。 | [14](14-寄存器分配与内存管理.md) |
| SSA (Static Single Assignment) | 静态单赋值 | 一种 IR 性质：程序中的每个变量只被赋值一次。MLIR 的 SSA 值（Value）遵守这一性质。 | [06](06-MLIR基础设施与TTIR.md)、[08](08-语义分析与类型系统.md) |
| Software Pipelining (Pipelining) | 软件流水线 | 一种编译优化技术，通过重叠计算与数据传输来隐藏延迟。作为指令调度技术，它让循环中不同迭代的执行重叠；Triton 用它把循环里的数据拷贝（global → shared）与计算重叠执行，并通过双缓冲隐藏内存延迟。 | [13](13-软件流水线与Warp-Specialization.md) |
| Spilling | 溢出 | 寄存器分配中，物理寄存器不足时把变量的值临时写入内存（栈）的操作。 | [14](14-寄存器分配与内存管理.md) |
| Type Inference | 类型推断 | 编译器自动推导变量或表达式的类型，不需要程序员显式标注。 | [08](08-语义分析与类型系统.md) |
| Type System | 类型系统 | 编程语言或 IR 中用来给值分类的规则集合。Triton 的类型系统包括浮点、整数、指针、张量、内存描述符等类型。 | [08](08-语义分析与类型系统.md) |
| Use-Def Chain | 用-定链 | 数据流分析中使用的数据结构，记录每个变量的使用点对应的定义点。layout 传播算法建立在 use-def 链上。 | [09](09-TTIR到TTGIR的lowering.md) |

"讲解章节"一列是破折号的术语只在附录 A 的 EaC 概念列表里出现，讲义正文没有单独讲解。

## E.3 MLIR 术语

这一组是 MLIR 基础设施的术语。本篇需要的 MLIR 概念在第 06 章讲解；Operation、Dialect、Region、Block、Pass、Pattern Rewrite 这些概念的定义和用法可以查[附录 B](附录B-MLIR速查.md)，TableGen 定义的索引见[附录 D](附录D-TableGen定义索引.md)。MLIR 本身更完整的讲解在第五篇，可以从 [05-MLIR在编译器学科中的位置](../05-MLIR基础设施/05-MLIR在编译器学科中的位置.md) 读起。

| 术语 | 中文 | 释义 | 讲解章节 |
|---|---|---|---|
| Attribute | 属性 | MLIR 中附加在 Operation 上的编译期常量元数据，例如缓存策略、舍入模式。在 TableGen 中用 `I32EnumAttr` 等方式定义。 | [06](06-MLIR基础设施与TTIR.md)、[附录 B](附录B-MLIR速查.md)、[附录 D](附录D-TableGen定义索引.md) |
| Block | 基本块 | 含义见基本块（basic block）。在 MLIR 中，Block 是 Operation 的有序列表，以一个 terminator operation 结尾，可以带有 block argument。 | [06](06-MLIR基础设施与TTIR.md)、[附录 B](附录B-MLIR速查.md) |
| Block Argument | 基本块参数 | MLIR 中 Block 的参数，作用类似函数参数，用来向 Block 里传入值；它取代了 LLVM IR 中的 phi 节点。 | [06](06-MLIR基础设施与TTIR.md)、[附录 B](附录B-MLIR速查.md) |
| Canonicalization | 规范化 | 把 IR 里的表达式化简成标准（规范）形式的过程，例如把 `x + 0` 化简为 `x`。它由 Pattern Rewrite 规则实现。 | [06](06-MLIR基础设施与TTIR.md)、[附录 B](附录B-MLIR速查.md) |
| Dialect | 方言 | MLIR 的核心扩展机制：把一组相关的 Operation、Type、Attribute 放在同一个命名空间下。Triton 定义了 `tt`（TTIR）和 `ttg`（TTGIR）等方言。 | [03](03-导论-Dialect与Pass流水线.md)、[06](06-MLIR基础设施与TTIR.md) |
| DialectConversion | 方言转换 | MLIR 提供的框架，把一种方言的 Operation 系统性地转换成另一种方言的 Operation。Triton 的 TTIR → TTGIR lowering 就是基于它实现的。 | [09](09-TTIR到TTGIR的lowering.md) |
| MLIR | MLIR（多层次中间表示） | LLVM 社区开发的编译器基础设施框架。它的核心特征是可扩展的 Dialect 系统和对渐进式 lowering 的支持。 | [03](03-导论-Dialect与Pass流水线.md)、[06](06-MLIR基础设施与TTIR.md)、[附录 B](附录B-MLIR速查.md) |
| Operation (Op) | 操作 | MLIR 中最基本的计算单元，相当于 LLVM IR 里的指令（instruction）。每个 Op 属于一个 Dialect，有唯一的名称（如 `tt.load`）、输入 operand、输出 result、attribute 和 region。 | [06](06-MLIR基础设施与TTIR.md)、[附录 B](附录B-MLIR速查.md) |
| Pass | 保留英文 | MLIR 中对 IR 做一次转换或分析的执行单元。一个编译管线由多个 pass 按顺序执行组成。 | [03](03-导论-Dialect与Pass流水线.md)、[06](06-MLIR基础设施与TTIR.md)、[附录 B](附录B-MLIR速查.md) |
| Pattern Rewrite | 模式重写 | MLIR 的声明式 IR 重写机制：开发者定义匹配什么样的 IR 模式、怎样重写，MLIR 自动把这些规则应用到 IR 上。 | [06](06-MLIR基础设施与TTIR.md)、[附录 B](附录B-MLIR速查.md) |
| Region | 区域 | MLIR 中附属于 Operation 的基本块列表容器，用来表示循环体（`scf.for`）、条件分支（`scf.if`）、规约的组合函数（`tt.reduce`）等嵌套结构。 | [06](06-MLIR基础设施与TTIR.md)、[附录 B](附录B-MLIR速查.md) |
| TableGen | TableGen | LLVM 和 MLIR 的声明式元编程语言，用来定义 Operation、Type、Attribute 等。`.td` 文件由 `mlir-tblgen` 处理，生成 C++ 代码。 | [06](06-MLIR基础设施与TTIR.md)、[附录 D](附录D-TableGen定义索引.md) |
| Terminator Operation | 终止操作 | Block 中排在最后的 Operation，它必须带有后继，例如 `tt.return`、`scf.yield`、`cf.br`。 | [06](06-MLIR基础设施与TTIR.md)、[附录 B](附录B-MLIR速查.md) |
| Type | 类型 | MLIR 类型系统的基本单元。 | [06](06-MLIR基础设施与TTIR.md)、[08](08-语义分析与类型系统.md) |

## E.4 GPU 与并行计算术语

这一组是 GPU 和并行计算的术语。GPU 的执行模型（SIMT、线程、warp、线程块）、内存层次和 warp 调度在第 04 章介绍；合并访问、共享内存的分配与同步在第 11 章；软件流水线和 warp specialization 在第 13 章；PTX 和 SASS 在第 15 章；NVIDIA（Ampere、Hopper）、AMD（CDNA）、Ascend（达芬奇架构）三种硬件的参数和编程模型对比见[附录 C](附录C-GPU体系结构速查.md)。

| 术语 | 中文 | 释义 | 讲解章节 |
|---|---|---|---|
| Bank Conflict | bank 冲突 | 共享内存中多个线程同时访问同一个 bank 里的不同地址时产生的冲突。发生冲突时访问被串行化，带宽下降。 | [07](07-TTGIR设计.md)、[11](11-内存优化.md) |
| Barrier | 屏障 / 同步栅 | GPU 编程中的同步原语，保证 CTA 内的所有线程都到达同一点之后才继续执行。Triton 中对应 `ttg.barrier`。 | [11](11-内存优化.md)、[13](13-软件流水线与Warp-Specialization.md) |
| Coalesced Access (Coalescing) | 合并访问 | GPU 全局内存访问的一种优化模式：一个 warp 内的线程访问连续的全局内存地址，多次访问因此合并成一次或几次内存事务，带宽利用率最高。 | [11](11-内存优化.md)、[04](04-编译器导论与Triton全景.md) |
| Compute Unit (CU) | 计算单元 | AMD GPU 的核心计算单元，相当于 NVIDIA 的 SM。 | [附录 C](附录C-GPU体系结构速查.md) |
| Constant Memory | 常量内存 | GPU 上只读、带缓存的全局内存区域，适合所有线程读取同一个值的场景。 | [15](15-后端代码发射.md) |
| Cooperative Thread Array (CTA) / Thread Block | 协作线程阵列 / 线程块 | 一组线程的集合，集合内的线程共享 Shared Memory 并且可以相互同步，它是 GPU 编程中线程的基本组织单位。CTA 是 CUDA 对线程块的叫法。 | [04](04-编译器导论与Triton全景.md)、[07](07-TTGIR设计.md)、[附录 C](附录C-GPU体系结构速查.md) |
| CUDA | CUDA | NVIDIA 的并行计算平台和编程模型，开发者可以用 C++ 编写 GPU kernel。 | [04](04-编译器导论与Triton全景.md)、[05](05-Triton编程语言设计.md) |
| CUDA Core | CUDA 核心 | NVIDIA GPU 中执行标量算术运算（FP32/INT32）的硬件单元。 | [附录 C](附录C-GPU体系结构速查.md) |
| Double Buffering | 双缓冲 / 乒乓缓冲 | 用两块 buffer 交替工作：一块用于计算，另一块用于加载数据，以此隐藏数据传输的延迟。 | [13](13-软件流水线与Warp-Specialization.md) |
| DRAM | 动态随机存取存储器 | GPU 上用作全局内存的大容量、高延迟内存（通常是 HBM）。 | [04](04-编译器导论与Triton全景.md)、[附录 C](附录C-GPU体系结构速查.md) |
| Grid | 网格 | 一次 GPU kernel launch 中全部 CTA 的集合。 | [05](05-Triton编程语言设计.md)、[07](07-TTGIR设计.md)、[附录 C](附录C-GPU体系结构速查.md) |
| HBM (High Bandwidth Memory) | 高带宽内存 | 现代 GPU 使用的高带宽 DRAM，通过硅中介层与 GPU 芯片互连，提供 TB/s 量级的带宽。 | [07](07-TTGIR设计.md)、[11](11-内存优化.md)、[附录 C](附录C-GPU体系结构速查.md) |
| Kernel | 内核函数 | 在 GPU 上由大量线程并行执行的函数。在 Triton 中用 `@triton.jit` 装饰器定义。 | [05](05-Triton编程语言设计.md)、[16](16-JIT编译系统与缓存.md) |
| L1 Cache | 一级缓存 | GPU SM 内部的底层数据缓存，通常与 Shared Memory 共用同一块片上 SRAM，两者的划分比例可以配置。 | [11](11-内存优化.md)、[附录 C](附录C-GPU体系结构速查.md) |
| L2 Cache | 二级缓存 | GPU 上所有 SM 共享的更大容量的缓存（A100 为 40 MB，H100 为 50 MB）。 | [11](11-内存优化.md)、[17](17-Autotuning.md)、[附录 C](附录C-GPU体系结构速查.md) |
| Latency Hiding | 延迟隐藏 | GPU 在一个 warp 等待内存时切换到另一个就绪的 warp 去执行，从而把内存访问延迟隐藏起来的机制。 | [04](04-编译器导论与Triton全景.md)、[13](13-软件流水线与Warp-Specialization.md) |
| Lockstep Execution | 锁步执行 | SIMT 架构中，一个 warp 内的所有线程在同一个周期执行同一条指令。 | [04](04-编译器导论与Triton全景.md) |
| Memory Hierarchy | 内存层次 | GPU 中从寄存器（最快、最小）到 HBM（最慢、最大）的分层存储结构。 | [07](07-TTGIR设计.md)、[11](11-内存优化.md)、[附录 C](附录C-GPU体系结构速查.md) |
| Occupancy | 占用率 | GPU SM 上实际驻留的活跃 warp 数与理论上最多可调度的 warp 数之比。较高的占用率有助于延迟隐藏。 | [17](17-Autotuning.md)、[15](15-后端代码发射.md)、[附录 C](附录C-GPU体系结构速查.md) |
| PTX (Parallel Thread Execution) | 并行线程执行 | NVIDIA GPU 的虚拟指令集架构（ISA），是 CUDA C++ 与机器码（SASS）之间的抽象层。 | [15](15-后端代码发射.md)、[12](12-指令选择.md) |
| Register File | 寄存器文件 | GPU SM 上的高速存储。每个线程拥有私有的寄存器，访问延迟接近零。 | [07](07-TTGIR设计.md)、[11](11-内存优化.md)、[附录 C](附录C-GPU体系结构速查.md) |
| SASS (Streaming Assembler) | 流式汇编器 / 机器码 | NVIDIA GPU 实际执行的底层机器指令，由 PTX 汇编器（`ptxas`）从 PTX 生成。它通常没有公开的文档。 | [15](15-后端代码发射.md)、[12](12-指令选择.md) |
| Shared Memory | 共享内存 | GPU SM 中的片上 SRAM，同一个 CTA 内的所有线程都可以访问。CUDA 中通过 `__shared__` 使用；Triton 中通过 `ttg.local_alloc` 加 `ttg.local_load` 使用。 | [07](07-TTGIR设计.md)、[11](11-内存优化.md)、[附录 C](附录C-GPU体系结构速查.md) |
| SIMT (Single Instruction, Multiple Threads) | 单指令多线程 | NVIDIA GPU 采用的执行模型：多个线程执行同一条指令，但各自拥有独立的寄存器和程序计数器。 | [04](04-编译器导论与Triton全景.md)、[05](05-Triton编程语言设计.md) |
| SM (Streaming Multiprocessor) | 流式多处理器 | NVIDIA GPU 的核心计算单元。每个 SM 包含 warp scheduler、CUDA core、Tensor Core、register file 和 shared memory / L1 cache。 | [04](04-编译器导论与Triton全景.md)、[附录 C](附录C-GPU体系结构速查.md) |
| Tensor Core | 张量核心 | NVIDIA GPU 中专门做矩阵乘加（D = A × B + C）的硬件单元，可以在单个周期内完成多次乘加运算。 | [07](07-TTGIR设计.md)、[12](12-指令选择.md)、[附录 C](附录C-GPU体系结构速查.md) |
| Thread | 线程 | GPU 执行的最小单元。在 SIMT 模型下，一组线程（warp）共同执行同一条指令。 | [04](04-编译器导论与Triton全景.md)、[05](05-Triton编程语言设计.md) |
| TMA (Tensor Memory Accelerator) | 张量内存加速器 | NVIDIA Hopper 架构引入的硬件单元，支持异步的张量数据搬运，可以处理复杂的多维数据复制模式。 | [12](12-指令选择.md)、[13](13-软件流水线与Warp-Specialization.md)、[附录 D](附录D-TableGen定义索引.md) |
| Warp | 线程束 | NVIDIA GPU 中把 32 个线程编为一组的调度和执行基本单元。一个 warp 内的线程以锁步方式执行。 | [04](04-编译器导论与Triton全景.md)、[07](07-TTGIR设计.md)、[13](13-软件流水线与Warp-Specialization.md) |
| Warp Divergence | Warp 分支发散 | warp 内的线程因为条件分支走向不同路径时，一部分线程被屏蔽，并行效率下降。 | [04](04-编译器导论与Triton全景.md) |
| Warp Scheduler | Warp 调度器 | SM 中的硬件单元，每个周期从就绪的 warp 中选出一条指令发射执行。 | [04](04-编译器导论与Triton全景.md)、[附录 C](附录C-GPU体系结构速查.md) |
| Warp Shuffle | Warp 洗牌 | CUDA 提供的机制，让 warp 内的线程直接交换寄存器里的数据（`__shfl_sync`）。Triton 的 `tt.reduce` 用到它。 | [12](12-指令选择.md) |
| Warp Specialization | Warp 特化 | 把 warp 划分成不同的角色（例如生产者和消费者），利用异步执行来提高并行度的优化技术。 | [13](13-软件流水线与Warp-Specialization.md) |
| Wavefront | 波前 | AMD GPU 的线程调度单元，相当于 NVIDIA 的 warp，大小通常是 64 个 work-item。 | [15](15-后端代码发射.md)、[附录 C](附录C-GPU体系结构速查.md) |

## E.5 Triton 术语

这一组是 Triton 特有的术语。编程模型（program、tile）和 DSL 原语在第 05 章；TTIR 方言在第 06 章；TTGIR 的 layout 系统、memory space 和 MemDesc 类型在第 07 章；`constexpr` 和类型系统在第 08 章；layout 传播在第 09 章；异步拷贝在第 11 章；MMA 各代指令在第 07、13 章。

| 术语 | 中文 | 释义 | 讲解章节 |
|---|---|---|---|
| Async Copy | 异步拷贝 | Triton 中从全局内存到共享内存的异步数据搬运机制，对应 CUDA 的 `cp.async` 指令，由 `ttg.async_copy_global_to_local` 等操作实现。 | [11](11-内存优化.md)、[13](13-软件流水线与Warp-Specialization.md)、[09](09-TTIR到TTGIR的lowering.md) |
| Blocked Layout | 块状布局 | 最基本的 distributed encoding：每个 warp 持有张量的一个连续子块，这种分布有利于全局内存的合并访问。 | [07](07-TTGIR设计.md)、[09](09-TTIR到TTGIR的lowering.md)、[11](11-内存优化.md) |
| constexpr | 编译期常量 | Triton DSL 中的编译期常量机制。参数标注 `tl.constexpr` 之后，它的值在编译期确定，并且支持特化（specialization）。 | [08](08-语义分析与类型系统.md)、[05](05-Triton编程语言设计.md)、[16](16-JIT编译系统与缓存.md) |
| ConvertLayoutOp | layout 转换操作 | TTGIR 的核心操作 `ttg.convert_layout`，用来改变张量的 encoding（数据的分布方式）。代码生成时，它被转换成经由 shared memory 中转的搬运和 warp shuffle 指令。 | [07](07-TTGIR设计.md)、[09](09-TTIR到TTGIR的lowering.md)、[12](12-指令选择.md) |
| Distributed Encoding | 分布式编码 | TTGIR 中描述数据在 GPU 线程上怎样分布的一类 layout 属性的总称，包括 Blocked、MMA、DotOperand、Slice、Linear 等。 | [07](07-TTGIR设计.md) |
| DotOperand Encoding | 点积操作数编码 | TTGIR 中 `tt.dot` 的操作数（A 矩阵或 B 矩阵）所需的特定 layout，它把矩阵元素分配到各个线程，使之符合 Tensor Core MMA 指令的输入格式。 | [07](07-TTGIR设计.md)、[09](09-TTIR到TTGIR的lowering.md) |
| Encoding (Layout) | 布局 | TTGIR 中附加在张量类型或 MemDesc 类型上的属性，描述数据在 GPU 线程、warp、CTA 和内存空间上的分布方式。有了这个抽象，硬件细节得以与数据流分离：TTIR 只描述计算，数据怎样分布由 TTGIR 的 encoding 表达。 | [07](07-TTGIR设计.md)、[09](09-TTIR到TTGIR的lowering.md)、[11](11-内存优化.md) |
| Layout Propagation | layout 传播 | TTIR → TTGIR lowering 中的核心算法。它根据每个操作对输入和输出的约束，通过前向传播和后向传播反复迭代求解，为所有张量分配 layout。 | [09](09-TTIR到TTGIR的lowering.md) |
| libdevice | libdevice 数学库 | Triton 的数学函数库（`triton/language/extra/libdevice.py`），对标 NVIDIA CUDA 的 libdevice 数学库。 | [12](12-指令选择.md) |
| Memory Descriptor (MemDesc) | 内存描述符 | TTGIR 的 MemDescType，描述一块 shared memory buffer 的形状、元素类型、layout 和内存空间属性，通过 `ttg.local_alloc` 创建。 | [07](07-TTGIR设计.md) |
| Memory Space | 内存空间 | 描述数据所在的物理存储层次（global、shared、register）。在 TTGIR 中，它是 MemDescType 的一个属性。 | [07](07-TTGIR设计.md)、[11](11-内存优化.md) |
| MMA (Matrix Multiply-Accumulate) | 矩阵乘累加 | Tensor Core 的指令类别。Triton 的 MMAv1（Volta）、MMAv2（Ampere）、MMAv3（Hopper 的 `wgmma`）对应不同代次的 Tensor Core。 | [07](07-TTGIR设计.md)、[13](13-软件流水线与Warp-Specialization.md)、[附录 C](附录C-GPU体系结构速查.md) |
| NVMMASharedEncoding | NVIDIA MMA 共享编码 | MMAv3 和 MMAv5 的共享内存输入布局规范，定义 shared memory 中数据的排列方式，使之符合 `wgmma` 指令的输入格式。 | [07](07-TTGIR设计.md) |
| Program / Block（Triton 编程模型） | 程序 | Triton kernel 在 grid 中的一个实例，也就是 kernel 的一次调用，等价于 CUDA 的 CTA / 线程块。`tl.program_id(axis)` 返回它在 grid 中的坐标。这里的 block 指 kernel 的调用实例，与 tile（每个实例处理的数据块）不是同一个概念。 | [05](05-Triton编程语言设计.md) |
| Shared Encoding | 共享编码 | TTGIR 中描述数据在 shared memory 中怎样排列的 layout 属性，包括 SwizzledShared、PaddedShared、NVMMAShared 等。 | [07](07-TTGIR设计.md) |
| Swizzling | Swizzle 模式 | 在 shared memory 中用 XOR 地址变换重新排列元素的方法，用来减少 bank conflict。它由 `swizzled_shared` 或 `amd_rotating_shared` layout 描述。 | [07](07-TTGIR设计.md)、[11](11-内存优化.md) |
| Tile | 块 | Triton 的基本编程单元，也是编程模型的基本数据单元。一个 tile 是一个多维的数据块，对应一个线程块（CTA）处理的数据子块。Triton 以 tile（而不是 thread）为第一等公民（first-class citizen）。 | [04](04-编译器导论与Triton全景.md)、[05](05-Triton编程语言设计.md)、[07](07-TTGIR设计.md) |
| Triton DSL | Triton 领域特定语言 | Triton 的 Python 前端（`triton.language`），提供 `tl.load`、`tl.store`、`tl.arange` 等核心原语，作为 GPU 编程的接口。 | [05](05-Triton编程语言设计.md) |
| Triton | Triton 编译器 | 一个专为 GPU 设计的领域特定语言和编译器，以 tile 为基本编程单元，采用基于 MLIR 的两级 IR（TTIR 加 TTGIR）。它是 PyTorch Inductor 默认的代码生成后端，在 PyTorch 编译栈中的位置是 `torch.compile → Inductor → Triton`。 | [04](04-编译器导论与Triton全景.md) |
| TTGIR (TritonGPU IR) | Triton GPU 中间表示 | Triton 的第二级 IR，是 GPU 硬件感知的并行方言，定义在 `triton/include/triton/Dialect/TritonGPU/IR/`。它的核心特征是 layout 编码系统。 | [07](07-TTGIR设计.md) |
| TTIR (Triton IR) | Triton 中间表示 | Triton 的第一级 IR，是硬件无关的数据流方言，定义在 `triton/include/triton/Dialect/Triton/IR/`。核心操作包括 `tt.load`、`tt.store`、`tt.reduce`、`tt.dot` 等。 | [06](06-MLIR基础设施与TTIR.md) |

## E.6 Ascend 与 NPU 术语

这一组是昇腾 NPU 的术语。NVIDIA、AMD、Ascend 三个后端怎样接入 Triton，在导论第 02 章（多后端适配）和第 15 章（后端代码发射）讲解；昇腾硬件与 NVIDIA、AMD 的对比见附录 C。

| 术语 | 中文 | 释义 | 讲解章节 |
|---|---|---|---|
| AI Core | AI 核心 | 昇腾 NPU 的核心计算单元，包含 Cube Unit（矩阵运算）、Vector Unit（向量运算）和 Scalar Unit（标量运算）。 | [附录 C](附录C-GPU体系结构速查.md) |
| Ascend | 昇腾 | 华为自研的 AI 处理器系列（NPU），采用达芬奇（Da Vinci）架构。 | [02](02-导论-编译器架构与多后端适配.md)、[15](15-后端代码发射.md)、[附录 C](附录C-GPU体系结构速查.md) |
| AscendCL (Ascend Computing Language) | 昇腾计算语言 | 华为昇腾 NPU 的编程 API，是 Triton Ascend 后端的最终目标语言。 | [附录 C](附录C-GPU体系结构速查.md) |
| Cube Unit | Cube 单元 | 昇腾 NPU 中的矩阵乘法加速硬件，作用类似 NVIDIA 的 Tensor Core。 | [附录 C](附录C-GPU体系结构速查.md) |
| Da Vinci Architecture | 达芬奇架构 | 华为昇腾 NPU 的底层硬件架构，专为神经网络计算设计。 | [15](15-后端代码发射.md)、[附录 C](附录C-GPU体系结构速查.md) |
| triton-ascend | Triton 昇腾后端 | Triton 编译器面向昇腾 NPU 的后端插件，通过自有的 Dialect 和代码生成，把 Triton kernel 编译成 Ascend 上可执行的代码。 | [02](02-导论-编译器架构与多后端适配.md)、[15](15-后端代码发射.md) |
| Vector Unit | 向量单元 | 昇腾 NPU 中做逐元素向量运算的硬件。 | [附录 C](附录C-GPU体系结构速查.md) |

## E.7 缩写速查

| 缩写 | 全称 | 中文 |
|---|---|---|
| AOT | Ahead-Of-Time | 预编译 |
| AST | Abstract Syntax Tree | 抽象语法树 |
| CFG | Control Flow Graph | 控制流图 |
| CGA | Cooperative Grid Array | 协作网格阵列 |
| CTA | Cooperative Thread Array | 协作线程阵列 |
| CUBIN | CUDA Binary | CUDA 二进制 |
| DRAM | Dynamic Random-Access Memory | 动态随机存取存储器 |
| DSL | Domain-Specific Language | 领域特定语言 |
| EaC | Engineering a Compiler | 《编译器工程》（参考教材） |
| HBM | High Bandwidth Memory | 高带宽内存 |
| IR | Intermediate Representation | 中间表示 |
| JIT | Just-In-Time | 即时编译 |
| LLVM | Low Level Virtual Machine | 底层虚拟机（编译器基础设施） |
| MLIR | Multi-Level Intermediate Representation | 多层次中间表示 |
| MMA | Matrix Multiply-Accumulate | 矩阵乘累加 |
| NPU | Neural Processing Unit | 神经网络处理单元 |
| PTX | Parallel Thread Execution | 并行线程执行（NVIDIA 虚拟 ISA） |
| ROCm | Radeon Open Compute Platform | AMD 开源计算平台 |
| SASS | Streaming Assembler | 流式汇编器（NVIDIA 机器码） |
| SIMT | Single Instruction, Multiple Threads | 单指令多线程 |
| SM | Streaming Multiprocessor | 流式多处理器 |
| SSA | Static Single Assignment | 静态单赋值 |
| TMA | Tensor Memory Accelerator | 张量内存加速器 |
| TTGIR | TritonGPU Intermediate Representation | Triton GPU 中间表示 |
| TTIR | Triton Intermediate Representation | Triton 中间表示 |
| WGMMA | Warp Group Matrix Multiply-Accumulate | Warp 组矩阵乘累加（Hopper 指令） |
| WMMA | Wave Matrix Multiply-Accumulate | Wave 矩阵乘累加（AMD RDNA 指令） |

其中 CGA、CUBIN、DSL、LLVM、NPU、ROCm、WGMMA、WMMA 这几个缩写在前面的术语表里没有单独的条目，它们的讲解位置是：CGA 和 WGMMA 在第 07 章（[07-TTGIR设计](07-TTGIR设计.md)），CUBIN、LLVM、NPU、ROCm 在第 15 章（[15-后端代码发射](15-后端代码发射.md)），DSL 在第 05 章（[05-Triton编程语言设计](05-Triton编程语言设计.md)），WMMA 在[附录 C](附录C-GPU体系结构速查.md)。EaC 是参考教材的缩写，它与讲义章节的对应关系见[附录 A](附录A-EngineeringACompiler对照.md)。
