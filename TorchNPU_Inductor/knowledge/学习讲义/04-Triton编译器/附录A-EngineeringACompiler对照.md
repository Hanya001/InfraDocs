# 附录 A：Engineering a Compiler 对照与源码索引

本附录给出 *Engineering a Compiler*（EaC，Keith D. Cooper 与 Linda Torczon 著，第三版）的各章与本篇讲义章节、Triton 编译器实现之间的对应关系。EaC 是本篇的编译器理论教材：读讲义的某一章需要补充理论时，可以在这里找到对应的 EaC 章节；读 Triton 源码时，可以反过来查某个源码模块涉及哪一章理论。

全附录分五节。A.1 是映射总表，EaC 的每一章对应一行。A.2 逐章写出 EaC 讲的概念，以及这些概念在 Triton 中的体现。A.3 是反向的索引，从 Triton 源码模块查它涉及的 EaC 章节和讲义章节。A.4 列出参考教材和论文。A.5 是本篇引用的全部 Triton 源码目录的索引。Inductor 模块与 EaC 的对应关系在第一篇的 [21-附录B-EngineeringACompiler对照与阅读笔记](../01-Inductor编译器/21-附录B-EngineeringACompiler对照与阅读笔记.md)，本附录只涉及 Triton。

## A.1 映射总表

| EaC 章节 | EaC 的主题 | 讲义章节 | Triton 中的对应 | 关键 Triton 源文件 |
|---|---|---|---|---|
| Ch.1 Overview of Compilation | 编译器概述：前端、优化器、后端 | [04](04-编译器导论与Triton全景.md) | 编译管线总览：Triton DSL → TTIR → TTGIR → LLVM IR → PTX → CUBIN | `triton/python/triton/compiler/compiler.py` |
| Ch.2 Scanners | 词法分析：正则表达式、DFA、NFA、扫描器生成器 | [05](05-Triton编程语言设计.md) | Python 作为 DSL 的宿主语言，取代了传统扫描器的角色；`@triton.jit` 装饰器捕获 Python AST，作为词法分析和语法分析的起点 | `triton/python/triton/language/core.py` |
| Ch.3 Parsers | 语法分析：上下文无关文法、LL/LR 解析、抽象语法树 | [05](05-Triton编程语言设计.md) | `triton.language` 的 Python 函数体就是 AST；`code_generator.py` 的 `visit` 方法遍历 AST | `triton/python/triton/compiler/code_generator.py` |
| Ch.4 Intermediate Representations | 中间表示设计：图形 IR、线性 IR、SSA 形式、符号表 | [06](06-MLIR基础设施与TTIR.md)、[07](07-TTGIR设计.md) | TTIR（硬件无关的数据流 IR）与 TTGIR（GPU 硬件感知的并行 IR）组成的两级设计；MLIR 的 SSA 值、Block、Region | `triton/include/triton/Dialect/Triton/IR/TritonOps.td`；`triton/include/triton/Dialect/TritonGPU/IR/TritonGPUOps.td` |
| Ch.5 Syntax-Driven Translation / Semantic Analysis | 语义分析：类型检查、类型推断、属性文法、语法制导翻译 | [08](08-语义分析与类型系统.md)、[09](09-TTIR到TTGIR的lowering.md) | `triton.language.semantic` 的类型检查；`constexpr` 机制；用 MLIR DialectConversion 框架实现的语法制导 lowering | `triton/python/triton/language/semantic.py`；`triton/lib/Conversion/TritonToTritonGPU/` |
| Ch.6 The Procedure Abstraction | 过程抽象：调用约定、栈帧、参数传递、作用域 | [16](16-JIT编译系统与缓存.md) | `tt.call`、`tt.func`、`tt.return` 的过程抽象；JIT 编译时 kernel launch 的调用约定 | `triton/include/triton/Dialect/Triton/IR/TritonOps.td`（`CallOp`、`FuncOp`、`ReturnOp`） |
| Ch.7 Code Shape / Memory Hierarchy | 代码形态与内存层次：局部性、缓存、地址空间 | [11](11-内存优化.md) | GPU 内存层次 Global(HBM) → L2 → L1/Shared → Register；`ttg.local_alloc`、`ttg.async_copy_global_to_local` 这些内存操作；Memory Space 属性 | `triton/include/triton/Dialect/TritonGPU/IR/TritonGPUOps.td`（`LocalAllocOp`、`AsyncCopyGlobalToLocalOp`）；`triton/lib/Dialect/TritonGPU/Transforms/Coalesce.cpp` |
| Ch.8 Introduction to Optimization | 优化概论：局部优化、全局优化、数据流分析 | [10](10-循环优化.md) | TTIR 层和 TTGIR 层的各种优化 pass：loop peeling、coalescing、layout 优化、指令重排 | `triton/include/triton/Dialect/Triton/Transforms/`；`triton/include/triton/Dialect/TritonGPU/Transforms/` |
| Ch.9 Data-Flow Analysis / Loop Optimizations | 数据流分析与循环优化：支配树、SSA、循环分块、循环展开、依赖分析 | [10](10-循环优化.md) | 循环剥离（`LoopPeeling` pass）；循环分块（与 Triton 的 tile-based 编程模型直接对应）；循环展开（TTGIR 层的 warp 级展开）；依赖分析（`AxisInfo` 分析） | `triton/lib/Dialect/Triton/Transforms/LoopPeeling.cpp`；`triton/lib/Analysis/AxisInfo.cpp` |
| Ch.10 Instruction Selection | 指令选择：树模式匹配、DAG 覆盖、窥孔优化 | [12](12-指令选择.md) | `TritonGPUToLLVM` 转换：`ElementwiseOpToLLVM`、`ReduceOpToLLVM`、`DotOpToLLVM`（Tensor Core MMA）、`LoadOpToLLVM`/`StoreOpToLLVM`、`ConvertLayoutOpToLLVM` | `triton/lib/Conversion/TritonGPUToLLVM/` |
| Ch.11 Instruction Scheduling | 指令调度：列表调度、软件流水线、模调度 | [13](13-软件流水线与Warp-Specialization.md) | `PipelineExpander`（异步拷贝的流水线展开）、`PipeliningUtility`（阶段划分）、乒乓 buffer 策略；`WarpSpecialization` pass、`WarpSpecializeUtility`；`MMAv5PipelineUtility` | `triton/lib/Dialect/TritonGPU/Transforms/Pipeliner/`；`triton/lib/Dialect/TritonGPU/Transforms/WarpSpecialization/` |
| Ch.12 Register Allocation | 寄存器分配：活跃范围分析、干涉图、图着色（Chaitin-Briggs）、线性扫描 | [14](14-寄存器分配与内存管理.md) | `Allocation` 分析（buffer 的活跃范围与复用）；`BufferRegion` 分析；`Alias` 分析（指针别名）；`AllocateSharedMemory`；`GlobalScratchMemoryAllocation` | `triton/lib/Analysis/Allocation.cpp`；`triton/lib/Analysis/Alias.cpp` |
| Ch.13 Back-End Compilation | 后端编译：指令调度的细节、代码发射、目标机器特性 | [15](15-后端代码发射.md) | LLVM NVPTX 后端 → PTX 汇编 → CUBIN（SASS）；多后端支持（NVIDIA CUDA、AMD ROCm/HIP、Ascend 昇腾） | `triton/python/triton/backends/`；`triton/lib/Conversion/TritonGPUToLLVM/` |

"讲义章节"一列的数字是本篇的章号。自动调优（第 17 章）在 EaC 中没有直接对应的章节；端到端回顾（第 18 章）和导论三章（第 01–03 章）也不在这张表里。

## A.2 EaC 各章的详细映射

### EaC Ch.1 编译器概述（Overview of Compilation）

EaC 这一章讲三部分内容：编译器的基本结构，即前端（front end）、优化器（optimizer）和后端（back end）；IR 作为各个阶段之间的桥梁；编译器的正确性要求，即翻译必须保持源程序的语义。

Triton 的编译管线与这种三段式结构直接对应，前端、中间的优化器、后端各管一段：

```
前端: Triton DSL (Python) → TTIR (MLIR)
  ├── @triton.jit 捕获 Python AST
  ├── code_generator.py 遍历 AST, 生成 TTIR operations
  └── semantic.py 进行类型检查与推断

中间优化器: TTIR → TTGIR → [optimizations] → optimized TTGIR
  ├── TTIR → TTGIR lowering (layout 分配)
  ├── TTGIR transforms (coalescing, pipelining, warp spec 等)
  └── Analysis passes (alias, allocation, membar, axisinfo)

后端: TTGIR → LLVM IR → PTX → CUBIN
  ├── TritonGPUToLLVM conversion
  ├── LLVM NVPTX backend → PTX assembly
  └── PTX assembler → CUBIN (SASS)
```

源文件是 `triton/python/triton/compiler/compiler.py`，讲解见第 04 章（[04-编译器导论与Triton全景](04-编译器导论与Triton全景.md)）。Triton 在 `torch.compile → Inductor → Triton` 这条编译栈里的位置、以 tile 为基本编程单元的思想，以及两级 IR 的设计动机也在这一章。

### EaC Ch.2 词法分析（Scanners）

EaC 这一章讲正则表达式、有限自动机（DFA/NFA），以及怎样从正则表达式自动生成扫描器。

Triton 没有单独编写的词法分析器。Triton DSL 是嵌在 Python 里的领域特定语言（domain-specific language，DSL），词法分析和语法分析都由 Python 解释器完成。`@triton.jit` 装饰器通过 Python 的 `inspect` 模块取得函数的源代码或字节码，之后由 `code_generator.py` 中的 AST 访问器（`visit` 方法）遍历 Python 的 AST 节点。

源文件有两个：`triton/python/triton/language/core.py`（A.1 总表所列）和 `triton/python/triton/compiler/code_generator.py`（AST 访问器所在的文件）。讲解见第 05 章（[05-Triton编程语言设计](05-Triton编程语言设计.md)），Python 作为 DSL 宿主语言的设计考量，以及 Triton 与 CUDA C++、OpenCL 在编程模型上的对比也在这一章。

### EaC Ch.3 语法分析（Parsers）

EaC 这一章讲上下文无关文法（context-free grammar，CFG）、自上而下的解析（LL）、自下而上的解析（LR），以及抽象语法树（abstract syntax tree，AST）的构建。

在 Triton 中，Python 的 `ast` 模块充当 DSL 的解析器。`code_generator.py` 中 `CodeGenerator` 类的 `visit_*` 方法（例如 `visit_For`、`visit_If`、`visit_Assign`）实现 AST 节点的语义动作，把 Python 的语法结构翻译成 TTIR 操作。

源文件：`triton/python/triton/compiler/code_generator.py`。讲解见第 05 章。

### EaC Ch.4 中间表示（Intermediate Representations）

EaC 这一章讲三方面内容：图形 IR、线性 IR 与混合 IR 这几种 IR 形态；SSA（static single assignment）形式，即每个变量只被赋值一次；基本块与控制流图（control-flow graph，CFG），以及符号表的作用域管理。

Triton 采用两级 IR 设计：

1. TTIR（Triton IR）是硬件无关的数据流 IR，定义在 `triton/include/triton/Dialect/Triton/IR/`，核心操作包括 `tt.load`、`tt.store`、`tt.reduce`、`tt.dot`、`tt.broadcast`、`tt.trans`、`tt.make_range`、`tt.splat` 等。
2. TTGIR（TritonGPU IR）是 GPU 硬件感知的并行 IR，定义在 `triton/include/triton/Dialect/TritonGPU/IR/`。它的核心设计是 layout 系统（distributed encoding），把数据在 GPU 线程、warp、block 上怎样分布的信息编码在类型系统中。

两级 IR 都构建在 MLIR 基础设施之上，SSA 形式、Region、Block 这些结构由 MLIR 直接提供。

源文件：`triton/include/triton/Dialect/Triton/IR/` 下的 `TritonOps.td` 和 `TritonTypes.td`；`triton/include/triton/Dialect/TritonGPU/IR/` 下的 `TritonGPUOps.td`、`TritonGPUAttrDefs.td` 和 `TritonGPUTypes.td`。讲解见第 06 章（[06-MLIR基础设施与TTIR](06-MLIR基础设施与TTIR.md)）和第 07 章（[07-TTGIR设计](07-TTGIR设计.md)）。Triton 为什么自己定义方言而不用现成的标准方言，以及 TTIR 与 FX Graph、StableHLO 的对比，在第 06 章。

### EaC Ch.5 语法制导翻译与语义分析（Syntax-Driven Translation / Semantic Analysis）

EaC 这一章讲属性文法（attribute grammar），即把语义规则关联到语法产生式上；讲类型检查（type checking）与类型推断（type inference）；讲语法制导翻译（syntax-directed translation）。

这些内容在 Triton 中分两层出现：

1. Python 层的语义分析（第 08 章）。`triton/language/semantic.py` 实现类型检查，例如验证 `tl.load` 的指针类型、`tl.store` 的值与指针是否匹配。`constexpr` 机制在编译期做常量推断与常量折叠。
2. MLIR 层的方言转换（第 09 章）。`TritonToTritonGPUPass` 基于 MLIR 的 DialectConversion 框架实现语法制导翻译：它遍历 TTIR 操作，为每个操作分配 layout，分配通过前向传播和后向传播的不动点迭代完成；相邻操作的 layout 不兼容时，自动插入 `ConvertLayoutOp`。

源文件：`triton/python/triton/language/semantic.py`；`triton/lib/Conversion/TritonToTritonGPU/`。讲解见第 08 章（[08-语义分析与类型系统](08-语义分析与类型系统.md)）和第 09 章（[09-TTIR到TTGIR的lowering](09-TTIR到TTGIR的lowering.md)）。

### EaC Ch.6 过程抽象（The Procedure Abstraction）

EaC 这一章讲调用约定（calling convention），即参数怎样传递、返回值怎样返回、哪些寄存器需要保存；讲栈帧（stack frame）与活动记录（activation record）；讲作用域规则。

TTIR 定义了 `tt.func`、`tt.call`、`tt.return` 三个操作来支持过程抽象。`FuncOp` 实现 `FunctionOpInterface` 和 `CallableOpInterface`，定义函数的参数类型、返回类型和函数体（body region）。GPU kernel 的函数调用不使用传统的栈帧，参数通过 GPU 寄存器或共享内存传递。

源文件：`triton/include/triton/Dialect/Triton/IR/TritonOps.td`（`FuncOp`、`CallOp`、`ReturnOp`）。讲解见第 16 章（[16-JIT编译系统与缓存](16-JIT编译系统与缓存.md)），这一章讲 JIT 编译时 kernel launch 的调用约定。

### EaC Ch.7 代码形态与内存层次（Code Shape / Memory Hierarchy）

EaC 这一章讲存储层次，即寄存器、缓存、主存、外存；讲局部性原理，即时间局部性（temporal locality）与空间局部性（spatial locality）；讲地址空间的概念。

Triton 把 GPU 的内存层次抽象成三个 memory space：

| Memory space | 资源 | 特点 |
|---|---|---|
| Global Memory | `GlobalMemory` Resource | HBM，容量大、延迟高 |
| Shared Memory | `SharedMemory` Resource | 片上 SRAM，由 CTA 内的所有线程共享 |
| Register | | 每个线程私有的存储，速度最快 |

TTGIR 的 `ttg.async_copy_global_to_local` 实现从 global 到 shared 的异步数据搬运，`ttg.local_load` 和 `ttg.local_store` 操作 shared memory。`Coalesce` pass 优化全局内存访问的合并性，使带宽得到充分利用。

源文件：`triton/include/triton/Dialect/TritonGPU/IR/TritonGPUOps.td`；`triton/lib/Dialect/TritonGPU/Transforms/Coalesce.cpp`。讲解见第 11 章（[11-内存优化](11-内存优化.md)）。合并访问的地址模式分析、`CoalesceUtils`、shared memory 的分配（`AllocateSharedMemory` pass）、数据预取，以及 barrier 和 membar 的插入逻辑都在这一章。

### EaC Ch.8 优化概论（Introduction to Optimization）

EaC 这一章讲局部优化（local optimization），即基本块内的优化；讲全局优化（global optimization），即跨基本块的优化；讲数据流分析框架（data-flow analysis framework）。

Triton 的优化 pass 分在两层：

| 层 | Pass | 作用 | 讲解章节 |
|---|---|---|---|
| TTIR | Loop Peeling | 循环剥离 | [10](10-循环优化.md) |
| TTGIR | Coalescing | 全局内存的合并访问 | [11](11-内存优化.md) |
| TTGIR | Prefetch | 数据预取 | [11](11-内存优化.md) |
| TTGIR | Pipelining | 软件流水线 | [13](13-软件流水线与Warp-Specialization.md) |
| TTGIR | Warp Specialization | warp 角色的划分 | [13](13-软件流水线与Warp-Specialization.md) |
| TTGIR | RemoveLayoutConversions | 消除冗余的 layout 转换 | [09](09-TTIR到TTGIR的lowering.md) |
| TTGIR | OptimizeDotOperands | 点积操作数的优化 | [09](09-TTIR到TTGIR的lowering.md) |
| TTGIR | ReduceDataDuplication | 减少数据重复 | — |
| TTGIR | ReorderInstructions | 指令重排 | — |

"讲解章节"一列为破折号的两个 pass，讲义正文没有单独讲解。

源文件：TTIR 层在 `triton/include/triton/Dialect/Triton/Transforms/`，TTGIR 层在 `triton/include/triton/Dialect/TritonGPU/Transforms/`。EaC 这一章在 A.1 总表中对应的讲义章节是第 10 章（[10-循环优化](10-循环优化.md)）。

### EaC Ch.9 数据流分析与循环优化（Data-Flow Analysis / Loop Optimizations）

EaC 这一章的内容分三部分。第一部分是支配树（dominator tree）与支配边界（dominance frontier），以及 SSA 的构建与销毁。第二部分是循环优化：循环分块（loop tiling，也叫 strip-mining）、循环剥离（loop peeling）、循环展开（loop unrolling）、循环合并（loop fusion）与循环分布（loop distribution）。第三部分是依赖分析，它区分循环携带依赖（loop-carried dependence）和循环无关依赖（loop-independent dependence）。

Triton 的 tile-based 编程模型本来就把计算组织成按块进行的迭代，形式上与循环分块之后的循环一致。`LoopPeeling` pass 实现循环剥离：把循环的前几次迭代或后几次迭代剥离成独立的基本块，以消除边界条件检查。循环展开在 Triton 中是 TTGIR 层的 warp 级展开策略。`AxisInfo` 分析提供张量各个维度上的符号信息，用来支持依赖分析和优化决策；循环携带依赖和循环无关依赖的分析则用来判断一个优化是否可行。

源文件：`triton/lib/Dialect/Triton/Transforms/LoopPeeling.cpp`；`triton/lib/Analysis/AxisInfo.cpp`。讲解见第 10 章（[10-循环优化](10-循环优化.md)）。`AxisInfo` 分析在合并访问优化中的用法在第 11 章（[11-内存优化](11-内存优化.md)）。

### EaC Ch.10 指令选择（Instruction Selection）

EaC 这一章讲树模式匹配（tree-pattern matching），即把 IR 子树匹配成机器指令；讲 DAG 覆盖（DAG covering），用来处理带公共子表达式的指令选择；讲窥孔优化（peephole optimization），即对局部的指令序列做替换。

Triton 的指令选择通过 MLIR 的 DialectConversion 框架实现，也就是 `TritonGPUToLLVM` 转换。它不是树模式匹配，而是逐个操作的转换：每个 TTGIR 操作对应一个用 C++ 写的 `ConversionPattern`，由这个 pattern 把操作翻译成 LLVM IR 指令序列。

关键的转换 pattern 如下：

| Pattern | 映射 |
|---|---|
| `ElementwiseOpToLLVM` | 逐元素运算映射到 LLVM 的算术指令 |
| `ReduceOpToLLVM` | 规约操作映射到 warp shuffle 加 shared memory |
| `DotOpToLLVM` | 矩阵乘法映射到 Tensor Core 的 MMA 指令 |
| `LoadOpToLLVM` / `StoreOpToLLVM` | 内存访问映射到 LLVM 的 load/store |
| `ConvertLayoutOpToLLVM` | layout 转换映射到 shared memory 中转加 warp shuffle |
| `ControlFlowOpToLLVM` | 控制流映射到 LLVM 的分支指令 |

源文件：`triton/lib/Conversion/TritonGPUToLLVM/`。讲解见第 12 章（[12-指令选择](12-指令选择.md)），扫描操作到 LLVM 的映射也在这一章。

### EaC Ch.11 指令调度（Instruction Scheduling）

EaC 这一章讲列表调度（list scheduling），即按优先级安排指令的执行顺序；讲软件流水线（software pipelining），即让循环中不同迭代的执行重叠；讲模调度（modulo scheduling），即循环软件流水线的形式化方法；讲延迟隐藏（latency hiding），即通过调度减少流水线停顿。

Triton 的软件流水线系统由下面几部分组成：

| 组成 | 作用 |
|---|---|
| `PipelineExpander` | 把异步拷贝和等待操作展开成流水线的各个阶段 |
| `PipeliningUtility` | 划分流水线阶段，插入 barrier 同步 |
| 乒乓 buffer（double buffering） | 两块 shared memory buffer 交替使用，以此隐藏数据传输的延迟 |
| `WarpSpecialization` pass | 把 warp 划分成生产者（负责 global → shared 的数据搬运）和消费者（负责计算），进一步隐藏延迟 |
| `WarpSpecializeUtility` | 管理 warp group 的分配与同步 |
| `MMAv5PipelineUtility` | MMAv5 引入的流水线 |

源文件：`triton/lib/Dialect/TritonGPU/Transforms/Pipeliner/`；`triton/lib/Dialect/TritonGPU/Transforms/WarpSpecialization/`。讲解见第 13 章（[13-软件流水线与Warp-Specialization](13-软件流水线与Warp-Specialization.md)）。

### EaC Ch.12 寄存器分配（Register Allocation）

EaC 这一章讲活跃范围分析（liveness analysis），用来确定每个变量的活跃区间；讲干涉图（interference graph），表示变量之间的冲突关系；讲图着色（graph coloring），即 Chaitin-Briggs 算法；讲线性扫描分配（linear scan allocation），一种更快的近似算法；讲溢出（spilling），即寄存器不足时把变量的值写入内存。

Triton 的内存管理分成下面几个层次，其中寄存器分配本身交给 LLVM 完成：

| 分析或 pass | 作用 |
|---|---|
| `Alias` 分析（`Alias.cpp`） | 分析指针之间的别名关系，确定哪些 buffer 可以共用内存空间 |
| `Allocation` 分析（`Allocation.cpp`） | 分析 buffer 的活跃范围（liveness），基于干涉图为共享内存做复用分配 |
| `BufferRegion` 分析 | buffer 区域的划分 |
| `AllocateSharedMemory` pass | 为 `ttg.local_alloc` 操作分配实际的 shared memory 地址（scratch memory 的分配） |
| `GlobalScratchMemoryAllocation` | 另一个分配 pass，讲解见第 14 章 |
| 寄存器分配 | 委托给 LLVM 的 NVPTX 后端，LLVM 在生成 PTX 代码时做图着色或线性扫描的寄存器分配 |

源文件：`triton/lib/Analysis/Allocation.cpp`；`triton/lib/Analysis/Alias.cpp`。讲解见第 14 章（[14-寄存器分配与内存管理](14-寄存器分配与内存管理.md)）。

### EaC Ch.13 后端编译（Back-End Compilation）

EaC 这一章讲指令调度与代码发射怎样结合；讲目标机器特性的建模，包括指令延迟和功能单元的约束；讲可重定位目标代码与可执行文件的生成。

Triton 的后端编译链条是：

```
TTGIR → TritonGPUToLLVM → LLVM IR → NVPTX backend → PTX 汇编 → ptxas → CUBIN (SASS)
```

多后端支持通过 Python 层的插件接口实现，接口位于 `triton/python/triton/backends/`：

- NVIDIA 后端（CUDA）是默认后端，生成 PTX 和 CUBIN。
- AMD 后端（ROCm/HIP）由 AMD 的后端插件支持。
- Ascend 后端（昇腾 NPU）支持华为的达芬奇架构，插件是 `triton-ascend`。

每个后端都需要实现两个模块：`compiler.py` 是编译接口，`driver.py` 是运行时驱动。

源文件：`triton/python/triton/backends/`。讲解见第 15 章（[15-后端代码发射](15-后端代码发射.md)），NVPTX 后端的翻译机制、PTX 汇编器的优化策略和三个后端的插件接口都在这一章。多后端怎样接入编译器，另见导论第 02 章（[02-导论-编译器架构与多后端适配](02-导论-编译器架构与多后端适配.md)）。

## A.3 交叉索引：按 Triton 源码模块查 EaC 章节

| Triton 源码模块 | 涉及的 EaC 章节 | 讲义章节 |
|---|---|---|
| `triton/python/triton/language/core.py` | Ch.2（Scanners）、Ch.3（Parsers） | [05](05-Triton编程语言设计.md) |
| `triton/python/triton/language/semantic.py` | Ch.5（Semantic Analysis） | [08](08-语义分析与类型系统.md) |
| `triton/python/triton/compiler/code_generator.py` | Ch.3（Parsers）、Ch.5（Syntax-Directed Translation） | [05](05-Triton编程语言设计.md) |
| `triton/include/triton/Dialect/Triton/IR/TritonOps.td` | Ch.4（IR Design） | [06](06-MLIR基础设施与TTIR.md) |
| `triton/include/triton/Dialect/Triton/IR/TritonTypes.td` | Ch.4（IR Design）、Ch.5（Type Systems） | [06](06-MLIR基础设施与TTIR.md)、[08](08-语义分析与类型系统.md) |
| `triton/include/triton/Dialect/TritonGPU/IR/TritonGPUOps.td` | Ch.4（IR Design） | [07](07-TTGIR设计.md) |
| `triton/include/triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td` | Ch.4（IR Design） | [07](07-TTGIR设计.md) |
| `triton/lib/Conversion/TritonToTritonGPU/` | Ch.5（Syntax-Directed Translation） | [09](09-TTIR到TTGIR的lowering.md) |
| `triton/lib/Analysis/AxisInfo.cpp` | Ch.9（Data-Flow Analysis） | [10](10-循环优化.md)；`AxisInfo` 的讲解在 [11](11-内存优化.md) |
| `triton/lib/Dialect/Triton/Transforms/LoopPeeling.cpp` | Ch.9（Loop Optimization） | [10](10-循环优化.md) |
| `triton/lib/Dialect/TritonGPU/Transforms/Coalesce.cpp` | Ch.7（Memory Hierarchy）、Ch.8（Optimization） | [11](11-内存优化.md) |
| `triton/lib/Conversion/TritonGPUToLLVM/` | Ch.10（Instruction Selection） | [12](12-指令选择.md) |
| `triton/lib/Dialect/TritonGPU/Transforms/Pipeliner/` | Ch.11（Instruction Scheduling） | [13](13-软件流水线与Warp-Specialization.md) |
| `triton/lib/Dialect/TritonGPU/Transforms/WarpSpecialization/` | Ch.11（Instruction Scheduling） | [13](13-软件流水线与Warp-Specialization.md) |
| `triton/lib/Analysis/Allocation.cpp` | Ch.12（Register Allocation） | [14](14-寄存器分配与内存管理.md) |
| `triton/lib/Analysis/Alias.cpp` | Ch.12（Register Allocation） | [14](14-寄存器分配与内存管理.md) |
| `triton/python/triton/backends/` | Ch.13（Back-End Compilation） | [15](15-后端代码发射.md) |
| `triton/python/triton/runtime/cache.py` | Ch.6（Procedure Abstraction） | [16](16-JIT编译系统与缓存.md) |
| `triton/python/triton/runtime/autotuner.py` | EaC 没有直接覆盖，属于编译器的扩展话题 | [17](17-Autotuning.md) |

`AxisInfo.cpp` 这一行按 EaC 章节归在循环优化（第 10 章）下面；`AxisInfo` 分析的具体用法在第 11 章讲解。

## A.4 参考教材与论文

本篇的编译器理论以 EaC 为教材，GPU 体系结构和 MLIR 各有一本参考书或官方教程：

| 教材 | 版本 | 覆盖的内容 |
|---|---|---|
| *Engineering a Compiler* | Keith D. Cooper 与 Linda Torczon，第 3 版（2022） | 编译器理论基础：扫描、解析、语义分析、IR 设计、优化、指令选择、寄存器分配、指令调度 |
| *Programming Massively Parallel Processors* | David B. Kirk 与 Wen-mei W. Hwu，第 4 版（2022） | GPU 体系结构与 CUDA 编程：SIMT、内存层次、warp 调度、Tensor Core、coalescing、bank conflict |
| *MLIR Tutorial* | LLVM 官方文档（https://mlir.llvm.org/docs/Tutorials/） | MLIR 基础设施：Toy Tutorial、Dialect 定义、Pass 框架、Pattern Rewrite、DialectConversion |

EaC 与讲义章节的对应关系就是本附录的 A.1 到 A.3。GPU 体系结构方面，内存优化（第 11 章）和软件流水线（第 13 章）两章大量引用 *Programming Massively Parallel Processors*。学 MLIR 可以先读官方的 Toy Tutorial（https://mlir.llvm.org/docs/Tutorials/Toy/），第 06 章从 Toy Tutorial 过渡到 TTIR。

与 Triton 的设计有关的四篇论文如下。其中 Triton 论文的逐章讲解在第 00 章（[00-论文导读-Triton论文讲了什么](00-论文导读-Triton论文讲了什么.md)）。

| 论文 | 出处 | 关键贡献 |
|---|---|---|
| Tillet, P., et al. "Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations." | MAPS@PLDI, 2019 | Triton 编译器的原始设计：tile-based 编程模型、两级 IR、blocked layout |
| Lattner, C., et al. "MLIR: Scaling Compiler Infrastructure for Domain Specific Computation." | CGO, 2021 | MLIR 的设计：Dialect、Operation，以及可扩展的编译器基础设施 |
| Ragan-Kelley, J., et al. "Halide: A Language and Compiler for Optimizing Parallelism, Locality, and Recomputation in Image Processing Pipelines." | PLDI, 2013 | Halide 把算法与调度分开的设计，是 Triton tile-based 编程模型的思想来源之一 |
| Chen, T., et al. "TVM: An Automated End-to-End Optimizing Compiler for Deep Learning." | OSDI, 2018 | TVM 的端到端优化编译器，用来与 Triton 的定位对比 |

## A.5 关键源码索引

本篇引用的源码路径都相对于 workspace 根目录。下表列出每个源码目录的内容，以及它在讲义中的讲解章节。

| 模块 | 路径 | 内容 | 讲解章节 |
|---|---|---|---|
| Triton Python 前端 | `triton/python/triton/language/` | Triton DSL（`triton.language`），Python 层的语义分析与代码生成 | [05](05-Triton编程语言设计.md)、[08](08-语义分析与类型系统.md) |
| Triton 编译器编排 | `triton/python/triton/compiler/` | 编译驱动（`compiler.py`）、代码生成器（`code_generator.py`） | [05](05-Triton编程语言设计.md)、[16](16-JIT编译系统与缓存.md) |
| Triton 运行时 | `triton/python/triton/runtime/` | JIT 编译、缓存管理、autotuner、kernel launch | [16](16-JIT编译系统与缓存.md)、[17](17-Autotuning.md) |
| Triton 后端接口 | `triton/python/triton/backends/` | 后端抽象接口（`compiler.py`、`driver.py`） | [02](02-导论-编译器架构与多后端适配.md)、[15](15-后端代码发射.md) |
| TTIR 方言定义 | `triton/include/triton/Dialect/Triton/IR/` | TTIR 的 Op（`TritonOps.td`）、Type（`TritonTypes.td`）、Attr（`TritonAttrDefs.td`） | [06](06-MLIR基础设施与TTIR.md) |
| TTGIR 方言定义 | `triton/include/triton/Dialect/TritonGPU/IR/` | TTGIR 的 Op、Type、Attr，以及 layout 编码的定义 | [07](07-TTGIR设计.md) |
| TTIR → TTGIR lowering | `triton/lib/Conversion/TritonToTritonGPU/` | TTIR 到 TTGIR 的 lowering pass | [09](09-TTIR到TTGIR的lowering.md) |
| TTGIR → LLVM 转换 | `triton/lib/Conversion/TritonGPUToLLVM/` | TTGIR 到 LLVM IR 的代码生成（Elementwise、Reduce、Load/Store、Dot 等） | [12](12-指令选择.md) |
| Triton 分析模块 | `triton/lib/Analysis/` | Alias 分析、Allocation 分析、AxisInfo 分析、Membar 分析 | [11](11-内存优化.md)、[14](14-寄存器分配与内存管理.md) |
| TTIR 变换 | `triton/include/triton/Dialect/Triton/Transforms/` | TTIR 层的优化 pass（loop peeling 等） | [10](10-循环优化.md) |
| TTGIR 变换 | `triton/include/triton/Dialect/TritonGPU/Transforms/` | TTGIR 层的优化 pass（coalescing、pipelining、prefetch、warp specialization 等） | [11](11-内存优化.md)、[13](13-软件流水线与Warp-Specialization.md) |
| Triton C++ 核心 | `triton/lib/Dialect/Triton/` 和 `triton/lib/Dialect/TritonGPU/` | 方言的实现、pass 的注册、verifier | [06](06-MLIR基础设施与TTIR.md)、[07](07-TTGIR设计.md)、[09](09-TTIR到TTGIR的lowering.md) |
| Triton 解释器 | `triton/python/triton/runtime/interpreter.py` | Triton kernel 的解释执行器，用于调试 | [08](08-语义分析与类型系统.md)、[16](16-JIT编译系统与缓存.md) |
| Triton Autotuner | `triton/python/triton/runtime/autotuner.py` | 自动调优系统的实现 | [17](17-Autotuning.md) |
| libdevice 数学库 | `triton/python/triton/language/extra/libdevice.py` | 数学库函数的映射，对标 CUDA 的 libdevice | [12](12-指令选择.md) |
