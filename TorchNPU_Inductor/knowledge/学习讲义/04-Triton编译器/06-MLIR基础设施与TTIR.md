# 06 MLIR 基础设施与 TTIR

`triton.language`（见 [05-Triton编程语言设计](05-Triton编程语言设计.md)）是给用户写 kernel 用的 Python DSL，它本身不是编译器内部的中间表示（IR，Intermediate Representation）。Triton 编译器接到一个 `@triton.jit` 函数之后，先从函数的 AST 出发，经 code generation 把它转换成 TTIR（Triton IR）操作序列，之后的分析和转换都在 TTIR 以及由它 lower 出来的 IR 上进行。TTIR 没有从零实现：它建立在 MLIR（Multi-Level Intermediate Representation）基础设施之上，是 MLIR 里一个命名空间为 `tt` 的方言（dialect）。TTIR 之后被 lower 成 TTGIR（TritonGPU IR），后者携带 GPU 内存布局和并行化信息。

本章先讲读懂 TTIR 所需要的 MLIR 概念：Operation、Region、Block、方言、pass、模式重写，以及它们背后的 SSA 形式和 CFG。然后讲 TTIR 自身的设计：它为什么基于 MLIR、为什么要定义自己的方言、TTIR 和 TTGIR 怎样分工；它有哪些 Operation，各自的语义和 TableGen 定义是什么；类型系统和属性怎样定义；它在 FX Graph、StableHLO 和 LLVM IR 之间处在什么位置。本章的输入是前端从 `@triton.jit` 函数生成的 TTIR 模块，输出是对一份 TTIR 文本的完整理解。

MLIR 自身的机制（IR 怎样表示、构造、遍历、重写）在第五篇有系统的讲解，例如 [05-MLIR在编译器学科中的位置](../05-MLIR基础设施/05-MLIR在编译器学科中的位置.md)；本章只讲到理解 TTIR 所需要的深度，并在相应位置给出链接。本篇用到的 MLIR 概念的速查表见 [附录B-MLIR速查](附录B-MLIR速查.md)。

## MLIR 是什么

MLIR 是 LLVM 项目中的一个编译器基础设施子项目，由 Chris Lattner 等人在 CGO 会议上提出，论文是 *MLIR: Scaling Compiler Infrastructure for Domain Specific Computation*（年份在教程中有两种写法：正文是 2020 年 CGO 会议，章末的参考文献条目是 CGO 2021，两处不一致）。它的核心思想是：不同的抽象层级需要不同的 IR 表示，而传统编译器中用单一 IR 贯穿所有 pass 的做法，无法很好地支持机器学习这类领域特定计算。

MLIR 的可扩展性由四个核心概念提供：Operation、方言、Region 和 Block。下面从最小的单元 Operation 讲起。

## Operation 的组成部分

Operation（操作）是 MLIR 中最小的可执行单元，相当于 LLVM IR 中的一条指令（instruction）。MLIR 中的一切，包括算术运算、函数调用、内存访问和控制流，都是 Operation。

一个 Operation 由下面几部分组成：

| 组成部分 | 含义 |
|---|---|
| 操作名（Op Name） | 方言名加助记符，如 `tt.load`、`arith.addf`、`ttg.convert_layout` |
| 操作数（Operands） | 输入 SSA 值的列表 |
| 结果（Results） | 输出 SSA 值的列表 |
| 属性（Attributes） | 编译期常量元数据，如 `axis = 0`、`cache = cg`，在运行时不可变 |
| 区域（Regions） | 嵌套的 Region 列表，如循环体、条件分支的两条路径 |
| 后继（Successors） | 控制流的后继 Block 列表 |
| 位置（Location） | 源码位置信息，用于调试和诊断 |

Operation 的通用文本格式是：

```mlir
%result = "dialect.opname"(%operand1, %operand2) {attr_name = attr_value} : (type1, type2) -> result_type
```

例如 Triton 里用到的 `arith` 方言加法操作：

```mlir
%sum = arith.addf %x, %y : (tensor<128xf32>, tensor<128xf32>) -> tensor<128xf32>
```

方言也可以为自己的 Operation 定义更简洁的自定义汇编格式（custom assembly format）。Triton 的 Operation 用的就是自定义格式，写法见本章后面的 TTIR 片段。

操作数和结果都是 SSA 值。SSA（Static Single Assignment，静态单赋值）形式在后面"SSA 形式"一节讲。Operation 作为最小的抽象单元，使 MLIR 能在统一的框架下同时表达高级语义（如 `tensor<128x256xf32>` 上的矩阵乘法）和低级语义（如 LLVM IR 的 `load`、`store`）。所有 pass，无论是优化、转换还是 lowering，都在 Operation 的粒度上进行。在 Triton 中，每一个计算步骤，`tt.make_range`、`tt.load`、`tt.dot`，都是 MLIR Operation；编译 pass 通过模式匹配（pattern matching）对特定的 Operation 做转换。Operation 各部分的语义、操作数与属性的区别，见 [05-MLIR基础设施/07-Operation](../05-MLIR基础设施/07-Operation.md)。

## Region 与 Block

Operation 的嵌套结构通过 Region 和 Block 实现。

- Block（基本块）是一个顺序执行的 Operation 列表，以终结操作（Terminator Operation，如 `scf.yield`、`cf.br`）结尾。Block 可以有 Block 参数（Block Argument），作为从外部传入这个 Block 的值。
- Region（区域）是一个 Block 的有序列表，附加在某个 Operation 内部，用来表示这个 Operation 的嵌套结构，例如循环体、条件分支的两条路径、规约（reduction）的组合函数。Region 为它包含的 Block 提供作用域隔离：Region 内的值可以引用外部（父 Region）的 SSA 值，但外部不能引用 Region 内部的值，唯一的例外是 Region 所属 Operation 的结果。

这种嵌套结构是 MLIR 区别于 LLVM IR 的关键特性。在 LLVM IR 中，整个函数是一个扁平的指令列表加一张控制流图（CFG）；MLIR 允许把结构化控制流（如 for 循环、if-else）表示成带 Region 的 Operation。这样做有三个结果：

1. 高级语义得以保留，IR 里写的是"这是一个循环"，而不是一串 `br` 跳转。
2. 分析和转换更精确，编译器能直接判断循环边界、循环不变量等。
3. lowering 可以逐步进行，先保持结构化的形式，到最后再展开成 CFG。

Triton 的 `tt.reduce` 包含一个 `combineOp` Region，用来定义规约的组合操作；`tt.scan` 同样包含一个 Region，用来定义前缀扫描的组合操作。TTIR 的 Operation 用 TableGen 定义。TableGen 是 LLVM 和 MLIR 的声明式领域特定语言，`*.td` 文件由 `mlir-tblgen` 工具处理，自动生成 C++ 代码（语法见 [附录B-MLIR速查](附录B-MLIR速查.md) 的 B.9 节）。下面是 `triton/include/triton/Dialect/Triton/IR/TritonOps.td` 中的定义，`let regions` 一行声明了这个 Region：

```tablegen
// triton/include/triton/Dialect/Triton/IR/TritonOps.td
def TT_ReduceOp: TT_Op<"reduce", [Pure, SameOperandsShape, ...]> {
    let arguments = (ins Variadic<TT_Tensor>:$srcs, I32Attr:$axis);
    let results = (outs Variadic<TT_Type>:$result);
    let regions = (region SizedRegion<1>:$combineOp);  // <-- Region 定义
}
```

在 TTIR 文本里，这个 Region 写在一对大括号中。下面这个例子沿轴 1 对一个 `tensor<128x64xf32>` 做规约：

```mlir
// reduce 使用 Region 定义规约函数
%result = tt.reduce(%input) axis = 1 {
  ^bb0(%a: f32, %b: f32):
    %sum = arith.addf %a, %b : f32
    tt.reduce.return %sum : f32
} : tensor<128x64xf32> -> tensor<128xf32>
```

`tt.reduce` Operation 包含一个 Region，就是大括号 `{...}` 里的部分；Region 包含一个 Block（`^bb0`）；这个 Block 有两个 Block 参数（`%a` 和 `%b`）；Block 以 `tt.reduce.return` 作为终结操作。Block 参数怎样取代 φ 节点、控制流的结构，见 [05-MLIR基础设施/08-Block-Region与控制流](../05-MLIR基础设施/08-Block-Region与控制流.md)。

## 方言

方言是一组相关的 Operation、Type 和 Attribute 的命名空间，对应一个语言层级或一种领域特定语言（DSL）。MLIR 允许任意数量的方言共存在同一个 IR module 中，不同抽象层次的概念因此被分隔到不同的命名空间里。

MLIR 中常见的方言如下，最后三行是 Triton 自己的方言：

| 方言 | 命名空间 | 职责 |
|---|---|---|
| `arith` | `arith.` | 整数和浮点数的基本算术运算（`arith.addi`、`arith.addf`、`arith.muli`、`arith.mulf`、`arith.cmpf` 等） |
| `scf` | `scf.` | 结构化控制流（`scf.for`、`scf.if`、`scf.while`） |
| `cf` | `cf.` | 低级控制流（`cf.br`、`cf.cond_br`） |
| `math` | `math.` | 数学库函数（`math.sqrt`、`math.exp`、`math.sin`、`math.cos` 等） |
| `func` | `func.` | 函数定义与调用 |
| `memref` | `memref.` | 内存引用（带 stride 的多维数组） |
| `tensor` | `tensor.` | 不可变多维数组的操作 |
| `gpu` | `gpu.` | GPU 通用操作 |
| `nvvm` | `nvvm.` | NVIDIA 虚拟机中间表示的操作 |
| `llvm` | `llvm.` | LLVM IR 的 MLIR 表示 |
| `tt` | `tt.` | Triton 方言，即 TTIR：硬件无关的数据流 IR |
| `ttg` | `ttg.` | TritonGPU 方言，即 TTGIR：GPU 硬件感知的并行 IR |
| `ttng` | `ttng.` | TritonNvidiaGPU 方言：NVIDIA GPU 的专属扩展 |

单一 IR 无法同时很好地表达高级张量操作和低级的寄存器分配。方言机制让不同层级的"语言"并存，编译过程就是方言之间的渐进式 lowering（progressive lowering）：从高层方言逐步转换到底层方言。

Triton 定义了两个自定义方言，`tt`（TTIR）是硬件无关的数据流表示，`ttg`（TTGIR）是硬件感知的并行化表示；此外还有一个 NVIDIA 专属的扩展方言 `ttng`。三个方言的定义文件如下：

| 方言 | 命名空间 | 定义文件 |
|---|---|---|
| Triton Dialect | `tt` | `triton/include/triton/Dialect/Triton/IR/TritonDialect.td` |
| TritonGPU Dialect | `ttg` | `triton/include/triton/Dialect/TritonGPU/IR/TritonGPUDialect.td` |
| TritonNvidiaGPU Dialect | `ttng` | `third_party/nvidia/` |

Triton 同时大量使用 MLIR 的标准方言（`arith`、`math`、`scf`、`cf`），不重复实现已有的操作。`triton/include/triton/Dialect/Triton/IR/TritonDialect.td` 中的 `dependentDialects` 字段（第 27-33 行）列出了 `tt` 方言依赖的方言：

```tablegen
// triton/include/triton/Dialect/Triton/IR/TritonDialect.td
def Triton_Dialect : Dialect {
  let name = "tt";
  let cppNamespace = "::mlir::triton";

  let dependentDialects = [
    "arith::ArithDialect",
    "math::MathDialect",
    "scf::SCFDialect",
    "cf::ControlFlowDialect",
    "ub::UBDialect"
  ];
}
```

MLIR 的方言体系、各个核心方言之间的层次关系见 [05-MLIR基础设施/01-MLIR的Dialect体系](../05-MLIR基础设施/01-MLIR的Dialect体系.md)。

## Pass 与模式重写

pass 是 MLIR 中对 IR 做一次转换或分析的执行单元，分两类。分析型 pass（analysis pass）收集 IR 的属性而不修改 IR，例如别名分析（Alias Analysis）；转换型 pass（transform pass）修改 IR，例如 lowering 和优化。pass 由 PassManager 管理，Triton 的 pass 流水线总览见 [03-导论-Dialect与Pass流水线](03-导论-Dialect与Pass流水线.md)。与本章有关的是 TTIR 层的 pass，例如循环剥离（`LoopPeeling`），见 [10-循环优化](10-循环优化.md)。

模式重写（Pattern Rewrite）是 MLIR 提供的一种声明式 IR 重写机制。开发者定义"匹配模式"和"重写方式"，MLIR 把这些规则自动应用到 IR 上。它主要用在两个地方。一是规范化（canonicalization），把 IR 化简成标准形式，例如 `x + 0 → x`、`reshape(reshape(x)) → reshape(x)`。二是 lowering，把高层的 Operation 替换成低层 Operation 的序列，例如 `tt.dot → ttg.convert_layout + ttg.local_load + llvm.inline_asm`。规则可以写在 TableGen 的 `Pattern` 定义里，例如 `tt.make_range{0,4}` → `arith.constant`，编译器开发者不必为每条规则手写 C++ 重写逻辑；写在 C++ 里的规则通过每个 Operation 的 `getCanonicalizationPatterns()` 提供（见后文"从 TableGen 定义到 C++ 代码"）。

MLIR 还有一个相关的框架叫方言转换（DialectConversion），它把一种方言的 Operation 系统地转换成另一种方言的 Operation，是渐进式 lowering 的基础。Triton 在 TTIR → TTGIR 这一步怎样使用这个框架，见 [09-TTIR到TTGIR的lowering](09-TTIR到TTGIR的lowering.md)。模式重写的匹配和执行过程见 [05-MLIR基础设施/14-matchAndRewrite](../05-MLIR基础设施/14-matchAndRewrite.md)，驱动这些规则的算法见 [05-MLIR基础设施/16-驱动-工作表与监听者](../05-MLIR基础设施/16-驱动-工作表与监听者.md)。

## SSA 形式

SSA 形式要求程序中每个变量恰好被定义一次（静态地，即在源代码中只有一处赋值），并且每个使用点都引用唯一的定义。当多条控制流路径汇合时，用一种特殊的 phi 函数（φ 函数）来合并多个可能的值。

SSA 形式让下面这些编译器分析和优化变得简单：

- 定义-使用链（def-use chain）可以在常数时间内找到，因为每个值只有一个定义点。
- 公共子表达式消除（CSE）天然成立：相同的操作加上相同的操作数，结果相同（幂等）。
- 死代码消除（DCE）简单：如果一个值的所有使用都被消除，这个值本身就是死代码。
- 常量传播：如果定义是常量，所有使用点都可以替换成这个常量。

TTIR 严格遵循 SSA 形式：每个 Operation 的结果是一个新的 SSA 值（`%0, %1, %2...`），每个值只被定义一次。TTIR 不使用 phi 函数，控制流汇合通过 Block 参数实现，这是 MLIR 表达 SSA 的方式。下面是一个向量加法的 TTIR 片段：

```mlir
// 每个 % 开头的值只被定义一次
%pid = tt.get_program_id {axis = 0 : i32} : i32
%cst = arith.constant 128 : i32
%offset = arith.muli %pid, %cst : i32
%range = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
%indices = arith.addi %offset, %range : tensor<128xi32>
%ptr = tt.splat %arg0 : tensor<128x!tt.ptr<f32>>
%addr = tt.addptr %ptr, %indices : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
%data = tt.load %addr : tensor<128x!tt.ptr<f32>>
...
```

其中 `%pid`、`%cst`、`%offset` 等每个值都只被定义一次，后面的操作通过引用这些 SSA 值拼接出数据流。具体来说，`%pid` 经 `arith.muli` 得到 `%offset`；`tt.make_range` 产生 `%range`；`%offset` 和 `%range` 经 `arith.addi` 得到 `%indices`；指针 `%arg0` 经 `tt.splat` 变成指针的张量 `%ptr`；`%ptr` 和 `%indices` 经 `tt.addptr` 得到 `%addr`；`tt.load` 从 `%addr` 加载得到 `%data`。每个值只有一个定义，沿着值的引用就能从任何一个结果回溯到它的全部输入。这段由 SSA 值和 Operation 之间的定义、使用关系构成的图，就是这个 kernel 的数据流图。def-use 链在 MLIR 中的实现见 [05-MLIR基础设施/09-def-use-chain与use-list](../05-MLIR基础设施/09-def-use-chain与use-list.md)。

## 基本块与 CFG

- 基本块是一个最大长度的、顺序执行的指令序列，满足两个条件：(1) 只有第一条指令可能是跳转目标（单入口）；(2) 只有最后一条指令可能是跳转指令（单出口）。
- CFG 是以基本块为节点的有向图，边表示可能的控制流转移（跳转、分支、fall-through）。

基本块把程序划分成直线执行的片段，局部值编号、公共子表达式消除这类局部分析可以在块内高效进行。CFG 为活跃变量分析、循环检测、代码移动这类全局分析和优化提供结构基础。这些内容在 *Engineering a Compiler*（下文简称 EaC）第 4 章 "Intermediate Representations" 中有讨论，EaC 各章与本教程各章的对应关系见 [附录A-EngineeringACompiler对照](附录A-EngineeringACompiler对照.md)。

在 TTIR 中，基本块就是 MLIR 的 Block。一个 `tt.func` 的 body 是一个 Region，其中包含若干 Block。结构化控制流（`scf.for`、`scf.if`）有自己的嵌套 Region，每个 Region 里有自己的 Block；非结构化控制流（`cf.br`、`cf.cond_br`）在同一个 Region 内的不同 Block 之间跳转。

## Triton 为什么从自研 IR 迁移到 MLIR

Triton 在 2019 年的原始论文中使用的是自研的 IR 基础设施，后续的 2.0 版本全面迁移到了 MLIR。这样做的理由，以及迁移之后得到的实际好处，可以归为六点。

1. **可扩展性和方言互操作性。** MLIR 的方言机制允许 Triton 定义自己专属的 IR（TTIR 和 TTGIR），同时复用标准方言（`arith`、`math`、`scf`），不必从头构建整套编译基础设施。实际使用时，`tt.`、`arith.`、`scf.`、`math.` 的 Operation 可以混合出现在同一个 IR module 里，各方言的 pass 协同工作。
2. **渐进式 lowering。** MLIR 的方言转换框架直接支持从高层方言到低层方言的 lowering，Triton 的两级 IR 设计（TTIR → TTGIR → LLVM IR）采用的正是这个范式。
3. **pass 基础设施。** MLIR 提供了 PassManager、Pattern Rewrite、Canonicalizer 等成熟的基础设施，Triton 直接使用，不必自己实现。规范化（Canonicalizer）、公共子表达式消除（CSE）、函数内联（Inliner）这些通用优化都不需要 Triton 自己写。
4. **声明式重写规则。** 借助 TableGen 的 `Pattern` 定义，编译器开发者可以用声明式的方式描述 Operation 的优化规则（如 `tt.make_range{0,4}` → `arith.constant`），不需要手写 C++ 重写逻辑。
5. **生态兼容性。** PyTorch（通过 `torch-mlir`）、TensorFlow（通过 `tf-mlir`）、JAX（通过 `jax-mlir`）都采用 MLIR，Triton 使用 MLIR 有助于与这些框架集成。
6. **可验证性。** MLIR 的 Verifier 框架在 pass 之间自动检查 IR 的结构完整性（类型匹配、Region 约束、trait 要求的条件），编译器出 bug 的情况大大减少。

## Triton 为什么定义自己的方言

MLIR 的标准方言（`arith`、`memref`、`scf`）已经提供了丰富的 Operation，Triton 仍然定义了 `tt` 方言，也不直接使用 MLIR 的 `gpu`、`memref`、`linalg` 等标准方言。原因有五个。

**以块为单位的编程模型需要专属的抽象。** Triton 的编程模型以块（tile）而不是单个 thread 为基本单位，一个 program（也就是 GPU 里的 thread block）内的所有 thread 共同处理一个块的数据。这种编程模型需要下面这些专属 Operation 才能表达：

- `tt.make_range`：生成 `[start, end)` 的整数序列，这是在块内构建索引的基础。
- `tt.splat`：把标量广播到整个块，这是块内每个 thread 拿到相同参数的方式。
- `tt.addptr`：对指针的张量做偏移计算，这是块一级指针算术的基础。

标准 MLIR 方言没有直接等价的 Operation：`arith` 只提供标量算术，`memref` 的内存模型与 Triton 的块不一致。

**`tt.load`、`tt.store` 的语义与 `memref` 的 load/store 不同。** Triton 的 `tt.load` 和 `tt.store` 在语义上包含三类参数：`mask`（处理边界元素）、缓存修饰符（cache modifier，缓存策略）和 `other`（被屏蔽位置的填充值）。它们还支持指针的张量（Tensor of Pointer）和谓词执行（predication，即 masking）。标准 MLIR 的 `memref.load` 没有这些 GPU 编程中必需的语义，它也不如 `tt.load`、`tt.store` 契合 Triton 以块为基础的模型。

**layout 编码需要类型系统的支持。** TTIR 的张量类型（`tensor<shape x T>`）可以携带 encoding 属性。这个字段在 TTIR 阶段是一个 layout 占位符，在 TTIR → TTGIR 的 lowering 过程中被填成具体的分布式 layout（`blocked`、`mma`、`dot_op` 等）。标准 MLIR 的 `tensor` 类型也支持 encoding，但编码的是 strided layout 或 sparse layout，与 Triton 的 GPU 分布式 layout 语义不同。TTGIR 的 layout 编码需要嵌入类型系统，标准方言的类型系统不具备这种能力。

为了约束 encoding 的传播，Triton 在 `triton/include/triton/Dialect/Triton/IR/TritonInterfaces.td` 中定义了自己专有的 trait：

```tablegen
// triton/include/triton/Dialect/Triton/IR/TritonInterfaces.td
def SameOperandsEncoding : NativeOpTrait<"SameOperandsEncoding">;
def SameOperandsAndResultEncoding : NativeOpTrait<"SameOperandsAndResultEncoding">;
def VerifyTensorLayoutsTrait : NativeOpTrait<"VerifyTensorLayoutsTrait">;
```

这些 trait 保证：encoding 被分配之后，操作数之间的 layout 一致性会在编译期得到验证。

**标准方言无法表达两级抽象。** TTIR 是硬件无关的，TTGIR 是硬件感知的，标准方言没有这种两层的抽象。

**只定义有差异的部分。** Triton 用一个尽量小的自有方言精确控制 IR 的语义：对不需要特殊语义的 Operation（加法、乘法、比较），直接使用 `arith` 方言的 `arith.addf`、`arith.muli`、`arith.cmpf` 等，不重复实现已有的操作。自定义方言同时让 Triton 完全控制 lowering 路径和优化策略。只定义差异化的部分，是 MLIR 生态推荐的实践。

## TTIR 与 TTGIR 的分工

Triton 的编译 pipeline 里有一个关键步骤，就是 TTIR → TTGIR 的转换。

如果只用一级 IR，把硬件特定的信息（内存 layout、warp 分配）直接混进数据流 IR，会带来三个问题：

- IR 变得复杂且难以分析，数据流和并行化逻辑缠绕在一起。
- 硬件无关的优化（如常量折叠、死代码消除）变得困难。
- 跨后端移植困难，因为每个后端的 layout 编码不同。

所以 Triton 把 IR 分成两级，每级表达不同的事情：

- TTIR 是硬件无关层，表达"计算什么"（What to compute）。Operation 的语义只描述数据流，即矩阵乘法、规约、加载和存储，不涉及 GPU 上的具体执行方式。TTIR 可以在没有任何 GPU 信息的情况下做通用优化。
- TTGIR 是硬件感知层，表达"怎样计算"（How to compute）。它为每个张量分配分布式 layout（哪个 thread 持有哪个元素），插入共享内存分配和同步操作，表示数据在内存层次之间的移动。

这样分开之后有三点好处：TTIR 层的优化（CSE、常量折叠、循环剥离）与硬件解耦；TTGIR 层的优化（合并访问、流水线）可以专注于硬件相关的决策；新增后端（如 AMD、Ascend）只需要实现 TTGIR 的扩展方言，不必修改 TTIR。TTGIR 一侧的 layout 系统和内存空间见 [07-TTGIR设计](07-TTGIR设计.md)。

## TTIR 的 Operation 继承层次与一览

TTIR 的 Operation 都继承自 TableGen 基类 `TT_Op`。基类默认给所有 Triton Operation 加上两个 trait：`TensorSizeTrait` 和 `VerifyTensorLayoutsTrait`，前者检查操作数的张量大小是否合法，后者检查 layout 编码是否一致。`TritonOps.td` 中定义的继承层次如下：

```mermaid
classDiagram
    class TT_Op {
        <<base class>>
        +TensorSizeTrait
        +VerifyTensorLayoutsTrait
    }
    TT_Op <|-- TT_LoadOp
    TT_Op <|-- TT_StoreOp
    TT_Op <|-- TT_MakeRangeOp
    TT_Op <|-- TT_DotOp
    TT_Op <|-- TT_ReduceOp
    TT_Op <|-- TT_BroadcastOp
    TT_Op <|-- TT_TransOp
    TT_Op <|-- TT_SplatOp
    TT_Op <|-- TT_ReshapeOp
    TT_Op <|-- TT_CatOp
    TT_Op <|-- TT_GatherOp
    TT_Op <|-- TT_ScanOp
    TT_Op <|-- TT_AtomicRMWOp
    TT_Op <|-- TT_GetProgramIdOp
    TT_Op <|-- TT_AddPtrOp
    TT_Op <|-- TT_ExpandDimsOp
```

下表列出每个 Operation 的参数、结果和用途。前十个（`tt.load` 到 `tt.cat`）是下一节逐个讲解的核心 Operation，后六个是辅助 Operation。各 Operation 的 trait 写在它们的 TableGen 定义里，见下一节；`tt.store` 没有在下一节给出完整定义，它的 trait 是 `PredicatedOpInterface`。

| Operation | 参数 | 结果 | Region | 用途 |
|---|---|---|---|---|
| `tt.load` | `ptr`、`mask`（可选）、`other`（可选）、`cache`、`evict`、`isVolatile` | `result` | 无 | 从全局内存加载数据 |
| `tt.store` | `ptr`、`value`、`mask`（可选）、`cache`、`evict`、`ignore_cta` | 无 | 无 | 把数据存储到全局内存 |
| `tt.make_range` | `start`、`end`（`I32Attr`） | `TT_IntTensor` | 无 | 生成 `[start, end)` 的整数序列 |
| `tt.dot` | `a`、`b`、`c`、`inputPrecision`、`maxNumImpreciseAcc` | `d` | 无 | 矩阵乘法 `d = a×b + c` |
| `tt.reduce` | `srcs[]`、`axis` | `result[]` | `combineOp` | 沿指定轴的通用规约 |
| `tt.broadcast` | `src` | `result` | 无 | 扩展大小为 1 的维度 |
| `tt.trans` | `src`、`order` | `result` | 无 | 转置、重排张量的维度 |
| `tt.splat` | `src`（标量） | `TT_Tensor` | 无 | 把标量广播成张量 |
| `tt.reshape` | `src`、`allow_reorder`、`efficient_layout` | `result` | 无 | 重新解释张量的形状 |
| `tt.cat` | `lhs`、`rhs` | `result` | 无 | 拼接两个张量 |
| `tt.gather` | `src`、`indices`、`axis` | `result` | 无 | 沿指定轴按索引收集元素 |
| `tt.scan` | `srcs[]`、`axis`、`reverse` | `result[]` | `combineOp` | 前缀扫描（prefix scan） |
| `tt.atomic_rmw` | `atomic_rmw_op`、`ptr`、`val`、`mask`（可选）、`sem`、`scope` | `result` | 无 | 原子读-修改-写 |
| `tt.get_program_id` | `axis`（`ProgramIDDim`） | `i32` | 无 | 获取当前 program 的 ID |
| `tt.addptr` | `ptr`、`offset` | `result` | 无 | 指针偏移计算 |
| `tt.expand_dims` | `src`、`axis` | `result` | 无 | 插入大小为 1 的维度 |

## 函数、控制流和辅助 Operation

TTIR 的函数定义和调用沿用了 MLIR 标准方言的设计，但定义了自己的 `tt.func`、`tt.call` 和 `tt.return`：

```mlir
tt.func @my_kernel(%arg0: !tt.ptr<f32>) {
  %c0 = arith.constant 0 : i32
  %pid = tt.get_program_id {axis = 0 : i32} : i32
  ...
  tt.return
}
```

控制流方面，Triton 不定义自己的 `for`、`if`，直接使用 MLIR 的 `scf`（结构化控制流）方言和 `cf`（控制流）方言：`scf.for` 是计数循环，`scf.if` 是条件分支，`scf.while` 是条件循环；`cf.br` 是无条件分支，`cf.cond_br` 是条件分支，用于非结构化的控制流。复用标准方言、只定义有差异的部分，是 MLIR 生态推荐的实践。

除了上面表里的核心 Operation，TTIR 还包含下面这些辅助 Operation。

SPMD 操作。SPMD（Single Program Multiple Data，单程序多数据）是 GPU 编程的基本范式：

- `tt.get_program_id`：获取当前 program 的 ID（program 等价于 GPU 中的 CTA，即 thread block），支持 X、Y、Z 三个维度。在 Triton 的块编程模型中，它让每个 program 知道自己处理的是哪个块。
- `tt.get_num_programs`：获取 grid 中 program 的总数。

指针操作：

- `tt.addptr`：指针偏移计算（`ptr + offset`）。
- `tt.int_to_ptr`、`tt.ptr_to_int`：整数与指针互相转换。
- `tt.bitcast`：等位宽类型之间的按位转换。

原子操作：

- `tt.atomic_rmw`：原子读-修改-写，支持 AND、OR、XOR、ADD、FADD、MAX、MIN 等。
- `tt.atomic_cas`：原子比较并交换（Compare-And-Swap）。

张量操作：

- `tt.expand_dims`：插入大小为 1 的新维度。
- `tt.join`、`tt.split`：沿最后一个维度合并或拆分张量。
- `tt.gather`：按索引从输入张量中收集元素。
- `tt.histogram`：计算输入张量的直方图。

扫描操作：

- `tt.scan`：前缀扫描（prefix scan），沿指定轴做关联扫描，支持正向和反向。

## 十个核心 Operation 的语义

### `tt.make_range`：生成索引序列

`TritonOps.td` 第 839-860 行的定义：

```tablegen
def TT_MakeRangeOp : TT_Op<"make_range", [Pure]> {
    let summary = "make range";
    let description = [{
        Returns an 1D int32 tensor.
        Values span from $start to $end (exclusive), with step = 1
    }];
    let arguments = (ins I32Attr:$start, I32Attr:$end);
    let results = (outs TT_IntTensor:$result);
    let assemblyFormat = "attr-dict `:` type($result)";
}
```

`tt.make_range` 生成一个一维的 `int32` 张量，包含从 `start` 到 `end - 1` 的整数序列，步长为 1。例如 `tt.make_range {start = 0, end = 128}` 产生 `tensor<128xi32>`，值为 `[0, 1, 2, ..., 127]`。定义里 `start` 和 `end` 的类型是 `I32Attr`，是作为属性传入的编译期常量。

按 EaC 第 4 章的说法，`tt.make_range` 对应 IR 设计中的"常量张量生成"（constant tensor generation）。它是编译期常量折叠的候选：`I32Attr` 被解释为有符号 32 位整数 `int32`，当 `start` 和 `end` 在编译期已知时，fold 逻辑会把它替换成 `arith.constant dense<[0, 1, ..., 127]> : tensor<128xi32>`。

为什么用 `tt.make_range`，而不直接用 `arith.constant`？因为 `make_range` 表达的是"生成规则"，不是字面值。对很大的范围（例如 `BLOCK_SIZE=65536`），按规则存储比展开成字面值高效得多。fold 逻辑会在编译期把已知范围的 `make_range` 转换成 `arith.constant`。

`tt.make_range` 在编译过程中经过四个阶段：它在 TTIR 生成阶段由 Python 端的 code generator 创建；在 TTIR 层可能被 canonicalizer 折叠成 `arith.constant`；在 TTIR → TTGIR 的 lowering 中保持不变，因为它是不依赖 layout 的纯数据流操作；在 TTGIR → LLVM IR 的转换中被映射成算术指令，每个 GPU thread 用这些指令算出自己的索引。

### `tt.load`：从全局内存加载

`TritonOps.td` 第 214-273 行的定义：

```tablegen
def TT_LoadOp : TT_Op<"load", [
  SameLoadStoreOperandsAndResultShape,
  SameLoadStoreOperandsAndResultEncoding,
  AttrSizedOperandSegments,
  DeclareOpInterfaceMethods<PredicatedOpInterface>,
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
  DeclareOpInterfaceMethods<InferTypeOpInterface>,
  TypesMatchWith<"result matches ptr type", "ptr", "result",
                 "getPointeeType($_self)">,
  TypesMatchWith<"mask type matches ptr type", "ptr", "mask",
                 "getI1SameShape(getPointeeType($_self))", ...>,
  TypesMatchWith<"other matches ptr type", "ptr", "other",
                 "getPointeeType($_self)", ...>
]> {
    let summary = "Load from a pointer or tensor of pointers";
    let arguments = (ins
      TT_PtrLike:$ptr,
      Optional<TT_BoolLike>:$mask,
      Optional<TT_Type>:$other,
      DefaultValuedAttr<TT_CacheModifierAttr, "::mlir::triton::CacheModifier::NONE">:$cache,
      DefaultValuedAttr<TT_EvictionPolicyAttr, "::mlir::triton::EvictionPolicy::NORMAL">:$evict,
      DefaultValuedAttr<BoolAttr, "false">:$isVolatile
    );
    let results = (outs TT_Type:$result);
}
```

`tt.load` 从 `ptr` 指向的全局内存地址加载数据。`ptr` 可以是单个指针（`!tt.ptr<T>`），也可以是指针的张量（`tensor<shape x !tt.ptr<T>>`）。各个参数的含义如下：

| 参数 | 类型 | 说明 |
|---|---|---|
| `ptr` | `TT_PtrLike` | 源地址，可以是标量指针，也可以是指针的张量 |
| `mask` | `Optional<TT_BoolLike>` | 掩码，为 `false` 的元素不执行加载 |
| `other` | `Optional<TT_Type>` | 被屏蔽位置的填充值，类型与 `ptr` 指向的类型一致 |
| `cache` | `CacheModifier` | L1 缓存策略：`NONE`、`CA`、`CG`、`WB`、`CS`、`WT`、`CV`，默认 `NONE` |
| `evict` | `EvictionPolicy` | 驱逐策略：`NORMAL`、`EVICT_FIRST`、`EVICT_LAST`，默认 `NORMAL` |
| `isVolatile` | `BoolAttr` | 是否标记为 volatile（抑制优化），默认 `false` |

定义中有三条 `TypesMatchWith` 类型约束：

- `result` 的类型等于 `ptr` 被解引用后的类型（`getPointeeType`）。
- `mask` 的类型是与 `ptr` 解引用后同形状的 `i1` 张量（`getI1SameShape`）。
- `other` 的类型与 `ptr` 解引用后的类型相同。

按 EaC 第 7 章的说法，`tt.load` 是 IR 中对"内存读取"操作的抽象。它和低级 IR（如 LLVM IR）的 `load` 不同：TTIR 的一次 `load` 可以加载整个块，lowering 时才展开成每个 GPU thread 各自的 `ld.global` PTX 指令。

`tt.load` 带 `mask` 和 `other` 两个参数，是因为在块编程模型中，块的边界可能和数据边界不对齐。例如数据大小是 1000，`BLOCK_SIZE=128`，最后一个块里只有 104 个有效元素。`mask` 用来处理这种边界情况，`other` 提供填充值（默认为 0）。边界处理因此从用户代码移到了 IR 的语义层，后端的代码生成得以简化。

### `tt.store`：写入全局内存

`tt.store`（第 275-314 行）是 `tt.load` 的对称操作，把数据写入全局内存。它的参数是 `ptr`、`value`、`mask`、`cache`、`evict`，以及一个额外的 `ignore_cta`（`UnitAttr`，用于跨 CTA 的存储优化）。它和 `tt.load` 的关键差别是不产生 SSA 结果值（没有 `results`），只有副作用（`MemWrite<GlobalMemory>`）。

### `tt.reduce`：通用规约

`TritonOps.td` 第 726-747 行的定义：

```tablegen
def TT_ReduceOp: TT_Op<"reduce", [Pure, SameOperandsShape, SameOperandsEncoding,
                                   SingleBlock,
                                   DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
    let summary = "Reduction using generic combination algorithm";
    let arguments = (ins Variadic<TT_Tensor>:$srcs, I32Attr:$axis);
    let results = (outs Variadic<TT_Type>:$result);
    let regions = (region SizedRegion<1>:$combineOp);
}
```

`tt.reduce` 沿指定的 `axis` 对输入张量做规约。`combineOp` 是一个只有单个 Block 的 Region（定义里的 `SingleBlock` trait 和 `SizedRegion<1>` 都指这一点），它定义规约的组合函数，例如求和用 `arith.addf`，求最大值用 `arith.maximumf`。`combineOp` 以 `tt.reduce.return`（第 749-754 行）结尾，由它返回规约结果。文本形式见前文 Region 一节的例子。

规约是数据并行计算的核心模式（EaC 第 8、9 章）。TTIR 用 Region 来定义规约，而不是为每种规约定义一个固定的 Operation。这样一个 Operation 可以表达任意可结合的二元操作（求和、求最大值、求最小值、逻辑与、逻辑或等）。代价是后端必须能处理任意 Region，并在 GPU 上高效地实现它，例如用 warp shuffle 加 shared memory。

`tt.reduce` 在 TTIR 中创建，在 TTGIR lowering 时被分配 layout，在代码生成时映射成 warp shuffle 指令序列（`__shfl_xor_sync`）和 shared memory 上的规约树。

### `tt.dot`：矩阵乘加

`TritonOps.td` 第 631-667 行的定义：

```tablegen
def TT_DotOp : TT_Op<"dot", [Pure,
                             DeclareOpInterfaceMethods<InferTypeOpInterface>,
                             DeclareOpInterfaceMethods<DotOpInterface>,
                             TypesMatchWith<"result's type matches accumulator's type",
                                            "d", "c", "$_self">]> {
    let summary = "dot";
    let description = [{
        $d = matrix_multiply($a, $b) + $c.
        $inputPrecision describes how to exercise the TC when the inputs are f32.
    }];
    let arguments = (ins
      TT_FpIntTensor:$a, TT_FpIntTensor:$b, TT_FpIntTensor:$c,
      DefaultValuedAttr<TT_InputPrecisionAttr, "::mlir::triton::InputPrecision::IEEE">:$inputPrecision,
      DefaultValuedAttr<I32Attr, "0">:$maxNumImpreciseAcc
    );
    let results = (outs TT_FpIntTensor:$d);
}
```

`tt.dot` 执行 `d = a * b + c`，即矩阵乘法之后加上累加器，也就是 fused multiply-add。定义中的 `TypesMatchWith` 要求结果 `d` 的类型与累加器 `c` 的类型相同。`inputPrecision` 控制 Tensor Core 的精度模式，说明的是输入为 f32 时怎样使用 Tensor Core（TC）：

| 值 | 含义 |
|---|---|
| `tf32` | 使用 Tensor Core 的 TF32 模式 |
| `tf32x3` | 3xTF32 方法，用来提升精度 |
| `ieee` | 不使用 Tensor Core，用软件实现（默认值） |
| `bf16x3` | 3xBF16 方法 |
| `bf16x6` | 6xBF16 方法 |

`tt.dot` 是对 Tensor Core 矩阵乘加操作的高级抽象（EaC 第 10 章）。在指令选择阶段，它被映射成特定 GPU 架构的 MMA（Matrix Multiply-Accumulate）指令，例如 NVIDIA 的 `mma.sync.aligned.m16n8k8`。

为什么 `tt.dot` 定义成 fused multiply-add（`a * b + c`），而不是单纯的乘法？因为 GPU 的 Tensor Core 就是按这个形式工作的：MMA 指令执行的本来就是 `D = A * B + C`。IR 直接按这个形式建模，后面的 pass 就不必再去识别和融合"乘法加法"（multiply + add）的模式。

### `tt.broadcast`：扩展大小为 1 的维度

`TritonOps.td` 第 462-482 行的定义：

```tablegen
def TT_BroadcastOp : TT_Op<"broadcast", [Pure,
                                         SameOperandsAndResultElementType,
                                         SameOperandsAndResultEncoding]> {
    let summary = "broadcast a tensor";
    let description = [{
      For a given tensor, broadcast changes one or more dimensions with size 1
      to a new size, e.g. tensor<1x32x1xf32> -> tensor<2x32x4xf32>.
      You cannot change the size of a non-1 dimension.
    }];
    let arguments = (ins TT_Tensor:$src);
    let results = (outs TT_Tensor:$result);
}
```

`tt.broadcast` 把输入张量中大小为 1 的维度扩展到目标大小，是 NumPy 和 PyTorch 的广播语义在 IR 层的对应物。它只能扩展大小为 1 的维度，不能改变非 1 维度的大小；目标形状已经写在结果的类型（`type($result)`）里，例如 `tensor<1x32x1xf32>` 变成 `tensor<2x32x4xf32>`。

为什么要有显式的 `tt.broadcast`，而不是让 Operation 隐式广播？在 TTIR 中，所有 Operation 的类型必须严格匹配（由 `SameOperandsAndResultShape` 等 trait 约束）。显式的 `tt.broadcast` 让形状转换在 IR 中可见，便于分析和优化。例如做 broadcast 消除：如果后面的 Operation 并不需要广播后的形状，这个 broadcast 就可以去掉。

### `tt.trans`：转置和维度重排

`TritonOps.td` 第 539-584 行的定义：

```tablegen
def TT_TransOp : TT_Op<"trans", [Pure, TransposeOpInterface,
                                 InferTensorTypeOpWithLayoutEquivalence,
                                 SameOperandsAndResultElementType]> {
    let summary = "rearrange the dimensions of a tensor";
    let description = [{
      Although this op is called "trans", it implements both tl.trans() and
      tl.permute(). ("permute" might be a better name, but it's called "trans"
      because originally it only supported 2D tensors.)
    }];
    let arguments = (ins TT_Tensor:$src, DenseI32ArrayAttr:$order);
    let results = (outs TT_Tensor:$result);
}
```

`tt.trans` 按 `order` 数组重排张量的维度。例如输入形状是 `[1,2,4]`，`order=[2,0,1]`，输出形状是 `[4,1,2]`。定义的说明里提到，它虽然叫 `trans`，但同时实现了 `tl.trans()` 和 `tl.permute()`；叫这个名字是因为最初只支持二维张量。

`tt.trans` 有一处重要的设计。它的实现注释写道：

> In the TritonGPU dialect, an encoding is chosen for this op's output so it's a nop from the perspective of code generation.

也就是说，`tt.trans` 不产生实际的数据移动。TTGIR 为转置的输出选择一种 layout，使转置在"每个 GPU thread 持有哪个元素"的意义上成为恒等操作，相当于给每个 thread 持有的元素重新命名。实际的数据移动发生在转换 layout 的 `ConvertLayoutOp` 里（见 [07-TTGIR设计](07-TTGIR设计.md)）。这样一来，多个数据重排操作（transpose、reshape、concat）可以链式组合，不必在每一步之后都通过 shared memory 做一次实际的数据交换。

### `tt.splat`：把标量广播成张量

`TritonOps.td` 第 398-410 行的定义：

```tablegen
def TT_SplatOp : TT_Op<"splat", [Pure,
                                 SameOperandsAndResultElementType,
                                 SameOperandsAndResultEncoding]> {
    let summary = "splat";
    let arguments = (ins TT_Type:$src);
    let results = (outs TT_Tensor:$result);
    let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";
}
```

`tt.splat` 把标量值复制到张量的每个元素位置。MLIR 标准方言已经有 `vector.splat`，Triton 仍然定义了 `tt.splat`，为的是让它与 Triton 的张量类型约束和 layout 编码的传播兼容。

### `tt.reshape`：重新解释张量形状

`TritonOps.td` 第 437-460 行的定义：

```tablegen
def TT_ReshapeOp : TT_Op<"reshape", [Pure, SameOperandsAndResultElementType]> {
    let summary = "reinterpret a tensor to a different shape.";
    let description = [{
        If allow_reorder is set the compiler is free to change the order of
        elements to generate more efficient code.
        If efficient_layout is set, this is a hint that the destination
        layout should be kept for performance reason.
    }];
    let arguments = (ins TT_Tensor:$src,
                        UnitAttr:$allow_reorder,
                        UnitAttr:$efficient_layout);
    let results = (outs TT_Tensor:$result);
}
```

`tt.reshape` 重新解释张量的形状，元素总数保持不变。它有两个属性。`allow_reorder` 允许编译器改变元素的物理顺序，以此生成更高效的代码。`efficient_layout` 是一个提示，告诉编译器出于性能原因应当保留目标 layout。

reshape 在 GPU 上是有代价的，它可能要求在 shared memory 中重排数据（EaC 第 7 章）。`allow_reorder` 给编译器留出了空间，让它可以在 reshape 的语义和物理 layout 的效率之间做取舍。

### `tt.cat`：拼接两个张量

`TritonOps.td` 第 485-497 行的定义：

```tablegen
def TT_CatOp : TT_Op<"cat", [NoMemoryEffect,
                             SameTypeOperands,
                             SameOperandsAndResultElementType]> {
    let summary = "concatenate 2 tensors";
    let arguments = (ins TT_Tensor:$lhs, TT_Tensor:$rhs);
    let results = (outs TT_Tensor:$result);
}
```

`tt.cat` 把两个类型相同的张量拼接起来。TTIR 层的 `tt.cat` 没有 `dim` 参数，因为它只在 Python 层 `tl.cat` 的 `can_reorder=True` 时使用：这时编译器可以自由重排元素的顺序，拼接维度是多少无关紧要。Python 层 `can_reorder=False` 的 `tl.cat` 被分解成 `join`、`permute`、`reshape` 三个操作，不会直接生成 `tt.cat`。`tt.cat` 的 trait 是 `NoMemoryEffect` 而不是 `Pure`，原因是编译器在拼接过程中可能重排元素的顺序。

## TTIR 的类型系统

TTIR 的类型系统建立在 MLIR 内置类型之上，只新增了一个自定义的指针类型。类型定义在 `TritonTypes.td` 里。

### 类型层次

TTIR 用一组类型约束表达"某个 Operation 接受哪些类型"。这些约束之间的层次关系如下：

```mermaid
classDiagram
    class TT_Type
    class TT_FloatLike
    class TT_IntLike
    class TT_PtrLike
    class TT_PtrType
    class RankedTensorType
    TT_Type <|-- TT_FloatLike
    TT_Type <|-- TT_IntLike
    TT_Type <|-- TT_PtrLike
    TT_PtrLike --> TT_PtrType : 基于
    TT_FloatLike --> RankedTensorType : 可封装为
    TT_IntLike --> RankedTensorType : 可封装为
```

每个约束的含义如下：

| 约束 | 含义 |
|---|---|
| `TT_Type` | Triton IR 中的任意类型 |
| `TT_FloatLike` | 浮点类型 F8E4M3FN、F8E5M2、F16、BF16、F32、F64，以及以它们为元素的张量 |
| `TT_IntLike` | 整数类型 I1、I4、I8、I16、I32、I64，以及以它们为元素的张量 |
| `TT_PtrLike` | 指针类型 `!tt.ptr<T>`，以及以它为元素的张量 |
| `TT_PtrType` | 自定义指针类型 `!tt.ptr<T, addressSpace>`，`TT_PtrLike` 以它为基础 |
| `RankedTensorType` | MLIR 内置的 `tensor<shape x T>`，浮点类型和整数类型可以作为它的元素类型 |

### 标量类型

```tablegen
// 浮点类型
def TT_Float : AnyTypeOf<[F8E4M3FN, F8E4M3FNUZ, F8E5M2, F8E5M2FNUZ,
                           F16, BF16, F32, F64], "floating-point";

// 整数类型
def TT_Int : AnyTypeOf<[I1, I4, I8, I16, I32, I64], "integer";
```

浮点类型 `TT_Float` 包括 F16、BF16、F32、F64 和四种 FP8 类型。Triton 支持 FP8 的 E4M3 和 E5M2 两种格式，包括无符号的变体 FNUZ；现代 GPU（Hopper 架构及以上）上的 FP8 Tensor Core 要用到这些类型。整数类型 `TT_Int` 包括 I1、I4、I8、I16、I32、I64。

### 指针类型 `tt.ptr<T>`

```tablegen
def TT_PtrType : TritonTypeDef<"Pointer", "ptr"> {
    let parameters = (ins "Type":$pointeeType, "int":$addressSpace);
}
```

`tt.ptr<T>` 是 Triton 在 MLIR 中自定义的唯一新类型。它有两个参数：`pointeeType` 是指向的数据类型，只能是标量类型，不能是张量类型；`addressSpace` 是地址空间编号（1 表示 global，3 表示 shared，此外还有其他取值）。

一条关键的约束是指针只能指向标量元素类型，不能指向其他指针或张量。这条约束简化了别名分析和内存依赖分析。

### 张量类型 `tensor<shape x T>`

张量类型实际上就是 MLIR 内置的 `RankedTensorType`，Triton 通过类型约束限制元素类型 `T` 的取值范围：

```tablegen
def TT_FpIntTensor : RankedTensorOf<[TT_Float, TT_Int]>;
def TT_Tensor : RankedTensorOf<[TT_Float, TT_Int, TT_Ptr]>;
```

`TT_Tensor` 的元素类型可以是浮点、整数或指针。`tensor<shape x !tt.ptr<T>>` 这种指针的张量是 Triton 块编程模型的核心：每个 thread 负责一个元素，整个 program 作为一个块处理一段数据，所以需要一个"指针的张量"来描述块里每个位置的源地址。

指针的张量有自己的类型约束 `TT_PtrTensor`（`tensor<Nx...x!tt.ptr<T>>`）。此外 TTIR 还定义了 TMA 张量描述符类型 `!tt.tensordesc<...>`（`TT_TensorDescType`）。TTIR 和 TTGIR 的类型总表见 [附录B-MLIR速查](附录B-MLIR速查.md) 的 B.4 节。

## TTIR 的属性

TTIR 的属性（Attribute）主要用来编码编译期的常量元数据。属性和操作数不同：操作数是运行时的值，属性在编译期就已确定。关键的属性定义在 `TritonAttrDefs.td` 里。

### encoding：layout 占位符

在 TTIR 中，张量类型可以携带 encoding。需要说明的是，encoding 并不是 `TritonAttrDefs.td` 里显式定义的独立属性，而是 MLIR `RankedTensorType` 的内置字段。在 TTIR 阶段，encoding 是一个占位符，它的值在 TTIR → TTGIR lowering 之前可能为空，因为这时还没有分配具体的 layout。lowering 过程中，Triton 的 layout 传播（layout propagation）pass 为每个张量分配具体的 encoding 值（`blocked`、`mma`、`dot_op` 等）。`VerifyTensorLayoutsTrait`（定义在 `TritonInterfaces.td`）保证所有 TTIR Operation 的 encoding 一致：encoding 被分配之后，操作数和结果的 encoding 必须满足特定的兼容性约束。

TTIR 阶段的 encoding 是始终为空，还是在某些 pass 之后被部分填充，教程没有给出确定的结论。

### 枚举属性

下面是三个枚举属性的定义：

```tablegen
// 缓存策略（Load/Store 用）
def TT_CacheModifierAttr : I32EnumAttr<"CacheModifier", "", [
    I32EnumAttrCase<"NONE", 1, "none">,
    I32EnumAttrCase<"CA", 2, "ca">,   // cache at all levels
    I32EnumAttrCase<"CG", 3, "cg">,   // cache at global level
    I32EnumAttrCase<"WB", 4, "wb">,   // write-back
    I32EnumAttrCase<"CS", 5, "cs">,   // cache streaming
    I32EnumAttrCase<"WT", 6, "wt">,   // write-through
    I32EnumAttrCase<"CV", 7, "cv">,   // cache volatile
]];

// 程序维度（get_program_id/get_num_programs 用）
def TT_ProgramDim : I32EnumAttr<"ProgramIDDim", "", [
    I32EnumAttrCase<"X", 0, "x">,
    I32EnumAttrCase<"Y", 1, "y">,
    I32EnumAttrCase<"Z", 2, "z">,
]];

// 内存语义（Atomic 操作用）
def TT_MemSemanticAttr : I32EnumAttr<"MemSemantic", "", [
    I32EnumAttrCase<"RELAXED", 1, "relaxed">,
    I32EnumAttrCase<"ACQUIRE", 2, "acquire">,
    I32EnumAttrCase<"RELEASE", 3, "release">,
    I32EnumAttrCase<"ACQUIRE_RELEASE", 4, "acq_rel">,
]];
```

TTIR 的其他枚举属性（`EvictionPolicy`、`MemSyncScope`、`AtomicRMW`、`RoundingMode`、`InputPrecision`、`PaddingOption`）和上面三个一样都是 `I32EnumAttr`，完整列表见 [附录B-MLIR速查](附录B-MLIR速查.md) 的 B.5 节。

## 从 TableGen 定义到 C++ 代码

理解 TTIR 的 TableGen 定义怎样变成可运行的 C++ 代码，有助于理解整个方言的工程实现。流程如下：

```text
TritonOps.td / TritonTypes.td / TritonAttrDefs.td
        │
        ▼  (MLIR TableGen backend: mlir-tblgen)
        │
   .h.inc / .cpp.inc  文件（自动生成）
        │
        ▼  (#include 到 C++ 文件中)
        │
  Dialect.h / Types.h 等  （手动编写的 C++ 胶水代码）
```

自动生成的内容包括四部分：

1. Operation 类（`Ops.h.inc`）：TableGen 中的每个 `def` 生成一个对应的 C++ 类（如 `TT_LoadOp` → `LoadOp`），包含 getter 方法（`getPtr()`、`getMask()` 等）、builder、verifier 和 canonicalizer 的框架。
2. Type 类（`Types.h.inc`）：`TT_PtrType` → `PointerType`，包含 `getPointeeType()`、`getAddressSpace()` 等访问器。
3. 枚举类（`OpsEnums.h.inc`）：`CacheModifier`、`EvictionPolicy` 等枚举的 C++ 定义和字符串转换函数。
4. 方言注册：`Dialect.h.inc` 中包含 `registerTypes()` 和所有 Operation 的注册逻辑。

手动编写的 C++ 文件（如 `lib/Dialect/Triton/IR/` 下的实现文件）负责三件事：

- Operation 的 verifier 和 canonicalizer 实现，例如 `TT_LoadOp::verify()`、`TT_LoadOp::getCanonicalizationPatterns()`。
- Type 的自定义 print 和 parse 逻辑，例如 `PointerType::print()`、`PointerType::parse()`。
- fold 逻辑，例如把 `tt.make_range{0, 4}` fold 成 `arith.constant dense<[0,1,2,3]>`。

`TritonOps.td`、`TritonTypes.td`、`TritonAttrDefs.td` 都在 `triton/include/triton/Dialect/Triton/IR/` 目录下，这个目录里的所有 `.td` 文件是 TTIR 定义的来源，阅读时以它们为准；`triton/lib/Dialect/Triton/` 是方言的实现。TableGen 记录怎样生成 `.inc` 文件、`Operation::create` 怎样构建 Operation，见 [05-MLIR基础设施/12-Operation-create与尾分配](../05-MLIR基础设施/12-Operation-create与尾分配.md)。

## TTIR 在 IR 链上的位置

TTIR 不是孤立存在的，它是 ML 编译器生态中 IR 链的一环。下表把它和另外两种常见的 ML 编译器 IR 放在一起比较：

| 特性 | FX Graph | StableHLO | TTIR |
|---|---|---|---|
| 层级 | 框架层（Python 对象图） | 高级 ML IR | 中级 GPU IR |
| 使用者 | PyTorch 的 Dynamo 和 Inductor | JAX、TF、PyTorch（通过 torch-xla） | Triton 编译器 |
| 表示 | Python 的 `torch.fx.Node` 图 | MLIR 方言（`stablehlo.`） | MLIR 方言（`tt.`） |
| 粒度 | 算子级（`aten.addmm`） | 算子级（`stablehlo.dot_general`） | 块级（`tt.dot` 加 `tt.load`） |
| 硬件感知 | 无 | 无 | 通过 encoding 占位符为 TTGIR 做准备 |
| 操作数 | 完整张量（如 `[2048,2048]`） | 完整张量 | 块级张量（如 `[128,128]`） |

### FX Graph 到 TTIR

在 PyTorch 的 `torch.compile` 流程中：

1. Dynamo 捕获 Python 字节码，构建 FX Graph（Python 的 `torch.fx.Graph` 对象）。
2. Inductor 把 FX Graph 中的每个算子 lower 成 Triton kernel 调用（通过 `TritonScheduling` 和 `TritonCodegen`）。
3. 对每个 Triton kernel，`triton/python/triton/compiler/code_generator.py` 生成 TTIR。
4. TTIR 经过 lowering 转换成 TTGIR。
5. TTGIR 转换成 LLVM IR，再到 PTX，最后到 CUBIN。

所以这三种 IR 各占一层。FX Graph 是"框架感知"的最高层 IR，它知道 `aten.addmm` 是什么；TTIR 是"编译器感知"的中层 IR，它知道块一级的数据流；LLVM IR 是"硬件感知"的最低层 IR。

### TTIR 与 StableHLO

StableHLO 是 Google 推动的 ML 算子标准化方言（`stablehlo.add`、`stablehlo.dot_general` 等），定位在"全张量操作"这一层。TTIR 定位在"块级操作"这一层，所有操作都假定数据已经被切分成块。StableHLO 的 `stablehlo.dot_general` 作用在 `[M,K] x [K,N]` 的完整矩阵上，TTIR 的 `tt.dot` 作用在一个块上（如 `[128,128] x [128,128]`）。这个粒度上的差别反映了 Triton 的基本理念：块是编译的基本单位。

## 以块为编程单元在 IR 上的体现

以块为基本编程单元的思想见 [04-编译器导论与Triton全景](04-编译器导论与Triton全景.md)，这一节讲它在 TTIR 上的三个具体体现。

1. **没有标量指令。** TTIR 没有"对单个 float 做加法"的 Operation。所有算术（`arith.addf` 等）的操作数都是张量，也就是块。标量必须先经 `tt.splat` 广播成张量才能参与运算。
2. **指针的张量化。** `tt.load` 的 `ptr` 操作数可以是 `tensor<128x!tt.ptr<f32>>`，即 128 个指针组成的张量，每个 thread 按自己的指针加载数据。这把 GPU 的 SIMT 执行模型直接映射到了 IR 中：128 个 thread 并行执行同一条 `tt.load`，各自使用自己的指针。
3. **SPMD 语义。** `tt.get_program_id` 表达的是 SPMD 编程范式：每个 program（CTA）独立执行，通过 program_id 确定自己处理的数据分段。这是数据并行性在 IR 中的一种显式编码。

## TTIR 的不变量

TTIR 的设计通过类型约束和 trait 强制执行四个不变量：

| 不变量 | 负责检查的 trait 或约束 | 内容 |
|---|---|---|
| 张量大小一致 | `TensorSizeTrait` | 所有 Triton Operation 的操作数张量，总元素数必须是 2 的幂（块的大小恒为 2 的幂） |
| layout 编码一致 | `VerifyTensorLayoutsTrait` | encoding 被分配后，操作数和结果的 encoding 必须兼容 |
| load 和 store 的形状匹配 | `SameLoadStoreOperandsAndResultShape` | `tt.load` 的 `ptr` 和结果、`tt.store` 的 `ptr` 和 `value` 必须有相同的形状 |
| 指针解引用后的类型匹配 | `TypesMatchWith` | `tt.load` 的结果类型等于 `ptr` 的 pointee 类型；`tt.store` 的 `value` 类型等于 `ptr` 的 pointee 类型 |

这些不变量在编译时由 MLIR 的 Verifier 自动检查，违反时产生的是编译错误，而不是运行时崩溃。

## 小结

- MLIR 用 Operation、Region、Block、方言四个核心概念支持多级 IR 的共存和渐进式 lowering。TTIR 是定义在 MLIR 上的自定义方言，命名空间是 `tt`。Triton 复用 `arith`、`math`、`scf`、`cf` 等标准方言，只定义与块编程模型、layout 编码、带掩码的访存有关的那部分 Operation。
- TTIR 的 10 种核心 Operation 覆盖了块编程模型的需求：索引生成（`tt.make_range`）、内存访问（`tt.load`、`tt.store`）、规约（`tt.reduce`）、矩阵乘法（`tt.dot`）、形状操作（`tt.broadcast`、`tt.trans`、`tt.splat`、`tt.reshape`、`tt.cat`）。
- TTIR 的类型系统在 MLIR 内置类型之上只新增了带地址空间的指针类型 `tt.ptr<T>`，并通过类型约束（`TT_FloatLike`、`TT_IntLike`、`TT_PtrLike`）控制每个 Operation 接受的类型范围。
- TTIR 严格遵循 SSA 形式和结构化控制流：每个值只定义一次，控制流汇合用 Block 参数表达，控制流由 `scf.for`、`scf.if`（结构化）或 `cf.br`、`cf.cond_br`（非结构化）表达。
- 在 ML 编译器生态中，TTIR 位于 FX Graph（框架层）和 LLVM IR（硬件层）之间，是块一级的、硬件无关的数据流 IR。它和 StableHLO 的主要差别是粒度：StableHLO 的操作作用于完整张量，TTIR 的操作作用于块。

## 延伸阅读

- MLIR 官方 Tutorial：<https://mlir.llvm.org/docs/Tutorials/Toy/>。Toy 语言教程通过构建一个小型 DSL 讲解方言、Operation、pass 的完整流程。
- MLIR Language Reference：<https://mlir.llvm.org/docs/LangRef/>。MLIR 的正式语言参考，涵盖 Operation、Type、Attribute 的完整语法和语义。
- *Engineering a Compiler* 第 4 章 "Intermediate Representations"：SSA、CFG、数据流图的理论基础。
- MLIR 论文：Lattner et al., "MLIR: Scaling Compiler Infrastructure for Domain Specific Computation," CGO 2021。MLIR 的设计思想和核心思想的学术表述。
- Triton 源码：`triton/include/triton/Dialect/Triton/IR/` 目录下的所有 `.td` 文件是 TTIR 定义的来源，阅读时以它们为准；`triton/lib/Dialect/Triton/` 是方言的实现。
