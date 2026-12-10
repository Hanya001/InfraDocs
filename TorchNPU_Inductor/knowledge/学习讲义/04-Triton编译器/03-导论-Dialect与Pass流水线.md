# 03 导论：Dialect 与 Pass 流水线

这一章讨论 Triton 编译器的两个组成部分。一是 Triton 方言（即 TTIR）的设计：它用哪些操作和类型来描述一个 kernel，为什么这样设计。二是 Pass 流水线：一个用 `@triton.jit` 装饰的 Python 函数，经过前端、优化、后端三个阶段，怎样变成目标硬件上的可执行代码，中途经过 TTIR、标准的 MLIR 方言和 LLVM IR。本章最后给出一个完整的例子，定义一个自定义的 Calculator 方言并为它写一个转换 Pass，用来说明在这套工具上怎样扩展新的方言和 Pass。

MLIR 的多层 IR 以及 Triton 后端的插件结构见 [02-导论-编译器架构与多后端适配](02-导论-编译器架构与多后端适配.md)，本章不再重复。

## 3.1 CUDA 编程与高层次框架之间的两难

大语言模型与生成式 AI 的兴起，把深度学习对计算能力的需求推到了很高的水平。GPU 是驱动这一变化的引擎，它的编程范式与优化技术成为制约模型规模扩展与推理效率的关键瓶颈。传统 CUDA 编程能够充分利用硬件的性能，但开发者要处理线程层次、内存管理与同步机制的繁琐细节，代码冗长而且难以维护。另一头，PyTorch、TensorFlow 这样的高层次框架给开发者提供了简洁的表达，但在底层 kernel 的生成上往往牺牲性能，GPU 的能力发挥不出来。

Triton 是 OpenAI 开源的 GPU 编程语言与编译器，用来化解易用性与高性能之间的这种矛盾。它以 MLIR 为基础，构建了 Triton 方言和多阶段的 Pass 流水线。开发者用接近 NumPy 的 Python 代码描述计算逻辑，就能得到接近手写 CUDA 的性能，代码量大幅精简，同时保留了硬件适配与优化扩展的空间。FlashAttention、xFormers 的内存高效注意力以及许多前沿 AI 算子都用 Triton 实现，PyTorch 生态、学术研究与工业部署中也广泛采用它。

Triton 编译器的做法是渐进式 lowering：从抽象层次最高的 Triton IR 起步，逐层下降到 GPU 特定代码，并在每个阶段施加针对性的优化。

## 3.2 Triton 方言的设计理念：块级并行抽象与底层控制

Triton 方言的设计要在 GPU 编程的易用性与高性能之间取得平衡：用高级抽象提高开发者的效率，用底层控制保障硬件性能，并为计算密集型 AI 算子提供高效的表达方式。

传统 CUDA 要求开发者手动编排线程索引与同步机制，写出来的 IR 表达冗长而复杂；高层次抽象简化了描述，却往往丢失优化机会，留下性能差距。Triton 方言以块级并行抽象为基础：`tt.program_id` 与 `tt.make_range` 等操作隐式地管理网格级的并行和块内偏移的生成，开发者只需要描述单个计算块的逻辑。这样，方言的表达更接近声明式的张量操作，既简化了语义描述，也提高了开发者的效率，后面的优化阶段还拿到了清晰、可分析的并行结构。

Triton 方言没有放弃底层控制，而是用显式的机制为性能调优留出空间。指针空间（pointer space）的建模明确区分内存层次（全局、共享、寄存器），可以在 IR 层面控制数据的驻留与流动。掩码与边界检查机制集成在 `tt.load` 与 `tt.store` 操作里，在保证访问安全的同时减少无效的计算。这些机制是在保持方言与硬件无关的前提下提供的，既给开发者留下运用领域知识做调优的手段，也为优化阶段的硬件特定变换（如布局注入与调度重排）奠定了基础。

## 3.3 Triton 方言的操作与类型

Triton 方言（TTIR）是 Triton 编译器的中间表示，它提供了一套丰富的操作来支持高性能 GPU 编程。下面从四个方面看它的内容：张量形状变换，矩阵乘、规约与扫描等计算操作，指针类型，以及指针运算与内存访问怎样配合。各个操作的 TableGen 定义见 [06-MLIR基础设施与TTIR](06-MLIR基础设施与TTIR.md)。

### 张量形状变换

Triton 方言的形状操作把张量的逻辑视图与物理存储分开。以 `reshape` 为代表，它允许在不改变底层数据的前提下重新解释张量的维度结构，这种视图变换不产生实际的数据重排开销。编译器可以根据 `allow_reorder` 等属性的提示，在保持语义的前提下自行决定是否调整内存布局，以优化访问模式。

`transpose` 操作处理维度的重排列。它能识别什么时候只需要调整内存访问的步幅（stride）等元数据就可以实现维度交换，而不必进行代价高的数据搬运。矩阵转置这类常用操作因此能最大限度地利用现有的数据布局，减少实际的内存带宽消耗。

### 矩阵乘、规约与扫描

`TT_DotOp` 是 Triton 方言中封装标准矩阵乘加运算的粗粒度原语。它把矩阵乘法与累加这两个步骤合成一个单一的高级操作。操作粒度大，编译器就可以把整个计算块当作一个原子单元来调度和优化。`TT_DotOp` 通过 `inputPrecision` 属性支持 TF32 等面向 Tensor Core 的精度控制，按硬件能力自动选择最优的实现路径。接口保持统一，编译器则通过它把计算高效地映射到硬件的大块矩阵计算指令。

规约操作 `ReduceOp` 把跨维度的聚合计算（如求和、求最大值）提升为编译器可以显式分析和优化的独立原语。它允许开发者自定义规约的具体组合算法，同时由编译器基于这一高层语义自动选择最优的并行执行策略（如树状规约），以此解决数据聚合带来的同步问题。

扫描操作 `ScanOp` 处理前缀和这类有数据依赖的计算模式。它把序列上的关联操作抽象为一个可定制的内核，使编译器能够理解其中数学上的并行潜力，把原本串行的累积计算转化为高效的分层或分块并行实现，在保持逻辑正确性的同时最大限度地利用硬件。

### 指针类型

Triton 方言定义了统一的通用指针类型 `TT_PtrType`，它可以指向标量或张量，并通过 `addressSpace` 参数显式区分内存区域。这为跨层次的内存访问提供了类型安全、并支持完整指针运算的基础抽象。

在通用指针的基础上，方言引入了两个变体，专门用来高效地表达间接访问、批量内存操作和复杂的数据结构：

| 写法 | 类型名 | 含义 | 特点与用途 |
|---|---|---|---|
| `ptr<tensor<...>>` | `TT_TensorPtr` | 指向张量的指针 | 把单个指针与一个完整数据块的形状绑定，内存操作按“块”而不是离散标量的粒度来寻址和传输。编译器据此识别并优化连续的、规整的块状访问，如合并加载 |
| `tensor<...xptr<>>` | `TT_PtrTensor` | 指针张量，即元素为指针的张量 | 构成一个指针数组，每个元素独立寻址，适合表达稀疏数据结构和间接的、不规则的访问模式 |

### 指针运算与内存访问

TTIR 构建了一套以类型为中心的内存访问抽象体系。在这一体系中，像 `ptr<tensor<128x128xf16>>` 这样的指针类型静态地定义了目标数据块的形状与布局，是所有内存访问操作的基础约束和上下文。高级内存操作的设计完全建立在这个类型系统之上：它们接收这种携带完整形状信息的指针作为操作数，操作自身的语义（如访问粒度、边界行为）也由指针所指的类型来定义。

协同工作的典型模式，是针对不同类型的指针使用相应的指针运算：

| | `TT_AddPtrOp` | `TT_AdvanceOp` |
|---|---|---|
| 用于 | 标量指针和指针张量（`TT_PtrLike`） | 指向张量的指针（`TT_TensorPtr`，即 `ptr<tensor<...>>`） |
| 输入 | 指针（`TT_PtrLike` 类型）和整数偏移量（`TT_IntLike` 类型） | `TT_TensorPtr` 类型的指针和一个变长的 32 位整数偏移量数组 |
| 偏移的写法 | 整数偏移量 | `advance %ptr, [offsets]`，表示多维偏移 |
| 输出 | 与原指针类型完全一致的新指针 | 与原指针类型一致的新指针 |

`TT_AddPtrOp` 还支持元素级操作和形状、编码的一致性检查。两种操作都标记为纯函数（Pure），并支持编译器的折叠优化。这样，从基础指针派生出的新指针完整保留了目标块的形状语义，可以直接传给后面的内存操作。

`TT_LoadOp` 这类内存操作可以实现形状感知、安全可控的高层块状访问。`TT_TensorPtr` 携带的形状信息（如 `ptr<tensor<128x128xf16>>` 中的 128x128 维度与 f16 数据类型），使 Load 操作在语义上就明确了待传输数据的整体布局，编译器可以据此预先规划寄存器分配与内存访问模式。

`TT_LoadOp` 还通过内嵌的多种属性，实现安全与性能上的精细控制：

| 属性 | 类型 | 作用 |
|---|---|---|
| `boundaryCheck` | `DenseI32ArrayAttr` | 按维度指定边界检查策略 |
| `padding` | `TT_PaddingOptionAttr` | 边界访问时的填充选项 |
| `cache` | `TT_CacheModifierAttr`，默认值为 NONE | 显式控制缓存行为 |

除了这些属性，`TT_LoadOp` 还支持掩码（`TT_BoolLike` 类型），进一步增强了访问的灵活性。这些机制用声明式的方式，把安全访问与性能调优的策略写进了操作的定义。编译器利用这些语义信息，能在保证访问正确的前提下对块状内存访问做深度优化，例如自动合并相邻的访问、调整访问顺序以提高缓存命中率、根据边界检查的结果生成更高效的代码路径。

## 3.4 Pass 流水线的三个阶段

Triton 的 Pass 流水线通常分为三个阶段，各阶段的目标与分工如下：

| 阶段 | 负责什么 | 侧重点 |
|---|---|---|
| 前端阶段 | 从 Python 源代码到初始 Triton IR（TTIR）的转换 | 语义保真与初步规范化；正确性与易调试性 |
| 优化阶段 | 在 Triton IR 层面用一系列有针对性的 Pass 提高 kernel 性能 | 性能 |
| 后端阶段 | 硬件特定的代码生成，把优化后的 IR 转换为可执行的机器码 | 硬件映射与最终优化 |

前端阶段负责从 Python 源代码到初始 Triton IR（TTIR）的转换。它的目标是准确记录用户 kernel 的计算语义与数据流抽象，同时做初步的规范化。前端 Pass 包括 Python AST 解析、类型推断、参数绑定以及初始的方言转换（从 `triton.language` 到 `tt.func` 与 `tt.ops`）。这一阶段的输出是高层的 TTIR，保留块级并行、指针空间和张量布局等抽象，避免过早引入硬件细节。这一阶段的分工重点是正确性与易调试性，确保生成的 IR 便于后面的优化。

优化阶段是 Triton 流水线的核心，目标是通过一系列有针对性的 Pass 把 kernel 的性能提到最高。这一阶段主要在 Triton IR 层面展开，从 TTIR 逐步 lowering。

后端阶段做硬件特定的代码生成，目标是把优化后的 IR 转换为可执行的机器码。这一阶段从优化阶段之后的 IR 出发，转换到 LLVM 方言的 ptx 汇编格式等。其中转换 Pass 负责主体语义的映射，寄存器分配与指令调度等 Pass 则在此之后做细粒度的资源管理与性能优化。

三个阶段的分工，把语义保持、效能优化和硬件适配这几类问题分开处理，这就是渐进式 lowering 的设计思路。

### 前端：从 Python 函数到 TTIR

前端 Pass 流水线承担的是连接高级抽象与 Triton IR 的工作，它的任务是把开发者用 Python 编写的高层 kernel 系统地转换为规范化、语义完整的 TTIR。这一阶段强调的是语义保真与初步规范化：在保留块级并行、数据流与计算意图的同时，完成类型推导、常量传播与高级抽象的显式化，并且刻意不在这一阶段引入与硬件相关的底层细节。前端流水线本身比较精简，但它生成的高层 TTIR 是后面优化 Pass 施加针对性变换（如内存提升、循环流水线化）的对象；前端同时支持快速的 JIT 编译，开发调试阶段的迭代因此比较高效。

前端的输入是经 `@triton.jit` 装饰的 Python 函数对象，输出是嵌在 MLIR Module 中的 `tt.func` 函数，函数体由 `tt.` 命名空间下的高级操作（如 `tt.dot`、`tt.load`）构成。这个过程在 kernel 首次被调用时触发，由 Triton 的内部编译器驱动。

工作流程从对 Python 函数对象的静态解析与中间表示构建开始，分三步。

第一步是构建 AST 树。编译器分析函数的字节码，识别出对 `triton.language`（`tl.`）模块的调用（如 `tl.load`、`tl.dot`）。这些调用在编译时实际上是 IR 构建器，它们共同定义了一棵 AST 树。

第二步是执行上下文关联。编译器把用户调用 kernel 时提供的 `grid`、`num_warps` 等执行配置，与上一步构建的计算图绑定。同时，函数的形式参数（如指向数据的指针、步长 `stride`）被赋予具体的类型和属性，为后面的优化提供上下文。

第三步是生成高层 TTIR。编译器生成初始的 MLIR Module，其中包含 `tt.func`。这时 IR 中的操作仍然保持高级抽象，但所有动态的 Python 语言特性已经被固化为静态的、可以分析的数据流图和控制流图。

下面是一个向量加法的 kernel：

```python
import triton
import triton.language as tl
@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)
```

它对应生成的初始 TTIR 片段如下：

```mlir
module {
  tt.func public @add_kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32} loc("/home/stx/workspace/test1.py":6:0), %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32} loc("/home/stx/workspace/test1.py":6:0), %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32} loc("/home/stx/workspace/test1.py":6:0), %arg3: i32 {tt.divisibility = 16 : i32} loc("/home/stx/workspace/test1.py":6:0)) attributes {noinline = false} {
    %c1024_i32 = arith.constant 1024 : i32 loc(#loc1)
    %0 = tt.get_program_id x : i32 loc(#loc2)
    %1 = arith.muli %0, %c1024_i32 : i32 loc(#loc3)
    %2 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32> loc(#loc4)
    %3 = tt.splat %1 : i32 -> tensor<1024xi32> loc(#loc5)
    %4 = arith.addi %3, %2 : tensor<1024xi32> loc(#loc5)
    %5 = tt.splat %arg3 : i32 -> tensor<1024xi32> loc(#loc6)
    %6 = arith.cmpi slt, %4, %5 : tensor<1024xi32> loc(#loc6)
    %7 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>> loc(#loc7)
    %8 = tt.addptr %7, %4 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32> loc(#loc7)
    %9 = tt.load %8, %6 : tensor<1024x!tt.ptr<f32>> loc(#loc8)
    %10 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>> loc(#loc9)
    %11 = tt.addptr %10, %4 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32> loc(#loc9)
    %12 = tt.load %11, %6 : tensor<1024x!tt.ptr<f32>> loc(#loc10)
    %13 = arith.addf %9, %12 : tensor<1024xf32> loc(#loc11)
    %14 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>> loc(#loc12)
    %15 = tt.addptr %14, %4 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32> loc(#loc12)
    tt.store %15, %13, %6 : tensor<1024x!tt.ptr<f32>> loc(#loc13)
    tt.return loc(#loc14)
  }
```

下面把片段和源码对照起来看。函数的四个参数各带有 `tt.divisibility = 16 : i32` 属性和记录源码位置的 `loc(...)`。函数体里的操作分成两类：`tt.` 开头的是 Triton 方言自己的操作（`tt.get_program_id`、`tt.make_range`、`tt.splat`、`tt.addptr`、`tt.load`、`tt.store`），`arith.` 开头的是 MLIR 标准的算术操作。`tt.load` 与 `tt.store` 的最后一个操作数 `%6` 是掩码，由 `arith.cmpi slt` 计算得到。

| 源码 | TTIR 中的操作 |
|---|---|
| `pid = tl.program_id(axis=0)` | `%0 = tt.get_program_id x : i32` |
| `block_start = pid * BLOCK_SIZE` | `%c1024_i32 = arith.constant 1024 : i32`，`%1 = arith.muli %0, %c1024_i32 : i32` |
| `offsets = block_start + tl.arange(0, BLOCK_SIZE)` | `%2 = tt.make_range`（从 0 到 1024），`%3 = tt.splat %1`（把标量 `%1` 变成 1024 个元素的张量），`%4 = arith.addi %3, %2` |
| `mask = offsets < n_elements` | `%5 = tt.splat %arg3`，`%6 = arith.cmpi slt %4, %5` |
| `x = tl.load(x_ptr + offsets, mask=mask)` | `%7 = tt.splat %arg0`，`%8 = tt.addptr %7, %4`，`%9 = tt.load %8, %6` |
| `y = tl.load(y_ptr + offsets, mask=mask)` | `%10 = tt.splat %arg1`，`%11 = tt.addptr %10, %4`，`%12 = tt.load %11, %6` |
| `output = x + y` | `%13 = arith.addf %9, %12 : tensor<1024xf32>` |
| `tl.store(output_ptr + offsets, output, mask=mask)` | `%14 = tt.splat %arg2`，`%15 = tt.addptr %14, %4`，`tt.store %15, %13, %6` |

### 优化：在 Triton IR 上做保持语义的变换

优化 Pass 流水线是整个流程里决定性能的部分，它的任务是在 Triton IR 层面实施一系列渐进式的、有针对性的变换。这一阶段的设计出发点是在一个保持语义的抽象层上做深度优化：从前端输出的、相对纯净的 TTIR 出发，逐步加入适用于通用计算模型的优化，例如提高数据局部性、让计算与内存访问重叠、挖掘指令级并行。

Triton 的优化 Pass 流水线围绕的是并行计算架构的通用抽象：数据局部性、并行执行单元之间的协作、分层存储系统。这样生成的 kernel 代码在 GPU 乃至其他支持并行计算的加速器上都有较好的性能可移植性。流水线的最终产出是一个经过充分优化、带有丰富并行与访存信息的 IR，它为后面各种硬件特定的后端提供了语义明确的共同起点，例如 GPU 后端的指令映射与 warp 调度，或 CPU 后端的向量化与缓存优化。

整个优化流水线由 PassManager 调度，支持复杂的 Pass 间依赖与多次迭代。这一阶段还与自动调优框架深度集成：调优器会驱动流水线，用不同的编译时常量（如分块大小、流水线阶段数）反复执行。调优器本身见 [17-Autotuning](17-Autotuning.md)。

下面用一个例子列出这一阶段执行的 Pass，并说明它们的作用。

```python
def _ttir_to_coreir(mod):
    # Get Triton-MLIR as string
    ttir_code = str(mod)
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, "tt.mlir")
        dst_path = os.path.join(tmpdir, "core.mlir")
        Path(src_path).write_text(ttir_code)
        triton_opt_path = _get_triton_opt_path()
        _dump_ir_if_needed([src_path])

        args = [triton_opt_path, src_path,
        "--triton-to-core-dialects",
        "--linalg-tiling",
        "--legalize-tensor-form-loops",
        "--one-shot-bufferize",
        "--convert-bufferization-to-memref",
        "--cse",
        "--canonicalize"]
        if os.getenv("TRITON_DEBUG", "0") == "1":
            args.append("--mlir-print-debuginfo")
        args += ["-o",
            dst_path]
        subprocess.check_call(args)
        _dump_ir_if_needed([dst_path])
    return Path(dst_path).read_text()
```

#### CoreIR 是什么

“CoreIR”不是 Triton 源码中一个正式命名的 IR，而是对编译流水线中某一阶段的称呼，指 TTIR 经过 `_ttir_to_coreir` 转换之后、还没有做硬件特化 lowering 之前的那个中间态 IR。从 `_ttir_to_coreir` 的代码可以看出，它做了一件事：把 Triton 自定义方言的操作（`tt.xxx`）全部替换成标准 MLIR 方言的操作，主要是 linalg（线性代数）、arith（算术）、scf（结构化控制流）、tensor 与 memref（内存抽象）。

```text
tt.dot, tt.reduce, tt.load, tt.addptr ...
          │
          │ --triton-to-core-dialects
          ▼
linalg.matmul, linalg.generic, scf.for, arith.addf, memref.load ...
```

这些标准方言（linalg、scf、arith、memref）是 MLIR 生态里的 “core dialects”，所以转换结果被称为 CoreIR。

#### `_ttir_to_coreir` 中的各个 Pass

`_ttir_to_coreir` 把 TTIR 写进临时文件 `tt.mlir`，调用 `triton-opt` 并传入下面这些 Pass，结果写到 `core.mlir`。环境变量 `TRITON_DEBUG` 的值为 `"1"` 时，再加上 `--mlir-print-debuginfo`。

`--triton-to-core-dialects` 是自定义的转换 Pass，负责把 Triton 方言操作（如 `tt.dot`、`tt.reduce`）重写为核心 MLIR 方言操作，主要映射到 linalg（线性代数）、arith（算术）、scf（结构化控制流）等方言。这一步起衔接作用：它在保留 TTIR 计算语义的同时，把程序带进通用的 MLIR 优化生态，后面的标准优化工具链都可以直接复用。

`--linalg-tiling` 对 Linalg 操作应用分块变换，把大张量的计算分解为小块上的循环嵌套。分块尺寸可以配置，通常由自动调优器驱动。分块直接提升了数据局部性，是核心的性能来源。比如在 GEMM 中，它可以把单个 `linalg.matmul` 拆分为外层的分块循环与内层小块上的乘法，直接对应 Triton 源码中的分块抽象。

`--legalize-tensor-form-loops` 负责合法化分块之后生成的、仍然包含张量操作的循环结构，确保它们符合 MLIR 张量方言的语义规范，为后面的缓冲化做准备。

`--one-shot-bufferize` 应用 MLIR 的“一次性缓冲化”策略，把张量操作整体转换为基于内存缓冲区（`memref`）的操作。它的全局分析能力能最大限度地实现原地更新并消除临时拷贝，这对降低 AI 算子（如 FlashAttention）的内存峰值使用非常重要。

`--convert-bufferization-to-memref` 把缓冲化的结果进一步标准化为纯粹的 `memref` 方言操作，确保内存视图明确，为最终 lowering 到 LLVM IR 或 GPU 后端做好准备。

`--cse`（公共子表达式消除）与 `--canonicalize`（规范化）是收尾的清理 Pass，负责消除冗余计算、折叠常量并简化 IR 形式，确保交给后端的代码简洁高效。

这个例子说明了 Triton 优化流水线的一个设计原则：它并不是固定不变的，而是一个由可重用、可配置的优化模块灵活组合而成的框架，因此能适应不同的硬件架构与计算模式。

#### `add_kernel` 从 TTIR 到 CoreIR

仍以 `add_kernel` 为例，输入的 TTIR 片段是：

```mlir
// TTIR: Triton 自定义语义
%2 = tt.make_range {end = 1024, start = 0} : tensor<1024xi32>
%9 = tt.load %8, %6 : tensor<1024x!tt.ptr<f32>>
%13 = arith.addf %9, %12 : tensor<1024xf32>
tt.store %15, %13, %6 : tensor<1024x!tt.ptr<f32>>
```

经过 `_ttir_to_coreir` 之后，得到类似这样的 CoreIR：

```mlir
// CoreIR: 纯标准 MLIR 方言，无 tt.* 操作
scf.for %i = %c0 to %c1024 step %c1 {
  %cond = arith.cmpi slt, %i, %arg3 : i32
  %ptr = memref.load %base[%i] : memref<1024x!llvm.ptr>
  %val = memref.load %ptr[] : memref<f32>       // was: tt.load
  %result = arith.addf %val, %other : f32
  // ...mask 变成了 scf.if 分支
  memref.store %result, %out_ptr[] : memref<f32> // was: tt.store
}
```

关键的变化有三处：

| TTIR | CoreIR |
|---|---|
| `tt.make_range` + `tt.splat` + `tt.addptr`（带掩码的指针运算） | 展开为显式的 `scf.for` 循环 |
| `tt.load` / `tt.store` | `memref.load` / `memref.store`，掩码变成 `scf.if` 分支 |
| `tt.get_program_id` | 留在 TTIR 到 TTGIR 那一层处理，或者变成循环归纳变量的边界 |

#### CoreIR 的作用

三种 IR 的差别如下：

| | TTIR | CoreIR | LLVM IR |
|---|---|---|---|
| 方言 | `tt.*` 自定义 | `linalg`、`scf`、`arith`、`memref` | `llvm.*` |
| 抽象层级 | 张量 + 块并行 | 循环 + 缓冲区 | 基本块 + 寄存器 |
| 可做的优化 | Triton 专属 | 复用 MLIR 标准 Pass | LLVM 后端 Pass |

CoreIR 存在的意义，是让 Triton 编译器能够使用 MLIR 生态的标准 Pass。`linalg-tiling`、`one-shot-bufferize`、`cse`、`canonicalize` 这些 Pass 是 MLIR 社区维护的通用优化，任何降到 CoreIR 这一级的编译器都能直接使用。如果 Triton 直接从 TTIR 跳到 LLVM IR，这些通用优化要么无法执行，要么需要 Triton 自己重复实现一套。

把整个过程连起来，从 TTIR 到 LLVM IR 的 lowering 链是这样的：

```text
TTIR (tt.*)
  │
  │ _ttir_to_coreir: --triton-to-core-dialects
  │                  将 tt.dot/tt.load/tt.reduce 等映射到 linalg/scf/arith/memref
  ▼
CoreIR (linalg.*, scf.*, arith.*, memref.*)
  │
  │ 通用优化: --linalg-tiling, --one-shot-bufferize, --cse, --canonicalize
  │
  ▼
CoreIR (已优化)
  │
  │ _coreir_to_llir: --convert-linalg-to-affine-loops → --lower-affine
  │                  → --convert-scf-to-cf → --convert-*-to-llvm
  ▼
LLVM IR (llvm.*)
```

概括起来，CoreIR 就是 TTIR 去掉 Triton 自定义语义之后、改用标准 MLIR 方言表示的中间形态。有了它，Triton 就能直接复用 MLIR 社区的优化基础设施。

### 后端：硬件适配与代码生成

后端 Pass 流水线是编译流程的最后一个阶段，负责把经过优化的 IR 转换为目标硬件的可执行代码。这一阶段做的是硬件映射与最终的优化。它的出发点是一个已经带有高层优化属性（如分块、流水线、特定内存布局）、但仍然相对硬件中立的 IR；经过一系列 lowering Pass，IR 逐步适配到特定的硬件架构，最终生成的代码能充分利用目标平台的专用计算单元，如 NVIDIA Tensor Core、AMD Matrix Core。

下面是一个针对 CPU 的例子，用来说明这一阶段具体可以做哪些事情。

```python
def _coreir_to_llir(mod, metadata):
    coreir_code = str(mod)
    with tempfile.TemporaryDirectory() as tmpdir:
        coreir_path = os.path.join(tmpdir, "core.mlir")
        llvmir_path = os.path.join(tmpdir, "ll.mlir")
        llir_path = os.path.join(tmpdir, "ll.ir")
        Path(coreir_path).write_text(coreir_code)
        mlir_opt_path = _get_llvm_bin_path("mlir-opt")
        args = [mlir_opt_path, coreir_path,
        "--convert-linalg-to-affine-loops",
        "--lower-affine",
        "--convert-linalg-to-loops",
        "--expand-strided-metadata",
        "--convert-scf-to-cf",
        "--convert-arith-to-llvm",
        "--convert-math-to-llvm",
        "--convert-complex-to-llvm",
        "--convert-vector-to-llvm",
        "--convert-index-to-llvm",
        "--memref-expand",
        "--finalize-memref-to-llvm",
        "--convert-func-to-llvm",
        "--convert-cf-to-llvm",
        "--lower-affine",
        "--convert-arith-to-llvm",
        "--canonicalize",
        "--reconcile-unrealized-casts"]
        ......
```

`_coreir_to_llir` 调用的是 `mlir-opt`，把 `core.mlir` 转换到 LLVM IR。从 linalg、affine、scf 一路降到 llvm 的一般过程，见 [02-导论-编译器架构与多后端适配](02-导论-编译器架构与多后端适配.md) 中 GEMV 的四层表示。这里的 Pass 按作用可以分为四组。

第一组是高层方言到低级循环的转换。

```text
"--convert-linalg-to-affine-loops",  # Linalg→Affine循环
"--lower-affine",                    # Affine→标准循环
"--convert-linalg-to-loops",         # 剩余Linalg→循环
```

这一组把声明式的线性代数操作转换为结构化控制流，是计算语义从代数描述到执行流程的转变。转换保留了前序优化的分块策略，为后面的硬件特定优化打下基础。

第二组是内存抽象的低级化转换。

```text
"--memref-expand",
"--finalize-memref-to-llvm",
```

这一组的核心目标是：在保持原有计算语义的前提下，把内存操作的描述逐步具体化为面向特定硬件架构的低级表示。抽象的内存空间、布局和访问模式被系统地翻译为 LLVM 能够理解和优化的显式内存操作序列，包括地址计算、指针操作和内存屏障等底层原语。

第三组是控制流和计算原语的统一化。

```text
"--convert-scf-to-cf",                # 结构化控制流→基础控制流
"--convert-arith-to-llvm",            # 算术运算→LLVM运算
"--convert-vector-to-llvm",           # 向量操作→LLVM向量指令
```

这一组把结构化控制流 lowering 为基础控制流，同时把算术与向量操作分别转换为 LLVM 方言的对应形式。所有控制流与计算原语都统一到 LLVM 框架之后，就得到了一份语义一致的中间表示，后面的指令生成可以跨硬件平台进行。

第四组是迭代清理与最终合法化。

```text
# 二次清理确保转换完整性
"--lower-affine",
"--convert-arith-to-llvm",
"--canonicalize",
"--reconcile-unrealized-casts"
```

转换过程可能产生新的中间表示，所以需要多次清理来确保 IR 的合法性。`--lower-affine` 和 `--convert-arith-to-llvm` 在参数列表里因此出现了两次。这说明 lowering 不是线性单向的过程，而是需要迭代协调的循环过程。

四组之外，参数列表里还有 `--expand-strided-metadata`，以及把 math、complex、index、func、cf 各方言转换到 LLVM 方言的 `--convert-math-to-llvm`、`--convert-complex-to-llvm`、`--convert-index-to-llvm`、`--convert-func-to-llvm`、`--convert-cf-to-llvm`。

获得 LLVM IR 之后，Triton 编译器后端可以调用 Clang 等编译器，把它进一步转换为目标硬件平台上的二进制代码。这里举的是 CPU 的路径；GPU 后端从 LLVM IR 到 PTX、CUBIN 的过程见 [15-后端代码发射](15-后端代码发射.md)。

## 3.5 自定义方言与转换 Pass：Calculator 方言

自定义方言与优化 Pass 是 Triton 框架实现可扩展性与硬件泛化能力的核心机制。做法分两步。首先通过自定义方言，为新的硬件特性或计算模式建立抽象模型，把它集成到 MLIR 的多层 IR 生态中。然后围绕这个方言设计针对性的优化 Pass，在编译流水线的合适时机，把高级抽象逐步转换并优化为具体的硬件指令与资源调度策略。

下面用一个简单的例子说明这两步：定义一个 Calculator 方言，实现标量的加、减、乘、除，然后写一个 Pass 把它转换成 MLIR 内置的 arith 方言。

### Calculator 方言的文件结构

方言部分的文件在 `calculator/Dialect/IR/` 下：

```text
calculator/Dialect/IR/
├── CMakeLists.txt
├── CalculatorDialect.h
├── CalculatorDialect.td
├── CalculatorOps.h
└── CalculatorOps.td
```

### 定义 Calculator 方言

创建方言的第一步是编写它的 TableGen（.td）定义文件。`CalculatorDialect.td` 为 Calculator 方言在 MLIR 系统中建立身份标识和基础框架。它定义了方言在 MLIR 系统中的唯一名称（`calc`）、C++ 命名空间以及描述性文字，是后面所有操作和类型定义的容器与入口。

```tablegen
#ifndef CALCULATOR_DIALECT
#define CALCULATOR_DIALECT

include "mlir/IR/DialectBase.td"

// Defines the calculator dialect
def CalculatorDialect : Dialect {
  let name = "calc";
  let cppNamespace = "::mlir::calculator";
  let summary = "Calculator dialect for basic arithmetic operations";
  let description = [{
    The Calculator dialect provides basic arithmetic operations
    as a simple example of how to define a custom MLIR dialect.
  }];
}

#endif
```

### 定义 Calculator 的四个操作

方言的功能体现在具体的操作上。接下来在 `CalculatorOps.td` 文件中定义 Calculator 方言的基础算术运算操作，把抽象的方言概念转化为 MLIR 编译器能够识别和处理的具体操作。下面是 `AddOp` 的定义；`SubOp`、`MulOp`、`DivOp` 的定义形式与它完全相同，只是名称和说明文字不同，分别对应 `"sub"`（integer subtraction operation）、`"mul"`（integer multiplication operation）和 `"div"`（integer division operation）。

```tablegen
def AddOp : CalculatorOp<"add", []> {
  let summary = "integer addition operation";
  let description = [{
    Performs integer addition on two operands.
  }];
  let arguments = (ins AnyType:$lhs, AnyType:$rhs);
  let results = (outs AnyType:$result);
}

// SubOp、MulOp、DivOp 的定义形式相同，
// 名称分别为 "sub"、"mul"、"div"
```

这些字段共同构成一个操作的接口：

| 字段 | 含义 |
|---|---|
| `summary` | 简短的功能摘要，通常用于自动生成的文档索引 |
| `description` | 详细的语义说明，包括操作行为和边界条件 |
| `arguments` | 用 `(ins ...)` 定义操作的输入：列出所有输入操作数及其类型和名称，构成操作类型签名的一部分 |
| `results` | 用 `(outs ...)` 定义操作的输出：以类似的方式给出输出的类型和名称 |

`summary` 与 `description` 合在一起构成操作的语言文档。在本例中，每个操作接收两个 `AnyType` 类型的输入 `$lhs` 和 `$rhs`，产生一个 `AnyType` 类型的结果 `$result`。这些字段完整描述了一个操作的接口，为后面的编译器验证、转换和代码生成提供结构化的信息。

### 用 TableGen 生成 C++ 代码

写完 .td 定义文件之后，需要通过 MLIR 的构建系统生成对应的 C++ 接口代码。这一过程由 TableGen 工具完成，它根据声明式的规范自动生成 C++ 类定义、方法声明及方言注册代码。通常在项目的 `CMakeLists.txt` 中配置，把 .td 文件转换为编译所需的 .inc 头文件与实现文件：

```cmake
set(LLVM_TARGET_DEFINITIONS CalculatorOps.td)
mlir_tablegen(CalculatorDialect.h.inc -gen-dialect-decls -dialect=calc)
mlir_tablegen(CalculatorDialect.cpp.inc -gen-dialect-defs -dialect=calc)
mlir_tablegen(CalculatorOps.h.inc -gen-op-decls)
mlir_tablegen(CalculatorOps.cpp.inc -gen-op-defs)
add_public_tablegen_target(CalculatorTableGen)
```

TableGen 把 `.td` 文件中的定义自动转换为 C++ 基础设施代码：每个操作对应的类声明与实现骨架，以及内嵌的类型验证、属性存储等标准化逻辑。开发者不必编写大量重复而且容易出错的样板代码，可以专注于这个方言独有的语义与优化逻辑。`.td` 文件生成 `.inc` 文件的机制见 [12-Operation-create与尾分配](../05-MLIR基础设施/12-Operation-create与尾分配.md)；生成的 Op 类在编译器中怎样被匹配和重写，见本节末尾的“Pass 运行时对 `calc.add` 的匹配与替换”。

### 转换 Pass 的文件结构

在完成 Calculator 方言的定义之后，下一步是构建它在 MLIR 编译流水线中的 Conversion Pass。这一步的目标是把自定义的、领域特定的 Calculator 操作，系统地 lowering 到 MLIR 内置的、更底层且已被广泛支持的 arith 标准方言。涉及的文件如下：

```text
├── include/                         //接口层
│   └── calculator/
│       └── Conversion/
│           └── CalculatorToArith/
│               ├── Passes.td
│               ├── Passes.h
│               ├── CalculatorToArith.h
│               └── CMakeLists.txt
└── lib/                             //实现层
    └── Conversion/
        └── CalculatorToArith/
            ├── CalculatorToArithPass.cpp
            ├── CalculatorToArith.cpp
            └── CMakeLists.txt
```

`include` 下的文件定义转换的公共接口层，`lib` 下的文件是转换的具体实现层。下面先看 `lib/` 下的实现，从 `CalculatorToArith.cpp` 入手。

### 转换模式：`CalculatorToArith.cpp`

```cpp
#define GEN_PASS_CLASSES
#include "calculator/Conversion/CalculatorToArith/Passes.h.inc"

using namespace mlir;
using namespace mlir::calculator;

namespace {

struct AddOpConversion : public OpConversionPattern<AddOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(AddOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<arith::AddIOp>(op, adaptor.getLhs(), adaptor.getRhs());
    return success();
  }
};
...
// 其他 Op 均要实现 matchAndRewrite
```

转换的核心机制是模式匹配与重写。每个转换模式（如 `AddOpConversion`）都继承 MLIR 的 `OpConversionPattern` 模板，并重写它的 `matchAndRewrite` 方法：捕获源方言中的特定操作，然后用 `ConversionPatternRewriter` 把它原位替换为目标方言中语义等价的操作。`SubOp`、`MulOp`、`DivOp` 也都要实现各自的 `matchAndRewrite`。

### Pass 类：`CalculatorToArithPass.cpp`

定义并实现各操作的匹配重写逻辑之后，还要把这些独立的转换模式封装并注册为一个标准的 MLIR Pass，才能把它们集成到编译流程中。`CalculatorToArithPass.cpp` 创建一个继承自自动生成的 Pass 基类的具体 Pass 类。在它的核心方法 `runOnOperation` 中，先设定转换的合法目标（允许出现的 arith 方言）与非法目标（需要被完全转换掉的 calculator 方言），以此划定重写的边界；然后调用 `populateCalculatorToArithConversionPatterns`，把前面定义的所有转换模式收集到统一的模式集中；最后由 `applyPartialConversion` 驱动，对整个模块执行渐进式的、部分的转换。

```cpp
namespace mlir {
namespace calculator {
#define GEN_PASS_DEF_CONVERTCALCULATORTOARITH
#include "calculator/Conversion/CalculatorToArith/Passes.h.inc"
} // namespace calculator
} // namespace mlir

namespace {
using namespace mlir;
using namespace mlir::calculator;

class ConvertCalculatorToArithPass : public calculator::impl::ConvertCalculatorToArithBase<ConvertCalculatorToArithPass> {
public:
  using calculator::impl::ConvertCalculatorToArithBase<ConvertCalculatorToArithPass>::ConvertCalculatorToArithBase;
  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ConversionTarget target(*context);
    RewritePatternSet patterns(context);
    // 定义转换目标
    target.addLegalDialect<mlir::arith::ArithDialect,
                           mlir::func::FuncDialect>();
    target.addIllegalDialect<mlir::calculator::CalculatorDialect>();
    // 添加转换模式
    populateCalculatorToArithConversionPatterns(patterns);
    // 执行转换
    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns)))) {
      signalPassFailure();
    }
  }
};
} // namespace
```

### Pass 的声明：`Passes.td` 与 `CalculatorToArith.h`

转换 Pass 实现之后，需要为它建立接口层，使它能被 MLIR 的 Pass 管理器统一识别、调度和调用。接口层同样可以用声明式的 TableGen 语法定义。`Passes.td` 用 `Pass` 类模板声明一个 Pass，并指定四项内容：

```tablegen
#ifndef CALCULATOR_TO_ARITH_PASSES
#define CALCULATOR_TO_ARITH_PASSES

include "mlir/Pass/PassBase.td"

def ConvertCalculatorToArith : Pass<"convert-calculator-to-arith", "mlir::ModuleOp"> {
  let summary = "Convert Calculator dialect to Arith dialect";
  let description = "This pass converts operations from the Calculator dialect to the Arith dialect.";
  let constructor = "mlir::calculator::createConvertCalculatorToArithPass()";
  let dependentDialects = ["mlir::arith::ArithDialect"];
}

#endif
```

| 四项内容 | 在本例中 |
|---|---|
| 在命令行中的调用标识符 | `Pass` 的第一个模板参数 `"convert-calculator-to-arith"` |
| 所操作的顶层 IR 对象类型 | `Pass` 的第二个模板参数 `"mlir::ModuleOp"` |
| 可读的描述信息 | `summary` 与 `description` |
| 工厂函数指针 | `constructor`，即 `mlir::calculator::createConvertCalculatorToArithPass()` |

最后，`CalculatorToArith.h` 头文件建立公共接口声明。它通过预定义宏 `GEN_PASS_DECL` 触发对 TableGen 生成的 Pass 声明代码（`Passes.h.inc`）的包含，从而自动得到 `ConvertCalculatorToArithPass` 类的正式声明。在此基础上显式声明两个函数。`populateCalculatorToArithConversionPatterns` 把转换模式的注册接口向外部暴露，其他转换流程可以复用这些模式。`createConvertCalculatorToArithPass` 提供标准的 Pass 构建入口，返回一个包装好的 `std::unique_ptr<mlir::Pass>` 对象。

```cpp
namespace mlir {
namespace calculator {

#define GEN_PASS_DECL
#include "calculator/Conversion/CalculatorToArith/Passes.h.inc"

void populateCalculatorToArithConversionPatterns(RewritePatternSet &patterns);

std::unique_ptr<mlir::Pass> createConvertCalculatorToArithPass();

} // namespace calculator
} // namespace mlir
```

到这里，一个完整的、可以被 MLIR Pass 管理器调度和执行的方言转换 Pass 就构建完成了。

### Pass 运行时对 `calc.add` 的匹配与替换

用一个只有一条 `calc.add` 的函数，可以看清这个 Pass 从输入到输出的完整过程。Operation 各部件的含义见 [07-Operation](../05-MLIR基础设施/07-Operation.md)，`matchAndRewrite` 的完整过程见 [14-matchAndRewrite](../05-MLIR基础设施/14-matchAndRewrite.md)。

过程分为四步。

**第一步是起点，即输入的 IR。**

```mlir
func.func @main(%a: i32, %b: i32) -> i32 {
  %0 = "calc.add"(%a, %b) : (i32, i32) -> i32
  return %0 : i32
}
```

这段 IR 在内存中是一棵 Operation 树：

```text
ModuleOp
 └── FuncOp (@main)
      └── Block
           ├── %a: i32  (BlockArgument)
           ├── %b: i32  (BlockArgument)
           ├── AddOp  (%0 = calc.add %a, %b)   ← 这就是 AddOp 实例
           └── func::ReturnOp
```

`AddOp` 实例是 `mlir::Operation` 的子类，存有三类信息：2 个 operands，即指向 `%a` 和 `%b` 的 `Value` 句柄；1 个 result，即类型为 i32 的 `%0`；以及 operation name 字段，即字符串 `"calc.add"`。

**第二步是 Pass 启动，框架遍历 IR。** 运行 `triton-opt --convert-calculator-to-arith input.mlir` 时，MLIR 的 Pass 框架做下面这些事：

```text
PassManager::run(ModuleOp)
  │
  └── ConvertCalculatorToArithPass::runOnOperation()
        │
        ├── ConversionTarget::addLegalDialect<arith::ArithDialect>()
        │     "转换完成后，arith.addi 是合法的"
        │
        ├── ConversionTarget::addIllegalDialect<CalculatorDialect>()
        │     "转换完成后，calc.* 必须全部消失"
        │
        ├── RewritePatternSet::add<AddOpConversion, SubOpConversion, ...>()
        │     注册四个转换规则
        │
        └── applyPartialConversion(module, target, patterns)
              │
              └── 遍历 module 中的每一个 Operation：
                    │
                    │ 当遍历到 AddOp 时：
                    ▼
```

图中的第三项是把四个转换模式注册到模式集，对应前面 `CalculatorToArithPass.cpp` 里的 `populateCalculatorToArithConversionPatterns(patterns)`。

**第三步是模式匹配，即判断“这个 Op 我认识”。** 框架对每个 Operation 依次询问所有注册的 Pattern：

```cpp
// applyPartialConversion 内部逻辑（简化）：
for (Operation &op : module.getOps()) {
    for (auto &pattern : patterns) {
        // 尝试将 op 匹配到 pattern 的模板参数 <AddOp>
        if (auto addOp = dyn_cast<AddOp>(op)) {
            // ↑ dyn_cast<AddOp> 检查 operation name == "calc.add"
            // 匹配成功！得到类型安全的 AddOp 句柄
            LogicalResult result = pattern->matchAndRewrite(addOp, rewriter);
            if (succeeded(result)) break;  // 已替换，处理下一个 op
        }
    }
}
```

这里的 `dyn_cast<AddOp>` 不依赖 RTTI，而是检查 Operation 内部存储的 `operation name` 字符串和方言注册表。这是 MLIR 自己的类型分发机制，由 TableGen 自动生成的注册代码支撑。

**第四步是 `matchAndRewrite`，替换在这里发生。** 匹配到 `AddOp` 之后，调用 `AddOpConversion::matchAndRewrite`：

```cpp
LogicalResult AddOpConversion::matchAndRewrite(
    AddOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {

    // 1. 通过自动生成的 getter 取出 operands（不需要知道 index）
    Value lhs = adaptor.getLhs();   // → %a
    Value rhs = adaptor.getRhs();   // → %b

    // 2. 创建目标方言的等价操作，替换原 op
    rewriter.replaceOpWithNewOp<arith::AddIOp>(
        op,      // 要被替换的 calc.add
        lhs,     // 操作数原样传递
        rhs
    );

    return success();
}
```

`replaceOpWithNewOp<arith::AddIOp>(op, lhs, rhs)` 做三件事：

1. 创建 `arith::AddIOp`。它同样是由 .td 生成的类，它的 `build()` 自动推导出 result 类型为 `lhs.getType()`，即 i32。
2. 替换所有使用 `%0`（原 `calc.add` 的 result）的地方，让它们全部指向新的 `arith.addi` 的 result。这里 `return %0` 的 operands 自动更新。
3. 删除旧的 `AddOp`。

最后到达终点，输出的 IR 是：

```mlir
func.func @main(%a: i32, %b: i32) -> i32 {
  %0 = arith.addi %a, %b : i32
  return %0 : i32
}
```

内存中的树变化如下：

```text
Before:                     After:
AddOp (%0 = calc.add)       AddIOp (%0 = arith.addi)
  operand[0] → %a             operand[0] → %a
  operand[1] → %b             operand[1] → %b
  result[0] → %0              result[0] → %0
                              ↑ ReturnOp 的 operands 自动重新指向
```

把整条链路画在一起：

```text
input.mlir                    addOp::matchAndRewrite           output.mlir
──────────────────────────────────────────────────────────────────────────
"calc.add"(%a,%b)  ──匹配──▶  AddOpConversion  ──重写──▶  arith.addi %a,%b
      │                            │                              │
      │  operation name            │  adaptor.getLhs() → %a       │  operation name
      │  == "calc.add"             │  adaptor.getRhs() → %b       │  == "arith.addi"
      │                            │                              │
      │  自动生成的访问器           │  手写的重写逻辑               │  自动生成的 build()
      │  getLhs()/getRhs()        │  replaceOpWithNewOp()        │  自动推导 result type
      └───────────────────────────┴──────────────────────────────┘
                .td 生成                                  .td 生成
```

这张图的要点是：开头和结尾的 Op 都是 .td 生成的代码，中间手写的 `matchAndRewrite` 只有 3 行。MLIR 的工程效率就体现在这里：定义 IR 时由 TableGen 生成样板代码，写 Pass 时只需要写“匹配什么、替换成什么”的核心逻辑。

### 四个操作的转换效果

再看四个操作连用的例子。输入是一个使用 Calculator 方言的函数：

```mlir
func.func @main(%arg0: i32, %arg1: i32) -> i32 {
  %0 = "calc.add"(%arg0, %arg1) : (i32, i32) -> i32
  %1 = "calc.sub"(%0, %arg0) : (i32, i32) -> i32
  %2 = "calc.mul"(%1, %arg1) : (i32, i32) -> i32
  %3 = "calc.div"(%2, %arg1) : (i32, i32) -> i32
  return %3 : i32
}
```

通过调用标准工具链（如 `triton-opt`）并传入定义好的 `--convert-calculator-to-arith` 转换 Pass，编译器会自动把模块中所有的 Calculator 方言操作转换为等价的 Arith 方言表示：

```mlir
module {
  func.func @main(%arg0: i32, %arg1: i32) -> i32 {
    %0 = arith.addi %arg0, %arg1 : i32
    %1 = arith.subi %0, %arg0 : i32
    %2 = arith.muli %1, %arg1 : i32
    %3 = arith.divsi %2, %arg1 : i32
    return %3 : i32
  }
}
```

也就是 `calc.add` 换成 `arith.addi`，`calc.sub` 换成 `arith.subi`，`calc.mul` 换成 `arith.muli`，`calc.div` 换成 `arith.divsi`。得到 Arith 这一广泛支持的标准中间表示之后，就接入了 MLIR 的优化生态，可以应用一系列通用的优化 Pass（如常量折叠、代数简化、死代码消除等），为后面向更低层硬件指令的 lowering 和性能优化打下基础。

## 3.6 小结

这一章可以记三个结论。第一，Triton 方言用块级并行的抽象（`tt.program_id`、`tt.make_range`）替开发者管理网格级并行和块内偏移，同时用指针空间，以及 `tt.load` 与 `tt.store` 上的掩码和边界检查，保留了底层控制的手段。第二，Pass 流水线分前端、优化、后端三个阶段：前端把 `@triton.jit` 函数变成 TTIR；在前面所举的例子中，优化阶段先把 TTIR 转成由 linalg、scf、arith、memref 这些标准方言表示的 CoreIR，借此复用 MLIR 社区的分块、缓冲化等通用 Pass；后端阶段再把 IR 一路 lowering 到 LLVM IR，交给 Clang 等编译器生成二进制代码。第三，自定义方言和 Pass 的扩展路径是：用 TableGen 定义方言和操作，为每个操作写一个继承 `OpConversionPattern` 的转换模式，再把它们封装成 Pass 并用 TableGen 声明；需要手写的只有“匹配什么、替换成什么”这一部分。

---

本章根据《Triton Compiler Core：Dialect 与 Pass Pipeline》（2026 年 2 月 2 日）及其附录改写，[原文链接](https://www.terapines.com/articles/2026/02/02/Triton-Compiler-Core%EF%BC%9ADialect-%E4%B8%8E-Pass-Pipeline/)。原文版权归原作者及兆松科技（武汉）有限公司所有，仅供学习研究使用。
