# 07 TTGIR 设计

TTGIR（TritonGPU IR）是 Triton 编译器的第二级 IR。它的输入是 TTIR：一张不含 GPU 并行信息的数据流图，只有 load、store、dot、reduce 这些算子的语义，说明的是“计算什么”。TTGIR 把 GPU 特有的数据分布信息从数据流图里分离出来，放到张量类型上：每个张量类型附加一个 layout（数据分布的编码，encoding），说明张量的元素怎样分布在 GPU 的计算层次和存储层次上，也就是“怎样并行地计算”；内存空间的信息也在这一级进入类型。分布信息在 IR 里显式存在，编译器才能在这一层做布局优化和代码生成。与硬件相关的优化都在 TTGIR 上进行，做完之后再 lowering 到 LLVM IR。

这一章讲 TTGIR 的静态结构：TTIR 与 TTGIR 怎样分工，layout 的概念和它的类型层次，各类分布式编码和共享内存编码怎样表示数据在 GPU 上的分布，`ConvertLayoutOp` 怎样实现、要满足什么条件，以及 `MemDesc` 类型怎样把内存空间放进类型系统。layout 怎样选择和分配见 [09-TTIR到TTGIR的lowering](09-TTIR到TTGIR的lowering.md)。

## TTIR 与 TTGIR 的分工

### 多层 IR

*Engineering a Compiler* 第 4 章指出，中间表示（intermediate representation，IR）的设计不是只有一种做法：真实的编译器通常使用多层 IR，每一层针对不同的优化目标和使用场景做专门化。

- 高层 IR（HIR）接近源语言，保留程序结构和类型信息，适合做语义分析和高级优化。
- 中层 IR（MIR）在目标独立性和优化能力之间取得平衡，通常采用 SSA（static single assignment，静态单赋值）形式。
- 低层 IR（LIR）接近目标机器，暴露寄存器、地址空间、指令选择这些硬件细节。

每种优化都有自己偏好的 IR 形式。循环变换需要清晰的循环嵌套结构，高层 IR 更适合；寄存器分配需要精确的指令级数据流，低层 IR 更适合。如果只有一层 IR，它要么太抽象，难以生成高效的代码，要么太具体，难以发现高层的优化机会。

### Triton 的两级 IR

Triton 的两级 IR 把“语义”和“并行化”分给两层，这是关注点分离（separation of concerns）在 IR 设计上的一种做法：

```text
Triton DSL (Python)
      |
      v
TTIR (Triton IR)          ← 硬件无关的数据流层 (dataflow IR)
      |                      - 表示“计算什么” (what to compute)
      |                      - 算子语义：load, store, dot, reduce...
      |                      - 没有 GPU 并行信息
      |                      - 可理解为“单线程的数学表达”
      |
TTIR → TTGIR lowering       ← 方言转换阶段
      |
      v
TTGIR (TritonGPU IR)        ← 硬件感知的并行化 IR (hardware-aware IR)
                              - 表示“数据如何分布计算” (how to compute)
                              - Layout 属性描述数据分布
                              - Memory Space 描述存储层次
                              - 可理解为“多线程的并行执行计划”
```

两级的差别归纳在下表中。

| 维度 | TTIR | TTGIR |
|------|------|-------|
| 抽象层次 | 硬件无关 | 硬件感知 |
| 关注内容 | 数据流（计算什么） | 数据分布（如何并行计算） |
| 操作对象 | 标量 + 张量（无分布信息） | 分布式张量（有 layout） |
| 相当于 | LLVM IR 的“运算层” | LLVM IR 的“寻址层” |
| 典型操作 | `tt.load`、`tt.dot`、`tt.reduce` | `ttg.local_load`、`ttg.local_store`、`ttg.convert_layout` |

TTIR 层的优化与硬件无关，例如公共子表达式消除和算子融合；TTGIR 层的优化与硬件相关，例如内存合并、layout 传播、shared memory 分配。从 TTIR 到 TTGIR 的 lowering（也就是方言，dialect，之间的转换）是编译器为程序赋予并行性的一步，这一步怎样完成见第 09 章。

不做成一级的理由是：所有硬件信息都要在同一个 IR 里表达，结果同样是要么太抽象、丢失优化机会，要么太具体、难以做高层分析。不做成三级的理由是：多出的一级会带来额外的转换开销和设计复杂度。两级设计让一层负责保持语义（TTIR），另一层负责并行化（TTGIR）。

### layout 作为张量类型的属性

在 CUDA C++ 这类传统 GPU 编程方式里，数据分布是隐式的：程序员手工计算 `threadIdx.x * BLOCK_SIZE + i`，决定每个线程访问哪个数据元素。编译器看不到这个映射，也就不能对它做优化。

Triton 把这个映射提升为 IR 的属性（layout encoding）。这样做带来三方面的能力：

- **优化 pass 可以直接查询 layout。** 例如 Coalescing pass 检查 blocked layout 的 `order` 参数，就能判断内存访问是否连续。
- **编译器可以自动选择 layout。** layout 传播算法根据下游操作的需求，为中间结果选择编码，见第 09 章。
- **硬件可以移植。** 不同硬件的矩阵乘法单元（NVIDIA Tensor Cores、AMD MFMA、Ascend Cube）只需要定义各自的 `MmaEncoding` 子类，上层的算法逻辑不用改动。

### Tile-First 编程模型与 Thread-First 的对比

Triton 以 tile（块）为基本编程单元，称为 Tile-First；CUDA 以线程为基本编程单元，称为 Thread-First。两者的差别如下表。

| 维度 | CUDA Thread-First | Triton Tile-First |
|------|-------------------|-------------------|
| 编程单元 | 单个线程 | tile（由多个线程、多个 warp 共同计算） |
| 数据分布 | 程序员手动计算索引 | 由 layout 编码自动决定 |
| 优化方式 | 手动调优 block size、shared memory | 编译器根据 layout 自动优化 |
| 可移植性 | 绑定特定 GPU 架构 | layout 抽象隔离硬件差异 |

TTGIR 的 layout 系统是 Tile-First 模型在编译器里的实现。`tt.dot` 在 TTIR 中只是一个数学操作（A × B = C）；到了 TTGIR，它带上 MMA（matrix multiply-accumulate，矩阵乘加）layout，明确 tile 在 Tensor Core 上怎样并行分布。

## TTGIR 的三个核心机制

TTGIR 用三个机制实现上面这些设计目标。

1. **Layout encoding 属性。** 每个 `tensor` 类型携带一个 encoding 属性（例如 `#ttg.blocked<{...}>`），描述该张量的元素怎样分布在线程和内存中。layout 是张量类型的一级属性。
2. **`MemDesc` 类型（内存描述符，memory descriptor）。** `!ttg.memdesc<shape x type, encoding, memory_space>` 把共享内存和全局内存中的缓冲区与分布式张量（distributed tensor，分布在各线程寄存器里的张量）区分开。MemDesc 包含基地址指针和内存布局描述符，但不直接包含数据。
3. **`ConvertLayoutOp`。** 显式操作 `ttg.convert_layout` 在不同 layout 之间转换数据分布，它触发数据在寄存器、共享内存、线程之间的物理重排。

## GPU 的存储层次、计算层次和 layout 的定义

### 存储层次

GPU 的存储层次是理解 TTGIR 设计的背景，在这里讲一次，本篇后面的章节直接引用。*Programming Massively Parallel Processors*（第 4-6 章）把 GPU 的存储分成下面几层：

```text
                                        延迟(cycles)
    ┌─────────────────────┐
    │   Register File     │  ~1 cycle    每个线程私有的最快存储
    │   (per-thread)      │              通常 255 个 32-bit 寄存器/线程
    ├─────────────────────┤
    │   Shared Memory     │  ~20-30 cycles  CTA 内所有线程共享
    │   (per-CTA)         │                 又名 L1/Shared Memory (可配置)
    ├─────────────────────┤
    │   L2 Cache          │  ~200 cycles    片上级缓存，全局共享
    ├─────────────────────┤
    │   Global Memory     │  ~400-600 cycles  设备级 HBM/DRAM
    │   (HBM)             │                   容量最大，速度最慢
    └─────────────────────┘
```

TTGIR 把其中三个层次（寄存器、共享内存、全局内存）显式编码进类型系统：

| GPU 内存层次 | TTGIR 中的表示 | 对应的 Layout/Type |
|-------------|---------------|-------------------|
| Register File | 分布式张量（distributed tensor） | `tensor<NxMxf32, #ttg.blocked>` |
| Shared Memory | 内存描述符（MemDesc） | `!ttg.memdesc<NxMxf32, #ttg.swizzled_shared, shared>` |
| Global Memory | 指针张量（pointer tensor） | `!tt.ptr<tensor<NxMxf32>>`（来自 TTIR） |

寄存器和共享内存这两类存储由 TTGIR 引入的类型表示：寄存器里是带 layout 的分布式张量，共享内存里是 `MemDesc` 类型的描述符。全局内存沿用 TTIR 的指针张量。

### 计算层次

GPU 的计算层次是分级的：

```text
一个 Kernel Launch 包含:
  └── 多个 CGA (Cooperative Grid Array，即 Grid)
        └── 每个 CGA 包含多个 CTA (Cooperative Thread Array，即 Thread Block)
              └── 每个 CTA 包含多个 Warp (32 threads/warp on NVIDIA)
                    └── 每个 Warp 内包含多个 Thread
```

### layout 的数学定义

把一个 $d$ 维张量 $T$（形状 $[s_0, s_1, ..., s_{d-1}]$）的元素映射到 GPU 的计算单元上，就是 layout 要描述的内容。`TritonGPUAttrBase.td` 给出的定义是：

> Layout 是一个函数 $\mathcal{L}$，将多维张量索引 $i \in \mathbb{Z}^d$ 映射到一个线程 ID 集合 $\mathcal{T}$，表示允许访问 $T[i]$ 的 CUDA 线程。

形式化地写出来是

$$\mathcal{L}: \mathbb{Z}^d \to 2^{\mathcal{T}}$$

其中 $\mathcal{T}$ 是所有线程的集合，$\mathcal{L}(i)$ 返回可以访问元素 $T[i]$ 的线程 ID 列表。

这个映射要处理两种情况：

1. **张量维度大于 layout 维度**：同一维度上的多个元素被分配给不同的线程，称为 wrap around（绕回）。例如一个长度为 128 的向量分布在 32 个线程上，每个线程持有 4 个元素。
2. **张量维度小于 layout 维度**：同一个元素被多个线程复制持有，称为 broadcast（广播）。这样每个参与计算的线程都有该值的本地副本。

经过这样的定义，GPU 编程中原本隐含在线程 ID 计算里的“线程 ID → 数据索引”映射，成了 IR 中一条显式的属性，优化 pass 可以查询和变换它。

## TTGIR 用到的 MLIR 机制

TTGIR 是一个独立的 MLIR 方言，方言名是 `ttg`。MLIR 的方言机制允许在同一个 IR 框架内定义多个方言，每个方言有自己独立的操作（operation）、类型（type）和属性（attribute）；不同的方言可以共存于同一个 module 中，通过 Dialect Conversion 框架进行转换。TTGIR 的设计用到了下面三点：

- **类型上的属性**：layout 信息作为类型上的属性存在，例如 `#ttg.blocked<{...}>`。
- **Dialect Conversion**：TTIR 到 TTGIR 的 lowering 使用 MLIR 的 Pattern Rewrite 系统。
- **验证器（verifier）**：每个 TTGIR 操作都带有 `VerifyTensorLayoutsTrait` 和 `VerifyMemDescLayoutsTrait`，在编译时验证 layout 的正确性。

MLIR 的这些基本概念在 [06-MLIR基础设施与TTIR](06-MLIR基础设施与TTIR.md) 和 [附录B-MLIR速查](附录B-MLIR速查.md) 里讲。

### 为什么不用 MLIR 的 `gpu` 方言和 `memref`

TTGIR 没有直接使用 MLIR 标准的 `gpu` 方言和 `memref` 类型，原因有两个。

- `gpu.launch` 与 TTGIR 的隐式并行模型不一致。MLIR 的 `gpu` 方言显式管理 kernel launch、block ID 和 thread ID，适合表示 thread-first 的程序。TTGIR 把并行性编码到 layout 属性里，操作本身不引用 thread ID，并行性完全由 layout 推导。
- `memref` 与 `MemDesc` 的用途不同。MLIR 的 `memref` 是通用的内存抽象，包含 strides、offset 和 memory space。TTGIR 的 `MemDesc` 专门为 GPU 共享内存设计：strides 由 layout 编码隐式确定，而不是显式存储，并且支持 swizzling（交织）等 GPU 特有的内存布局。

## Layout 编码的类层次

Layout 分成两大类：分布式编码和共享内存编码。下图给出全部接口和具体的编码类，实线箭头是接口之间的继承，虚线箭头表示具体的编码类实现了哪个接口。

```mermaid
classDiagram
    class LayoutEncodingTrait
    class DistributedEncodingTrait
    class SharedEncodingTrait
    class MmaEncodingTrait
    class LinearEncodingTrait
    class BlockedEncodingAttr
    class SliceEncodingAttr
    class DotOperandEncodingAttr
    class LinearEncodingAttr
    class GenericLinearEncodingAttr
    class NvidiaMmaEncodingAttr
    class AMDMfmaEncodingAttr
    class AMDWmmaEncodingAttr
    class SwizzledSharedEncodingAttr
    class PaddedSharedEncodingAttr
    class PartitionedSharedEncodingAttr
    class SharedLinearEncodingAttr
    class NVMMASharedEncodingAttr
    class AMDRotatingSharedEncodingAttr

    LayoutEncodingTrait <|-- DistributedEncodingTrait
    LayoutEncodingTrait <|-- SharedEncodingTrait
    DistributedEncodingTrait <|-- MmaEncodingTrait
    DistributedEncodingTrait <|-- LinearEncodingTrait

    DistributedEncodingTrait <|.. BlockedEncodingAttr
    DistributedEncodingTrait <|.. SliceEncodingAttr
    DistributedEncodingTrait <|.. DotOperandEncodingAttr
    DistributedEncodingTrait <|.. LinearEncodingAttr
    DistributedEncodingTrait <|.. GenericLinearEncodingAttr
    DistributedEncodingTrait <|.. NvidiaMmaEncodingAttr
    DistributedEncodingTrait <|.. AMDMfmaEncodingAttr
    DistributedEncodingTrait <|.. AMDWmmaEncodingAttr

    MmaEncodingTrait <|.. NvidiaMmaEncodingAttr
    MmaEncodingTrait <|.. AMDMfmaEncodingAttr
    MmaEncodingTrait <|.. AMDWmmaEncodingAttr

    LinearEncodingTrait <|.. LinearEncodingAttr
    LinearEncodingTrait <|.. GenericLinearEncodingAttr

    SharedEncodingTrait <|.. SwizzledSharedEncodingAttr
    SharedEncodingTrait <|.. PaddedSharedEncodingAttr
    SharedEncodingTrait <|.. PartitionedSharedEncodingAttr
    SharedEncodingTrait <|.. SharedLinearEncodingAttr
    SharedEncodingTrait <|.. AMDRotatingSharedEncodingAttr

    LayoutEncodingTrait <|.. NVMMASharedEncodingAttr
```

`LayoutEncodingTrait` 是所有 layout 共有的基类接口。它下面分出两个分支。`DistributedEncodingTrait` 是分布式编码，数据分布在 register、lane、warp、block 四级上，描述的是寄存器中的张量。`SharedEncodingTrait` 是共享内存编码，数据按 offset → dim0..dimN 的映射放进共享内存，描述的是共享内存中的张量描述符。两个分支都实现了 `LayoutEncodingTrait`，但各自的语义和参数完全不同。分布式编码这一支还派生出两个子接口：`MmaEncodingTrait` 标记分块矩阵乘法的输出布局，`LinearEncodingTrait` 表示用 `LinearLayout` 描述的编码。这些继承关系定义在 `TritonGPUAttrInterfaces.td` 中。

五个接口提供的方法如下表。

| 接口 | 含义 | 方法 |
|------|------|------|
| `LayoutEncodingTrait` | 所有 layout 共有的基类接口 | `getCGALayout()` 返回 `CGAEncodingAttr`；`getRank()` 返回 `unsigned` |
| `DistributedEncodingTrait` | 数据分布在 register → lane → warp → block | `getRepOrder()` 返回 `SmallVector<unsigned>`；`toLinearLayout(shape)` 返回 `LinearLayout`；`getTotalElemsPerThread(shape)` 返回 `unsigned` |
| `SharedEncodingTrait` | 数据按 offset → dim0..dimN 映射到共享内存 | `getAlignment()` 返回 `int32_t` |
| `MmaEncodingTrait` | 分块矩阵乘法的输出布局 | `getRepOrderForOperand(opIdx)` 返回 `SmallVector<unsigned>` |
| `LinearEncodingTrait` | 以 `LinearLayout` 表示的编码 | `getLinearLayout()` 返回 `LinearLayout`；`basesPerDim(name, skipBroadcast)`、`orderPerDim(name, defaultOrder)`、`getContigPerThread()` 都返回 `SmallVector<unsigned>` |

具体的编码类和它们的参数如下表。多个编码共有的参数 `CGALayout` 类型是 `CGAEncodingAttr`，这个类只有一个字段 `linearLayout`，类型是 `LinearLayout`。

| 编码类 | 实现的接口 | 参数 |
|--------|-----------|------|
| `BlockedEncodingAttr` | 分布式 | `sizePerThread`、`threadsPerWarp`、`warpsPerCTA`、`order`、`CGALayout` |
| `SliceEncodingAttr` | 分布式 | `dim`、`parent`（一个 distributed encoding） |
| `DotOperandEncodingAttr` | 分布式 | `opIdx`、`parent`（一个 MMA encoding）、`kWidth` |
| `LinearEncodingAttr` | 分布式、linear | `linearLayout` |
| `GenericLinearEncodingAttr` | 分布式、linear | `linearLayout` |
| `NvidiaMmaEncodingAttr` | 分布式、MMA | `versionMajor`、`versionMinor`、`warpsPerCTA`、`CGALayout`、`instrShape` |
| `AMDMfmaEncodingAttr` | 分布式、MMA | `version`、`warpsPerCTA`、`instrShape`、`isTransposed`、`CGALayout`、`tilesPerWarp`、`elementBitWidth` |
| `AMDWmmaEncodingAttr` | 分布式、MMA | `version`、`ctaLayout`（`LinearLayout`）、`isTransposed`、`CGALayout`、`instrShape` |
| `SwizzledSharedEncodingAttr` | 共享内存 | `vec`、`perPhase`、`maxPhase`、`order`、`CGALayout` |
| `PaddedSharedEncodingAttr` | 共享内存 | `intervals`、`paddings`、`linearComponent`（`LinearLayout`） |
| `PartitionedSharedEncodingAttr` | 共享内存 | `numPartitions`、`numGroups`、`partitionDim`、`partitionLayout`（一个 `SharedEncodingTrait`） |
| `SharedLinearEncodingAttr` | 共享内存 | `linearLayout`、`layoutAlignment` |
| `NVMMASharedEncodingAttr` | 只实现 `LayoutEncodingTrait` | `swizzlingByteWidth`、`transposed`、`elementBitWidth`、`fp4Padded`、`CGALayout` |
| `AMDRotatingSharedEncodingAttr` | 共享内存 | `vec`、`perPhase`、`maxPhase`、`order`、`CGALayout` |

### LinearLayout：所有 layout 的统一数学基础

从源码可以看到，所有 layout 最终都可以转换为 `LinearLayout`（见 `LinearLayoutConversions.h`）。`LinearLayout` 是一个数学对象，描述从几组基础向量（bases）到输出维度的线性映射：

```text
输入维度（Input Dimensions）:
  Distributed:  register, lane, warp, block
  Shared:       offset, block

输出维度（Output Dimensions）:
  dim0, dim1, ..., dimN-1  （张量的逻辑维度）
```

例如，一个 `BlockedEncoding` 的 `sizePerThread = [2, 2]`、`threadsPerWarp = [8, 4]` 可以转换为一个 `LinearLayout`，其中 register 基础向量编码每个线程持有的元素，lane 基础向量编码线程在 warp 内的分布，warp 基础向量编码 warp 在 CTA 内的分布，block 基础向量编码 CTA 在 CGA（grid）内的分布。

有了这个统一的表示，layout 转换（`ConvertLayoutOp`）的代码生成可以用一个通用算法处理任意一对 layout，不需要为每一对 layout 组合编写特化的转换代码。

## 分布式编码

分布式编码（distributed encoding）描述寄存器中的张量，回答的问题是：张量的每个元素放在哪个线程的哪个寄存器里。下面按用途逐一介绍。

### BlockedEncoding：最常用的通用 layout

定义在 `TritonGPUAttrDefs.td` 的 `BlockedEncodingAttr` 中：

```mlir
#ttg.blocked<{
  sizePerThread = [s0, s1, ..., sn]
  threadsPerWarp = [t0, t1, ..., tn]
  warpsPerCTA = [w0, w1, ..., wn]
  order = [o0, o1, ..., on]
}>
```

四个参数的含义如下表。

| 参数 | 含义 | 例子 |
|------|------|------|
| `sizePerThread` | 每个线程在每个维度上持有的元素数 | `[2, 2]` 表示每个线程持有 2x2 的 tile |
| `threadsPerWarp` | 每个维度上参与数据分布的线程数 | `[8, 4]` 表示 8 个线程沿 dim0，4 个线程沿 dim1 |
| `warpsPerCTA` | 每个 CTA 内每个维度上的 warp 数 | `[4, 1]` 表示 4 个 warp 沿 dim0 |
| `order` | 维度的连续顺序（最快的维度在前） | `[1, 0]` 表示 dim1 的元素连续存储（行优先） |

数据分布的例子：对于一个 16x16 的 tensor，使用 `sizePerThread=[2,2]`、`threadsPerWarp=[8,4]`、`warpsPerCTA=[1,1]`、`order=[1,0]`（共 32 个线程，1 个 warp），分布如下面的示意图所示。

```text
                    dim1 (contiguous, order[0]=1) →
dim0  ┌────────────────────────────────────────────────┐
(order │ T0: [x,x]  T1: [x,x]  T2: [x,x]  T3: [x,x]   │  T4: [x,x] ...
[1]=0  │ T0: [x,x]  T1: [x,x]  T2: [x,x]  T3: [x,x]   │
  ↓    ├────────────────────────────────────────────────┤
       │ T8: [x,x]  T9: [x,x]  T10:[x,x]  T11:[x,x]   │
       │ T8: [x,x]  T9: [x,x]  T10:[x,x]  T11:[x,x]   │
       ├────────────────────────────────────────────────┤
       │ ...
       └────────────────────────────────────────────────┘
```

每个格子 Tk 表示线程 k 在此位置拥有 2x2 个连续的张量元素（`sizePerThread = [2,2]`）。dim1 方向连续分布（因为 `order[0]=1`），dim0 方向跨度 `threadsPerWarp[0]=8`。

BlockedEncoding 是最通用的布局，适用于逐元素操作（element-wise ops）和内存访问（load/store）。它的设计目标是合并访问（coalesced memory access）：让相邻线程访问相邻的内存地址，使全局内存带宽得到充分利用。TTGIR 提供 `getDefaultBlockedEncoding()` 工具函数，根据张量形状、warp 数量和线程数量自动计算一个合理的 blocked layout。

### NvidiaMmaEncoding：NVIDIA Tensor Core 的 MMA tile 布局

定义在 `TritonGPUAttrDefs.td` 的 `NvidiaMmaEncodingAttr` 中：

```mlir
#ttg.nvidia_mma<{versionMajor=2, versionMinor=0, warpsPerCTA=[...], instrShape=[...]}>
```

`versionMajor` 对应 NVIDIA GPU 架构的代际：

| versionMajor | 对应架构 | 指令类型 | warpTileSize |
|-------------|---------|---------|-------------|
| 1 | Volta (SM70) | `mma.sync.aligned.m16n8k8` | [16, 16] |
| 2 | Turing/Ampere (SM75/80) | `mma.sync.aligned.m16n8k16` | [16, 8] |
| 3 | Hopper (SM90) | `wgmma.mma_async`（warp group MMA） | 由 warp group 决定 |

Volta MMA 的数据分布示例（`versionMajor=1`、`versionMinor=1`、`blockTileSize=[32,16]`）：

```text
                               warp 0 (lane 0..31)
--------------------------------/\-------------------------------
Row 0:  [ 0,   0,   2,   2,   8,   8,  10,  10,   0,   0,   2,   2,   8,   8,  10,  10 ]
Row 1:  [ 1,   1,   3,   3,   9,   9,  11,  11,   1,   1,   3,   3,   9,   9,  11,  11 ]
...
Row 7:  [ 5,   5,   7,   7,  13,  13,  15,  15,   5,   5,   7,   7,  13,  13,  15,  15 ]
Row 8:  [16,  16,  18,  18,  20,  20,  22,  22,  16,  16,  18,  18,  20,  20,  22,  22 ]
...
Row 15: [25,  25,  27,  27,  29,  29,  31,  31,  25,  25,  27,  27,  29,  29,  31,  31 ]
```

每个数字表示持有该张量元素的 thread lane ID。例如 `T[0,0]` 和 `T[0,1]` 都由 lane 0 持有（数字 0 出现两次）。矩阵被组织成 8 行的组（warp tile 在 dim0 方向为 16 行，分两组）。

MMA 布局的分布方式不符合直觉：线程不是按连续的行或列分配元素，而是按 Tensor Core 硬件指令的要求交错排列。这种布局直接对应 PTX 的 `mma` 指令的数据格式，调试 MMA 相关的代码需要先理解这个布局。

### DotOperandEncoding：MMA 操作数的布局

定义在 `TritonGPUAttrDefs.td` 的 `DotOperandEncodingAttr` 中：

```mlir
#ttg.dot_op<{opIdx=0, parent=#ttg.nvidia_mma<...>, kWidth=4}>
```

DotOperandEncoding 不是独立的布局，它从属于一个 MMA 布局（`parent`）。它描述的是 `tt.dot a, b, c` 中操作数 `a`（`opIdx=0`）或 `b`（`opIdx=1`）应当怎样分布，才能满足 MMA 指令的要求。

`kWidth` 参数表示在 K 维度上每个线程持有的连续元素数量。对于 Ampere（MMA v2），`kWidth = max(32 / bitwidth, 1)`。

MMA 操作数（A 和 B）的数据分布与 MMA 输出（C/D）的数据分布不同。DotOperandEncoding 让编译器知道操作数和结果之间的数据映射关系，从而生成正确的 `ConvertLayoutOp` 代码。

### SliceEncoding：去掉一个维度

定义在 `TritonGPUAttrDefs.td` 的 `SliceEncodingAttr` 中：

```mlir
#ttg.slice<{dim=0, parent=#ttg.blocked<...>}>
```

给定一个 parent 布局，SliceEncoding 把 parent 沿 `dim` 方向压缩（squeeze），该维度上的数据全部归到同一个线程。实现 `expand_dims` 的逆操作（squeeze）时会用到它。

例子：parent 布局 L 是一个分布在 16 个线程上的 4x4 blocked 布局，`dim=0` 的 slice 会把 dim0 方向上所有线程的数据合并：

```text
L_parent = [0  1  2  3 ]
           [4  5  6  7 ]
           [8  9  10 11]
           [12 13 14 15]    (16 threads, each has 1 element)

L_slice(dim=0) = [ {0,4,8,12}, {1,5,9,13}, {2,6,10,14}, {3,7,11,15} ]
```

原来 16 个线程各持有一个不同的元素，合并后变成 4 个“逻辑线程”，每个持有 4 个元素。

### LinearEncoding 与 GenericLinearEncoding：最通用的分布式编码

定义在 `TritonGPUAttrDefs.td` 中：

```mlir
#ttg.linear<{
  register = [[0, 1], [8, 0], [0, 8], [64, 0]],  ← 基础向量：每个向量对应 [dim0贡献, dim1贡献]
  lane     = [[0, 2], [0, 4], [1, 0], [2, 0], [4, 0]],
  warp     = [[16, 0], [32, 0]],
  block    = []
}>
```

LinearEncoding 是最灵活、最显式的分布式编码，它直接用线性代数的方式描述分布式编码的四级计算层次：

- **register**：单个线程内元素的 index 变化规则，每个基础向量描述沿某个维度移动一个元素位置。
- **lane**：warp 内线程 ID 的变化规则。
- **warp**：CTA 内 warp ID 的变化规则。
- **block**：CGA（grid）内 block ID 的变化规则。

与 `BlockedEncoding` 相比，`LinearEncoding` 更底层、更通用，可以表示 blocked encoding 不能表示的某些布局，例如 swizzled warp 分布。`GenericLinearEncoding` 进一步放宽约束：允许 warp 的基础向量在多个输出维度上非零（即 swizzled warp），甚至允许布局不是双射（bijective）的，也就是寄存器中可以有广播或复制。

这两种编码在代码生成阶段被统一处理，先转换成底层 PTX 指令中的线程 ID 计算和偏移计算。

## 共享内存编码

共享内存编码（shared encoding）描述共享内存中的数据布局。它与分布式编码的区别在输入维度：分布式编码的输入是线程 ID（register、lane、warp、block），共享内存编码的输入是线性偏移（offset）。原因是共享内存是一个平坦的地址空间，所有线程平等地访问它。

### SwizzledSharedEncoding：用 XOR swizzling 避免存储体冲突

定义在 `TritonGPUAttrDefs.td` 的 `SwizzledSharedEncodingAttr` 中：

```mlir
#ttg.swizzled_shared<{vec=4, perPhase=2, maxPhase=4, order=[1, 0]}>
```

Swizzling 是 GPU 共享内存优化中的经典技术。GPU 的共享内存被组织成 32 个 bank，每个 bank 宽 4 字节。多个线程同时访问同一个 bank 的不同地址时会发生存储体冲突（bank conflict），访问被串行化，性能下降。Swizzling 的做法是对共享内存地址做 XOR 变换，打散原本可能造成 bank conflict 的访问模式。

Swizzling 的例子（`vec=1, perPhase=1, maxPhase=4, order=[1,0]`）：

```text
原始数据（按行优先排列）:
  [ 0,  1,  2,  3]
  [ 4,  5,  6,  7]
  [ 8,  9, 10, 11]
  [12, 13, 14, 15]

Swizzled 后的共享内存物理排列:
  [ 0,  1,  2,  3],   ← row 0: xor with 0 (addr c^0=c)
  [ 5,  4,  7,  6],   ← row 1: xor with 1 (addr c^1: element 4→5, 5→4, 6→7, 7→6)
  [10, 11,  8,  9],   ← row 2: xor with 2
  [15, 14, 13, 12]    ← row 3: xor with 3
```

公式：对于原始坐标 (r, c)，swizzled 后的列坐标是 `c' = c ^ ((r / perPhase) % maxPhase)`。XOR 的对象是 `(r / perPhase) % maxPhase`，不是对 XOR 的结果再取模。

三个参数的含义：

| 参数 | 含义 |
|------|------|
| `vec` | 向量化宽度，一起 swizzle 的相邻元素数 |
| `perPhase` | 同一个 swizzling phase 适用的连续行数 |
| `maxPhase` | XOR 值的最大值（即 XOR mask = maxPhase - 1） |

为什么需要 swizzling：以矩阵转置为例。写数据时按行写入，没有 bank conflict；读数据时按列读出，如果不用 swizzling，同一列的元素可能落在同一个 bank 的不同地址上，造成 bank conflict。Swizzling 用 XOR 变换改变行内元素的 bank 映射，使按列访问也能均匀分布到不同的 bank 上。

### PaddedSharedEncoding：用 padding 避免存储体冲突

定义在 `TritonGPUAttrDefs.td` 的 `PaddedSharedEncodingAttr` 中：

```mlir
#ttg.padded_shared<[2:+2], {order=[1,0], shape=[16, 32]}>
```

与 XOR swizzling 不同，Padding 的做法是在每 `interval` 个元素后插入 `pad` 个填充元素，以此避免 bank conflict：

```text
原始: [e0, e1, e2, e3, e4, e5, ...]
带 padding [2:+2]: [e0, e1, p0, p1, e2, e3, p2, p3, ...]
                   ↑每2个元素后插入2个padding↑
```

Padding 之后，元素的地址不再连续对齐到 bank 的边界，冲突因此避免。`PaddedSharedEncoding` 还支持一个 `LinearLayout` 参数（`linearComponent`），用来做额外的线性重排。

### NVMMASharedEncoding：Hopper MMAv3/v5 的共享内存布局

定义在 `TritonGPUAttrDefs.td` 的 `NVMMASharedEncodingAttr` 中：

```mlir
#ttg.nvmma_shared<{swizzlingByteWidth=128, transposed=false, elementBitWidth=16, fp4Padded=false}>
```

这是为 Hopper 架构（SM90+）的 warp group MMA（`wgmma`）指令设计的共享内存布局。Hopper 的 `wgmma` 指令直接从共享内存读取矩阵操作数，所以共享内存的数据布局必须符合硬件规定的格式。`swizzlingByteWidth` 指定 swizzle 的粒度（128/64/32/0 字节），`transposed` 指示数据是否转置存储。这个布局的语义与 PTX ISA 文档中 “asynchronous warpgroup-level matrix shared memory layout” 一节描述的共享内存矩阵格式直接对应。

`NVMMASharedEncodingAttr` 在类层次里的位置需要单独说明。它在 TableGen 定义中使用 `DeclareSharedEncodingMethods`（声明了 `getAlignment` 等方法），但没有实现 `SharedEncodingTrait` 接口，它的 trait 列表是 `[LayoutEncodingTrait, DeclareSharedEncodingMethods, DeclareLayoutEncodingMethods]`。因此在代码里用 `isa<SharedEncodingTrait>()` 检测时，`NVMMASharedEncodingAttr` 不会匹配，尽管它提供了与 shared encoding 语义兼容的方法。这是历史演进的结果：Hopper MMA 的共享内存格式与传统 shared encoding 的行为差别较大，设计者没有把它纳入 `SharedEncodingTrait` 体系，而是直接在 `LayoutEncodingTrait` 这一级提供方法和 verifier。

### PartitionedSharedEncoding：分区共享内存

当共享内存的访问冲突（shared memory partition conflict）严重时，可以把一个张量拆成多个独立的共享内存分配（partition），每个 partition 放在不同的物理共享内存槽中，以减少冲突。`PartitionedSharedEncodingAttr` 的参数是 `numPartitions`、`numGroups`、`partitionDim` 和 `partitionLayout`（类型是 `SharedEncodingTrait`）。

### 其他两种共享内存编码

`SharedLinearEncodingAttr` 直接用一个 `LinearLayout`（参数 `linearLayout`）描述布局，另有一个 `layoutAlignment` 参数。`AMDRotatingSharedEncodingAttr` 的参数（`vec`、`perPhase`、`maxPhase`、`order`、`CGALayout`）与 `SwizzledSharedEncodingAttr` 相同，是 AMD 特有的 rotating swizzle 模式。

## TTGIR 的类型

TTGIR 沿用 TTIR 的张量类型并给它加上 encoding，同时引入了 `MemDesc` 和 async token 两种新类型。

### 分布式张量

分布式张量延续 TTIR 的 `tensor<shape x type>` 类型，但携带 encoding 属性：

```mlir
tensor<128x64xf16, #ttg.blocked<{sizePerThread=[1,4], threadsPerWarp=[8,4], warpsPerCTA=[4,1], order=[1,0]}>>
```

这就是分布在 GPU 线程寄存器中的张量。

### MemDesc 类型

`MemDesc` 是 TTGIR 引入的新类型（`TritonGPUTypes.td`，`TTG_MemDescType`）：

```mlir
!ttg.memdesc<shape x type, encoding, memory_space, mutable>
```

它的参数包括：

- `shape`：逻辑形状。
- `elementType`：元素类型。
- `encoding`：共享内存布局（例如 `#ttg.swizzled_shared`）。
- `memorySpace`：内存空间属性（`#ttg.shared_memory`）。
- `mutableMemory`：是否可变，false 表示只读常量。
- `allocShape`：实际分配的物理形状。因为 padding 和 swizzling，它可能大于逻辑形状。

内存空间属性的定义位置：`TTG_SharedMemorySpace` 定义在 `TritonGPUAttrDefs.td` 中；`SharedMemory` 和 `GlobalMemory` 作为 `Resource` 定义在 `TritonGPUOps.td` 中。

**MemDesc 与 tensor 的区别。** MemDesc 是指向某块内存的视图描述符，它不持有数据本身，包含的是地址、形状和布局信息，类似于 C++ 中的 `std::span` 或 `std::string_view`。

把内存空间放进类型之后，有两点作用：

- 编译器可以在编译时验证内存操作的正确性，例如不允许直接对 MemDesc 做算术运算。
- 异步拷贝操作（`async_copy_global_to_local`）的同步语义通过 async token 类型（`!ttg.async.token`）在 SSA 图中显式追踪。

下面两行 IR 分别是从共享内存加载到寄存器中的分布式张量，以及共享内存中的描述符：

```mlir
// 寄存器中的分布式张量
%0 = ttg.local_load %desc : !ttg.memdesc<128x64xf16, #swizzled_shared, shared>
    -> tensor<128x64xf16, #blocked>

// 共享内存中的描述符
%desc = ttg.local_alloc : !ttg.memdesc<128x64xf16, #swizzled_shared, shared>
```

**MemDesc 的子视图操作。** TTGIR 提供了一系列作用在 MemDesc 上的视图（view）操作。它们不移动数据，只改变描述符：

| 操作 | 含义 |
|------|------|
| `ttg.memdesc_index %desc[%i]` | 沿 dim0 取第 i 个元素的子视图 |
| `ttg.memdesc_subslice %desc[o0, o1, ...]` | 取指定偏移的子视图 |
| `ttg.memdesc_trans %desc <order>` | 转置视图（行列互换） |
| `ttg.memdesc_reshape %desc` | 改变形状的视图 |
| `ttg.memdesc_reinterpret %desc` | 重新解释类型和形状 |

这些视图操作可以链式组合，不需要拷贝数据。它们类似于 `numpy` 中的切片和 reshape，返回的是视图而不是拷贝。

### AsyncToken 类型

```mlir
!ttg.async.token
```

异步操作（`async_copy_global_to_local`）返回一个 token，用来建立异步操作与同步点（`async_wait`）之间的 SSA 依赖关系。有了这条依赖，编译器就不会把依赖异步拷贝结果的指令重排到拷贝完成之前。

## TTGIR 的核心操作

TTGIR 的核心操作如下表。它们合起来实现了从全局内存到寄存器、中间经过共享内存的数据传输全链路。

| 操作类 | 操作数、属性和结果 | 作用 |
|--------|------------------|------|
| `TTG_ConvertLayoutOp` | `src`: tensor，`result`: tensor | 改变 layout，不改变数据 |
| `TTG_LocalAllocOp` | `src`: tensor（可选的初始值），属性 `alignment`: i32，`result`: memdesc | 在共享内存中分配缓冲区 |
| `TTG_LocalDeallocOp` | `src`: memdesc | 显式释放共享内存 |
| `TTG_LocalLoadOp` | `src`: memdesc，`token`: async.token（可选），`result`: tensor | 从共享内存加载到分布式张量 |
| `TTG_LocalStoreOp` | `src`: tensor，`dst`: memdesc | 将分布式张量存储到共享内存 |
| `TTG_AsyncCopyGlobalToLocalOp` | `src`: 指针张量，`mask`: i1 张量，`cache`: CacheModifier，`evict`: EvictionPolicy；结果：memdesc 和 async token | 异步地从全局内存拷贝到共享内存 |
| `TTG_AsyncCommitGroupOp` | `inputTokens`: async.token[]；结果：async token | 将异步拷贝提交为一个组 |
| `TTG_AsyncWaitOp` | `asyncToken`: async.token[]，`num`: i32；结果：async token | 等待异步拷贝完成 |
| `TTG_BarrierOp` | `addrSpace`: AddrSpace | CTA 内的线程同步与内存序 |
| `TTG_WarpSpecializeOp` | `partitionNumWarps`: i32[]，`defaultRegion`，`partitionRegions` | 不同 warp group 执行不同代码 |
| `TTG_WarpIdOp` | 结果：i32 | 获取当前 warp ID |
| `TTG_GlobalScratchAllocOp` | `nbytes`: i32，`alignment`: i32；结果：ptr | 分配全局内存暂存区 |

### ConvertLayoutOp：layout 转换的核心操作

```mlir
ttg.convert_layout %src : tensor<128x64xf16, #blocked> -> tensor<128x64xf16, #slice>
```

`ConvertLayoutOp` 是 TTGIR 中出现频率最高的操作之一。它只改变张量的 encoding 属性，不改变数据内容和形状。实现方式取决于源 layout 和目标 layout 的组合：

- **寄存器内重排（warp shuffle）**：源和目标的线程分布兼容时，使用 warp shuffle 指令（`shfl.sync`）直接在寄存器间交换数据。
- **共享内存中转**：源和目标的线程分布不兼容时，先把源数据 `local_store` 到共享内存，再按目标 layout 执行 `local_load`，也就是通过共享内存完成数据重排。

它的正确性由两个 trait 保证：`SameOperandsAndResultShape` 要求操作数与结果的形状相同，`SameOperandsAndResultElementType` 要求元素类型相同。两者一起保证 `convert_layout` 不改变数据的形状和元素类型，只改变分布。数据在不同 layout 之间的重排，无论是走共享内存中转还是走 warp shuffle，都是代码生成阶段最复杂的操作之一。

### 异步拷贝：AsyncCopyGlobalToLocal、AsyncCommitGroup、AsyncWait

这三个操作是 Triton 软件流水线的基础（见 [13-软件流水线与Warp-Specialization](13-软件流水线与Warp-Specialization.md)）：

```mlir
// Step 1: 发起异步拷贝
%token_0 = ttg.async_copy_global_to_local %gptr, %desc_0 mask %mask
    : !tt.ptr<tensor<...>> -> !ttg.memdesc<...>

// Step 2: 提交为一组
%group_0 = ttg.async_commit_group tokens(%token_0)

// Step 3: 等待拷贝完成
%ret = ttg.async_wait(%group_0) {num = 0}

// Step 4: 数据可用，加载到寄存器
%tensor = ttg.local_load %desc_0 : !ttg.memdesc<...> -> tensor<...>
```

`async_copy_global_to_local` 使用 GPU 的异步拷贝引擎（copy engine），拷贝操作可以与计算重叠执行。`num` 参数控制流水线深度：`num=N` 表示最多允许 N 组异步拷贝同时进行。

### WarpSpecializeOp：不同 warp group 执行不同代码

```mlir
%result = ttg.warp_specialize(%a, %b)
default {
  // 由当前 warp group 执行
  %out = some_computation(%a)
  ttg.warp_yield %out : i32
}
partition0(%arg0: i32, %arg1: i32) num_warps(8) {
  // 8 个 warp 作为生产者（异步加载数据）
  ttg.warp_return
}
partition1(%arg0: i32, %arg1: i32) num_warps(1) {
  // 1 个 warp 作为消费者（计算）
  ttg.warp_return
} : (i32, i32) -> i32
```

这个操作实现了 warp specialization 模式：同一个 CTA 内的不同 warp group 执行不同的代码。典型场景是生产者-消费者模式，一部分 warp 专门异步加载数据，其余 warp 专门计算。Flash Attention 等高性能 kernel 用的是这种手段。

## Verifier 检查的不变量

TTGIR 的设计保证了下面四条不变量，它们由 verifier 通过 trait 强制检查：

1. **Layout 一致性**：所有 TTGIR 操作通过 `VerifyTensorLayoutsTrait` 验证输入、输出 tensor 的 layout 是有效的。
2. **MemDesc 的 layout 一致性**：`VerifyMemDescLayoutsTrait` 确保 MemDesc 的 encoding 是 `SharedEncodingTrait`，也就是说 MemDesc 的编码必须是共享内存的 layout，不能是分布式编码。
3. **ConvertLayout 保持形状和类型**：`SameOperandsAndResultShape` 与 `SameOperandsAndResultElementType` 确保 `convert_layout` 不改变数据，只改变分布。
4. **异步操作的 token 链**：`async_copy_global_to_local` 产生的 token 必须先经过 `async_commit_group` 分组、再经过 `async_wait` 等待，之后才能被 `local_load` 消费。

## TTGIR 在 pass 流水线中的位置

TTGIR 是编译管线中持续时间最长的 IR 形态，也是优化 pass 最集中的一层：layout 信息在 IR 里显式存在，各种 GPU 特定的优化才做得起来。它在整体 pass 流水线中的位置如下图。

```mermaid
flowchart TD
    A["Python DSL (AST)"] --> B["TTIR 生成 (code_generator.py)"]
    B --> C["TTIR Passes"]
    C --> C1["LoopUnroll"]
    C --> C2["LICM (LoopInvariantCodeMotion)"]
    C --> C3["LoopAwareCSE"]
    C --> C4["CombineBroadcast"]
    C --> D["TTIR → TTGIR Lowering\n(Layout 传播)"]
    D --> E["TTGIR Optimization Passes"]
    E --> E1["Coalesce"]
    E --> E2["F32DotReducePrecision"]
    E --> E3["AccelerateAMD"]
    E --> E4["RemoveLayoutConversions"]
    E --> E5["ReduceDataDuplication"]
    E --> E6["OptimizeThreadLocality"]
    E --> E7["WarpSpecialization"]
    E --> E8["Prefetch"]
    E --> E9["Pipeline"]
    E --> F["TTGIR → LLVM IR\n(指令选择)"]
```

图中 TTIR 层的 pass 依次是 LoopUnroll、LICM（LoopInvariantCodeMotion）、LoopAwareCSE、CombineBroadcast。`peelLoopEpilogue` 不在其中：它是被 `SoftwarePipeliner`（TTGIR 层）调用的工具函数，不是独立的 TTIR pass。

TTIR 到 TTGIR 的 lowering 和 layout 传播见第 09 章，TTGIR 到 LLVM IR 的转换（指令选择）见 [12-指令选择](12-指令选择.md)。

## 三种硬件后端怎样复用 layout 系统

layout 系统让 Triton 可以同时支持 NVIDIA、AMD 和 Ascend 三种硬件：

```text
                    TTIR (硬件无关)
                         |
                    Layout 传播
                         |
              ┌──────────┼──────────┐
              v          v          v
        NVIDIA MMA    AMD MFMA    Ascend Cube
   (nvidia_mma)   (amd_mfma)   (专用布局)
              │          │          │
              v          v          v
           PTX ISA     ROCm      CANN SDK
```

- **NVIDIA 后端**：使用 `NvidiaMmaEncodingAttr`、`NVMMASharedEncodingAttr`、`SwizzledSharedEncodingAttr`。
- **AMD 后端**：使用 `AMDMfmaEncodingAttr`、`AMDWmmaEncodingAttr`、`AMDRotatingSharedEncodingAttr`（AMD 特有的 rotating swizzle 模式）。
- **Ascend 后端**：通过 `triton-ascend` 项目扩展 TTGIR，定义 Ascend 特有的 layout，例如 DaVinci Core 的 Cube Unit 布局。

每种后端只需要定义自己的 encoding 子类和对应的 lowering pass（TTGIR → 目标 ISA），上层 TTIR 的分析、优化和 layout 传播算法完全复用。

## 小结

- TTIR 表达“计算什么”，是硬件无关的数据流；TTGIR 表达“数据怎样分布计算”，是硬件感知的并行化方案。两级分开之后，与硬件无关和与硬件相关的优化可以分别放在合适的抽象层次上做。
- layout 是张量类型上的属性，它把数据在 register → lane → warp → block 四级上的分布显式写进 IR。
- 分布式编码描述寄存器中的分布（blocked、mma、dot_op、slice、linear），共享内存编码描述共享内存中的布局（swizzled_shared、padded_shared、nvmma_shared）。`LinearLayout` 是所有 layout 的统一数学基础。
- `MemDesc` 类型把内存层次编码进类型系统，区分寄存器中的分布式张量和共享内存中的内存描述符，类型系统因此能阻止非法操作。
- `ConvertLayoutOp` 是 layout 系统的核心操作，数据在不同 layout 之间的重排通过共享内存中转或 warp shuffle 实现。

## 延伸阅读

- *Engineering a Compiler*, 3rd Ed. Chapter 4（Intermediate Representations）、Chapter 7（Code Shape）
- *Programming Massively Parallel Processors*, 4th Ed. Chapter 5（Memory Architecture and Data Locality）
- NVIDIA PTX ISA 中 “Matrix Multiply-Accumulate” 操作和 “Shared Memory Layout” 两部分
- Triton 源码：`triton/include/triton/Dialect/TritonGPU/IR/` 下的所有 `.td` 和 `.h` 文件
- MLIR 官方文档：Dialect Conversion 框架
