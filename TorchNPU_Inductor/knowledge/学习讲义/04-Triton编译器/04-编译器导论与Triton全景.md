# 04 编译器导论与 Triton 全景

本章从编译器的基本概念出发，说明 Triton 是一个什么样的编译器。要回答的问题有四个：编译器由哪几部分组成；GPU 为什么需要专用的编译器；Triton 在 ML 编译器的生态里、在 `torch.compile` 的编译栈里处在什么位置；Triton 在编程模型和 IR 上做了哪两个设计选择，理由是什么。本章以概念为主，只在最后看编译入口处的几个数据结构。

一个 kernel 从 Python 源码到二进制的完整过程（Python AST → TTIR → TTGIR → LLVM IR → PTX → CUBIN）已经在 [01-导论-kernel全流程](01-导论-kernel全流程.md) 里讲过；后端怎样以插件的方式接入见 [02-导论-编译器架构与多后端适配](02-导论-编译器架构与多后端适配.md)；Triton 方言里有哪些操作和类型、Pass 流水线怎样组织见 [03-导论-Dialect与Pass流水线](03-导论-Dialect与Pass流水线.md)。本章不重复这些内容，只讲导论里没有展开的部分：编译器的基本概念、GPU 编程模型的细节、Triton 与其他 ML 编译器的对比，以及两个设计选择的理由。`triton/README.md` 对 Triton 的描述是 “a language and compiler for writing highly efficient custom Deep-Learning primitives”。

## 编译器的三段式结构

编译器（compiler）是一个翻译程序：它把用源语言（source language）写的程序，翻译成用目标语言（target language）写的等价程序。对 Triton 来说，源语言是 Triton 的 Python DSL，目标语言是 GPU 能执行的机器码，在 NVIDIA GPU 上最终以 CUBIN 的形式运行。

*Engineering a Compiler*（第三版，以下简称 EaC）第 1 章把编译器组织成三段式结构（three-phase structure）：前端负责理解源代码，中端负责在中间表示上做优化，后端负责生成目标机器的指令。几乎所有现代编译器都采用这个结构。

| 段 | 包含的步骤 | 做什么 | 在 Triton 中对应的部分 |
|---|---|---|---|
| 前端（frontend） | 词法分析（lexer）、语法分析（parser）、语义分析（semantic analysis） | 把字符流变成抽象语法树（AST），做类型检查，生成编译器内部的中间表示（IR） | `triton/python/triton/language/semantic.py` 负责类型检查和语义分析；`triton/python/triton/compiler/code_generator.py` 负责把 AST 转换成 TTIR |
| 中端（middle-end，也叫优化器） | 分析与优化 | 在 IR 上做与目标机器无关的分析和优化，经典的有死代码消除（dead code elimination）、常量传播（constant propagation）、循环不变量外提（loop-invariant code motion） | TTIR 和 TTGIR 层上的一系列 pass |
| 后端（backend） | 指令选择、寄存器分配、指令调度 | 把优化后的 IR 翻译成目标机器的指令 | TTGIR → LLVM IR → PTX → CUBIN |

后端的三个步骤各有明确的含义。指令选择（instruction selection）把 IR 的操作映射到具体的机器指令；寄存器分配（register allocation）把虚拟寄存器映射到物理寄存器；指令调度（instruction scheduling）通过重排指令来隐藏延迟。

中间表示在编译器设计里起的作用，是把“理解程序”（前端）和“生成机器码”（后端）分开。如果一个编译器支持 N 种源语言和 M 种目标平台，有了中间表示，只需要写 N 个前端和 M 个后端，而不是 N × M 个完整的编译器。Triton 利用的就是这一点：它的 IR 建立在 MLIR 框架上，同一个 Python 前端可以对接 NVIDIA、AMD、Ascend 多个后端。

## GPU 的编程模型

要理解 Triton 编译器为什么这样设计，先要知道它编译出来的代码在什么样的硬件上运行。GPU 的编程模型与 CPU 有根本的差别，这直接决定了 Triton 的设计。本节的依据是 *Programming Massively Parallel Processors*（Kirk & Hwu，第四版）第 3 到 5 章。

### SIMT 执行模型与分支发散

现代 GPU 采用 SIMT（Single Instruction, Multiple Thread）执行模型。数千个线程被组织成 warp（NVIDIA 的叫法，一个 warp 固定是 32 个线程）。一个 warp 里的所有线程在任意时刻执行同一条指令，但各自操作不同的数据。

这种锁步执行（lockstep execution）带来一个编译器必须处理的问题，即分支发散（branch divergence）。warp 里的线程如果走向不同的 `if/else` 分支，硬件只能串行地执行这两条路径；执行其中一条时，不走这条路径的线程被 mask 掉，处于空转（idle）状态。对编译器来说，这意味着循环和条件判断放在什么位置，对性能有很大的影响。

### 内存层次

GPU 的内存层次比 CPU 复杂得多，每一层的容量、带宽、延迟和可见范围都不一样：

| 内存类型 | 容量 | 带宽 | 延迟 | 作用域 |
|---|---|---|---|---|
| 全局内存（HBM/DRAM） | 约 80 GB（H100） | 约 3 TB/s | 约 300 cycles | 全部线程 |
| L2 Cache | 约 50 MB | — | 约 200 cycles | 全部线程 |
| 共享内存（shared memory，SRAM） | 约 228 KB/SM | 约 200 TB/s | 约 20 cycles | 线程块（thread block）内 |
| 寄存器文件（register file） | 约 64K 个寄存器/SM | — | 约 0 cycles | 单线程 |

编译器要决定数据放在哪一层内存里，以及什么时候在层与层之间搬运数据。这是 Triton 的 layout 系统和共享内存管理要解决的核心问题，分别见 [07-TTGIR设计](07-TTGIR设计.md) 和 [11-内存优化](11-内存优化.md)。

### GPU 为什么需要专用的编译器

有了上面的背景，就能看出 GPU 编译器不能靠“CPU 编译器加上 GPU 指令”这种简单的扩展得到。GPU 编译器要多做下面四类决策。

1. 并行度的映射。编译器要决定怎样把程序中的并行性映射到 grid、block、thread 三级层次上。
2. 内存布局。数据在全局内存里按行优先还是列优先存放？怎样组织合并访问（coalescing）来尽量利用带宽？这些决定对性能的影响可以达到 10 倍以上。
3. warp 级的优化。需要自动生成 warp shuffle 指令，在合适的位置插入 barrier 做同步，管理共享内存的 bank conflict。
4. 指令延迟的隐藏。GPU 上算术密集的指令（例如 tensor core 的矩阵乘法）有很长的流水线延迟，编译器要通过 warp 调度和指令重排来隐藏这些延迟。

传统的 GPU 编程方式（CUDA C++）把这些决策全部交给程序员。Triton 以及 TVM、Halide 的目标是把这些决策自动化，同时不损失性能。

## ML 编译器的生态地图

Triton 是众多 ML 编译器中的一个。下图按四个层次列出其中的主要成员，箭头表示上层把代码生成的工作交给下层。

```mermaid
flowchart TD
    subgraph L1["框架层"]
        PT[PyTorch]
        TF["TensorFlow / JAX"]
        ONNX[ONNX]
    end
    subgraph L2["图级编译"]
        TC["torch.compile（Dynamo + Inductor）"]
        XLA[XLA]
        GLOW["Glow（Facebook）"]
    end
    subgraph L3["kernel 级编译"]
        TRITON["Triton（以块为单位的 DSL）"]
        TVM["TVM（Halide-IR + AutoTVM）"]
        HALIDE["Halide（算法与调度分离）"]
    end
    subgraph L4["底层"]
        LLVM["LLVM / NVPTX"]
        CUDA["CUDA Toolkit"]
    end
    PT --> TC
    TF --> XLA
    TC --> TRITON
    TC --> CUDA
    XLA --> LLVM
    TRITON --> LLVM
    TVM --> LLVM
    HALIDE --> LLVM
    LLVM --> CUDA
```

图分四层。框架层是 PyTorch、TensorFlow/JAX 和 ONNX。图级编译这一层有 `torch.compile`（Dynamo + Inductor）、XLA 和 Facebook 的 Glow。kernel 级编译这一层有 Triton、TVM 和 Halide。最底层是 LLVM（包括 NVPTX 后端）和 CUDA Toolkit。

### XLA

XLA（Accelerated Linear Algebra）是 Google 开发的领域专用编译器，最初是为 TensorFlow 设计的，现在由 OpenXLA 社区维护。它的输入是 HLO（High-Level Optimizer）IR，一种对机器学习算子做高层次描述的 IR；输出是 LLVM IR。XLA 的长处是全图优化（算子融合）和多后端支持（CPU、GPU、TPU）。它不直接面向写 kernel 的人：它优化的粒度是算子图，而不是单个 kernel。

### TVM

Apache TVM 是一个端到端的深度学习编译器栈。它的核心创新是 Halide-IR 加 AutoTVM/AutoScheduler：借鉴 Halide “算法与调度分离”的思想，用声明式的调度语言描述优化策略，再通过自动调优（autotuning）搜索最好的调度参数。TVM 比 Triton 更底层，用户要自己写调度原语（tiling、向量化、binding 等），学习曲线更陡。

### Halide

Halide 是 MIT 开发的图像处理 DSL 和编译器，它提出了“算法（algorithm）与调度（schedule）分离”的设计。用户在一个地方写算什么（算法），在另一个地方写怎么算（调度，包括 tiling、并行化、循环展开），编译器负责保证两者正确地组合在一起。Triton 的设计深受 Halide 的影响：Triton 以块为编程单元的模型本质上也是算法与调度的分离，只是表达的方式更隐式。

### Triton 的定位

Triton 在这张地图上的位置可以用三句话说明。

- 比手写 CUDA 更简洁。用户用 Python 写 kernel，编译器自动处理 tiling、合并访问、共享内存管理等优化。
- 比 XLA 更底层。Triton 面向的是单个 kernel（例如矩阵乘法、flash attention），而不是整张计算图。
- 比 TVM 更高层。Triton 的用户不直接描述调度，编译器从块的声明中自动推导 layout 和调度策略。

TVM 的整体结构以及它同 MLIR、XLA 的对比见 [02-导论-编译器架构与多后端适配](02-导论-编译器架构与多后端适配.md)。

## Triton 在 `torch.compile` 编译栈中的位置

Triton 不是一个孤立的编译器。在 PyTorch 生态里，它通常作为 Inductor（PyTorch 的原生编译器后端）的代码生成目标出现。

```mermaid
flowchart TD
    A["PyTorch 模型（Python）"] --> B["torch.compile"]
    B --> C["Dynamo：追踪字节码，构建 FX Graph"]
    C --> D["AOT Autograd：分离前向和反向，生成梯度图"]
    D --> E["Inductor：图级优化和算子选择"]
    E --> F{"kernel 后端的选择"}
    F -->|Triton| G["Triton Codegen：生成 Triton DSL 代码"]
    G --> H["Triton Compiler：TTIR → TTGIR → LLVM IR → PTX → CUBIN"]
    F -->|"C++ / OpenMP"| I["CPP Codegen：生成 C++ 封装代码"]
    F -->|外部库| J["ATen / cuBLAS / cuDNN"]
```

这条栈上有四个组件。

1. Dynamo（`torch/_dynamo/`）捕获 Python 字节码，构建 FX 计算图（FX Graph）。它的任务是把 Python 的动态特性和编译所需要的静态图衔接起来。
2. AOT Autograd（`torch/_functorch/`）把 FX Graph 分离成前向图和反向图，插入梯度计算逻辑。
3. Inductor（`torch/_inductor/`）是 PyTorch 默认的编译器后端。它接收计算图，做算子融合（fusion）和内存规划（memory planning），然后为每个融合后的算子组选择后端：GPU 上的高性能 kernel 交给 Triton；CPU 或者 fallback 的情况交给 C++ wrapper；还有一些算子直接交给 ATen、cuBLAS、cuDNN 这些外部库。
4. Triton Compiler 接收 Inductor 生成的 Triton DSL 代码，完成从 TTIR 到 TTGIR、LLVM IR、PTX、CUBIN 的编译。

从 Inductor 这一侧看，Triton 的公开 API 入口只有两个，都在 `triton/python/triton/__init__.py` 里：`jit` 是 JIT 编译的装饰器，`compile` 是编译函数。Inductor 的 Triton 代码生成器先产出 Python 字符串形式的 Triton kernel，然后调用 `compile()`（`triton/python/triton/compiler/compiler.py` 第 226 行）编译它。

Dynamo 和 AOT Autograd 的工作见 [03-前端与周边系统-Dynamo-guard与符号形状](../01-Inductor编译器/03-前端与周边系统-Dynamo-guard与符号形状.md)，Inductor 怎样生成 Triton 代码见 [14-Kernel代码生成](../01-Inductor编译器/14-Kernel代码生成.md)。

## 以块为编程单元：tile-first 模型

Triton 在编程模型上的选择是以块（tile，即数据块）而不是以单个线程作为编程单元，这种模型称为 tile-first。传统的 GPU 编程（CUDA C++）以单个线程为编程单元，程序员写的是“线程 i 做什么”；Triton 的程序员写的是“这个 program 处理哪些数据”。同一个向量加法，两种写法对比如下。

CUDA C++ 的写法：

```cpp
__global__ void vector_add(float *a, float *b, float *c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}
```

Triton 的写法：

```python
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # 我的 block 负责处理从 block_start 开始的 BLOCK_SIZE 个元素
    pid = tl.program_id(axis=0)           # "我是第几个 block？"
    block_start = pid * BLOCK_SIZE         # "我的数据从哪里开始？"
    offsets = block_start + tl.arange(0, BLOCK_SIZE)  # "我要处理哪些偏移？"
    mask = offsets < n_elements            # "哪些是有效数据？"
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)
```

注释里的 block 指的是当前的 program 实例。这个 kernel 在第 01 章里用来走完了整条编译流水线，这里从编程模型的角度看它。CUDA 版本里，程序员要自己算出每个线程的全局索引 `idx`，自己判断边界 `idx < n`。Triton 版本里，程序员只说明当前 program 负责从 `block_start` 开始的 `BLOCK_SIZE` 个元素，以及其中哪些是有效数据。

Triton 的程序员不需要指定每个线程做什么，只需要声明这个 program 处理哪一块数据。每个线程分到块里的哪个元素、寄存器怎样分配、要不要用共享内存暂存，都由编译器推导。

这个编程模型由 `triton/python/triton/language/core.py` 里定义的原语表达，`tl.program_id`、`tl.arange`、`tl.load`、`tl.store` 各自的语法和语义见 [05-Triton编程语言设计](05-Triton编程语言设计.md)。

选择以块为编程单元有三条理由。

1. 隐藏 SIMT 的复杂性。块到线程的映射由编译器自动推导，程序员不需要关心 warp 内的锁步执行和分支发散。
2. 给编译器明确的优化对象。块的声明直接告诉编译器可以在哪个范围上做 tiling、流水线（pipelining）和合并访问，编译器不需要用代价很高的分析去推断程序员的意图。
3. 与硬件的映射直接对应。每个块对应一个线程块，块里的元素对应到线程，编译器不需要做复杂的自动并行化分析。

### 计算与调度的隐式分离

以块为编程单元，是 Halide “算法与调度分离”思想的另一种实现，区别在于调度由谁给出。Halide 要求用户显式地写出调度策略，例如 `Var x, y; f.tile(x, y, ...).vectorize(x, ...)`。Triton 让编译器从用户声明的块参数里自动推导调度策略。

这个区别对应一个取舍，即灵活性和自动化之间的取舍。Halide 给用户完全的调度控制权，用户可以为图像处理的每一个 stage 分别指定 tiling 策略。Triton 放弃了这种细粒度的控制，换来的是很小的编程接口：用户只需要声明块的大小（`BLOCK_SIZE`），共享内存的分配和 warp 的布局由编译器推导。

### Halide、TVM 与 Triton 的对比

| 维度 | Halide | TVM | Triton |
|---|---|---|---|
| 编程模型 | 算法 + 显式调度 | Halide-IR + 调度原语 | 块的声明 + 隐式调度 |
| 调度表达 | 用户写调度原语 | 用户写调度原语和模板 | 编译器自动推导 |
| IR 层级 | 一级（Halide IR） | 多级（Relay + TIR） | 两级（TTIR + TTGIR） |
| 用户群体 | 图像处理专家 | ML 系统工程师 | GPU kernel 开发者 |
| 优化手段 | 自动搜索（AutoScheduler） | AutoTVM 模板搜索 | Autotuner + Heuristic |
| 学习曲线 | 陡，需要理解调度原语 | 极陡，需要理解 IR 设计 | 平缓，Python DSL |

Triton 的选择是用一部分灵活性换取易用性和编译优化的质量。用户声明了块的大小是 `BLOCK_SIZE` 之后，编译器就有了足够的信息自动推导 layout 和内存策略，不需要用户手动指定。

## TTIR 与 TTGIR：两级 IR

Triton 自己定义的 IR 有两级，这是它和采用单一 IR 的传统编译器不同的地方。

| | TTIR | TTGIR |
|---|---|---|
| 全称 | Triton Dialect in MLIR | TritonGPU Dialect in MLIR |
| TableGen 定义 | `include/triton/Dialect/Triton/IR/TritonOps.td` | `include/triton/Dialect/TritonGPU/IR/TritonGPUOps.td` |
| 职责 | 描述与硬件无关的数据流 | 描述硬件感知的并行化执行 |
| 关键概念 | `tt.load`、`tt.store`、`tt.dot`、`tt.reduce` | `ttg.local_load`、`ttg.local_alloc`、layout encoding |
| layout | 没有，或者只有占位的 `encoding` attribute | 显式的 DistributedEncoding、SharedEncoding 等 |

TTIR 这一级的 TableGen 文件除 `TritonOps.td` 外还有 `TritonTypes.td`；TTGIR 这一级除 `TritonGPUOps.td` 外还有 `include/triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td`。

分成两级的理由是关注点分离（separation of concerns）。

- 在 TTIR 这一级，编译器关心的是数据怎样流动：a + b 的结果流向 c，c * d 的结果流向 e。这一级的优化是算法层面的，例如循环展开、死代码消除。
- 在 TTGIR 这一级，编译器关心的是数据在 GPU 上怎样分布：哪些数据放在共享内存里，哪些放在寄存器里，每个 warp 持有哪个子集。这一级的优化是硬件层面的，例如合并访问、消除 bank conflict、软件流水线。

如果只有一级 IR，这两类问题会混在一起，优化 pass 的编写和理解都困难得多。分成两级之后，中间的优化可以分层进行，每一层只处理自己的问题。

为什么不是三级或者更多？LLVM 的教训是：IR 的层级越多，越底层的 IR 越难保持与高层语义的对应关系，也就是“信息损耗”问题。两级是一个平衡点：TTIR 保留了足够的高层语义供优化分析使用，TTGIR 带有足够的硬件信息供代码生成使用。

第 01 章里的向量加法 kernel 在这两级上的样子可以对照来看：TTIR 里每个值的类型是 `tensor<1024xi32>` 这样的张量类型；到了 TTGIR，类型变成 `tensor<1024xi32, #blocked>`，多出来的 `#blocked` 就是 layout。两级 IR 的具体内容见 [06-MLIR基础设施与TTIR](06-MLIR基础设施与TTIR.md) 和 [07-TTGIR设计](07-TTGIR设计.md)，从 TTIR 到 TTGIR 的转换见 [09-TTIR到TTGIR的lowering](09-TTIR到TTGIR的lowering.md)。

## Triton 源码的分层

从职责上看，Triton 编译器可以分成五层，每层对应源码里的若干模块或目录：

| 层 | 模块或目录 |
|---|---|
| Python 前端层 | `triton.language`，Python DSL 的入口；`triton.runtime.jit`，`@triton.jit` 装饰器；`triton.compiler.code_generator`，把 AST 转换成 TTIR |
| 编译编排层 | `triton.compiler.compiler` 里的 `compile`，编译的驱动函数；`ASTSource`，对 Python 函数的封装；`CacheManager`，缓存管理 |
| MLIR IR 层（C++） | Triton 方言（TTIR），在 `include/triton/Dialect/Triton/IR/`；TritonGPU 方言（TTGIR），在 `include/triton/Dialect/TritonGPU/IR/`；转换 pass，在 `lib/Conversion/`；变换 pass，在 `lib/Dialect/*/Transforms/` |
| 后端抽象层 | `triton.backends.compiler.BaseBackend`，抽象的后端接口；`triton.backends.driver.DriverBase`，设备驱动的抽象 |
| 代码生成层 | LLVM IR，通用中间表示；NVPTX 后端，把 LLVM IR 变成 PTX；`ptxas`，把 PTX 变成 CUBIN |

这些模块之间的调用关系是这样的。`triton.language` 定义的 kernel 经 `triton.runtime.jit` 触发编译，由 `triton.compiler.code_generator` 生成 TTIR。`compile` 把 Python 函数封装成 `ASTSource`；IR 依次经过 Triton 方言、转换 pass（`lib/Conversion/`）、TritonGPU 方言、变换 pass（`lib/Dialect/*/Transforms/`），再经转换 pass 得到 LLVM IR，最后由 NVPTX 后端和 `ptxas` 生成 CUBIN。`compile` 同时使用 `CacheManager` 管理缓存，并通过 `BaseBackend` 和 `DriverBase` 对接具体硬件的后端和驱动。多后端的架构见 [02-导论-编译器架构与多后端适配](02-导论-编译器架构与多后端适配.md)，下面只看 `compile` 直接用到的几个数据结构。

### `ASTSource`：编译的起点

`triton/python/triton/compiler/compiler.py` 第 52–65 行定义的 `ASTSource` 封装了用户写的 Python kernel：

```python
class ASTSource:
    def __init__(self, fn, signature, constexprs=None, attrs=None):
        self.fn = fn              # 用户写的 Python 函数（带 @triton.jit 装饰器）
        self.language = Language.TRITON  # 标识为 Triton 语言
        self.ext = "ttir"         # 初始 IR 扩展名
        self.name = fn.__name__   # kernel 名称
        self.signature = signature  # 参数类型签名
        self.constants = dict()    # 编译期常量
        self.attrs = attrs or dict()  # 额外属性
```

它有两个核心方法。`hash()`（第 71–76 行）生成缓存键的 SHA-256 哈希，包含源码的哈希、参数签名和常量的值。`make_ir()`（第 78–81 行）调用 `code_generator.ast_to_ttir()`，把 Python 函数转换成 TTIR。

### `compile()`：编译的编排

`compiler.py` 第 226 行的 `compile()` 函数是整条编译管线的调度者，流程如下：

```
compile(src, target, options) 的流程：
  1. 确定后端（`make_backend(target)`）
  2. 创建缓存管理器（`CacheManager`），检查缓存命中
  3. 调用 `src.make_ir()` 生成初始 IR（TTIR）
  4. 执行后端注册的 stages（`backend.add_stages(stages, options, language)`）：
     ttir → ttgir → llir → ptx → cubin
  5. 写回缓存，返回 `CompiledKernel` 对象
```

第 4 步里的 `stages` 是一个字典，同文件第 290–292 行是 `stages = dict()` 和与 `first_stage` 有关的代码。`stages` 的含义见第 01 章；`compile()` 本身、缓存键怎样计算、缓存什么时候失效，见 [16-JIT编译系统与缓存](16-JIT编译系统与缓存.md)。

### `GPUTarget`：目标硬件的描述

`triton/python/triton/backends/compiler.py` 第 8–14 行：

```python
@dataclass(frozen=True)
class GPUTarget:
    backend: str       # 后端标识："cuda" / "hip"
    arch: Union[int, str]  # 架构：90 (sm_90) / "gfx940"
    warp_size: int     # warp 大小：32 (NVIDIA) / 64 (AMD)
```

这个简单的数据类封装了所有影响代码生成的目标硬件信息：后端标识、架构和 warp 的大小。

### `BaseBackend`：后端必须实现的接口

`triton/python/triton/backends/compiler.py` 第 23 行到第 65 行定义了 `BaseBackend`，一个后端必须实现下面四个抽象方法：

- `add_stages()`：注册编译的 pass 流水线，把 IR 的名称映射到编译函数。
- `load_dialects()`：加载目标平台需要的 MLIR 方言。
- `parse_options()`：解析并验证编译选项，例如 `num_warps`、`num_ctas`。
- `get_module_map()`：返回与设备相关的接口实现的映射。

有了这一层抽象，Triton 可以支持 NVIDIA（CUDA）、AMD（ROCm/HIP）和 Ascend（昇腾 NPU）三个后端。

## 选择 MLIR 的理由

Triton 2.0 重写为基于 MLIR 的架构；原文所依据的 Triton 源码中，当前版本是 `__version__ = '3.7.0'`，见 `triton/python/triton/__init__.py` 第 2 行。选择 MLIR 而不是从头构建一套 IR 基础设施，有四个原因。

1. 可扩展的方言系统。MLIR 允许 Triton 定义自己的方言（TTIR、TTGIR），同时复用 MLIR 的标准方言：`arith`（算术运算）、`scf`（结构化控制流）、`math`（数学函数）。
2. 现成的 pass 基础设施。MLIR 的 `DialectConversion` 框架、Pattern Rewrite 引擎和 Pass Manager 都可以直接使用。
3. 可组合。Triton 的 IR 可以和 StableHLO、TOSA 等其他 MLIR 方言在同一个框架下协同工作，为以后的生态整合留出空间。
4. 社区和工具链。MLIR 有 LLVM 社区的支持，有成熟的调试和测试工具。

Triton 的 TableGen 定义文件（`TritonOps.td`、`TritonTypes.td`、`TritonGPUOps.td` 等）都遵循 MLIR 的 TableGen DSL 规范，操作的定义因此和 C++ 代码的生成自动保持同步。MLIR 作为编译基础设施的一般讨论见 [02-导论-编译器架构与多后端适配](02-导论-编译器架构与多后端适配.md)。

## 硬件可移植性的两个抽象层

Triton 的可移植性靠两个抽象层实现。

1. layout 系统。`ttg.blocked`、`ttg.mma`、`ttg.dot_op` 等 layout encoding 描述的是数据怎样分布在 GPU 的线程之间，而不是特定硬件的指令。同一份 TTGIR 因此可以针对 warp 大小不同的 GPU 生成正确的代码：NVIDIA 的 warp 是 32，AMD 的 warp 是 64。
2. 后端的插件接口。`triton/python/triton/backends/` 中的 `BaseBackend`、`DriverBase` 抽象类定义了后端必须实现的接口。NVIDIA、AMD 和 Ascend 三个后端只需实现这些接口，就能接入 Triton 的编译管线。

`triton/README.md` 列出的硬件支持是 NVIDIA Compute Capability 8.0 以上和 AMD ROCm 6.2 以上，CPU 后端仍在开发中。

## 小结

1. 编译器的三段式结构是理解 Triton 架构的框架：前端把 Python DSL 变成 TTIR，中端在 TTIR 和 TTGIR 上做方言转换和优化 pass，后端把 TTGIR 经 LLVM IR、PTX 变成 CUBIN。
2. GPU 编译的特殊性来自 SIMT 执行模型、多层次的内存体系和 warp 级并行的调度需求，GPU 编译器因此不能直接沿用 CPU 编译器的设计。
3. Triton 的两个核心设计是以块为编程单元和两级 IR。前者把编程单元从单个线程提到数据块，编译器可以据此推导 layout 和调度策略；后者把与硬件无关的数据流（TTIR）和硬件感知的并行执行（TTGIR）分开。
4. 在 ML 编译器生态里，Triton 比 XLA 更底层，比 TVM 更高层：它面向单个 kernel 而不是整张计算图，用隐式推导而不是显式的调度原语。在 `torch.compile` 的栈里，它是 Inductor 在 GPU 上的代码生成目标。
5. Triton 建立在 MLIR 之上，利用 MLIR 的方言系统、pass 基础设施和社区生态，并通过 layout 系统和后端抽象层做到跨 NVIDIA、AMD、Ascend 的可移植。

## 参考资料

- *Engineering a Compiler*（第三版）第 1 章，编译器概览：三段式结构、IR 的设计原则。EaC 各章同本书内容的对应见 [附录A-EngineeringACompiler对照](附录A-EngineeringACompiler对照.md)。
- Tillet, Philippe, et al. "Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations." MAPS@PLDI, 2019。论文的内容见 [00-论文导读-Triton论文讲了什么](00-论文导读-Triton论文讲了什么.md)。
- Lattner, Chris, et al. "MLIR: Scaling Compiler Infrastructure for Domain Specific Computation." CGO, 2021。
- Kirk & Hwu, *Programming Massively Parallel Processors*（第四版）第 3–5 章，GPU 体系结构基础：SIMT、内存层次、warp 调度。速查见 [附录C-GPU体系结构速查](附录C-GPU体系结构速查.md)。
- Triton 官方文档：<https://triton-lang.org>，入门教程和 API 参考。
- Triton Puzzles：<https://github.com/srush/Triton-Puzzles>，不需要 GPU 就可以交互式地学习 Triton 编程。
