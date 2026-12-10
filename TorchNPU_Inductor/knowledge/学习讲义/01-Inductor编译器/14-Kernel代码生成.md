# 14 Kernel 代码生成

调度器决定了哪些 IR 节点合并进同一个 kernel、合并后的 kernel 采用怎样的循环结构，但它交出来的仍然是一组带有循环嵌套和索引表达式的 IR 节点，本身还不能执行。本章讨论怎样把这些节点翻译成在目标硬件上执行的代码。传统编译器把 IR 树覆盖成机器指令序列，Inductor 把 IR 节点翻译成 Triton kernel（GPU）或 C++ SIMD kernel（CPU）；目标语言不同，两者做的都是模式匹配和代价优化。用编译器的术语说，调度阶段对应指令调度（instruction scheduling），本章对应的是指令选择（instruction selection）和代码发射（code emission），这是编译器后端的最后一步，也是与目标硬件关系最紧密的一步。

本章的输入是调度器输出的 `SchedulerNode`，或者融合后的 `FusedSchedulerNode`，其中包含描述计算的 IR 闭包（`LoopBody`）；输出是完整的 kernel 源代码，在 GPU 上是 Triton kernel，在 CPU 上是 C++ 循环嵌套。Inductor 的代码生成分成两部分：kernel 代码生成负责生成在设备上执行的 kernel，wrapper 代码生成负责生成宿主端的调用代码，包括内存分配、kernel 启动和数据搬运。本章讲前一部分，wrapper 的生成见 [15-Wrapper代码生成](15-Wrapper代码生成.md)。全章沿用 `relu(x + y)` 这个例子：经过 lowering（参见 [07-Lowering-从FX图到Inductor-IR](07-Lowering-从FX图到Inductor-IR.md)），它是 `add` 和 `relu` 两个 IR 节点；经过调度器的融合（参见 [09-融合策略与调度](09-融合策略与调度.md)），两个节点被放进同一个 `FusedSchedulerNode`。本章从这个 `FusedSchedulerNode` 开始，一直追踪到生成的 Triton 和 C++ 源代码。

## 14.1 指令选择的问题定义

### 树覆盖

给定一棵 IR 表达式树 $T$ 和一组指令模式 $\mathcal{P} = \{p_1, p_2, ..., p_n\}$，其中每个模式 $p_i$ 关联一个代价 $c_i$，指令选择要找出一组模式的实例化，同时满足三个条件：

1. 完备性：$T$ 的每个节点至少被一个模式覆盖。
2. 不相交性：$T$ 的每个内部节点至多被一个模式的根覆盖。
3. 最小代价：总代价 $\sum c_i$ 最小。

这本质上是一个树覆盖（tree covering）问题。*Engineering a Compiler* 第 10 章给出这个形式化定义，并讨论下面的几种算法。

以表达式树 `a[i] + b[i] * c[i]` 在 RISC-V 目标上为例，可用的指令模式和代价如下。

| 模式 | IR 子树 | 代价（延迟周期） |
|---|---|---|
| `lw` | `load(addr)` | 1 |
| `mul` | `mul(a, b)` | 3 |
| `add` | `add(a, b)` | 2 |
| `fmadd` | `add(a, mul(b, c))` | 4 |

最小代价覆盖选用 `fmadd`（代价 4），不用 `mul` 加 `add`（代价 3 + 2 = 5）。`fmadd` 把乘法和加法融合成一条流水线化的指令，省去了 `mul` 的结果写回寄存器、再由 `add` 读出这段等待。它只有一条指令，`mul` 加 `add` 则是两条，总延迟也更低。这就是最小代价覆盖在指令选择中的价值。

### 树上的匹配与 DAG 上的匹配

经典编译器把表达式组织成树，每个值恰好有一个定义。实际的 IR 里，公共子表达式让一个节点有多个使用者，表达式因此成为有向无环图（DAG）。在树上做模式匹配，算法简单，但处理不了被共享的节点；在 DAG 上做模式匹配更通用，但是 NP 难问题，实践中通常先把 DAG 分解成树再处理。Inductor 在代码生成阶段用公共子表达式消除（common subexpression elimination，CSE）维护一个缓存，对重复出现的表达式复用已有的临时变量，效果等同于在 DAG 上做增量的模式匹配。

### 重写系统

指令选择也可以建模为重写系统（rewrite system）：一组形如“IR 模式 → 目标指令”的重写规则，从 IR 树的根出发反复应用，直到所有节点都翻译成目标指令。Triton 后端的几条规则是：

```
ops.add(a, b)        →  a + b          (Triton 算术)
ops.load(buf, idx)   →  tl.load(ptr + idx, mask=...)  (Triton 加载)
ops.store(buf, idx, val) → tl.store(ptr + idx, val, mask=...)
ops.reduction(dt, rt, val) → tl.reduce(val, axis, rt)
```

`OpOverrides` 类就是这些重写规则的实现载体：`TritonOverrides` 把每个 `ops.xxx` 调用翻译成 Triton 表达式，`CppOverrides` 把它翻译成 C++ 表达式。

### 三种经典算法

**最大匹配（Maximal Munch）**是自顶向下的贪心算法，每一步选择能匹配当前节点的最大（最深）模式，然后递归处理尚未被覆盖的子节点。它简单，复杂度是 $O(n)$，但不保证全局最优，因为贪心的选择可能错过更好的整体覆盖。这种算法常用于快速原型和 JIT 编译器。Inductor 不使用它。

**动态规划**自底向上计算每棵子树的最小代价覆盖，状态是 $cost(v, t)$，表示以节点 $v$ 为根、翻译成类型 $t$ 的最小代价，并利用最优子结构保证全局最优。复杂度是 $O(n \times \|patterns\| \times \|types\|^k)$。GCC 和 LLVM 的指令选择阶段使用这种方法。Inductor 也不使用它。

**树文法（tree grammar）**把指令选择归为形式语言理论中的最小代价推导问题：每条指令对应一条产生式规则，例如 `reg → add(reg, reg)` 的代价为 1，最优的指令选择等价于寻找代价最小的推导。Inductor 的 `OpOverrides` 方法分派可以类比为一种退化的树文法匹配，每个 `ops.xxx` 方法就是一条产生式规则。不同之处在于 Inductor 不做代价比较，而是通过硬编码的模式映射直接选定目标代码。

## 14.2 Inductor 的指令选择是代码模板选择

传统编译器与 Inductor 的指令选择在六个维度上不同：

| 维度 | 传统编译器（GCC/LLVM） | Inductor |
|---|---|---|
| 输入 | LLVM IR / GIMPLE | Inductor IR（`LoopBody` FX Graph） |
| 目标 | x86/ARM/RISC-V 汇编 | Triton Python / C++ 源代码 |
| 粒度 | 单条机器指令 | 一行高级语言语句 |
| 模式库 | 架构描述文件（`.td`） | `OpOverrides` 类的方法 |
| 优化目标 | 最小指令数/延迟 | 最小化 kernel 启动数、最大化并行度 |
| 代价模型 | 指令延迟表 | Triton 自动调优（autotuning）/ CPU 向量化宽度 |

关键的区别在于“指令”的含义。传统编译器的指令是处理器直接执行的二进制操作，Inductor 的指令是高级语言（Triton 或 C++）里的表达式和语句。因此 Inductor 的指令选择更接近代码模板选择：每种 IR 操作对应一个目标语言的代码模板，选哪个模板取决于数据类型、设备特性和启发式策略。

代码模板的匹配发生在 `OpOverrides` 的方法分派里。`CSEProxy` 是代码生成的入口，它遇到一个 `ops.xxx()` 调用时，通过 Python 的方法解析顺序（MRO）把调用分派到对应的 `OpOverrides` 子类方法：

```
IR ops 调用 → CSEProxy.__getattr__ → OpOverrides 子类方法 → 生成目标代码字符串
```

这是一个基于方法分派的逐节点模式匹配器：每个 `ops.xxx` 方法就是一条指令模板，方法体里的字符串拼接就是指令发射。`OpOverrides` 的继承结构和 `V.ops` 安装 handler 的机制见 [04-基础设施-Virtualized与Handler协议](04-基础设施-Virtualized与Handler协议.md)。

### 与 XLA、TVM 的对比

| 维度 | Inductor（Triton） | XLA（MLIR-HLO） | TVM |
|---|---|---|---|
| IR | FX Graph → Inductor IR | HLO → MHLO | Relay IR |
| 指令选择 | `OpOverrides` 方法分派 | PatternRewrite（MLIR 方言） | Tensor Expression 匹配 |
| 目标 | Triton → MLIR → PTX | MHLO → LMHLO → LLVM → PTX | TE → LLVM / CUDA |
| 调度 | Python 级的调度器 | MLIR pass 流水线 | Schedule 原语 |
| autotuning | Triton autotune | XLA 编译器内部 | TVM AutoTVM/Ansor |
| 开发语言 | Python（全栈） | C++ / MLIR | Python + C++ |

XLA 的代码生成路径更长（HLO → MHLO → Linalg → LLVM → PTX），每一层都是独立的 MLIR 方言 pass。TVM 用 Tensor Expression 语言描述计算，通过 schedule 原语控制优化。Inductor 选择的路径更直接：从 Python 到 Triton kernel，跳过了多层 IR 转换。

## 14.3 两个后端各生成什么语言

### GPU 后端生成 Triton

先回顾 CUDA 与 Triton 的执行模型。CUDA 的执行层次是 Grid → Block → Warp（32 个线程）→ Thread，内存层次是 Global Memory（HBM）→ L2 Cache → Shared Memory → Registers。Triton 把编程抽象提到 block 一级：程序员以 `tl.program_id()` 标识的 program 为单位编程，不需要手动管理线程索引和同步，Triton 编译器自动把 block 级的操作映射到硬件线程。它的编译路径是 Python → MLIR → LLVM IR → PTX → Cubin。这种 block 级的抽象是 Inductor 选择 Triton 的主要原因：由编译器自动完成的映射，比在代码生成器里手动管理线程更适合生成代码。

Inductor 不直接生成 CUDA 或 PTX，理由有四条：

1. 抽象层次：Triton 的 block 级编程让 Inductor 不必处理线程级的索引和同步。
2. 可移植性：Triton 同时支持 NVIDIA GPU 和 AMD GPU（ROCm），一份代码可以用于多种设备。
3. 优化空间：基于 MLIR 的 Triton 编译器可以做指令调度、寄存器分配等额外的底层优化。
4. 开发效率：Python 语法的 Triton 代码比手写 PTX 更容易调试和维护。

直接生成 PTX 或 Cubin 有三个问题：PTX 是 NVIDIA 的专有格式，不可移植；寄存器分配、指令调度等底层优化需要大量的工程投入；调试非常困难。

### CPU 后端生成 C++

SIMD（Single Instruction Multiple Data）让一条指令同时处理多个数据元素。现代 CPU 支持 SSE（128 位，4 个 float）、AVX/AVX2（256 位，8 个 float）、AVX-512（512 位，16 个 float）和 NEON（ARM，128 位）。

关于 C++ 后端怎样向量化，两份原始材料的侧重不同。编译器视角教程的描述是：Inductor 的 C++ 后端不手动使用 SIMD intrinsics（例如 `_mm256_add_ps`），而是生成标准的 C++ 循环代码（例如 `out[i] = a[i] + b[i]`）；`cpp_builder` 模块检测当前 CPU 支持的 ISA 级别，编译时由 GCC 或 Clang 的自动向量化（`-O3 -march=native`）把标量循环转换成 SIMD 指令。这样避免了手动 intrinsics 的可移植性问题，性能仍然接近手写的 SIMD 代码。核心类剖析则给出了 `CppVecKernel`（见 14.9 节），它生成 `at::vec::Vectorized<float>` 这类向量类型的代码，向量化由 Inductor 在生成代码时完成。两种描述给出的代码里都没有直接出现 intrinsics，差别在于向量化是留给 C++ 编译器做，还是由 Inductor 显式写出。

Inductor 的 CPU 后端选择生成 C++ 而不是 LLVM IR，理由有四条：

1. 部署依赖：C++ 代码只需要标准库和编译器，不需要 LLVM 运行时。
2. 对 AOTInductor 友好：C++ wrapper 可以直接编译成 `.so` 文件部署。
3. SIMD intrinsics 已经足够：x86 AVX 和 ARM NEON 的 intrinsics 提供了接近手写汇编的性能。
4. 编译速度：拼接 C++ 字符串比构建 LLVM IR 快得多。

### Triton 源码之后的编译

Inductor 生成的 Triton kernel 源代码通过 `async_compile.triton()` 提交给 Triton 编译器，之后的路径是：

```
Triton Python 源代码
  → triton.compile() (前端解析)
    → Triton IR (TTIR, Triton dialect)
      → Triton GPU IR (TTGIR, 添加 GPU 特定优化)
        → MLIR → LLVM IR (底层 IR)
          → PTX (NVIDIA 并行线程执行)
            → Cubin (GPU 二进制)
```

`_emit_kernel_to_wrapper`（`torch/_inductor/codegen/triton.py:6502`）把生成的源代码提交给异步编译：

```python
compile_wrapper.writeline(f"async_compile.triton({subs_name!r}, '''")
compile_wrapper.splice(src_code, strip=True)
compile_wrapper.writeline(f"''', device_str='{current_device.type}')")
```

Triton 编译器内部各阶段的细节见 [../04-Triton编译器/01-导论-kernel全流程.md](../04-Triton编译器/01-导论-kernel全流程.md)。

AOTInductor 为部署场景生成纯 C++ 的 wrapper 代码，不依赖 Python 运行时，对应的源码在 `cpp_wrapper_gpu.py` 和 `cpp_wrapper_cpu.py`。它与 Python wrapper 的区别有三处：用 `at::Tensor` 代替 Python tensor，kernel 启动使用 C API（`cudaLaunchKernel`），内存分配使用 `at::empty_strided`。wrapper 的生成见 [15-Wrapper代码生成](15-Wrapper代码生成.md)。

## 14.4 代码生成的组织方式

Inductor 的代码生成遵循调度与生成分开的模式：

```
Scheduler (调度器)
  → TritonScheduling / CppScheduling (后端调度)
    → codegen_node() → 创建 Kernel 实例
      → Kernel.call_kernel() → 执行 IR 解释
        → OpOverrides 方法分派 → 生成目标代码
    → _emit_kernel_to_wrapper() → 写入 wrapper
```

`TritonScheduling`（源码 `triton.py:6433`）继承自 `SIMDScheduling`，负责四件事：为每个融合节点组创建 `TritonKernel` 实例；选择分块参数，即 block 大小；生成 Triton kernel 源代码；把 kernel 注册到 wrapper 中。`CppScheduling`（源码 `torch/_inductor/codegen/cpp.py:4768`）负责三件事：创建 `CppKernel` 实例；生成 C++ 循环嵌套代码；通过 `cpp_builder` 的 ISA 检测应用向量化。调度类的注册由 `register_backend_for_device`（`torch/_inductor/codegen/common.py:400-423`）完成，注册机制的实现见 [10-调度器代码走读-Scheduler初始化与融合过程](10-调度器代码走读-Scheduler初始化与融合过程.md) 和 [16-代码生成代码走读与调试](16-代码生成代码走读与调试.md)。

调度这一侧的类继承关系如下，`BaseScheduling` 的各个调度策略见 [09-融合策略与调度](09-融合策略与调度.md)：

```mermaid
classDiagram
    class BaseScheduling
    class SIMDScheduling {
        +codegen_node(node)
        +call_kernel(kernel_name, args)
    }
    class TritonScheduling {
        +kernel_type: TritonKernel
        +define_kernel()
        +_emit_kernel_to_wrapper()
    }
    class CppScheduling {
        +kernel_proxy_cls: CppKernelProxy
        +codegen_node(node)
        +fuse(node1, node2)
    }
    BaseScheduling <|-- SIMDScheduling
    SIMDScheduling <|-- TritonScheduling
    BaseScheduling <|-- CppScheduling
```

生成这一侧的类都从 `CodeGen` 派生。`CodeGen` 有两个直接子类：`PythonWrapperCodegen` 负责 wrapper（第 15 章），`Kernel` 负责设备端和 CPU 端的 kernel。kernel 这一侧的继承关系如下，图中的类在本章后面各节逐一讲到：

```mermaid
classDiagram
    class CodeGen {
        <<abstract>>
    }
    class Kernel~CSEVariableType~ {
        +args: KernelArgs
        +loads: IndentedBuffer
        +compute: IndentedBuffer
        +stores: IndentedBuffer
        +cse: CSE
        +load(name, index)
        +store(name, index, value)
        +store_reduction(name, index, value)
    }
    class SIMDKernel~CSEVariableType~ {
        +numels: dict
        +range_trees: list
        +body: IndentedBuffer
        +indexing_code: IndentedBuffer
        +indexing(index)
        +set_ranges(lengths)
    }
    class TritonKernel {
        +optimize_mask: bool
        +prologue: IndentedBuffer
        +block_ptr_id: count
        +helper_functions: HelperFunctions
        +indexing(index)
        +codegen_range_tree()
        +grid()
    }
    class CppKernel {
        +ranges: list
        +itervars: list
        +is_reduction: bool
        +num_threads: int
        +gen_body()
        +index_to_str(index)
    }
    CodeGen <|-- Kernel
    Kernel <|-- SIMDKernel
    SIMDKernel <|-- TritonKernel
    TritonKernel <|-- TritonSplitScanKernel
    TritonKernel <|-- TritonTemplateKernel
    Kernel <|-- CppKernel
    CppKernel <|-- CppVecKernel
    CppVecKernel <|-- CppTile2DKernel
    CppKernel <|-- CppKernelProxy
    CppKernel <|-- OuterLoopFusedKernel
```

源码行号需要先说明一下。本章的行号来自两份材料，它们对同一批类标注的行号不同，也都没有注明各自的源码版本，无法判断哪一组对应哪一个版本。对两份材料都标注了行号的类，正文使用编译器视角教程（`compiler_view_tutorial`）的行号，核心类剖析（`key_classes_analysis`）的行号列在下表中供对照；只有一份材料标注了行号的类和函数，沿用那份材料给出的行号。

| 类 | 文件 | 编译器视角教程标注的行号 | 核心类剖析标注的行号 |
|---|---|---|---|
| `Kernel` | `torch/_inductor/codegen/common.py` | 2139 | 1953 |
| `CSE` | `torch/_inductor/codegen/common.py` | 1952 | 1772 |
| `KernelArgs` | `torch/_inductor/codegen/common.py` | 1556 | 1392 |
| `TritonKernel` | `torch/_inductor/codegen/triton.py` | 2767 | 1620 |
| `CppKernel` | `torch/_inductor/codegen/cpp.py` | 2000 | 1876 |
| `TritonTemplateKernel` | `torch/_inductor/select_algorithm.py` | 480 | 294 |
| `IndentedBuffer` | `torch/_inductor/utils.py` | 1468 | 1198 |

## 14.5 `Kernel` 基类：loads、compute、stores 三段

### 为什么分成三段

以 `c = relu(a + b)` 为例，一个典型的计算 kernel 要生成三类代码：从全局内存读取 `a` 和 `b`，这是 load；计算 `a + b` 和 `relu`，这是 compute；把结果写回全局内存，这是 store。这三类操作的约束不同。load 和 store 涉及内存访问，需要处理边界检查（boundary masking）；compute 是纯计算，可以自由重排。把三类代码分放到不同的代码段里，一方面方便后续的优化，例如合并连续的 load、消除冗余的 store，另一方面代码结构也更清楚。`Kernel` 基类（`torch/_inductor/codegen/common.py:2139`）就是按这个划分组织的：

```python
class Kernel(CodeGen, Generic[CSEVariableType]):
    newvar_prefix: str = ""
    suffix: str = ""
    overrides: Optional[Callable[[], OpsHandler[Any]]] = None

    def __init__(self, args=None, increase_kernel_count=True):
        super().__init__()
        if increase_kernel_count:
            metrics.generated_kernel_count += 1
        self.args = args or KernelArgs()
        self.loads = IndentedBuffer()      # 输入读取段
        self.compute = IndentedBuffer()    # 计算段
        self.stores = IndentedBuffer()     # 输出写入段

        self.cse: CSE[CSEVariableType, Any] = CSE(self.newvar_prefix, self.suffix)
        self.must_keep_buffers: OrderedSet[str] = OrderedSet()
        self.store_buffer_names: OrderedSet[str] = OrderedSet()
        self._load_mask: Optional[str] = None
        self._load_other: Union[None, int, float] = None
        self.current_node: Optional[SchedulerNode] = None
        self.removed_buffers: OrderedSet[str] = OrderedSet()
        self.inplace_update_buffers: dict[str, str] = {}
        self.min_elem_per_thread = 1
        self.kernel_name: Optional[str] = None
```

`Kernel` 是所有 kernel 代码生成的基类。它带有泛型参数 `CSEVariableType`，不同后端可以定义自己的变量类型，例如 Triton 的 `TritonCSEVariable`。`newvar_prefix` 和 `suffix` 是生成临时变量时加在赋值语句前后的字符串，由子类按目标语言的语法设置；`overrides` 指向后端的 overrides 类。`Kernel` 用三个 `IndentedBuffer` 分别积累这三类代码：

```
┌─────────────────────────────────────────────┐
│  self.loads (IndentedBuffer)                │  ← 输入读取
│    tmp0 = tl.load(x_ptr + offsets, mask=mask)│
│    tmp1 = tl.load(y_ptr + offsets, mask=mask)│
├─────────────────────────────────────────────┤
│  self.compute (IndentedBuffer)              │  ← 计算
│    tmp2 = tmp0 + tmp1                        │
│    tmp3 = tl.where(tmp2 > 0, tmp2, 0)       │
├─────────────────────────────────────────────┤
│  self.stores (IndentedBuffer)               │  ← 输出写入
│    tl.store(out_ptr + offsets, tmp3, mask=...)│
└─────────────────────────────────────────────┘
```

其余字段记录 kernel 在生成过程中的状态。`args` 是一个 `KernelArgs`，管理 kernel 的参数列表（见 14.11 节）。`cse` 是这个 kernel 的 CSE 缓存（见 14.6 节）。`current_node` 是当前正在处理的调度节点，`removed_buffers` 是被移除的 kernel 局部 buffer，`min_elem_per_thread` 是每个线程最少处理的元素数。

三个段对应 GPU kernel 的三个阶段：loads 段从全局内存读取输入数据（`tl.load` 或指针读取），compute 段执行算术运算，stores 段把结果写回全局内存（`tl.store` 或指针写入）。不同后端在这三个段里放的内容不同：

| 后端 | loads | compute | stores |
|---|---|---|---|
| Triton | `tl.load(...)` | 算术表达式 | `tl.store(...)` |
| C++ 标量 | `auto tmp0 = buf[i]` | `auto tmp1 = ...` | `out[i] = tmp1;` |
| C++ 向量 | `vec.load(buf+i)` | `vec_op(...)` | `vec.store(out+i)` |

把三类代码分开存放，给内存访问的优化留出了空间。loads 段里索引不依赖循环变量的代码可以提到循环外面；stores 段里连续的写入可以合并；CSE 在三段之间共享，跨段的公共子表达式只计算一次。

### `with` 语句：安装 handler

`Kernel` 用上下文管理器管理局部的环境：

```python
def __enter__(self) -> Self:
    super().__enter__()
    assert self.overrides
    # 1. 安装 CSEProxy + 后端 overrides 作为当前 ops handler
    self.exit_stack.enter_context(
        V.set_ops_handler(CSEProxy(self, self.overrides()))
    )
    # 2. 将自身设置为当前 kernel
    self.exit_stack.enter_context(V.set_kernel_handler(self))
    return self

def __exit__(self, exc_type, exc_val, exc_tb):
    # 清理 kernel 局部 buffer
    self.remove_kernel_local_buffers()
    super().__exit__(exc_type, exc_val, exc_tb)
```

进入 `with` 块时做两件事。第一，安装 `CSEProxy`：把 `CSEProxy(kernel, backend_overrides)` 推入 `V.ops` 的 handler 栈，此后所有 `V.ops.load()`、`V.ops.add()` 调用都先经过 `CSEProxy`，它在缓存命中时直接返回已有的变量，未命中时委托后端的 overrides 生成实际代码。第二，把自己设置为当前 kernel：推入 `V.kernel`，这样在任何嵌套调用里都能访问当前 kernel 的状态，例如 `cse`、`args` 和 `range_trees`。离开 `with` 块时执行 `remove_kernel_local_buffers()`：如果一个 buffer 在当前 kernel 内被创建，最后一次使用也在当前 kernel 内，它就可以被安全地移除，不需要作为这个 kernel 的输出参数传递。这相当于传统编译器在进入基本块时设置活跃变量集合、离开时清理不再活跃的值。`__enter__` 和 `__exit__` 通过 `exit_stack` 保证 handler 栈正确恢复，即使块内的代码抛出异常。`V.set_ops_handler` 和 `V.set_kernel_handler` 的工作方式见 [04-基础设施-Virtualized与Handler协议](04-基础设施-Virtualized与Handler协议.md)。

典型的使用方式如下：

```python
with TritonKernel(tiling, features=features) as kernel:
    # 此时 V.ops = CSEProxy(TritonKernelOverrides())
    # V.kernel = kernel
    # IR 闭包执行，所有 ops 调用经过 CSEProxy → TritonKernelOverrides
    for node in fused_nodes:
        node.codegen()
# 离开时 V.ops 和 V.kernel 自动恢复
```

### 子类必须实现的方法

`Kernel` 定义了一组必须由子类实现的方法：

```python
def load(self, name: str, index: sympy.Expr) -> CSEVariable:
    raise NotImplementedError

def store(self, name: str, index: sympy.Expr, value: CSEVariable, mode=None) -> None:
    raise NotImplementedError

def store_reduction(self, name: str, index: sympy.Expr, value: CSEVariable) -> None:
    raise NotImplementedError

def reduction(self, dtype, src_dtype, reduction_type, value) -> CSEVariable:
    raise NotImplementedError

def scan(self, dtypes, combine_fn, values) -> tuple[CSEVariable, ...]:
    raise NotImplementedError

def var_ranges(self) -> dict[sympy.Symbol, sympy.Expr]:
    raise NotImplementedError

def index_to_str(self, index: sympy.Expr) -> str:
    raise NotImplementedError
```

这些方法构成了 kernel 代码生成的核心接口。`load` 和 `store` 负责内存访问，`reduction` 和 `scan` 处理规约和前缀扫描这两种特殊的模式，`var_ranges` 返回循环变量的范围映射。不同后端根据自己的硬件特性提供不同的实现。

### `swap_buffers`：临时切换输出 buffer

```python
@contextlib.contextmanager
def swap_buffers(self, lb, cb=None, sb=None):
    if cb is None:
        cb = lb
    if disallow_stores := sb is None:
        sb = IndentedBuffer()
    # 保存当前 buffer
    loads, compute, stores, cse = self.loads, self.compute, self.stores, self.cse
    # 切换到临时 buffer
    self.loads, self.compute, self.stores = lb, cb, sb
    self.cse = cse.scoped_copy()  # CSE 使用作用域副本
    try:
        yield
    finally:
        # 恢复原始 buffer
        self.loads, self.compute, self.stores = loads, compute, stores
        self.cse = cse
        if disallow_stores:
            assert not sb, "unexpected store inside swap_buffers"
```

`swap_buffers` 用来在特定场景下临时重定向代码的输出。例如处理规约时，规约循环体内的 load 和 compute 要写进临时 buffer，不能直接写进主 buffer。调用时把 `lb` 作为临时的 loads 段；如果不传 `cb`，compute 也写进 `lb`；如果不传 `sb`，函数新建一个空 buffer，并在退出时断言它仍然为空，也就是不允许在这段代码里 store。`cse.scoped_copy()` 让临时作用域有自己的 CSE 缓存副本，其中的缓存项不会进入主作用域。这个机制相当于传统编译器里的临时代码 buffer：在循环展开、条件分支这样的复杂控制流里，先收集局部的代码片段，到合适的时机再拼接进主输出。

### 生命周期、输入和输出

`Kernel` 对象在 `SIMDScheduling.codegen_node()` 中创建，先后经历三个阶段：`__init__` 初始化三个段的 buffer；`call_kernel()` 驱动 IR 解释，由 `CSEProxy` 分派到 `OpOverrides`；`codegen_body()` 把三段合并成完整的 kernel 函数。它的输入是 `SchedulerNode` 或 `FusedSchedulerNode`，其中的 IR 闭包（`LoopBody`）描述要执行的计算；输出是完整的 kernel 源代码字符串（Triton Python 或 C++），包含函数签名、参数声明和计算逻辑。

## 14.6 CSE、CSEProxy 与 CSEVariable

`Kernel` 的 `cse` 字段是一个 `CSE` 对象，`with` 语句安装的 handler 是 `CSEProxy`，两者配合完成 kernel 内的公共子表达式消除，它们交给后续操作使用的是 `CSEVariable`。Triton 和 C++ 两个后端共用这套机制。这几个类在 handler 体系里的位置见 [04-基础设施-Virtualized与Handler协议](04-基础设施-Virtualized与Handler协议.md)。

### CSE 的三个缓存

CSE（`torch/_inductor/codegen/common.py:1952`）避免为相同的计算生成重复的代码，是代码生成阶段主要的优化。每个 `Kernel` 有自己的 `CSE`，后者维护三个缓存：

```python
class CSE(Generic[CSEVariableType, AugmentedKeyT]):
    def __init__(self, prefix="", suffix="", name_prefix="tmp", ...):
        self._cache: MutableMapping[AugmentedKeyT, CSEVariableType] = {}
        self.store_cache: MutableMapping[str, CSEVariableType] = {}
        self.reduction_cache: MutableMapping[ReductionCacheKey, CSEVariableType] = {}
        self.iter_buffer_ids: itertools.count[int] = itertools.count()
        self.varname_map: dict[str, CSEVariableType] = {}
```

`_cache` 是表达式缓存，用来发现重复的计算表达式。它相当于传统编译器里的值编号表（value numbering table）：表达式的字符串表示 `str(expr)` 是键，已经生成的 `CSEVariable` 是值，同样的表达式再次出现时直接复用已分配的变量名。缓存键用字符串而不用 AST 节点，原因有三点：Python 的字符串比较虽然是 O(n)，但常数因子很小；这样避免了 AST 节点的 hash 冲突问题；做法简单直接，适合 Inductor 的代码生成场景。核心类剖析的追踪示例把这个键记为操作名加参数的元组，例如 `("add", "tmp0", "tmp1")`，查缓存的过程如下：

```
第一次：ops.add(a, b)
  → 缓存未命中
  → 生成 "tmp0 = a + b"
  → 缓存：("add", "tmp_in0", "tmp_in1") → CSEVariable("tmp0")

第二次：ops.add(a, b)  （相同参数）
  → 缓存命中！直接返回 CSEVariable("tmp0")
  → 不生成任何代码
```

`store_cache` 是存储缓存，记录每个 buffer 最近一次被写入的值，用来消除紧随其后的冗余 load：

```
ops.store("buf", idx, val) → store_cache["buf"] = val

ops.load("buf", idx) → 检查 store_cache["buf"]
  → 如果命中：直接返回 val，不生成 tl.load
  → 如果未命中：正常生成 tl.load
```

这个优化在融合 kernel 里效果最明显：前一个节点 store 的结果直接作为后一个节点 load 的输入，不需要经过全局内存中转。14.8 节的追踪例子里，`relu` 节点对 `buf_add` 的 load 就是这样省掉的。

`reduction_cache` 是规约缓存，避免对相同的规约操作生成重复的代码。`varname_map` 从变量名查到对应的 `CSEVariable`，14.8 节的 `indexing` 方法在处理间接索引时用它取源变量的 mask 信息。

### `generate`：生成或复用变量

`CSE` 的入口是 `generate`（`common.py:2023`），它既查缓存，也负责分配变量：

```python
def generate(self, buffer, expr, *, bounds=..., write=True, assignment=True, ...):
    if isinstance(expr, CSEVariable):
        expr.use_count += 1
        return expr  # 已有变量，直接复用

    cache_key = str(expr)
    var = self.try_get(cache_key)
    if not var:
        var = self.newvar(bounds, dtype, shape)  # 创建新临时变量
        self.put(cache_key, var)
        if write:
            buffer.writeline(f"{self.prefix}{var} = {expr}{self.suffix}")
    else:
        var.use_count += 1  # 缓存命中，复用已有变量
    return var
```

如果传入的 `expr` 已经是一个 `CSEVariable`，方法只把它的 `use_count` 加一并返回。否则以表达式的字符串为键查 `_cache`：未命中时新建一个临时变量，登记到缓存里，并在 `write` 为真时向目标 buffer 写一行赋值语句，赋值语句前后的字符串由 `prefix` 和 `suffix` 决定；命中时把已有变量的 `use_count` 加一后返回。所以 `CSE.generate()` 同时是表达式缓存和变量分配器：每个新表达式得到唯一的临时变量名，重复的表达式自动复用已有的变量，这相当于运行时的值编号。

核心类剖析给出的版本省去了查缓存的步骤，从中可以看到新变量是怎样产生和写入的：

```python
def generate(self, buffer, value, bounds=None, dtype=None):
    # 将 value 包装为 CSEVariable
    var_name = f"{self.name_prefix}{next(self.iter_buffer_ids)}"
    var = V.kernel.create_cse_var(var_name, bounds, dtype)

    # 写入目标 buffer
    buffer.writeline(
        DeferredLine(name, f"{self.prefix}{var_name} = {value}{self.suffix}")
    )

    # 增加使用计数
    var.use_count += 1
    return var
```

变量名由 `name_prefix` 和一个递增的计数器拼成，默认前缀是 `tmp`，所以生成的变量依次叫 `tmp0`、`tmp1`、`tmp2`。变量通过 `V.kernel.create_cse_var` 创建，由当前 kernel 决定变量的具体类型。写入 buffer 的是 `DeferredLine` 对象，不是直接的字符串。

### `invalidate`：循环边界上的缓存失效

```python
def invalidate(self, keep_vars):
    # 清除不包含在 keep_vars 中的 store_cache 条目
    for name, tmp in [*self.store_cache.items()]:
        if tmp not in keep_vars:
            del self.store_cache[name]
    # 清除表达式缓存
    if keep_vars:
        self._cache = {k: v for k, v in self._cache.items() if v in keep_vars}
    else:
        self._cache = {}
```

在规约循环里，每次迭代都会改变规约变量的值，前一次迭代缓存的变量到下一次迭代可能已经失效。因此在循环边界上必须让 CSE 缓存失效，只保留跨迭代仍然有效的变量，也就是规约的累加器。`invalidate` 的参数 `keep_vars` 是要保留的变量集合：`store_cache` 里值不在集合中的条目被删除，`_cache` 只保留值在集合中的条目，`keep_vars` 为空时整个 `_cache` 被清空。

### `CSEProxy`：先查 CSE，再委托后端 overrides

`CSEProxy`（`torch/_inductor/codegen/common.py:2375`）是一个 `OpsHandler`，它拦截所有 `V.ops` 调用，先尝试 CSE，未命中时委托后端的 overrides：

```python
class CSEProxy(DefaultHandler):
    def __init__(self, kernel, parent_handler):
        self.vr_analysis = ValueRangeAnalysis()
        self.kernel = kernel
        self.parent_handler = parent_handler  # 后端 overrides（如 TritonKernelOverrides）

    def _default(self, name, args, kwargs):
        # 1. 计算值域
        bounds = self._bound_variable(name, *args, **kwargs)
        # 2. 调用后端 overrides 生成代码字符串
        value = getattr(self.parent_handler, name)(*args, **kwargs)
        # 3. 传播 dtype
        ...
        # 4. 通过 CSE 生成或缓存变量
        csevar = V.kernel.cse.generate(V.kernel.compute, v, bounds=bounds, dtype=...)
        return csevar
```

对 `V.ops.add(a, b)` 这样的一次调用，完整的链路是：

```
IR 闭包调用 V.ops.add(a, b)
  → CSEProxy._default("add", (a, b), {})
    → 检查 CSE 缓存
      → 命中：直接返回缓存的 CSEVariable
      → 未命中：
        → TritonKernelOverrides.add(a, b) → "a + b"（字符串）
        → CSE.generate(compute, "a + b") → CSEVariable("tmp2")
        → compute.writeline("tmp2 = a + b")
        → 缓存 ("add", a, b) → tmp2
    → 返回 CSEVariable("tmp2")
```

`_default` 分四步。先用 `ValueRangeAnalysis` 算出结果的值域（bounds）。然后调用后端 overrides 的同名方法，得到代码字符串。接着传播 dtype，这一步的代码在上面的节选里省略了，第 4 步传入的 `v` 应当是在这一步得到的表达式。最后调用当前 kernel 的 `cse.generate`，把表达式写进 compute 段，得到一个 `CSEVariable` 并返回。

### `CSEVariable`：在代码生成过程中传递的变量

`CSEVariable`（`torch/_inductor/codegen/common.py:1725`）的定义如下：

```python
class CSEVariable:
    def __init__(self, name, bounds, dtype=None):
        self.name = name              # 变量名（如 "tmp0"）
        self.bounds = bounds          # 值域范围（ValueRanges）
        self.use_count = 1            # 被引用次数
        self.dtype = dtype            # 数据类型（torch.float32 等）
```

IR 闭包里每一次 `ops.xxx()` 调用都返回一个 `CSEVariable`，后续的操作用它作为输入，所以它是代码生成阶段在各步骤之间传递的对象。`use_count` 记录变量被引用的次数，可用于死代码消除。不同后端可以扩展 `CSEVariable`：`TritonCSEVariable` 添加了 `mask_vars` 属性，记录该变量依赖的 mask 变量集合；`CppCSEVariable` 添加了 `is_vec` 属性，标记变量是否是向量类型。

## 14.7 `SIMDKernel`：展平索引与 range tree

### 展平索引

`Kernel` 定义了三段式的代码组织，但不涉及怎样遍历数据。GPU 后端和使用 SIMD 的后端遍历数据的方式是相似的：把多维张量展平成一维的索引空间，每个线程（或 SIMD lane）处理索引空间里一段连续的区域。这部分共性被抽象成 `SIMDKernel`（`torch/_inductor/codegen/simd.py:371`）：

```python
class SIMDKernel(Kernel[CSEVariableType], Generic[CSEVariableType]):
    """
    Common base class for Triton/Halide codegen which both use
    flattened indexing rather than loop nests.
    """
```

`SIMDKernel` 是 `TritonKernel` 的直接父类，也是所有使用展平索引、不用循环嵌套的 kernel 的共同基类。

CPU 后端的 `CppKernel` 用嵌套循环遍历多维张量：

```cpp
for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++)
        out[i * N + j] = x[i * N + j] + y[i * N + j];
```

GPU 后端不用循环嵌套。它把所有维度展平成一维索引空间，每个 GPU 线程块处理索引空间里的一段连续区域：

```python
# Triton kernel 中
pid = tl.program_id(0)             # 当前线程块的 ID
offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)  # 该线程块处理的索引
mask = offsets < N                   # 边界检查
x = tl.load(x_ptr + offsets, mask=mask)   # 读取
```

对于一个 `[M, N]` 的二维张量，逻辑上的 `(i, j)` 坐标被映射成扁平索引 `i * N + j`，GPU 直接在扁平索引空间上并行。这种展平不是简单的 reshape，它要正确处理 stride、padding 和非连续的张量。`SIMDKernel` 的索引简化逻辑负责把复杂的索引表达式化简成高效的扁平地址。

### range tree：迭代域的层次表示

range tree 是 `SIMDKernel` 的核心数据结构，表示 kernel 的迭代域，由 `construct_range_trees`（`simd.py:522-575`）构建。构造函数里与它有关的代码是：

```python
def __init__(self, tiling, features, pid_cache=None, ...):
    ...
    self.numels = {
        prefix: V.graph.sizevars.simplify(val) for prefix, val in tiling.items()
    }
    self.range_trees: list[IterationRangesRoot] = []
    self.range_tree_nodes: dict[sympy.Symbol, IterationRangesEntry] = {}
    ...
    self.initialize_range_tree(pid_cache)
```

`numels` 是每个前缀维度对应的元素数量，构造时经过 `V.graph.sizevars` 化简。逐元素（pointwise）kernel 通常只有一个 `x` 维度；规约 kernel 除了非规约的 `x` 维度，还有规约维度 `r0_`。每棵 range tree 的顶层是一个 `IterationRangesRoot`：

```
IterationRangesRoot (顶层)
  ├── prefix: "x"         (维度标识)
  ├── numel: M * N        (该维度的元素数)
  ├── index: 0            (对应 tl.program_id 的哪个维度)
  ├── is_loop: False      (pointwise) / True (规约中的规约维度)
  └── children: IterationRangesEntry (子节点，更细粒度的索引)
```

每个 range tree 对应一个 GPU 维度：

| range tree 的前缀 | GPU 网格维度 | 含义 |
|---|---|---|
| `x` | `tl.program_id(0)` | 第一个空间维度 |
| `y` | `tl.program_id(1)` | 第二个空间维度 |
| `z` | `tl.program_id(2)` | 第三个空间维度 |
| `r0_` | 规约循环 | 规约维度 |

### 与 Triton 编程模型的对应关系

`SIMDKernel` 的概念与 Triton 的编程模型有直接的对应关系：

```
SIMDKernel 概念          →    Triton 概念
───────────────────           ────────────────
range_tree["x"]          →    tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)
range_tree["r0_"]        →    for roffset in range(0, r0_numel, R0BLOCK):
numel["x"]               →    grid 大小（grid[0] = ceil(xnumel / XBLOCK)）
load(name, flat_index)   →    tl.load(ptr + index, mask=mask)
store(name, flat_index)  →    tl.store(ptr + index, value, mask=mask)
```

这个对应关系在 `SIMDKernel` 的子类里实现。`SIMDKernel` 提供索引简化和 range tree 管理的基础设施，具体的 `tl.load()`、`tl.store()` 调用由 `TritonKernel` 的 overrides 生成。迭代空间、分块和扁平索引的进一步讨论见 [11-Tiling专题](11-Tiling专题.md)。

### `var_ranges`：循环变量的值域

```python
def var_ranges(self) -> dict[sympy.Symbol, sympy.Expr]:
    return dict(
        itertools.chain.from_iterable(
            tree.var_ranges.items() for tree in self.range_trees
        )
    )
```

`var_ranges` 把所有 range tree 的 `var_ranges` 合并起来，返回一个从循环变量符号到其值域的映射。这个映射用在两个地方：一是索引简化，把多维的索引表达式化简成扁平索引；二是值域分析，为 CSE 和边界检查提供符号范围信息。例如对于一个 `[M, N]` 的 kernel，`var_ranges` 可能返回 `{x0: M*N}`（展平之后），也可能返回 `{i: M, j: N}`（保留了多维度结构时）。

## 14.8 Triton 路径：`TritonKernel`

### 类的定义

`TritonKernel`（`torch/_inductor/codegen/triton.py:2767`）直接继承 `SIMDKernel`，负责生成在 GPU 上运行的 Triton kernel 代码：

```python
class TritonKernel(SIMDKernel[TritonCSEVariable]):
    overrides = TritonKernelOverrides  # 后端 overrides 绑定
    kexpr: Callable[[sympy.Expr], str] = texpr  # 表达式序列化
    allow_block_ptr = True  # 允许使用 Triton block pointer 优化
```

`kexpr` 指向 Triton 的表达式打印机 `texpr`，把 SymPy 表达式转成 Triton 的表达式字符串，其中整除的打印在 `TritonPrinter._print_FloorDiv`（`triton.py:855-864`）。它的继承关系是：

```
Kernel[CSEVariable]
  └── SIMDKernel[CSEVariable]
        └── TritonKernel
              ├── TritonSplitScanKernel  (前缀扫描)
              └── TritonTemplateKernel   (模板 kernel)
```

在 `SIMDKernel` 的基础上，`TritonKernel` 增加了这些内容：Triton 特有的代码生成模式（`tl.load`、`tl.store`、`tl.where`）；指针管理和指针算术；边界 mask 的生成；autotuning 配置的支持；规约循环的模式；block pointer（块指针）优化。

### 初始化

```python
def __init__(self, tiling, min_elem_per_thread=0, optimize_mask=True,
             fixed_config=None, hint_override=None, is_combo_kernel=False, **kwargs):
    self.optimize_mask = optimize_mask
    self.fixed_config = fixed_config
    super().__init__(tiling, **kwargs)       # 调用 SIMDKernel.__init__

    # Triton 特有的数据结构
    self.cse = TritonCSE(self.newvar_prefix, self.suffix)  # Triton 专用 CSE
    self.prologue: IndentedBuffer = IndentedBuffer()
    self.post_loop_combine = IndentedBuffer()   # 规约后的 combine 代码
    self.post_loop_store = IndentedBuffer()     # 规约后的 store 代码
    self.outside_loop_vars = OrderedSet()       # 规约循环外可见的变量
    self.min_elem_per_thread = min_elem_per_thread
    self.block_ptr_id = itertools.count()       # block pointer ID 生成器
    self.helper_functions = HelperFunctions()   # 辅助函数收集器
    self.autotune_hints = OrderedSet()          # autotuning 提示
    self.triton_meta = None                     # Triton 元数据

    # 根据 kernel 类型生成初始化代码
    if self.inside_reduction:
        self.codegen_reduction_numels(self.body)  # 规约维度初始化
    if self.cooperative_reduction:
        self.init_cooperative_reduction()          # 协作规约初始化
    self.codegen_range_tree()                      # Range tree 代码生成
    if self.cooperative_reduction:
        self.init_cooperative_reduction_mask()     # 规约 mask 初始化
```

初始化时先设置 `optimize_mask` 和 `fixed_config`，再调用 `SIMDKernel.__init__` 建立 `numels` 和 range tree，然后创建 Triton 特有的数据结构。最后按 kernel 的类型生成初始化代码，顺序是先处理规约维度，再建立 range tree 的索引，最后设置协作规约用的 mask。这些初始化代码写进 `self.body` 的开头，构成 kernel 的序言（prologue）。编译器视角教程把 prologue 单列成一个 `prologue` 字段，核心类剖析的描述是 prologue 的代码直接写在 `body` 的开头；两者对 prologue 内容的说明相同，都是 program id、偏移量和 mask 的计算。

主要字段的含义如下：

| 字段 | 类型 | 语义 |
|---|---|---|
| `tiling` | `dict[str, sympy.Expr]` | 分块后每个维度的 block 大小，如 `{"x": XBLOCK, "y": YBLOCK}` |
| `numels` | `dict[str, sympy.Expr]` | 每个维度的总元素数 |
| `range_trees` | `list[IterationRangesRoot]` | 迭代空间的范围树，控制索引计算 |
| `prologue` | `IndentedBuffer` | kernel 开头的初始化代码（block offset 计算） |
| `body` | `IndentedBuffer` | kernel 主体代码（loads + compute + stores） |
| `helper_functions` | `HelperFunctions` | 辅助函数定义（如 `tl.where` 的包装） |
| `optimize_mask` | `bool` | 是否优化边界 mask |
| `fixed_config` | `FixedTritonConfig \| None` | autotuning 确定的 block 配置 |
| `autotune_hints` | `OrderedSet[AutotuneHint]` | 传递给 Triton 编译器的 autotune 提示 |

初始化代码里有两个与规约有关的开关，`inside_reduction` 和 `cooperative_reduction`。`TritonKernel` 的规约有两种生成策略：持久规约（persistent reduction）和协作规约（cooperative reduction），是否启用分别由 `should_use_persistent_reduction()` 和 `should_use_cooperative_reduction()` 决定。启用协作规约时，初始化要调用 `init_cooperative_reduction()` 和 `init_cooperative_reduction_mask()`。两种策略生成的代码见 [16-代码生成代码走读与调试](16-代码生成代码走读与调试.md)。

### `TritonKernelOverrides`：kernel 内部的代码生成方法

`TritonKernelOverrides`（`torch/_inductor/codegen/triton.py:1321`）继承自 `TritonOverrides`，在 kernel 的作用域内提供具体的代码生成方法：

```python
class TritonKernelOverrides(TritonOverrides):
    """Map element-wise ops to Triton within a TritonKernel.

    Unlike TritonOverrides, these assume the code is going to be inserted into
    the body of the main triton kernel and so it may use indexing and mask
    variables which are assumed to already be defined in the current scope.
    """
```

两者的区别是：`TritonOverrides` 是独立的，不依赖任何上下文；`TritonKernelOverrides` 假定代码会被插入 `TritonKernel` 主体的中间，因此可以使用 `xoffset`、`xmask`、`XBLOCK` 这些由 `TritonKernel` 的 prologue 定义的变量。

`index_expr` 把 SymPy 索引表达式转成 Triton 变量：

```python
@classmethod
def index_expr(cls, expr, dtype):
    indexing = V.kernel.indexing(expr, block_ptr=False)
    assert isinstance(indexing, IndexingOptions)
    # 将索引表达式生成为 compute 段中的 CSE 变量
    var = V.kernel.cse.generate(
        V.kernel.compute,
        indexing.index_str,
        bounds=get_bounds_index_expr(expr),
        dtype=dtype,
    )
    var.mask_vars = indexing.mask_vars
    return var
```

它先调用当前 kernel 的 `indexing` 得到 `IndexingOptions`，再把其中的索引字符串作为表达式交给 CSE，在 compute 段生成一个变量，最后把索引依赖的 mask 变量集合记到 `var.mask_vars` 上。

`masked` 负责 mask 下的条件执行：

```python
@staticmethod
def masked(mask, body, other):
    # 如果是 tl.load + mask + other 值，可以合并到 tl.load 中
    # 否则使用 tl.where 进行条件选择
    ...
```

如果这段代码是带 mask 和 `other` 值的 `tl.load`，mask 直接合并进 `tl.load` 的参数；否则用 `tl.where` 做条件选择。

### 代码生成的四个步骤

`TritonScheduling` 为每个融合节点组创建 `TritonKernel`，再驱动它生成代码。核心类剖析把这个过程概括为 `TritonScheduling` 调用 `TritonKernel.codegen()`；编译器视角教程给出的调用序列是 `codegen_node()`、`call_kernel()`、`codegen_body()` 和 `codegen_kernel()`，下面按后者展开。参与这个过程的四个对象和它们之间的调用关系如下：

```mermaid
sequenceDiagram
    participant S as TritonScheduling
    participant K as TritonKernel
    participant P as CSEProxy
    participant O as TritonKernelOverrides
    S->>K: 创建 TritonKernel(tiling, features)
    K->>K: 初始化 range tree 和 prologue
    S->>K: call_kernel(kernel_name, node_schedule)
    loop 对每个融合进来的节点
        K->>P: 设置当前节点，执行它的 IR 闭包
        P->>K: load / store 由 kernel 处理，写入 loads / stores 段
        P->>O: 算术运算交给 overrides，得到表达式字符串
        P->>K: CSE.generate 写入 compute 段
    end
    K->>K: codegen_body() 拼接三段
    K->>S: codegen_kernel() 返回完整 kernel 源代码
    S->>S: _emit_kernel_to_wrapper() 写入 wrapper
```

**第一步：创建 kernel 并进入上下文。**

```python
kernel = TritonKernel(tiling, features=features)
with kernel:  # 安装 CSEProxy + TritonKernelOverrides
    ...
```

进入 `with` 块后，`V.ops` 是 `CSEProxy(TritonKernelOverrides())`，`V.kernel` 是这个 kernel。

**第二步：生成 prologue。** Triton kernel 的 prologue 包含四项内容：线程块索引 `pid = tl.program_id(0)`；偏移量 `xoffset = pid * XBLOCK`；元素索引 `xindex = xoffset + tl.arange(0, XBLOCK)`；边界 mask `xmask = xindex < xnumel`。prologue 由 `codegen_range_tree` 生成：

```python
def codegen_range_tree(self):
    for tree in self.range_trees:
        if not tree.is_loop:
            self.iteration_ranges_codegen_header(tree, self.body)
        elif self.inside_reduction:
            self.body.writeline(
                f"{tree.prefix}base = {self.iteration_ranges_ranges_code(tree)}"
            )
```

对不是循环的 range tree（空间维度 `x`、`y`、`z`），它调用 `iteration_ranges_codegen_header` 写出上面这些索引和 mask；对作为循环的 range tree（规约维度），在 kernel 处于规约模式时写出循环的基址 `{prefix}base = ...`。

**第三步：执行 IR 闭包。** 调度器依次调用每个 `SchedulerNode` 的 `codegen()` 方法，后者执行它的 `LoopBody` 闭包。闭包里的 `ops.load()`、`ops.add()`、`ops.store()` 调用经 `CSEProxy` 分发到 `TritonKernelOverrides`，生成 Triton 代码。各类操作的去向如下：

| IR 操作 | 处理的方法 | 生成的代码 | 写入的段 |
|---|---|---|---|
| load | kernel 的 `load()` | `tl.load(ptr + idx, mask=mask, other=0)` | loads |
| 算术运算 | `TritonKernelOverrides` 的对应方法 | `tmp = expression`，如 `tmp0 + tmp1` | compute |
| store | kernel 的 `store()` | `tl.store(ptr + idx, val, mask=mask)` | stores |
| 规约 | `TritonOverrides.reduction` | `tl.reduce(val, axis, reduce_type)` | compute 或 stores |

load 和 store 是内存访问，由 kernel 自己的 `load()` 和 `store()` 方法处理，`TritonKernelOverrides` 没有单独的 `load` 方法。其余运算走 14.6 节讲的链路：`CSEProxy` 委托 `TritonKernelOverrides` 得到表达式字符串，再经 `CSE.generate` 写进 compute 段。

**第四步：组装最终的 kernel。** `codegen_kernel` 把 prologue 和三段代码拼成完整的函数：

```python
def codegen_kernel(self, name=None):
    code = IndentedBuffer()
    # 生成 imports
    code.splice(gen_common_triton_imports())

    # 生成函数签名
    argdefs, _, signature, _ = self.args.python_argdefs()
    # 添加 numel 参数和 BLOCK_SIZE constexpr 参数
    ...

    # 生成 @triton_heuristics 装饰器和 @triton.jit
    code.splice(heuristics_line)

    # 生成函数定义
    code.writeline(f"def {name}({', '.join(x.full_name() for x in argdefs)}):")
    with code.indent():
        self.codegen_static_numels(code)  # 静态 numel 常量
        for old, new in self.args.aliases():  # inplace 别名
            code.writeline(f"{old} = {new}")
        code.splice(self.body)  # kernel 主体

    return code.getvalue()
```

函数签名来自 `KernelArgs.python_argdefs()`（见 14.11 节）。函数体依次是静态的 numel 常量、别名赋值（`for old, new in self.args.aliases()`，为原地修改的 buffer 写出 `old = new`）和 kernel 主体。`codegen_body` 先把 prologue、loads、compute、stores 合并进 `body`，组装时再插入 `helper_functions` 收集到的辅助函数定义，加上 `@triton.jit` 装饰器，得到完整的 kernel 源码。最终输出的 Triton kernel 结构如下：

```python
import triton
import triton.language as tl
...

@triton_heuristics.pointwise(
    size_hints=[4096],
    filename=__file__,
    triton_meta={...},
    inductor_meta={...}
)
@triton.jit
def kernel_name(in_ptr0, in_ptr1, out_ptr2, xnumel, XBLOCK: tl.constexpr):
    xnumel = 4096  # 静态 numel（如果已知）
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)
    xmask = xindex < xnumel
    # --- loads 段 ---
    tmp0 = tl.load(in_ptr0 + xindex, mask=xmask)
    tmp1 = tl.load(in_ptr1 + xindex, mask=xmask)
    # --- compute 段 ---
    tmp2 = tmp0 + tmp1
    tmp3 = tl.where(tmp2 > 0, tmp2, 0)  # relu
    # --- stores 段 ---
    tl.store(out_ptr2 + xindex, tmp3, mask=xmask)
```

`TritonKernel` 的输入是一个 `FusedSchedulerNode`（包含多个 `SchedulerNode` 的融合组），以及分块配置（`tiling`）和 kernel 的特征信息。它的输出有三部分：完整的 `@triton.jit` kernel Python 源代码，autotuning 元数据，以及启动 kernel 的 wrapper 代码。

### `indexing`：计算索引和 mask

`TritonKernel` 的 `indexing`（`torch/_inductor/codegen/triton.py:1784`）负责把 SymPy 索引表达式转成 `tl.load()` 或 `tl.store()` 可以直接使用的索引和 mask：

```python
def indexing(self, index, *, copy_shape=None, dense_indexing=False,
             override_mask=None, block_ptr=False):
    """
    Compute the index and mask to pass to tl.load() or tl.store()
    """
    index = self.prepare_indexing(index)
    index_vars = index.free_symbols

    # 1. 收集需要参与的 mask 变量
    mask_vars = OrderedSet()
    for var in sorted(index_vars, key=operator.attrgetter("name")):
        if symbol_is_type(var, SymT.TMP):
            # 间接索引（indirect indexing），继承源变量的 mask
            cse_var = self.cse.varname_map[var.name]
            mask_vars.update(cse_var.mask_vars)
        else:
            # 直接索引，使用对应维度的 mask
            prefix_matches = [
                prefix_str[symt]
                for symt in TritonSymbols.block_types
                if symbol_is_type(var, symt)
            ]
            mask_vars.add(f"{prefix_matches[0]}mask")

    # 2. 尝试匹配 block pointer 模式（性能优化）
    if block_ptr and self.allow_block_ptr and config.triton.use_block_ptr:
        ...

    # 3. 返回 IndexingOptions（包含 index_str 和 mask_vars）
    return IndexingOptions(index_str=..., mask_vars=mask_vars)
```

索引先经过 `prepare_indexing` 预处理，然后分三步。

第一步收集这次访存需要用到的 mask 变量。索引表达式里的自由符号分两种。一种是 `SymT.TMP` 类型的符号，它来自前面计算得到的中间结果，这种情况称为间接索引；此时通过 `cse.varname_map` 找到对应的 `CSEVariable`，把它的 `mask_vars` 并入集合，也就是继承产生这个中间变量那次访存的 mask。另一种是直接索引，按符号所属的块类型（`TritonSymbols.block_types`）取出前缀，使用该维度的 mask，例如 `x` 维度对应 `xmask`。

第二步在允许使用 block pointer 时尝试匹配 block pointer 模式，下面单独讲。第三步返回一个 `IndexingOptions` 对象，其中的 `index_str` 是序列化后的索引字符串，例如 `"xindex"` 或 `"xindex * stride"`；`mask_vars` 是需要施加的 mask 变量集合。

### `codegen_body`：逐元素和规约两种拼接方式

`codegen_body` 把 `indexing_code`、loads、compute、stores 几段代码拼接进 `self.body`：

```python
def codegen_body(self):
    """
    Concat output code from index_code, loads, compute, stores, suffix
    into self.body.
    """
    if not (self.indexing_code or self.loads or self.stores or self.compute
            or self.post_loop_combine or self.post_loop_store):
        return

    if self.inside_reduction and len(loop_trees) > 0:
        # 规约模式：需要生成循环结构
        for level, tree in enumerate(loop_trees):
            with self.body.indent(offset=level):
                self.body.writeline(
                    f"for {prefix}offset in range(0, {prefix}numel, {prefix.upper()}BLOCK):"
                )
            with self.body.indent(offset=level + 1):
                self.iteration_ranges_codegen_header(tree, self.body)

        # 循环体内：indexing + loads + compute + stores
        with self.body.indent(offset=len(loop_trees)):
            self.codegen_reduction_indices(self.body)
            self.body.splice(self.indexing_code)
            self.body.splice(self.loads)
            self.body.splice(self.compute)
            self.body.splice(self.stores)

        # 循环外：post_loop_combine + post_loop_store
        self.body.splice(self.post_loop_combine)
        self.body.splice(self.post_loop_store)
    else:
        # Pointwise 模式：直接拼接
        self.body.splice(self.indexing_code)
        self.body.splice(self.loads)
        self.body.splice(self.compute)
        self.body.splice(self.stores)
```

代码里的 `loop_trees` 是 `range_trees` 中 `is_loop` 为真的 range tree，也就是规约维度。这些 buffer 都是空的时候，方法直接返回。否则分两种情况。在逐元素模式下，`indexing_code`、loads、compute、stores 四段按顺序直接拼进 `body`。在规约模式下（`inside_reduction` 为真，并且存在循环类型的 range tree），`codegen_body` 先为每一层循环写出 `for {prefix}offset in range(0, {prefix}numel, {prefix.upper()}BLOCK):`，并调用 `iteration_ranges_codegen_header` 生成循环内的索引；然后把规约索引、`indexing_code`、loads、compute、stores 放进最内层的循环体；最后在循环之外拼接 `post_loop_combine` 和 `post_loop_store`，由它们完成规约结果的最终合并和写出。

### block pointer、grid 与 combo kernel

**block pointer。** `TritonKernel` 的 `allow_block_ptr = True`（源码 `triton.py:2775`）启用 Triton 2.x 的 `tl.make_block_ptr()` API。block pointer 把分块之后的指针管理，包括 offset 计算、边界检查和 advance，封装成 `tl.make_block_ptr()`、`tl.load()`、`tl.advance()` 三步操作，取代手动计算 `ptr + offset` 再加 mask 的方式。当 `config.triton.use_block_ptr` 为 True，并且 IR 节点的索引模式与它兼容时（它不支持间接索引），`BlockPtrOptions` 类（源码 `triton.py:714`）自动生成 block pointer 的调用。这项优化可以简化生成的代码，并给 Triton 编译器留出更多的优化空间，例如利用 TMA（Tensor Memory Accelerator）。`indexing` 方法的 `block_ptr` 参数就是这一步的开关；`TritonKernelOverrides.index_expr` 调用 `indexing` 时传的是 `block_ptr=False`，也就是计算索引表达式时不走 block pointer 路径。

**grid 的计算。** Triton kernel 的 grid（启动配置）由 `tiling` 中的 block 大小决定：

```
grid_x = ceil_div(numel_x, XBLOCK)
grid_y = ceil_div(numel_y, YBLOCK)
grid_z = ceil_div(numel_z, ZBLOCK)
```

`XBLOCK`、`YBLOCK`、`ZBLOCK` 是 Triton autotuning 选择的 block 大小。这部分计算对应源码中 `TritonKernel` 的 `grid`。当 `grid_y` 超过 GPU 的最大 y-grid 维度限制（`max_y_grid`，通常为 $2^{16}-1$）时，Inductor 用 z 维度来承接溢出的部分，对应源码中的 `needs_yz_grid_overflow` 方法。

**combo kernel。** `TritonKernel` 的 `is_combo_kernel` 参数（源码 `triton.py:2790`）控制 combo kernel 的代码生成。combo kernel 把多个相互独立的融合操作（来自 `ForeachKernelSchedulerNode`，foreach 融合见 [09-融合策略与调度](09-融合策略与调度.md)）打包进同一个 Triton kernel 函数。它和普通的融合不同：combo kernel 内的子操作之间没有数据依赖，它们共享同一次 kernel 启动，各自有独立的 load、compute、store 代码段。生成代码时使用 flattened dispatch，即用单个 `tl.program_id()` 算出当前的 block 应当执行哪个子操作（源码 `triton.py:6118`），再跳到对应的代码路径。当 `config.combo_kernels_autotune > 0` 时，combo kernel 还会对它的分区策略做 autotuning，寻找最优的子操作分组方案。

### autotuning

Triton kernel 的性能很大程度上取决于三个配置参数：`BLOCK_SIZE`（每个线程块处理的元素数）、`num_warps`（每个线程块的 warp 数）和 `num_stages`（流水线的阶段数）。不同的输入大小和硬件特性需要不同的最优配置。`TritonScheduling` 一侧的 autotuning 流程是：

```
1. 创建 kernel，使用默认配置（如 BLOCK_SIZE=128）
2. 生成 kernel 代码
3. 如果启用 benchmark：
   a. 在 GPU 上运行 benchmark
   b. 尝试多种配置（BLOCK_SIZE, num_warps 的组合）
   c. 选择最快的配置
4. 使用最优配置重新生成 kernel
```

`TritonKernel` 的代码生成内嵌了 autotuning 所需的设施。`codegen_kernel()`（源码 `triton.py:5597`）在生成 kernel 源码的同时，生成 autotuning 需要的元数据，共四处：

1. `size_hints`（源码 `triton.py:5605`）：对每个分块维度，通过 `optimization_hint()` 取得 numel 的运行时估值，再取 `next_power_of_2`，得到候选 block 大小的上界，用来缩小 autotune 的搜索空间。
2. `autotune_hints`（源码 `triton.py:2818`）：类型是 `OrderedSet[AutotuneHint]`，在 IR 解释的过程中逐步收集。例如检测到每个线程只有一个元素时，加入 `AutotuneHint.ONE_ELEMENT_PER_THREAD`，提示 Triton 编译器缩小搜索范围。
3. 配置候选：`triton_heuristics` 模块的 `heuristics_for_device()` 根据设备类型和 kernel 类型（pointwise、reduction、mm）生成候选配置列表，每个 `triton.Config` 指定 `XBLOCK`、`num_warps`、`num_stages` 等参数的一种组合。
4. 缓存：autotune 的结果通过 `autotune_local_cache`（默认开启）缓存到本地文件，之后遇到相同 shape 的 kernel 直接复用。`autotune_remote_cache` 支持跨机器共享缓存。缓存命中时跳过 benchmark 阶段，编译时间从秒级降到毫秒级。

在生成的代码里，autotuning 体现为 kernel 前面的 `@triton_heuristics` 装饰器：

```python
@triton_heuristics.pointwise(
    size_hints=[4096],              # 输入大小的提示
    filename=__file__,
    triton_meta={...},              # Triton 编译器元数据
    inductor_meta={...},            # Inductor 元数据
    min_elem_per_thread=1           # 每线程最少处理的元素数
)
@triton.jit
def kernel_name(...):
    ...
```

autotuning 选定的 block 配置保存在 `TritonKernel` 的 `fixed_config` 字段里。Triton 编译器一侧的 autotuner 见 [../04-Triton编译器/17-Autotuning.md](../04-Triton编译器/17-Autotuning.md)。

### 完整追踪：`relu(x + y)`

下面这个函数经过前端、Dynamo、AOTAutograd 和 Inductor 的 lowering，得到 `add` 和 `relu` 两个 IR 节点，可以写成 `buf_add = Buffer("add", shape=[N])` 和 `buf_relu = Buffer("relu", shape=[N])`；调度器的融合决策把它们放进同一个 `FusedSchedulerNode`：

```python
import torch

@torch.compile
def f(x, y):
    return torch.relu(x + y)
```

这个 `FusedSchedulerNode` 包含两个 IR 操作。两个 IR 闭包里的 FX 图分别是：

```
load(x, index) → load(y, index) → add(loaded_x, loaded_y) → store("buf_add", index, result)
load("buf_add", index) → relu(loaded) → store("output", index, result)
```

**第一步：`TritonScheduling` 创建 `TritonKernel`。**

```python
# TritonScheduling.codegen_nodes() 中
tiling = {"x": N}  # N = x.numel()
features = SIMDKernelFeatures([], N)
kernel = TritonKernel(tiling, features=features)
```

**第二步：进入 kernel 上下文。**

```python
with kernel:
    # V.ops = CSEProxy(TritonKernelOverrides())
    # V.kernel = kernel
```

此时 kernel 的 body 里已经有了 prologue：

```python
xoffset = tl.program_id(0) * XBLOCK
xindex = xoffset + tl.arange(0, XBLOCK)
xmask = xindex < xnumel
```

**第三步：执行 `add` 的 IR 闭包。**

`V.ops.load("x", xindex)`：CSEProxy 检查 CSE 缓存，未命中。`TritonKernelOverrides` 没有 `load` 方法，调用交给 kernel 的 `load`。`TritonKernel.load("x", xindex)` 生成下面这行并写入 `kernel.loads`，返回 `TritonCSEVariable("tmp0")`：

```python
tmp0 = tl.load(in_ptr0 + xindex, mask=xmask)
```

`V.ops.load("y", xindex)`：同样未命中，生成下面的代码写入 `kernel.loads`，返回 `TritonCSEVariable("tmp1")`：

```python
tmp1 = tl.load(in_ptr1 + xindex, mask=xmask)
```

`V.ops.add(tmp0, tmp1)`：CSEProxy 用键 `("add", "tmp0", "tmp1")` 查缓存，未命中。它委托 `TritonKernelOverrides.add(tmp0, tmp1)`，`TritonOverrides.add` 返回字符串 `"tmp0 + tmp1"`。CSEProxy 再调用 `cse.generate(compute, "tmp0 + tmp1", ...)`，生成下面的代码写入 `kernel.compute`，返回 `TritonCSEVariable("tmp2")`：

```python
tmp2 = tmp0 + tmp1
```

`V.ops.store("buf_add", xindex, tmp2)`：更新 store cache，记下 `buf_add → tmp2`。kernel 的 `store` 方法生成下面的代码写入 `kernel.stores`：

```python
tl.store(buf_add_ptr + xindex, tmp2, mask=xmask)
```

**第四步：执行 `relu` 的 IR 闭包。**

`V.ops.load("buf_add", xindex)`：CSE 的 store cache 命中。`buf_add` 最近一次被写入的值是 `tmp2`，于是直接返回 `TritonCSEVariable("tmp2")`，不生成任何 load 代码。

`V.ops.relu(tmp2)`：缓存未命中。`TritonOverrides.relu(tmp2)` 返回 `"tl.where(tmp2 > 0, tmp2, 0)"`，CSEProxy 生成下面的代码写入 `kernel.compute`，返回 `TritonCSEVariable("tmp3")`：

```python
tmp3 = tl.where(tmp2 > 0, tmp2, 0)
```

`V.ops.store("output", xindex, tmp3)`：更新 store cache，记下 `output → tmp3`，并生成下面的代码写入 `kernel.stores`：

```python
tl.store(out_ptr2 + xindex, tmp3, mask=xmask)
```

**第五步：退出 kernel 上下文。** `kernel.__exit__()` 调用 `remove_kernel_local_buffers()`。它发现 `buf_add` 在这个 kernel 内被创建，最后一次使用也在这个 kernel 内，于是把 `buf_add` 标记为移除，它不作为 kernel 的输出参数。

**第六步：组装最终代码。**

```python
code = kernel.codegen_kernel(name="fused_relu_add")
```

生成的完整 Triton kernel：

```python
import triton
import triton.language as tl
from torch._inductor.triton_heuristics import pointwise
...

@pointwise(
    size_hints=[4096],
    filename=__file__,
    triton_meta={"signature": {...}, "device": ...},
    inductor_meta={"kernel_name": "fused_relu_add", ...}
)
@triton.jit
def fused_relu_add(in_ptr0, in_ptr1, out_ptr2, xnumel, XBLOCK: tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)
    xmask = xindex < xnumel
    # --- loads ---
    tmp0 = tl.load(in_ptr0 + xindex, mask=xmask)
    tmp1 = tl.load(in_ptr1 + xindex, mask=xmask)
    # --- compute ---
    tmp2 = tmp0 + tmp1
    tmp3 = tl.where(tmp2 > 0, tmp2, 0)
    # --- stores ---
    tl.store(out_ptr2 + xindex, tmp3, mask=xmask)
```

这个例子说明了三件事。第一，CSE 的 store cache 起了作用：`relu` 闭包对 `buf_add` 的 load 被 store cache 拦下，没有生成多余的 `tl.load`。第二，中间 buffer 被消除：`buf_add` 被识别为 kernel 局部 buffer，没有出现在输出参数里。第三，load、compute、store 三类代码分别收集，最后按顺序拼接成 kernel。

### `TritonSplitScanKernel`：前缀扫描

前缀扫描（prefix scan）操作，例如 `torch.cumsum`、`torch.cumprod`、`torch.cummax`，在并行计算里是一个经典的难题。它和逐元素操作、规约操作都不同：scan 的每个输出元素依赖于它前面所有元素的组合结果，元素之间有数据依赖。

```
输入:   [1, 3, 5, 2, 4]
cumsum: [1, 4, 9, 11, 15]
         ↑  ↑  ↑   ↑   ↑
         1  1+3 1+3+5 ...  逐元素依赖
```

简单的 parallel-for 处理不了这种依赖。`TritonKernel` 的 pointwise 模式假定每个元素的计算相互独立，规约模式假定所有元素规约成一个值，两者都不适用于 scan。

`TritonSplitScanKernel`（`torch/_inductor/codegen/triton_split_scan.py:21`）使用分裂扫描（split-scan）算法，把 scan 操作分解成三个阶段：

```
阶段 1：局部扫描（Local Scan）
┌──────────┐ ┌──────────┐ ┌──────────┐
│ Block 0  │ │ Block 1  │ │ Block 2  │
│ [1,3,5,2]│ │ [4,7,1,3]│ │ [2,8,6,5]│
│ →[1,4,9,11]│→[4,11,12,15]│→[2,10,16,21]│
│ 携带=11  │ │ 携带=15  │ │ 携带=21  │
└──────────┘ └──────────┘ └──────────┘

阶段 2：携带值扫描（Carry Scan）
  携带值 = [11, 15, 21]
  cumsum = [11, 26, 47]

阶段 3：修正（Fixup）
  Block 0: [1, 4, 9, 11]     (不变)
  Block 1: [4+11, 11+11, 12+11, 15+11] = [15, 22, 23, 26]
  Block 2: [2+26, 10+26, 16+26, 21+26] = [28, 36, 42, 47]
```

阶段 1 里，各个 block 对自己那段数据做局部扫描，并记下局部扫描的最后一个值作为携带值。阶段 2 对所有 block 的携带值再做一次扫描。阶段 3 里，每个 block 把它前面所有 block 的累计值加到自己的各个输出上。这个算法允许不同的 block 并行执行阶段 1 和阶段 3，block 之间通过全局内存中的 workspace buffer 通信（阶段 2）。

实现上有三个要点，都体现在类的定义里：

```python
class TritonSplitScanKernel(TritonKernel):
    """Generates a triton kernel that supports ops.scan calls while also
    splitting the reduction dimension over multiple triton programs.

    For this kernel, loop numels will always take the form (xdim, rdim)
    and the grid has the shape (CeilDiv(rdim, RBLOCK), xdim).
    Communication between blocks occurs within a global memory workspace
    buffer, which must be zero-filled before launching the kernel.

    Note that generation for ops.reduction is not supported.
    """

    def __init__(self, tiling, pid_cache=None, fixed_config=None, **kwargs):
        super().__init__(tiling, **kwargs)
        self.no_x_dim = True  # 使用特殊的 x 维度处理

    def should_use_persistent_reduction(self) -> bool:
        return False  # 禁用持久规约

    def should_use_cooperative_reduction(self) -> bool:
        return False  # 禁用协作规约

    def reduction(self, dtype, src_dtype, reduction_type, value):
        raise NotImplementedError("NYI TritonSplitDimKernel reductions")
```

第一，grid 的布局是 `(CeilDiv(rdim, RBLOCK), xdim)`，规约维度放在 grid 的第一个维度上，让足够多的 block 可以并行处理。对这个 kernel 来说，循环的 numel 总是 `(xdim, rdim)` 的形式。第二，block 之间的通信经过全局内存中的 workspace buffer，这个 buffer 在 kernel 启动之前必须被零填充。第三，它不支持 `ops.reduction` 的生成：scan kernel 只处理 scan 操作，不混合规约操作。两个返回 `False` 的方法和抛出异常的 `reduction` 就是这一点的体现。

#### 跨 block 的通信：Decoupled Look-Back

`TritonSplitScanKernel` 采用 Decoupled Look-Back 算法完成 block 之间的通信，参考的是 NVIDIA 2016 年的论文 "Single-pass Parallel Prefix Scan with Decoupled Look-back"。workspace 为每个 block 保留一个槽位，每个槽位分成三个区域：

```
Workspace 布局（每个 block 对应一个槽位）：
┌──────────────┬──────────────┬──────────────┐
│ prefix 值     │ 携带值        │ agg 值        │
│ (本 block 及  │ (本 block 的  │ (本 block 的  │
│  之前所有     │ 局部 scan    │ 聚合值，      │
│  block 的     │ 最终值)       │ 不含之前)     │
│  scan 结果)   │              │              │
└──────────────┴──────────────┴──────────────┘
```

prefix 值是本 block 以及它之前所有 block 的 scan 结果，携带值是本 block 局部 scan 的最终值，agg 值是本 block 的聚合值，不包含之前 block 的部分。每个 block 依次执行四步：计算本 block 的局部 scan 和 agg 值；把 agg 值写入 workspace；从后往前查看（look-back）前面 block 的记录，累加前面所有 block 的 prefix；用累加得到的携带值修正本 block 的输出。

## 14.9 C++ 路径：`CppKernel` 及其子类

### 继承关系

CPU 端的 kernel 代码生成由一棵继承树组成，每个类对应一种优化场景：

```
Kernel
  └── CppKernel              (标量 C++ 循环)
        └── CppVecKernel     (SIMD 向量化)
              └── CppTile2DKernel  (2D 分块向量化)
        └── CppKernelProxy   (代理/协调器，非独立 kernel)
        └── OuterLoopFusedKernel  (外层循环融合)
```

与 Triton 后端的展平索引不同，CPU 后端用嵌套循环遍历数据，这与 CPU 的顺序执行模型一致。每个子类代表一种不同的优化策略。

### `CppKernel`：标量 C++ 循环

`CppKernel`（`torch/_inductor/codegen/cpp.py:2000`）直接继承 `Kernel`，生成最基础的 C++ 嵌套循环代码：

```python
class CppKernel(Kernel):
    overrides = CppOverrides
    sexpr = cexpr             # C++ 表达式序列化器
    newvar_prefix = "auto "   # C++ auto 类型声明
    suffix = ";"              # C++ 语句分号
```

`newvar_prefix = "auto "` 和 `suffix = ";"` 是 C++ 语法的要求，每个新生成的变量都声明成 `auto tmp0 = ...;` 的形式。对 `relu(a + b)`，循环体里的代码是：

```cpp
auto tmp0 = in_ptr0[i * N + j];     // load
auto tmp1 = in_ptr1[i * N + j];     // load
auto tmp2 = tmp0 + tmp1;            // compute
auto tmp3 = std::max(tmp2, (scalar_t)0);  // compute (relu)
out_ptr0[i * N + j] = tmp3;         // store
```

完整的嵌套循环如下。最外层循环上的 `#pragma omp parallel for` 让 OpenMP 把这一层循环分配给多个线程，线程数记录在 `num_threads` 里：

```cpp
extern "C" void kernel(const float* in_ptr0, const float* in_ptr1,
                       float* out_ptr0, int64_t M, int64_t N) {
    #pragma omp parallel for
    for (int64_t i = 0; i < M; i++) {
        for (int64_t j = 0; j < N; j++) {
            auto tmp0 = in_ptr0[i * N + j];
            auto tmp1 = in_ptr1[i * N + j];
            auto tmp2 = tmp0 + tmp1;
            auto tmp3 = std::max(tmp2, (float)0);
            out_ptr0[i * N + j] = tmp3;
        }
    }
}
```

`CppKernel` 使用嵌套循环而不是扁平索引，这一点与 `TritonKernel` 的 `range_trees` 不同。原因有三条：CPU 代码是顺序执行的，显式的循环嵌套更直观；向量化编译器（GCC、Clang）能自动向量化简单的 for 循环；OpenMP 能直接并行化最外层的循环。

`CppKernel` 的构造函数里还创建了一批与规约有关的 buffer：

```python
def __init__(self, args, num_threads):
    super().__init__(args)
    self.active_ranges = {}
    self.ranges = []
    self.itervars = []
    self.is_reduction = False
    self.reduction_depth = None
    self.reduction_prefix = IndentedBuffer()
    self.reduction_suffix = IndentedBuffer()
    self.parallel_reduction_prefix = IndentedBuffer()
    self.parallel_reduction_suffix = IndentedBuffer()
    self.local_reduction_init = IndentedBuffer()
    self.local_reduction_stores = IndentedBuffer()
    self.reduction_cse = CSE(self.newvar_prefix, self.suffix, name_prefix="tmp_acc")
    self.welford_helper_cse = CSE(self.newvar_prefix, self.suffix, name_prefix="welford_helper")
    self.preloads = IndentedBuffer()
    self.poststores = IndentedBuffer()
    self.num_threads = num_threads
```

主要字段的含义：

| 字段 | 语义 |
|---|---|
| `newvar_prefix = "auto "` | C++ 变量声明前缀，生成 `auto tmp0 = ...;` |
| `suffix = ";"` | C++ 语句结束符 |
| `ranges` | 每层循环的迭代范围 |
| `itervars` | 每层循环的迭代变量名 |
| `num_threads` | OpenMP 线程数 |
| `reduction_prefix` / `reduction_suffix` | 规约操作的初始化和合并代码 |
| `preloads` / `poststores` | 循环外的前置加载和后置存储 |

CPU 端的规约比 GPU 端更复杂，因为它要处理两种模式：OpenMP 的并行规约（多线程）和串行规约（单线程）。`parallel_reduction_prefix` 和 `non_parallel_reduction_prefix` 分别对应这两种模式的初始化代码。规约累加器有单独的 CSE，变量名前缀是 `tmp_acc`；`welford_helper_cse` 是另一个 CSE，变量名前缀是 `welford_helper`。

`CppOverrides`（`cpp.py:690`）把每个 IR 操作映射成 C++ 表达式：

```python
class CppOverrides(OpOverrides):
    @staticmethod
    def add(a, b):
        return f"{decltype_promoted(a, b)}({a} + {b})"

    @staticmethod
    def exp(x):
        return f"std::exp({x})"

    @staticmethod
    def where(a, b, c):
        return f"{a} ? {b} : {c}"
```

三个例子里，`add` 的结果包在 `decltype_promoted(a, b)(...)` 里（`cpp.py:694-695`），`exp` 映射到 `std::exp`，`where` 映射到三目运算符 `a ? b : c`。

### `CppVecKernel`：SIMD 向量化

`CppVecKernel`（`torch/_inductor/codegen/cpp.py:2449`）继承 `CppKernel`，用 CPU 的 SIMD 指令（AVX2、AVX-512、NEON）加速计算：

```python
class CppVecKernel(CppKernel):
    overrides = CppVecOverrides

    def __init__(self, args, num_threads, tiling_factor, tiling_idx, tail_size=None):
        super().__init__(args, num_threads)
        self.vec_isa = cpu_vec_isa.pick_vec_isa()   # 选择 SIMD ISA（AVX2/AVX512等）
        self.tiling_factor = tiling_factor            # 每次迭代处理的元素数
        self.tiling_idx = tiling_idx                  # 被向量化的循环变量索引
        self.tail_size = tail_size                    # 尾部剩余元素数
```

`vec_isa` 由 `cpu_vec_isa.pick_vec_isa()` 选定。`tiling_factor` 是每次向量操作处理的元素数，例如 AVX2 对 `float32` 的向量宽度是 8（256 位除以 32 位）。`tiling_idx` 记录被向量化的那一层循环，`tail_size` 记录向量循环处理不完、留给尾部标量循环的元素数。

C++ 后端的迭代空间按三层划分，向量循环处理前面能被向量宽度整除的部分，剩下的元素交给尾部标量循环：

```
总元素 N, 向量宽度 V
├── 外层并行循环: OpenMP for (线程级并行)
│   ├── 中层向量循环: for (i = 0; i < N/V*V; i += V) (SIMD)
│   │   └── 向量操作: vec_load + vec_compute + vec_store
│   └── 尾部标量循环: for (i = N/V*V; i < N; i++) (标量)
```

AVX2 向量化之后，`relu(x + y)` 的 kernel 是：

```cpp
extern "C" void kernel(const float* in_ptr0, const float* in_ptr1,
                       float* out_ptr0, int64_t N) {
    int64_t i = 0;
    // 向量化主循环：每次处理 8 个 float
    for (; i < N - (N % 8); i += 8) {
        auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr0 + i);
        auto tmp1 = at::vec::Vectorized<float>::loadu(in_ptr1 + i);
        auto tmp2 = tmp0 + tmp1;
        auto tmp3 = at::vec::clamp_min(tmp2, (float)0);  // relu
        tmp3.store(out_ptr0 + i);
    }
    // 尾部标量处理
    for (; i < N; i++) {
        auto tmp0 = in_ptr0[i];
        auto tmp1 = in_ptr1[i];
        auto tmp2 = tmp0 + tmp1;
        out_ptr0[i] = std::max(tmp2, (float)0);
    }
}
```

向量循环里，load 是 `at::vec::Vectorized<float>::loadu`，compute 是向量类型的运算和 `at::vec::clamp_min`，store 是向量类型的 `.store()`；尾部循环退回标量代码。三段在向量 kernel 里的形式就是 14.5 节表中 C++ 向量那一行。

`CppVecKernel` 有三个关键方法：

| 方法 | 作用 |
|---|---|
| `_get_vec_type(dtype)` | 返回向量类型，如 `at::vec::Vectorized<float>`；`tiling_factor` 超过一个向量宽度时是 `at::vec::VectorizedN<float, 2>` |
| `_get_vec_load_line(var, index, dtype, load_mask)` | 生成向量化的 load 代码 |
| `_try_get_const_stride(index, itervar)` | 检查索引是否具有常量步长，以优化地址计算 |

### `CppTile2DKernel`：二维分块向量化

`CppTile2DKernel`（`torch/_inductor/codegen/cpp.py:3307`）继承 `CppVecKernel`：

```python
class CppTile2DKernel(CppVecKernel):
    """
    A vector kernel that handles the 2d tiles with the tile size defined
    in `tiling_factor` on the inner-most loop level and one of the outer
    loop level (`outer_tiling_idx`). When the data tile is accessed in a
    contiguous way from the outer loop axis, a transposition is applied
    on the tile to make the access contiguous from the inner-most loop axis.
    """
```

它针对二维的访问模式做优化，例如矩阵乘法里对分块的访问。块的大小由 `tiling_factor` 定义，作用在最内层循环和某一层外层循环（`outer_tiling_idx`）上。它的做法是：如果数据沿着某个外层循环的维度是连续访问的，就先把这一块数据加载到临时数组里并转置（transpose），使它在最内层循环的维度上连续，然后用向量化的操作处理。循环结构如下：

```cpp
for (...) {                           // 外层循环
    for (int i_outer = 0; ...) {      // 分块的外层维度
        for (...) {                   // 中间循环
            for (int inner = 0; ...) {// 最内层循环
                // --- preloads (生成到 kernel.preloads) ---
                float tmp0[16*16];
                at::vec::transpose_mxn<...>(tmp0, in_ptr0 + ..., ...);
                float tmp1[16*16];
                // --- 向量化主循环 ---
                for (int i_inner = 0; ...) {  // kernel 内部循环
                    // vectorized loads/compute/stores
                }
                // --- poststores (生成到 kernel.poststores) ---
                at::vec::transpose_mxn(out_ptr0 + ..., tmp1, ...);
            }
            // 尾部处理（tail）
        }
        // 尾部处理（outer tail）
    }
}
```

preloads 段生成到 `kernel.preloads`，在向量化主循环之前执行：为输入分配临时数组（如 `float tmp0[16*16]`），并用 `at::vec::transpose_mxn` 把输入的一块转置进来。随后是最内层的向量化主循环。poststores 段生成到 `kernel.poststores`，在向量化主循环之后执行，用 `at::vec::transpose_mxn` 把结果转置着写回输出。块的内层和分块的外层循环各有一段尾部处理（tail 和 outer tail）。

### `OuterLoopFusedKernel`：外层循环融合

`OuterLoopFusedKernel`（`torch/_inductor/codegen/cpp.py:4412`）直接继承 `CppKernel`：

```python
class OuterLoopFusedKernel(CppKernel):
    def __init__(self, kernel_group):
        super().__init__(kernel_group.args, kernel_group.ws.num_threads)
        self.inner: list[LoopNest] = []
```

当多个相互独立的操作有相同的外层循环边界时，`OuterLoopFusedKernel` 把它们融合到同一个外层循环里：

```cpp
for (int i = 0; i < M; i++) {       // 共享的外层循环
    // 操作 1：add
    for (int j = 0; j < N; j++) {
        out1[i*N+j] = a[i*N+j] + b[i*N+j];
    }
    // 操作 2：mul（共享同一个 i 循环，但内部 j 循环独立）
    for (int j = 0; j < N; j++) {
        out2[i*N+j] = c[i*N+j] * d[i*N+j];
    }
}
```

两个操作共享外层的 `i` 循环，各自的 `j` 循环保持独立。`decide_parallel_depth` 方法决定在哪一层循环上启用 OpenMP 并行，它要保证所有融合进来的子 kernel 在并行深度上一致。

### `CppKernelProxy`：选择 kernel 类型

`CppKernelProxy`（`torch/_inductor/codegen/cpp.py:3800`）在语法上继承 `CppKernel`，但它不是独立的 kernel，而是一个协调者，管理多个子 kernel 的创建和代码拼接。`CppScheduling` 的 `kernel_proxy_cls` 字段（`cpp.py:4772`）指向它。

```python
class CppKernelProxy(CppKernel):
    kernel_cls: type[CppKernel] = CppKernel
    vec_kernel_cls: type[CppVecKernel] = CppVecKernel
    tile2d_kernel_cls: type[CppTile2DKernel] = CppTile2DKernel

    def __init__(self, kernel_group):
        super().__init__(kernel_group.args, kernel_group.ws.num_threads)
        self.kernel_group = kernel_group
        self.loop_nest = None
        self.call_ranges = None
        self.picked_vec_isa = cpu_vec_isa.pick_vec_isa()
        self.kernels: list[CppKernel] = []
```

三个类属性给出可以选用的 kernel 类型，`kernels` 记录已经创建的子 kernel。它的主要职责是决定每个节点使用哪一种 kernel：

```
CppKernelProxy 的决策流程：

1. 分析节点的循环结构
2. 如果可以向量化：
   a. 检查是否是 2D tile 模式 → 使用 CppTile2DKernel
   b. 否则 → 使用 CppVecKernel
3. 如果不能向量化：
   → 使用 CppKernel（标量）
```

它的角色相当于传统编译器里的代码生成协调器：自己不直接生成代码，而是根据目标代码的特征选择合适的生成策略，再把各个生成器的输出拼到一起。

## 14.10 模板 kernel

### 为什么需要模板

并非所有操作都适合自动生成代码。对于一些计算密集型的操作，手工优化的 kernel 模板性能远高于自动生成的代码，典型的例子有三个。矩阵乘法（GEMM）涉及复杂的分块策略、共享内存的利用和流水线优化。Flash Attention 是一种 IO 感知的算法，把 Q、K、V 分块加载。Split-K GEMM 把 GEMM 的规约维度拆分到多个线程块上。这些操作的 kernel 由专家手工编写，作为模板使用。Inductor 在调度阶段识别出匹配的操作，把它们交给模板 kernel，而不是自动生成代码。

### `TritonTemplateKernel`

`TritonTemplateKernel`（`torch/_inductor/select_algorithm.py:480`）继承 `TritonKernel`，是为模板匹配的操作（例如矩阵乘法）设计的专用代码生成路径：

```python
class TritonTemplateKernel(TritonKernel):
    """A specialized kernel class for Triton templates that handles
    code generation for templated Triton kernels."""
    def __init__(self, kernel_name, input_nodes, output_node, defines,
                 num_stages, num_warps, grid_fn, meta, call_sizes, ...):
        numel = sympy_product(output_node.get_size())
        super().__init__(
            {"x": numel, "r0_": sympy.S.One},
            features=SIMDKernelFeatures([], numel),
        )
        self.kernel_name = kernel_name    # 模板 kernel 的名称
        self.input_nodes = input_nodes    # 输入节点
        self.output_node = output_node    # 输出节点
        self.defines = defines            # 模板定义代码
        self.num_stages = num_stages      # pipeline 阶段数
        self.num_warps = num_warps        # warp 数
        self.grid_fn = grid_fn            # grid 大小函数
        self.meta = meta                  # Triton 元数据
        ...
```

构造时，父类 `TritonKernel` 收到的 tiling 是 `{"x": numel, "r0_": sympy.S.One}`，其中 `numel` 是输出节点的元素总数。

它和标准的 `TritonKernel` 的关键区别是：kernel 的主体不是通过 IR 闭包自动生成的，而是使用预定义的模板代码。具体有四点不同。

1. **块的大小是预先定义的。** 标准 `TritonKernel` 通过 autotune 搜索 block 大小；`TritonTemplateKernel` 使用模板里硬编码的块大小配置（`BLOCK_M`、`BLOCK_N`、`BLOCK_K`），这些值是针对特定操作手工优化过的。
2. **由 Jinja2 模板驱动。** 标准路径通过 `OpOverrides` 逐个节点地翻译 IR；模板路径用 Jinja2 模板（例如 `templates/triton_mm.py.jinja`）直接生成完整的 Triton kernel 源码，kernel 的结构在模板里是固定的。
3. **可以注入 prologue 和 epilogue。** 通过 `epilogue_fn` 参数（`select_algorithm.py:508`），逐元素操作（如 ReLU、bias add）的代码被注入到模板 kernel 的存储路径里，实现 epilogue 融合。
4. **模板由 `TritonTemplate` 类管理。** `TritonTemplate`（`select_algorithm.py:2464`）管理模板的生命周期，它的 `name` 是模板名（如 `"mm"`），`grid` 是 grid 函数，`source` 是 Jinja2 模板源码。`uid` 属性（如 `"triton::mm"`）在算法选择阶段标识这个模板。

模板路径在 `InductorChoices.get_template_configs()` 中与标准的 pointwise 路径竞争，候选的配置参数由 `template_heuristics/` 目录下的启发式类生成。

### 使用流程与可调参数

模板 kernel 的典型使用流程是：

```
1. Scheduler 识别到一个 GEMM 操作
2. 创建 TemplateSchedulerNode（而非普通 SchedulerNode）
3. TritonScheduling 将 TemplateSchedulerNode 路由到 TritonTemplateKernel
4. 模板 kernel 使用预定义的 Triton 代码，填入参数（BLOCK_M, BLOCK_N, 等）
5. Autotuning 调优模板参数
```

模板 kernel 通常有下面这些可调参数：

| 参数 | 含义 | 典型值 |
|---|---|---|
| `BLOCK_M` | M 维度的分块大小 | 64, 128, 256 |
| `BLOCK_N` | N 维度的分块大小 | 64, 128, 256 |
| `BLOCK_K` | K 维度的分块大小 | 32, 64 |
| `num_warps` | 每 block 的 warp 数 | 4, 8 |
| `num_stages` | pipeline 阶段数 | 2, 3, 4 |

### `CUDATemplateKernel`

除了 Triton 模板，还有用 C++ 定义的 CUDA 模板。`CUDATemplateKernel`（`torch/_inductor/codegen/cuda/cuda_kernel.py:190`）包装 CUTLASS 模板 kernel：

```python
class CUDATemplateKernel(CUDAKernel):
    """
    Template kernels defined by CUDA / Cutlass in C++.
    """

    def __init__(self, kernel_name, runtime_arg_info, runtime_arg_values):
        super().__init__()
        self.kernel_name = kernel_name
        self.runtime_arg_info = runtime_arg_info
        self.runtime_arg_values = runtime_arg_values
```

CUTLASS 是 NVIDIA 提供的高性能矩阵操作库，用 C++ 模板元编程实现。与 Triton 模板不同，CUTLASS 模板生成的是 C++/CUDA 代码，不是 Triton Python。`CUDATemplateKernel` 的 `def_kernel` 方法生成 CUDA kernel 的函数定义和参数绑定：

```python
def def_kernel(self, inputs, outputs, names_str="", input_reorder=None):
    """Hook called from template code to generate function definition."""
    ...
```

### 模板与自动生成之间的选择

使用模板还是自动生成，由调度阶段决定，决策逻辑在 `TritonScheduling`（或 `CUDACombinedScheduling`）中：

```
调度决策流程：

SchedulerNode
  ├── 是否匹配某个模板的 pattern？
  │   ├── 是 → TemplateSchedulerNode → TritonTemplateKernel / CUDATemplateKernel
  │   │        （如：GEMM → flash_attention_template, split_k_gemm）
  │   └── 否 → 普通 SchedulerNode → TritonKernel / CppKernel
  │            （如：pointwise add, reduction sum）
  └── 特殊操作（scan） → TritonSplitScanKernel
```

两种做法各有长处。模板的优势在于：分块、共享内存的利用、寄存器分配都是手工优化的；可以实现算法层面的优化，例如 Flash Attention 的 IO 感知算法，自动生成难以做到同样的效果；并且用上了领域专家对硬件特性的了解。自动生成的优势在于：能处理任意的计算模式；能把多个操作自动融合到同一个 kernel 里；不需要为每种操作手写 kernel，维护成本低。Inductor 先尝试模板匹配，没有匹配上的操作走自动生成。两条路径生成的代码最后都通过统一的 wrapper 层被调用。

### 矩阵乘模板的结构

Inductor 支持通过模板机制使用自定义 kernel，矩阵乘法用的就是 Triton 的 matmul 模板（编译器视角教程称之为 `TEKernel`）。下面是这个模板的简化版本：

```python
import torch
from torch._inductor import utils

# Inductor 使用 Triton matmul template (TEKernel) 优化矩阵乘法
# 以下展示 template 的核心结构（简化版）

@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Triton matmul template 的简化版本"""
    # 获取 program ID → 确定 tile 位置
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # 计算 tile 的起始位置
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # 初始化累加器
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # 沿 K 维度的 tiled loop
    for k in range(0, K, BLOCK_K):
        # 加载 A 和 B 的 tile
        a = tl.load(a_ptr + offs_m[:, None] * stride_am + (offs_k[None, :] + k) * stride_ak)
        b = tl.load(b_ptr + (offs_k[:, None] + k) * stride_bk + offs_n[None, :] * stride_bn)
        # 累加
        accumulator += tl.dot(a, b)

    # 写回结果
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, accumulator)
```

这个 kernel 用 `tl.program_id(0)` 和 `tl.program_id(1)` 确定当前的 program 负责输出里的哪一块，沿 K 维度分块循环，每次用 `tl.dot` 把 A 和 B 的两个块相乘并累加到 `accumulator`，循环结束后把累加结果写回。

## 14.11 辅助类：`KernelArgs`、`IndentedBuffer`、`BracesBuffer`

### `KernelArgs`：kernel 的参数管理

`KernelArgs`（`torch/_inductor/codegen/common.py:1556`）管理 kernel 函数的参数列表。它要解决的问题是把 IR 里的 buffer 名和符号名映射成 kernel 函数的参数名：

```python
class KernelArgs:
    def __init__(self):
        self.input_buffers: dict[str, str] = {}       # 输入 buffer 映射
        self.output_buffers: dict[str, Union[str, RemovedArg]] = {}  # 输出 buffer 映射
        self.inplace_buffers: dict[str, Union[InplacedBuffer, RemovedArg]] = {}  # 原地修改的 buffer
        self.sizevars: dict[sympy.Expr, str] = {}     # 大小变量映射
        self.workspace_args: list[WorkspaceArg] = []   # workspace 参数
```

五个字段的用途如下。`input_buffers` 把输入 buffer（如 `buf0`）映射成参数名（如 `in_ptr0`）。`output_buffers` 把输出 buffer 映射成参数名（如 `out_ptr0`）。`inplace_buffers` 用于原地更新的操作，输入和输出共用同一个参数（如 `in_out_ptr0`）。`sizevars` 把符号大小（如 `s0`）映射成参数名（如 `ks0`）。`workspace_args` 是规约、split-scan 这类操作使用的临时工作空间参数。

`_lookup` 方法（`common.py:1558`）实现惰性分配：第一次引用某个 buffer 时才分配参数名，因此参数名是紧凑而连续的。以输入为例：

```python
def input(self, name: str) -> str:
    # 查找或分配输入参数名称
    # 第一次遇到 "x" → "in_ptr0"
    # 第一次遇到 "y" → "in_ptr1"
    if name in self.output_buffers:
        return self.output_buffers[name]     # 输出也是输入（inplace）
    if name in self.inplace_buffers:
        return self.inplace_buffers[name].inner_name  # 原地操作
    return self._lookup("in_ptr", self.input_buffers, name)  # 新输入
```

查找一个输入时依次看三处。如果这个名字已经是一个输出 buffer，就直接返回那个输出参数，因为输出在这里同时充当输入（原地修改）。如果它在 `inplace_buffers` 里，返回它的 `inner_name`。否则才在 `input_buffers` 里分配一个新的 `in_ptr` 参数。

逻辑 buffer 名到参数名的映射举例如下：

```
逻辑 buffer 名     →    参数名       →    说明
"buf_add"          →    "in_ptr0"    →    add 的输入 x
"buf_bias"         →    "in_ptr1"    →    add 的输入 y
"output"           →    "out_ptr2"   →    最终输出
"buf_add" (removed)→    REMOVED      →    kernel-local，不传参
"workspace"        →    (workspace)  →    split-scan workspace
```

`python_argdefs()` 方法生成完整的函数参数声明，它返回四个值：

```python
argdefs, call_args, signature, _ = self.args.python_argdefs()
# argdefs: ["in_ptr0", "in_ptr1", "out_ptr2", "xnumel"]
# call_args: 对应的实际参数
# signature: 类型签名信息
```

`argdefs` 是参数声明列表，`codegen_kernel` 用其中每一项的 `full_name()` 拼出函数签名；`call_args` 是调用 kernel 时对应的实参；`signature` 是类型签名信息。

### `IndentedBuffer`：带缩进管理的输出 buffer

`Kernel` 的三个段、`body`、`prologue` 以及最终拼出的 kernel 源码，都存放在 `IndentedBuffer` 里。它是 Inductor 代码生成的基础工具类（`torch/_inductor/utils.py:1468`），维护一个行列表和当前的缩进级别：

```python
class IndentedBuffer:
    tabwidth = 4

    def __init__(self, initial_indent=0):
        self._lines: list[DeferredLineBase | LineContext | str] = []
        self._indent = initial_indent

    def writeline(self, line):
        ...
        self._lines.append(self.prefix() + line)

    @contextlib.contextmanager
    def indent(self):
        self._indent += 1
        try:
            yield
        finally:
            self._indent -= 1

    def splice(self, other):  # 合并另一个 IndentedBuffer
        ...
```

`tabwidth` 是每级缩进的空格数，默认是 4。它提供 `writeline`（写一行，自动加上前导空格）、`indent()` 和 `dedent()`（增加或减少缩进级别，上下文管理器）、`splice`（批量插入另一个 buffer 的多行代码）和 `getvalue()`（返回完整的代码字符串）几种操作。用法如下：

```python
buf = IndentedBuffer()
buf.writeline("def kernel():")       # "def kernel():"
with buf.indent():
    buf.writeline("x = 1")           # "    x = 1"
    buf.writeline("y = 2")           # "    y = 2"
    with buf.indent():
        buf.writeline("return x + y") # "        return x + y"
```

行列表里的元素除了字符串，还可以是 `DeferredLineBase` 或 `LineContext` 类型的对象，14.6 节里 `CSE.generate` 写入的 `DeferredLine` 就是这样的对象。所有 kernel 代码和 wrapper 代码最终都通过 `IndentedBuffer` 构建成字符串。它相当于传统编译器里的输出段（output section，*Engineering a Compiler* 第 5 章），负责管理输出代码的物理布局，包括缩进和行号。

### `BracesBuffer`：C++ 的花括号 buffer

`BracesBuffer`（`torch/_inductor/codegen/common.py:1348`）是 C 和 C++ 代码生成专用的工具。它继承 `IndentedBuffer`，把 `indent` 换成了自动写花括号的版本：

```python
class BracesBuffer(IndentedBuffer):
    def indent(self, offset=1):
        @contextmanager
        def ctx():
            for _ in range(offset):
                self.writeline("{")
                self._indent += 1
            yield
            for _ in range(offset):
                self._indent -= 1
                self.writeline("}")
        return ctx()
```

每次增加缩进时自动写入一行 `{`，减少缩进时自动写入一行 `}`，`offset` 指定一次增加几级：

```cpp
for (int i = 0; i < N; i++) {    ← indent() 自动添加
    auto tmp0 = buf[i];           ← 自动缩进
}                                 ← dedent() 自动添加
```

## 14.12 生成的代码示例

### 怎样查看生成的代码

运行时设置环境变量 `TORCH_LOGS="output_code"`，Inductor 会把生成的代码打印出来：

```
TORCH_LOGS="output_code" python script.py
```

下面的例子都是这样得到的简化版本。`TORCH_LOGS` 的其他类别见 [18-动手调试-日志-断点与观察点](18-动手调试-日志-断点与观察点.md)。

### 逐元素加法的 Triton kernel 和它的调用形式

先看最简单的向量加法：

```python
import torch
from torch._inductor import config as inductor_config

# 简单的向量加法模型
@torch.compile
def add_model(x, y):
    return x + y

x = torch.randn(1024, device="cuda")
y = torch.randn(1024, device="cuda")

# 使用 TORCH_LOGS 查看生成的 kernel
# 运行: TORCH_LOGS="output_code" python script.py
```

生成的 Triton kernel 如下。`in_ptr0`、`in_ptr1`、`out_ptr0` 是两个输入和一个输出的指针，`ks0` 是符号化的大小参数（元素个数），`BLOCK_SIZE` 是 autotuning 确定的 block 大小：

```python
import triton
import triton.language as tl

@triton.jit
def triton_poi_add_kernel(
    in_ptr0,   # 第一个输入 tensor 的指针
    in_ptr1,   # 第二个输入 tensor 的指针
    out_ptr0,  # 输出 tensor 的指针
    ks0,       # 符号化的大小参数 (n_elements)
    BLOCK_SIZE: tl.constexpr = 1024,  # autotune 确定的 block 大小
):
    # === Prologue: 计算 block offset 和 mask ===
    xoffset = tl.program_id(0) * BLOCK_SIZE  # 当前 block 的起始偏移
    xindex = xoffset + tl.arange(0, BLOCK_SIZE)  # block 内所有偏移（注：[:] 为简化表示，实际生成代码可能有差异）
    xmask = xindex < ks0  # boundary mask

    # === Loads: 从 global memory 加载数据 ===
    tmp0 = tl.load(in_ptr0 + xindex, xmask)  # 加载 x
    tmp1 = tl.load(in_ptr1 + xindex, xmask)  # 加载 y

    # === Compute: 逐元素加法 ===
    tmp2 = tmp0 + tmp1

    # === Stores: 写回 global memory ===
    tl.store(out_ptr0 + xindex, tmp2, xmask)
```

kernel 的代码按 prologue、loads、compute、stores 四段排列，和 14.8 节的结构一致。包装进 wrapper 之后，调用形态是：

```python
def call(arg0, arg1):
    # 内存分配
    buf0 = empty_strided_cuda(arg0.size(), arg0.stride())

    # 计算 grid 大小
    ks0 = arg0.size(0)  # 符号大小的具体值
    grid = (triton.cdiv(ks0, 1024),)  # ceil(ks0 / BLOCK_SIZE)

    # 启动 kernel
    triton_poi_add_kernel[grid](arg0, arg1, buf0, ks0)
    return buf0
```

wrapper 里的 `call` 函数做三件事：用 `empty_strided_cuda` 按输入的尺寸和步长分配输出；在运行时算出符号大小的具体值和 grid；用 `kernel[grid](args...)` 的形式启动 kernel。

### 融合了 ReLU 的加法 kernel

把模型换成 `(x + y).relu()`，得到融合的 kernel。这一版里带有 Inductor 注入的辅助函数：

```python
# ===== Inductor 生成的 Triton Kernel: Pointwise Add + ReLU =====
# 原始模型: @torch.compile def f(x, y): return (x + y).relu()
# 输入: x[1024, f32], y[1024, f32]

import triton
import triton.language as tl
import triton.libs.libdevice as libdevice  # 数学函数库

# triton_helpers 包含 Inductor 注入的辅助函数
from torch._inductor import triton_helpers

@triton.jit
def triton_poi_fused_add_relu_0(
    in_ptr0,    # x 的数据指针
    in_ptr1,    # y 的数据指针
    out_ptr2,   # 输出指针
    ks0,        # 符号大小: n_elements (运行时传入)
    # ---- autotuned 配置 ----
    XBLOCK: tl.constexpr = 1024,   # x 维度的 block 大小
):
    # ========== PROLOGUE: 计算索引和 mask ==========
    # 每个 program 处理一个 XBLOCK 大小的 tile
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)  # 注：[:] 为简化表示
    xmask = xindex < ks0  # 处理尾部不对齐

    # ========== LOADS: 从 global memory 读取 ==========
    # tl.load 自动广播到 [XBLOCK] 形状
    tmp0 = tl.load(in_ptr0 + xindex, xmask, other=0.0)   # 加载 x[i]
    tmp1 = tl.load(in_ptr1 + xindex, xmask, other=0.0)   # 加载 y[i]

    # ========== COMPUTE: 逐元素运算 ==========
    # CSE 变量: tmp0 + tmp1 (自动提升到 float32)
    tmp2 = tmp0 + tmp1           # x + y
    # ReLU: max(tmp, 0)
    tmp3 = tl.where(tmp2 > 0, tmp2, 0.0)  # relu(x + y)

    # ========== STORES: 写回 global memory ==========
    tl.store(out_ptr2 + xindex, tmp3, xmask)
```

这个 kernel 和 14.8 节追踪的结果一一对应：prologue、loads、compute、stores 四个部分相同，`xmask` 处理尾部不对齐的情况。和上面的简化版相比，这一版多了三处：文件开头导入了数学函数库 `triton.libs.libdevice` 和 `torch._inductor.triton_helpers`（其中是 Inductor 注入的辅助函数），`tl.load` 带上了 `other=0.0` 参数，block 大小的参数名是 `XBLOCK`。

### C++ CPU kernel

在 CPU 上编译 `x * 2.0 + y`：

```python
import torch

@torch.compile
def cpu_model(x, y):
    return x * 2.0 + y

x = torch.randn(1024)
y = torch.randn(1024)

# 运行: TORCH_LOGS="output_code" python script.py
```

生成的 C++ kernel（简化版）是一个带 OpenMP 并行循环的函数：

```cpp
// C++ CPU kernel（简化版）
extern "C" void kernel(float* in_ptr0, float* in_ptr1,
                       float* out_ptr0, long ks0) {
    #pragma omp parallel for
    for(long i0=0; i0<ks0; i0+=1) {
        auto tmp0 = in_ptr0[i0];     // load
        auto tmp1 = in_ptr1[i0];     // load
        auto tmp2 = static_cast<float>(tmp0 * 2.0);  // compute
        auto tmp3 = static_cast<float>(tmp2 + tmp1);  // compute
        out_ptr0[i0] = tmp3;         // store
    }
}
```

这是 `CppKernel` 的标量形式：单层循环，循环的上界 `ks0` 作为参数传入。循环体里是 load、compute、store 三类语句，变量用 `auto` 声明，中间结果用 `static_cast<float>` 转成 `float` 类型。

### wrapper 的结构

kernel 生成之后，由 wrapper 把它组织成一次调用。用下面这个函数可以看到 wrapper 的典型结构：

```python
import torch

@torch.compile
def wrapper_demo(x, w, b):
    """演示 wrapper 的完整结构"""
    y = x @ w
    z = y + b
    return z.relu()

x = torch.randn(32, 64, device="cuda")
w = torch.randn(64, 128, device="cuda")
b = torch.randn(128, device="cuda")

# TORCH_LOGS="output_code" 运行后，wrapper 的典型结构:
```

```python
# Wrapper 代码结构（简化示例）
from ctypes import c_void_p, c_long
import torch
from torch import empty_strided_cuda

aten = torch.ops.aten
assert_size_stride = torch._C._dynamo.guards.assert_size_stride

# ===== Kernel 定义 =====
async_compile = AsyncCompile()

async_compile.triton('triton_poi_matmul_relu', '''
import triton
import triton.language as tl
@triton.jit
def triton_poi_matmul_relu(in_ptr0, in_ptr1, out_ptr0, ks0, ks1, ...):
    ...
''', device_str='cuda')

# ===== 主调用函数 =====
def call(arg0, arg1, arg2):
    # --- 前置检查 ---
    assert_size_stride(arg0, 32, 64)
    assert_size_stride(arg1, 64, 128)
    assert_size_stride(arg2, 128)

    # --- 内存分配 ---
    buf0 = empty_strided_cuda((32, 128), (128, 1))

    # --- Kernel 启动 ---
    ks0 = arg0.size(0)
    ks1 = arg0.size(1)
    # ... grid 计算 ...
    triton_poi_matmul_relu[grid](arg0, arg1, arg2, buf0, ks0, ks1, ...)

    return buf0
```

`PythonWrapperCodegen`（`torch/_inductor/codegen/wrapper.py:1240`）生成的 wrapper 文件由六部分组成：

```
wrapper.py 文件结构:
├── imports (import 语句)
├── header (全局变量: empty_strided_cpu 等)
├── prefix (前置函数定义)
├── kernel_declarations (各 kernel 的 Triton 源代码)
├── wrapper_call (主函数: 内存分配 → kernel 调用 → 返回结果)
└── suffix (收尾代码)
```

在上面的例子里，`async_compile.triton(...)` 所在的部分是 kernel 的定义，`call` 函数是 `wrapper_call`：先用 `assert_size_stride` 做前置检查，再用 `empty_strided_cuda` 为输出分配内存，最后启动 kernel 并返回结果。

wrapper 的生成流程如下。`PythonWrapperCodegen` 初始化时调用 `write_header` 写出 imports 和全局变量，调用 `write_prefix` 写出辅助函数定义；它用 `allocated` 和 `freed` 两个集合记录已分配和已释放的 buffer，用 `reuses` 记录 buffer 的复用映射。随后 `Scheduler.codegen` 遍历所有的 kernel 组，对每一组调用 `TritonScheduling.codegen_node` 生成 Triton kernel 的源代码，由 `define_kernel` 写入 `kernel_declarations`，再由 `call_kernel` 把调用语句写入 `wrapper_call`。接着为输出分配 buffer：新分配的写成 `buf = empty_strided_{device}(size, stride)`，复用已释放 buffer 的写成 `buf = reuse_buffer(reuses)`，复用时通过 `buffer_reuse_key` 匹配设备、dtype 和大小；原地操作则通过 `inplace_buffers` 让输入和输出共用参数。分配之后计算 grid，写出 `kernel_name[grid](args...)`，并记录 buffer 的生命周期。所有 kernel 处理完后，把 imports、header、prefix、各 kernel 和 wrapper_call 合并成最终的 wrapper.py，返回 wrapper 模块。这些机制的细节见 [15-Wrapper代码生成](15-Wrapper代码生成.md)，内存分配的算法见 [12-内存管理](12-内存管理.md)。

## 14.13 语义一致性与动态 shape

### 生成的代码必须与 eager 模式一致

Inductor 的一条设计约束是：生成的代码必须与 eager 模式（PyTorch 原生执行）的语义一致。这包括三个方面。数值精度上，生成的 kernel 必须产生与 eager 模式相同的数值结果。dtype 语义上，类型提升的规则必须与 PyTorch 一致。边界行为上，越界索引、NaN 的处理等行为必须一致。

源码中有三处与之对应的处理。`triton_compute_type()`（`triton.py:1041`）处理 fp16 和 bf16 到 fp32 的隐式向上类型转换，与 PyTorch 的计算精度对齐。`upcast_compute_type()` 保证低精度类型在计算时使用更高的精度。`check_dtype()` 在调试模式下验证生成的 Triton 表达式的 dtype 是否正确。

### 动态 shape 的符号化表示

Inductor 需要处理那些到运行时才能确定具体值的维度大小，也就是动态 shape。在代码生成里，动态 shape 用 SymPy 符号表示：`s0`、`s1` 等代表运行时才知道的大小；kernel 的参数里包含这些符号的值，它们通过 `KernelArgs.sizevars` 传递；Triton kernel 的 grid 维度可以是符号表达式，例如 `ceil(s0 / XBLOCK)`。

`KernelArgs.size` 方法（`common.py:1732`）把 SymPy 符号映射成 kernel 的参数名：

```python
def size(self, name: sympy.Symbol) -> str:
    return self._lookup("ks", self.sizevars, name)  # "ks0", "ks1" 等
```

生成的 wrapper 代码在运行时算出符号表达式的值，再传给 kernel。kernel 因此只需要编译一次，不同的大小由参数传入。

## 14.14 小结

Inductor 把指令选择做成了代码模板选择。`OpOverrides` 的每个方法是一条从 IR 操作到目标语言代码的规则，方法分派取代了代价比较；`Kernel` 的 loads、compute、stores 三段决定这些代码放在哪里。代价方面的优化交给另外两处：GPU 上是 Triton 的 autotuning，CPU 上是向量化宽度的选择。两个后端生成不同的语言，GPU 后端生成 Triton 而不是 PTX，CPU 后端生成 C++ 而不是 LLVM IR。这样做的理由是可移植、工程投入少、便于调试和部署，底层优化则交给 Triton 编译器和 C++ 编译器。

在类的组织上，三层各管一件事。`Kernel` 管三段式的代码组织，并用 `with` 语句安装 handler。`SIMDKernel` 管展平索引和 range tree。具体的 kernel 类管各自目标语言的代码生成：Triton 一侧是 `TritonKernel` 及其子类，C++ 一侧是 `CppKernel` 及其子类，后者使用嵌套循环，由 `CppKernelProxy` 在标量、向量化和二维分块三种 kernel 之间选择。两条路径共用 `Kernel` 的三段式结构和 CSE。CSE 的 store cache 让融合 kernel 里前一个节点的结果直接交给后一个节点，不经过全局内存；`remove_kernel_local_buffers()` 让 kernel 内部的中间 buffer 不出现在参数列表里。模板 kernel 为矩阵乘法、Flash Attention 这类操作提供手工优化的路径，与自动生成的路径互补，由调度阶段决定用哪一种。动态 shape 用 SymPy 符号在编译期表示运行时的大小，生成的 kernel 和 wrapper 把这些符号的具体值当作参数。

## 延伸阅读

1. *Engineering a Compiler* 第 10 章：指令选择的形式化理论和经典算法。
2. Triton 语言文档（https://triton-lang.org/ ）：Triton 的编程模型和 API。
3. *CUDA C++ Programming Guide*：GPU 的内存层次和编程模型。
4. Intel Intrinsics Guide（https://www.intel.com/intrinsics/ ）：x86 SIMD 指令参考。
5. "The Triton Compiler"（OpenAI 技术报告）：Triton 编译器的设计和 MLIR 后端。
6. LLVM TableGen 和指令选择的文档：用来对比 Inductor 和 LLVM 的指令选择实现。
