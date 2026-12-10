# 15 Wrapper 代码生成

wrapper 代码生成是 Inductor 编译流程的最后一个阶段。在此之前，调度器已经把 Inductor IR 划分成一组调度节点，kernel 代码生成又把每个节点编译成了独立的 kernel 函数（见 [14-Kernel代码生成](14-Kernel代码生成.md)）。这一章讨论怎样把这些彼此独立的 kernel 组装成一个可以直接调用的模块。wrapper 的输入是所有已编译的 kernel（Triton、C++、extern kernel）和 buffer 的元数据，输出是一个 Python 或 C++ 模块，`torch.compile` 在运行时调用的就是它。

本章先讲默认路径 `PythonWrapperCodegen` 的结构和工作过程，再讲子图、C++、FX IR 三条变体路径，最后列出从 `torch.compile` 到 Triton kernel 启动的完整调用栈，供查阅。内存规划部分只讲 wrapper 怎样使用分配的结果，`MemoryPlanner` 内部的分配算法见 [12-内存管理](12-内存管理.md)。

## 15.1 Kernel 是互相独立的函数

先回顾前面各阶段的产物：Dynamo 捕获 FX Graph，AOTAutograd 处理反向传播，Scheduler 把 IR 划分为调度节点，最后每个节点被生成为一个独立的 kernel 函数。一个 Triton kernel 如下：

```python
@triton.jit
def fused_relu_add_kernel(in_ptr0, in_ptr1, out_ptr0, xnumel, BLOCK_SIZE: tl.constexpr):
    xnumel = 1024 * 1024
    xoffset = tl.program_id(0) * BLOCK_SIZE
    xindex = xoffset + tl.arange(0, BLOCK_SIZE)
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + x0, xmask)
    tmp1 = tl.load(in_ptr1 + x0, xmask)
    tmp2 = tl.where(tmp0 > 0, tmp0, 0)
    tmp3 = tmp2 + tmp1
    tl.store(out_ptr0 + x0, tmp3, xmask)
```

一个 C++ CPU kernel 如下：

```cpp
extern "C" void kernel(float* in_out_ptr0, const float* in_ptr0) {
    #pragma omp parallel num_threads(6)
    {
        #pragma omp for
        for(int64_t x0 = 0; x0 < 16384; x0 += 1) {
            float tmp_acc0 = 0;
            for(int64_t x1 = 0; x1 < 1024; x1 += 4) {
                auto tmp0 = at::vec::Vectorized<float>::loadu(in_ptr0 + x1 + 1024*x0, 4);
                auto tmp1 = tmp0.floor();
                auto tmp2 = tmp0.ceil();
                tmp_acc0 = tmp_acc0 + tmp1 + tmp2;
            }
            in_out_ptr0[x0] = tmp_acc0;
        }
    }
}
```

这些 kernel 是独立的、可以单独编译的函数，但 PyTorch 用户不能直接调用它们，因为它们缺少下面五项内容：

1. **输入绑定**。用户传入的是 `(x, y, z)` 三个 tensor，kernel 需要知道哪一个对应 `in_ptr0`，哪一个对应 `in_ptr1`。
2. **中间 buffer 的分配**。matmul 的输出需要一块新的内存，由谁分配、分配多大，kernel 自己不知道。
3. **调用顺序**。多个 kernel 的执行顺序需要有人保证。
4. **内存复用**。kernel A 的输出 buffer 用完之后，能否交给 kernel B 复用。
5. **设备管理**。CUDA stream 的设置，以及切换设备的 guard。

wrapper 代码生成负责补上这五项。

## 15.2 Wrapper 与链接器的对应关系

传统编译器（例如 GCC）的流程分三段：

```
            编译器                 汇编器                 链接器
源码 (.c) ──────────> 汇编 (.s) ──────────> 目标文件 (.o) ──────────> 可执行程序 (a.out)
                    │                     │                       │
                    每个 .s 是一个        每个 .o 是二进制         把多个 .o 组合
                    独立函数的汇编文本     目标文件                 为可执行程序
```

Inductor 的流程可以逐段对应：

```
          Scheduler               Kernel Codegen           Wrapper Codegen
FX Graph ──────────> Scheduler Nodes ──────────> Kernels (.py/.cpp) ──────────> output_code.py
                         │                      │                           │
                  每个 node 是一个         每个 kernel 是               把所有 kernel 组合
                  独立的计算任务           独立的函数                   为可调用的 Python 函数
```

Kernel 代码生成相当于编译器，wrapper 代码生成相当于链接器，解决的是从目标代码到可执行程序这一步。这个类比的具体含义是：kernel 代码生成把每个调度节点翻译成一份独立的函数，相当于一个个目标文件；wrapper 代码生成把所有 kernel 组合成一个可调用的函数，相当于链接成可执行程序。后者的输入是所有已编译的 kernel 和 buffer 元数据，输出是一个完整的 Python（或 C++）模块，`torch.compile` 可以直接调用。

类比也有不对应的地方。链接器要做的符号解析，wrapper 不做，因为 wrapper 生成的代码是自包含的。wrapper 做的是另外三件事：运行时初始化（buffer 分配、stream 管理），内存布局（buffer 复用和内存规划），以及启动逻辑（kernel 调用序列）。

## 15.3 CodeGen 基类和两条子类线

所有 wrapper 类最终都继承自 `CodeGen` 基类（`torch/_inductor/codegen/common.py:1940`），通过统一的接口与上游的调度器交互。基类的定义如下：

```python
class CodeGen:
    def __init__(self) -> None:
        super().__init__()
        self.exit_stack = contextlib.ExitStack()

    def __enter__(self) -> Self:
        self.exit_stack.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.exit_stack.__exit__(exc_type, exc_val, exc_tb)
```

`CodeGen` 只有一个 `ExitStack`，用来管理嵌套的上下文管理器，并提供 `with` 语句的支持。wrapper 的代码生成过程要用到大量嵌套的缩进（函数体、with 块、if 分支等），有了 `ExitStack`，即使在异常情况下，缩进也能被正确恢复。

`CodeGen` 有两个子类方向，一个负责 kernel 的内部，一个负责 kernel 的外部：

```
CodeGen (common.py:1940)
│
├── Kernel (common.py:1953)
│   ├── TritonKernel
│   ├── CppKernel
│   ├── CppBackendKernel
│   └── ...
│
└── PythonWrapperCodegen (wrapper.py:838)
    ├── CppWrapperCpu
    ├── SubgraphPythonWrapper
    └── ...（其余子类见 15.14 节）
```

`Kernel` 的子类负责生成单个 kernel 的内部代码，包括循环、运算和访存；`PythonWrapperCodegen` 及其子类负责生成调用这些 kernel 的外层 wrapper。两条线在调度器的安排下配合：调度器先用 `Kernel` 生成每个 kernel 的代码，再用 `PythonWrapperCodegen` 把所有 kernel 的调用串起来。

默认走的是 Python wrapper 路径，也就是 `PythonWrapperCodegen`，它生成 Python 源码。它的子类 `CppWrapperCpu` 生成 CPU 的 C++ 源码。`CppWrapperCpu` 有两个子类：`CppWrapperCpuArrayRef` 做栈分配优化，`CppWrapperGpu` 生成 GPU 的 C++ 源码；`CppWrapperMps` 又继承自 `CppWrapperGpu`，生成 Metal 的 Objective-C++ 源码。各个类在后面各节分别讲，完整的继承关系在 15.14 节汇总。

## 15.4 PythonWrapperCodegen 的输出文件

### 输出文件由哪些段拼成

`PythonWrapperCodegen`（`torch/_inductor/codegen/wrapper.py:838`）是默认使用的 wrapper 实现。它最终产出一个完整的 Python 源码文件，里面有 import 语句、kernel 定义、wrapper 函数和 benchmark harness。`__init__` 为文件的每个逻辑段各初始化一个 `IndentedBuffer`：

```python
class PythonWrapperCodegen(CodeGen):
    def __init__(self):
        super().__init__()
        self._names_iter: Iterator[int] = count()
        self.args_to_buffers: dict[str, ...] = {}
        # ── 输出文件的各个逻辑段 ──
        self.imports = IndentedBuffer()            # import 语句
        self.header = IndentedBuffer()             # 全局变量定义、工具函数
        self.prefix = IndentedBuffer()             # kernel 等待、函数签名、输入绑定
        self.suffix = IndentedBuffer()             # 函数结束后的附加代码
        self.kernel_declarations = IndentedBuffer()# kernel 函数声明
        self.wrapper_call = IndentedBuffer()       # 核心的 wrapper 函数体
        self.kernel_autotune_defs = IndentedBuffer()   # autotune 定义
        self.kernel_autotune_calls = IndentedBuffer()  # autotune 调用
        self.subgraph_definitions = IndentedBuffer()   # 子图定义
        # ── 内存管理状态 ──
        self.allocated = OrderedSet[BufferName]()  # 已分配的 buffer
        self.freed = OrderedSet[BufferName]()       # 已释放的 buffer
        self.reuses: dict[BufferName, BufferName] = {}  # buffer 复用映射
        # ── 其他状态 ──
        self.lines: list[Line] = []                # WrapperLine IR（中间表示）
        self.declare = ""          # 变量声明前缀（Python: ""，C++: "auto "）
        self.ending = ""           # 语句后缀（Python: ""，C++: ";"）
        self.comment = "#"         # 注释符号（Python: "#"，C++: "//"）
        ...
```

这些 `IndentedBuffer` 最后按固定的顺序拼接成输出文件，理解了这个顺序，也就理解了 wrapper 输出的整体结构。`generate` 方法（wrapper.py:1448）是 wrapper 生成的总入口，它调用 `_generate` 按下面的顺序拼接：

```python
def _generate(self, is_inference):
    ...
    # 第一段：import 语句
    result.splice(self.imports)
    result.writeline("")

    # 第二段：全局变量和工具函数（header）
    result.splice(self.header)

    # 第三段：子图定义
    result.splice(self.subgraph_definitions)

    # 第四段：prefix（kernel 等待 + 函数签名 + 输入绑定）
    self.finalize_prefix()
    result.splice(self.prefix)

    # 第五段：wrapper 函数体（带缩进）
    with result.indent(wrapper_call_indent):
        result.splice(self.wrapper_call)

    # 第六段：suffix 和结束代码
    result.splice(self.suffix)
    self.generate_after_suffix(result)
    self.generate_end(result)
    self.add_benchmark_harness(result)

    return (result.getvaluewithlinemap(),
            self.kernel_declarations.getvaluewithlinemap())
```

返回值有两项：`result.getvaluewithlinemap()` 是输出文件的内容，`self.kernel_declarations.getvaluewithlinemap()` 是 kernel 声明段的内容。输出文件的整体结构如下：

```
┌─────────────────────┬───────────────────────────────────────────────
│ 1. imports          │ from ctypes import ...
│                     │ import torch
│                     │ from torch._inductor.async_compile ...
├─────────────────────┼───────────────────────────────────────────────
│ 2. header           │ aten = torch.ops.aten
│                     │ assert_size_stride = ...
│                     │ empty_strided_cpu = ...
│                     │ async_compile = AsyncCompile()
├─────────────────────┼───────────────────────────────────────────────
│ 3. kernel           │ cpp_fused_0 = async_compile.cpp_pybinding(
│    declarations     │     [...], '''kernel code''')
│    （嵌入其中）      │ 或者
│                     │ triton_fused_1 = async_compile.triton(...)
├─────────────────────┼───────────────────────────────────────────────
│ 4. prefix           │ async_compile.wait(globals())        ← kernel 编译等待
│                     │ del async_compile
│                     │ def call(args):                      ← 函数签名
│                     │     arg0_1, arg1_1 = args            ← 输入解包
│                     │     args.clear()
│                     │     assert_size_stride(arg0_1, ...)  ← 输入校验
│                     │     s0 = arg0_1.size(0)              ← 动态形状提取
├─────────────────────┼───────────────────────────────────────────────
│ 5. wrapper_call     │     buf0 = empty_strided_cuda(...)   ← buffer 分配
│    （函数体）        │     triton_fused_0.run_with_args(...) ← kernel 调用 1
│                     │     buf1 = buf0; del buf0  # reuse   ← buffer 复用
│                     │     cpp_fused_1(buf1, ...)           ← kernel 调用 2
│                     │     return (buf1, )                  ← 返回输出
├─────────────────────┼───────────────────────────────────────────────
│ 6. suffix +         │ def benchmark_compiled_module(...):
│    benchmark harness│     ...
│                     │ if __name__ == "__main__":
│                     │     compiled_module_main(...)
└─────────────────────┴───────────────────────────────────────────────
```

### write_header：import 语句和全局变量

wrapper 对象在 `__init__` 里就已经开始生成代码。`write_header`（wrapper.py:961）生成 import 语句和全局变量：

```python
def write_header(self):
    self.imports.splice("""
        from ctypes import c_void_p, c_long, c_int
        import torch
        import math
        import random
        import os
        import tempfile
        from math import inf, nan
        from torch._inductor.hooks import run_intermediate_hooks
        from torch._inductor.utils import maybe_profile
        from torch._inductor.codegen.memory_planning import _align as align
        from torch import device, empty_strided
        from torch._inductor.async_compile import AsyncCompile
        from torch._inductor.select_algorithm import extern_kernels
    """, strip=True)
    self.header.splice("""
        aten = torch.ops.aten
        inductor_ops = torch.ops.inductor
        assert_size_stride = torch._C._dynamo.guards.assert_size_stride
        empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
        empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
        reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
        alloc_from_pool = torch.ops.inductor._alloc_from_pool
        async_compile = AsyncCompile()
    """, strip=True)
```

这些 import 和全局变量是 wrapper 在运行时要用到的基础设施：

- `async_compile`：异步编译系统，kernel 可以在后台编译。
- `empty_strided_cpu`、`empty_strided_cuda`：按给定的 shape 和 stride 分配空 tensor，是 buffer 分配的核心。
- `assert_size_stride`：校验输入 tensor 的 shape 和 stride。
- `reinterpret_tensor`：`WrapperLine` 里的 `ReinterpretLine`（wrapper.py:649）所对应的全局变量。

### write_prefix：函数入口

`write_prefix`（wrapper.py:1177）生成函数的入口部分：

```python
def write_prefix(self):
    assert self.launcher_fn_name is not None
    self.write_async_compile_wait()       # 等待 kernel 编译完成
    prefix_indent = self.write_launcher_fn_call_get_indent()  # def call(args):

    with self.prefix.indent(prefix_indent):
        if graph_input_names := self.get_graph_input_names():
            self.write_args(graph_input_names)    # arg0_1, arg1_1 = args
        self.codegen_inputs()                      # 动态形状提取
        self.codegen_input_size_and_nan_asserts()  # 输入校验
```

它依次做五件事：`write_async_compile_wait` 写出等待 kernel 编译完成的代码；`write_launcher_fn_call_get_indent` 写出函数签名 `def call(args):` 并返回函数体的缩进；`write_args` 解包输入；`codegen_inputs` 提取动态形状；`codegen_input_size_and_nan_asserts` 写出输入校验。

`write_args` 生成的代码：

```python
# 输入解包
arg0_1, arg1_1, arg2_1 = args
args.clear()  # 清空 args 以释放引用
```

`codegen_inputs` 的主要任务是提取动态形状，也就是把输入 tensor 每一维的大小绑定到一个局部变量：

```python
def codegen_input_symbol_assignment(self, name, value, bound_vars):
    if isinstance(value, ir.TensorBox):
        for dim, size in enumerate(value.get_size()):
            if isinstance(size, sympy.Symbol) and size not in bound_vars:
                code.writeline(f"{size} = {sizeof(name)}[{dim}]")
                bound_vars.add(size)
```

生成的代码：

```python
s0 = arg0_1.size(0)   # M
s1 = arg0_1.size(1)   # K
s2 = arg1_1.size(1)   # N
```

符号变量 `s0`、`s1`、`s2` 在后面的 buffer 分配和 kernel 调用里被大量引用。wrapper 代码里不写死任何一维的大小，全部在运行时从输入读取，动态形状就是这样支持的。

## 15.5 WrapperLine：wrapper 函数体的中间表示

wrapper 的函数体不是直接写成 Python 代码的。它先生成一份中间表示，也就是一个 `WrapperLine` 对象的列表，这样内存规划可以在输出代码之前进行。`PythonWrapperCodegen` 用 `self.lines: list[Line]` 保存这份列表，其中每个元素是一个 `WrapperLine` 实例。按文件中的定义顺序，主要的类型如下：

```
WrapperLine (wrapper.py:354)
│
├── EnterSubgraphLine (360)
├── CommentLine (376)
├── ExitSubgraphLine (388)
│
├── ExternKernelAllocLine (wrapper.py:450)
│     └── ExternKernelOutLine (wrapper.py:464)
│
├── FreeLine (497)
├── KernelCallLine (wrapper.py:510)
│
└── MemoryPlanningLine (wrapper.py:564)
      ├── AllocateLine (592)
      ├── FreeIfNotReusedLine (623)
      ├── ReinterpretLine (649)
      └── ReuseLine (669)
```

`MemoryPlanningLine`（wrapper.py:564）是参与内存规划的那一类，`AllocateLine`、`FreeIfNotReusedLine`、`ReuseLine`、`ReinterpretLine` 都从它派生。`KernelCallLine`（wrapper.py:510）表示一次 kernel 调用。`ExternKernelAllocLine`（wrapper.py:450）和 `ExternKernelOutLine`（wrapper.py:464）负责 extern kernel 的分配和输出。`EnterSubgraphLine`（wrapper.py:360）和 `ExitSubgraphLine`（wrapper.py:388）标记子图的进入和退出。此外还有 `CommentLine`（wrapper.py:376）和 `FreeLine`（wrapper.py:497）。

每种 `WrapperLine` 都有两个方法：

- `plan(state)`：第一遍，做内存规划，决定 buffer 能否复用。
- `codegen(code)`：第二遍，把代码输出到 `IndentedBuffer`。

两遍分开，是 buffer 复用能够实现的前提。

## 15.6 从 SchedulerNode 到 wrapper 代码：三个阶段

从调度器交出节点到输出 wrapper 代码，一共分三个阶段：收集 `WrapperLine`、内存规划、输出代码。对每个 `WrapperLine` 来说，后两个阶段就是它的 `plan` 和 `codegen` 两个方法，所以这两步也叫做两遍处理。

### 第一个阶段：收集 WrapperLine

调度器每处理一个节点，就通过 `V.graph.wrapper_code` 的各个方法向 `self.lines` 追加 `WrapperLine`。这个阶段的产出是一组有序的指令，描述 wrapper 函数体的结构：

```python
self.lines = [
    EnterDeviceContextManagerLine(device_idx=0),
    AllocateLine(buf0),
    KernelCallLine("triton_fused_0", ...),
    FreeIfNotReusedLine(buf0),
    AllocateLine(buf1),
    KernelCallLine("triton_fused_1", ...),
    FreeIfNotReusedLine(buf1),
    AllocateLine(buf2),
    KernelCallLine("cpp_kernel_0", ...),
    ExitDeviceContextManagerLine(),
    ...
]
```

### 第二个阶段：内存规划

`run_wrapper_ir_passes`（wrapper.py:1633）执行内存规划：

```python
def run_wrapper_ir_passes(self, is_inference: bool):
    if is_inference and config.memory_planning:
        self.memory_plan()       # 完整内存规划（推理模式）
    else:
        self.memory_plan_reuse() # 仅做 buffer 复用（训练模式）
```

条件是推理模式并且 `config.memory_planning` 打开；推理模式下 Inductor 默认启用它（见 15.15）。这时 `MemoryPlanner`（`torch/_inductor/codegen/memory_planning.py`）做完整的内存规划，把多个 buffer 安排到同一个内存池的不同偏移位置上。否则调用 `memory_plan_reuse`，只做 buffer 到 buffer 的复用。训练模式走的就是这条分支，原因在于训练时的峰值内存更高，完整的规划可能反而让峰值上升。

### 第三个阶段：输出代码

`_generate` 遍历内存规划之后的 `self.lines`，对每个 `WrapperLine` 调用 `codegen`，把代码写进 `self.wrapper_call`：

```python
with self.set_writeline(self.wrapper_call.writeline):
    for line in self.lines:
        if isinstance(line, WrapperLine):
            line.codegen(self.wrapper_call)
        else:
            self.wrapper_call.writeline(line)
```

三个阶段合在一起如下图所示。第一个阶段里，调度器通过 `codegen_allocation(buf)`、`call_kernel(node)`、`codegen_free(buf)` 三个调用，分别向 `self.lines` 写入 `AllocateLine`、`KernelCallLine` 和 `FreeIfNotReusedLine`；第二个阶段只处理 `MemoryPlanningLine`，用 `plan` 的返回值替换原来的行；第三个阶段对每一行调用 `codegen`。图里 `ReuseLine(buf_in, buf0)` 表示 buf0 复用了前面已经释放的 `buf_in` 的内存，第三个阶段据此输出 `buf0 = buf_in; del buf_in`。

```
  Scheduler 阶段                   内存规划阶段                    代码生成阶段
  ──────────────                  ──────────────                 ──────────────

  对每个 SchedulerNode:            run_wrapper_ir_passes()         _generate()
  │                                │                              │
  ├─ codegen_allocation(buf)       对 self.lines 中的              对 self.lines 中的
  │  └─ self.writeline(           每个 MemoryPlanningLine:       每个 WrapperLine:
  │     AllocateLine(buf))         │                              │
  │                                ├─ AllocateLine.plan()         ├─ AllocateLine.codegen()
  ├─ call_kernel(node)             │  └─ 尝试匹配已释放的         │  └─ 输出: buf0 = empty_strided_...
  │  └─ self.writeline(           │     buffer → ReuseLine       │
  │     KernelCallLine(...))       │                              ├─ ReuseLine.codegen()
  │                                ├─ FreeIfNotReusedLine.plan()  │  └─ 输出: buf1 = buf0; del buf0
  ├─ codegen_free(buf)             │  └─ 将自己推入等待队列       │
  │  └─ self.writeline(           │                              ├─ KernelCallLine.codegen()
  │     FreeIfNotReusedLine(buf))  └─ 返回修改后的 Line 列表      │  └─ 输出: kernel.run_with_args(...)
  │                                                                │
  ▼                                                                ▼
  self.lines = [                       self.lines = [                wrapper_call:
    AllocateLine(buf0),                  ReuseLine(buf_in, buf0),     buf0 = buf_in; del buf_in
    FreeIfNotReusedLine(buf0),           NullLine,  ← (buf0 被 Reuse)   kernel0(buf0, ...)
    AllocateLine(buf1),                  AllocateLine(buf1),          buf1 = empty_strided_...
    FreeIfNotReusedLine(buf1),           FreeIfNotReusedLine(buf1),   kernel1(buf1, ...)
    ...                                  ...                          ...
  ]                                    ]
```

## 15.7 Buffer 的分配与复用

Buffer 的生命周期管理是 wrapper 的主要职责之一。下面用一个具体例子说明：两个 kernel 顺序执行，kernel1 输出 buf0，kernel2 输出 buf1。

不复用时，wrapper 生成的代码是：

```python
buf0 = empty_strided_cuda((s0, s2), (s2, 1), torch.float32)  # 分配 buf0
triton_kernel1.run_with_args(buf0, ...)                        # 使用 buf0
del buf0                                                       # 释放 buf0
buf1 = empty_strided_cuda((s0, s2), (s2, 1), torch.float32)  # 分配 buf1
triton_kernel2.run_with_args(buf1, ...)                        # 使用 buf1
return (buf1,)                                                 # 返回 buf1
```

两次分配，两次内存申请。

使用复用时，如果 buf0 的生命周期在 kernel1 之后结束，而 buf1 需要同样大小的 buffer，生成的代码是：

```python
buf0 = empty_strided_cuda((s0, s2), (s2, 1), torch.float32)  # 分配 buf0
triton_kernel1.run_with_args(buf0, ...)                        # 使用 buf0
buf1 = buf0; del buf0  # reuse                                 # 复用 buf0 的内存
triton_kernel2.run_with_args(buf1, ...)                        # 使用 buf1（实际是 buf0 的内存）
return (buf1,)                                                 # 返回 buf1
```

一次分配，buf1 直接使用 buf0 的内存。

复用决策发生在 `AllocateLine.plan`（wrapper.py:593）里：

```python
@dataclasses.dataclass
class AllocateLine(MemoryPlanningLine):
    node: BufferLike

    def plan(self, state: MemoryPlanningState) -> MemoryPlanningLine:
        if self.node.get_name() in V.graph.removed_buffers:
            return NullLine(self.wrapper)

        # 尝试复用一个刚被释放的 buffer
        key = buffer_reuse_key(self.node)
        if config.allow_buffer_reuse and key in state:
            free_line = state.pop(key)
            free_line.is_reused = True
            return ReuseLine(self.wrapper, free_line.node, self.node)  # 返回复用

        return self  # 没有可复用的，保持原样分配
```

这个方法先看 buffer 是否在 `V.graph.removed_buffers` 里，是的话返回一个 `NullLine`。否则用 `buffer_reuse_key` 算出复用的键；如果 `config.allow_buffer_reuse` 打开，并且状态里已经有同键的已释放 buffer，就把它取出来，标记 `is_reused = True`，并把这条分配行换成 `ReuseLine`。没有可复用的，返回自身，按原样分配。

`FreeIfNotReusedLine.plan` 把自己放进等待复用的队列：

```python
@dataclasses.dataclass
class FreeIfNotReusedLine(MemoryPlanningLine):
    node: BufferLike
    is_reused: bool = False

    def plan(self, state: MemoryPlanningState) -> MemoryPlanningLine:
        ...
        if config.allow_buffer_reuse:
            state.push(buffer_reuse_key(self.node), self)  # 入队，等待后续 AllocateLine 匹配
        return self
```

只有 `config.allow_buffer_reuse` 打开时才入队，等待后面的 `AllocateLine` 来匹配。

整个内存规划过程在 `memory_plan_reuse` 方法里（wrapper.py:1600）：

```python
def memory_plan_reuse(self):
    # 两遍扫描：
    # 第一遍：对所有 MemoryPlanningLine 调用 plan()
    #   - AllocateLine 尝试匹配已释放的 buffer
    #   - FreeIfNotReusedLine 将自己注册到等待队列
    planning_states = [MemoryPlanningState()]
    for i in range(len(self.lines)):
        line = self.lines[i]
        if isinstance(line, MemoryPlanningLine):
            self.lines[i] = line.plan(planning_states[-1])
```

它按顺序扫描 `self.lines`，对每个 `MemoryPlanningLine` 调用 `plan`，并用返回值替换原来的行。规划状态保存在 `planning_states` 列表的最后一个元素里。

实际的分配代码由 `make_buffer_allocation` 方法（wrapper.py:2743）生成：

```python
def make_allocation(self, name, device, dtype, shape, stride, allocation_shape=None):
    codegen_shape_tuple = self.codegen_python_shape_tuple(shape)
    codegen_stride_tuple = self.codegen_python_shape_tuple(stride)
    if device.type in ("cpu", "cuda", "xpu"):
        out = (
            f"{name} = empty_strided_{device.type}("
            f"{codegen_allocation_shape_tuple}, "
            f"{codegen_stride_tuple}, "
            f"{dtype})"
        )
    return out
```

设备类型决定调用哪个分配函数，`cpu`、`cuda`、`xpu` 分别对应 `empty_strided_cpu`、`empty_strided_cuda`、`empty_strided_xpu`；shape 和 stride 由 `codegen_python_shape_tuple` 转成代码里的元组。

## 15.8 Kernel 调用的生成

每个 kernel 的调用由 `KernelCallLine` 触发，最后走到 `_generate_kernel_call_helper` 方法（wrapper.py:2530）。

对于 Triton kernel，生成的调用代码形如：

```python
triton_fused_0.run_with_args(
    buf0, arg2_1, buf1,
    s0 * s2,
    BLOCK_SIZE=1024,
    grid=((s0 * s2 + 1024 - 1) // 1024,),
)
```

流程分三步：`prepare_triton_kernel_call` 准备调用参数；`write_get_raw_stream` 获取当前的 CUDA stream；生成 `kernel_name.run_with_args(...)` 调用。

对于 extern kernel（例如 cuBLAS），生成的是直接的 Python 函数调用：

```python
torch._C._blas_matmul(arg0_1, arg1_1, out=buf0)
```

## 15.9 一个真实的 output_code.py

下面是一次实际编译得到的完整 `output_code.py`（取自 debug 目录），场景是最简单的单 kernel，其中带序号的注释是为讲解加的：

```python
# AOT ID: ['0_inference']
from ctypes import c_void_p, c_long, c_int
import torch
import math
import random
import os
import tempfile
from math import inf, nan
from cmath import nanj
from torch._inductor.hooks import run_intermediate_hooks
from torch._inductor.utils import maybe_profile
from torch._inductor.codegen.memory_planning import _align as align
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.select_algorithm import extern_kernels

aten = torch.ops.aten
inductor_ops = torch.ops.inductor
_quantized = torch.ops._quantized
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
assert_alignment = torch._C._dynamo.guards.assert_alignment
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
alloc_from_pool = torch.ops.inductor._alloc_from_pool
async_compile = AsyncCompile()
empty_strided_p2p = torch._C._distributed_c10d._SymmetricMemory.empty_strided_p2p


# ── Kernel 定义（通过异步编译） ──
cpp_fused_add_ceil_floor_sum_0 = async_compile.cpp_pybinding(['float*', 'const float*'], '''
#include <torch/csrc/inductor/cpp_prefix.h>
extern "C"  void kernel(float* in_out_ptr0,
                       const float* in_ptr0)
{
    auto out_ptr0 = in_out_ptr0;
    #pragma omp parallel num_threads(6)
    {
        int tid = omp_get_thread_num();
        {
            #pragma omp for
            for(int64_t x0=0; x0<16384; x0+=1)
            {
                float tmp_acc0 = 0;
                at::vec::Vectorized<float> tmp_acc0_vec = at::vec::Vectorized<float>(0);
                for(int64_t x1=0; x1<1024; x1+=4)
                {
                    auto tmp0 = at::vec::Vectorized<float>::loadu(
                        in_ptr0 + x1 + 1024*x0, 4);
                    auto tmp1 = tmp0.floor();
                    auto tmp2 = tmp0.ceil();
                    auto tmp3 = tmp1 + tmp2;
                    tmp_acc0_vec = tmp_acc0_vec + tmp3;
                }
                tmp_acc0 = tmp_acc0 + at::vec::vec_reduce_all<float, 1>(
                    [](auto& x, auto& y) { return x + y; }, tmp_acc0_vec);
                in_out_ptr0[x0] = static_cast<float>(tmp_acc0);
            }
        }
        #pragma omp single
        {
            for(int64_t x0=0; x0<16384; x0+=4)
            {
                auto tmp0 = at::vec::Vectorized<float>::loadu(out_ptr0 + x0, 4);
                auto tmp1 = static_cast<float>(1.0);
                auto tmp3 = tmp0 + at::vec::Vectorized<float>(tmp1);
                tmp3.store(in_out_ptr0 + x0);
            }
        }
    }
}
''')


async_compile.wait(globals())
del async_compile

def call(args):
    arg0_1, = args                       # ① 输入解包
    args.clear()
    assert_size_stride(arg0_1, (32, 512, 1024), (524288, 1024, 1))  # ② 输入校验
    buf0 = empty_strided_cpu((32, 512), (512, 1), torch.float32)     # ③ buffer 分配
    buf1 = buf0; del buf0  # reuse                                    # ④ buffer 复用
    cpp_fused_add_ceil_floor_sum_0(buf1, arg0_1)                     # ⑤ kernel 调用
    del arg0_1                                                        # ⑥ 释放输入
    return (buf1, )                                                   # ⑦ 返回输出


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    arg0_1 = rand_strided((32, 512, 1024), (524288, 1024, 1),
                          device='cpu', dtype=torch.float32)
    fn = lambda: call([arg0_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_module('None', benchmark_compiled_module);
```

文件的第一行是 `# AOT ID: ['0_inference']`，即这次编译产物的 AOT ID。之后依次是 import 和全局变量、通过 `async_compile.cpp_pybinding` 嵌入的 kernel 定义、`async_compile.wait(globals())`、`call` 函数，以及末尾的 benchmark harness。`call` 函数里的七个步骤如下：

| 步骤 | 代码 | 说明 |
|------|------|------|
| ① | `arg0_1, = args` | 从 args 列表解包输入 |
| ② | `assert_size_stride(...)` | 校验输入的 shape 和 stride |
| ③ | `buf0 = empty_strided_cpu(...)` | 分配中间 buffer |
| ④ | `buf1 = buf0; del buf0  # reuse` | buf0 直接复用为 buf1，零拷贝 |
| ⑤ | `cpp_fused_..._0(buf1, arg0_1)` | 调用已编译的 kernel |
| ⑥ | `del arg0_1` | 释放输入引用，让 GC 尽早回收 |
| ⑦ | `return (buf1, )` | 返回输出 |

步骤④是 buffer 复用：buf0 分配之后立刻被复用为 buf1，因为 `ReuseLine` 发现 buf0 和 buf1 的大小完全一致。这个决定是在内存规划的扫描中做出的。

## 15.10 完整追踪：matmul + relu + add

### 场景

考虑下面这个模型：

```python
@torch.compile
def model(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor):
    # Step 1: matmul
    matmul_result = torch.mm(x, y)           # [M, K] x [K, N] → [M, N]
    # Step 2: fused relu + add
    result = torch.relu(matmul_result) + z   # [M, N] + [M, N] → [M, N]
    return result
```

经过调度之后得到两个 kernel：

- Kernel 1：cuBLAS matmul（extern kernel），输入是 `[x, y]`，输出是 `[matmul_buf]`。
- Kernel 2：Triton 的 fused relu + add，输入是 `[matmul_buf, z]`，输出是 `[result_buf]`。

各个 buffer 都是 float32，都在 CUDA 上，形状如下：

| buffer | 形状 |
|---|---|
| `x` | `[M, K]` |
| `y` | `[K, N]` |
| `z` | `[M, N]` |
| `matmul_buf` | `[M, N]` |
| `result_buf` | `[M, N]` |

### PythonWrapperCodegen 生成的代码

这个场景对应的 wrapper 代码如下。import 和全局变量的写法与 15.9 的例子相同，这里只列出多出来的四行；`call` 函数里的注释是为讲解加的。

```python
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph
from torch._inductor.utils import triton_call_size_hint

# ── Kernel 定义 ──
triton_fused_relu_add_0 = async_compile.triton('fused_relu_add_0', '''
import triton
import triton.language as tl

@triton.jit
def fused_relu_add_0(in_ptr0, in_ptr1, out_ptr0, xnumel,
                      BLOCK_SIZE: tl.constexpr):
    xoffset = tl.program_id(0) * BLOCK_SIZE
    xindex = xoffset + tl.arange(0, BLOCK_SIZE)
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + x0, xmask)
    tmp1 = tl.load(in_ptr1 + x0, xmask)
    tmp2 = tl.where(tmp0 > 0, tmp0, 0)
    tmp3 = tmp2 + tmp1
    tl.store(out_ptr0 + x0, tmp3, xmask)
''')

async_compile.wait(globals())
del async_compile

def call(args):
    arg0_1, arg1_1, arg2_1 = args       # x, y, z
    args.clear()

    # ── 动态形状提取 ──
    s0 = arg0_1.size(0)                  # M
    s1 = arg0_1.size(1)                  # K
    s2 = arg1_1.size(1)                  # N

    # ── 输入校验 ──
    assert_size_stride(arg0_1, (s0, s1), (s1, 1))
    assert_size_stride(arg1_1, (s1, s2), (s2, 1))
    assert_size_stride(arg2_1, (s0, s2), (s2, 1))

    # ── CUDA stream ──
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)

        # ── Buffer 分配：matmul 输出 ──
        buf0 = empty_strided_cuda((s0, s2), (s2, 1), torch.float32)

        # ── Kernel 1: cuBLAS matmul ──
        torch._C._blas_matmul(arg0_1, arg1_1, out=buf0)

        # ── Buffer 复用：matmul_buf → result_buf ──
        # (如果 matmul_buf 不再需要，可以原地复用)
        buf1 = buf0; del buf0  # reuse

        # ── Kernel 2: fused relu + add (Triton) ──
        triton_fused_relu_add_0.run_with_args(
            buf1, arg2_1, buf1,            # 输入 buf1, z；输出原地写入 buf1
            s0 * s2,                        # xnumel
            BLOCK_SIZE=1024,
            grid=((s0 * s2 + 1024 - 1) // 1024,),
            stream=stream0,
        )

        del arg2_1
        return (buf1, )
```

### 生成代码里的四个设计点

**为什么调用 `args.clear()`。**

```python
arg0_1, arg1_1, arg2_1 = args
args.clear()
```

`args.clear()` 清空调用方传进来的参数列表，减少引用计数，让不再需要的 tensor 可以尽早回收。对大 tensor 来说这一点尤其重要：如果不 clear，原始的 args 列表会一直持有 tensor 的引用，直到 wrapper 函数返回。

**为什么动态形状用 `size()` 而不写死数值。**

```python
s0 = arg0_1.size(0)   # M
s1 = arg0_1.size(1)   # K
s2 = arg1_1.size(1)   # N
```

`torch.compile` 的一个基本承诺是支持动态形状，同一份编译结果要能处理大小不同的输入。所以所有维度都在运行时计算，代码里不写死数值。

**为什么 buffer 可以复用。**

```python
buf1 = buf0; del buf0  # reuse
```

buf0 是 matmul 的输出，读它的只有下一个 kernel。下一个 kernel 的输出 buf1 需要一个 `[M, N]` 的 float32 buffer，和 buf0 完全匹配，所以直接复用这块内存，省掉一次分配。再进一步，fused relu + add 是逐元素操作，输出和输入的大小完全一致，所以可以原地写入，输出直接覆盖输入。生成的 wrapper 代码里，buf1 既是 kernel 2 的输入参数，也是它的输出参数。

**为什么需要 DeviceGuard。**

```python
with torch.cuda._DeviceGuard(0):
    torch.cuda.set_device(0)
    ...
```

用户有多个 GPU 时，kernel 要在正确的设备上执行。`_DeviceGuard` 是一个轻量的设备切换 guard：只有当前设备不是目标设备时才执行 `set_device`，避免了不必要的设备切换开销。

## 15.11 子图的 wrapper：SubgraphPythonWrapperCodegen

Inductor 支持 `torch.cond`（条件执行）和 `torch.while_loop`（循环）这类控制流原语。它们在编译时生成嵌套的子图（subgraph）。每个子图需要自己的 wrapper 函数，同时共享父 wrapper 的状态，包括 kernel 定义、import 等：

```
┌───────────────────────────────────────────────────
│  Parent Wrapper (PythonWrapperCodegen)
│  ┌───────────────────────────────────────────────
│  │ imports / header / kernel declarations
│  └───────────────────────────────────────────────
│  def call(args):
│      ...
│      # 条件执行
│      if condition:
│          true_subgraph(args)
│      else:
│          false_subgraph(args)
│      ...
│
│  def true_subgraph(args):      ◄── SubgraphPythonWrapperCodegen
│      ...
│      return (result,)
│
│  def false_subgraph(args):     ◄── SubgraphPythonWrapperCodegen
│      ...
│      return (result,)
└───────────────────────────────────────────────────
```

`SubgraphPythonWrapperCodegen`（`torch/_inductor/codegen/wrapper.py:3301`）继承自 `PythonWrapperCodegen`，并改写了几个方法，避免重复生成父 wrapper 已经生成过的内容：

```python
class SubgraphPythonWrapperCodegen(PythonWrapperCodegen):
    def __init__(self, subgraph_name, parent_wrapper, partition_signatures=None):
        self.subgraph_name = subgraph_name
        self.parent_wrapper = parent_wrapper
        self.partition_signatures = partition_signatures
        super().__init__()

    def write_header(self):
        pass  # 不写 header，由 parent 负责

    def write_async_compile_wait(self):
        pass  # 不等待异步编译，由 parent 负责

    def next_kernel_suffix(self):
        # 确保子图间的 kernel 名不冲突
        return self.parent_wrapper.next_kernel_suffix()
```

三个改写的方法分别省掉了 header 和等待异步编译的代码，并且不再自己生成 kernel 名的后缀：`next_kernel_suffix` 直接向父 wrapper 要后缀，这样不同子图之间的 kernel 名不会冲突。子图 wrapper 的输出最后嵌入父 wrapper 的 `subgraph_definitions` 段。

## 15.12 C++ wrapper 路径：消除 Python 开销

### Python wrapper 的运行时开销

Python wrapper 灵活，但有固定的运行时开销：

1. **函数调用开销**：Python 函数调用的解释器开销约为 100–200 ns。
2. **内存分配开销**：每次 `torch.empty()` 调用约 2–5 μs。
3. **属性查找开销**：`tensor.size(0)`、`tensor.data_ptr()` 这类调用。
4. **动态分发开销**：Python 的 duck typing 和 method resolution。

模型由许多小 kernel 组成时（例如 embedding lookup、小 matmul、激活函数），这些 Python 开销会累积到显著的比例。下图是小 kernel 场景下的时间分解，每个 kernel 只执行 2–3 μs，而夹在两次 kernel 执行之间的 Python 开销是 5 μs，比 kernel 本身还慢：

```
┌────────────┬──────────────┬───────────────┬─────────────────
│ kernel 1   │ Python 开销  │ kernel 2      │ Python 开销
│ 3 μs       │ 5 μs         │ 2 μs          │ 5 μs
│            │ 比 kernel    │               │ 比 kernel
│            │ 还慢         │               │ 还慢
└────────────┴──────────────┴───────────────┴─────────────────
```

C++ wrapper 把 wrapper 函数体从 Python 编译成 C++，上面这些 Python 层面的开销随之消失。

### CppWrapperCpu

`CppWrapperCpu`（`torch/_inductor/codegen/cpp_wrapper_cpu.py:51`）继承自 `PythonWrapperCodegen`。它复用父类的整体结构和 IR 生成逻辑，只在最后输出代码的阶段把 Python 语法换成 C++ 语法，做法是改写 `__init__` 里的几个字符串字段：

```python
class CppWrapperCpu(PythonWrapperCodegen):
    def __init__(self):
        ...
        self.declare = "auto "           # Python: ""  → C++: "auto "
        self.declare_maybe_reference = "decltype(auto) "
        self.ending = ";"                # Python: ""  → C++: ";"
        self.comment = "//"              # Python: "#" → C++: "//"
        self.none_str = "nullptr"        # Python: "None" → C++: "nullptr"
        self.supports_intermediate_hooks = False
```

变量声明前缀、语句后缀、注释符号、空值的写法都来自这些字段，所以大部分代码生成逻辑可以在 Python 和 C++ 之间共享。

C++ wrapper 生成的输出大致如下：

```cpp
#include <torch/csrc/inductor/cpp_wrapper/cpu.h>
#include <torch/csrc/inductor/aoti_torch/c/shim.h>

extern "C" void call(void** args) {
    // ① 输入绑定
    float* arg0 = static_cast<float*>(args[0]);
    float* arg1 = static_cast<float*>(args[1]);

    // ② buffer 分配
    auto buf0 = empty_strided_cpu({32, 512}, {512, 1}, at::kFloat);

    // ③ kernel 调用
    kernel0(static_cast<float*>(buf0.data_ptr()), arg0);

    // ④ buffer 复用
    auto buf1 = buf0;  // reuse

    // ⑤ kernel 调用 2
    kernel1(static_cast<float*>(buf1.data_ptr()), arg1, static_cast<float*>(buf0.data_ptr()));

    // ⑥ 返回输出
    *static_cast<void**>(args[2]) = buf0.release();
}
```

入口函数是 `extern "C" void call(void** args)`。输入按下标从 `args` 数组里取出并转换成指针，输出通过 `args` 数组写回。函数体的结构和 Python 版本一样，也是输入绑定、buffer 分配、kernel 调用、buffer 复用、再一次 kernel 调用、返回输出。

`write_header`（cpp_wrapper_cpu.py:192）生成 C++ 的 include 语句：

```python
def write_header(self):
    if V.graph.is_const_graph:
        return
    if not V.graph.aot_mode:
        self.header.splice("""
            import torch
            from torch._inductor.codecache import CppWrapperCodeCache
            cpp_wrapper_src = (
            r'''
        """)
    self.add_device_include(self.device)
```

即使生成的是 C++ wrapper，外层仍然是一个 Python 文件：Python 代码负责加载和调用 C++ wrapper，真正的 C++ 代码以字符串的形式嵌在里面，由 `CppWrapperCodeCache` 编译成共享库之后加载。这段 Python 头只在非 AOT 模式下写出，也就是 `V.graph.aot_mode` 为假的时候；常量图（`V.graph.is_const_graph` 为真）不写 header。

### CppWrapperCpuArrayRef：栈分配

`CppWrapperCpuArrayRef`（`torch/_inductor/codegen/cpp_wrapper_cpu_array_ref.py:36`）是 `CppWrapperCpu` 的进一步优化，专门用于 AOT Inductor。它的做法是栈分配（stack allocation）：对于小 buffer，用栈内存代替堆内存。

```python
MAX_STACK_ALLOCATION_SIZE = 1024 * 100  # 100 KB
```

小于 100 KB 的 buffer，生成的代码使用栈分配：

```cpp
// 普通分配（堆）
auto buf0 = empty_strided_cpu({32, 512}, {512, 1}, at::kFloat);

// 栈分配（更快的替代方案）
float buf0_data[16384];  // 栈上分配，避免 malloc 调用
ArrayRefTensor<float> buf0(buf0_data, {32, 512}, {512, 1});
```

栈分配有三个好处：没有 `malloc`/`free` 调用；栈上的数据通常就在 L1 缓存里；不会产生内存碎片。

### CppWrapperGpu

`CppWrapperGpu`（`torch/_inductor/codegen/cpp_wrapper_gpu.py:235`）继承自 `CppWrapperCpu`，增加了三项 GPU 相关的功能：

1. CUDA stream 管理。
2. 在 C++ 里调用 Triton kernel，通过 `DeferredTritonCallWrapper` 实现。
3. TMA descriptor 的生成，用于 Hopper 架构的 Tensor Memory Accelerator。

```python
class CppWrapperGpu(CppWrapperCpu):
    def __init__(self):
        self.device = get_gpu_type()
        self.device_codegen = get_device_op_overrides(self.device)
        super().__init__()
        self.grid_id = count()
        self._kernel_name_to_body: dict[str, str] = {}
        self._triton_call_wrappers: dict[str, DeferredTritonCallWrapper] = {}
```

CUDA stream 通过 `write_get_raw_stream` 获取：

```python
def write_get_raw_stream(self, device_idx, graph_name):
    name = f"stream{device_idx}"
    self.writeline(f"{self.device_codegen.cpp_stream_type()} {name};")
    self.writeline(
        f"AOTI_TORCH_ERROR_CODE_CHECK("
        f"{self.device_codegen.aoti_get_stream()}({device_idx}, (void**)&{name}));"
    )
    return name
```

生成的 C++ 代码：

```cpp
CUstream_st* stream0;
AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_get_cuda_stream(0, (void**)&stream0));
```

stream 的类型和获取函数的名字由 `self.device_codegen` 给出，在这段输出里分别是 `CUstream_st*` 和 `aoti_torch_get_cuda_stream`。

#### DeferredTritonCallWrapper

`DeferredTritonCallWrapper`（`torch/_inductor/codegen/cpp_wrapper_gpu.py:54`）解决的是 C++ wrapper 调用 Triton kernel 的问题。Triton kernel 本质上是 Python 函数，由 `@triton.jit` 装饰，而 C++ wrapper 需要在纯 C++ 环境里调用它。解决办法是：Triton kernel 编译之后生成 cubin（CUDA binary），C++ wrapper 直接加载 cubin 并启动 kernel。

```python
class DeferredTritonCallWrapper:
    """
    When using cpp wrapper, GPU kernel load and launch needs to wait for
    Triton kernels to be tuned and stored as cubin files, so use a deferred
    generating the final wrapper around the triton kernel until right before
    the prefix is written.
    """

    def generate(self, wrapper: CppWrapperGpu):
        # 1. 生成 grid 尺寸计算
        self.generate_grid(prefix, inductor_meta, params)
        # 2. 生成 kernel 加载代码
        self.generate_load_kernel(prefix, kernel_var_name, params)
        # 3. 生成 kernel 启动代码
        self.generate_launch_kernel(prefix, wrapper, kernel_var_name, params)
```

`generate` 分三步：生成 grid 尺寸的计算，生成 kernel 的加载代码，生成 kernel 的启动代码。生成的 C++ 代码结构如下：

```cpp
// 1. Grid 尺寸计算
uint32_t grid_0 = (s0 * s2 + 1024 - 1) / 1024;
uint32_t grid_1 = 1;
uint32_t grid_2 = 1;
if (grid_0 == 0 || grid_1 == 0 || grid_2 == 0) return;

// 2. 加载 kernel cubin（惰性，只加载一次）
if (triton_kernel_0 == nullptr) {
    triton_kernel_0 = loadKernel("/path/to/kernel.cubin",
                                  "fused_kernel", 0);
}

// 3. 准备参数并启动
void* kernel_args_[] = {&buf0_ptr, &buf1_ptr, &xnumel};
launchKernel(triton_kernel_0, grid_0, grid_1, grid_2,
             num_warps, shared_mem, kernel_args_, stream0);
```

类名里的 deferred 指的是生成时机被推迟。Triton kernel 的 autotune 和 cubin 生成是异步的，wrapper 前半段生成的时候 kernel 可能还没有编译完。所以 `DeferredTritonCallWrapper` 推迟到 `finalize_prefix` 阶段才生成最终的调用代码，这时 autotuning 已经结束：

```python
def finalize_prefix(self):
    """Define the triton kernels now that autotuning is finished"""
    old_prefix = self.prefix
    self.prefix = IndentedBuffer()
    for kernel in self._triton_call_wrappers.values():
        self.prefix.writeline("\n")
        kernel.generate(self)    # 此时 kernel 已编译完成
    triton_prefix = self.prefix

    self.prefix = IndentedBuffer()
    super().finalize_prefix()
    self.prefix.splice(triton_prefix)
    self.prefix.splice(old_prefix)
```

实现上分三步：先换上一个新的 `IndentedBuffer`，对 `self._triton_call_wrappers` 里的每个对象调用 `generate`，把写出的内容存为 `triton_prefix`；再换上一个新的 buffer 执行父类的 `finalize_prefix`；最后把 `triton_prefix` 和原来的 `old_prefix` 依次拼接上去。

### CppWrapperMps

`CppWrapperMps`（`torch/_inductor/codegen/cpp_wrapper_mps.py:13`）继承自 `CppWrapperGpu`，为 Apple Metal Performance Shaders 生成 Objective-C++ 代码。它的核心是 `_generate_kernel_call_helper` 方法，生成的代码使用 Metal API：

```objectivec
auto mps_lib_0_func = mps_lib_0.getKernelFunction("generated_kernel");
auto mps_lib_0_func_handle = AOTIMetalKernelFunctionHandle(mps_lib_0_func.get());
mps_lib_0_func->runCommandBlock([&] {
    mps_lib_0_func->startEncoding();
    aoti_torch_mps_set_arg_tensor(mps_lib_0_func_handle, 0, buf0);
    aoti_torch_mps_set_arg_tensor(mps_lib_0_func_handle, 1, arg0_1);
    aoti_torch_mps_set_arg_int(mps_lib_0_func_handle, 2, xnumel);
    mps_lib_0_func->dispatch(threads);
});
```

Metal 路径和 CUDA 路径有三处不同：使用 Metal command buffer，而不是 CUDA stream；参数通过 `aoti_torch_mps_set_arg_*` 系列 C API 设置；kernel 通过 Metal library 加载，而不是 cubin。

### 同一个例子的 C++ wrapper 输出

15.10 节的场景换成 `CppWrapperGpu`，生成的代码如下。Triton kernel 的调用被生成为一个带模板参数的包装函数 `triton_fused_relu_add_0_wrapper`，里面是 grid 尺寸的计算、cubin 的惰性加载、参数准备和启动；`call` 函数从 `args` 里取出输入，用 `aoti_torch_size` 读取各维大小，然后依次调用 cuBLAS matmul 和这个包装函数：

```cpp
#include <torch/csrc/inductor/cpp_wrapper/cuda.h>
#include <torch/csrc/inductor/aoti_torch/c/shim.h>

static CUfunction triton_fused_relu_add_0 = nullptr;

template <typename buf1_type_, typename arg2_1_type_>
static inline void triton_fused_relu_add_0_wrapper(
    const buf1_type_& buf1,
    const arg2_1_type_& arg2_1,
    int64_t xnumel,
    int32_t device_idx_,
    CUstream_st* stream_,
    const std::optional<std::string>& cubin_dir_ = std::nullopt
) {
    uint32_t grid_0 = (xnumel + 1024 - 1) / 1024;
    uint32_t grid_1 = 1;
    uint32_t grid_2 = 1;
    if (grid_0 == 0) return;

    if (triton_fused_relu_add_0 == nullptr) {
        triton_fused_relu_add_0 = loadKernel(
            "/path/to/fused_relu_add.cubin",
            "fused_relu_add_0", 0);
    }

    void* buf1_ptr = reinterpret_cast<void*>(buf1.data_ptr());
    void* arg2_1_ptr = reinterpret_cast<void*>(arg2_1.data_ptr());
    void* kernel_args_[] = {&buf1_ptr, &arg2_1_ptr, &xnumel};
    launchKernel(triton_fused_relu_add_0, grid_0, grid_1, grid_2,
                 4, 0, kernel_args_, stream_);
}

extern "C" void call(void** args, int64_t* args_int) {
    AtenTensorHandle arg0_1 = static_cast<AtenTensorHandle>(args[0]);
    AtenTensorHandle arg1_1 = static_cast<AtenTensorHandle>(args[1]);
    AtenTensorHandle arg2_1 = static_cast<AtenTensorHandle>(args[2]);

    int64_t s0, s1, s2;
    aoti_torch_size(arg0_1, 0, &s0);
    aoti_torch_size(arg0_1, 1, &s1);
    aoti_torch_size(arg1_1, 1, &s2);

    auto buf0 = empty_strided_cuda({s0, s2}, {s2, 1}, at::kFloat);

    // cuBLAS matmul
    aoti_torch__blas_matmul(arg0_1, arg1_1, buf0);

    auto buf1 = buf0;  // reuse

    CUstream_st* stream0;
    aoti_torch_get_cuda_stream(0, (void**)&stream0);

    int64_t xnumel = s0 * s2;
    triton_fused_relu_add_0_wrapper(
        buf1, arg2_1, xnumel, 0, stream0);

    aoti_torch_store_result(args[3], buf1);
}
```

和 Python 版本相比，C++ wrapper 的区别有四点：没有解释器开销；直接调用 C API（`aoti_torch_*`），跳过了 Python 绑定；kernel 只加载一次，靠 static 变量保存 `CUfunction`；内存分配使用 C++ 的 RAII 语义。

## 15.13 WrapperFxCodegen：输出 FX IR 的路径

`WrapperFxCodegen`（`torch/_inductor/codegen/wrapper_fxir.py:95`）是一条特殊的 wrapper 路径。它不生成 Python 源码或 C++ 源码，而是生成 FX IR，也就是 PyTorch 自己的图表示。使用场景是编译结果需要接着作为 FX graph 处理，例如导出、再做进一步的优化，或者嵌入到更大的系统里。

```python
class WrapperFxCodegen(PythonWrapperCodegen):
    """
    Backend to generate wrapper code as an FX IR graph.
    """
    supports_caching = False  # FX 输出不可缓存
```

`supports_caching = False` 表示这条路径不使用 Inductor 的 code cache。FX graph 是结构化的 IR，不是文本代码，缓存的做法完全不同。

每种 `WrapperLine` 都有一个对应的 `codegen_fx` 方法，返回一个转换函数：

```python
@dataclasses.dataclass
class AllocateLine(MemoryPlanningLine):
    ...
    def codegen_fx(self, converter: FxConverter) -> FxConversionFunc:
        return converter._generate_allocate
```

`FxConverter` 负责把 `WrapperLine` 转换成 FX graph 的节点。有了这条路径，Inductor 的编译结果可以直接接入 PyTorch 的 FX 生态。

## 15.14 各类 wrapper 的继承关系

把前面各节的类放在一起，继承关系如下：

```
CodeGen (common.py:1940)
│
├── Kernel (common.py:1953) ─── 生成单个 kernel 的内部代码
│   ├── TritonKernel
│   ├── CppKernel
│   └── ...
│
└── PythonWrapperCodegen (wrapper.py:838) ─── 生成调用 kernel 的外层 wrapper
    │
    ├── SubgraphPythonWrapperCodegen (wrapper.py:3301)
    │   └── 嵌套子图，共享父 wrapper 状态
    │
    ├── WrapperFxCodegen (wrapper_fxir.py:95)
    │   └── 生成 FX IR 而非 Python 源码
    │
    └── CppWrapperCpu (cpp_wrapper_cpu.py:51)
        │   生成 C++ wrapper，复用 Python wrapper 的 IR 生成逻辑
        │   通过 declare/ending/comment 等字符串替换实现语法切换
        │
        ├── CppWrapperCpuArrayRef (cpp_wrapper_cpu_array_ref.py:36)
        │   └── 栈分配优化，小 buffer 使用栈内存
        │
        └── CppWrapperGpu (cpp_wrapper_gpu.py:235)
            │   GPU 特化，添加 CUDA stream 和 Triton cubin 管理
            │
            └── CppWrapperMps (cpp_wrapper_mps.py:13)
                └── Apple Metal 路径，生成 Objective-C++ Metal API 调用
```

## 15.15 Python wrapper 与 C++ wrapper 的选择

### 启用 C++ wrapper 的方法

Inductor 默认使用 Python wrapper。切换到 C++ wrapper 有两种配置方式：

```python
# 启用 C++ wrapper
torch._inductor.config.cpp_wrapper = True

# 或者通过环境变量
# TORCHINDUCTOR_CPP_WRAPPER=1
```

两种 wrapper 各自适用的场景如下：

| 场景 | 推荐 | 原因 |
|------|------|------|
| 大 kernel（>100 μs） | Python wrapper | kernel 执行时间远大于 Python 开销 |
| 大量小 kernel（<10 μs） | C++ wrapper | Python 开销占比显著 |
| AOT Inductor 导出 | C++ wrapper | 部署环境可能没有 Python |
| 调试/开发 | Python wrapper | 可读性好，易于检查 |

### 内存规划的影响

推理模式下，Inductor 默认启用完整的内存规划（`memory_planning`），把多个 buffer 安排在同一个内存池的不同偏移位置：

```
  内存池（单次分配）

  ┌─────────┬─────────┬─────────┬─────────┐
  │ buf0    │ buf1    │ buf2    │ (空闲)   │
  │ [0, N)  │ [N, 2N) │ [2N,3N) │         │
  └─────────┴─────────┴─────────┴─────────┘

  buf0 和 buf1 生命周期不重叠 → 可以复用同一块内存的不同偏移
```

训练模式下只做 buffer 到 buffer 的复用（`memory_plan_reuse`），因为训练时的内存生命周期更复杂，完整的规划可能增加峰值内存。

### 异步编译的影响

wrapper 里的 `async_compile.wait(globals())` 确保所有 kernel 在 wrapper 函数第一次被调用之前编译完成。这个等待只发生一次，也就是第一次加载编译结果的时候；之后的调用直接使用已编译的 kernel。

## 15.16 小结

wrapper 的输入是所有已编译的 kernel（Triton、C++、extern kernel）和 buffer 元数据，输出是一个可以直接调用的 Python 或 C++ 模块。它承担五项职责：把用户输入绑定到 kernel 参数；分配并管理中间 buffer 的生命周期；按调度器决定的顺序调用 kernel；通过内存规划减少分配次数和内存占用；管理设备上下文和 CUDA stream。

实现上有四点：

- 函数体先生成 `WrapperLine` 列表，`plan` 和 `codegen` 两遍分开，内存规划因此可以安排在输出代码之前。
- Python wrapper 和 C++ wrapper 共用同一套 IR 生成逻辑，靠 `declare`、`ending`、`comment` 等字符串字段切换语法。
- `DeferredTritonCallWrapper` 把 C++ 里调用 Triton kernel 的代码推迟到 `finalize_prefix` 生成，解决了 autotune 异步带来的问题。
- 动态形状靠运行时的 `size()` 调用实现，代码里不写死任何维度。

## 15.17 Triton 后端完整调用栈参考

这一节把从 `torch.compile(fn)` 到 Triton kernel 执行的完整调用链列在一处，覆盖 Dynamo、AOTAutograd 和 Inductor 的所有关键阶段，用来查找某个函数在链上的位置。各阶段内部的机制在对应章节里讲，这里只列调用关系。先给出压缩成一层的线性视图，再按阶段给出详细的版本。

### 线性调用栈

```
torch.compile(model)
│
├── torch._dynamo.optimize("inductor")(model)
│     ├── _dynamo.utils.compile_and_call_fn()
│     │     └── _dynamo.output_graph.OutputGraph.compile()
│     │           └── 输出：torch.fx.Graph（Joint Graph）
│     │
│     └── aot_autograd(fw_compiler=compile_fx, bw_compiler=compile_fx)
│           ├── make_fx(fw_graph) → forward FX Graph
│           ├── make_fx(bw_graph) → backward FX Graph
│           └── fw_compiler(forward_graph)
│
├── compile_fx.compile_fx_inner(graph, inputs)
│     │
│     ├── [Phase 0] constant_folding(graph)
│     │     └── GraphLowering(const_graph).run()
│     │
│     ├── [Phase 1] GraphLowering(main_graph).run()
│     │     ├── placeholder() → InputBuffer → TensorBox
│     │     ├── call_function() → lowering.xxx() → Pointwise/Reduction → ComputedBuffer
│     │     └── output() → 收集输出
│     │
│     ├── graph.finalize()
│     │
│     ├── [Phase 2] Scheduler.__init__(graph)
│     │     ├── 为每个 Buffer 创建 SchedulerNode
│     │     ├── V.set_ops_handler(_RecordLoadStoreInner())
│     │     │     node.inner_fn() → 收集 MemoryDep
│     │     ├── V.set_ops_handler(ValueRangeAnalysis())
│     │     │     node.inner_fn() → 推断值范围
│     │     ├── V.set_ops_handler(IndexPropagation())
│     │     │     node.inner_fn() → 计算索引表达式
│     │     ├── topological_sort()
│     │     └── fusion_pass()
│     │           ├── can_fuse_vertical()
│     │           └── can_fuse_horizontal()
│     │
│     ├── [Phase 3] Scheduler.codegen()
│     │     └── TritonScheduling.codegen_node(fused_node)
│     │           ├── TritonKernel.__init__()
│     │           ├── V.set_kernel_handler(triton_kernel)
│     │           ├── V.set_ops_handler(CSEProxy(SimplifyIndexing(TritonKernelOverrides())))
│     │           ├── inner_fn()  # 执行闭包，生成 Triton 代码
│     │           │     ├── V.ops.load() → CSEProxy → SimplifyIndexing → TritonKernelOverrides.load()
│     │           │     ├── V.ops.add()  → CSEProxy → SimplifyIndexing → TritonKernelOverrides.add()
│     │           │     ├── V.ops.relu() → CSEProxy → SimplifyIndexing → TritonKernelOverrides.relu()
│     │           │     └── V.ops.store() → TritonKernelOverrides.store()
│     │           └── TritonKernel.codegen() → @triton.jit 源码
│     │
│     └── [Phase 4] PythonWrapperCodegen.generate()
│           ├── call_kernel() → kernel 调用代码
│           ├── codegen_input_buffer() → 输入分配
│           └── 输出：完整 Python wrapper 函数源码
│
└── [Phase 5] 编译缓存
      ├── compile_kernel() → 可执行 Triton kernel
      └── compile_wrapper() → 可调用 Python 函数
```

### 顶层入口

`torch.compile(fn, backend="inductor")` 展开后是 `torch._dynamo.optimize(backend="inductor")(fn)`，它返回一个包装后的函数，首次调用时触发编译：

```
torch.compile(fn, backend="inductor")
  │
  └── torch._dynamo.optimize(backend="inductor")(fn)
        │   返回一个包装后的函数，首次调用时触发编译
        │
        └── [首次调用时]
```

### Dynamo 阶段：捕获 FX Graph

Dynamo 追踪字节码和产生 graph break 的机制见 [03-前端与周边系统-Dynamo-guard与符号形状](03-前端与周边系统-Dynamo-guard与符号形状.md)。

```
torch._dynamo.optimize()
  └── _dynamo.utils.compile_and_call_fn()
        │
        ├── [Frame Evaluation]
        │     CPython PEP 659 字节码监控机制
        │     在函数执行时拦截每条字节码，记录张量操作
        │
        ├── [Tracing]
        │     执行用户函数，收集所有 torch 操作为 FX Node
        │     遇到不支持的操作时 graph break
        │
        └── _dynamo.output_graph.OutputGraph.compile()
              │   将收集的 FX Node 组装为 torch.fx.Graph
              │   输出：Joint Graph（前向+反向交织）
              │
              └── 调用 backend（即 AOTAutograd）
```

### AOTAutograd 阶段：分离前向和反向

```
AOTAutograd (torch/_functorch/aot_autograd.py)
  └── aot_autograd(fw_compiler, bw_compiler)
        │
        ├── [Graph Partition]
        │     将 Joint Graph 分离为：
        │     - forward_graph: 仅前向计算节点
        │     - backward_graph: 仅反向梯度计算节点
        │     保存中间激活值用于反向传播
        │
        ├── [Decomposition]
        │     将高层 PyTorch 操作分解为 ATen 基础操作
        │     例如: cross_entropy → log_softmax + nll_loss
        │     输出：两个仅包含 aten:: 命名空间的 FX Graph
        │
        └── fw_compiler(forward_graph)    # 调用 Inductor 编译前向图
            bw_compiler(backward_graph)   # 调用 Inductor 编译反向图
```

AOTAutograd 怎样分别编译前向和反向，见 [17-端到端-编译流程回顾与完整追踪](17-端到端-编译流程回顾与完整追踪.md)。

### Inductor 入口 compile_fx

从这里开始进入 Inductor。`compile_fx_inner`（`torch/_inductor/compile_fx.py`）依次执行 Phase 0 到 Phase 4，最后是 Phase 5 的编译与缓存。下面每个阶段的调用树以该阶段的入口函数为根。

#### Phase 0：常量折叠

先对常量图做常量折叠（constant folding）。`GraphLowering`（`torch/_inductor/graph.py`）继承自 `torch.fx.Interpreter`，逐个节点解释 FX Graph：

```
constant_folding(graph)
  └── GraphLowering(const_graph).run()
        │   文件：torch/_inductor/graph.py
        │   继承 torch.fx.Interpreter
        │
        ├── __init__()
        │     创建 buffer 映射、dce 管道
        │
        └── run()
              │   Interpreter 的主循环
              │
              ├── placeholder()    → 创建 InputBuffer + TensorBox
              ├── get_attr()       → 创建 ConstantBuffer
              ├── call_function()  → 执行常量折叠 lowering
              └── output()         → 收集输出
```

#### Phase 1：主 lowering

再对主图做 lowering。lowering 函数怎样创建这些 IR 节点，见 [07-Lowering-从FX图到Inductor-IR](07-Lowering-从FX图到Inductor-IR.md)：

```
GraphLowering(main_graph).run()
  │
  ├── placeholder(node)
  │     为每个输入创建：
  │     InputBuffer(name, layout) → StorageBox → TensorBox
  │
  ├── get_attr(node)
  │     为每个参数/常量创建：
  │     ConstantBuffer(name, layout) → StorageBox → TensorBox
  │
  ├── call_function(node, args, kwargs)
  │     │   根据 node.target 查找对应的 lowering 函数
  │     │
  │     ├── aten.add.Tensor → lowering.add()
  │     │     └── create_pointwise(ops.add, ...)
  │     │           定义 inner_fn = lambda: ops.add(ops.load(...), ...)
  │     │           返回 Pointwise(inner_fn=inner_fn) → ComputedBuffer → StorageBox → TensorBox
  │     │
  │     ├── aten.relu.default → lowering.relu()
  │     │     └── create_pointwise(ops.relu, ...)
  │     │
  │     ├── aten.mm.default → lowering.mm()
  │     │     └── 选择模板 kernel 或 fallback 到 ATen
  │     │           可能创建 TemplateBuffer 或 FallbackKernel
  │     │
  │     ├── aten.sum.dim_IntList → lowering.sum()
  │     │     └── create_reduction(ops.add, ...)
  │     │           定义 inner_fn 含 reduction 维度处理
  │     │           返回 Reduction(inner_fn=inner_fn) → ComputedBuffer
  │     │
  │     └── [~200+ 个其他 aten 算子的 lowering]
  │
  └── output(node)
        收集所有输出 TensorBox，记录输出 buffer 映射
```

`graph.finalize()` 是 lowering 之后的后处理，做死代码消除、buffer 复用等。

#### Phase 2：调度

`Scheduler`（`torch/_inductor/scheduler.py`）为每个 buffer 建立调度节点，提取依赖，排序，然后做融合决策。依赖提取见 [08-依赖分析](08-依赖分析.md)，融合的判定见 [09-融合策略与调度](09-融合策略与调度.md)，`Scheduler._init()` 的整体流程见 [10-调度器代码走读-Scheduler初始化与融合过程](10-调度器代码走读-Scheduler初始化与融合过程.md)。这里只列调用链的骨架：

```
Scheduler.__init__(graph)
  │   文件：torch/_inductor/scheduler.py
  │
  ├── [Step 2a] 创建 SchedulerNode
  │     遍历 graph.buffers，为每个 Buffer 创建对应的 SchedulerNode：
  │     - ComputedBuffer → SchedulerNode
  │     - TemplateBuffer → SchedulerNode (模板模式)
  │     - FallbackKernel → ExternKernelSchedulerNode
  │
  ├── [Step 2b] 依赖分析
  │     对每个 SchedulerNode 执行依赖提取：
  │
  │     V.set_ops_handler(_RecordLoadStoreInner())
  │     node.inner_fn()  # 执行 IR 闭包
  │       └── V.ops.load(name, index)  → 记录 MemoryDep(name, index)
  │       └── V.ops.store(name, index) → 记录 MemoryDep(name, index)
  │
  │     结果：每个节点获得 read_writes = ReadWrites(
  │       reads={MemoryDep(buf1, idx1), MemoryDep(buf2, idx2)},
  │       writes={MemoryDep(buf_out, idx_out)}
  │     )
  │
  ├── [Step 2c] 值范围分析
  │     V.set_ops_handler(ValueRangeAnalysis())
  │     node.inner_fn()
  │       └── 推断每个中间值的范围，用于优化决策
  │
  ├── [Step 2d] 索引传播
  │     V.set_ops_handler(IndexPropagation())
  │     node.inner_fn()
  │       └── 计算索引表达式，用于常量折叠和化简
  │
  ├── [Step 2e] 拓扑排序
  │     topological_sort()
  │       基于 dep_edges 构建依赖有向图
  │       按依赖关系排序节点，确保被依赖者在前
  │
  └── [Step 2f] 融合决策
        fusion_pass()
          │   遍历拓扑排序后的节点列表，尝试融合
          │
          ├── can_fuse_vertical(node1, node2)
          │   判断 node2 是否可以 inline 到 node1 的循环体中
          │   条件：node1 读取 node2，且两者循环范围兼容
          │
          ├── can_fuse_horizontal(node1, node2)
          │   判断 node1 和 node2 是否可以合并为同一个 kernel
          │   条件：两者读取相同输入，循环范围相同
          │
          └── 融合结果：
              SchedulerNode + SchedulerNode → FusedSchedulerNode
              原始节点被标记为 fused，FusedSchedulerNode 取代其位置
```

#### Phase 3：代码生成

`Scheduler.codegen()` 为每个后端设备选择调度策略，Triton 后端对应 `TritonScheduling`（`torch/_inductor/codegen/triton.py`）。它为每个调度节点创建 `TritonKernel`，在 handler 链下执行 `inner_fn`，把 IR 闭包翻译成 Triton 代码。Kernel 内部的生成过程见 [14-Kernel代码生成](14-Kernel代码生成.md)，handler 链的工作方式见 [04-基础设施-Virtualized与Handler协议](04-基础设施-Virtualized与Handler协议.md)：

```
Scheduler.codegen()
  │
  └── [为每个后端设备选择 Scheduling 策略]
        │
        └── TritonScheduling.codegen_nodes(nodes)
              │   文件：torch/_inductor/codegen/triton.py
              │
              ├── [对每个 FusedSchedulerNode / SchedulerNode]
              │
              └── TritonScheduling.codegen_node(node)
                    │
                    ├── TritonKernel.__init__(...)
                    │     │   创建 Triton kernel
                    │     │   设置迭代范围、block 大小参数
                    │     │
                    │     └── IterationRangesRoot(itervars, ranges)
                    │           创建迭代范围层次结构
                    │
                    ├── with V.set_kernel_handler(triton_kernel):
                    │     │   将 TritonKernel 安装为 V.kernel
                    │     │
                    │     ├── with V.set_ops_handler(...):
                    │     │     │   安装代码生成 Handler 链
                    │     │     │
                    │     │     └── V.ops = CSEProxy(
                    │     │           SimplifyIndexing(
                    │     │             TritonKernelOverrides()))
                    │     │
                    │     │     Handler 链调用流程：
                    │     │     V.ops.add(a, b)
                    │     │       → CSEProxy.add(a, b)
                    │     │         → 查询 CSE 缓存
                    │     │         → 若未命中: SimplifyIndexing.add(a, b)
                    │     │           → 化简索引表达式
                    │     │           → TritonKernelOverrides.add(a, b)
                    │     │             → 返回 "tl.add(a_var, b_var)"
                    │     │         → CSE 缓存结果
                    │     │         → 返回 CSEVariable("tmp0", dtype)
                    │     │
                    │     └── inner_fn()  # 执行 IR 闭包
                    │           │   在 TritonKernelOverrides 上下文中
                    │           │   逐个调用 ops 方法
                    │           │
                    │           ├── V.ops.load("buf0", index_expr)
                    │           │     → CSEProxy → SimplifyIndexing → TritonKernelOverrides.load()
                    │           │     → 生成 "tl.load(buf0_ptr + offset, mask=...)"
                    │           │     → 返回 CSEVariable("load_tmp0", dtype)
                    │           │
                    │           ├── V.ops.add(load_a, load_b)
                    │           │     → 生成 "tl.add(load_tmp0, load_tmp1)"
                    │           │     → 返回 CSEVariable("add_tmp0", dtype)
                    │           │
                    │           ├── V.ops.relu(add_result)
                    │           │     → 生成 "tl.maximum(add_tmp0, 0)"
                    │           │     → 返回 CSEVariable("relu_tmp0", dtype)
                    │           │
                    │           └── V.ops.store("buf_out", index_expr, relu_result)
                    │                 → 生成 "tl.store(buf_out_ptr + offset, relu_tmp0, mask=...)"
                    │
                    └── TritonKernel.codegen()
                          │   将收集的所有 CSE 变量和操作
                          │   组装为完整的 @triton.jit kernel 函数
                          │
                          ├── 生成 kernel 签名
                          │     @triton.jit
                          │     def triton_(buf0_ptr, buf1_ptr, buf_out_ptr,
                          │                 xnumel, ynumel, ...,
                          │                 BLOCK_X: tl.constexpr, ...):
                          │
                          ├── 生成迭代循环
                          │     xoffset = tl.program_id(0) * BLOCK_X
                          │     xindex = xoffset + tl.arange(0, BLOCK_X)
                          │     xmask = xindex < xnumel
                          │
                          ├── 插入所有 load/store/compute 语句
                          │     (从 CSE 缓存中提取去重后的代码)
                          │
                          └── 返回完整 kernel 源码字符串
```

#### Phase 4：wrapper 代码生成

最后是本章讲的 wrapper 代码生成，入口是 `PythonWrapperCodegen.generate()`（`torch/_inductor/codegen/wrapper.py`）。按代码生成阶段的顺序走读这一段，见 [16-代码生成代码走读与调试](16-代码生成代码走读与调试.md)：

```
PythonWrapperCodegen.generate()
  │   文件：torch/_inductor/codegen/wrapper.py
  │
  ├── [为每个 kernel 生成调用代码]
  │
  ├── call_kernel(kernel_name, kernel_obj, ...)
  │     │   生成 Python 代码调用已编译的 kernel
  │     │
  │     ├── Triton kernel 调用：
  │     │     triton_.run(
  │     │       buf0.data_ptr(), buf1.data_ptr(), buf_out.data_ptr(),
  │     │       xnumel=1024, ynumel=512,
  │     │       BLOCK_X=128, ...,
  │     │       stream=torch.cuda.current_stream().cuda_stream
  │     │     )
  │     │
  │     └── ATen fallback 调用：
  │           torch.ops.aten.mm(input, weight)
  │
  ├── codegen_input_buffer(...)
  │     生成输入 buffer 的初始化和内存分配代码
  │
  ├── codegen_output_buffer(...)
  │     生成输出 buffer 的返回代码
  │
  └── 生成最终 Python 函数源码
        │
        └── def forward(self, arg0, arg1, ...):
              buf0 = arg0
              buf1 = arg1
              # kernel: triton_0
              triton_0.run(buf0.data_ptr(), buf1.data_ptr(), ...)
              buf_out = ...
              return (buf_out,)
```

这棵调用树里生成代码的写法是示意性质的，和本章 15.4 到 15.8 节给出的写法有三处不同，两种写法的出处也不同（调用树来自核心类剖析的附录 C，15.4 到 15.8 节来自第 8 章）：

- 入口函数：调用树里是 `def forward(self, arg0, arg1, ...)`，15.4 节是 `def call(args):`。15.9 节的真实输出里，入口函数就是 `def call(args):`。
- Triton kernel 的调用：调用树里是 `triton_.run(...)`，传入 `data_ptr()`，stream 取自 `torch.cuda.current_stream().cuda_stream`；15.8 节是 `kernel_name.run_with_args(...)`，参数直接传 tensor，并带有 `grid=`。
- extern kernel 的调用：调用树里是 `torch.ops.aten.mm(input, weight)`，15.8 节是 `torch._C._blas_matmul(arg0_1, arg1_1, out=buf0)`。

#### Phase 5：编译与缓存

```
[Phase 5] 编译与缓存
  │
  ├── kernel_code = compile_kernel(triton_source)
  │     将 Triton Python 源码编译为可执行 kernel
  │     缓存到 disk（torch_compile_debug/ 目录）
  │
  ├── wrapper_code = compile_wrapper(python_source)
  │     将 Python wrapper 源码编译为可调用函数
  │
  └── 返回编译后的函数对象
        首次调用时编译，后续调用直接使用缓存
```

编译缓存的查找和保存见 [17-端到端-编译流程回顾与完整追踪](17-端到端-编译流程回顾与完整追踪.md)。

### 关键文件索引

| 阶段 | 关键文件 | 主要类/函数 |
|------|---------|-----------|
| Dynamo | `torch/_dynamo/` | `optimize()`, `OutputGraph` |
| AOTAutograd | `torch/_functorch/aot_autograd.py` | `aot_autograd()`, `make_fx()` |
| Inductor 入口 | `torch/_inductor/compile_fx.py` | `compile_fx_inner()` |
| Graph Lowering | `torch/_inductor/graph.py` | `GraphLowering` |
| 算子 Lowering | `torch/_inductor/lowering.py` | `add()`, `relu()`, `mm()`, ... |
| IR 定义 | `torch/_inductor/ir.py` | `IRNode`, `Buffer`, `Pointwise`, `Reduction` |
| 调度器 | `torch/_inductor/scheduler.py` | `Scheduler`, `BaseSchedulerNode`, `BaseScheduling` |
| 依赖分析 | `torch/_inductor/dependencies.py` | `_RecordLoadStoreInner`, `MemoryDep`, `ReadWrites` |
| 值域分析 | `torch/_inductor/bounds.py` | `ValueRangeAnalysis` |
| 索引传播 | `torch/_inductor/index_propagation.py` | `SymPyOps`, `IndexPropagation` |
| 索引化简 | `torch/_inductor/sizevars.py` | `SimplifyIndexing`, `SizeVarAllocator` |
| Virtualized | `torch/_inductor/virtualized.py` | `Virtualized`, `_V`, `OpsValue` |
| Handler 协议 | `torch/_inductor/ops_handler.py` | `OpsHandler[T]`, `DefaultHandler`, `WrapperHandler` |
| 类型推断 | `torch/_inductor/dtype_propagation.py` | `DtypePropagationOpsHandler` |
| CSE 引擎 | `torch/_inductor/codegen/common.py` | `CSE`, `CSEProxy`, `CSEVariable`, `Kernel` |
| Triton 后端 | `torch/_inductor/codegen/triton.py` | `TritonKernel`, `TritonScheduling`, `TritonOverrides` |
| SIMD 基类 | `torch/_inductor/codegen/simd.py` | `SIMDKernel`, `SIMDScheduling` |
| C++ 后端 | `torch/_inductor/codegen/cpp.py` | `CppKernel`, `CppScheduling`, `CppOverrides` |
| Wrapper | `torch/_inductor/codegen/wrapper.py` | `PythonWrapperCodegen`, `SubgraphPythonWrapperCodegen` |
| 工具 | `torch/_inductor/utils.py` | `IndentedBuffer` |

