# 05 Triton 编程语言设计

本章讨论 Triton 的编程语言本身，也就是 `triton.language` 模块（通常简写为 `tl`）。对加了 `@triton.jit` 装饰的 Python 函数来说，本章讲的是编译器前端这一段：输入是用户写的 kernel、启动时的 grid 和参数，输出是一份 TTIR。本章要回答的问题有：kernel、program 和块这几个概念是什么关系；`tl.program_id`、`tl.arange`、`tl.load`、`tl.store` 等原语的语法和语义是什么；把 DSL 嵌入 Python 之后，编译器的前端与传统编译器有什么不同；`constexpr` 怎样划分编译期和运行期；SSA 形式是怎样得到的；Triton 与 CUDA C++、OpenCL 的编程模型有什么差别。

编译器的前端、中端、后端三个概念见 [04-编译器导论与Triton全景](04-编译器导论与Triton全景.md)。`tl.` 的调用与 `tt.` 操作的对照见 [01-导论-kernel全流程](01-导论-kernel全流程.md)；TTIR 方言本身的设计见 [06-MLIR基础设施与TTIR](06-MLIR基础设施与TTIR.md)；语义检查和类型推导规则的细节见 [08-语义分析与类型系统](08-语义分析与类型系统.md)。

## 三个设计问题

设计 Triton DSL 时，设计者面对三个基本的选择：

1. 编程模型：以线程为基本单元（CUDA 的做法），还是以块为基本单元？
2. 语言宿主：创建一门全新的编程语言（Halide 的做法），还是嵌入现有的语言（Python）？
3. 编译期与运行期的边界：哪些值在编译期确定，哪些在运行期确定？

Triton 的回答依次是：以块为基本单元，嵌入 Python，用 `constexpr` 标记编译期确定的值。下面按这个顺序展开，最后看类型系统和 SSA 形式。

## 编程模型：kernel、program 与块

第一个设计问题是编程模型，Triton 的选择是以块为基本单元。它的编程模型建立在三个概念上。

kernel 是加了 `@triton.jit` 装饰器的 Python 函数。它不直接执行，而是对“GPU 上应当发生什么计算”的一份规格说明（specification），描述的是一个 program 实例的行为。

program 是 kernel 的一个实例。Triton 借鉴了 CUDA 的三维 grid 启动机制，grid 里的每个点对应一个 program 实例，启动时写作 `kernel[(grid,)](args)`，例如 `kernel[(32,1,1)](x, y, z, N, BLOCK_SIZE=256)`。`tl.program_id(axis)` 给出当前 program 在某个轴上的编号，`tl.num_programs(axis)` 给出这个轴上 program 的总数。一个 program 实例大致对应 CUDA 的一个线程块（thread block），但程序员不需要了解线程块的细节。这是 SPMD（Single Program Multiple Data）编程模型，`program_id` 和 `num_programs` 是这个模型的核心原语。

块（tile）是一个 program 一次操作的数据单元，例如一个 128 或 256 个元素的向量，或者一个 `<[128, 64], float16>` 的二维数组。块的大小在编译期确定，通常是 2 的幂。每个块由一个线程块执行，块里的元素对应到线程，这个对应关系由编译器决定。

第 04 章里向量加法 kernel 的注释中，block 一词有两个意思。“这个 block 处理这个 tile”里的 block 指 program 实例，对应硬件上的线程块；`BLOCK_SIZE` 里的 block 指块的大小。

### CUDA 的写法：以线程为编程单元

CUDA C++ 的编程模型以线程为单元（thread-first）：程序员写一个函数描述单个线程的行为，再用 `threadIdx.x`、`blockIdx.x`、`blockDim.x` 这些内置变量推出自己在整个数据空间里的位置。

```cpp
__global__ void vector_add(float *a, float *b, float *c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}
```

程序员要自己计算全局索引，自己处理边界条件，并且隐式地依赖线程块的大小。

### Triton 的写法：以块为编程单元

```python
import triton
import triton.language as tl

@triton.jit
def vector_add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # 第 1 步：标识当前 program 实例
    pid = tl.program_id(axis=0)
    
    # 第 2 步：计算当前 tile 的起始偏移
    block_start = pid * BLOCK_SIZE
    
    # 第 3 步：生成 tile 内的偏移数组（大小为 BLOCK_SIZE）
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    
    # 第 4 步：生成边界 mask
    mask = offsets < n_elements
    
    # 第 5 步：以 tile 为单位加载、计算、存储
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)
```

程序员操作的基本数据单元是整个块（例如 128 或 256 个元素的向量），而不是单个标量元素；把块上的操作映射到线程和 warp，是编译器的工作。对编译器来说，这样做有三点好处。

1. 语义更丰富。编译器知道一次 `load` 操作加载的是一个连续的块，可以直接生成合并访问（coalesced access）。
2. 优化空间更大。编译器可以在块的级别上做数据重排、共享内存分配、流水线等优化，不依赖程序员的底层知识。
3. 并行化是隐式的。程序员不指定线程的数量，只指定块的大小；块怎样映射到硬件，由编译器和运行时系统决定。

## 核心原语

`triton.language` 的核心原语都定义在 `triton/python/triton/language/core.py` 里，对外导出的列表在 `triton/python/triton/language/__init__.py` 里。

| 原语 | 在 `core.py` 中的位置 | 作用 |
|---|---|---|
| `tl.program_id(axis)`、`tl.num_programs(axis)` | 第 1942–1970 行 | program 在某个轴上的编号；该轴上 program 的总数 |
| `tl.arange(start, end)` | 第 1978–1995 行 | 从 `start` 到 `end-1` 的连续整数序列 |
| `tl.load(pointer, mask, other, boundary_check, ...)` | 第 2477–2539 行 | 加载 |
| `tl.store(pointer, value, mask, boundary_check, ...)` | 第 2558 行起 | 存储 |
| `tl.reduce(input, axis, combine_fn, keep_dims)` | 第 3031–3077 行 | 规约 |
| `tl.dot(input, other, acc, ...)` | 第 2353–2421 行 | 矩阵乘法 |
| `tl.broadcast_to(input, *shape)` | 第 2047 行起 | 广播到指定的形状 |
| `tl.trans(input, *dims)`、`tl.permute(input, *dims)` | 第 2066–2119 行 | 转置、维度重排 |
| `tl.reshape(input, *shape)` | 第 2262 行起 | 改变形状 |
| `tl.cat(input, other, can_reorder, dim)` | 第 2122–2154 行 | 拼接 |

下面逐个说明语义。

### `tl.program_id` 与 `tl.num_programs`

```python
@builtin
def program_id(axis, _semantic=None):
    axis = _unwrap_if_constexpr(axis)
    return _semantic.program_id(axis)

@builtin
def num_programs(axis, _semantic=None):
    axis = _unwrap_if_constexpr(axis)
    return _semantic.num_programs(axis)
```

常用的写法是用 program 的编号算出全局偏移：

```python
pid = tl.program_id(axis=0)           # 当前 program 的 ID
offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)  # 全局偏移
```

这两个函数和下面的 `tl.arange` 写法相同：函数带一个 `_semantic` 参数，函数体用 `_unwrap_if_constexpr` 取出参数里的编译期常量，再转交给 `_semantic` 里的同名方法。`_semantic` 的来历见后面“从 AST 到 IR 的流程”一节。

### `tl.arange(start, end)`

生成从 `start` 到 `end-1` 的连续整数序列，是构造块内索引的基础。

```python
def arange(start, end, _semantic=None):
    start = _unwrap_if_constexpr(start)
    end = _unwrap_if_constexpr(end)
    return _semantic.arange(start, end)
```

`start` 和 `end` 都必须是编译期常量（代码里用 `_unwrap_if_constexpr` 提取它们的值），这意味着块的形状必须在编译期确定。这与块的大小通常取 2 的幂的设计约束是一致的。在向量加法里，`tl.arange(0, BLOCK_SIZE)` 给出块内 0 到 `BLOCK_SIZE - 1` 的偏移，加上 `block_start` 就是全局偏移。它对应 TTIR 的 `tt.make_range`，例如 `tl.arange(0, 1024)` 对应 `tt.make_range {start = 0, end = 1024} : tensor<1024xi32>`，见第 01 章的对照表。

### `tl.load(pointer, mask, other, boundary_check, ...)`

这是 Triton 里最复杂的原语之一，支持三种加载模式：

1. 标量指针：`pointer` 是指向单个元素的指针，加载一个标量。
2. 指针张量：`pointer` 是 N 维的指针张量，加载一个形状与之对应的张量。
3. 块指针（block pointer）：通过 `make_block_ptr` 创建，支持 `boundary_check` 和 `padding_option`。

`mask` 用来跳过某些元素的加载，起越界保护的作用；`other` 指定被 mask 掉的位置填充什么值。向量加法里的 `tl.load(x_ptr + offsets, mask=mask)` 加载一个块，`mask` 为假的位置被跳过。到了 TTIR 里，`x_ptr + offsets` 这样的指针加偏移先变成 `tt.splat` 和 `tt.addptr`，`tl.load` 变成带着掩码操作数的 `tt.load`，源码与 TTIR 的对照表见第 01 章。

### `tl.store(pointer, value, mask, boundary_check, ...)`

语义与 `load` 对应。定义处带着 `@_tensor_member_fn` 装饰器（`core.py` 第 2556 行），`tensor` 类上相应地有 `load()` 和 `store()` 成员方法。可以指定 cache modifier（`.ca`、`.cg`、`.cv`）和 eviction policy 来控制 GPU 的缓存行为。

### `tl.reduce(input, axis, combine_fn, keep_dims)`

规约被分解成三个步骤：

1. 沿 `axis` 指定的维度做规约。
2. `keep_dims=True` 时，保留被规约的维度，它的大小变成 1。
3. `combine_fn` 必须是一个 `@triton.jit` 装饰的函数，接收两个标量张量，返回一个标量张量。

`combine_fn` 被编译成规约操作的“组合区域”（combine region），这是内嵌在 `tt.reduce` 操作里的一个子区域。例如 `sum`（`triton/python/triton/language/standard.py` 第 287 行）用 `_sum_combine(a, b) = a + b` 作为组合函数。第 01 章里 softmax 的 TTIR 中，`"tt.reduce"` 操作就带着这样一个区域，区域里做合并的是 `arith.maxnumf`。

`standard.py` 是 Triton 的标准库，除 `sum`（第 287 行）外还有 `max`（第 177 行）、`sort`（第 464 行）、`softmax`（第 56 行）等函数。`triton/python/triton/language/math.py` 是数学函数库。

### `tl.dot(input, other, acc, ...)`

实现矩阵乘法，关键特性有四点：

- 支持 2 维和 3 维张量，3 维时是批量矩阵乘法。
- `acc` 参数支持累加模式，结果加到一个已有的张量上。
- `input_precision` 控制 tensor core 的精度模式，取值是 `"tf32"`、`"tf32x3"`、`"ieee"`。
- 输入的 rank 大于等于 4 时，自动 reshape 成批量矩阵乘法。

### `tl.broadcast_to(input, *shape)`

把张量广播到指定的形状，广播规则与 NumPy、PyTorch 一致。定义处的两个装饰器 `@_tensor_member_fn` 和 `@builtin` 在 `core.py` 第 2045–2046 行，函数从第 2047 行起。

### `tl.trans(input, *dims)` 与 `tl.permute(input, *dims)`

`trans`（第 2068 行）默认交换最后两维，`permute`（第 2100 行）做任意维度的重排。

### `tl.reshape(input, *shape)`

改变张量的形状。Triton 的 reshape 与 PyTorch 有一处细微的差别：它保证数据的元素相同，但 `can_reorder=True` 时可能不保证顺序；`can_reorder=False` 时保证顺序不变。

### `tl.cat(input, other, can_reorder, dim)`

沿指定的维度拼接两个张量。两个关键参数的含义是：

- `can_reorder`：为 `True` 时，编译器可以自由重排元素的顺序来生成更高效的代码，这时直接映射到 TTIR 的 `tt.cat` 操作；为 `False` 时，保证拼接后元素的顺序与输入一致。
- `dim`：`can_reorder=False` 时，指定拼接的维度。

实现上，`can_reorder=False` 时用的是 `join`（引入一个新的最内层维度）、`permute`（把新的维度移到拼接的位置）和 `reshape`（合并相邻的维度）三步的组合；`can_reorder=True` 时直接使用 TTIR 的 `tt.cat` 操作。

## `constexpr` 与编译期、运行期的边界

第三个设计问题是编译期与运行期的边界。Triton 用 `constexpr` 表示“编译期已知的值”，它定义在 `triton/python/triton/language/core.py` 第 210 行：

```python
class constexpr(base_value):
    """This class is used to store a value that is known at compile-time."""
    
    def __init__(self, value):
        while isinstance(value, constexpr):
            value = value.value
        self.value = value
        self.type = constexpr_type(value)
```

构造函数先去掉值上已有的 `constexpr` 包装，`self.value` 里存的是实际的 Python 值，`self.type` 是 `constexpr_type`。`constexpr` 有三个特性。

1. 承载所有的 Python 运算符。`constexpr` 重载了 `__add__`、`__mul__`、`__gt__`、`__eq__`、`__bool__` 等方法（`core.py` 第 240–353 行），两个 `constexpr` 之间的运算在编译期就能完成。
2. 作为参数的标注。在 kernel 的函数签名里，`BLOCK_SIZE: tl.constexpr` 告诉编译器这个参数必须在编译期确定。这样的标注由 `CodeGenerator.visit_AnnAssign`（`triton/python/triton/compiler/code_generator.py` 第 684 行）处理。
3. 划分编译期与运行期的边界。所有 Python 层面的逻辑（函数调用、循环、条件判断）如果只涉及 `constexpr` 值，就可以在编译期完全展开并消除。

`static_range` 与 `range` 的区别是第三点最直接的例子：

```python
# static_range: 编译期循环展开
for i in tl.static_range(4):
    # 4 次迭代分别生成独立的 IR 操作序列，无运行时循环
    ...

# range: 运行时循环
for i in range(4):
    # 生成一个 SCF ForOp，在 GPU 上执行 4 次迭代
    ...
```

`code_generator.py` 第 1190–1202 行的 `visit_For` 处理这两种情况。下面是 `static_range` 的分支，这段处理逻辑借鉴自 LLVM：

```python
def visit_For(self, node):
    IteratorClass = self.visit(node.iter.func)
    iter_args = [self.visit(arg) for arg in node.iter.args]
    iter_kwargs = dict(self.visit(keyword) for keyword in node.iter.keywords)
    if IteratorClass == language.static_range:
        iterator = IteratorClass(*iter_args, **iter_kwargs)
        static_range = range(iterator.start.value, iterator.end.value, iterator.step.value)
        for i in static_range:
            self.lscope[node.target.id] = constexpr(i)
            self.visit_compound_statement(node.body)
            for stmt in node.orelse:
                ast.NodeVisitor.generic_visit(self, stmt)
        return
```

`visit_For` 先取出循环用的迭代器类和它的参数。迭代器是 `language.static_range` 时，代码读出 `start`、`end`、`step` 的值，在编译期用 Python 直接执行这个循环。每次迭代把循环变量绑定为 `constexpr(i)`，记在符号表 `self.lscope` 里，然后访问循环体；循环的 `else` 子句用 `ast.NodeVisitor.generic_visit` 处理。循环体因此在编译期展开成若干段独立的操作序列（上例中是 4 段），运行时没有循环的开销。

## 嵌入 Python 的 DSL：前端怎样工作

第二个设计问题是语言宿主。Triton 把 DSL 嵌入 Python。这不只是语法上的嵌入（像 C++ 里嵌入内联汇编那样），而是深度的语义嵌入：Triton DSL 用 Python 的语法和运行时基础设施来表达 GPU 计算。要说明这对编译器意味着什么，先看传统编译器的前端。

### 传统编译器的前端

EaC 第 2、3 章把传统编译器的前端分成三个阶段：

| 阶段 | 做什么 | 例子 |
|---|---|---|
| 词法分析器（scanner） | 把字符流转换成 token 流 | `x = a + b * 2` 被切分成 `IDENT(x)`、`ASSIGN`、`IDENT(a)`、`PLUS`、`IDENT(b)`、`MUL`、`NUMBER(2)` |
| 语法分析器（parser） | 把 token 流转换成抽象语法树（AST） | 按运算符优先级，构建一棵以 `=` 为根、`+` 和 `*` 为内部节点的树 |
| 语义分析器（semantic analyzer） | 在 AST 上做类型检查、作用域分析，构建符号表，确保程序的语义正确 | |

这三个阶段要解决的核心问题是从文本到结构的转换，也就是把没有结构的字符串，变成有结构的、后面的编译阶段可以使用的 IR。

### 嵌入式 DSL 改变了前端的哪些部分

Triton 没有照搬这三个阶段，前端的分工如下：

| 传统编译器前端 | Triton 前端 |
|---|---|
| 文本源码，经 scanner 得到 token，经 parser 得到 AST | Python 函数加 `@triton.jit` 装饰器，由 Python 解释器自动完成词法分析和语法分析 |
| 独立的语义分析器，生成 IR | AST Visitor 遍历 Python 的 AST，`CodeGenerator` 同时做语义分析和 IR 构建 |

具体有三点不同。

1. 词法分析和语法分析交给宿主语言 Python 的解释器。调用 `@triton.jit` 装饰的函数时，Python 已经把源码解析成了 AST，Triton 编译器不需要实现自己的 scanner 和 parser。
2. 语义分析的职责变了。传统编译器的语义分析关注类型是否匹配、变量是否定义；Triton 的语义分析（`TritonSemantic` 类，位于 `triton/python/triton/language/semantic.py`）除此之外还负责把 Python 操作映射成 Triton IR 的操作，这是嵌入式 DSL 才有的职责。
3. IR 的构建放在 AST 的遍历里。`CodeGenerator`（`triton/python/triton/compiler/code_generator.py`）继承 Python 的 `ast.NodeVisitor`，在遍历 Python AST 的过程中同步构建 TTIR。

这样设计带来两个结果。第一，Triton DSL 的“编译”发生在用户调用 `@triton.jit` 装饰的函数的时候，而不是在一个独立的编译阶段。Python 函数被当作规格说明，它描述 GPU 上应当发生什么计算，实际的代码生成由 Triton 编译器在运行时完成。第二，前端“解析”的成本几乎为零：它重用 Python 的解析结果，把实现的工作都放在语义分析和 IR 生成上。

### `ast.NodeVisitor` 与 `visit_*` 方法

`ast.NodeVisitor` 是 Python 标准库提供的 AST 遍历框架。从装饰到生成 IR 的调用路径是：

```
@triton.jit 装饰 → JITFunction.__call__ → compile() → ast_to_ttir() → CodeGenerator.visit()
```

`CodeGenerator` 类（`code_generator.py` 第 276 行）里，每种 Python AST 节点都对应一个 `visit_*` 方法：

| 方法 | 在 `code_generator.py` 中的位置 | 处理什么 |
|---|---|---|
| `visit_BinOp` | 第 800 行 | 二元运算（`+`、`-`、`*`、`/` 等），转换成 `tensor.__add__`、`tensor.__sub__` 等方法调用；这些方法再委托给 `_semantic`，生成对应的 IR 操作 |
| `visit_For` | 第 1190 行 | Python 的 `for` 循环：区分 `static_range`（编译期展开）和 `range`（生成 SCF 的 `for` 循环） |
| `visit_Assign` | 第 717 行 | 赋值语句，把值存进符号表（`self.lscope` 和 `self.local_defs`） |
| `visit_AnnAssign` | 第 684 行 | `constexpr` 标注的处理（`constexpr` 分支） |
| `visit_If` | 第 957 行 | 条件分支：动态条件生成 `scf.if` 操作，编译期常量条件做静态的分支消除 |

### `@triton.jit` 做了什么

`@triton.jit` 装饰器是 Triton DSL 的入口，实现位于 `triton/python/triton/runtime/jit.py`。它有三个关键行为：

1. 函数被装饰之后不会立即编译，只在它被调用时（`kernel[(grid,)](args)`）才触发 JIT 编译。
2. `JITFunction` 保存函数的源码（通过 `inspect.getsource`）和闭包捕获的变量（`get_capture_scope`），编译时据此重建完整的 Python 执行环境。
3. 编译缓存。缓存键由函数源码的哈希、参数类型、GPU 架构等生成，用来避免重复编译。

一次编译的时序如下。

1. 用户定义 `@triton.jit` 装饰的函数，装饰器创建 `JITFunction` 对象，保存函数的源码、签名和闭包变量。
2. 用户调用 `kernel[(grid,)](args)`，`JITFunction` 触发 JIT 编译。
3. `compile()` 创建 `CodeGenerator`，把 AST、符号表和编译选项传给它。
4. `CodeGenerator` 执行 `visit(FunctionDef)`，依次访问函数体里的各个语句。
5. `CodeGenerator` 通过 builder 和 semantic 构建 IR，得到一个 TTIR module。
6. `compile()` 运行 IR pass，把编译好的 GPU kernel 返回给用户。

装饰器的实现（`jit()` 的代码、`JITFunction.__init__`、`kernel[grid]` 怎样进入 `JITFunction.run`）见第 01 章。调用路径两种材料的说法不同：第 01 章给出的是 `kernel[grid]` 经 `__getitem__` 进入 `JITFunction.run`，再由 `run` 调用 `compile`；本章的路径写作 `JITFunction.__call__`。缓存见 [16-JIT编译系统与缓存](16-JIT编译系统与缓存.md)。

### 从 AST 到 IR 的流程

`JITFunction` 被调用时（例如 `kernel[(32,1,1)](x, y, z, N, BLOCK_SIZE=256)`），编译流程如下：

```text
kernel[(32,1,1)](x, y, z, N, BLOCK_SIZE=256)
  → JITFunction.__call__
  → ast_to_ttir()（code_generator.py 第 1661 行）
  → 构造 CodeGenerator
  → visit(FunctionDef)，遍历函数体的 AST
  → visit_BinOp / visit_For / visit_Call …… 调用 tensor.__add__ 等方法
  → tensor 的方法委托 _semantic，进入 TritonSemantic 的 add / sub / load ……
  → TritonSemantic 调用 builder 的方法，生成 MLIR operation
  → TTIR module 完成
```

以 `x + y` 为例，完整的调用链是：

1. `CodeGenerator.visit_BinOp` 捕获 `ast.BinOp` 节点（`code_generator.py` 第 800 行）。
2. 调用 `_apply_binary_method(node, '__add__', lhs, rhs)`（第 807 行）。
3. 因为 `lhs` 是 `tensor` 类型，调用 `lhs.__add__(rhs, _semantic=self.semantic)`。
4. `tensor.__add__`（`core.py` 第 902 行）调用 `add(self, other, sanitize_overflow=True, _semantic=_semantic)`。
5. `add` 是 `@builtin` 装饰的函数，内部调用 `_semantic.add(self, other, sanitize_overflow)`。
6. `TritonSemantic.add` 调用 `builder` 创建 MLIR 的 `arith.addi` 或 `arith.addf` 操作。

向量加法 kernel 里的 `output = x + y` 走的就是这条链，最后一步创建的是 `arith.addf`，也就是第 01 章 TTIR 清单里的 `%13 = arith.addf %9, %12 : tensor<1024xf32>`。

## 为什么用 Python 做宿主语言

Triton 没有像 Halide 那样设计一门新的语言，而是把 DSL 嵌入 Python。这样做的原因有四点。

1. 生态整合。PyTorch、JAX、NumPy 这些深度学习框架的用户使用 Python。把 Triton DSL 嵌入 Python，编写 kernel 就可以直接和上层框架协作：kernel 的输入可以直接是 PyTorch 的 Tensor，输出也可以直接在 Python 里使用。
2. 不需要独立的编译器前端基础设施。Triton 复用 Python 解释器的 scanner 和 parser，编译器的实现成本因此大大降低。
3. `constexpr` 机制可以自然地实现。Python 的表达式求值能力，让编译期的常量计算很容易表达。
4. 动态性和元编程。Python 允许在 kernel 函数定义之外做参数化、循环展开、条件编译等元编程；用户可以用 Python 的函数、循环和条件，在编译期生成不同的 kernel 变体。

对用户来说，还有两点直接的好处：不需要学习新的语法，会写 PyTorch 的工程师几乎可以直接写 Triton，`@triton.jit` 装饰器的语义与 `@torch.compile` 类似；自动调优、数据加载、结果验证都可以直接用 Python 做。

代价有三点。

1. 调试困难。kernel 里的错误到编译时才暴露，不像 C++ 有静态类型检查。出错时，错误信息指向的是 Triton 编译器内部的代码（例如 `code_generator.py`、`semantic.py`），而不是用户写的 kernel 源码。
2. 语言的边界不直观。Python 的一些语义（动态类型、异常处理）不适合 GPU 环境，Triton 必须限制可用的 Python 子集；哪些 Python 特性可以在 kernel 里用、哪些不可以，并不总是直观。
3. 性能难以预测。程序员很难从 Python 代码直接推断生成的 PTX 指令。

其中两个问题，Triton 有明确的处理办法。一是 Python 的动态类型与 GPU kernel 需要的静态类型之间的差别：Triton 用 `tl.constexpr` 标注编译期常量，类型的推导在 `semantic.py` 里完成。二是 Python 的控制流不能直接映射到 GPU：`@triton.jit` 通过 `DependenciesFinder`（`runtime/jit.py` 第 39 行）分析函数的依赖，并在编译时转换 Python 的控制流，或者报错拒绝。

## 类型系统的层次

Triton DSL 的类型系统分成两棵继承树，一棵是类型（`base_type` 的子类），一棵是值（`base_value` 的子类）：

```text
base_type                          base_value
├── dtype                          ├── tensor
│   ├── pointer_type               ├── constexpr
│   └── block_type                 └── tuple
├── constexpr_type
└── tuple_type
```

`tensor` 的 `type` 字段是 `block_type`，`constexpr` 的 `type` 字段是 `constexpr_type`。各个类的字段和方法如下：

| 类 | 字段 | 方法 |
|---|---|---|
| `base_type`（抽象） | | `__eq__(other)`、`mangle()`、`_flatten_ir_types(builder, out)`、`_unflatten_ir(handles, cursor)` |
| `dtype` | `name: str`、`primitive_bitwidth: int` | `is_floating()`、`is_int()`、`is_bool()`、`to_ir(builder)` |
| `pointer_type` | `element_ty: dtype`、`address_space: int`、`const: bool` | `to_ir(builder)` |
| `block_type` | `element_ty: dtype`、`shape: Tuple[int]`、`numel: int`、`scalar: dtype` | `to_ir(builder)` |
| `constexpr_type` | `value: Any` | `mangle()` |
| `tuple_type` | `types: List[base_type]`、`fields: List[str]` | |
| `base_value`（抽象） | `type: base_type` | `_set_name(builder, name)`、`_flatten_ir(handles)` |
| `tensor` | `handle: ir.value`、`shape: Tuple[constexpr]`、`dtype: dtype`、`numel: constexpr` | `__add__`、`__mul__` 等；`load()`、`store()` |
| `constexpr` | `value: Any`、`type: constexpr_type` | `__add__`、`__mul__` 等 |
| `tuple` | `values: List[base_value]` | |

三个类型类的 `to_ir` 把 DSL 的类型转换成 IR 的类型：`dtype` 的 `to_ir` 返回 `ir.type`，`pointer_type` 的返回 `ir.pointer_type`，`block_type` 的返回 `ir.block_type`。

各个类的含义如下。

- `dtype` 是标量类型的基类（`core.py` 第 390 行），支持整型（`int8` 到 `int64`）、无符号整型（`uint8` 到 `uint64`）、浮点型（`fp8e5` 到 `fp64`）和 `void`。
- `pointer_type` 继承 `dtype`（`core.py` 第 667 行），表示“指向某种元素类型的指针”，可以是 `pointer<float32>` 或 `const_pointer<float32>`。
- `block_type` 也是 `dtype` 的子类（`core.py` 第 707 行），表示一个多维数组的“形状加元素类型”，例如 `<[128, 64], float16>`。
- `tensor` 是运行时值的基本容器（`core.py` 第 858 行）。它的 `type` 字段通常是 `block_type`，也可以是 `dtype`（标量）或 `pointer_type`（指针）。
- `constexpr` 是编译期值的容器（`core.py` 第 210 行），`value` 字段存储实际的 Python 值，`type` 字段是 `constexpr_type`。

语义检查、运算符的类型推导规则、Python 函数展开成 TTIR 操作序列的细节见 [08-语义分析与类型系统](08-语义分析与类型系统.md)。

## SSA 形式是怎样得到的

SSA（Static Single Assignment，静态单赋值）是编译器 IR 设计的基础（EaC 第 4 章）：每个变量在 IR 里只被赋值一次。Python 允许给同一个变量反复赋值，Triton 靠下面四个机制，在求值 Python 表达式的过程中自然得到 SSA 形式的 IR。

1. 值不可变。Triton 里所有 `tensor` 类型的值都是不可变的，创建之后值不能修改，每个操作（例如 `x + y`）都产生一个新的 `tensor` 对象。
2. `@builtin` 装饰器。所有核心操作（`add`、`load`、`reduce` 等）都用 `@builtin` 装饰，这些函数通过 `_semantic` 参数间接调用 `builder`，创建新的 IR SSA 值。
3. 循环中的 SSA。`CodeGenerator.visit_For`（第 1190 行）用 `_find_carries` 方法识别循环携带变量（loop-carried variables），把它们建模成 SCF 循环操作的块参数（block arguments）。这样，即使变量在 Python 代码里被“重新赋值”，在 IR 层面仍然是 SSA 形式，每次循环迭代产生新的 SSA 值。
4. 条件中的 SSA。`visit_if_top_level`（第 883 行）和 `visit_if_scf`（第 922 行）处理 if-then-else 分支。两个分支定义了同名变量时，它们被合并成类似 phi 节点的块参数，保证 SSA 形式。

Python 源码和 TTIR 的对应关系如下：

| Python 源码 | TTIR（SSA 形式） |
|---|---|
| `x = tl.load(ptr)` | `%0 = tt.load %ptr` |
| `x = x + 1` | `%1 = arith.addi %0, %c1` |
| `x = x * 2` | `%2 = arith.muli %1, %c2` |

在 Python 源码里，变量 `x` 被反复赋值；在 TTIR 里，每个操作产生一个新的虚拟寄存器 `%0`、`%1`、`%2`，这就是 SSA 的核心特性。`CodeGenerator` 负责维护两者之间的映射：`self.local_defs` 字典（`code_generator.py` 第 338 行）记录 Python 变量名到最新 IR 值的映射。

## 以块为编程单元对后续编译阶段的影响

以块为编程单元不只是前端的一种写法，编译器后面的每个阶段都建立在它之上：

| 编译阶段 | 影响 |
|---|---|
| TTIR → TTGIR 的 lowering | 编译器已知每个操作的输入和输出都是块，可以直接为块分配分布式 layout（blocked、mma），不需要推断 |
| 循环优化 | 用户代码以块为单位组织，分块已经在源码层面完成，编译器只需处理 peel 和 unroll |
| 内存优化 | `tl.load`、`tl.store` 的块语义使编译器可以精确预知内存访问模式，做合并访问分析和共享内存分配 |
| 指令选择 | 块内的逐元素操作可以映射成向量化的 LLVM IR，而不是逐个标量的 load 和 store |

四个阶段分别见 [09-TTIR到TTGIR的lowering](09-TTIR到TTGIR的lowering.md)、[10-循环优化](10-循环优化.md)、[11-内存优化](11-内存优化.md) 和 [12-指令选择](12-指令选择.md)。

## 与 CUDA C++、OpenCL 的对比

三种语言的编程模型可以分三步来看。CUDA 和 OpenCL 的做法是：一个函数描述一个 thread 的行为；索引显式地管理，用 `threadIdx`、`blockIdx`、`blockDim` 计算位置；硬件映射 thread → warp → SM 也是显式的。Triton 的做法是：一个函数描述一个 program 的行为；索引隐式地管理，用 `program_id`、`arange` 和 `mask` 表达要处理的数据；块到线程块再到 SM 的映射由编译器自动完成。

| 特性 | CUDA C++ | OpenCL | Triton |
|---|---|---|---|
| 编程单元 | thread | work-item | program（即块） |
| 索引变量 | `threadIdx`、`blockIdx`、`blockDim` | `get_global_id`、`get_local_id` | `tl.program_id`、`tl.arange` |
| 内存层次 | 显式（`__shared__`、`__global__`） | 显式（`__local`、`__global`） | 隐式，编译器自动管理共享内存 |
| 同步原语 | `__syncthreads()` | `barrier()` | 语言级别没有显式同步，编译器插入 barrier |
| 可移植性 | 只限 NVIDIA | 多厂商，但代码差异大 | 统一的接口，编译器适配不同硬件 |
| Tensor Core | 通过 WMMA API 或内联 PTX | 通过扩展 | `tl.dot` 一个 API |

## Triton 在编译器生态中的定位

Triton 的目标不是取代 CUDA C++ 成为通用的 GPU 编程语言。它的定位是面向深度学习中张量计算的领域特定语言（DSL），可以分三层来看。

- 上层：PyTorch 的 Inductor、JAX 等框架把 Triton 当作代码生成的目标。它们生成 Triton DSL 代码，Triton 编译器完成后面的优化和 PTX 生成。
- 中层：Triton DSL 本身也允许用户手写 kernel。原文对这一层的概括是“接近手写 CUDA 的性能，但代码量减少一个数量级”。
- 下层：Triton 编译器生成标准的 LLVM IR，再由 NVPTX、AMDGPU 后端生成设备代码。

## 小结

1. Triton DSL 是嵌入 Python 的领域特定语言。它用 Python 的 AST 基础设施，省掉了自己的词法分析器和语法分析器，把工作集中在语义分析上，也就是 Python 操作到 MLIR 操作的映射。
2. 以块为编程单元：程序员操作的是块而不是线程，块到线程块的映射、共享内存的管理、同步的插入由编译器承担。
3. `constexpr` 划分了编译期和运行期的边界。只涉及 `constexpr` 值的 Python 逻辑在编译期完全展开并消除，循环展开、分支消除因此可以直接做到。
4. 核心原语 `program_id`、`arange`、`load`、`store`、`reduce`、`dot`、`broadcast_to`、`trans`、`permute`、`reshape`、`cat` 构成一个精简的张量计算原语集，每个原语的设计都与 GPU 的硬件特性对应。
5. SSA 形式由三个机制保证：Python 值的不可变性，`CodeGenerator` 对符号表的管理，循环携带变量和分支合并用块参数建模。

## 参考资料

- *Engineering a Compiler*（第三版，Keith D. Cooper & Linda Torczon）第 2 章（scanner）、第 3 章（parser）、第 4 章（IR 设计）。
- Tillet, P. et al. "Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations." MAPS@PLDI, 2019.
- Triton 官方文档中 `triton.language` 的 API 参考：<https://triton-lang.org/main/python-api/triton.language.html>
- MLIR 官方的 Language Reference：<https://mlir.llvm.org/docs/LangRef/>
