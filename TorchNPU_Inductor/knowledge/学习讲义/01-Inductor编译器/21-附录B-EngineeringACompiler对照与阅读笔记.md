# 21 附录 B：Engineering a Compiler 对照与阅读笔记

这一章把讲义和 *Engineering a Compiler*（Keith D. Cooper 与 Linda Torczon 著，第 3 版，下文简称 EaC）对照起来，有三种用法。正在读 EaC 的读者，可以按 EaC 的章节顺序找到对应的 Inductor 源码和讲义章节，把书里的理论对应到具体实现；读讲义正文遇到编译器理论术语时，可以反过来按讲义章节找到对应的 EaC 章节，回去补理论；调试 Inductor 时，可以按调试涉及的模块找到对应的 EaC 章节，了解这个模块的设计原理和理论基础。全章分两部分。前一部分是章节映射，覆盖 EaC 全部 13 章：每章列出核心概念、Inductor 中对应的模块和源文件、讲义章节，以及一段示意代码；此外还有从讲义章节回查 EaC 的交叉引用表，以及 EaC 各章与 Inductor 各模块关联强度的对照表。后一部分是阅读笔记，讨论读这本书时怎样取舍：哪些章与 Inductor 开发直接相关，哪些只需要了解概念，哪些可以跳过，书里没有覆盖、需要另外补充的知识是什么；笔记还记录了中间表示、优化简介、数据流分析三章的要点。

这里要先说明一点：章节映射和阅读笔记对 EaC 各章的编号不一致，21.4 节给出了按标题对照的表。映射部分沿用映射表的编号，笔记部分沿用笔记的编号，各节的标题都同时写出了章的主题，对照时以标题为准。

各节末尾的代码是为说明对应关系写的示意代码，用简化的类名和方法名表达结构和职责，不是源码的逐行摘录。实际的函数名和调用关系，以讲义相应章节走读的源码为准。

## 21.1 章节映射总览

| 约定 | 含义 |
|------|------|
| EaC | *Engineering a Compiler*，第 3 版 |
| 源文件路径 | 相对于 PyTorch 仓库根目录 |

| EaC 章节 | 主题 | Inductor 模块 | 讲义章节 |
|---------|------|--------------|---------|
| 第 1 章 | 编译器概览 | 整个编译栈 | [00-导览](00-导览-一个例子走完编译全流程.md)、[01-全景](01-全景-编译生命周期与数据流.md) |
| 第 2 章 | 词法分析 | Dynamo 对字节码的拦截 | [03-前端与周边系统](03-前端与周边系统-Dynamo-guard与符号形状.md) |
| 第 3 章 | 语法分析 | FX Graph 的构建 | [03-前端与周边系统](03-前端与周边系统-Dynamo-guard与符号形状.md) |
| 第 4 章 | 语义分析与中间表示 | Inductor IR（`ir.py`） | [05-中间表示](05-中间表示-数据结构与设计思想.md) |
| 第 5 章 | 语法导向翻译 | lowering（`lowering.py`） | [07-Lowering](07-Lowering-从FX图到Inductor-IR.md)、[06-FX图级优化](06-FX图级优化-pass-模式匹配与算子分解.md) |
| 第 6 章 | 编译器前端综述 | Dynamo 的字节码分析 | [03-前端与周边系统](03-前端与周边系统-Dynamo-guard与符号形状.md) |
| 第 7 章 | 后端综述 | Inductor 的后端架构 | [01-全景](01-全景-编译生命周期与数据流.md)、[17-端到端](17-端到端-编译流程回顾与完整追踪.md) |
| 第 8 章 | 优化简介 | 图优化的各个 pass | [06-FX图级优化](06-FX图级优化-pass-模式匹配与算子分解.md) |
| 第 9 章 | 循环优化 | `Scheduler` 的融合与 tiling | [09-融合策略与调度](09-融合策略与调度.md)、[11-Tiling专题](11-Tiling专题.md) |
| 第 10 章 | 指令选择 | 代码生成（Triton 和 C++） | [14-Kernel代码生成](14-Kernel代码生成.md)、[16-代码生成代码走读](16-代码生成代码走读与调试.md) |
| 第 11 章 | 指令调度 | `Scheduler` 的节点排序 | [08-依赖分析](08-依赖分析.md)、[13-指令调度](13-指令调度.md) |
| 第 12 章 | 寄存器分配 | buffer 管理与内存规划 | [12-内存管理](12-内存管理.md)、[16-代码生成代码走读](16-代码生成代码走读与调试.md) |
| 第 13 章 | 后端编译总结 | 端到端的编译流水线 | [17-端到端](17-端到端-编译流程回顾与完整追踪.md) |

## 21.2 逐章对应

### 第 1 章 编译器概览（Overview of Compilation）

EaC 这一章的核心概念有四项：编译器的定义，即把源语言的程序翻译成目标语言的程序，同时保持语义不变；三阶段模型，即前端、中间表示、后端；关注点分离（separation of concerns），即前端只关心源语言，后端只关心目标机器；编译器的工程复杂性，即多个 pass、多个模块、多个阶段怎样组织在一起。

| Inductor 组件 | 源文件 | 职责 |
|-------------|--------|------|
| Dynamo（前端） | `torch/_dynamo/` | 拦截 Python 字节码，追踪张量操作 |
| FX（中间表示） | `torch/fx/` | 提供基于 Python 的计算图 IR |
| Inductor（后端） | `torch/_inductor/` | 优化、调度、代码生成 |

讲义在第 00 章（[00-导览](00-导览-一个例子走完编译全流程.md)）讲三阶段模型和它到 Dynamo、FX、Inductor 编译栈的对应，在第 01 章（[01-全景](01-全景-编译生命周期与数据流.md)）讲 Inductor 在编译栈中的位置。

```python
# torch/_inductor/compile_fx.py — compile_fx() 函数是三阶段模型的编排入口
def compile_fx(
    model: torch.fx.GraphModule,
    example_inputs: List[torch.Tensor],
    ...
) -> AotCompiledModule:
    # 阶段 1：前端已完成（Dynamo 已将 Python 代码转换为 FX Graph）
    # 阶段 2 + 3：Inductor 编译（IR 构建 → 优化 → 调度 → codegen）
    return aot_module_simplified(model, example_inputs, ...)
```

`compile_fx()` 是三阶段模型的编排入口：进入这个函数时前端的工作已经完成，Dynamo 已经把 Python 代码转换成 FX Graph；后面的阶段（IR 构建、优化、调度、代码生成）由 Inductor 完成。`torch.compile()` 本身也体现了关注点分离：用户代码不因编译而改变，Dynamo、FX、Inductor 各自独立工作。

### 第 2 章 词法分析（Scanning）

EaC 这一章的核心概念包括：正则表达式与有限自动机（finite automaton）；词法单元（token）的识别与分类；从字符流到词法单元流的转换；关键字、标识符、常量、运算符的识别；扫描器的生成器（scanner generator）。

| Inductor 组件 | 源文件 | 对应的概念 |
|-------------|--------|-----------|
| 字节码拦截器 | `torch/_dynamo/bytecode_transformation.py` | 把 CPython 字节码当作"词法单元" |
| 字节码分析 | `torch/_dynamo/bytecode_analysis.py` | 分析字节码序列的结构 |
| frame 转换 | `torch/_dynamo/convert_frame.py` | 拦截函数调用的帧，启动追踪 |

讲义在第 03 章（[03-前端与周边系统](03-前端与周边系统-Dynamo-guard与符号形状.md)）讨论 Dynamo 怎样拦截和解释 CPython 字节码。

```python
# torch/_dynamo/bytecode_transformation.py
# Dynamo 修改 CPython 的 frame 字节码，插入追踪钩子。
# 类比传统编译器的 scanner generator：Dynamo 不生成词法分析器，
# 而是直接操作 CPython 已经生成的字节码（已经完成词法分析）

# torch/_dynamo/convert_frame.py — 拦截函数调用
def convert_frame_assert(fn, compiler_fn):
    """将 Python 函数的执行帧转发给编译器"""
    # 类比：scanner 的入口，把源代码（这里是字节码）转换成可以分析的形式
```

两边的对应关系是这样的：EaC 的词法分析器从字符流中识别 token；Dynamo 从 CPython 字节码中识别张量操作和 Python 控制流。CPython 自身已经完成了"词法分析"（从源码到字节码），Dynamo 是在字节码层面做第二次扫描。

### 第 3 章 语法分析（Parsing）

EaC 这一章的核心概念包括：上下文无关文法（context-free grammar，CFG）；自顶向下的分析（LL）与自底向上的分析（LR）；抽象语法树（AST）；歧义消除与错误恢复；递归下降分析器（recursive descent parser）。

| Inductor 组件 | 源文件 | 对应的概念 |
|-------------|--------|-----------|
| FX Graph 的构建 | `torch/fx/graph.py` | 构建 DAG（类比 AST） |
| FX Node | `torch/fx/node.py` | 图的节点（类比 AST 节点） |
| Dynamo 追踪器 | `torch/_dynamo/output_graph.py` | 把字节码操作组织成图结构 |
| FX Interpreter | `torch/fx/interpreter.py` | 图的遍历与解释 |

讲义在第 03 章（[03-前端与周边系统](03-前端与周边系统-Dynamo-guard与符号形状.md)）讨论 FX Graph 的构建过程。

```python
# torch/fx/graph.py — Graph 类管理节点集合和边关系
class Graph:
    """FX 计算图——Inductor 编译栈的"AST" """
    def placeholder(self, name): ...                    # 输入节点
    def call_function(self, target, args, kwargs): ...  # 函数调用节点
    def call_module(self, target, args, kwargs): ...    # 模块调用节点
    def output(self, result): ...                       # 输出节点
    def lint(self): ...                                 # 图的合法性检查（类比语法检查）

# torch/fx/node.py — Node 类
class Node:
    """FX 图中的一个节点——类比 AST 中的语法节点"""
    op: str           # "placeholder"、"call_function"、"call_module"、"output"
    target: Callable  # 实际调用的函数或模块
    args: Tuple       # 位置参数（定义数据依赖边）
    users: Dict       # 谁使用了我（反向引用）
```

传统编译器由语法分析器从 token 流构建 AST；Dynamo 则通过字节码追踪，从 Python 程序的执行过程中构建 FX Graph。FX Graph 的 `placeholder`、`call_function`、`output` 三种节点类型，分别类比 AST 中的变量声明、函数调用和返回语句。

### 第 4 章 语义分析与中间表示（Semantic Analysis and Intermediate Representations）

EaC 这一章的核心概念包括：IR 的层次与设计（高层 IR 与低层 IR）；静态单赋值（SSA）；基本块与控制流图；值编号；类型系统与类型检查。

| Inductor 组件 | 源文件 | 对应的概念 |
|-------------|--------|-----------|
| Inductor IR 的定义 | `torch/_inductor/ir.py` | 多层次的 IR 设计 |
| `TensorBox` | `ir.py` 中的 `class TensorBox` | SSA 式的张量抽象（不可变语义） |
| `StorageBox` | `ir.py` 中的 `class StorageBox` | 存储层的包装（管理 buffer 的生命周期） |
| `Buffer` | `ir.py` 中的 `class Buffer` | 已经 realize 的计算结果，类比基本块中的变量 |
| `Pointwise`、`Reduction` | `ir.py` 中的 `class Pointwise`、`class Reduction` | IR 的操作节点类型 |
| `LoopBody` | `torch/_inductor/loop_body.py` | 循环体的 IR，内含基本块式的指令序列 |
| 大小变量 | `torch/_inductor/sizevars.py` | 符号化的维度表达式管理 |

讲义第 05 章（[05-中间表示](05-中间表示-数据结构与设计思想.md)）讲 IR 的层次结构、SSA 式的设计，以及 IR 节点与基本块的类比。

```python
# torch/_inductor/ir.py — IR 层次结构
class IRNode:
    """IR 节点基类——所有 IR 节点的公共接口"""
    def get_name(self): ...
    def realize(self): ...  # 强制 realize（类比 SSA 中的 materialization）

class TensorBox(MutableBox):
    """张量盒子——提供类似 SSA 的不可变接口
    外层包装，跟踪 view 操作（如 reshape、permute），
    内部指向 StorageBox，而 StorageBox 指向实际的 IR 数据"""
    pass

class StorageBox(MutableBox):
    """存储盒子——管理底层 IR 数据的生命周期
    一个 StorageBox 可能被多个 TensorBox 共享（view 关系）"""
    pass

class Buffer(IRNode, CodegenSymbol):
    """已经 realize 的计算结果——对应一个需要分配内存的张量
    包含 name（唯一标识）、data（计算逻辑的 IR 节点）、layout（内存布局）"""
    pass

class Pointwise(Loops):
    """逐元素计算的 IR 节点——循环体的每个元素独立计算"""
    # ranges: 循环范围（类比基本块中的迭代空间）
    # body: LoopBody（类比基本块中的指令序列）

class Reduction(Loops):
    """规约操作的 IR 节点——包含规约维度和规约操作"""
    # ranges: 正常循环范围
    # reduction_ranges: 规约维度范围
```

### 第 5 章 语法导向翻译（Syntax-Directed Translation）

EaC 这一章的核心概念包括：翻译方案（translation scheme）；属性文法（attribute grammar），分为综合属性（synthesized attribute）与继承属性（inherited attribute）；自顶向下的翻译与自底向上的翻译；模式驱动的翻译规则；翻译中的类型转换与隐式规则。

| Inductor 组件 | 源文件 | 对应的概念 |
|-------------|--------|-----------|
| lowering 注册表 | `torch/_inductor/lowering.py` | 翻译规则的映射表 |
| `GraphLowering` | `torch/_inductor/graph.py` | 编排翻译过程 |
| 分解规则 | `torch/_inductor/decomposition.py` | 把复杂算子分解成基本算子 |
| 模式匹配器 | `torch/_inductor/pattern_matcher.py` | 模式驱动的翻译 |
| FX pass | `torch/_inductor/fx_passes/` | 图级别的翻译变换 |

讲义第 07 章（[07-Lowering](07-Lowering-从FX图到Inductor-IR.md)）讲 lowering 的机制，第 06 章（[06-FX图级优化](06-FX图级优化-pass-模式匹配与算子分解.md)）讲模式匹配器和 FX pass。

```python
# torch/_inductor/lowering.py — 翻译规则的注册
# 每个注册调用相当于一条翻译规则（类比 EaC 的语义动作）

lowerings: Dict[Callable, Callable] = {}  # 全局翻译规则表

def register_lowering(aten_op, decomp_fn=None):
    """注册一个算子的 lowering 规则——类比翻译方案中的一条产生式"""
    def decorator(fn):
        lowerings[aten_op] = fn  # 将 FX 算子映射到 IR 构建函数
        return fn
    return decorator

# 示例：torch.add 的翻译规则
@register_lowering(aten.add)
def add(lowering_fn, input, other, alpha=1):
    """将 FX 的 aten.add 翻译为 Inductor 的 Pointwise IR"""
    # 类比：语义动作 { val = new_tmp(); emit(IR_ADD, val, input, other) }
    return make_pointwise(
        lambda input, other: input + alpha * other
    )(input, other)

# torch/_inductor/graph.py — GraphLowering 编排翻译
class GraphLowering(torch.fx.Interpreter):
    """遍历 FX Graph，对每个节点调用对应的 lowering 规则"""
    def placeholder(self, target, args, kwargs):
        # 创建输入 TensorBox（继承属性：从输入推导的 shape/dtype）
        ...

    def call_function(self, target, args, kwargs):
        # 查找翻译规则（综合属性：根据 target 和 args 生成 IR 节点）
        return lowerings[target](*args, **kwargs)

    def output(self, target, args, kwargs):
        # 收集输出，realize 所有尚未 realize 的 buffer
        ...
```

注册表中的每个条目相当于一条翻译规则，对应 EaC 里的语义动作：`GraphLowering` 遍历 FX Graph，遇到每个 `call_function` 节点就用 `target` 去查 `lowerings` 表，调用查到的函数生成 IR 节点。

### 第 6 章 编译器前端综述（The Frontend）

EaC 这一章的核心概念包括：前端的职责，即词法分析、语法分析、语义分析直到 IR 生成；符号表管理；错误检测与恢复；前端与后端的接口；中间表示的选择。

| Inductor 组件 | 源文件 | 对应的概念 |
|-------------|--------|-----------|
| Dynamo 追踪入口 | `torch/_dynamo/eval_frame.py` | 前端入口点 |
| guard 管理 | `torch/_dynamo/guards/` | 符号表、假设的管理 |
| graph break 处理 | `torch/_dynamo/resume_execution.py` | 错误恢复（类比前端的容错机制） |
| 字节码解释器 | `torch/_dynamo/symbolic_convert.py` | 核心的追踪逻辑 |
| 假设管理 | `torch/_dynamo/variables/` | 追踪变量的类型和值 |

讲义第 03 章（[03-前端与周边系统](03-前端与周边系统-Dynamo-guard与符号形状.md)）讲 guard 和 graph break。

```python
# torch/_dynamo/eval_frame.py — 前端入口
def _compile(frame, compiler_fn, ...):
    """拦截 Python 函数调用帧——编译器前端的入口点"""
    # 1. 检查是否可以编译（类比前端的有效性检查）
    # 2. 启动字节码追踪（类比前端的词法分析和语法分析）
    # 3. 生成 Guard 条件（类比前端的符号表约束）
    # 4. 产出 FX Graph（类比前端输出 IR）
    ...

# torch/_dynamo/guards/ — Guard 的管理（类比符号表中的约束）
# Guard 记录编译时的假设条件：
#   "tensor_size == [32, 512]"
#   "dtype == torch.float32"
#   "device == 'cuda:0'"
# 运行时检查这些条件——如果违反，回退到 eager mode（类比前端的错误恢复）
```

### 第 7 章 后端综述（The Backend）

EaC 这一章的核心概念包括：后端的职责，即指令选择、寄存器分配、指令调度；指令集架构（ISA）与目标机器描述；编译器后端的组织，即三阶段后端模型；代码生成策略；多目标支持。

| Inductor 组件 | 源文件 | 对应的概念 |
|-------------|--------|-----------|
| 编译入口 | `torch/_inductor/compile_fx.py` | 后端的编排 |
| 调度器 | `torch/_inductor/scheduler.py` | 融合与排序（对应后端三阶段中的调度） |
| Triton 代码生成 | `torch/_inductor/codegen/triton.py` | GPU 指令选择 |
| C++ 代码生成 | `torch/_inductor/codegen/cpp.py` | CPU 指令选择 |
| 内存规划 | `torch/_inductor/codegen/memory_planning.py` | 寄存器与内存的分配 |
| 输出封装 | `torch/_inductor/output_code.py` | 最终可执行代码的封装 |

讲义第 01 章（[01-全景](01-全景-编译生命周期与数据流.md)）讲后端的架构，第 17 章（[17-端到端](17-端到端-编译流程回顾与完整追踪.md)）把后端的各个阶段串起来讲。

```python
# torch/_inductor/compile_fx.py — 后端入口
def compile_fx(model, example_inputs, ...):
    """Inductor 后端的入口函数——编排三阶段后端"""
    # 后端三阶段（EaC Ch.7）：
    #   1. 指令选择 → codegen/triton.py 或 codegen/cpp.py
    #   2. 寄存器分配 → codegen/memory_planning.py
    #   3. 指令调度 → scheduler.py
    ...

# torch/_inductor/codegen/triton.py — GPU 目标（类比某种特定 ISA 的后端）
class TritonKernel:
    """GPU 后端的代码生成器——将 IR 翻译为 Triton kernel"""
    ...

# torch/_inductor/codegen/cpp.py — CPU 目标（类比另一种 ISA 的后端）
class CppKernel:
    """CPU 后端的代码生成器——将 IR 翻译为 C++ 循环"""
    ...
```

EaC 后端的三个阶段在 Inductor 里分别落在三个位置：指令选择落在 `codegen/triton.py` 或 `codegen/cpp.py`，由 `TritonKernel` 和 `CppKernel` 这两个针对不同目标的代码生成器完成，它们的关系类似针对不同 ISA 的后端；寄存器分配对应内存规划；指令调度对应 `scheduler.py`。

### 第 8 章 优化简介（Introduction to Optimization）

EaC 这一章的核心概念包括：优化的定义，即在不改变语义的前提下找到等价但更高效的程序形式；常量折叠与常量传播；公共子表达式消除；死代码消除；值编号；优化的分类，分为局部（local）、全局（global）和过程间（interprocedural）三种；优化的安全性（safety）与收益性（profitability）。

| Inductor 组件 | 源文件 | 对应的概念 |
|-------------|--------|-----------|
| CSE | `torch/_inductor/ir.py` 中与 `cse` 相关的方法 | 公共子表达式消除 |
| 常量折叠 | `torch/_inductor/constant_folding.py` | 常量折叠 |
| DCE | `torch/_inductor/fx_passes/` 中的各个 pass | 死代码消除 |
| post-grad pass | `torch/_inductor/fx_passes/post_grad.py` | 反向传播之后的优化 |
| pre-grad pass | `torch/_inductor/fx_passes/pre_grad.py` | 反向传播之前的优化 |
| reinplace | `torch/_inductor/fx_passes/reinplace.py` | 改成原地修改的优化（减少内存分配） |
| 索引优化 | `torch/_inductor/optimize_indexing.py` | 索引表达式的简化 |

讲义第 06 章（[06-FX图级优化](06-FX图级优化-pass-模式匹配与算子分解.md)）讲这些优化 pass。

```python
# torch/_inductor/constant_folding.py — 常量折叠
# 在编译时计算可以确定的常量表达式
class ConstantFolder:
    """遍历 FX Graph，识别可折叠的常量表达式"""
    ...

# torch/_inductor/ir.py — CSE 的实现（值编号）
# 在 ir.py 中，通过缓存已计算的 IR 表达式来消除重复计算
# 类比 EaC 中的值编号算法：
#   hash_table = {}
#   for expr in expressions:
#       if expr.key in hash_table:
#           replace expr with hash_table[expr.key]  # CSE
#       else:
#           hash_table[expr.key] = expr

# torch/_inductor/fx_passes/reinplace.py — 改成原地修改
# 将 out-of-place 操作转换为 in-place 操作，减少内存分配
# 例如：aten.add → aten.add_ (节省一次 buffer 分配)
```

### 第 9 章 循环优化（Loop Optimizations）

EaC 这一章的核心概念包括：循环不变量外提（LICM）；循环融合与循环分裂；循环展开；循环嵌套的交换、反转与倾斜（interchange、reversal、skewing）；循环分块（tiling、blocking）；数据局部性优化；向量化与 SIMD。

| Inductor 组件 | 源文件 | 对应的概念 |
|-------------|--------|-----------|
| 融合决策 | `torch/_inductor/scheduler.py` | 循环融合的核心逻辑 |
| `FusedSchedulerNode` | `scheduler.py` 中的 `class FusedSchedulerNode` | 融合之后的节点 |
| tiling 策略 | `torch/_inductor/tiling_utils.py` | 分块策略 |
| Triton kernel 生成 | `torch/_inductor/codegen/triton.py` | 向量化与并行化 |
| CPU SIMD | `torch/_inductor/codegen/simd.py` | CPU 向量化 |
| 融合区域分析 | `torch/_inductor/fx_passes/fusion_regions.py` | 识别可以融合的候选区域 |

这张表把 `torch/_inductor/codegen/simd.py` 对应为 CPU 向量化。第 20 章的类名索引对这个文件的说法不同：`codegen/simd.py` 中的 `SIMDKernel` 和 `SIMDScheduling` 是 Triton、Metal、Halide 等后端共用的基类，CPU 的向量化 kernel（`CppVecKernel`）和向量化的 overrides（`CppVecOverrides`）在 `codegen/cpp.py` 中。两种说法出自不同的材料，这里都保留。

讲义第 09 章（[09-融合策略与调度](09-融合策略与调度.md)）讲融合策略和循环优化，第 11 章（[11-Tiling专题](11-Tiling专题.md)）专门讲 tiling。

```python
# torch/_inductor/scheduler.py — 循环融合
class Scheduler:
    def _fuse_nodes(self):
        """循环融合的决策算法
        遍历所有 SchedulerNode，根据依赖关系和代价模型
        决定哪些节点应该融合为一个 kernel"""
        ...

    def _can_fuse(self, node1, node2):
        """判断两个节点是否可以融合
        条件：依赖关系兼容、没有写-写冲突、内存带宽收益"""
        ...

# torch/_inductor/codegen/triton.py — GPU 的向量化与并行化
# Triton kernel 中的 BLOCK_SIZE 参数对应 tiling 的块大小
# 每个 program instance 处理一个 tile——类比循环分块
class TritonKernel:
    def _generate_kernel(self, ...):
        # 生成形如下列的 Triton 代码：
        # @triton.jit
        # def kernel(ptr, BLOCK_SIZE: tl.constexpr):
        #     offsets = tl.arange(0, BLOCK_SIZE)  # -- tiling
        #     data = tl.load(ptr + offsets)        # -- 向量化内存访问
        #     ...
```

### 第 10 章 指令选择（Instruction Selection）

EaC 这一章的核心概念包括：指令选择的定义，即把 IR 操作映射成目标机器的指令；树模式匹配（tree-pattern matching）；DAG 模式匹配；覆盖（covering）与最优覆盖；指令选择中的代价模型；基于语法的指令选择（grammar-based selection）。

| Inductor 组件 | 源文件 | 对应的概念 |
|-------------|--------|-----------|
| Triton 代码生成 | `torch/_inductor/codegen/triton.py` | GPU 指令选择 |
| C++ 代码生成 | `torch/_inductor/codegen/cpp.py` | CPU 指令选择 |
| GEMM 模板 | `torch/_inductor/codegen/cpp_gemm_template.py` | 矩阵乘法的专用指令选择 |
| Triton kernel 模板 | `torch/_inductor/codegen/triton.py` | Triton kernel 的模式匹配 |
| 算法选择 | `torch/_inductor/select_algorithm.py` | 选择最优的算法实现 |
| 外部 kernel | `torch/_inductor/codegen/custom_extern_kernel_codegen.py` | 调用外部优化好的 kernel |
| CUTLASS 集成 | `torch/_inductor/codegen/cutlass/` | 使用 CUTLASS 库的 GEMM 实现 |

讲义第 14 章（[14-Kernel代码生成](14-Kernel代码生成.md)）讲 kernel 的代码生成，第 16 章（[16-代码生成代码走读](16-代码生成代码走读与调试.md)）按调用链走读代码生成。

```python
# torch/_inductor/codegen/triton.py — GPU 指令选择
# 将 Inductor IR 中的操作"翻译"为 Triton 内置操作
# 类比 EaC 中的树模式匹配：
#
#   IR: Pointwise(op=mul, inputs=[a, b])
#   →  Triton: tl.load(a_ptr + offsets) * tl.load(b_ptr + offsets)
#
#   IR: Reduction(op=sum, axis=0)
#   →  Triton: tl.sum(data, axis=0)

# torch/_inductor/select_algorithm.py — 算法选择
# 对于矩阵乘法等操作，选择最优实现：
#   - Triton kernel（通用实现）
#   - CUTLASS kernel（高度优化的 GEMM）
#   - cuBLAS（供应商库）
# 类比指令选择中的代价模型：不同"指令"有不同的代价

# torch/_inductor/codegen/cpp.py — CPU 指令选择
# 将 IR 操作映射为 C++ intrinsics：
#   IR: Pointwise(op=add) → C++: _mm256_add_ps (AVX2)
#   IR: Pointwise(op=mul) → C++: _mm256_mul_ps (AVX2)
```

### 第 11 章 指令调度（Instruction Scheduling）

EaC 这一章的核心概念包括：指令调度的定义，即确定操作的最优执行顺序；列表调度；关键路径分析；前向调度与后向调度；软件流水线（software pipelining）；调度中的资源约束；依赖图的构建与分析。

| Inductor 组件 | 源文件 | 对应的概念 |
|-------------|--------|-----------|
| 调度器 | `torch/_inductor/scheduler.py` | 节点排序的核心逻辑 |
| 依赖分析 | `torch/_inductor/dependencies.py` | 依赖图的构建 |
| `MemoryDep` | `dependencies.py` 中的 `class MemoryDep` | 内存依赖（读-写、写-读、写-写） |
| `StarDep`、`WeakDep` | `dependencies.py` | 特殊的依赖类型 |
| 关键路径的计算 | `scheduler.py` 中的相关逻辑 | 调度优先级的计算 |
| CUDA Graph | `torch/_inductor/cudagraph_trees.py` | 调度与 CUDA graph 的集成 |

讲义第 08 章（[08-依赖分析](08-依赖分析.md)）讲依赖图的构建，第 13 章（[13-指令调度](13-指令调度.md)）讲调度的算法。

```python
# torch/_inductor/dependencies.py — 依赖图的构建
class MemoryDep(Dep):
    """内存依赖——记录两个节点之间的内存访问冲突
    类比 EaC 中的依赖边：true dependence (RAW), anti dependence (WAR),
    output dependence (WAW)"""
    def __init__(self, name, index, size):
        self.name = name     # buffer 名称
        self.index = index   # 访问的索引范围
        self.size = size     # 访问的大小

# torch/_inductor/scheduler.py — 调度算法
class Scheduler:
    def _schedule_nodes(self):
        """节点排序——类比列表调度算法
        1. 构建依赖图
        2. 计算关键路径长度
        3. 按优先级排序（关键路径优先、融合组优先）
        4. 生成最终执行顺序"""
        ...

    def _create_iteration_order(self):
        """确定迭代顺序——前向调度或后向调度"""
        ...
```

### 第 12 章 寄存器分配（Register Allocation）

EaC 这一章的核心概念包括：寄存器分配的定义，即把数量无限的虚拟寄存器映射到数量有限的物理寄存器；图着色算法（graph coloring）；活跃性分析；干涉图（interference graph）；寄存器合并（coalescing）；寄存器溢出（spilling）；寄存器重命名。

| Inductor 组件 | 源文件 | 对应的概念 |
|-------------|--------|-----------|
| buffer 管理 | `torch/_inductor/ir.py` 中的 `Buffer` 类 | 虚拟"寄存器"（每个 buffer 对应一个虚拟寄存器） |
| 内存规划 | `torch/_inductor/codegen/memory_planning.py` | 内存的分配与复用（类比寄存器分配） |
| memory donation | `torch/_inductor/memory.py` | 内存的捐赠与复用（类比寄存器合并） |
| buffer 名称管理 | `torch/_inductor/utils.py` | 唯一命名（类比虚拟寄存器的编号） |
| 输出代码 | `torch/_inductor/output_code.py` | 最终封装中的 buffer 生命周期管理 |

讲义第 12 章（[12-内存管理](12-内存管理.md)）讲内存管理和 buffer 的分配。

```python
# torch/_inductor/codegen/memory_planning.py — 内存分配
# 类比图着色的寄存器分配：
#   Buffer = 虚拟寄存器
#   物理内存 = 物理寄存器
#   Buffer 生命周期 = 活跃区间
#   内存复用 = 寄存器合并
#
# 算法：
#   1. 计算每个 buffer 的生命周期（活跃性分析）
#   2. 将同时活跃的 buffer 映射到不同的内存区域（干涉图着色）
#   3. 合并生命周期不重叠的 buffer（寄存器合并）
#   4. 溢出过大的 buffer 到动态分配区（寄存器溢出）

class MemoryPlanning:
    """管理 buffer 的内存分配——Inductor 版本的寄存器分配"""
    ...

# torch/_inductor/memory.py — memory donation
# 当一个 buffer 不再需要时，将其内存"捐赠"给后续的 buffer
# 类比寄存器合并：两个不冲突的变量共享同一个寄存器
```

### 第 13 章 后端编译总结（The Back End — A Look Back）

EaC 这一章的核心概念包括：后端三个阶段的交互，即指令选择、寄存器分配与指令调度之间的关系；编译器后端的工程组织；不同优化之间的交互与冲突；端到端的正确性验证；编译器的测试与质量保证。

| Inductor 组件 | 源文件 | 对应的概念 |
|-------------|--------|-----------|
| 编译主流程 | `torch/_inductor/graph.py` | 端到端的编排 |
| 编译入口 | `torch/_inductor/compile_fx.py` | 流程的协调 |
| AOT Autograd | `torch/_functorch/aot_autograd.py` | 自动微分与编译的集成 |
| 编译缓存 | `torch/_inductor/cache.py` | 编译结果的缓存与复用 |
| CUDA Graph 集成 | `torch/_inductor/cudagraph_trees.py` | 运行时的优化 |
| wrapper 生成 | `torch/_inductor/codegen/wrapper.py` | 最终可执行代码的封装 |

讲义第 17 章（[17-端到端](17-端到端-编译流程回顾与完整追踪.md)）把后端的各个阶段串起来讲。

```python
# torch/_inductor/graph.py — GraphLowering.compile()
# 展示后端三阶段的完整交互：
class GraphLowering:
    def compile(self):
        """端到端编译流程"""
        # 阶段 1：翻译（EaC Ch.5）
        self._lower_graph()  # FX Graph → Inductor IR

        # 阶段 2：优化（EaC Ch.8）
        self._optimize_ir()  # CSE, DCE, 常量折叠

        # 阶段 3：调度 + 代码生成（EaC Ch.9-12）
        # 3a. 依赖分析（Ch.11）
        # 3b. 融合决策（Ch.9）
        # 3c. 节点排序（Ch.11）
        # 3d. 代码生成（Ch.10）
        # 3e. 内存规划（Ch.12）
        scheduler = Scheduler(self.buffers)
        scheduler.run()  # 执行 3a-3e

        # 阶段 4：封装为可执行模块
        wrapper = WrapperCodeGen()
        wrapper.generate(scheduler.scheduled_nodes)
        return wrapper.compile()
```

## 21.3 从讲义章节回查 EaC

下表从讲义的角度列出各章涉及的 EaC 章节（按映射表的编号），需要回查理论背景时可以按章查找。

| 讲义章节 | 主要的 EaC 章节 | 次要的 EaC 章节 | 理论重点 |
|---------|----------------|----------------|---------|
| 第 00 章，编译器设计导论（[00-导览](00-导览-一个例子走完编译全流程.md)） | 第 1 章、第 7 章 | 第 3 章 | 三阶段模型、关注点分离 |
| 第 03 章，FX Graph 的构建（[03-前端与周边系统](03-前端与周边系统-Dynamo-guard与符号形状.md)） | 第 2 章、第 3 章、第 6 章 | 第 1 章 | 词法分析、语法分析、前端综述 |
| 第 05 章，IR 设计（[05-中间表示](05-中间表示-数据结构与设计思想.md)） | 第 4 章 | 第 5 章 | SSA、CFG、IR 的层次 |
| 第 07 章，lowering（[07-Lowering](07-Lowering-从FX图到Inductor-IR.md)） | 第 5 章 | 第 4 章 | 语法导向翻译、属性文法 |
| 第 06 章，图优化（[06-FX图级优化](06-FX图级优化-pass-模式匹配与算子分解.md)） | 第 8 章 | | CSE、DCE、常量折叠 |
| 第 08 章，依赖分析（[08-依赖分析](08-依赖分析.md)） | 第 11 章 | 第 4 章 | 依赖图、活跃性分析 |
| 第 09 章，融合与循环优化（[09-融合策略与调度](09-融合策略与调度.md)） | 第 9 章 | 第 10 章 | 融合、tiling、向量化 |
| 第 14 章，代码生成（[14-Kernel代码生成](14-Kernel代码生成.md)） | 第 10 章 | | 指令选择、模式匹配 |
| 第 12 章，内存管理（[12-内存管理](12-内存管理.md)） | 第 12 章 | 第 11 章 | 图着色、活跃性分析 |
| 第 13 章，指令调度（[13-指令调度](13-指令调度.md)） | 第 11 章 | 第 9 章 | 列表调度、关键路径 |
| 第 17 章，端到端回顾（[17-端到端](17-端到端-编译流程回顾与完整追踪.md)） | 第 13 章、第 7 章 | | 后端的组织、三个阶段的交互 |
| 第 03 章，生态协同（[03-前端与周边系统](03-前端与周边系统-Dynamo-guard与符号形状.md)） | 第 1 章 | 第 7 章 | 编译器的设计空间 |

下表标出每一对"EaC 章节与 Inductor 模块"之间关联的强度：`***` 表示强关联，`*` 表示弱关联，空白表示没有列出关联。

| EaC 章节 \ Inductor 模块 | Dynamo | FX | Lowering | IR | Scheduler | Dependencies | Codegen | Memory Planning |
|--------------------------|--------|-----|----------|-----|-----------|-------------|---------|-----------------|
| 第 1 章 编译器概览 | `**` | `**` | `*` | `*` | `*` | `*` | `*` | `*` |
| 第 2 章 词法分析 | `***` | `*` | | | | | | |
| 第 3 章 语法分析 | `*` | `***` | | | | | | |
| 第 4 章 中间表示 | | `*` | `*` | `***` | `*` | | | |
| 第 5 章 语法导向翻译 | | `*` | `***` | `*` | | | | |
| 第 6 章 前端综述 | `***` | `**` | | | | | | |
| 第 7 章 后端综述 | | | `*` | `*` | `**` | `*` | `***` | `**` |
| 第 8 章 优化简介 | | | `*` | `***` | `*` | | | |
| 第 9 章 循环优化 | | | | `*` | `***` | `*` | `**` | `*` |
| 第 10 章 指令选择 | | | | `*` | | | `***` | |
| 第 11 章 指令调度 | | | | | `***` | `***` | `*` | `*` |
| 第 12 章 寄存器分配 | | | | `*` | `*` | `*` | | `***` |
| 第 13 章 后端总结 | | | `*` | `*` | `**` | `*` | `**` | `**` |

## 21.4 映射表与阅读笔记的章号对照

映射表和阅读笔记对 EaC 各章的编号不一致：两份材料里只有第 2 章、第 3 章和第 8 章指向同一个主题（笔记没有引用第 1 章），其余同一个章号在两份材料里指向不同的章。例如第 7 章在映射表里是后端综述，在笔记里是代码形态；第 9 章在映射表里是循环优化，在笔记里是数据流分析。本章不判断哪一种编号与原书一致，只是按标题把两种编号对照如下。"未引用"表示那份材料没有提到这一章。

| 主题 | 映射表中的章 | 阅读笔记中的章 |
|------|-------------|---------------|
| 编译器概览（Overview of Compilation） | 第 1 章 | 未引用 |
| 词法分析（Scanners） | 第 2 章 | Chapter 2 |
| 语法分析（Parsers） | 第 3 章 | Chapter 3 |
| 上下文敏感分析（Context-Sensitive Analysis） | 并入第 4 章的标题"语义分析与中间表示"，该章的概念列表里只有"类型系统与类型检查"与之相关 | Chapter 4 |
| 中间表示（Intermediate Representations） | 第 4 章（语义分析与中间表示） | Chapter 5 |
| 语法导向翻译（Syntax-Directed Translation） | 第 5 章 | 未引用 |
| 编译器前端综述（The Frontend） | 第 6 章 | 未引用 |
| 过程抽象（The Procedure Abstraction） | 未涉及 | Chapter 6 |
| 后端综述（The Backend） | 第 7 章 | 未引用 |
| 代码形态（Code Shape） | 未涉及 | Chapter 7 |
| 优化简介（Introduction to Optimization） | 第 8 章 | Chapter 8 |
| 循环优化（Loop Optimizations） | 第 9 章 | 未引用；笔记认为书里没有这部分内容，需要另外补充（见 21.7 节） |
| 数据流分析（Data-Flow Analysis） | 未单独列出 | Chapter 9 |
| 标量优化（Scalar Optimizations） | 未单独列出 | Chapter 10 |
| 指令选择（Instruction Selection） | 第 10 章 | Chapter 11 |
| 指令调度（Instruction Scheduling） | 第 11 章 | Chapter 12 |
| 寄存器分配（Register Allocation） | 第 12 章 | Chapter 13 |
| 后端编译总结（The Back End — A Look Back） | 第 13 章 | 未引用 |

## 21.5 阅读思路：Inductor 与传统编译器的差别

EaC 是为 C、C++ 这类传统静态语言的编译器写的教材，篇幅很大。PyTorch Inductor 则是一个面向深度学习的 JIT 编译器，笔记把它称为领域特定语言（DSL）的 JIT 编译器。两者面向的对象不同，这决定了读这本书时的取舍，具体有三点：

- Inductor 不需要做词法分析和语法分析，前端的工作已经由 Python 解释器和 `torch.dynamo`、`torch.fx` 完成。
- Inductor 的重点在图级优化、算子融合（fusion）和内存复用上。
- Inductor 的后端不直接生成汇编，而是生成 Triton 代码（GPU）或 C++/OpenMP 代码（CPU）；更底层的寄存器分配等工作交给 Triton、LLVM 和 GCC 等编译器。

## 21.6 各章与 Inductor 开发的关系

按照与 Inductor 开发是否相关，笔记把 EaC 的各章分成四组。下面的章号沿用笔记的编号。

### 第一组：与 Inductor 的日常开发直接相关

读 `scheduler.py`、`fx_passes/`、`ir.py` 的源码时会反复用到这一组概念。

**中间表示（Intermediate Representations，IR）**，对应 Chapter 5。这是理解 Inductor 的第一步。Inductor 有自己的 IR（例如 `Pointwise`、`Reduction` 以及各种模板），读源码之前需要理解什么是控制流图、什么是数据依赖图（data dependence graph），以及 SSA 形式；`torch.fx` 本质上是一个简化的、平铺的 SSA 图。理解了 IR，才能看懂 Inductor 是怎样把 `torch.fx.Node` lowering 成 `inductor.ir.Buffer` 的。

**数据流分析（Data-Flow Analysis）**，对应 Chapter 9。深度学习编译器处理的主要内容是数据的流动，需要理解 def-use 链（定义-使用链）和活跃变量分析（liveness analysis）。Inductor 的内存规划、原地修改的显存复用优化和死代码消除都依赖活跃变量分析：一个张量什么时候被创建、什么时候被最后一次使用，是这些优化的依据。

**标量优化（Introduction to Optimization 与 Scalar Optimizations 两章）**，对应 Chapter 8 和 Chapter 10。需要理解死代码消除、常量折叠和公共子表达式消除。Inductor 在 `fx_passes/` 目录下有大量的 pass，做的就是这些传统编译器的优化工作，例如 `joint_graph_passes` 里的常量折叠。

### 第二组：对代码生成和架构设计有参考价值

做底层的代码生成（生成 Triton 脚本或 C++ 宏）时，这一组概念有用，建议通读并理解概念。

**指令选择（Instruction Selection）**，对应 Chapter 11。传统编译器讲的是怎样把 IR 变成机器指令，例如用树模式匹配（tree pattern matching）。Inductor 的模式匹配器（pattern matcher）常用于融合算子，笔记把它看作一种指令选择：Inductor 在 FX 图上寻找特定的子图（例如 Conv + BatchNorm + ReLU），然后选择一个优化过的融合算子或外部库（如 cuDNN、MKL）来替换它。

**代码形态（Code Shape）**，对应 Chapter 7。这一章讲高级语言结构（如循环、if-else）怎样转化为低级代码。Inductor 生成的是 Triton 或 C++，但在处理 `torch.cond`（控制流）或动态 shape 时，理解底层的代码形态有助于写出性能更好的目标代码。

### 第三组：了解概念和目标即可

这一组内容是传统后端里难度较大的部分。对 Inductor 开发者来说，了解它们的存在和目标就够了，算法细节（如图着色、列表调度）由底层编译器处理。

**寄存器分配（Register Allocation）**，对应 Chapter 13。Inductor 生成 Triton 代码之后，Triton 编译器把它转成 LLVM IR 和 PTX，寄存器分配最终由 NVCC 或 PTXAS 完成。开发者只需要知道寄存器溢出（register spilling）会导致性能下降，不需要自己实现图着色算法。

**指令调度（Instruction Scheduling）**，对应 Chapter 12。与上一条同理，通过指令重排来隐藏延迟的工作，主要由硬件和底层编译器（LLVM、NVCC）完成。

**过程抽象（The Procedure Abstraction）**，对应 Chapter 6。这一章讲函数调用约定（calling convention）和栈帧（stack frame）。Inductor 生成的通常是很扁平（flat）的 kernel，很少涉及复杂的嵌套 C ABI 函数调用。

### 第四组：与 Inductor 开发无关，可以跳过

**词法分析（Scanners）、语法分析（Parsers）和上下文敏感分析（Context-Sensitive Analysis）**，对应 Chapter 2、3、4。这些是传统编译器前端的工作。在 PyTorch 中，Python 解释器负责把文本解析成 AST，`torch.dynamo` 负责把 Python 字节码转换成 FX 图；数据到达 Inductor 时，已经是一张规整的计算图。在 Inductor 里不需要写正则表达式去解析字符串，也不需要关心 AST 和与上下文有关的类型检查。

## 21.7 EaC 之外需要补充的知识：循环优化与算子融合

笔记认为，EaC 没有覆盖现代 AI 编译器最重要的两个概念，读完前两组之后需要另外找论文或博客补充。

1. **循环优化（Loop Optimizations）**。笔记给出的估计是，AI 编译器 80% 的性能优化来自对多重循环的处理。需要了解循环分块（loop tiling）、循环展开（loop unrolling）和循环重排（loop permutation）。
2. **算子融合（Operator Fusion）**。这是 Inductor `scheduler` 模块的核心。需要理解什么样的算子可以融合（逐元素加逐元素，规约加逐元素），这涉及多面体模型（polyhedral model）或 Halide 的调度机制，即计算与调度分离（compute 与 schedule）。

笔记对阅读顺序的建议是：先读 Chapter 5（IR）和 Chapter 9（数据流分析），这两章能帮助读者很快看懂 Inductor 里的变量作用域和计算图操作；然后选读 Chapter 8 和 Chapter 10（优化）；其余的章在遇到问题时当作工具书查阅。

## 21.8 中间表示（Chapter 5）的要点

- **5.1 导言。** IR 是连接前端（源代码）和后端（机器码）的枢纽。它的抽象层级（高、中、低）一经选定，就限定了编译器能够做哪些分析和优化。
- **5.2 图形化中间表示（Graphical IRs）。**
  - 树与有向无环图（trees and DAGs）：用拓扑结构直接对应语法结构。DAG 把计算同一个值的节点合并，从图的结构上明确表示出公共子表达式的复用。
  - 控制流图（control-flow graph，CFG）：以基本块为节点、以控制转移为边，去掉计算细节，只描述程序跳转和执行的全局结构。
  - 数据依赖图（data dependence graph，DDG）：打乱指令在源代码中的书写顺序，只按数据"生产-消费"的因果关系重新组织指令，它是指令调度必须满足的最小约束。
- **5.3 线性中间表示（Linear IRs）。**
  - 栈式代码（stack-machine code）：用隐式的栈顶操作数代替显式的操作数地址，代码体积紧凑，适合虚拟机解释执行。
  - 三地址码（three-address code，3AC）：每条指令有两个源操作数和一个目标操作数，形式规整，接近 RISC 汇编，是做大规模数据流分析和标量优化的常用形式。
- **5.4 将值映射到名字（Mapping Values to Names）。** 引入理论上数量无限的临时虚拟寄存器（virtual register），把"逻辑上的计算表达"与"物理存储的限制"分离开。
- **5.5 符号表（Symbol Tables）。** 用哈希表结合词法作用域栈，在编译的整个过程中以 $O(1)$ 的复杂度维护从"程序员使用的变量名"到"机器类型与内存属性"的映射。

## 21.9 优化简介（Chapter 8）的要点

- **8.1 导言与评判标准。** 优化要在保证程序外部可见的结果不变（安全性，safety）的前提下重写代码，使机器执行的代价最小（收益性，profitability）。
- **8.2 优化的作用域。** 把程序分成局部（基本块）、区域（扩展基本块、循环）、全局（函数）和过程间四级作用域，用来权衡分析算法的时间开销和代码重写带来的性能收益。
- **8.3 局部优化：值编号（local value numbering，LVN）。** 不看变量名，给底层的"计算结果与操作符"分配散列编号。在一个基本块内，它同时完成三件事：公共子表达式消除、常量折叠和代数化简。
- **8.3 局部优化：树高平衡（tree-height balancing）。** 利用操作符的结合律和交换律，把串行的计算树"压扁"成层数更少的平衡树，为超标量处理器的多发射流水线暴露更多的指令级并行度（ILP）。
- **8.4 区域优化：超局部值编号（superlocal value numbering，SVN）。** 沿扩展基本块（EBB）这条没有汇合点的单向前向路径，把 LVN 以字典形式保存的状态继承下去，以较低的代价消除跨基本块边界的局部冗余。
- **8.4 区域优化：循环展开（loop unrolling）。** 复制循环体并合并边界测试条件，用代码体积的膨胀，换取分支跳转开销的消除和更大的跨迭代优化空间。
- **8.5 与 8.6：全局优化和过程间优化。** 这两节讨论相位顺序问题（phase ordering）。编译器无法求出绝对最优的 pass 执行顺序，因此现代编译器依靠试探、循环和启发式规则进行多轮优化。

## 21.10 数据流分析（Chapter 9）的要点

可达定义、活跃变量分析这类数据流分析，是编译器在命令式程序上总结出来的一套方法。SSA 的做法不同，它改变了程序本身的书写形式，让每个名字只赋值一次。笔记把 SSA 带来的好处归为四个变化。

### SSA 带来的四个变化

**从存储位置到值本身，位置与值分离开。** 在 C++ 这样的命令式语言里，变量名（例如 `x`）是一个内存位置或者寄存器的代号，这个位置可以被反复写入。代码读取 `x` 时，读到的是这个位置当前的状态；要确定这个状态是什么，编译器必须考虑执行的先后顺序和各种 if-else 分支，推断这个位置被谁写过。这种由名字的复用造成的依赖，叫名字依赖（name dependency）。在 SSA 中，名字不再代表存储位置，而是代表值本身：`x1` 是在某处产生的一份数据，`x2` 是另一份独立的数据，两者都不会被覆盖。编译器因此不再受存储位置的约束，优化算法不需要关心数据存放在哪里，只需要关心数据怎样流动、怎样变换；程序中真实的数据依赖（true data dependency）因此被直接表达出来。

**从命令式代码到引用透明的表达式。** SSA 给命令式代码带来了引用透明性（referential transparency）。在代数里，如果已知 $A = 5$，后面的所有公式都可以把 $A$ 替换成 5。在传统的 C++ 里不能这样做，因为 $A$ 可能在两行代码之间被加了 1。SSA 中每个名字只赋值一次，是不可变的，相当于数学里的常量。笔记据此认为，常量传播和公共子表达式消除在 SSA 中可以做成 $O(1)$ 的替换，替换过程不需要额外的分析。

**从稠密分析到稀疏分析。** 这是 SSA 在工程实现上收益最大的一点。稠密分析的做法是：如果变量 `v` 在图的头部定义、在尾部使用，那么在非 SSA 形式下，数据流分析必须让 `v` 的存活信息流经中间的每一个基本块；中间有一万个基本块，就要更新一万次状态。SSA 把定义（def）和使用（use）用指针直接连在一起，形成 def-use 链，分析因此可以做成稀疏的：优化时编译器不沿控制流图的拓扑结构遍历，而是顺着 def-use 链直接跳转；中间隔着多少无关的分支，都能在 $O(1)$ 的步骤内找到数据的使用者。这种沿 def-use 链、基于边的稀疏传播，省掉了在逐个基本块上更新状态的开销；笔记对此的说法是，它让编译速度获得了指数级的提升。

**控制流的合并显式地写在 φ 节点里。** 在传统代码中，如果两个分支给同一个变量赋了不同的值，那么在分支汇合处，两个值的冲突是隐式的，编译器必须自己算出应该取哪一个，也就是要计算支配边界。SSA 在完成这次计算之后，在汇合点显式插入一个 φ（phi）节点，例如 `x3 = Phi(x1, x2)`。φ 节点把复杂的、全局的控制流冲突，变成了一条简单的、局部的赋值。后续的优化 pass（如死代码消除）不需要理解 if-else 和 while 循环，只要把 φ 节点当成一个有两个输入参数的普通函数来处理；全局问题变成了局部问题。

### 从 NPU 和 GPU 的执行模型看 SSA

从 PyTorch 前端往下走到 NPU 算子开发时，可以看到 NPU 的硬件设计（笔记以达芬奇架构为例）与 SSA 的思想是一致的。NPU 内部的指令调度器（instruction scheduler）本身是数据流驱动的：它不关心变量名，只关心一件事，即指令 B 所需要的数据（由指令 A 产生）就绪时，立即发射指令 B。非 SSA 的代码里充满了假依赖，包括反依赖以及写后读、写后写的冲突，这些假依赖会阻塞 NPU 的硬件流水线。SSA 通过不断给变量分配新的名字，消除了这些假依赖，把程序中的指令级并行度（ILP）充分暴露出来。笔记由此得出结论：Inductor 在生成 Triton 或 C++ 代码之前先在内部 IR 中采用 SSA 形式，是因为只有 SSA 形式的抽象才与异构计算芯片底层的执行模型相对应。

### 第九章各节的要点

- **9.1 导言。** 数据流分析的本质是：编译器静态推导程序在所有可能的运行路径上的状态集合，为"安全且有收益"的优化提供证明。
- **9.2 迭代数据流分析。**
  - 迭代算法的框架：利用半格（lattice）和转移函数，在控制流图上反复遍历、更新节点的状态，直到到达不动点，以此解决多条路径上状态合并的问题。
  - 支配性（dominance）：顺向求出图上的"必经之路"，确定程序执行的先后和因果关系。
  - 活跃变量（live variable）：逆向推导一个变量将来是否还会被读取，为寄存器分配和死代码消除划定变量生命期的终点。
  - 可用表达式与到达定义（available expressions、reaching definitions）：顺向追踪赋值操作的有效范围，为常量传播和公共子表达式消除提供替换的依据。
- **9.3 静态单赋值形式（SSA）。**
  - SSA 的做法：每赋值一次就产生一个新版本，消除变量名复用造成的假的读写依赖，把控制流和数据流统一起来。
  - 支配边界（dominance frontier）：找出一个节点的支配作用"刚好结束、并且与其他路径汇合"的第一批节点，用最小的代价确定 φ 函数的插入位置。
  - φ 函数的插入：在控制流汇合的位置显式创建一个"多路选择"节点，吸收不同控制分支带来的版本分歧。
  - 重命名算法（renaming，9.3.4）：结合栈的局部作用域遮蔽和支配树的全局遍历，完成从旧变量到新的 SSA 版本的映射。
  - 退出 SSA 形式：在生成最终目标代码之前，把 φ 节点还原成各条前驱路径末尾真实的寄存器拷贝（copy）指令。
- **9.4 过程间分析。**
  - 调用图（call graph）：跨过函数的边界，构建整个程序静态调用关系的有向图。
  - 过程间常量传播（interprocedural constant propagation）：采用"乐观假设（⊤）、收集到事实（c）、遇到矛盾就放弃（⊥）"的格状态机，通过工作队列在函数之间传递上下文的取值信息。
  - 别名分析（alias analysis）：保守地估计不同的指针或引用是否指向同一块内存，以此放开因为"内存可能重叠"而受到限制的内存访问并行度。
- **9.5 结构性数据流分析。**
  - 可规约性（reducibility，9.5.1）：用 T1（消除自环）和 T2（合并只有一个前驱的节点）两种变换，检验控制流图能否像代数公式一样逐层化简为单个节点。
  - 基于区域的分析（region-based analysis）：用"自底向上提取各区域的摘要，自顶向下把摘要代入求解"的两遍结构化扫描，代替迭代算法。

