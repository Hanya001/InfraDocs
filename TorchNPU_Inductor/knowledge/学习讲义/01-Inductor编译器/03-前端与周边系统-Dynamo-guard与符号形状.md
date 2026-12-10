# 03 前端与周边系统：Dynamo、guard 与符号形状

Inductor 的输入是 FX Graph。这张图不是由 Inductor 自己产生的，而是来自 TorchDynamo（下文简称 Dynamo）：Dynamo 拦截 Python 函数的执行，对字节码（bytecode）做符号执行（symbolic execution），把其中的张量运算记录下来。本章前半部分（3.1 到 3.7 节）讲 Dynamo 怎样从 Python 代码得到 FX Graph，内容包括 FX Graph 的数据结构、Dynamo 表示 Python 值所用的 `VariableTracker` 和 `Source`、指令翻译器 `InstructionTranslator`、guard（守卫条件）的生成，以及遇到无法追踪的代码时怎样 graph break。

Inductor 只负责优化 FX Graph 并生成代码，它能不能正常工作还取决于周围的系统。本章后半部分讲这些系统与 Inductor 的接口：动态 shape（符号形状）怎样用 `SymInt` 和 `ShapeEnv` 表示，编译期间怎样靠 `FakeTensor` 推理 shape，guard 在运行时怎样检查，副作用怎样处理，`torch.compile()` 怎样只编译模型的一部分，分布式训练（FSDP、DTensor）在 Inductor 里是什么样子，以及 `torch.export`、AOTInductor、自定义后端和相关的调试设施与配置项。Inductor 自己在 FX 图上做的优化 pass 在[第 06 章](06-FX图级优化-pass-模式匹配与算子分解.md)讲，符号 shape 进入 Inductor 之后对索引表达式的影响在[第 05 章](05-中间表示-数据结构与设计思想.md)和[第 08 章](08-依赖分析.md)讲。

## 3.1 Dynamo 的工作流程

Dynamo 通过 PEP 523 的帧评估钩子拦截 Python 函数的执行，对字节码指令做符号执行，并把执行过程中出现的张量运算记录成 FX Graph。整个过程分五步：

1. 帧拦截。Dynamo 利用 PEP 523 定义的 C 扩展 API，把 Python 的帧评估过程替换成自定义的钩子。
2. 符号执行。Dynamo 对字节码做符号执行：每条指令并不真正执行，只是追踪它的语义。
3. 图构建。每个涉及张量的操作被记录为 FX Graph 中的一个节点。
4. 生成 guard。Dynamo 为编译过程中做出的假设生成运行时的检查条件。
5. graph break。遇到无法安全追踪的操作时，Dynamo 结束当前子图，回到 eager mode 执行这部分代码。

### 3.1.1 为什么分析字节码

Dynamo 不解析 Python 源代码，它分析的是 CPython 已经编译好的字节码。传统编译器的前端从源码出发，经过词法分析得到 token 流，再经过语法分析得到 AST。Dynamo 把这几步交给 CPython 的编译器，自己从字节码开始做符号执行：

```
传统编译器前端：  源代码 → 词法分析 → Token流 → 语法分析 → AST
Dynamo 前端：    Python 源代码 → CPython 编译器 → 字节码 → Dynamo 符号执行
```

选择字节码有三个理由。字节码比 AST 更完整，包含闭包、异常处理等运行时信息。字节码更精确，直接对应虚拟机的执行行为：AST 只能看到程序的静态结构，字节码能看到实际执行的路径。字节码也更稳定。此外，在字节码上做分析比 tracing 更通用，tracing 只能处理数据相关的控制流，字节码分析可以处理更复杂的情况；也比重新解析源码更高效，因为从源码到字节码的编译 Python 已经完成了。

Dynamo 的几项设计决策和理由如下表所示。

| 决策 | 选择 | 原因 |
|---|---|---|
| 分析层级 | 字节码 | 比 AST 更精确，比 tracing 更通用 |
| 图表示 | FX Graph | 轻量、Pythonic、可序列化 |
| 无法追踪的操作的处理 | graph break | 保持语义正确性 |
| guard 的实现 | C++ 的 `GuardManager` | 运行时检查的开销是纳秒级 |
| 变量的追踪 | `VariableTracker` | 支持多种 Python 对象类型 |

### 3.1.2 Dynamo 与 Inductor 的分工

传统编译器在编译阶段和运行阶段之间有清楚的界限。在 JIT 系统里这条界限变得模糊，因为编译器本身就是运行时的一部分。PyTorch 的编译栈按此分成两级：

- Dynamo 是运行时的符号执行器，是编译器和运行时的混合体，负责捕获 Python 程序。
- Inductor 是纯粹的编译器，负责优化 FX Graph 并生成代码。

这条分界线的含义是，Dynamo 负责"理解 Python"，Inductor 负责"优化计算"。

### 3.1.3 FX Graph 作为中间表示

FX Graph 是以有向无环图（DAG）形式组织的中间表示。编译器里的 IR 有三种常见形态（*Engineering a Compiler* 第 4 章），FX Graph 属于图 IR：

| IR 类型 | 代表 | 特点 |
|---|---|---|
| 线性 IR | 三地址码 | 扁平的指令序列，简单，但不方便优化 |
| 图 IR | Sea of Nodes、FX Graph | 节点之间有显式的数据流边，方便做数据流分析 |
| 混合 IR | LLVM IR | 基本块的序列，块内是指令，块之间是控制流图 |

FX Graph 有四个设计选择：

- 节点（`Node`）表示操作，包括函数调用、`placeholder`、输出等。
- 边是通过 `args` 和 `users` 隐式表示的数据流依赖。
- 图里没有显式的控制流图，FX Graph 假设控制流已经被 Dynamo 展平。
- 语义接近 SSA：每个 `Node` 的 `name` 是唯一的，相当于 SSA 里的虚拟寄存器。

*Engineering a Compiler* 第 2-3、4、6 章是这一部分内容对应的阅读材料。

## 3.2 FX Graph 的数据结构

### 3.2.1 类之间的关系

```mermaid
classDiagram
    class Node {
        -str name
        -str op
        -Target target
        -dict _input_nodes
        -dict users
        -dict meta
        +replace_all_uses_with(other)
        +replace_input_with(old, new)
        +all_input_nodes()
        +update_arg(idx, val)
        +prepend(other)
        +append(other)
    }

    class Graph {
        -Node _root
        -Namespace _used_names
        -CodeGen _codegen
        +create_node(op, target, args, kwargs)
        +erase_node(node)
        +placeholder(name)
        +call_function(target, args)
        +call_method(method_name, args)
        +call_module(module_name, args)
        +get_attr(name)
        +output(args)
        +eliminate_dead_code()
        +nodes: _node_list
    }

    class GraphModule {
        -Graph _graph
        +forward()
        +recompile()
        +code: str
    }

    class Interpreter {
        +run(args)
        +placeholder(target, args)
        +call_function(target, args, kwargs)
        +output(target, args)
    }

    class OutputGraph {
        -SubgraphTracer tracer
        -list guards
        +compile_subgraph()
        +create_proxy()
    }

    class SubgraphTracer {
        -Graph graph
        +create_proxy()
        +create_graph_input()
    }

    class InstructionTranslator {
        -list stack
        -dict symbolic_locals
        +LOAD_FAST()
        +BINARY_OP()
        +CALL()
        +RETURN_VALUE()
    }

    Graph "1" *-- "*" Node : contains
    GraphModule "1" *-- "1" Graph : wraps
    Interpreter --> Graph : interprets
    OutputGraph "1" *-- "1" SubgraphTracer : owns
    SubgraphTracer --|> fx.Tracer : extends
    InstructionTranslator --> OutputGraph : builds
```

`Graph` 包含多个 `Node`，`GraphModule` 包装一个 `Graph`，`Interpreter` 解释执行 `Graph`。`OutputGraph` 拥有一个 `SubgraphTracer`，`SubgraphTracer` 继承自 `fx.Tracer`，`InstructionTranslator` 在翻译指令的过程中构建 `OutputGraph` 里的图。[第 00 章](00-导览-一个例子走完编译全流程.md)例子里看到的 FX Graph 就是沿这条路径产生的。

### 3.2.2 fx.Node 与六种操作码

`Node`（`torch/fx/node.py` 第 238 行）的定义：

```python
class Node:
    name: str         # 唯一名称，如 "add_1", "mul_2"
    op: str           # 操作码: placeholder/get_attr/call_function/call_module/call_method/output
    target: Target    # 被调用的函数/方法/模块/属性
    args: tuple       # 位置参数
    kwargs: dict      # 关键字参数
    _input_nodes: dict  # 所有 Node 类型的输入（数据流依赖）
    users: dict         # 所有使用此 Node 的 Node（反向依赖）
    meta: dict          # 元数据（shape, dtype, stride 等）
```

用编译器的术语说，一个 `Node` 对应 SSA 里的一个定义（definition）：它定义一个值，这个值由 `name` 标识，被其他的 `Node` 使用。`_input_nodes` 给出节点的全部输入，`users` 给出所有使用这个节点的节点，两者构成 use-def 链。

`op` 有六种取值：

| op | 语义 | target | 类比 |
|---|---|---|---|
| `placeholder` | 函数输入 | 参数名 | 函数参数 |
| `get_attr` | 获取模块属性 | 属性路径 | 全局变量读取 |
| `call_function` | 调用自由函数 | 函数对象 | `f(x)` |
| `call_module` | 调用 `nn.Module` | 模块路径 | `model.layer(x)` |
| `call_method` | 调用方法 | 方法名字符串 | `tensor.view(shape)` |
| `output` | 函数输出 | 无 | `return` 语句 |

下面的例子用 `torch.fx.symbolic_trace` 自动追踪一个模块，打印图的结构和每个节点的详情：

```python
import torch
import torch.fx

class MyModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.param = torch.nn.Parameter(torch.randn(3, 4))
        self.linear = torch.nn.Linear(4, 5)

    def forward(self, x):
        return torch.relu(self.linear(x + self.param))

model = MyModule()
gm = torch.fx.symbolic_trace(model)

print("=== FX Graph 结构 ===")
print(gm.graph)
# =>
# graph():
#     %x : [num_users=1] = placeholder[target=x]
#     %param : [num_users=1] = get_attr[target=param]
#     %add : [num_users=1] = call_function[target=operator.add](args = (%x, %param), kwargs = {})
#     %linear : [num_users=1] = call_module[target=linear](args = (%add,), kwargs = {})
#     %relu : [num_users=1] = call_function[target=torch.relu](args = (%linear,), kwargs = {})
#     return relu

print("\n=== 节点详情 ===")
for node in gm.graph.nodes:
    print(f"Node: {node.name}, op={node.op}, target={node.target}")
    print(f"  inputs: {[n.name for n in node.all_input_nodes()]}")
    print(f"  users: {[u.name for u in node.users.keys()]}")
    if 'val' in node.meta:
        val = node.meta['val']
        print(f"  shape: {val.shape}, dtype: {val.dtype}")
```

输出的图里出现了六种操作码中的四种：`x` 是 `placeholder`，`param` 是 `get_attr`，加法和 relu 是 `call_function`，`linear` 是 `call_module`。每个节点名后面的 `num_users=1` 是使用它的节点个数，`args = (%x, %param)` 是它的输入节点，这两项分别对应 `users` 和 `_input_nodes`。节点详情的循环打印每个节点的名称、操作码、target、输入节点和使用它的节点；如果节点的 `meta` 里有 `val`，再打印 `val` 里的 shape 和 dtype。

### 3.2.3 fx.Graph 与 GraphModule

`Graph`（`torch/fx/graph.py` 第 1260 行）是 Dynamo 前端和 Inductor 后端之间传递的中间表示。它的设计理念是"最小化"：只记录操作序列和数据流，不记录控制流，因为控制流已经被展平了。

`Graph` 在实现上是一个 `Node` 的双向链表：每个 `Node` 通过 `prev` 和 `next` 指针连接，链表通过 `_root` 哨兵节点连接，`_insert` 指针标记当前的插入位置。在双向链表上插入和删除节点的复杂度都是 O(1)。建图时用到的方法有 `create_node(op, target, args, kwargs)`、`placeholder(name)`、`call_function(target, args)`、`call_method(method_name, args)`、`call_module(module_name, args)`、`get_attr(name)` 和 `output(args)`，删除节点用 `erase_node(node)`。

其中几个方法在编译过程中出现的顺序是：

1. `placeholder()` 在编译开始时创建输入节点。
2. `call_function()` 在 Dynamo 符号执行时为每个张量操作创建节点。
3. `output()` 在编译结束时创建输出节点。
4. `eliminate_dead_code()` 在优化阶段使用，删除无用的节点。

`GraphModule` 包装一个 `Graph`，提供 `forward()`、`recompile()` 和 `code`（字符串）。

## 3.3 VariableTracker：Python 值的符号表示

Dynamo 在符号执行时需要为每个 Python 值维护一个符号化的表示。`VariableTracker`（`torch/_dynamo/variables/base.py`）是这个类型系统的基类，`InstructionTranslator` 的虚拟栈 `stack` 和局部变量表 `symbolic_locals` 里存放的都是 `VariableTracker` 实例。

`VariableTracker` 是 Dynamo 对 Python 值的抽象表示。每个子类对应一类 Python 对象，并封装这一类对象在符号执行中的行为。Dynamo 用工厂方法 `VariableTracker.build(tx, value, source=...)` 按 Python 值的类型把它分派到合适的子类：带 `source` 参数的值由 `VariableBuilder` 处理，这一步需要生成 guard；不带 `source` 的临时值由 `SourcelessBuilder` 处理。

有了统一的类型抽象，指令处理的代码不必关心具体的 Python 类型，它对所有值都调用同样的几个多态方法：`call_function()`、`call_method()`、`var_getattr()` 等。基类 `VariableTracker` 的字段有 `source`（一个 `Source`）、`guards`（列表）和 `mutation_type`（`MutationType`），方法有 `call_function(tx, args)`、`call_method(tx, method, args)`、`var_getattr(tx, name)`、`as_proxy()` 和 `reconstruct(codegen)`。六个子类的职责如下表。

| 子类 | 字段 | 职责 |
|---|---|---|
| `TensorVariable` | `proxy`（`fx.Proxy`），以及 dtype、device、shape | 追踪张量操作并生成 FX proxy |
| `ConstantVariable` | `value`（int、float、str 等） | 表示不可变的 Python 常量 |
| `ListVariable` | `items`（`VariableTracker` 组成的列表） | 追踪容器类型的元素级变化 |
| `DictVariable` | `items`（dict） | 追踪容器类型的元素级变化 |
| `UserFunctionVariable` | `fn`（`Callable`） | 处理用户定义函数的内联或 graph break 决策 |
| `NNModuleVariable` | `module`（`nn.Module`） | 表示 `nn.Module` 实例的属性访问和方法调用 |

## 3.4 Source 与 guard 的生成

每个 `VariableTracker` 实例都可以带一个 `source` 属性。`Source` 定义在 `torch/_dynamo/source.py`，它记录这个值在原始 Python 代码中的出处。

| Source 类型 | 表示的出处 | 例子 |
|---|---|---|
| `LocalSource` | 局部变量 | |
| `GlobalSource` | 全局变量 | |
| `AttrSource` | 对象的属性访问 | `self.weight` |
| `GetItemSource` | 下标访问 | `x[0]` |

Source 可以链式组合，例如 `AttrSource(LocalSource('self'), 'weight')` 表示 `self.weight`。

Source 对象是 guard 生成的基础，因为 Dynamo 通过 Source 知道在运行时应该检查什么。guard 的生成过程本质上就是 `source.make_guard(GuardBuilder.TYPE_MATCH)` 这样的调用链，它把值的来源信息转化为运行时的检查条件。

生成的 guard 在运行时由 C++ 实现的 `GuardManager` 检查。`GuardManager` 分三层：`RootGuardManager` 是根管理器，包含多个 `GuardAccessor`；`GuardAccessor` 按值的 source 组织；`LeafGuard` 是具体的检查，例如 `TYPE_MATCH`、`TENSOR_MATCH`。`GuardManager` 用哈希表做快速查找，查找的均摊复杂度是 O(1)。这样的层次结构使 guard 检查的开销保持在纳秒级，对运行时的性能几乎没有影响。guard 在运行时的执行过程在 3.12 节展开。

## 3.5 InstructionTranslator：逐条翻译字节码

`InstructionTranslator`（`torch/_dynamo/symbolic_convert.py` 第 4750 行）是 Dynamo 的核心引擎。它维护一个虚拟栈 `stack` 和一个局部变量表 `symbolic_locals`，逐条处理字节码指令：

```python
class InstructionTranslator(InstructionTranslatorBase):
    stack: list[VariableTracker]           # 虚拟执行栈
    symbolic_locals: dict[str, VariableTracker]  # 局部变量

    def LOAD_FAST(self, inst):     # 将局部变量压栈
    def STORE_FAST(self, inst):    # 将栈顶存入局部变量
    def BINARY_OP(self, inst):     # 二元操作（加减乘除等）
    def CALL(self, inst):          # 函数调用
    def RETURN_VALUE(self, inst):  # 函数返回
```

指令的分派依靠 `BytecodeDispatchTableMeta`（第 1023 行）。这是一个元类，它为每条 Python 字节码的操作码自动生成一张查找表，使指令分派的性能接近 C 语言里的 switch-case。

`InstructionTranslator` 构建的图由 `OutputGraph`（`torch/_dynamo/output_graph.py` 第 586 行）管理，`OutputGraph` 管理整个图构建过程。它拥有一个 `SubgraphTracer` 实例，后者是实际构建 FX Graph 的对象。它管理 guard 的集合，通过 `compile_subgraph()` 处理 graph break，并在编译完成后调用后端编译器。

`SubgraphTracer` 继承自 `fx.Tracer`，它持有一个 `fx.Graph`，提供 `create_proxy()` 和 `create_graph_input()` 两个方法。

一次编译中这些组件的交互过程如下。

```mermaid
sequenceDiagram
    participant Python as Python VM
    participant Hook as Dynamo Hook
    participant Translator as InstructionTranslator
    participant Output as OutputGraph
    participant Tracer as SubgraphTracer
    participant FX as fx.Graph

    Python->>Hook: 执行函数帧
    Hook->>Translator: 创建指令翻译器
    Translator->>Translator: 初始化 stack + symbolic_locals

    loop 每条字节码指令
        Translator->>Translator: 查找分派表
        alt Tensor 操作
            Translator->>Output: 创建代理
            Output->>Tracer: create_proxy()
            Tracer->>FX: create_node(call_function, ...)
        else 不支持的操作
            Translator->>Output: graph break
            Output->>Output: compile_subgraph()
        end
    end

    Translator->>Output: RETURN_VALUE
    Output->>Output: compile_subgraph()
    Output->>Output: 生成 Guards
    Output-->>Hook: GraphModule
```

Python 虚拟机执行到被编译的函数帧时，控制权进入 Dynamo 的钩子，钩子创建指令翻译器，翻译器初始化自己的 `stack` 和 `symbolic_locals`。此后每条字节码指令都先查分派表。如果这条指令是张量操作，翻译器向 `OutputGraph` 申请创建一个代理（proxy），`OutputGraph` 把请求转给 `SubgraphTracer.create_proxy()`，最后由 `fx.Graph` 的 `create_node()` 创建一个 `call_function` 节点。如果这条指令不受支持，翻译器触发 graph break，`OutputGraph` 调用 `compile_subgraph()` 把已经建好的子图提交编译。翻译器遇到 `RETURN_VALUE` 时通知 `OutputGraph`，后者再调用一次 `compile_subgraph()`，生成 guard，然后把 `GraphModule` 交还给钩子。

## 3.6 graph break

Dynamo 的核心设计原则是 "don't break the user's code"，即不破坏用户的代码。有些 Python 特性无法在编译时处理，例如动态控制流和外部副作用。遇到这类代码时，Dynamo 不报错，而是 graph break：把图分成若干可编译的子图，子图之间的代码回退到 eager mode 执行。

```
┌─────────────────┐  graph break  ┌──────────────────┐  graph break  ┌─────────────────┐
│  Subgraph 1     │ ──────────→  │  Eager Mode      │ ──────────→  │  Subgraph 2     │
│  (编译执行)      │              │  (解释执行)       │              │  (编译执行)      │
│  torch ops      │              │  data-dependent   │              │  torch ops      │
│                 │              │  control flow     │              │                 │
└─────────────────┘              └──────────────────┘              └─────────────────┘
```

TensorFlow 1.x 的做法是，程序要么全部处于图模式，要么完全不编译。有了 graph break，含有不可编译代码的函数也能部分编译。

触发 graph break 的场景包括但不限于：

- 调用不受支持的 Python 原生操作，例如某些情况下的 `id()`、`isinstance()`；
- 数据依赖的控制流，例如 `if tensor_value > 0`；
- 访问不受支持的第三方库函数；
- 某些特殊的 Python 语言特性，例如 `locals()`、`globals()`。

graph break 的具体实现涉及 `InstructionTranslator` 中的 `unimplemented()` 调用。Dynamo 遇到无法安全追踪的操作时调用 `compile_subgraph()`，把当前已经构建的 FX 子图提交给后端编译器，然后生成一个 resume 函数。resume 函数的作用是，在 eager mode 下执行完不支持的操作之后，恢复编译追踪。graph break 处需要保存哪些变量由活跃变量分析决定：`livevars_analysis()`（`torch/_dynamo/bytecode_analysis.py` 第 162 行）计算每条字节码指令处的活跃变量集合。

一次 graph break 之后，Dynamo 做三件事：

1. 编译已经捕获的部分图（partial graph）。
2. 生成 resume 函数，由它处理 graph break 之后的代码。
3. 在运行时依次执行编译后的图、eager 代码、下一个编译后的图。

graph break 之后的代码如果还有可编译的部分，Dynamo 通过 resume 函数继续追踪，直到函数返回：

```mermaid
flowchart LR
    A["Python Frame"] --> B{"Dynamo 追踪"}
    B --> C["可编译代码"]
    B --> D["不可编译代码<br/>(graph break)"]
    C --> E["FX Graph 1<br/>(编译执行)"]
    D --> F["Eager 执行"]
    E --> G["Resume<br/>(继续追踪)"]
    F --> G
    G --> H{"更多代码?"}
    H -->|是| B
    H -->|否| I["返回结果"]
```

graph break 由 `torch/_dynamo/output_graph.py` 中的 `OutputGraph` 类处理。每次编译的起因记录在 `GraphCompileReason` 里，它保存的是为何触发编译，也就是 graph break 的原因：

```python
# torch/_dynamo/output_graph.py
@dataclass
class GraphCompileReason:
    """存储为何触发编译——即 graph break 的原因。"""
    reason: str
    user_stack: list[traceback.FrameSummary]
    graph_break: bool = True
```

下面的例子演示 graph break。模型 forward 中间的 `if y.sum() > 0` 依赖张量的值，Dynamo 在这里 graph break，把代码分成两个子图：

```python
import torch

class ModelWithBreak(torch.nn.Module):
    def forward(self, x):
        # 第一段：可编译的 Tensor 操作
        y = x * 2 + 1

        # Graph break: data-dependent control flow
        if y.sum() > 0:
            z = y + 10
        else:
            z = y - 10

        # 第二段：可编译的 Tensor 操作
        return z.relu()

model = ModelWithBreak()
compiled = torch.compile(model)

x = torch.randn(10)
result = compiled(x)
# => Dynamo 会产生 graph break，将代码分为两个子图
# 可以通过 TORCH_LOGS=graph_breaks 查看具体原因
```

## 3.7 观察 Dynamo 编译行为的工具

`torch._dynamo.explain()` 分析一次调用的编译行为。`explanation.graph_break_count` 是 graph break 的次数，`explanation.graph_break_reasons` 给出每个 graph break 的原因：

```python
import torch._dynamo as dynamo

# 分析编译行为
explanation = dynamo.explain(model, *inputs)
print(f"Graph breaks: {explanation.graph_break_count}")
for gb in explanation.graph_break_reasons:
    print(f"  Reason: {gb}")
```

`torch._logging.set_logs(dynamo=True)` 打开 Dynamo 的日志，可以看到 Dynamo 的编译决策。设置环境变量 `TORCH_LOGS=graph_breaks` 可以显示所有 graph break 的位置。`@torch._dynamo.disable` 装饰的函数不参与编译：

```python
# 查看 Dynamo 的编译决策
import torch._logging
torch._logging.set_logs(dynamo=True)

# 使用 explain 分析
import torch._dynamo
torch._dynamo.explain(model, *inputs)

# 禁用特定函数的编译
@torch._dynamo.disable
def my_debug_function(x):
    return x + 1  # 这个函数不会被编译
```

## 3.8 eager-first 对编译器的要求

PyTorch 的 eager execution 模型（define-by-run）是它成功的原因：每一行代码立即执行，用户可以使用 Python 原生调试器和标准的控制流语法，出错时的堆栈直接指向用户代码。这个事实决定了编译器的设计，编译器不能破坏 eager mode 的体验。

Inductor 因此不是一个独立的编译器。它与 PyTorch 的 eager mode、autograd、分布式训练和部署基础设施紧密耦合，设计目标不是构建最优的编译器，而是构建一个适合 PyTorch 生态的编译器。它与周围系统之间靠四个协同设计的接口衔接：

| 接口 | 作用 |
|---|---|
| FX Graph | 各个编译器之间通用的表示（lingua franca） |
| `SymInt` | 动态 shape 的符号表示 |
| `DTensor` | 分布式计算的抽象 |
| guard 系统 | 连接编译器与运行时 |

eager-first 还意味着编译器是 opt-in 的：用户可以继续使用 eager mode，编译器只在用户选择使用时才介入，并且必须保持与 eager mode 完全一致的语义。PyTorch 2.0 论文（MLSys 2023）对 `torch.compile()` 的描述是："PyTorch 2.0 natively supports compilation via a simple API `torch.compile()` that makes PyTorch programs faster with minimal user effort."

### 3.8.1 稳定性与动态性的矛盾

编译器希望输入稳定：静态的 shape、可预测的控制流、固定的数据类型，这些条件让它能做激进的优化。PyTorch 的用户需要动态性：变化的 batch size、可变长度的序列、动态的条件分支，这是 PyTorch 相对 TensorFlow 早期版本的优势。两方面的要求可以写成：

```
编译器想要:   ∀x: shape(x) = fixed → 激进优化
PyTorch 需要: ∀x: shape(x) ∈ Dynamic → 安全优化
```

PyTorch 2.0 用三个机制化解这一矛盾。

第一个机制是 guard 系统。编译器做出乐观的假设，用 guard 保护这个假设：

```
编译假设 shape = [32, 512]
Guard: assert x.shape == [32, 512]  // O(1) 检查
如果失败 → 回退到 eager 或重编译
```

第二个机制是 graph break。遇到无法编译的代码时，编译器回退到 eager mode：

```python
@torch.compile
def f(x):
    y = x + 1       # 可编译 → FX Graph 1
    if x.sum() > 0:  # 数据依赖分支 → graph break
        z = y * 2   # 可编译 → FX Graph 2
    else:
        z = y * 3   # 可编译 → FX Graph 3
    return z
```

第三个机制是符号 shape（`SymInt`）。编译器用符号表示动态的维度：

```
不再假设 shape = [32, 512]
而是: shape = [s0, s1]，其中 s0 和 s1 是符号整数
编译器为抽象的 s0, s1 生成代码，运行时 s0=32, s1=512 代入
```

### 3.8.2 与 TensorFlow/XLA 的对比

| 设计维度 | PyTorch/Inductor | TensorFlow/XLA |
|---|---|---|
| 默认模式 | Eager execution | Graph mode |
| 编译策略 | 能编译的部分就编译（Compile-when-possible） | 全部编译（Compile-everything） |
| 动态 shape | `SymInt` 加 guard | 以静态 shape 为主 |
| 回退机制 | graph break 回到 eager | 整张图重新编译 |
| 用户体验 | Opt-in（`torch.compile()`） | 默认启用（`tf.function`） |
| 调试体验 | 用 Python 原生的调试工具 | 需要专门的工具 |

这张表背后的原则是，编译器为用户服务，而不是让用户为编译器服务。

### 3.8.3 torch.compile() 怎样保持 eager 体验

`torch.compile()` 的设计目标是让用户觉得只是加了一个装饰器，代码变快了。为此有三项保证。

第一项是透明回退。编译失败时自动回退到 eager mode，不抛出异常，除非调用时设置了 `fullgraph=True`：

```python
@torch.compile
def f(x):
    # 即使这里有不支持的操作
    # 也不会崩溃——Dynamo 会 graph break
    y = x + 1
    z = some_unsupported_op(y)  # graph break → eager
    return z * 2
```

第二项是语义等价。编译后的代码必须产生与 eager mode 完全相同的结果。Inductor 用 `verify_correctness` 机制验证这一点，代码在 `torch/_dynamo/output_graph.py` 的 `WrapperBackend` 里：

```python
# torch/_dynamo/output_graph.py, WrapperBackend
if config.verify_correctness:
    correct = self.gm.forward(*clone_inputs(example_inputs))
    result = self.candidate(*clone_inputs(example_inputs))
    if same(correct, result):
        return self.candidate
    raise RuntimeError(f"incorrect results of backend {self}")
```

第三项是增量式采用。用户可以逐步编译模型的不同部分：

```python
# 只编译模型的一部分
model.transformer = torch.compile(model.transformer)
# 或者只编译特定方法
model.forward = torch.compile(model.forward)
```

### 3.8.4 define-by-run 带来的三条约束

define-by-run 意味着编译器在执行之前看不到完整的程序。这带来三个后果：

1. 单次追踪。Dynamo 通过一次 forward pass 捕获计算图，看不到所有可能的执行路径。
2. 数据依赖的分支。`if tensor.sum() > threshold` 这样的分支在追踪时只能走一条路径。
3. 副作用。Python 的原地修改（in-place mutation）需要通过 `SideEffects` 系统追踪。

`SideEffects` 系统的类从 `torch/_dynamo/side_effects` 模块导入，`torch/_dynamo/output_graph.py` 用到其中三个：

```python
# torch/_dynamo/output_graph.py
from .side_effects import (
    AttributeMutationExisting,
    SideEffects,
    ValueMutationExisting
)
```

## 3.9 JIT 编译与 AOT 编译

编译器可以在不同的时机把程序转换成目标代码（*Engineering a Compiler* 5.1-5.2 节，Code-Generation Issues）。AOT 编译在程序执行之前完成全部编译，它拥有完整的程序视图，但无法利用运行时的信息。JIT 编译在运行时根据实际的输入动态编译，可以观察真实的数据并做出更精确的优化决策，代价是编译延迟。PyTorch 里两种方式并存：

| 维度 | JIT（`torch.compile()`） | AOT（`torch.export()` 加 AOTInductor） |
|---|---|---|
| 编译时机 | 运行时 | 部署前 |
| 输入信息 | 可以观测真实数据 | 依赖类型和 shape 的约束 |
| 优化精度 | 高，有真实的 hint | 中，依赖符号推理 |
| 编译延迟 | 影响首次执行 | 不影响运行时 |
| 适用场景 | 训练、研究 | 推理、边缘部署 |

```python
# JIT 编译：在运行时编译，可以观察真实输入
@torch.compile
def train_step(model, x, y):
    return model(x).loss(y)

# AOT 编译：在部署前编译，使用符号 shape
exported = torch.export.export(model, (dummy_x,))
so_path = torch._inductor.aot_compile(exported.module(), (dummy_x,))
```

`torch.compile()`（JIT）和 `torch.export()` 加 AOTInductor（AOT）并不互斥，它们是编译时机这一区间上的两个端点。PyTorch 后续的编译器会在这两个端点之间提供更灵活的选择。

## 3.10 多级 IR 与渐进式 lowering

现代编译器通常采用多级 IR，从高层的 IR 逐步 lowering 到低层的 IR（*Engineering a Compiler* 第 4 章，Intermediate Representations）。PyTorch 的编译栈就是这种结构：

```
Python 代码
    ↓ (Dynamo: 字节码符号执行)
FX Graph (Python-level IR, 基于 torch.fx.Node)
    ↓ (AOT Autograd: 自动微分变换)
Joint FX Graph (前向+反向联合图)
    ↓ (Inductor: 后端编译器)
Inductor IR (Scheduler-level IR, 基于 ir.Buffer / ir.ComputedBuf)
    ↓ (Codegen)
Triton kernel / C++ kernel
```

前向和反向的联合图在进入 Inductor 之前还要分割成两张图，分别编译，所以完整的 lowering 路径是：Python 代码，Dynamo 追踪，FX Graph，AOT Autograd 变换，联合 FX Graph，分割前向和反向，Inductor IR，最后是 Triton 或 C++ kernel。

每一级 lowering 执行与它的 IR 层级相匹配的优化：

| IR 层级 | 在这一层做的优化 |
|---|---|
| FX Graph | 算子分解（decomposition）、模式匹配 |
| Joint Graph | 前向与反向的联合优化、rematerialization |
| Inductor IR | 融合、内存规划、kernel 选择 |

LLVM 的 SelectionDAG、MachineInstr、MC 这几级 lowering 也是同样的逐级结构。FX Graph 层的优化 pass 在[第 06 章](06-FX图级优化-pass-模式匹配与算子分解.md)，Inductor IR 层的融合、内存规划和 kernel 选择分别在[第 09 章](09-融合策略与调度.md)、[第 12 章](12-内存管理.md)和[第 14 章](14-Kernel代码生成.md)。

## 3.11 动态 shape：SymInt、ShapeEnv 与 FakeTensor

处理动态 shape 的基础设施由三部分组成：`SymInt` 在 IR 中表示符号整数，`ShapeEnv` 维护符号约束，`FakeTensor` 在编译时传播 shape 信息。三者一起工作，编译器才能处理运行时才能确定的维度。

### 3.11.1 动态 shape 的来源

现实中有大量模型存在动态 shape：NLP 模型的序列长度随输入文本变化；推荐系统的 batch size 可能随时间变化；目标检测的候选区域（proposal）数量不固定；强化学习的环境状态维度可能变化。如果编译器要求所有 shape 在编译时确定，它就无法用于这些场景。

### 3.11.2 SymInt 与 SymNode

`SymInt`（`torch.SymInt`）是用户可见的符号整数类型，它在 FX Graph IR 中表示一个"可能是符号的整数"。Dynamo 追踪到一个动态维度时，创建的是一个 `SymInt`，而不是具体的 `int`：静态 shape 下 `x.shape` 是 `[32, 512]`，动态 shape 下是 `[s0, 512]`，其中 `s0` 是一个 `SymInt`。

`SymInt` 的内部通过 `SymNode` 关联到 `ShapeEnv`：

```
SymInt (用户接口)
    ↓ node
SymNode (内部节点)
    ↓ expr, shape_env, _hint
ShapeEnv + SymPy Expr (符号推理)
```

简化的内部结构如下。`expr` 是符号表达式，`shape_env` 是这个符号所属的 shape 环境，`_hint` 是上一次运行时的具体值：

```python
# SymInt 的内部结构 (简化)
class SymInt:
    node: SymNode
    
class SymNode:
    expr: sympy.Expr       # 符号表达式，如 sympy.Symbol('s0')
    shape_env: ShapeEnv    # 所属的 shape 环境
    _hint: int | None      # 上次运行的具体值（用于 PGO）
```

`SymIntEqByExpr`（`torch/fx/experimental/symbolic_shapes.py`）是 `SymInt` 的包装器，它基于底层的 sympy 表达式做哈希和相等性比较。`_extract` 取出 `SymInt` 的 `node.expr`，整数则转成 `sympy.Integer`：

```python
# torch/fx/experimental/symbolic_shapes.py
class SymIntEqByExpr:
    """
    SymInt 的包装器，基于底层 sympy 表达式
    进行哈希和相等性比较。
    """
    @staticmethod
    def _extract(val: torch.SymInt | int) -> sympy.Expr:
        if isinstance(val, torch.SymInt):
            return val.node.expr
        else:
            return sympy.Integer(val)
    
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SymIntEqByExpr):
            raise AssertionError(...)
        return self.val == other.val
    
    def __hash__(self) -> int:
        return hash(self.val)
```

### 3.11.3 ShapeEnv 与符号约束求解

`ShapeEnv` 定义在 `torch/fx/experimental/symbolic_shapes.py`，是整个动态 shape 系统的核心，它维护符号变量（SymPy symbol）与具体值之间的映射关系。它的字段和方法如下：

| 成员 | 含义 |
|---|---|
| `symbols` | 符号变量的列表 |
| `var_to_val` | 符号到整数值的映射 |
| `var_to_range` | 符号到取值范围（`ValueRanges`）的映射 |
| `guards` | `ShapeGuard` 的列表 |
| `deferred_runtime_asserts` | 延迟到运行时的断言 |
| `events` | `ShapeEnvEvent` 的列表 |
| `create_symint(node, hint, source)` | 创建一个 `SymInt` |
| `evaluate_expr(expr, hint)` | 求值一个表达式，返回布尔值 |
| `produce_guards()` | 生成 guard 列表 |
| `bind_symbols(vals)` | 把具体值绑定到符号上 |

`ShapeEnv` 的行为由 `ShapeEnvSettings` 配置，它包含 `allow_scalar_outputs`、`allow_dynamic_output_shape_ops`、`assume_static_by_default`、`specialize_zero_one`、`duck_shape` 五个布尔字段。`ShapeEnv` 的关键构造参数（`_init` 方法）如下：

```python
# torch/fx/experimental/symbolic_shapes.py, ShapeEnv._init()
class ShapeEnv:
    def _init(
        self,
        *,
        allow_scalar_outputs: bool = True,
        allow_dynamic_output_shape_ops: bool = True,
        assume_static_by_default: bool = False,
        specialize_zero_one: bool = True,        # 是否特化 0/1
        duck_shape: bool | None = None,           # 相同 size 视为相等
        prefer_deferred_runtime_asserts_over_guards: bool = False,
        ...
    ): ...
```

这些参数控制符号化的激进程度：

| 参数 | 含义 |
|---|---|
| `specialize_zero_one=True` | 大小为 0 或 1 的维度不符号化，直接特化 |
| `duck_shape=True` | 如果两个输入维度碰巧相等，假设它们符号化后也相等 |
| `assume_static_by_default=False` | 不默认假设 shape 是静态的 |

`ShapeEnv` 本质上是一个符号约束求解器。它把运行时的具体值（如 shape=32）抽象成符号变量（如 `s0`），并维护一组约束（如 `s0 > 0`、`s1 == 2 * s0`）。编译器需要一个具体值来做决策时，通过 hint 机制还原这个值；需要验证假设是否仍然成立时，通过 guard 系统检查。

关键函数 `guarding_hint_or_throw`（`symbolic_shapes.py`）展示了 hint 机制。`SymNode` 上已经缓存的 `_hint` 被直接返回；没有缓存时，向 `ShapeEnv` 请求这个符号表达式的 hint，并缓存在 `SymNode` 上：

```python
# torch/fx/experimental/symbolic_shapes.py
def guarding_hint_or_throw(
    a: torch.SymInt | torch.SymBool | int | bool | SymNode,
) -> int | bool:
    """
    返回符号值的具体 hint，用于 guard 决策。
    """
    if isinstance(a, SymNode):
        if a._hint is not None:
            return a._hint
        hint = a.shape_env.guarding_hint_or_throw(a.expr)
        a._hint = hint
        return hint
    ...
```

`_hint` 是上一次运行时的具体值，编译器利用它做出优化决策，这正是 PGO 的做法。

约束求解基于 SymPy，这是一个 Python 的符号计算库。核心算法有三个：

1. 等式约束传播。由 `s0 == s1` 合并等价类。
2. 不等式推理。由 `s0 > 0`、`s0 <= 1024` 建立取值范围（value range）。
3. 表达式化简。在 `s0 > 0` 的前提下把 `2 * s0 // 2` 化简为 `s0`。

这些约束保存在 `ShapeEnv` 的多个内部数据结构里，通过 `try_solve()` 函数求解。

`ShapeEnv` 是符号执行和抽象解释这两种理论的工程实现（*Engineering a Compiler* 9.4 节，Interprocedural Analysis）。符号执行把程序中的具体值替换成符号变量，沿程序路径推理出符号约束。抽象解释在抽象域上近似程序的语义，用于静态分析。三者的对应关系是：`SymInt` 是符号整数，对应符号变量；`ShapeEnv` 维护符号约束（如 `s0 > 0`、`s1 == 2 * s0`），对应抽象解释中的约束求解；guard 的生成对应路径条件（path condition）的提取。

### 3.11.4 FakeTensor 与 meta 工具函数

`FakeTensor`（`torch/_subclasses/fake_tensor.py`）是不分配实际内存的张量，它只存储 shape、dtype、stride 等元数据。编译期间它有三个用途：

1. shape 推理。`FakeTensor` 运行算子但不分配内存，只传播 shape。
2. 类型检查。`FakeTensor` 确认算子的签名与输入类型兼容。
3. 记录 guard。`FakeTensor` 记下所有需要 guard 的 shape 条件。

`torch/_subclasses/meta_utils.py` 提供了相关的辅助函数。例如 `safe_is_leaf` 读取张量的 `is_leaf`，在 inference mode 下这个读取可能触发 `RuntimeError`，遇到这种情况它返回 `False`：

```python
# torch/_subclasses/meta_utils.py
def safe_is_leaf(t: MetaTensorDesc | torch.Tensor) -> bool:
    try:
        return t.is_leaf
    except RuntimeError:
        # inference mode 可能触发异常
        return False
```

### 3.11.5 shape 信息在编译流程中的传递

shape 信息在整条编译流程中的传递过程如下：

1. 用户的输入张量 shape 是 `[32, 512]`。
2. Dynamo 创建 `SymInt`：`s0=32`，`s1=512`。
3. `FakeTensor` 传播 shape：运行算子，推导输出的 shape。
4. `ShapeEnv` 记录约束，例如 `s0 > 0`、`s1 == 512`。
5. FX Graph 的节点通过 `meta['val']` 携带 shape 信息。
6. Inductor 基于符号 shape 生成 kernel。
7. 运行时把具体值代入执行。

在 Inductor 的 `compile_fx.py` 中，shape 信息通过 `GraphArg` 和 `TrackedFake` 传递。这两个类和 `BackwardStateGraphArg`、`wrap_fx_proxy` 一起出现在 `torch/_dynamo/output_graph.py` 的导入里：

```python
# torch/_dynamo/output_graph.py (imports)
from .variables.builder import (
    BackwardStateGraphArg,
    GraphArg,
    TrackedFake,
    wrap_fx_proxy,
)
```

### 3.11.6 backed 与 unbacked SymInt

`SymInt` 有两种形态：

| 形态 | 编译时是否知道具体值 | 例子 |
|---|---|---|
| backed `SymInt` | 有 hint，也就是上一次运行的具体值 | `s0`，hint 是 32 |
| unbacked `SymInt` | 完全没有具体值 | 数据依赖的 `nonzero` 的输出大小 |

`GuardOnDataDependentSymNode` 异常处理的是后一种情况：

```python
# torch/fx/experimental/symbolic_shapes.py
class GuardOnDataDependentSymNode(RuntimeError):
    cond: sympy.Basic
    
    def __init__(self, cond: sympy.Basic, *args: Any) -> None:
        super().__init__(*args)
        self.cond = cond
```

编译器如果试图在 unbacked `SymInt` 上生成 guard，就会抛出这个异常。原因是 guard 检查在程序执行之前运行，这时 unbacked `SymInt` 的值还不存在。`free_unbacked_symbols` 函数用来检测这类符号，它和 `SymExprPrinter` 一起从 `torch.fx.experimental.symbolic_shapes` 导入到 `compile_fx.py`：

```python
# torch/fx/experimental/symbolic_shapes.py (imported in compile_fx.py)
from torch.fx.experimental.symbolic_shapes import (
    free_unbacked_symbols, SymExprPrinter
)
```

### 3.11.7 动态 shape 的性能影响与 PyTorch 的策略

动态 shape 对性能的影响有两面。

好处有两点。符号 shape 相同的不同具体值共享同一份编译结果，从而避免了重编译；NLP、推荐系统等需要动态 shape 的应用也可以编译。

代价有三点。编译器无法利用具体的 shape 做特化优化，优化空间缩小。Triton autotune 需要具体的 shape 才能选出最优的配置，kernel 的选择变得困难。编译器无法精确规划内存池的大小，内存规划趋于保守。

PyTorch 的策略是"默认特化，允许动态化"：第一次编译时特化为具体的 shape；如果检测到 shape 发生变化，自动切换到动态 shape 模式。

符号 shape 进入 Inductor 之后对索引表达式的影响见[第 05 章](05-中间表示-数据结构与设计思想.md)和[第 08 章](08-依赖分析.md)，动态 shape 下的内存规划见[第 12 章](12-内存管理.md)。

## 3.12 guard 的执行：从 Python 定义到 C++ 检查

### 3.12.1 推测性优化与去优化

推测性优化（speculative optimization，也叫投机编译）是编译器基于一个可能为真的假设所做的优化。如果这个假设在运行时不成立，编译器必须去优化（deoptimization），也就是回退到未经优化的执行路径（*Engineering a Compiler* 10.3 节，Profile-Guided Optimization）。在 PyTorch 里，这个机制由 guard 系统实现：

```
编译时假设: "输入张量的 shape 是 [batch, 512]"
Guard: check_tensor_shape(x, [batch, 512])
如果 Guard 通过 → 执行优化后的代码
如果 Guard 失败 → 触发重编译 (recompilation)
```

### 3.12.2 两级架构

guard 系统面临的设计问题是，guard 检查必须在每个帧的入口执行，因此必须非常快。Dynamo 为此采用两级架构：guard 在 Python 级定义，在 C++ 级执行。

| 层级 | 位置 | 时机 |
|---|---|---|
| Python 级 guard 定义 | `torch/_dynamo/guards.py` | 编译时创建 |
| C++ 级 guard 执行 | `torch/_C/_dynamo/guards` | 运行时检查 |

```mermaid
sequenceDiagram
    participant User as 用户代码
    participant CExt as C++ Frame Hook
    participant Cache as CacheEntry
    participant GuardMgr as RootGuardManager
    participant Compiled as 编译后代码

    User->>CExt: 调用函数
    CExt->>Cache: 查找缓存条目
    Cache->>GuardMgr: 检查 guard 树
    alt Guard 通过
        GuardMgr-->>CExt: True
        CExt->>Compiled: 执行编译后代码
    else Guard 失败
        GuardMgr-->>CExt: False
        CExt->>User: 触发重编译
    end
```

用户代码调用函数时，C++ 的帧钩子查找这个帧的缓存条目（`CacheEntry`），由 `RootGuardManager` 检查 guard 树。guard 通过时执行编译后的代码；guard 失败时触发重编译。

### 3.12.3 GuardManagerWrapper 与 guard 树

`GuardManagerWrapper`（`guards.py`）是 Python 侧的 guard 管理器：

```python
# torch/_dynamo/guards.py
class GuardManagerWrapper:
    def __init__(self, root: RootGuardManager | None = None) -> None:
        self.root = root or RootGuardManager()
        self.diff_guard_root: RootGuardManager | None = None
        self.closure_vars: dict[str, Any] | None = None
        self.args: list[str] | None = None
        self.code_parts: list[str] = []
        self.global_scope: dict[str, Any] | None = None
        self.guard_fail_fn: Callable[[GuardFail], None] | None = None
```

C++ 端的 `RootGuardManager` 是一棵树，树上的每个节点是一个 `GuardManager`，它包含两部分：

- `LeafGuard` 列表，例如 `TYPE_MATCH`、`ID_MATCH`、`EQUALS_MATCH`、`TENSOR_MATCH`；
- `GuardAccessor` 子节点，例如 `FrameLocalsGuardAccessor`、`GetAttrGuardAccessor`、`DictGetItemGuardAccessor`。

每个节点检查特定的属性，并且 fail-fast 地短路求值，一个检查失败就立即返回，不再检查后面的条件。

### 3.12.4 guard 的类型与开销

| Guard 类型 | 检查内容 | 开销 |
|---|---|---|
| `TYPE_MATCH` | `Py_TYPE(obj) == expected_type` | O(1)，指针比较 |
| `ID_MATCH` | `obj is expected_obj` | O(1)，指针比较 |
| `EQUALS_MATCH` | `obj == expected_value` | 可能是 O(n) |
| `TENSOR_MATCH` | dtype、device、shape、strides | O(1) 到 O(rank) |
| `DICT_VERSION` | 字典的版本号 | O(1) |

### 3.12.5 guard 的状态与自适应的 PGO

`OutputGraphGuardsState`（`torch/_dynamo/output_graph.py`）维护 guard 的完整状态：

```python
# torch/_dynamo/output_graph.py
@dataclass
class OutputGraphGuardsState:
    local_scope: Scope
    global_scope: Scope
    torch_function_mode_stack: list[...]
    guard_on_key_order: set[Source]
    input_source_to_sizes_strides: dict[Source, dict[str, Any]]
    global_state_guard: torch._C._dynamo.guards.GlobalStateGuard
    _guards: torch._guards.GuardsSet
    export: bool = False
    skip_guards_check: bool = False
```

PGO（Profile-Guided Optimization）的思想是利用上一次运行收集的 profiling 信息来指导下一次编译（*Engineering a Compiler* 10.3 节）。显式的做法是分成两个阶段，先 profile 再编译。PyTorch 没有这样安排，而是通过 guard 系统隐式地实现：

1. 第一次执行时，Dynamo 追踪代码，记录所有的 guard 条件。
2. 后续执行时，快速检查 guard，命中缓存就直接执行编译后的代码。
3. guard 失败说明运行时的特征发生了变化，于是触发重编译。

这种"guard + 缓存 + 重编译"的模式是一种自适应的 PGO：编译器随着程序的运行不断学习和适应。`SymNode` 上的 `_hint`（见 3.11.3 节）也是上一次运行留下的具体值，编译器用它做出优化决策。

下面的例子演示 guard 的这三个阶段：

```python
import torch

@torch.compile
def foo(x):
    return x + 1

# 第一次调用：编译，生成 guards
x_float32 = torch.randn(10)
foo(x_float32)  # => 编译，假设输入是 float32, shape=[10]

# 第二次调用：guard 通过，复用编译结果
x_float32_v2 = torch.randn(10)
foo(x_float32_v2)  # => Guard 通过，直接执行

# 第三次调用：guard 失败（dtype 变了），重新编译
x_int64 = torch.randint(0, 10, (10,))
foo(x_int64)  # => Guard 失败（dtype 从 float32 变为 int64），触发重新编译
```

第一次调用时 `foo` 被编译，编译结果假设输入是 float32、shape 为 `[10]`。第二次调用的输入 dtype 和 shape 都与假设一致，guard 通过，直接执行已有的编译结果。第三次调用的输入是 int64，guard 失败，Dynamo 重新编译。

guard 系统是 eager-first 编译器能够做推测性优化的前提：编译器对输入做出乐观的假设，用 O(1) 的 guard 检查保护这个假设，检查失败时重新编译。Dynamo 侧的实现是 `torch/_dynamo/guards.py`，C++ 侧是 `RootGuardManager`。

## 3.13 autograd 的集成

### 3.13.1 前向图与反向图分别编译

`torch/_inductor/compile_fx.py` 的 `_compile_fx_main` 函数显示了前向图和反向图是怎样分别编译的：

```python
# torch/_inductor/compile_fx.py, _compile_fx_main()
def _compile_fx_main(model_, example_inputs_, inner_compile, ...):
    """
    主要步骤:
    (1) 应用 pre-grad passes
    (2) 创建 fw_compiler 和 bw_compiler 函数
    (3) 调用 aot_autograd:
        - (3a) 创建带 decompositions 的 joint graph
        - (3b) 用 partition_fn 分割为 fw 和 bw 图
        - (3c) 分别调用 fw_compiler 和 bw_compiler
        - (3d) 组装 fw 和 bw 编译函数
    """
    # 前向编译器
    def fw_compiler_base(gm, example_inputs, is_inference):
        return compile_fx_forward(gm, example_inputs, ...)
    
    # 反向编译器
    def bw_compiler(gm, example_inputs):
        return compile_fx_backward(gm, example_inputs, ...)
    
    # 通过 aot_autograd 协调
    return dynamo_common.aot_autograd(
        fw_compiler=fw_compiler,
        bw_compiler=bw_compiler,
        inference_compiler=inference_compiler,
        ...
    )(model_, example_inputs_)
```

前向和反向分开编译带来三点：前向图在推理模式下可以更激进地优化；反向图可以独立地采用 rematerialization 策略；在 freezing 模式下，反向图可以完全跳过，`compile_fx.py` 里的 `fw_compiler_freezing` 函数实现 freezing 的逻辑。AOTAutograd 的工作过程和编译缓存在[第 17 章](17-端到端-编译流程回顾与完整追踪.md)讲。

### 3.13.2 compiled_autograd

Autograd 的编译集成是 PyTorch 2.0 的主要工程难题之一。核心问题是，Dynamo 追踪的是前向图，而反向图是在 autograd 引擎里动态构建的。PyTorch 用 `compiled_autograd` 模块解决这个问题：它拦截 autograd 引擎的反向传播，把反向图也交给 Dynamo 追踪和编译。在 `_compile_fx_main` 中这个模块被临时禁用，以避免递归编译：

```python
# torch/_inductor/compile_fx.py (imports)
from torch._dynamo import compiled_autograd

# 在 _compile_fx_main 中
with compiled_autograd._disable():
    # 禁用 compiled autograd 以避免递归编译
    ...
```

### 3.13.3 自定义 autograd 函数

用户定义的 `torch.autograd.Function` 子类需要编译器特殊处理：

```python
class MyFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        # 这部分可以被 Dynamo 追踪
        return x * 2
    
    @staticmethod
    def backward(ctx, grad_output):
        # 这部分也需要被追踪
        return grad_output * 2
```

Dynamo 的处理策略是：如果 `forward` 和 `backward` 都由可追踪的操作组成，就把它们内联到 FX Graph；如果包含不可追踪的操作，就 graph break，或者把这个调用当作不透明的调用（opaque call）处理。

## 3.14 分布式：FSDP 与 DTensor

FSDP 和 DTensor 代表两种分布式系统与编译器协同的方式。FSDP 通过钩子和模块分割与编译器交互，DTensor 通过 SPMD 模型简化编译器的设计。通信与计算重叠这类优化需要编译器理解分布式的语义。

### 3.14.1 FSDP 与 Inductor 的协同

FSDP（Fully Sharded Data Parallel）是 PyTorch 分布式训练的核心方案之一。它把模型的参数、梯度和优化器状态分片到多个 GPU 上，需要时通过按需的 all-gather 重组出完整的参数。FSDP 的核心接口来自 `torch/distributed/_composable/fsdp/fully_shard.py`：

```python
# torch/distributed/_composable/fsdp/fully_shard.py
# FSDP 的核心接口
from torch.distributed.fsdp import (
    FSDPModule,
    fully_shard,
    register_fsdp_forward_method,
    UnshardHandle,
)
```

FSDP 与 Inductor 的协同有三个要点：

1. 模块分割。FSDP 把大模型分片到多个 GPU，Inductor 对每个分片独立编译。
2. 前向和反向的钩子。FSDP 通过钩子在前向和反向时 unshard 与 reshard 参数。
3. 通信与计算重叠。Inductor 可以重排算子，使通信与计算重叠。

这种协同带来三个挑战。

第一个挑战是参数的生命周期。FSDP 在前向传播时临时 unshard 参数，前向完成后 reshard，Inductor 需要理解这种生命周期：

```
FSDP Shard → Unshard → [Inductor 编译的前向图] → Reshard
```

第二个挑战是通信与计算的重叠。理想情况下，参数的 all-gather 应当与当前层的计算重叠，Inductor 的 `reorder_for_compute_comm_overlap` 优化实现了这一点。lite 模式下这个优化是关闭的：

```python
# torch/_inductor/__init__.py (lite_mode_options)
lite_mode_options = {
    "reorder_for_compute_comm_overlap": False,  # lite 模式关闭
    ...
}
```

第三个挑战是编译的粒度。FSDP 可以对模型的不同层独立分片，Inductor 需要决定编译的粒度：

| 编译粒度 | 好处 | 代价 |
|---|---|---|
| 对每个 FSDP unit 独立编译 | 灵活 | 编译开销大 |
| 对整个模型统一编译 | 优化空间大 | FSDP 的钩子可能阻碍这种做法 |

### 3.14.2 DTensor 的数据结构

DTensor（Distributed Tensor）提供 SPMD（Single Program Multiple Data）编程模型。用户按单设备的语义编写代码，DTensor 自动处理分布式执行，Inductor 只需要编译"本地视角"的计算。

DTensor 的分片语义由两个核心抽象定义。`DeviceMesh` 是多维的设备网格，例如 2x4 的 mesh 表示 8 个 GPU 排成 2 行 4 列。`Placement` 是分片策略的基类，它有三个子类：`Shard(dim)` 沿张量的第 `dim` 维切分，`Replicate` 在所有 rank 上复制完整的张量，`Partial` 表示部分结果，需要后续的 reduce 才能得到完整的值。

```python
# torch/distributed/device_mesh.py
class DeviceMesh:
    """多维设备网格，如 2x4 mesh 表示 8 个 GPU 排成 2 行 4 列"""
    ...

# torch/distributed/tensor/placement_types.py
class Placement:
    """分片策略的基类"""
    ...

class Shard(Placement):
    """沿某个 tensor 维度切分，如 Shard(0) 沿第 0 维切"""
    def __init__(self, dim: int): ...

class Replicate(Placement):
    """在所有 rank 上复制完整 tensor"""
    ...

class Partial(Placement):
    """部分结果（需要后续 reduce 才能获得完整值）"""
    ...
```

`DTensorSpec`（`torch/distributed/tensor/_dtensor_spec.py`）把 `DeviceMesh` 和 `Placement` 组合成完整的分片描述。mesh 的每个维度对应一个 placement：

```python
# torch/distributed/tensor/_dtensor_spec.py
@dataclass
class DTensorSpec:
    mesh: DeviceMesh
    placements: tuple[Placement, ...]
    # mesh 的每个维度对应一个 placement
    # 如 2x4 mesh + (Shard(0), Replicate()) 表示：
    #   第 0 维 mesh: 沿 tensor dim 0 切
    #   第 1 维 mesh: 复制
```

### 3.14.3 SPMD 编译流程

SPMD 的关键思想是每个 rank 生成相同的编译代码，运行时处理不同的数据分片。这样编译器的设计得到简化，Inductor 只需要编译"本地视角"的计算。编译流程如下：

1. DTensor 算子拦截。DTensor 在 `torch.distributed.tensor._ops` 中注册了大量算子的分片规则。Dynamo 追踪到 DTensor 上的操作时，这些规则决定是否需要插入通信操作。
2. 通信操作插入。当两个 DTensor 的分片方式不兼容时（一个沿 dim 0 切，一个沿 dim 1 切），DTensor 自动插入 `all_gather` 或 `all_to_all` 通信。
3. FX Graph 中出现通信算子。这些通信算子（如 `c10d_functional.all_reduce`、`c10d_functional.all_gather`）作为普通的 FX 节点出现在计算图中。
4. Inductor 编译本地计算。Inductor 把通信算子表示为 `_CollectiveKernel`（定义于 `torch/_inductor/ir.py`），通信以外的本地计算正常编译为 Triton 或 C++ kernel。

```mermaid
flowchart TD
    A["用户代码<br/>(DTensor 语义)"] --> B["Dynamo 追踪"]
    B --> C["FX Graph<br/>(包含通信算子)"]
    C --> D["Inductor Lowering"]
    D --> E{"节点类型?"}
    E -->|"本地计算"| F["正常 Lowering<br/>→ SchedulerNode"]
    E -->|"通信操作"| G["_CollectiveKernel<br/>→ ExternKernelSchedulerNode"]
    F --> H["Scheduler"]
    G --> H
    H --> I["通信-计算重叠优化"]
    I --> J["Codegen"]
```

### 3.14.4 通信操作在 Inductor 中的表示

通信操作在 Inductor IR 中由 `_CollectiveKernel` 基类表示（`torch/_inductor/ir.py`）。它继承自 `FallbackKernel`，不分配输出，并且带有副作用：

```python
# torch/_inductor/ir.py
class _CollectiveKernel(FallbackKernel):
    """通信操作的基类"""
    def should_allocate(self) -> bool:
        return False  # 通信操作通常就地修改输入 buffer

    def has_side_effects(self) -> bool:
        return True  # 通信操作有副作用

class _AllReduceKernel(_CollectiveKernel): ...
class _WaitKernel(_CollectiveKernel): ...
```

`_CollectiveKernel` 的子类有 `_AllReduceKernel` 和 `_WaitKernel`。在调度器里，通信节点成为 `ExternKernelSchedulerNode`；本地的计算节点照常 lowering，成为 `SchedulerNode`。`FallbackKernel` 和 `ExternKernelSchedulerNode` 的细节见[第 07 章](07-Lowering-从FX图到Inductor-IR.md)和[第 09 章](09-融合策略与调度.md)。

通信操作的 buffer 使用特殊的 `CommBufferLayout`（`ir.py`），它标记这个 buffer 不参与内存的复用：

```python
# torch/_inductor/ir.py
class CommBufferLayout(FixedLayout):
    """
    通信 buffer 的布局。此类 buffer 不参与就地复用
    （既不能作为 source 也不能作为 target）。
    """
    comm_buffer_type: CommBufferType
    group_name: str
```

`CommBufferLayout` 继承自 `FixedLayout`，带有 `comm_buffer_type` 和 `group_name` 两个字段。这类 buffer 既不能作为就地复用的 source，也不能作为 target。

### 3.14.5 通信与计算的重叠

在分布式训练中，通信（all-reduce、all-gather）通常是瓶颈。Inductor 的 Scheduler 在 `reorder_for_compute_comm_overlap` 配置开启时，通过 `comms.reorder_compute_and_comm_for_overlap()`（`torch/_inductor/comms.py`）重新排列算子，使通信延迟与计算重叠。下面两段是重排前后的顺序，第二段的起点多了一步 `Compute A`：

```
原始顺序:             优化后顺序:
AllReduce A           AllReduce A  ──┐
Compute B             Compute B  ←──┘ 重叠
AllReduce B           AllReduce B  ──┐
Compute C             Compute C  ←──┘ 重叠
```

```
原始顺序:        优化后顺序:
Compute A        Compute A
AllReduce A      AllReduce A  ─┐
Compute B        Compute B  ←──┘ 重叠
AllReduce B      AllReduce B  ─┐
Compute C        Compute C  ←──┘ 重叠
```

这个优化需要 Scheduler 用 `is_collective()` 工具函数识别通信节点，并在调度时考虑通信延迟。也就是说，调度器需要理解分布式通信操作的语义。

## 3.15 torch.export 与 AOTInductor

### 3.15.1 torch.export() 与 ExportedProgram

`torch.export` 模块（`torch/export/`）提供了把 PyTorch 模型导出为可部署产物的能力，核心类是 `ExportedProgram`。`torch.export()` 是 PyTorch 2.x 中连接训练和部署的接口，它把 eager mode 的 PyTorch 模型转换成一个纯函数式的表示：

```python
import torch.export

# 导出模型
exported = torch.export.export(
    model,
    args=(dummy_input,),
    kwargs={},
    dynamic_shapes={"x": {0: Dim("batch", min=1, max=256)}}
)

# 导出的 ExportedProgram 包含:
# - gm: FX GraphModule (纯函数式)
# - graph_signature: 输入/输出签名
# - range_constraints: shape 约束
```

`ExportedProgram` 封装三样内容：

- FX Graph 是导出的计算图，是一个纯函数式的 `GraphModule`。
- `GraphSignature` 是输入和输出的签名，给出参数、buffer 与用户输入之间的映射。
- 动态 shape 约束由 `Dim` 约束定义，给出合法的 shape 变化范围。

```python
# torch/export/exported_program.py
class ExportedProgram:
    module: torch.fx.GraphModule        # 纯函数式计算图
    graph_signature: ExportGraphSignature  # 输入/输出映射
    # ... 以及范围约束、decompositions 等
```

除了计算图和签名，`ExportedProgram` 还记录范围约束和 decompositions。同一个文件里的 `ModuleCallSignature` 记录一次模块调用的输入输出规格：

```python
# torch/export/exported_program.py
@dataclasses.dataclass
class ModuleCallSignature:
    inputs: list[ArgumentSpec]
    outputs: list[ArgumentSpec]
    in_spec: pytree.TreeSpec
    out_spec: pytree.TreeSpec
    forward_arg_names: list[str] | None = None
```

`GraphSignature` 用一组 `InputSpec` 描述输入，类型体系如下：

```
InputSpec (抽象基类)
├── TensorArgument         # 普通张量输入
├── SymIntArgument         # 符号整数输入
├── SymBoolArgument        # 符号布尔输入
├── SymFloatArgument       # 符号浮点输入
├── ConstantArgument       # 常量
├── TokenArgument          # effect token
└── CustomObjArgument      # 自定义对象
```

### 3.15.2 AOTInductor 的部署流程

完整的部署流程是：训练好的模型（`nn.Module`）经过 `torch.export()` 得到 `ExportedProgram`（纯函数式 IR），再经过 AOTInductor 的 `aot_compile` 得到 `.so` 文件（共享库），最后部署到边缘设备或服务器上。

AOTInductor 的入口函数是 `aot_compile`（`torch/_inductor/__init__.py` 第 273-315 行）：

```python
# torch/_inductor/__init__.py
def aot_compile(
    gm: torch.fx.GraphModule,
    args: tuple[Any, ...],
    kwargs: dict[str, Any] | None = None,
    *,
    options: dict[str, Any] | None = None,
) -> str | list[str | Weights] | torch.fx.GraphModule:
    """
    Ahead-of-time 编译 FX graph 为共享库。
    
    返回: 生成的共享库路径
    """
    from .compile_fx import _aoti_flatten_inputs, compile_fx_aot
    ...
    return compile_fx_aot(gm, flat_example_inputs, config_patches=options)
```

AOT 模式与 JIT 模式的差别集中在 `compile_fx_aot`（`torch/_inductor/compile_fx.py`）里，它的四个关键步骤如下：

```python
# torch/_inductor/compile_fx.py
def compile_fx_aot(
    model_: GraphModule,
    example_inputs_: list[InputType],
    inner_compile: _CompileFxCallable = compile_fx_inner,
    config_patches: dict[str, Any] | None = None,
) -> list[str | Weights] | str | GraphModule:
    # 1. 解包子类参数
    unwrap_tensor_subclass_parameters(model_)

    # 2. AOT 模式默认使用 cpp_wrapper
    if not (config_patches.get("fx_wrapper", False) or config.fx_wrapper):
        config_patches["cpp_wrapper"] = True

    # 3. 设置输出路径
    output_path = config_patches.get("aot_inductor.output_path", ...)

    # 4. 进入 AOT 编译模式
    with V.set_aot_compilation(True), ...:
        compiled_artifacts = compile_fx(
            model_, example_inputs_, inner_compile=...,
            config_patches=config_patches,
        )
        assert isinstance(compiled_artifacts, CompiledAOTI)
        return compiled_artifacts.filename
```

AOT 模式与 JIT 模式的三个关键差异：

- `V.set_aot_compilation(True)` 设置全局标志，影响编译决策。
- `cpp_wrapper=True` 生成 C++ wrapper，而不是 Python wrapper。
- 返回的是 `CompiledAOTI` 对象，它包含 `.so` 文件的路径。

C++ wrapper 的生成方式见[第 15 章](15-Wrapper代码生成.md)。

### 3.15.3 从 Python 模型到独立的编译产物

AOTInductor 的输出是一个不依赖 Python 的 `.so` 文件。这带来三点：

1. 运行时不需要 Python 解释器，没有 Python 的开销。
2. 产物只包含模型计算所需的最小运行时，体积小。
3. 产物可以部署到没有完整 PyTorch 的环境。

`CompiledAOTI`（`torch/_inductor/output_code.py`）是 AOT 编译的输出类，它是 `OutputCode` 的子类，包含 `.so` 文件的路径以及加载和运行的接口：

```python
# torch/_inductor/output_code.py
class CompiledAOTI(OutputCode):
    # AOT 编译生成的模型
    # 包含 .so 文件路径和加载/运行接口
```

### 3.15.4 副作用与 effect token

从 eager PyTorch 转换到纯函数式 IR 时，难点在于副作用（side effect）。常见的副作用有三类：

1. buffer 的修改，例如 BatchNorm 的内部状态 `running_mean`、`running_var`。
2. 自定义操作的副作用，用户自定义的操作可能有内部状态。
3. 随机数生成，例如 `dropout` 的随机性。

`torch.export` 用 effect token 机制处理副作用，也就是把副作用转换成显式的输入和输出参数。`torch/export/graph_signature.py` 中的 `TokenArgument` 就是用来建模副作用的 token：

```python
# torch/export/graph_signature.py
class TokenArgument(ArgumentSpec):
    """用于建模副作用的 token"""
    pass
```

## 3.16 自定义后端

PyTorch 的编译器架构允许第三方提供自己的后端。后端是一个函数，它接收 FX Graph（`GraphModule`）和示例输入，返回一个编译后的可调用对象：

```python
# 自定义后端示例
def my_custom_backend(gm: torch.fx.GraphModule, example_inputs):
    # 分析 FX Graph
    # 生成针对特定硬件的代码
    return compiled_fn

@torch.compile(backend=my_custom_backend)
def f(x):
    return model(x)
```

后端接口的标准化是一个发展方向，目标是让第三方编译器（如 TensorRT、OpenXLA、定制的 ASIC）可以无缝接入。Inductor 一侧的后端注册机制见[第 01 章](01-全景-编译生命周期与数据流.md)和[第 02 章](02-代码地图-inductor目录的文件与关键机制.md)。

## 3.17 Inductor 与 Triton、自动调优及后续方向

Triton 是 OpenAI 开发的 GPU 编程语言，Inductor 默认用 Triton 生成 GPU kernel。这种组合有三个优势：

1. 性能高。Triton 自动处理 shared memory、线程映射（thread mapping）等底层细节。
2. 可组合。Triton kernel 可以在 Python 中定义和调试。
3. 可移植。Triton 支持 NVIDIA GPU，将来可能支持 AMD 和其他硬件。

Inductor 的 autotune 系统（`torch/_inductor/autotune_process.py`）自动搜索最优的 Triton 配置，例如 `BLOCK_SIZE`、`num_warps`。这是编译器辅助的自动调优的一种形式。Inductor 一侧 autotuning 的流程见[第 02 章](02-代码地图-inductor目录的文件与关键机制.md)，Triton 自己的 autotuner 见[第四篇第 17 章](../04-Triton编译器/17-Autotuning.md)。

编译器辅助的自动调优，方向是把更多的调优决策自动化：

| 调优决策 | 自动化的依据 |
|---|---|
| kernel 配置选择 | 基于硬件特性和输入 shape 自动选择最优的 Triton 配置 |
| 融合策略选择 | 基于内存层级和计算密度决定哪些算子应当融合 |
| 量化策略 | 自动选择量化方案（INT8、FP16、BF16） |

基于 PyTorch 社区公开的路线图，Inductor 的近期发展方向包括：

| 方向 | 内容 |
|---|---|
| TorchExport 稳定性 | 提升 `torch.export()` 的覆盖率，减少 graph break，让更多模型可以成功导出 |
| 动态 shape 改进 | 优化 unbacked `SymInt` 的处理，支持更多数据依赖的动态 shape 场景，例如 `nonzero`、`unique` 的输出大小 |
| Triton 3.0 集成 | 利用 Triton 新版本的性能改进和硬件支持（如 AMD GPU），扩展 Inductor 的目标平台 |
| 编译速度优化 | 通过增量编译、并行 autotuning 等技术减少编译延迟 |

## 3.18 调试设施与配置项

一个编译器是否好用，很大程度上取决于它是否容易调试。PyTorch 提供的调试设施如下。它们在设计编译器时就一并考虑了，不是事后补上的：

| 设施 | 作用 |
|---|---|
| `TORCH_LOGS="guards"` | 打印所有的 guard 条件 |
| `TORCH_LOGS="graph_code"` | 打印 FX Graph 的代码 |
| `TORCH_LOGS="graph_breaks"` | 显示所有 graph break 的位置 |
| `TORCH_TRACE=/path` | 为生产环境生成结构化的日志 |
| `comptime.breakpoint()` | 在编译时暂停，检查 Dynamo 的状态 |
| `torch._dynamo.explain()` | 统计 graph break 的次数和原因 |
| `torch._logging.set_logs(dynamo=True)` | 打开 Dynamo 的日志，查看编译决策 |
| `@torch._dynamo.disable` | 让一个函数不参与编译 |

最后三项的用法见 3.7 节。`TORCH_LOGS` 的其他类别和编译缓存的控制见[第 18 章](18-动手调试-日志-断点与观察点.md)。

本章提到的配置项汇总如下：

| 配置项 | 作用 |
|---|---|
| `fullgraph=True` | `torch.compile()` 的参数。设置后编译失败不再透明回退，而是抛出异常 |
| `verify_correctness` | 打开后用 eager 的结果校验后端的输出，不一致时抛出 `RuntimeError`（`torch/_dynamo/output_graph.py` 的 `WrapperBackend`） |
| `reorder_for_compute_comm_overlap` | 打开后 Scheduler 重排算子，让通信与计算重叠。`lite_mode_options` 里是 `False`（`torch/_inductor/comms.py`、`torch/_inductor/__init__.py`） |
| `cpp_wrapper`、`fx_wrapper` | AOT 模式下，没有启用 `fx_wrapper` 时默认启用 `cpp_wrapper`（`torch/_inductor/compile_fx.py`） |
| `aot_inductor.output_path` | AOT 编译产物的输出路径（`torch/_inductor/compile_fx.py`） |
| `specialize_zero_one`、`duck_shape`、`assume_static_by_default` | `ShapeEnv` 的构造参数，控制 shape 符号化的程度（`torch/fx/experimental/symbolic_shapes.py`） |

## 3.19 小结

这一章最重要的几个结论如下。

1. Dynamo 在字节码层面做符号执行。字节码比 AST 更完整、更精确、更稳定。Dynamo 用 `InstructionTranslator` 逐条翻译指令，用 `VariableTracker` 表示 Python 值，用 `Source` 记录值的出处并据此生成 guard。
2. FX Graph 是用双向链表实现的图 IR，有六种操作码，没有显式的控制流。它是 Dynamo 前端和 Inductor 后端之间传递的中间表示。
3. PyTorch 的编译器建立在 eager-first 之上，是 opt-in 的，必须与 eager mode 保持一致的语义。guard、graph break 和符号 shape 这三个机制，用来在编译器需要的稳定性和用户需要的动态性之间取得兼容。
4. guard 系统实现推测性优化：编译器做出乐观的假设，用 C++ 的 `GuardManager` 树做开销很小的检查，失败时重新编译。"guard + 缓存 + 重编译"同时起到自适应 PGO 的作用。
5. `SymInt` 在 IR 中表示符号整数，`ShapeEnv` 维护符号约束，`FakeTensor` 在编译时传播 shape 信息，三者一起让编译器能处理运行时才能确定的维度。
6. FSDP 通过钩子和模块分割与编译器交互，DTensor 通过 SPMD 模型让 Inductor 只需编译"本地视角"的计算。通信与计算的重叠需要 Inductor 理解通信操作的语义。
7. `torch.compile()`（JIT）和 `torch.export()` 加 AOTInductor（AOT）是编译时机上的两个端点，不是互斥的选择。

## 延伸阅读

| 材料 | 内容 |
|---|---|
| *PyTorch 2.0: The Journey to Bring Compiler Techniques to Core PyTorch* | PyTorch 2.0 论文 |
| `torch/_dynamo/README.md`（PyTorch 官方 GitHub 仓库） | TorchDynamo 设计文档 |
| https://triton-lang.org/ | Triton 语言文档，用于理解 Inductor 的代码生成后端 |
| *Engineering a Compiler* 第 10 章 | PGO 的深入讨论 |
| *Engineering a Compiler* 第 1 章 | 编译器设计约束的讨论 |
| Patrick Cousot, "Abstract Interpretation: Achievements and Future Perspectives" | 抽象解释 |
| Cadar 和 Sen, "Symbolic Execution for Software Testing" | 符号执行的综述 |
| TensorFlow XLA 的设计文档 | 与 Inductor 对比 |
| TVM | 另一个深度学习编译器，提供不同的设计视角 |
| PyTorch Export RFC | PyTorch 官方关于 export 基础设施的设计讨论 |

## 本章涉及的源码位置

下表汇总本章提到的源码文件及其中的定义，"位置"一列给出已知的行号。

| 文件 | 其中的定义 | 位置 |
|---|---|---|
| `torch/fx/node.py` | `Node` | 第 238 行 |
| `torch/fx/graph.py` | `Graph` | 第 1260 行 |
| `torch/_dynamo/variables/base.py` | `VariableTracker` 及其子类 | |
| `torch/_dynamo/source.py` | `Source`，以及 `LocalSource`、`GlobalSource`、`AttrSource`、`GetItemSource` 等类型 | |
| `torch/_dynamo/symbolic_convert.py` | `InstructionTranslator`；`BytecodeDispatchTableMeta` | 第 4750 行；第 1023 行 |
| `torch/_dynamo/bytecode_analysis.py` | `livevars_analysis()` | 第 162 行 |
| `torch/_dynamo/output_graph.py` | `OutputGraph`、`GraphCompileReason`、`OutputGraphGuardsState`、`WrapperBackend` | `OutputGraph` 在第 586 行 |
| `torch/_dynamo/guards.py` | `GuardManagerWrapper`；C++ 绑定 `RootGuardManager`、`GuardManager`、`LeafGuard`、各类 `GuardAccessor`；guard 构建器类型 `TYPE_MATCH`、`ID_MATCH`、`EQUALS_MATCH`、`TENSOR_MATCH`；导入的 Source 类型，其中有 `NNModuleSource`；`CheckFunctionManager` | |
| `torch/_dynamo/side_effects` 模块 | `SideEffects`、`AttributeMutationExisting`、`ValueMutationExisting` | |
| `torch/_dynamo/variables/builder.py` | `GraphArg`、`TrackedFake`、`BackwardStateGraphArg`、`wrap_fx_proxy` | |
| `torch/_C/_dynamo/guards` | C++ 级的 guard 执行 | |
| `torch/fx/experimental/symbolic_shapes.py` | `ShapeEnv`、`ShapeEnvSettings`、`guarding_hint_or_throw`、`SymIntEqByExpr`、`GuardOnDataDependentSymNode`、`PendingUnbackedSymbolNotFound`、`free_unbacked_symbols`、`SymExprPrinter` | `ShapeEnv` 的类定义在第 3736-3885 行 |
| `torch/_subclasses/fake_tensor.py` | `FakeTensor` | |
| `torch/_subclasses/meta_utils.py` | `safe_is_leaf` 等辅助函数和类型定义 | |
| `torch/export/exported_program.py` | `ExportedProgram`、`ModuleCallSignature` | |
| `torch/export/graph_signature.py` | `InputSpec`、`OutputSpec`，以及 `TensorArgument`、`SymIntArgument`、`TokenArgument` 等类型 | |
| `torch/export/dynamic_shapes.py` | | |
| `torch/_inductor/compile_fx.py` | `compile_fx`、`compile_fx_aot`、`compile_fx_inner`、`_compile_fx_main`、`fw_compiler_freezing`、`_unlift_graph`、`FxCompileMode`（枚举）、`FxCompileConfig`（dataclass） | |
| `torch/_inductor/__init__.py` | `aot_compile`、`lite_mode_options` | `aot_compile` 在第 273-315 行 |
| `torch/_inductor/output_code.py` | `CompiledAOTI`、`OutputCode` | |
| `torch/_inductor/ir.py` | `Buffer`、`ComputedBuf`、`_CollectiveKernel`、`_AllReduceKernel`、`_WaitKernel`、`CommBufferLayout` | |
| `torch/_inductor/comms.py` | `reorder_compute_and_comm_for_overlap()` | |
| `torch/_inductor/autotune_process.py` | Inductor 的 autotune 系统 | |
| `torch/distributed/_composable/fsdp/fully_shard.py` | FSDP 公共 API 的导入路径 | |
| `torch/distributed/fsdp` | `FSDPModule`、`fully_shard`、`register_fsdp_forward_method`、`UnshardHandle` | |
| `torch/distributed/device_mesh.py` | `DeviceMesh` | |
| `torch/distributed/tensor/placement_types.py` | `Placement`、`Shard`、`Replicate`、`Partial` | |
| `torch/distributed/tensor/_dtensor_spec.py` | `DTensorSpec` | |
| `torch/distributed/tensor/_ops` | DTensor 算子的分片规则 | |
