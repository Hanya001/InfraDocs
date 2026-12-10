# 07 Lowering：从 FX 图到 Inductor IR

Lowering 是 Inductor 流水线里紧接在 FX 图级优化（骨架分析称为 Phase 2）之后的阶段。它的输入是经过三阶段 FX 优化后的 `torch.fx.GraphModule`：图中的算子已经全部是 ATen 算子，前向图和反向图已经分开，SDPA、Conv-BN 等图级优化已经应用过；随图一起传进来的还有 `example_inputs`（真实张量，用来推断形状）和 `shape_env`（符号变量环境）。它的输出是 `GraphLowering` 实例里的几张表，主要是 `buffers`、`operations` 和 `graph_outputs`，后面的调度器和代码生成器读取这几张表开始工作。从形态上说，Lowering 把一张"对整个张量做操作"的图，翻译成一组描述"在每个索引处做什么计算、从哪里读、写到哪里"的 IR 节点。

导览一章展示过 `exp(A + B)` 在 Inductor IR 层的产物；第 05 章讲了 IR 节点的数据结构，以及 `make_loader()` 和 `realize()` 的递归过程。这一章讲这些 IR 节点是怎样从 FX 图构造出来的：由谁驱动翻译（`GraphLowering`），翻译规则写在哪里、怎样注册（`lowerings` 表和几个注册函数），逐元素（pointwise）、规约（reduction）、fallback 三类规则各生成什么样的 IR，Lowering 阶段的 inlining 在哪些位置被 `realize()` 打断，以及它和调度阶段的融合有什么区别。

本章引用的源码行号来自骨架分析所依据的版本：PyTorch `main` 分支，最近变更为 commit `d63aab0`（2026-04-07）。行号会随代码演进偏移，阅读时以实际源码为准，必要时用函数名搜索定位。核心类剖析一文使用的是另一个没有注明版本的源码，它给出的行号与前者不同，本章在 [7.14 节的行号对照表](#714-行号对照表) 里一并列出，正文采用前一套行号。

## 7.1 Lowering 要解决的问题

### 不能直接从 FX 图生成代码的三个原因

FX 图的节点是 ATen 算子，代码生成器需要的是循环级的 load、store、reduction，两者之间有三方面的差距。

第一，抽象层次不匹配。FX 图里的一个节点，例如 `aten.convolution`，是对整个张量做的操作；后端代码生成器要处理的却是对单个元素的操作，它关心的是从 buffer 的哪个位置读数据、做什么计算、写回哪个位置。

第二，FX 图里没有优化所需的信息。FX 图是 eager 语义的直接映射，不包含延迟求值、布局优化、融合决策这些信息；Lowering 过程中构建的 IR 为后面的调度和融合提供了这些手段。

第三，后端无关。Inductor 支持 Triton（GPU）、C++/OpenMP（CPU）、CUTLASS 等多个后端，IR 层是一份后端无关的中间表示，同一份 IR 可以翻译成不同后端的代码。

把第二点展开，FX 图不知道三件事：它不知道循环结构，因为它的节点是对整个张量的操作；它不知道内存访问模式，因为它的节点只有逻辑语义，不涉及物理布局；它不知道后端差异，因为同一个 ATen 算子在 Triton 和 C++ 后端需要不同的实现策略。

### 编译器背景：多层次的中间表示

编译器通常不直接把源语言翻译成目标代码，而是经过一个或多个中间表示（intermediate representation，IR）层次逐步转换。这样做有两个好处。其一，每个 IR 层次适合不同的分析和优化：高层次 IR 保留源语言语义（函数调用、循环结构），适合做与语言特性相关的优化；低层次 IR 暴露底层操作（寄存器读写、显式循环），适合做与目标机器相关的优化。其二，它降低了编译器的复杂度：N 个源语言和 M 个目标平台的组合问题，被分解成 N 个"源语言到 IR"的前端和 M 个"IR 到目标平台"的后端，复杂度从 O(N×M) 降到 O(N+M)。经典编译器（如 LLVM）使用三层 IR：前端 IR（Clang AST）、中间 IR（LLVM IR）、机器 IR（MachineInstr）。每一步 lowering 都伴随着信息丢失和结构重组。*Engineering a Compiler*（Keith D. Cooper 和 Linda Torczon 著，第 3 版）第 4 章讨论中间表示，第 5 章讨论语法制导翻译。

```
高层次 IR                          低层次 IR
┌─────────────────┐               ┌─────────────────┐
│ 语义丰富         │  ──Lowering──▶ │ 语义精简         │
│ 操作粒度粗       │               │ 操作粒度细       │
│ 优化空间小       │               │ 优化空间大       │
│ 接近源语言       │               │ 接近目标机器     │
└─────────────────┘               └─────────────────┘
```

FX 图是面向 Python 语义的高层次 IR，它的节点是 `aten.convolution`、`aten.addmm` 这类 ATen 算子，粒度粗、语义丰富。后端代码生成器（Triton kernel、C++ 循环）需要的是循环级操作。Inductor 的 Lowering 做的就是从 ATen 粒度到循环粒度的翻译：

```
FX Graph Node: aten.add(a, b)
    │  GraphLowering.call_function() 查 lowerings 注册表
    │  → make_pointwise(ops_wrapper("add"))
    ▼
Inductor IR: Pointwise(inner_fn, ranges)
    ├── inner_fn = lambda idx: ops.add(a_loader(idx), b_loader(idx))
    └── ranges = [s0, s1]  # 符号形状
```

翻译后的 IR 暴露了循环结构（`inner_fn` 描述每个索引处的计算）和内存访问模式（loader 描述怎样从 buffer 读取数据），后面的调度、融合和代码生成都在这个基础上进行。

### 翻译方案的三个步骤

编译器里的翻译通常遵循三个步骤：模式匹配，即识别源结构；规则应用，即按预先定义的规则转换；属性传播，即传递 dtype、shape 等元信息。这与编译器理论中的语法制导翻译（syntax-directed translation，*Engineering a Compiler* 第 5 章）是同一类做法：综合属性（synthesized attribute，例如输出 dtype 由输入推导）和继承属性（inherited attribute，例如 device 从上下文继承）在翻译过程中传播。Inductor 里的每条 ATen 算子 lowering 规则都是一个翻译方案，它把源模式（ATen 算子调用）映射到目标模式（Inductor IR 节点的构造），同时传播 dtype、device、shape 这些属性。

翻译过程中有两类问题是所有翻译方案都要处理的。

一类是算子分解（operator decomposition）。编译器经常需要把复杂的源语言构造分解成更简单的目标语言原语。例如 ATen 算子 `aten.addcmul(self, t1, t2, value=1)` 计算 `self + value * t1 * t2`，在 Lowering 时可以分解成更基本的乘法和加法。这样做有三个好处：实现复杂度降低，因为只需为少量基本操作编写代码生成逻辑；复用性提高，因为分解出的基本操作可以被多种复杂算子共享；更容易优化，因为简单操作更容易参与融合等优化。

另一类是类型提升（type promotion）。源语言允许混合类型的操作（如 `int + float`）时，翻译器要确定结果类型：

```
int8 + float32 -> float32
bool + int64   -> int64
float16 + float32 -> float32
```

Inductor 用 `ELEMENTWISE_TYPE_PROMOTION_KIND` 枚举控制不同算子的类型提升策略。

### Lowering 的三个组成部分

Lowering 不只是"翻译"，它由三个协作的子系统组成，另有两个辅助系统。

| 组成 | 核心文件 | 职责 |
|---|---|---|
| `GraphLowering` | `torch/_inductor/graph.py` | FX Interpreter，逐节点调度翻译，管理全局状态 |
| 算子 lowering 注册表 | `torch/_inductor/lowering.py` | 为每个 ATen 算子注册"怎样翻译为 IR"的函数 |
| IR 节点定义 | `torch/_inductor/ir.py` | 定义所有 IR 节点类型（`TensorBox`、`Buffer`、`Pointwise`、`Reduction` 等） |

| 辅助系统 | 核心文件 | 职责 |
|---|---|---|
| `V.ops` 虚拟化 | `torch/_inductor/virtualized.py` | 用策略模式（strategy pattern）动态切换 handler，让同一个 IR 函数在不同阶段有不同的语义 |
| 算子分解 | `torch/_inductor/decomposition.py` | 在 Lowering 之前或期间把复杂算子拆成更基础的组合 |

`V.ops` 的内部机制（线程局部存储、handler 协议）见 [04-基础设施-Virtualized与Handler协议](04-基础设施-Virtualized与Handler协议.md)。

### 输入、输出与 Lowering 在编译器中的位置

Lowering 的输入是一个 FX 图，其中每个节点是一个 ATen 算子调用（如 `aten.add`、`aten.mm`）；输出是一组 Inductor IR 节点（`TensorBox(StorageBox(Pointwise(...)))` 等）。核心映射是：每个 ATen 算子对应一个 lowering 函数，一个 lowering 函数产生一个或多个 IR 节点。

在编译器的经典三段式模型中，Lowering 对应从前端 IR 到后端 IR 的转换阶段。如果把 FX 图看作源语言、Inductor IR 看作目标语言，Lowering 就是编译器里的翻译器。类比传统编译器，`GraphLowering` 相当于 GCC 把 GENERIC 树转换成 GIMPLE 的过程，或者 LLVM 把前端 IR 转换成 LLVM IR 的 pass。与传统编译器不同的是，Inductor 的 IR 不是序列化的文本或字节码，而是活的 Python 闭包对象。

这样分工遵循的是关注点分离（separation of concerns）：FX 图负责表示程序的控制流和数据流结构；Inductor IR 负责表示计算的具体细节，即怎样读取数据、怎样组织循环、怎样存储结果；Lowering 是两者之间的桥梁。从 Lowering 自己的角度看，它既是语义分析器（理解每个 FX 节点的含义），又是 IR 生成器（为每个操作构建闭包化的中间表示），所以这个翻译不是机械的一对一映射。

Lowering 函数是普通的 Python 函数，Inductor 没有采用表驱动的领域特定语言来定义 lowering 规则。这样做的理由有三点：灵活，lowering 函数里可以写任意复杂的逻辑；可调试，可以直接用 Python 调试器单步跟踪；学习成本低，不需要学习新的 DSL。

### Lowering 的产物：define-by-run 的 IR 与 inlining

Inductor 的 IR 是 define-by-run 的，循环体是一个可以执行的 Python 函数。下面是 `torch.log2(x)` 的 Inductor IR（PyTorch 2 论文的 Figure 2）：

```python
def inner_fn_buf0(index):
    i0, i1 = index
    tmp0 = ops.load("arg0_1", i0 * s1 + i1)           # 从 buffer 加载
    tmp1 = ops.log(tmp0)                                # 计算 log
    tmp2 = ops.constant(1.4426950408889634, torch.float32)
    tmp3 = ops.mul(tmp1, tmp2)                          # log(x) * (1/ln(2)) = log2(x)
    return tmp3
```

Inductor IR 是循环级（loop-level）IR，它由 54 个原语操作组成。这里的 `ops.log`、`ops.mul` 并不做真正的计算，它们通过 `V.ops` 接口分发。换一个 handler，同一个函数就能做不同的事：代码生成、类型传播、依赖分析、索引简化。

```
               inner_fn（同一个闭包）
                    │
        ┌───────────┼───────────┐
        │           │           │
   V.ops =        V.ops =     V.ops =
   MockHandler   CodeGenHandler  RecordLoadStore
        │           │           │
   返回占位符     生成代码      记录依赖
   (Lowering时)  (代码生成时)  (依赖分析时)
```

深度学习框架有两种构建计算图的范式。Inductor 的目标是在 define-by-run 的框架内拿到 define-and-run 才有的全局优化能力。

| 范式 | 代表 | 图构建时机 | 图执行时机 |
|---|---|---|---|
| define-and-run（静态图） | TensorFlow 1.x、ONNX | 先构建完整图，再执行 | 图构建完毕后统一执行 |
| define-by-run（动态图） | PyTorch eager、Chainer | 边执行边构建 | 构建即执行 |

define-and-run 的优势是图构建完毕后可以做全局优化，代价是调试困难、控制流不灵活（需要 `tf.cond` 这类特殊原语）。define-by-run 的优势是自然支持 Python 控制流（if/for/while）、调试方便（可以随时 print），代价是没有全局视图，难以做跨算子优化。

PyTorch 的 eager 模式是 define-by-run 的：用户代码逐行执行，每行立即产生结果。Inductor 作为 PyTorch 的编译后端必须保持这种语义，`torch.compile` 编译后的代码行为要与 eager 模式一致。但编译器又需要一张全局的计算图来做优化。Inductor 的做法是：在 Lowering 阶段用 define-by-run 的方式构建 IR，而 IR 本身是延迟求值的，构建时不执行计算，只记录对计算的描述。

`inner_fn` 是 Inductor IR 的核心数据结构，它是一个 Python 闭包，不做真正的数值计算。Lowering 期间 `V.ops` 的默认 handler 是 `MockHandler`，这时如果有代码调用 `ops.add(a, b)`，返回的是占位字符串 `"ops.add(a, b)"`。`inner_fn` 闭包在 Lowering 阶段被创建和保存，它真正被调用是在后面的阶段，那时 `V.ops` 已经换成了别的 handler：

| 阶段 | `V.ops` 的 handler | 骨架分析标出的 handler 所在文件 | 调用 `ops.*` 得到的结果 |
|---|---|---|---|
| Lowering | `MockHandler`（默认 handler） | `lowering.py` | 占位字符串 `"ops.add(a, b)"` |
| 代码生成 | `KernelFormatterHandler` | `codegen/` | 生成的代码，如 `tmp3 = tmp1 + tmp2` |
| 依赖分析 | `RecordLoadStore` | `dependencies.py` | `ops.load("buf0", idx)` 这样的调用被记录为依赖关系 |
| 类型传播 | `DtypePropagationOpsHandler` | `dtype_propagation.py` | 推断出的结果 dtype |

#### Lowering 阶段的 inlining

Lowering 阶段还有一个与融合相关的行为，就是 inlining（内联）。PyTorch 2 论文 Table 4 的消融实验表明它对性能有很大的影响。inlining 发生在 Lowering 阶段（`graph.py` 和 `lowering.py`），它把 pointwise kernel 的函数体复制到消费者里，避免中间结果物化。`make_pointwise()` 创建一个 `Pointwise` IR 节点时，节点的 `inner_fn` 是一个闭包；后面的消费者通过 `make_loader()` 拿到这个闭包，组合进自己的 `inner_fn`，这就是 inlining。只有某个条件触发 `realize()` 时，计算才物化成 `ComputedBuffer`，inlining 链到此结束。

inlining 不能省略。分解（decomposition）会把大算子拆成很多小算子，如果不通过 inlining 把它们重新接起来，每个小算子都会变成一次独立的 kernel launch。消融实验显示，去掉 inlining 和 fusion 之后，推理从 1.91x 加速变成 0.80x 的减速；论文 Table 4 中另一个数据是，只去掉 inlining 一项时，推理的加速比下降 0.33。

与本章内容相关的材料是 PyTorch 2 论文（ASPLOS 2024，*PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*）的第 4.2 节（Decomposition）和第 4.3 节（Loop-Level IR），以及 dev-discuss 上的 TorchInductor 设计帖（#747）和 Inductor 文件结构讨论（#1860）。

## 7.2 GraphLowering 作为 FX Interpreter

### GraphLowering 的继承关系

`GraphLowering`（`torch/_inductor/graph.py:356`）继承自 `torch.fx.Interpreter`，这是 `torch.fx` 库提供的解释执行 FX 图的工具类。`Interpreter` 基类提供 `run()` 方法遍历图中的所有节点，并对每种节点类型调用对应的处理方法；`GraphLowering` 重写这些方法来实现 lowering 逻辑。

```mermaid
classDiagram
    class fxInterpreter {
        +run()
        +placeholder()
        +call_function()
        +get_attr()
        +output()
    }

    class GraphLowering {
        +graph_inputs: dict
        +graph_outputs: list
        +buffers: list
        +operations: list
        +run(*args)
        +placeholder(target, args, kwargs)
        +call_function(target, args, kwargs)
        +get_attr(target, args, kwargs)
        +output(target, args, kwargs)
        +finalize()
        +register_buffer(buffer)
        +register_operation(op)
    }

    fxInterpreter <|-- GraphLowering

    class lowerings_dict {
        <<global dict>>
        +aten_add: add_lowering_fn
        +aten_mul: mul_lowering_fn
        +aten_cat: cat_lowering_fn
    }

    GraphLowering --> lowerings_dict : lookup
```

从编译器看，`GraphLowering` 是前端到中端的桥梁：它接收 TorchDynamo 和 AOTAutograd 产出的 FX 图（`torch.fx.Graph`），逐节点解释执行，把每个 FX 节点翻译成 Inductor 自己的中间表示（`Buffer`、`TensorBox`、`Pointwise` 等 IR 对象），最后得到一个填充了 IR 信息的图结构，交给调度器和代码生成器使用。

### torch.fx.Interpreter 的工作方式

`torch.fx.Interpreter` 的 `run()` 方法按拓扑顺序遍历 FX 图中的每个节点（`torch.fx.Node`），根据节点类型调用对应的虚方法：

| FX 节点类型 | 对应方法 | 语义 |
|---|---|---|
| `placeholder` | `placeholder()` | 函数输入参数 |
| `get_attr` | `get_attr()` | 模块属性（权重、常量） |
| `call_function` | `call_function()` | 函数调用（如 `aten.add`） |
| `call_method` | `call_method()` | 方法调用（如 `x.sum()`） |
| `call_module` | `call_module()` | 模块调用（如 `nn.Linear`） |
| `output` | `output()` | 函数输出 |

`GraphLowering` 覆写其中的关键方法，把每个 FX 节点的语义翻译为 Inductor IR：

```
FX Graph                    GraphLowering 方法           Inductor IR
─────────                   ──────────────────           ──────────
placeholder(x)        →     placeholder()          →    InputBuffer("x")
                                               wrapped in TensorBox(StorageBox(...))
call_function(add)    →     call_function()        →    ComputedBuffer with Pointwise IR
call_function(matmul) →     call_function()        →    ComputedBuffer with template IR
output(relu)          →     output()               →    标记 graph_outputs
```

图中 `add` 这类逐元素操作的结果，在被 realize 之前只是 `TensorBox(StorageBox(Pointwise(...)))`，到 realize 时才包成带名字的 `ComputedBuffer`（见 7.7 节）。

这种分工把图遍历的流程控制留给了 FX Interpreter 框架，`GraphLowering` 只需要关心"遇到每个节点时做什么"。这是访问者模式（visitor pattern）的做法：把数据结构（FX Graph）和对它的操作（lowering 逻辑）解耦。

### `__init__` 的参数和它承载的编译上下文

`GraphLowering.__init__()` 的参数列表如下：

```python
def __init__(
    self,
    gm: torch.fx.GraphModule,        # 输入：FX GraphModule
    example_inputs=None,             # 示例输入（用于 shape 推断）
    shape_env=None,                  # 符号形状环境
    graph_id=None,                   # 图编号
    cpp_wrapper=False,               # 是否使用 C++ wrapper
    aot_mode=False,                  # AOT 模式
    layout_opt=None,                 # 布局优化开关
    is_const_graph=False,            # 是否为常量子图
    const_module=None,               # 常量子图的编译结果
    ...
):
```

实例里最重要的数据结构分为三组。

图输入的管理：

```python
self.graph_input_names: list[str] = []                          # 输入名称有序列表
self.graph_inputs: dict[str, Union[TensorBox, ...]] = {}        # 名称 → IR 节点映射
self.graph_inputs_original: dict[str, InputBuffer] = {}         # 名称 → 原始 InputBuffer
```

`graph_inputs` 存放每个 placeholder 对应的 IR 节点，通常是 `TensorBox(StorageBox(InputBuffer(...)))`。`graph_input_names` 保持输入的原始顺序，后面的 wrapper 代码生成要用到这个顺序。`graph_inputs_original` 保存未被修改的原始 `InputBuffer` 引用，用来检测输入有没有被原地修改。

IR 节点的集合：

```python
self.buffers: list[ir.Buffer] = []           # 所有 Buffer（输入 + 计算 + 常量）
self.operations: list[ir.Operation] = []     # 所有操作节点
self.graph_outputs: list[ir.IRNode]          # 输出 IR 节点列表
```

`buffers` 是 Inductor IR 的核心容器，每降低一个算子，产生的 `ComputedBuffer`、`ConstantBuffer` 等都会注册到这个列表。`operations` 记录所有计算操作（包括 `FallbackKernel` 这类外部操作），供调度器使用。`graph_outputs` 在 `output()` 方法中填充，标记哪些 Buffer 是最终输出。

名称的映射：

```python
self.name_to_buffer: dict[str, ir.Buffer] = {}            # buffer 名称 → Buffer 对象
self.name_to_users: defaultdict[str, list[ir.IRNode]]     # buffer 名称 → 消费者列表
self.name_to_op: dict[str, ir.Operation] = {}             # 操作名称 → Operation 对象
```

这三张映射表支撑后面的依赖分析、融合决策和缓冲区复用。除此之外，`GraphLowering` 还持有 `constants: dict[str, Tensor]`（常量）和 `sizevars: SizeVarAllocator`（符号变量分配器）。

### `run()`：Lowering 的入口

```python
# GraphLowering.run()
def run(self, *args):
    with dynamo_timed("GraphLowering.run"):
        return super().run(*args)  # 调用 Interpreter.run()
```

`run()` 直接调用父类 `Interpreter.run()`，由它按拓扑顺序遍历图中的每个节点，并根据节点类型调用对应的处理方法。Lowering 以及它前后的调用关系如下：

```
compile_fx.py:1473  GraphLowering(gm, example_inputs, ...)
    │  ← FX 优化（Phase 2）已完成，FX Graph 已标准化
    │
    ▼
compile_fx.py:1503-1508
    with V.set_graph_handler(graph), V.set_extern_kernel_nodes([]):
        graph.run(*example_inputs)
        │  ← 核心入口：逐节点执行 FX Graph，翻译为 IR
        │
        ├── graph.py:1049  GraphLowering.run(*args)
        │       └── super().run(*args)  ← torch.fx.Interpreter.run()
        │           │
        │           └── [遍历所有 FX Node]
        │               │
        │               ├── placeholder 节点 → graph.py:1209  placeholder()
        │               │       └── 创建 InputBuffer → 包装为 TensorBox
        │               │
        │               ├── get_attr 节点 → graph.py:1486  get_attr()
        │               │       └── 常量处理（小常量内联、大常量注册为 buffer）
        │               │
        │               ├── call_function 节点 → graph.py:1774  run_node()
        │               │       │
        │               │       └── graph.py:1319  call_function(target, args, kwargs)
        │               │           │
        │               │           ├── 检查 lowerings[target] 是否存在
        │               │           ├── 不存在 → make_fallback() 创建 fallback kernel
        │               │           ├── 应用布局约束（layout_constraints）
        │               │           ├── 优先尝试 user_lowerings[target]
        │               │           └── 调用 lowerings[target](*args, **kwargs)
        │               │               │
        │               │               ├── [简单算子] lowering.py:668  make_pointwise()
        │               │               │       └── ir.py:1105  Pointwise.create()
        │               │               │           └── 返回 TensorBox(StorageBox(Pointwise))
        │               │               │
        │               │               ├── [规约算子] lowering.py:6644  make_reduction()
        │               │               │       └── ir.py:1255  Reduction.create()
        │               │               │           └── 返回 TensorBox(StorageBox(Reduction))
        │               │               │
        │               │               └── [复杂算子] lowering.py:2506  make_fallback()
        │               │                       └── ir.py:6181  FallbackKernel.create()
        │               │                           └── 返回包装后的 ATen 调用
        │               │
        │               └── output 节点 → graph.py:1547  output()
        │                       └── 收集 graph_outputs，realize 所有输入
        │
        ▼ graph.run() 完成
        │  此时所有 FX Node 已翻译为 IR
        │  graph.operations 和 graph.buffers 已填充
        │
        ▼ compile_fx.py:1535
        compiled_fn = graph.compile_to_module()
            │
            ├── graph.py:2546  codegen()
            │       ├── _update_scheduler()  ← 创建 Scheduler
            │       ├── scheduler.codegen()   ← IR → Triton/C++ 代码
            │       └── wrapper_code.generate() ← 生成 wrapper
            │
            └── 返回 CompiledFxGraph
```

`graph.run()` 结束时，所有 FX 节点已经翻译成 IR，`graph.operations` 和 `graph.buffers` 已经填充；随后 `graph.compile_to_module()` 创建调度器、生成代码和 wrapper。

### `V.graph` 的安装与生命周期

`GraphLowering` 通过 Virtualized 机制与全局上下文 `V.graph` 绑定。`Virtualized<T>` 基于 `threading.local()` 实现动态作用域，它的内部机制见 [04-基础设施-Virtualized与Handler协议](04-基础设施-Virtualized与Handler协议.md)。`V` 提供三个入口：`V.ops`、`V.graph`、`V.kernel`，分别返回当前安装的操作处理器、当前的 `GraphLowering` 和当前的 `Kernel` 对象；`V.set_ops_handler(handler)` 和 `V.set_graph_handler(graph)` 用来替换它们，并返回 context manager。

```python
# compile_fx.py:1503-1508
with V.set_graph_handler(graph), V.set_extern_kernel_nodes([]):
    graph.run(*example_inputs)
```

`V.set_graph_handler(graph)` 的底层实现（核心类剖析给出的位置是 `virtualized.py` 第 125 行）通过线程局部变量把 `graph` 设成全局可访问的 `V.graph`：

```python
def _set_handler(self, value):
    prior = self._get_handler(False)
    setattr(threadlocal, self._key, value)
    # 返回 context manager，退出时恢复 prior
```

在 `with V.set_graph_handler(graph):` 代码块内部，任何代码都可以通过 `V.graph` 访问当前的 `GraphLowering` 实例。lowering 函数里大量使用这种访问：

```python
# lowering 函数中典型的 V.graph 访问
device = V.graph.current_node.meta["val"].device
sizes = V.graph.sizevars.guard_equals(x, y)
```

`V.graph` 的生命周期与 `GraphLowering` 实例一致，分为四个阶段：

| 阶段 | 状态 |
|---|---|
| 创建 | `GraphLowering.__init__()` 被调用，实例已存在，但尚未安装到 `V.graph` |
| 安装 | `V.set_graph_handler(graph)` 被调用，实例成为当前活跃的 `V.graph` |
| 活跃 | 在 `with` 块内部，`V.graph` 指向此实例，贯穿 lowering、调度、代码生成 |
| 卸载 | `with` 块退出时，`V.graph` 恢复为先前的值 |

### GraphLowering 的两次实例化

`GraphLowering` 在编译过程中会被实例化两次，这体现在 `compile_fx_inner()`（`torch/_inductor/compile_fx.py` 第 707 行，核心类剖析给出的行号）里。

第一次是 Phase 0，即常量折叠子图，只在 AOT（ahead-of-time）模式并且启用了运行时常量折叠时触发：

```python
# compile_fx.py, 约 1316-1346 行
if aot_mode and config.aot_inductor.use_runtime_constant_folding:
    const_gm, const_output_index = split_const_gm(gm, ...)

    const_graph = GraphLowering(
        const_gm,
        is_const_graph=True,          # 标记为常量子图
        ...
    )
    with V.set_graph_handler(const_graph):
        const_graph.run()
        const_wrapper_code, const_kernel_code = const_graph.codegen_with_cpp_wrapper()
```

Phase 0 把原始 FX 图中可以常量折叠的子图（`const_gm`）分离出来，对这个子图单独做 lowering 和代码生成，编译结果（`const_wrapper_code`、`const_kernel_code`）被传给 Phase 1 的主图。Phase 0 的生命周期很短，它在 `compile_fx_inner` 内部创建、运行、生成代码之后就被销毁，它的编译产物（常量值、kernel 代码）通过 `const_module` 参数传给 Phase 1。

第二次是 Phase 1，即主计算图：

```python
# compile_fx.py, 约 1348-1377 行
graph = GraphLowering(
    gm,                               # 完整的计算图
    example_inputs=example_inputs,
    const_module=const_graph,         # Phase 0 的结果
    ...
)
with V.set_graph_handler(graph):
    graph.run(*example_inputs)
```

Phase 1 处理完整的 FX 图，贯穿编译的整个生命周期。`V.set_graph_handler(graph)` 把这个实例设为 `V.graph`，后面的所有阶段都通过 `V.graph` 访问 lowering 产出的 IR 数据。

把常量子图单独编译，是因为常量折叠是一个独立的优化 pass，不应当和主图的 lowering 逻辑混在一起。

## 7.3 输入、常量和输出三类节点的翻译

### `placeholder()`：输入节点

`placeholder()`（`graph.py:1209`）是 `GraphLowering` 遍历 FX 图时第一个被调用的方法，它把 FX 图中的输入参数翻译成 Inductor 的 `InputBuffer`。下面的代码合并了核心类剖析和骨架分析给出的两个版本：

```python
def placeholder(self, target, args, kwargs):
    self.placeholder_idx += 1
    example = super().placeholder(target, args, kwargs)  # 从 example_inputs 获取示例值
    target = self.qualify_name(target)                   # 限定名称（如 "arg0_1"）
    ...
    # SymType（符号整数/浮点数）→ 直接转为 SymPy 表达式
    if isinstance(example, SymTypes):
        expr = example.node.expr  # SymPy 表达式
        self.graph_inputs[target] = expr
        self.graph_input_names.append(target)
        return expr

    # 标量（int/bool/float）→ SymPy 常量
    elif isinstance(example, (int, bool, float)):
        self.graph_inputs[target] = sympy.sympify(example)
        self.graph_input_names.append(target)
        return sympy.sympify(example)

    # 张量 → 创建 InputBuffer + TensorBox 包装
    assert isinstance(example, torch.Tensor)
    if not example._has_symbolic_sizes_strides:
        sizes, strides = self.static_sizes_strides(example)   # 固定形状
    else:
        sizes, strides = self.symbolic_sizes_strides(example) # 符号形状

    # 区分普通输入和捐赠（donate）的 backward 输入
    if self.is_backward and self.placeholder_idx in self.bw_donated_idxs:
        tensor = TensorBox.create(DonatedBuffer(
            name=target,
            layout=FixedLayout(example.device, example.dtype, sizes, strides),
        ))
    else:
        tensor = TensorBox.create(InputBuffer(
            name=target,
            layout=FixedLayout(example.device, example.dtype, sizes, strides),
        ))

    self.graph_inputs[target] = tensor
    self.graph_input_names.append(target)
    self.graph_inputs_original[target] = tensor.data.data
    return tensor
```

`placeholder` 节点代表函数的输入参数。这个方法不做任何计算，只相当于函数参数声明：在符号表里注册一个名字，并绑定它的类型信息（shape、dtype、device、stride）。对张量输入，它依次做四件事：从 `example_inputs` 取到输入的 `FakeTensor` 作为示例值，其中包含 shape、dtype、device 等元信息；用这些元信息创建 `InputBuffer`，表示一个外部输入的缓冲区；用 `FixedLayout` 包装输入的布局信息（size 和 stride）；把 `InputBuffer` 包在 `StorageBox` 和 `TensorBox` 里返回。这一步建立了 Inductor IR 与外部数据的接口。

产出的 IR 结构是一个三层嵌套：

```
TensorBox(                    # 引用语义层：支持视图操作和延迟求值
  StorageBox(                 # 存储层：管理底层 Buffer 的生命周期
    InputBuffer(              # 数据层：表示一个外部输入的不可变缓冲区
      name='arg0_1',
      layout=FixedLayout(     # 布局：描述内存中的物理排布
        'cuda:0',
        torch.float32,
        size=[32, 512, 1024],
        stride=[524288, 1024, 1]
      )
    )
  )
)
```

几点说明：

- 输入使用 `FixedLayout`，因为输入是外部提供的张量，它的布局不能修改。
- 形状是符号的时候，`symbolic_sizes_strides()` 提取出 SymPy 变量（如 `s0`、`s1`）；形状固定的时候用 `static_sizes_strides()`。
- `DonatedBuffer` 用于 backward 图中可以被复用的输入，这是为原地复用做的安排。
- 除张量之外，`placeholder()` 还处理几种特殊输入：符号形状输入（`SymTypes`）、标量输入（`int`/`bool`/`float`）、TorchBind 对象。这也是 `graph_inputs` 的值类型写成 `Union[TensorBox, ...]` 的原因。

经过这一步，一个 FX 节点变成了一个 IR `InputBuffer`，也就是一个命名的存储单元；它带上了精确的符号形状信息（SymPy 变量）和固定的内存布局（`FixedLayout`，stride 已经确定）。输入是后面的计算的数据源。

### `get_attr()`：常量节点

`get_attr` 节点代表对模块属性的访问，例如模型的权重参数：

```python
# GraphLowering.get_attr()
def get_attr(self, target, args, kwargs):
    value = getattr_recursive(self.module, target)

    if isinstance(value, torch.Tensor):
        # 标量常量直接返回 ir.Constant
        if value.shape == ():
            return Constant(value=value.item(), dtype=value.dtype, device=value.device)
        # 小张量常量内联
        if self.can_inline_constant(value):
            return tensor(value.tolist(), dtype=value.dtype, device=value.device)
        # 大张量常量注册为常量缓冲区
        return self.add_tensor_constant(value, target)
```

处理策略按张量的大小分成三种：

| 常量 | 处理 | 原因 |
|---|---|---|
| 标量（0 维） | 直接创建 `ir.Constant` | 原文未说明 |
| 小张量（编译器视角写作"1 维且 size <= 8"，骨架分析写作 `shape == (1,) and size <= 8`） | 满足 `can_inline_constant` 时，用 `tensor(value.tolist(), ...)` 内联成常量列表，在 IR 里直接表示为字面值 | 避免为小常量分配 buffer |
| 大张量 | 通过 `add_tensor_constant` 注册为常量缓冲区（`ConstantBuffer` 或 `ShapeAsConstantBuffer`） | 大常量需要独立的内存分配 |

### `output()`：收集输出

`output()`（`graph.py:1547`）在 FX Interpreter 遍历到 `output` 节点时被调用，是遍历的最后一个节点。`output` 节点标记了图的结束。

```python
def output(self, target, args, kwargs):
    result = super().output(target, args, kwargs)
    ...
    result = [ir.ExternKernel.realize_input(x) for x in result]
    ...
    self.graph_outputs = result_correct_strides

    # 检查输入突变：如果某个输入在计算过程中被修改了，
    # 需要将其最终值写回原始的 InputBuffer
    for name, value in self.graph_inputs.items():
        if isinstance(value, TensorBox):
            value.realize()  # 强制物化
            ...
            if not isinstance(value, InputBuffer) or value.get_name() != name:
                # 输入被突变了，需要生成 copy-back 操作
                ir.MutationLayoutSHOULDREMOVE.realize_into(
                    value, self.graph_inputs_original[name]
                )

    self.finalize()  # 为所有 buffer 决定最终布局
```

`output()` 依次做四件事。

第一，输出标记。所有输出经过 `ir.ExternKernel.realize_input` 被强制物化，也就是把 lazy 的 IR 节点变成实际的 buffer，然后存入 `self.graph_outputs`。后面的调度器和代码生成器以 `graph_outputs` 为根节点做反向依赖分析。

第二，步幅匹配。输出的 stride 要与 eager 模式一致，否则用户会因为使用 `torch.compile()` 而得到内存布局不同的结果。

第三，检测输入的原地修改（in-place mutation）。方法遍历 `graph_inputs`，对每个 `TensorBox` 强制 realize；如果这个值已经不是原来那个 `InputBuffer`，或者名字变了，说明输入在计算过程中被原地修改过，这时调用 `ir.MutationLayoutSHOULDREMOVE.realize_into` 生成额外的 copy 操作，把修改后的值写回 `graph_inputs_original` 里保存的原始 `InputBuffer`。

第四，调用 `self.finalize()`，为所有 Buffer 决定最终的内存布局。

### `finalize()`：布局决策

```python
# GraphLowering.finalize()
def finalize(self):
    for buf in self.buffers:
        buf.decide_layout()
```

`finalize()` 对 `self.buffers` 里的每个 buffer 调用 `decide_layout()`，决定它最终的内存布局（contiguous 还是 channels-last 等）。这是 Lowering 的最后一步。到这一步，所有 buffer 的布局由 `FlexibleLayout` 冻结为 `FixedLayout`，stride 得以确定；完整的 IR DAG 建立起来，所有依赖关系已经确定；操作列表和缓冲区列表准备就绪，可以交给调度阶段。

Lowering 的最终产物因此是这样一张 IR 图：`graph.buffers` 是所有命名存储单元的列表，包括输入、常量和计算产生的 buffer；`graph.operations` 是所有 IR 操作的列表，包括 `ComputedBuffer` 和 `ExternKernel`；`graph.graph_outputs` 标明哪些是输出。这张图带有完整的依赖信息和布局决策，后面的调度器在它上面做融合和内存规划。未 realize 的计算仍然以闭包的形式留在各自的 IR 节点里。

## 7.4 `call_function`：查表与分发

`call_function()`（`graph.py:1319`）是整个 Lowering 过程的调度枢纽。FX Interpreter 遍历到一个 `call_function` 节点时调用它，由它完成从 FX 操作到 Inductor IR 的翻译。传入的 `args` 和 `kwargs` 里的值此时已经是前面节点翻译出来的 IR 节点。

```python
def call_function(self, target, args, kwargs):
    # Step 1: getitem 特殊处理——直接返回 Python 原生操作
    if target is operator.getitem and isinstance(args[0], (list, tuple, dict)):
        return super().call_function(target, args, kwargs)

    # Step 2: 模式匹配注册的 passthrough lowering
    if hasattr(target, "_inductor_lowering_function"):
        return target(*args, **kwargs)

    # Step 3: 缺失 lowering → 创建 fallback 或报错
    if target not in lowerings:
        assert isinstance(target, torch._ops.OpOverload)
        base_name = target.name().split(".")[0]

        if base_name in FALLBACK_ALLOW_LIST:
            make_fallback(target, warn=False, get_decomp_fn=self.get_decomp_fn,
                          override_decomp=True)
        elif config.implicit_fallbacks:
            # 决定布局约束
            tag = get_layout_constraint_tag(target, with_default=False)
            decided_constraint = tag_to_layout_constraint(default_tag)
            make_fallback(target, layout_constraint=decided_constraint,
                          get_decomp_fn=self.get_decomp_fn)
        elif get_decompositions([target]):
            raise MissingOperatorWithDecomp(target, args, kwargs)
        else:
            raise MissingOperatorWithoutDecomp(target, args, kwargs)

    # Step 4: 应用布局约束（如 require_contiguous）
    layout_constraints = maybe_layout_constraints(target)
    if layout_constraints:
        args, kwargs = constrain_to_fake_tensors(args, kwargs, fake_args, fake_kwargs)

    # Step 5: 执行 lowering —— 优先级：user_lowerings > lowerings
    try:
        out = None
        if target in user_lowerings and target not in V.active_user_lowering_ops:
            out = user_lowerings[target](*args, **kwargs)

        if out is None:
            if target in lowerings:
                out = lowerings[target](*args, **kwargs)
            else:
                out = fallback_handler(target, add_to_fallback_set=False)(*args, **kwargs)
    except Exception as e:
        raise LoweringException(e, target, args, kwargs) from None

    # Step 6: 传播 mutation（如果布局约束创建了副本）
    if layout_constraints:
        self.propagate_mutation(n, old_args, old_kwargs, args, kwargs)

    return out
```

各步的含义如下。

第一步处理 `operator.getitem`。当 `target` 是 `operator.getitem`、并且第一个参数是 list、tuple 或 dict 时，操作直接交给父类处理。这是 Python 的原生操作，例如从前一个节点的多个返回值里取出一个。

第二步处理模式匹配注册的 passthrough lowering。带 `_inductor_lowering_function` 属性的 `target` 直接被调用。

第三步处理没有注册 lowering 的算子。`target` 不在 `lowerings` 中时，分四种情况：

- 算子的基名（`target.name().split(".")[0]`）在 `FALLBACK_ALLOW_LIST` 中：调用 `make_fallback(target, warn=False, override_decomp=True)`，把它注册为 fallback。`override_decomp=True` 表示即使这个算子有分解也使用 fallback。
- `config.implicit_fallbacks` 为 True：先用 `get_layout_constraint_tag` 取得布局约束的标签，再用 `tag_to_layout_constraint` 转成具体的约束，然后调用 `make_fallback` 注册。这是隐式 fallback。
- 这个算子有分解规则（`get_decompositions([target])` 非空）：抛出 `MissingOperatorWithDecomp`，错误信息提示用户启用分解。
- 以上都不是：抛出 `MissingOperatorWithoutDecomp`。

两种异常都会中断编译过程。

第四步应用布局约束。`maybe_layout_constraints(target)` 返回非空时，说明这个算子要求输入是 contiguous 或某种特定的布局；`constrain_to_fake_tensors()` 通过比较 FakeTensor 的 shape 和 stride，确保传入的 IR 节点满足约束。

第五步执行 lowering。查找的优先级是 `user_lowerings`、`lowerings`、`fallback_handler`：`target` 在 `user_lowerings` 里（并且不在 `V.active_user_lowering_ops` 里）时先调用用户注册的函数；它返回 `None` 或者不存在时，调用 `lowerings[target](*args, **kwargs)`；两者都没有时，用 `fallback_handler(target, add_to_fallback_set=False)` 构造一个 fallback。这一过程中的任何异常都被包装成 `LoweringException(e, target, args, kwargs)` 重新抛出。

第六步传播原地修改。如果布局约束为输入创建了副本，调用 `self.propagate_mutation(...)`，把对副本的原地修改传回原来的参数。

`call_function` 里各步所在的行号范围如下：

```
graph.py:1319  call_function(target, args, kwargs)
    │
    ├── Step 1: getitem 特殊处理 (L1320-1321)
    │   if target is operator.getitem:
    │       return super().call_function(...)
    │
    ├── Step 2: 模式匹配 Lowering (L1323-1328)
    │   if hasattr(target, "_inductor_lowering_function"):
    │       return target(*args, **kwargs)
    │
    ├── Step 3: 缺失 Lowering 处理 (L1330-1391)
    │   if target not in lowerings:
    │       ├── FALLBACK_ALLOW_LIST → make_fallback(warn=False)
    │       ├── config.implicit_fallbacks → make_fallback()
    │       └── 否则 → raise MissingOperatorWith/WithoutDecomp
    │
    ├── Step 4: 应用布局约束 (L1393-1427)
    │   if layout_constraints:
    │       args, kwargs = constrain_to_fake_tensors(args, kwargs, ...)
    │
    ├── Step 5: 执行 Lowering (L1429-1462)
    │   ├── 优先: user_lowerings[target](*args, **kwargs)
    │   └── 兜底: lowerings[target](*args, **kwargs)
    │
    └── Step 6: 传播 mutation (L1458-1462)
        if layout_constraints:
            self.propagate_mutation(n, old_args, old_kwargs, args, kwargs)
```

`call_function` 自身不做任何 IR 构建工作，它是一个分发器，翻译的逻辑分成两级。第一级分发由 `call_function` 完成：根据 `target`（ATen 算子的类型）在 `lowerings` 字典里查找对应的 lowering 函数。第二级分发发生在 lowering 函数内部：根据输入 IR 节点的类型和属性，构建具体的 IR 结构（`Pointwise`、`Reduction`、`FallbackKernel` 等）。所有 lowering 函数共享的查找逻辑集中在 `call_function` 一处，而每个算子的 IR 构建逻辑各自写在它的 lowering 函数里。

`call_function` 是由 `run_node()`（`graph.py:1774`）调用的。`run_node` 在 `call_function` 返回之后还做一轮后处理，其中包含 inlining 的决策，见 7.7 节。

## 7.5 Lowering 函数的注册

### `lowerings` 注册表

Lowering 针对的是 ATen 算子，而不是 Python 层面的 `torch.add` 这类高级 API。ATen 是 PyTorch 的底层张量计算库，算子集合相对稳定，这带来三点好处：lowering 规则不需要随着 Python API 的变化而频繁更新；ATen 的算子语义定义明确，便于精确翻译；不同前端（Dynamo、AOTAutograd）最终都产生 ATen 级别的 FX 图。

`torch/_inductor/lowering.py` 中维护着三个全局对象：

```
lowerings: dict[Union[Callable, str], Callable] = {}    # 主注册表
user_lowerings: dict[OpOverload, Callable]              # 用户扩展点
fallbacks: set[OpOverload]                              # fallback 算子集合
```

`lowerings` 是一个全局字典，键是 ATen 算子（`torch.ops.aten.xxx`），值是对应的 lowering 函数。`GraphLowering.call_function()` 要翻译一个 FX 节点时，先在这个字典里查找：`out = lowerings[target](*args, **kwargs)`。

三份原文对 `lowerings` 类型标注的写法不同。上面的代码块采用的是核心类剖析的写法；编译器视角写作 `lowerings: dict[Callable, Callable] = {}`，骨架分析写作 `lowerings: dict[OpOverload, Callable]`。

把 Lowering 层和传统编译器的各个阶段对应起来，`lowerings` 字典相当于"语义规则表"，它定义了每种 ATen 算子怎样被翻译为 Inductor IR：

```
传统编译器                     Inductor Lowering
───────────                   ─────────────────
源代码                        FX Graph (aten 算子序列)
  ↓                             ↓
词法/语法分析                  GraphLowering.run() 遍历 FX 节点
  ↓                             ↓
语义分析                       call_function() 查找 lowerings 字典
  ↓                             ↓
IR 生成                        lowering 函数构建 TensorBox/Buffer IR
  ↓                             ↓
IR 节点集合                    V.graph.buffers + V.graph.operations
```

这套做法是注册表模式（registry pattern）：

1. 维护一个全局的注册表（字典），把源语言中的每个操作映射到对应的翻译函数。
2. 需要翻译某个操作时，在注册表中查找对应的翻译函数并调用。
3. 新操作的翻译规则可以通过注册机制动态添加。

```
注册表 = {
    aten.add  -> add_lowering_fn,
    aten.mul  -> mul_lowering_fn,
    aten.cat  -> cat_lowering_fn,
    ...
}

翻译流程：
    输入: aten.add(a, b)
    查找: 注册表[aten.add] -> add_lowering_fn
    调用: add_lowering_fn(a, b) -> TensorBox(StorageBox(Pointwise(...)))
```

这种做法遵循开放封闭原则（open-closed principle）：添加新算子的 lowering 只需要注册一个新函数，不需要修改翻译框架本身。

### `register_lowering`：注册装饰器

向 `lowerings` 字典注册 lowering 函数的主要方式是 `register_lowering` 装饰器（`lowering.py:528`）。它是一个装饰器工厂，返回 `functools.partial`，最终由 `_register_lowering` 完成实际的注册：

```python
def register_lowering(
    aten_fn,
    broadcast=False,
    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
    convert_input_to_bool=False,
    lowering_dict=lowerings,
):
    return functools.partial(
        _register_lowering,
        aten_fn,
        broadcast=broadcast,
        type_promotion_kind=type_promotion_kind,
        ...
    )
```

```python
def _register_lowering(aten_fn, decomp_fn, broadcast, type_promotion_kind, ...):
    @functools.wraps(decomp_fn)
    def wrapped(*args, **kwargs):
        # 参数预处理：类型提升、广播、bool 转换
        args, kwargs = transform_args(
            args, kwargs, broadcast, type_promotion_kind, convert_input_to_bool
        )
        out = decomp_fn(*args, **kwargs)   # 调用实际的 lowering 函数
        validate_ir(out)                    # IR 合法性校验
        return out

    aten_fn = get_overloads(aten_fn)        # 获取所有重载版本
    lowering_dict.update(dict.fromkeys(aten_fn, wrapped))  # 注册
    return wrapped
```

用法如下：

```python
@register_lowering(aten.add, broadcast=True)
def add_lowering(...):
    ...  # 构造 Pointwise IR
```

这里有三个设计要点。

第一，包装层。注册到字典里的是 `wrapped`，而不是 lowering 函数本身。`wrapped` 在调用实际的 lowering 函数之前，用 `transform_args` 做参数预处理（类型提升、广播、bool 转换）；在调用之后，用 `validate_ir` 做 IR 校验。所有 lowering 函数共享的预处理和后处理逻辑因此集中在一处，这是一种处理横切关注点（cross-cutting concern）的模式。

第二，重载支持。`get_overloads(aten_fn)` 处理 ATen 算子的多重重载。例如 `aten.add` 可能同时有 `aten.add.Tensor` 和 `aten.add.Scalar` 两个重载，`register_lowering` 会把它们全部注册。`aten_fn` 也可以是一个列表，例如 `[aten.mul]` 或 `[aten.sum, prims.sum]`。

第三，注册与实现解耦。lowering 函数的作者只需要关注 IR 构建逻辑（给定输入 IR 节点，怎样构建输出 IR 节点），不需要处理类型提升这类通用逻辑。

`register_lowering` 的几个参数控制预处理的行为：`broadcast` 表示是否做广播；`type_promotion_kind` 指定类型提升策略，默认值是 `ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT`，模板 kernel 和 fallback 这类不做类型提升的 lowering 传 `None`；`convert_input_to_bool` 表示是否把输入转成 bool；`lowering_dict` 指定注册到哪个字典，默认是 `lowerings`。

Inductor 的 lowering 必须保证生成的 IR 在数值上与 eager 模式完全一致。这是 PyTorch 生态的核心约束：用户不应该因为使用了 `torch.compile()` 而得到不同的数值结果。这个约束在三处体现出来：

1. 类型提升必须与 eager 一致。这由 `register_lowering` 的 `type_promotion_kind` 参数保证，它使类型提升规则与 ATen 的行为一致。
2. FMA 精度要匹配。CUDA 上的 `add` 操作使用 FMA（fused multiply-add，融合乘加）来匹配 eager CUDA kernel 的计算精度，见 `_add_with_alpha_fma` 函数。
3. 步幅要匹配。`output()` 方法中会匹配步幅信息，确保输出的内存布局与 eager 一致。

### `ops_wrapper`：按名字取得 `ops` 上的函数

```python
def ops_wrapper(name: str) -> Callable[..., OpsValue]:
    assert isinstance(name, str), type(name)
    def fn(*args: object, **kwargs: object) -> OpsValue:
        return getattr(ops, name)(*args, **kwargs)
    return fn
```

骨架分析把这个函数的定义位置标为 `torch/_inductor/ir.py`。`ops` 是从 `virtualized.py` 导入的全局变量，它实际指向 `_ops._get_handler()`，也就是当前安装的 handler。`ops_wrapper` 返回的函数被嵌进 `inner_fn` 闭包，而 `inner_fn` 在不同阶段有不同的行为：

```python
# 在 lowering.py 中：
fn = ops_wrapper("add")       # 返回 lambda *args: ops.add(*args)
result = make_pointwise(fn)   # fn 被嵌入 inner_fn 闭包

# inner_fn 在不同阶段有不同行为：
# 编译时（默认 MockHandler）：ops.add(a, b) → "ops.add(a, b)" 字符串
# 代码生成时：ops.add(a, b) → "tmp3 = tmp1 + tmp2" Triton/C++ 代码
# 分析时：ops.add(a, b) → 记录 dtype、依赖等
```

### `register_pointwise`：逐元素操作的通用注册

大多数逐元素操作共享同一个 lowering 模式，Inductor 用 `register_pointwise` 批量注册它们：

```python
def register_pointwise(aten_fn, name=None, broadcast=True, ...):
    name = name or aten_fn.__name__
    fn = ops_wrapper(name)  # 创建 ops.xxx 的包装函数

    fn = make_pointwise(fn, ...)  # 包装为 Pointwise IR 构建器
    fn = register_lowering(aten_fn, ...)(fn)  # 注册到 lowerings 字典
    return fn
```

`register_pointwise` 做三件事：用 `make_pointwise()` 把 `ops.xxx` 包装成返回 `Pointwise` IR 的函数；用 `register_lowering()` 把结果注册到 `lowerings` 字典；处理广播和类型提升。逐元素操作的 lowering 链路是：

```
ATen 算子名称 (如 "relu")
    ↓ ops_wrapper()
ops.relu(*args) 的包装函数
    ↓ make_pointwise()
Pointwise IR 构建函数 (接收 TensorBox, 返回 TensorBox)
    ↓ register_lowering()
注册到 lowerings["aten.relu"] = wrapped_fn
```

常见的逐元素操作大都通过它注册：

```python
# lowering.py 中的注册示例
add = register_pointwise(aten.add, allow_alpha=True)
relu = register_pointwise(aten.relu)
sin = register_pointwise(aten.sin)
cos = register_pointwise(aten.cos)
exp = register_pointwise(aten.exp)
abs = register_pointwise(aten.abs)
sub = register_pointwise(aten.sub, allow_alpha=True)
mul = register_pointwise(aten.mul)
```

其中 `mul` 在源码中是用 `@register_lowering` 手写的，因为它有一个针对 bool 输入的分支（见 7.6 节）；核心类剖析在这一处把它列在 `register_pointwise` 的示例里，两处写法不一致。`relu` 用 `register_pointwise` 注册，等价于手写下面的 lowering 函数：

```python
# @register_lowering(aten.relu)
# def relu(x):
#     fn = ops_wrapper("relu")          # 创建 ops.relu 的包装
#     return make_pointwise(fn)(x)       # 构建 Pointwise IR
```

### 显式 lowering 与 fallback 两类规则

Inductor 的算子翻译策略分为两大类。

显式 lowering 是主路径，约 250 多个 ATen 算子有显式的 lowering 函数。每个函数都理解操作的语义，能按计算模式构建相应的 Inductor IR：

| 计算模式 | 例子 | 构建的 IR |
|---|---|---|
| 逐元素操作 | `add`、`relu`、`sin` | `Pointwise` IR |
| 规约操作 | `sum`、`max` | `Reduction` IR |
| 密集线性代数 | `mm`、`convolution` | 模板 kernel（template kernel）IR，在 `torch/_inductor/kernel/mm.py` 中注册 |

fallback 是另一类，约 110 多个 ATen 算子用 `make_fallback()` 注册。Inductor 不知道怎样优化这些算子，只能在运行时回退到 PyTorch 的 eager 模式执行：

```python
make_fallback(aten.cholesky_inverse)
make_fallback(aten.cholesky_solve)
make_fallback(aten._fft_r2c)
make_fallback(aten.index_reduce)
```

fallback 的原则是"编译能编译的，运行不能编译的"（compile what you can, run what you can't）。它保证 Inductor 面对不支持的算子时不会崩溃，而是回退执行；也就是说，在正确性和性能之间，先保证正确性。

### 为什么用注册表而不是继承

传统编译器（如 LLVM）通常通过继承 `Visitor` 基类并覆写 `visitXXX` 方法来处理不同的 IR 节点类型。Inductor 选择注册表（`lowerings` 字典），理由有三点：

- 可扩展：新的 lowering 可以在任何 Python 文件中添加，不需要修改 `GraphLowering` 类本身。矩阵乘法的 lowering 就定义在 `kernel/mm.py` 中，而不是在 `lowering.py` 中。
- 动态：算子可以在运行时被注册为 fallback（`implicit_fallbacks` 机制），这在静态继承中很难实现。
- 简洁：一个装饰器加一个函数就是全部，不需要定义类、继承、方法覆写这些样板代码。

lowering 函数都是普通的 Python 函数，没有使用自定义的 DSL 或代码生成工具。开发者可以使用 Python 的全部表达能力，调试时可以直接用 `pdb` 或 `print`，添加新的 lowering 规则只需要编写一个 Python 函数并注册。

## 7.6 三个工厂：`make_pointwise`、`make_reduction`、`make_fallback`

lowering 函数有几种常见的写法：逐元素操作用 `make_pointwise`，规约操作用 `make_reduction`，不能生成代码的算子用 `make_fallback`，其余的算子（如 `cat`、`mm`）写完全自定义的 IR 构造逻辑。`call_function` 查到 lowering 函数之后，按算子类型分三条路径：

```
                    ┌────────────────────────────────┐
                    │     FX Graph Node               │
                    │  target = aten.add.Tensor       │
                    │  args = [TensorBox_a, TensorBox_b] │
                    └───────────┬────────────────────┘
                                │
                    GraphLowering.call_function()
                                │
                    ┌───────────▼────────────────────┐
                    │   查找 lowerings[target]         │
                    │                                  │
                    │   优先级：                        │
                    │   1. user_lowerings[target]      │
                    │   2. lowerings[target]           │
                    │   3. make_fallback(target)       │
                    └───────────┬────────────────────┘
                                │
                ┌───────────────┼───────────────────┐
                │               │                   │
     ┌──────────▼─────┐ ┌──────▼──────────┐ ┌─────▼───────────┐
     │ make_pointwise │ │ make_reduction  │ │ make_fallback   │
     │ (lowering.py   │ │ (lowering.py    │ │ (lowering.py    │
     │  :668)         │ │  :6644)         │ │  :2506)         │
     ├────────────────┤ ├─────────────────┤ ├─────────────────┤
     │ 创建 loader    │ │ 创建规约函数    │ │ 创建            │
     │ 构造 inner_fn  │ │ Reduction.create│ │ FallbackKernel  │
     │ Pointwise      │ │ + realize()     │ │ + 布局约束      │
     │ .create()      │ │                 │ │                 │
     └───────┬────────┘ └───────┬─────────┘ └───────┬─────────┘
             │                  │                   │
             ▼                  ▼                   ▼
     ┌──────────────────────────────────────────────────────┐
     │                   TensorBox                           │
     │         (延迟求值包装，统一返回类型)                    │
     │                                                       │
     │   TensorBox(StorageBox(Pointwise))                    │
     │   TensorBox(StorageBox(ComputedBuffer(Reduction)))    │
     │   TensorBox(StorageBox(TemplateBuffer))               │
     └──────────────────────────────────────────────────────┘
```

三条路径的输入、处理和输出对比如下：

```
                    输入                       处理                         输出
                    ────                       ────                         ────
Pointwise     TensorBox args             make_pointwise(fn)           TensorBox(StorageBox(Pointwise))
              (可能含 View)              ├── promote_constants          ├── inner_fn 闭包
                                        ├── create loaders             ├── ranges = 符号形状
                                        ├── 构造 inner_fn              └── 未物化（可 inlining）
                                        └── Pointwise.create()

Reduction     TensorBox args             make_reduction(type)          TensorBox(StorageBox(ComputedBuffer(Reduction)))
              (可能含 View)              ├── _make_reduction_inner     ├── inner_fn 闭包
                                        ├── Reduction.create()         ├── ranges + reduction_ranges
                                        │   ├── 空/小 → Pointwise      └── 已 realize（必须物化）
                                        │   └── 大 → Reduction
                                        └── realize()

Fallback      TensorBox args             make_fallback(op)             TensorBox(StorageBox(TemplateBuffer/FallbackKernel))
              (必须 realize)             ├── add_needs_realized_inputs  ├── 布局约束
                                        ├── add_layout_constraint      ├── 封装 ATen 调用
                                        └── fallback_handler()         └── 外部库实现
```

### `make_pointwise`：逐元素操作的 IR 构造

`make_pointwise`（`lowering.py:668`，到 770 行）是逐元素 lowering 的核心函数，超过一半的 ATen 算子通过它翻译为 IR。它是一个高阶函数：接收一个标量操作函数 `fn`，返回一个新的函数 `inner`；`inner` 接收 `TensorBox` 输入，返回 `TensorBox` 输出。下面的代码合并了三份原文给出的简化版本：

```python
def make_pointwise(fn, override_return_dtype=None, ...):
    """Wraps a pointwise fn and returns a function representing
    the pointwise in the define-by-run IR."""

    def inner(*inputs: TensorBox, alpha=None):
        # 1. 常量提升：将标量常量包装为 IR 节点
        inputs = promote_constants(inputs, override_return_dtype)

        # 2. 处理 alpha 参数（如 add 的 alpha 参数）
        if allow_alpha and alpha is not None and alpha != 1:
            inputs = list(inputs)
            inputs[-1] = mul(inputs[-1], alpha)

        # 3. 为每个输入创建 loader 函数
        loaders = [x.make_loader() for x in inputs]
        ranges = inputs[0].get_size()  # 输出形状 = 输入形状
        dtype = override_return_dtype or inputs[0].get_dtype()

        # 4. 构造 inner_fn —— define-by-run 的核心
        def inner_fn(index):
            assert len(index) == len(ranges)
            # 每个 loader 从对应的输入 buffer 加载数据
            # fn 是 ops_wrapper(name) → 调用 ops.add / ops.mul 等
            return fn(*[load(index) for load in loaders])

        # 5. 创建 Pointwise IR 节点
        return Pointwise.create(
            device=device,
            dtype=dtype,
            inner_fn=inner_fn,  # ← 闭包：延迟求值的核心
            ranges=ranges,       # ← 符号形状
        )

    return inner
```

各步的作用如下。

常量提升（`promote_constants`）把标量常量提升为与张量相同的 dtype，并包装成 IR 节点。以 `x * 2` 为例，`promote_constants([tensor_x, Constant(2)])` 的结果是 `[tensor_x, ExpandView(Constant(2, dtype=float32), [3, 4])]`：标量 `2` 先变成 dtype 为 float32 的常量，再被 `ExpandView` 广播到 `[3, 4]`。

`alpha` 参数是 `add`、`sub` 这类算子共有的，`add(a, b, alpha=2)` 等于 `a + 2 * b`，所以 `alpha` 被乘到最后一个输入上。

接着为每个输入调用 `make_loader()` 得到一个 loader，loader 接受一个索引，返回该位置的数据。`ranges` 取第一个输入的 size，`dtype` 取 `override_return_dtype`，没有指定时取第一个输入的 dtype。

`inner_fn` 给定输出的索引，计算该位置的值。它是一个闭包，捕获了外层作用域中的 `loaders` 和 `fn`。它不执行任何计算，只描述"在某个索引处计算什么"，而不是"计算结果是什么"；要到代码生成阶段需要具体执行计算时，才会调用 `inner_fn(index)`。这种延迟求值（lazy evaluation）的设计是 Inductor IR 的核心特征之一：它把计算的描述和计算的执行分开。

`Pointwise.create()` 返回的是 `TensorBox`：`Loops.create()` 最终调用 `TensorBox.create(r)`，把 `Pointwise` 节点包装成 `TensorBox(StorageBox(Pointwise(...)))`。

这段代码里有两处与 inlining 直接相关。其一，`loaders` 是延迟求值的接口，每个 loader 接受一个索引并返回该位置的数据，IR 节点因此可以描述"对每个位置执行什么计算"，而不必立即执行。其二，`make_loader()` 返回的是生产者的 `inner_fn`：消费者调用 `x.make_loader()` 时，拿到的是生产者的计算函数，可以直接组合到自己的 `inner_fn` 中，不需要物化中间结果。此外，`fn` 通过 `V.ops` 分发：`ops_wrapper("add")` 返回 `lambda *args: ops.add(*args)`，`ops.add` 的行为取决于当前安装的 `V.ops` handler，代码生成时生成代码字符串，分析时记录依赖。

Lowering 产出的 IR 节点遵循下面的包装层次：

```
TensorBox                     # 外层：支持 in-place 操作
  └── StorageBox              # 中层：管理缓冲区名称和引用
        └── Pointwise         # 内层：描述逐元素计算
              ├── device      # 计算设备
              ├── dtype       # 数据类型
              ├── inner_fn    # 闭包：(index) -> value
              └── ranges      # 输出形状
```

对于输入张量，内层是 `InputBuffer` 而不是 `Pointwise`：

```
TensorBox
  └── StorageBox
        └── InputBuffer      # 表示外部输入的数据
              ├── name        # 输入参数名称
              └── layout      # FixedLayout(device, dtype, sizes, strides)
```

以 `add` 为例，从注册到被调用的完整链路是：

```
1. register_pointwise(aten.add) 被调用
   → fn = ops_wrapper("add")  # 即 ops.add 的包装
   → inner = make_pointwise(fn) 返回的函数
   → lowerings[aten.add] = wrapped(inner)

2. 当 GraphLowering 遇到 call_function(aten.add, (x, y)):
   → lowerings[aten.add](x, y) 被调用
   → x_loader = x.make_loader(), y_loader = y.make_loader()
   → def inner_fn(index): return ops.add(x_loader(index), y_loader(index))
   → Pointwise.create(inner_fn=inner_fn, ...)
   → 返回 TensorBox(StorageBox(Pointwise(...)))
```

（核心类剖析在最后一步写的是 `TensorBox(StorageBox(ComputedBuffer(...)))`，与它自己给出的 `make_pointwise` 代码以及 realize 的机制不符；`Pointwise` 节点在被 realize 之前不包成 `ComputedBuffer`。）

`add` 在源码中的注册是：

```python
# lowering.py:7279
add = register_pointwise(
    aten.add,
    allow_alpha=True,           # 支持 alpha 参数：add(a, b, alpha=2)
    use_fma_for_alpha=True,     # CUDA 上使用 FMA 指令
    override_fn_when_input_bool="logical_or",  # bool + bool → logical_or
)
```

三个参数的含义：`allow_alpha=True` 支持 alpha 参数，`add(a, b, alpha=2)` 即 `a + 2 * b`；`use_fma_for_alpha=True` 在 CUDA 上使用 FMA，使结果精度与 eager 一致；`override_fn_when_input_bool="logical_or"` 让两个 bool 输入的加法走 `logical_or`。`register_pointwise` 内部的调用顺序是：

```
register_pointwise(aten.add)
    → ops_wrapper("add")       → lambda *args: ops.add(*args)
    → make_pointwise(fn)        → 创建 inner 函数
    → register_lowering(aten.add)(inner)  → 注册到 lowerings 字典
```

`mul` 的 lowering（`lowering.py:7001-7008`）与 `add` 不同，它是用 `@register_lowering` 装饰器手写的：

```python
@register_lowering([aten.mul], broadcast=True)
def mul(a, b):
    both_bool = is_boolean_type(a) and is_boolean_type(b)
    if both_bool:
        return logical_and(a, b)       # 特殊情况：bool * bool -> logical_and
    else:
        fn = ops_wrapper(aten.mul.__name__)  # → ops.mul
        return make_pointwise(fn)(a, b) # 通用路径：构造 Pointwise IR
```

`mul` 不用 `register_pointwise`，因为它有一个分支逻辑：当两个输入都是布尔类型时，要把乘法映射成逻辑与操作。这种条件分支无法用 `register_pointwise` 的简单配置表达。

### `make_reduction`：规约操作的 IR 构造

规约操作（如 `sum`、`max`、`argmax`）与逐元素操作有本质区别：它们把某些维度压缩成单一值，输出的形状比输入小。`make_reduction`（`lowering.py:6644`，到 6671 行）是规约操作的 IR 构造工厂：

```python
def make_reduction(reduction_type: ReductionType, override_return_dtype=None):
    def inner(x, axis=None, keepdims=False, *, dtype=None):
        # 1. 解析规约轴：确定哪些维度被规约、哪些被保留
        kwargs = _make_reduction_inner(
            x, axis=axis, keepdims=keepdims,
            dtype=dtype, override_return_dtype=override_return_dtype,
            reduction_type=reduction_type,
        )
        # 2. 创建 Reduction IR 节点（有多种优化路径）
        result = Reduction.create(reduction_type=reduction_type, input_node=x, **kwargs)

        # 3. 规约操作立即 realize（与 Pointwise 不同）
        if isinstance(result.data.data, Reduction):
            result.realize()

        return result
    return inner
```

它与 `make_pointwise` 的区别如下：

| 维度 | Pointwise lowering | Reduction lowering |
|------|-------------------|--------------------|
| IR 节点类型 | `Pointwise` | `Reduction` |
| `inner_fn` 签名 | `(index) -> value` | `(index, reduction_index) -> value` |
| 输出形状 | 与输入相同 | 被规约的维度消失 |
| 惰性求值 | 默认不 realize | 创建后立即 `realize()` |
| 融合性 | 可与相邻 Pointwise 融合 | 作为融合边界 |

`_make_reduction_inner()` 把输入的 `axis` 参数解析成两组索引：`kept_idx` 是保留的维度，`reduced_idx` 是被规约的维度。`inner_fn` 接受两个参数，`index` 遍历保留的维度，`reduction_index` 遍历被规约的维度，函数通过索引的重组从输入中加载对应位置的值。

#### `Reduction.create()` 的多层优化

`Reduction.create()`（决策逻辑在 `ir.py:1541-1740`）根据规约维度上元素的总数选择不同的策略：

```python
@classmethod
def create(cls, device, dst_dtype, src_dtype, inner_fn,
           ranges, reduction_ranges, reduction_type, ...):
    reduction_numel = product(reduction_ranges)

    if reduction_numel == 0:
        # 空规约 → 返回常量（如 sum([]) = 0）
        return Pointwise.create(device, dst_dtype, lambda idx: zero_constant, ranges)

    if reduction_numel == 1:
        # 单元素规约 → 退化为 pointwise
        return Pointwise.create(device, dst_dtype, inner_fn_modified, ranges)

    if reduction_numel <= threshold:
        # 小规约 → 展开为 pointwise（更快，因为没有规约 kernel 的开销）
        return Pointwise.create(device, dst_dtype, unrolled_reduction_fn, ranges)

    # 大规约 → 标准 Reduction IR
    # 可能分多层：第一层规约到中间 buffer，第二层规约到最终结果
    return TensorBox.create(Reduction(device, dst_dtype, inner_fn,
                                       ranges, reduction_ranges, reduction_type))
```

| 规约大小 | 策略 | 原因 |
|----------|------|------|
| 0 | 返回常量的 `Pointwise` | 空规约的结果是确定的（如 `sum([]) = 0`） |
| 1 | 退化为 `Pointwise` | 单元素不需要规约循环 |
| 小（不超过阈值） | 展开为 `Pointwise` | 避免 kernel launch 开销 |
| 大 | 标准 `Reduction` | 需要规约循环 |
| 非常大 | 多层 `Reduction` | 并行规约：第一层做部分规约，第二层得到最终结果 |

#### 规约为什么必须 realize

规约改变了张量的形状（如 `[B, N, D]` 变成 `[B, D]`），它的输出需要一个新的、更小的 buffer。与 pointwise 不同，规约不能简单地通过闭包组合，它需要独立的存储空间。所以 `make_reduction` 在 `Reduction.create()` 返回的结果确实是 `Reduction` 节点时，立即调用 `result.realize()` 把它物化成 `ComputedBuffer`；退化成 `Pointwise` 的那几种情况不受影响。相比逐元素 lowering，规约 lowering 产出的 IR 带上了分块策略（多层规约的优化）和规约提示（`ReductionHint`）。规约是对性能影响很大的操作，所以它有专门的 IR 表示和相应的优化。

规约操作通过 `register_lowering` 装饰器注册，函数内部调用 `make_reduction`。最简单的形式是：

```python
# 例如 sum 的注册
sum_ = make_reduction("sum")
register_lowering(aten.sum)(sum_)
```

源码中 `sum` 的实际写法（`lowering.py:7096-7104`）多了一个对结果类型的处理：

```python
@register_lowering([aten.sum, prims.sum])
def sum_(x, axis=None, keepdims=False, *, dtype=None):
    if (is_integer_dtype(x.get_dtype()) or is_boolean_dtype(x.get_dtype())) and dtype is None:
        dtype = torch.int64
    fn = make_reduction("sum", override_return_dtype=dtype)
    return fn(x, axis, keepdims, dtype=dtype)
```

输入是整数或 bool 类型、并且没有指定 `dtype` 时，结果类型是 `torch.int64`。

有些操作需要先规约再计算，例如 `mean = sum / count`、`var = sum((x - mean)^2) / (n - correction)`。这类高阶规约通过组合多个 lowering 函数实现，而不是一次 `make_reduction` 调用。

#### 直接调用 `Reduction.create()` 的例子：`avg_pool2d`

`avg_pool2d` 没有用 `make_reduction`，而是自己写 `inner_fn` 并直接调用 `Reduction.create()`（`lowering.py:6688-6703` 和 `6036-6135`）：

```python
@register_lowering(aten.avg_pool2d, type_promotion_kind=None)
def avg_pool2d(x, kernel_size, stride=(), padding=0, ceil_mode=False, ...):
    return _avg_poolnd(x, kernel_size, stride, padding, ceil_mode, ...)

def _avg_poolnd(x, kernel_size, stride, padding, ..., dim):
    # ... 参数归一化 ...
    def fn_inner(idx, reduction_idx):
        # 将输出索引映射回输入索引（考虑 stride 和 padding）
        prefix = idx[:-dim]
        bh = idx[-dim:]
        ih = reduction_idx
        ih = [bh[i] * stride[i] + ih[i] - padding[i] for i in range(dim)]
        return x_loader([*prefix, *ih])

    # 创建 Reduction IR 节点
    rv = Reduction.create(
        reduction_type="sum",
        input_node=x,
        device=device,
        dst_dtype=output_dtype,
        src_dtype=dtype,
        inner_fn=fn_inner,          # ← 自定义的索引映射
        ranges=new_size,             # ← 输出形状
        reduction_ranges=kernel_size, # ← 规约维度
    )
    # ... 缩放为平均值 ...
    return rv
```

`fn_inner(idx, reduction_idx)` 负责把输出索引映射回输入索引：输出索引的最后 `dim` 维 `bh` 乘以 stride，加上规约索引 `ih`，再减去 padding。`reduction_ranges` 是 `kernel_size`，也就是在每个输出位置对应的窗口内求和，求和之后再把结果缩放成平均值。

### `make_fallback`：把算子注册为 fallback

PyTorch 的 ATen 库包含超过 2000 个算子，Inductor 只能为其中约 250 个提供优化的 lowering。对剩下的算子，Inductor 采用优雅降级（graceful degradation）的策略，用 `FallbackKernel` 处理：JIT 编译器（如 V8、HotSpot）遇到不支持优化的字节码时回退到解释执行，Inductor 遇到不能生成代码的算子时回退到 PyTorch eager 模式执行。

`make_fallback`（`lowering.py:2506`，到 2561 行；其中的断言在 2513-2542 行）是把一个 ATen 算子注册为 fallback 的入口：

```python
def make_fallback(op, layout_constraint=None, warn=True, override_decomp=False, ...):
    # 关键检查：不能同时有分解和 fallback
    check_decomps = get_decomp_fn() if get_decomp_fn is not None else decompositions
    assert op not in check_decomps or override_decomp, (
        f"both a fallback and a decomp for same op: {op}"
    )

    def register_fallback(op_overload):
        # 1. 确保 fallback 算子的输入已 realize（布局已确定）
        add_needs_realized_inputs(op_overload)

        # 2. 可选的布局约束（如 require_contiguous）
        if layout_constraint is not None:
            add_layout_constraint(op_overload, layout_constraint)

        # 3. 注册为 lowering（使用 fallback_handler）
        return register_lowering(op_overload, type_promotion_kind=None)(
            fallback_handler(op_overload)
        )

    # 处理 OpOverloadPacket（多个重载）或单个 OpOverload
    if isinstance(op, torch._ops.OpOverloadPacket):
        for ol in op.overloads():
            register_fallback(getattr(op, ol))
    elif isinstance(op, (torch._ops.OpOverload, torch._ops.HigherOrderOperator)):
        register_fallback(op)
```

`make_fallback` 先做一个检查：同一个算子不能既有分解规则又有 fallback，除非显式传入 `override_decomp=True`。`check_decomps` 是 `get_decomp_fn()` 返回的分解表，没有提供 `get_decomp_fn` 时就是全局的 `decompositions`。

然后对每个重载版本调用 `register_fallback`，它做三件事，其中前两件是 fallback 特有的：

- `add_needs_realized_inputs(op_overload)` 标记这个算子的输入必须先物化。fallback 最终要调用 PyTorch eager 操作，eager 操作需要真实的数据在内存中，不能是延迟计算的闭包。所以 fallback 之前的所有融合操作必须先执行完，并把结果写入内存。
- 如果指定了 `layout_constraint`，调用 `add_layout_constraint`。某些 fallback 算子对输入的内存布局有要求（如要求 contiguous）。
- 用 `register_lowering(op_overload, type_promotion_kind=None)` 把 `fallback_handler(op_overload)` 注册到 `lowerings`。

`op` 是 `OpOverloadPacket` 时，对它的每个重载各注册一次；`op` 是单个 `OpOverload` 或 `HigherOrderOperator` 时直接注册。

### `fallback_handler`：FallbackKernel 的工厂

`fallback_handler`（核心类剖析给出的位置是 `lowering.py:1870`）是创建 fallback lowering 函数的工厂：

```python
def fallback_handler(kernel, add_to_fallback_set=True):
    if add_to_fallback_set:
        fallbacks.add(kernel)  # 加入全局 fallback 集合

    def handler(*args, **kwargs):
        def wrap_tensors(x):
            return x.wrap_for_lowering() if isinstance(x, ir.IRNode) else x

        # FallbackKernel.create() 创建外部 kernel 调用
        return pytree.tree_map(
            wrap_tensors, ir.FallbackKernel.create(kernel, *args, **kwargs)
        )

    handler._is_fallback_handler = True  # 标记为 fallback handler
    return handler
```

（核心类剖析给出的版本里，`wrap_tensors` 写的是 `TensorBox.create(x) if isinstance(x, ir.IRNode) else x`。）

`handler` 被注册到 `lowerings` 字典中，`call_function` 遇到对应的 fallback 算子时调用它。它的核心逻辑是调用 `ir.FallbackKernel.create(kernel, *args, **kwargs)` 创建一个 `FallbackKernel` IR 节点，再用 `pytree.tree_map` 把返回值里的每个 IR 节点都包成 `TensorBox`。`add_to_fallback_set` 为 True 时，算子还被加进全局的 `fallbacks` 集合；`handler._is_fallback_handler = True` 把这个函数标记为 fallback handler。

### `FallbackKernel` IR 节点

`FallbackKernel`（核心类剖析给出的位置是 `ir.py` 第 6824 行）是 Inductor IR 体系中的一种特殊节点，表示"回退到 PyTorch eager 模式执行"：

```python
class FallbackKernel(ExternKernelAlloc):
    """
    A class that represents a fallback kernel for handling operators
    that are not directly supported by inductor.
    """
```

它封装了对原始 ATen 算子的调用，在运行时直接调用 cuBLAS、cuDNN 等高度优化的库实现。它的核心属性有：

| 属性 | 含义 |
|---|---|
| `op_overload` | 原始的 ATen 算子（如 `aten.cholesky_inverse.default`） |
| `inputs` | 输入的 IR 节点（`TensorBox` 等） |
| `constant_args` | 非张量参数（标量、枚举等） |
| `unflatten_args` | 参数重组函数，把扁平化的参数恢复成原始的调用签名 |
| `alias_names` | 被别名（alias）引用的缓冲区名称 |
| `mutation_names` | 被原地修改的缓冲区名称 |

在代码生成阶段，`FallbackKernel` 被翻译成对原始 PyTorch 操作的调用。例如对于 `aten.cholesky_inverse`，生成的 wrapper 代码类似于：

```python
# wrapper 代码中的 fallback 调用
buf0 = torch.ops.aten.cholesky_inverse.default(buf_input, False)
```

wrapper 怎样把各个 kernel 调用组装成可调用的模块，见 [15-Wrapper代码生成](15-Wrapper代码生成.md)。

### fallback 对性能的影响

fallback 保证了正确性，但对性能有三方面的影响。

第一，融合边界被打断。fallback 算子把计算图分隔成若干段，fallback 之前的操作不能与之后的操作融合：

```
[Pointwise: add] → [Pointwise: relu] → [Fallback: cholesky_inverse] → [Pointwise: mul]
                                          ↑ 融合边界                      ↑ 新的融合段起始
```

每个融合段（segment）生成一个独立的 kernel，段与段之间需要通过全局内存传递中间结果。

第二，数据物化的开销。fallback 要求所有输入被物化（写入实际内存），fallback 之前的所有延迟计算因此必须被强制执行：

```
优化路径（无 fallback）：
  add(x, y) → relu → mul → [一个融合 kernel，所有计算在 register 中完成]

Fallback 路径：
  add(x, y) → relu → [写入全局内存] → fallback_op → [写入全局内存] → mul → [...]
```

第三，kernel launch 的开销。每个融合段和每个 fallback 操作都需要一次 kernel launch。在 GPU 上，每次 launch 都有固定的开销，约 5 到 10 微秒。计算图中有大量 fallback 时，launch 开销会累积。

### 为什么 fallback 必须打断融合

fallback 需要调用 PyTorch eager 操作，而 eager 操作需要输入数据在内存中。Inductor 的延迟计算（用闭包表示的 IR）只有在代码生成阶段才变成实际的 kernel。在 Lowering 阶段，数据并不存在于内存中，存在的只是闭包里对计算的描述。要让 PyTorch eager 操作读到数据，必须先执行这些闭包，并把结果写入内存。`add_needs_realized_inputs` 就是为这件事做的标记。

### 什么时候走 fallback 路径

算子走 fallback 路径有以下四种情况：

1. 显式 `make_fallback`：在 `lowering.py` 中明确调用 `make_fallback()` 的算子，如 `aten.cholesky_inverse`、`aten._fft_r2c`。
2. 隐式 fallback：`call_function` 在 `lowerings` 字典中找不到算子，并且 `config.implicit_fallbacks` 为 True 时，自动调用 `make_fallback` 为该算子创建 fallback。
3. 类型不支持：即使一个算子有显式 lowering，当输入的数据类型不被支持时（如 complex 类型），也会回退到 fallback。这由 `fallback_node_due_to_unsupported_type()` 函数判断。
4. `FALLBACK_ALLOW_LIST`：某些算子（如 `torchvision::roi_align`）被列入允许列表，遇到时自动注册为 fallback。

### 走外部 kernel 的算子

下面几类算子由外部实现完成：

- `aten.mm` / `aten.addmm`：矩阵乘法。在 GPU 上可能走 Triton mm 模板或 cuBLAS，在 CPU 上走 oneDNN；没有专用模板时才 fallback 到 `FallbackKernel`。
- `aten.convolution`：卷积，由 cuDNN 或 oneDNN 实现。
- `aten.scaled_dot_product_attention`：SDPA，由 Flash Attention 或 Memory Efficient Attention 实现。

其中矩阵乘法有独立的 lowering，注册在 `torch/_inductor/kernel/mm.py`（第 663 行，核心类剖析给出的行号）：

```python
@register_lowering(aten.mm, type_promotion_kind=None)
def tuned_mm(mat1, mat2, *, layout=None):
    m, n, k, layout, mat1, mat2 = mm_args(mat1, mat2, layout=layout)
    # 使用模板 kernel（Triton template / CUTLASS / ATen fallback）
    # 并通过 autotuning 选择最优实现
    choices = []
    mm_template.maybe_append_choice(choices, ...)
    ...
```

矩阵乘法不走 `make_pointwise` 路径，因为它不是逐元素操作。它使用模板 kernel，这是一种预先定义的高性能 kernel 模板，支持 autotuning，用来选择最优的 block size 等参数。模板 kernel 的细节见 [14-Kernel代码生成](14-Kernel代码生成.md)。

这条路径（骨架分析的流程图里称为路径 C）的输入必须先 realize，布局随之冻结。它的好处是复杂算子直接由高度优化的库实现，不需要为它们重新生成 kernel；有的算子还带有 autotuning 候选。

### 完全自定义的 lowering

对于 `cat` 这类不能简单分解的复杂操作，需要完全自定义的 IR 构造逻辑：

```python
# lowering.py, line 1986
def cat(inputs, dim=0):
    """Lower aten.cat, choosing between pointwise_cat and ConcatKernel."""
    if len(inputs) == 1:
        return clone(inputs[0])

    dim = _validate_dim(inputs[0], dim, 0)
    dtype = get_promoted_dtype(*inputs)
    inputs = [to_dtype(inp, dtype) for inp in inputs]
    # ... 复杂的 IR 构造逻辑 ...
```

`cat` 的 lowering 在 `pointwise_cat` 和 `ConcatKernel` 两种实现之间做选择：只有一个输入时直接 `clone`；否则先校验 `dim`，把所有输入提升到同一个 dtype。

## 7.7 延迟求值与 inlining 的实现

### 本章涉及的 IR 节点类

lowering 函数构造出来的 IR 节点都属于 `torch/_inductor/ir.py` 中的下面这个类层次。各类的详细定义见第 05 章，这里列出本章会用到的类和它们在骨架分析所依据的版本中的行号：

```
IRNode (ir.py:548) ── 抽象基类
├── 延迟求值包装：
│   ├── TensorBox (ir.py:9412) ── 张量容器
│   │   └── data = StorageBox
│   └── StorageBox (ir.py:9427) ── 存储容器
│       └── data = Buffer / Loops / View
│           └── realize() → ComputedBuffer
│
├── Buffer (ir.py:4555) ── 命名存储单元
│   ├── InputBuffer (ir.py:4708) ── 输入缓冲区
│   ├── ComputedBuffer (ir.py:4781) ── 计算产生的缓冲区
│   └── TemplateBuffer (ir.py:5230) ── 模板 kernel 缓冲区
│
├── Loops (ir.py:960) ── 循环计算基类
│   ├── Pointwise (ir.py:1105) ── 逐元素计算
│   │   └── Scatter (ir.py:1146) ── scatter 操作
│   ├── Reduction (ir.py:1255) ── 规约计算
│   ├── Scan ── 扫描计算
│   └── Sort ── 排序计算
│
├── BaseView (ir.py:2878) ── 零拷贝视图
│   ├── ExpandView (ir.py:2976) ── 广播扩展
│   ├── PermuteView (ir.py:3071) ── 维度重排
│   ├── SqueezeView (ir.py:3120) ── 维度压缩
│   └── View/GenericView (ir.py:3189) ── reshape/view
│
├── ExternKernel (ir.py:6181) ── 外部库调用
│   └── FallbackKernel ── ATen fallback
│
└── Layout (ir.py:3846) ── 内存布局
    ├── FixedLayout (ir.py:4137) ── 固定布局（不可变）
    └── FlexibleLayout (ir.py:4145) ── 可优化布局（冻结前可调）
```

延迟求值包装的基类是 `MutableBox`（`ir.py:9261`）。

### 延迟求值的三层包装

延迟求值通过三层包装实现：

```
TensorBox ──wraps──▶ StorageBox ──wraps──▶ Pointwise / Reduction / Buffer
```

```
┌─────────────────────────────────────────────────────────────────┐
│  TensorBox (ir.py:9412)                                         │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  StorageBox (ir.py:9427)                                  │  │
│  │  ┌──────────────────────────────────────────────────────┐ │  │
│  │  │  Pointwise / Reduction / Buffer / View               │ │  │
│  │  │                                                      │ │  │
│  │  │  Pointwise:                                          │ │  │
│  │  │  ├── device: torch.device                            │ │  │
│  │  │  ├── dtype: torch.dtype                              │ │  │
│  │  │  ├── inner_fn: Callable → 计算 closure               │ │  │
│  │  │  └── ranges: Sequence[Expr] → 符号形状               │ │  │
│  │  │                                                      │ │  │
│  │  │  ComputedBuffer (realize() 产物):                     │ │  │
│  │  │  ├── name: str ("buf0", "buf1", ...)                 │ │  │
│  │  │  ├── layout: FlexibleLayout → FixedLayout            │ │  │
│  │  │  └── data: Loops (Pointwise / Reduction)             │ │  │
│  │  └──────────────────────────────────────────────────────┘ │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘

物化链：
TensorBox.data = StorageBox          ← 延迟求值容器
StorageBox.data = Pointwise          ← 未物化的计算描述
StorageBox.realize()                 ← 触发物化
  → StorageBox.data = ComputedBuffer ← 物化后的命名存储
  → ComputedBuffer 注册到 graph.buffers 和 graph.operations
```

### inlining 的实现：`inner_fn` 闭包链

inlining 的做法是让消费者把生产者的 `inner_fn` 接进自己的 `inner_fn`。以 `result = relu(x + y)` 为例：

```python
# 假设用户代码：result = relu(x + y)
# Lowering 过程：

# Step 1: x + y 的 lowering
def add_inner_fn(index):
    return ops.add(x_loader(index), y_loader(index))
add_result = TensorBox(StorageBox(Pointwise(inner_fn=add_inner_fn, ranges=[N])))

# Step 2: relu(result) 的 lowering
# relu 的 lowering 调用 add_result.make_loader()，获取 add_inner_fn
relu_loader = add_result.make_loader()  # → add_inner_fn 本身！

def relu_inner_fn(index):
    val = relu_loader(index)  # → ops.add(x_loader(index), y_loader(index))
    return ops.relu(val)       # → ops.relu(ops.add(x_load, y_load))

relu_result = TensorBox(StorageBox(Pointwise(inner_fn=relu_inner_fn, ranges=[N])))

# 最终 inner_fn 闭包链：
# relu_inner_fn → relu(add_inner_fn) → relu(add(x, y))
# 这就是 Inlining！x + y 的计算没有物化，而是被嵌入 relu 的 inner_fn 中
```

`Pointwise.make_loader()`（`ir.py:1106`）直接返回 `self.inner_fn`，不创建任何新的 buffer。消费者拿到的是生产者的计算函数，可以把它组合到自己的 `inner_fn` 中，中间结果不需要物化。`make_loader()` 和 `realize()` 的递归过程在 [05-中间表示-数据结构与设计思想](05-中间表示-数据结构与设计思想.md) 讲过；从 lowering 怎样使用它的角度看，要点只有这一条。

导览里的 `exp(A + B)` 是同样的情形。`add` 和 `exp` 都是用 `register_pointwise` 注册的逐元素操作，`A + B` 的结果被 inline 进 `exp` 的 `inner_fn`，最后只有一个 `Pointwise` 节点，它的 `inner_fn` 计算的是 `ops.exp(ops.add(A_loader(index), B_loader(index)))`。

闭包的这种组合方式也是调度器融合模板 kernel 和逐元素操作的基础。以 7.10 节的 `matmul` 加 `relu` 为例，如果调度器决定把两者融合，它不需要修改 lowering 产出的 IR，只需要把 relu 的 `inner_fn` 与 matmul 的 epilogue 逻辑合并，再把合并后的 kernel 作为 matmul 模板 kernel 的 epilogue 传入。两个闭包通过函数调用串联起来，就得到一个新的闭包，不需要额外的 IR 变换。如果调度器决定不融合，matmul 的结果先写入全局内存（`buf0`），relu 通过 `z_loader` 从 `buf0` 读数据，这时 `z_loader` 生成的实际是 `ops.load("buf0", index)` 调用。

### `run_node`：inlining 的决策

`run_node()`（`graph.py:1774`，到 2186 行）在 `call_function()` 返回之后做一轮后处理，inlining 的边界在这里决定。

```python
def run_node(self, n):
    # 前置处理...
    result = super().run_node(n)  # 调用 call_function / placeholder 等

    # ── 关键后处理 ──

    # 1. Channels-last 布局优化
    if isinstance(result, TensorBox) and len(result.get_size()) == 4:
        # 检查下游消费者是否偏好 channels-last
        if downstream_prefers_channels_last(n):
            result.freeze_layout_with_fill_order(
                order=(0, 3, 1, 2)  # NCHW → channels-last 填充顺序
            )

    # 2. 输出 stride 匹配
    if is_output_or_as_strided_input(n):
        strides = n.meta["val"].stride()
        result = ir.ExternKernel.require_exact_strides(result, strides)

    # 3. Realize 提示——决定 Inlining 边界
    if isinstance(result, TensorBox):
        _data = result.data

        # 3a. 多用户场景：某些用户需要 realized 输入
        if _data.has_exceeded_max_reads():
            result.realize()

        # 3b. 输出节点：必须 realize
        if is_output_node(n):
            result.realize()

        # 3c. Buffer 重用提示
        if isinstance(_data, StorageBox) and _data.should_realize_on_reuse(len(n.users)):
            result.realize()

        # 3d. inner_fn 过大 → 强制 realize（防 RecursionError）
        if isinstance(_data.data, Pointwise) and _data.data.has_large_inner_fn(threshold=100):
            result.realize()

    # 4. 标记 origin node（用于调试和错误追踪）
    if isinstance(result, ir.IRNode):
        result.origin_node = n

    return result
```

这轮后处理包含四项。

第一项是布局优化。对 4 维的中间结果，如果下游消费者偏好 channels-last，就用 `freeze_layout_with_fill_order(order=(0, 3, 1, 2))` 把它的布局冻结成 channels-last 的填充顺序（从 NCHW 变成 channels-last）。

第二项是输出 stride 匹配。对用户可见的输出和 `as_strided` 输入，用 `ir.ExternKernel.require_exact_strides` 让 stride 与 FX 节点记录的值（`n.meta["val"].stride()`）一致，也就是与 eager 一致。

第三项是 realize 的提示，它决定 inlining 的边界，代码里列了四个条件（见下面的表）。

第四项是记录来源：`result.origin_node = n` 记录这个 IR 节点来自哪个 FX 节点，用于调试和错误追踪。

除了代码里的四个条件，下游用户需要 realized 输入（例如 `ExternKernel` 的输入，见 7.6 节的 `add_needs_realized_inputs`）以及跨 CUDA stream 的边界，也会强制 realize。完整的决策规则如下：

| 条件 | 行为 | 原因 |
|------|------|------|
| 多用户，并且超过读取阈值（`has_exceeded_max_reads()`） | realize | 避免重复计算 |
| 下游用户需要 realized 输入 | realize | `ExternKernel` 需要连续布局 |
| 输出节点（`is_output_node(n)`） | realize | 输出需要固定布局 |
| buffer 重用（`should_realize_on_reuse(len(n.users))`） | realize | |
| `inner_fn` 过大（`has_large_inner_fn(threshold=100)`，超过 100 个操作） | realize | 防止 `RecursionError` |
| 流边界不同 | realize | 防止跨 stream inlining |
| 其他情况 | 不 realize | 保持 inlining，允许后续融合 |

经过这一步，IR 节点带上了布局决策和 inlining 边界的信息。inlining 的边界直接影响到后面融合的效率。

### `StorageBox.realize()`：从惰性 IR 到具名的缓冲区

`realize()`（`ir.py:9443-9470`）把 `StorageBox` 里未物化的数据（如 `Pointwise`、`Reduction`）包装成 `ComputedBuffer`，并注册到 `V.graph` 的 buffer 列表和 operation 列表中。下面是简化后的代码，实际实现中注册的逻辑在 `ComputedBuffer` 的构造过程中完成：

```python
def realize(self) -> str | None:
    # 已物化的节点直接返回名称
    if IRNode.is_realized_node(self.data):
        return self.data.get_name()

    # 只能物化 Loops 子类（Pointwise / Reduction / Scan / Sort）
    assert isinstance(self.data, (Pointwise, Reduction, Scan, Sort))

    # 包装为 ComputedBuffer——这是物化的核心步骤
    self.data = ComputedBuffer(
        name=None,
        layout=FlexibleLayout(
            device=self.data.get_device(),
            dtype=self.data.get_dtype(),
            size=self.data.get_size(),
        ),
        data=self.data,  # 原始的 Pointwise / Reduction 保留在 data 字段中
    )

    # 注册到 GraphLowering 的全局状态
    self.data.name = V.graph.register_buffer(self.data)
    V.graph.register_operation(self.data)
    return self.data.name
```

它的逻辑分五步：

1. 用 `IRNode.is_realized_node(self.data)` 检查 `self.data` 是否已经物化（是否为 Buffer 类型），已物化就直接返回名称。
2. 断言只能物化 `Pointwise`、`Reduction`、`Scan`、`Sort` 这几个 `Loops` 的子类。
3. 创建 `ComputedBuffer(name=None, layout=FlexibleLayout(...), data=self.data)`，原来的 `Pointwise` 或 `Reduction` 保留在 `data` 字段里。
4. 通过 `V.graph.register_buffer()` 给它分配唯一的缓冲区名称，并通过 `V.graph.register_operation()` 把它注册为计算操作。
5. `self.data` 被替换成这个新创建的 `ComputedBuffer`。

物化带来三个结果。第一，命名：`ComputedBuffer` 得到一个唯一的名称（如 `"buf5"`），对应最终生成代码中的一个变量。第二，布局：创建的是 `FlexibleLayout`，后面的调度器还可以优化它（选择 contiguous、channels-last 等）。第三，注册：buffer 和 operation 分别进入 `graph.buffers` 和 `graph.operations`，参与全局调度。

```
未物化（可 Inlining）：
  TensorBox(StorageBox(Pointwise(inner_fn, ranges)))
  → inner_fn 是闭包，可以被消费者组合
  → 没有命名 buffer，没有独立的存储

已物化（结束 Inlining）：
  TensorBox(StorageBox(ComputedBuffer(name="buf5", layout=FlexibleLayout, data=Pointwise(...))))
  → 有命名 buffer，有独立存储
  → Pointwise 保留在 data 字段，用于代码生成
```

两种状态下 `make_loader()` 的行为不同。物化之前，`StorageBox` 里是惰性的 `Pointwise` 或 `Reduction`，消费者通过 `make_loader()` 拿到它的 `inner_fn`，把计算 inline 进来；物化之后，里面变成 `ComputedBuffer`，`make_loader()` 返回的是 `ops.load(name, index)`，计算不再被 inline。

`realize()` 是延迟求值的终止点，它为调度器划定了优化的边界：没有 realize 的计算可以被融合，realize 之后的计算成为独立的调度单元。`output()` 阶段强制 realize 所有输出，保证最终结果被写进内存。

### `FlexibleLayout` 与 `FixedLayout`

`torch/_inductor/ir.py` 的 4137 到 4554 行定义了两种布局（layout）：

```
FixedLayout（不可变）：
├── 用于：输入张量、布局已冻结的 buffer
├── stride 已确定，不能修改
└── make_indexer() 返回固定的索引计算公式

FlexibleLayout（可优化）：
├── 用于：ComputedBuffer（物化后的中间结果）
├── stride 待定，可被调度器优化
├── 支持冻结为多种布局：
│   ├── as_stride_order(order) → 按指定 stride 顺序
│   ├── as_fill_order(order) → 按指定填充顺序
│   ├── as_channels_last() → channels-last 布局
│   └── as_exact_strides(strides) → 精确指定 strides
└── 冻结后变为 FixedLayout
```

（骨架分析在 `FixedLayout` 的用途一处写的是"输入张量、已物化的 buffer"，在另一处写的是"输入张量和最终输出"。按 `realize()` 的代码，刚物化的 `ComputedBuffer` 拿到的是 `FlexibleLayout`，冻结之后才变成 `FixedLayout`，所以这里按"布局已冻结的 buffer"理解。）

`FlexibleLayout` 存在的理由是让调度器在看到完整的 IR 图之后，再决定每个中间 buffer 的最优布局。例如消费者偏好 channels-last 时，生产者可以被冻结成 channels-last，从而省掉一次 transpose。布局的冻结发生在 `finalize()` 或者调度器中：

```
FlexibleLayout（可优化）：            FixedLayout（不可变）：
├── stride 未确定                     ├── stride 已确定
├── 可被调度器选择最优布局             ├── 用于输入张量和最终输出
├── as_stride_order() → contiguous    └── make_indexer() 返回固定公式
├── as_channels_last()
└── 最终在 finalize() 或调度器中冻结
```

### 视图操作的零拷贝实现

视图操作（`expand`、`permute`、`squeeze`、`reshape` 等）在 IR 层面是零拷贝的：它们只修改索引的映射，不复制数据（`ir.py:2878-3600`）。视图类的基类是 `BaseView`（`ir.py:2878`），下面有 `ExpandView`（`ir.py:2976`）、`PermuteView`（`ir.py:3071`）、`SqueezeView`（`ir.py:3120`）以及用于 reshape 和 view 的 `View`/`GenericView`（`ir.py:3189`）。

```python
# ExpandView：广播维度
class ExpandView(BaseView):
    def make_reindexer(self):
        # 广播维度：将大小为1的维度映射为 0（每次都读同一个位置）
        def reindex(index):
            return [0 if self.old_size[i] == 1 else idx
                    for i, idx in enumerate(index)]
        return reindex

# PermuteView：维度重排
class PermuteView(BaseView):
    def make_reindexer(self):
        def reindex(index):
            # 逆排列：将输出索引映射回输入索引
            inv_perm = [0] * len(self.dims)
            for i, d in enumerate(self.dims):
                inv_perm[d] = i
            return [index[inv_perm[i]] for i in range(len(index))]
        return reindex

# View（reshape）：通用形状变换
# 通过计算索引变换函数实现
```

每个视图类提供 `make_reindexer()`，返回一个把输出索引映射成输入索引的函数。`ExpandView` 把大小为 1 的维度上的索引映射成 0，于是这个维度上每次读的都是同一个位置。`PermuteView` 按逆排列 `inv_perm` 把输出索引映射回输入索引。`View`（reshape）通过计算一个通用的索引变换函数实现。

如果底层已经有已知的 storage 和 layout，视图操作可以直接创建 `ReinterpretView`：它只修改 layout 里的 stride 信息，完全不创建 View IR 节点。

```python
# ExpandView.create() 的优化路径
@classmethod
def create(cls, x, new_size):
    if is_storage_and_layout(x):
        storage, old_layout = as_storage_and_layout(x)
        # 直接计算新的 strides（广播维度 stride 设为 0）
        new_layout = FixedLayout(old_layout.device, old_layout.dtype,
                                  new_size, new_strides)
        return ReinterpretView(data=storage, layout=new_layout)
    return ExpandView(data=x, size=new_size)
```

因为视图只改索引映射，它和逐元素计算一样，可以在 lowering 阶段被 inline 进消费者，这也是前面三条路径的对比图里把输入写成"TensorBox args（可能含 View）"的原因。

## 7.8 广播、形状与类型的推导

### 广播的符号化实现

`broadcast_symbolic_shapes`（`lowering.py:549-572`）在 SymPy 的符号域里做广播，因此支持动态形状：

```python
def broadcast_symbolic_shapes(a, b):
    """广播逻辑，基于符号形状"""
    b = tuple(b)
    if not a or a == b:
        return b

    output = []
    for x, y in itertools.zip_longest(reversed(a), reversed(b),
                                       fillvalue=sympy.S.One):
        if V.graph.sizevars.is_size_one_or_false(y):  # y == 1
            output.append(x)
        elif V.graph.sizevars.is_size_one_or_false(x):  # x == 1
            output.append(y)
        else:
            V.graph.sizevars.check_equals(x, y)  # 必须相等
            # 选择符号更少的表达式（简化后续计算）
            if len(sympy.expand(y).free_symbols) < len(sympy.expand(x).free_symbols):
                output.append(y)
            else:
                output.append(x)
    return tuple(reversed(output))
```

两个形状从最后一维开始逐维对齐比较，长度不足的一侧用 1 补齐。某一维上如果 `y` 的大小是 1，结果取 `x`；如果 `x` 的大小是 1，结果取 `y`；两者都不是 1 时，先用 `V.graph.sizevars.check_equals(x, y)` 确认它们必须相等，然后保留符号更少的那个表达式，以简化后面的计算。`is_size_one_or_false()` 不只检查字面上的 `== 1`，还利用符号推理判断这个表达式是否可能是 1。

例如输入张量 `x` 的形状是 `[s0, s1]`（`s0`、`s1` 是 SymPy 变量），`y` 的形状是 `[1, s1]`，那么 `broadcast_symbolic_shapes([s0, s1], [1, s1])` 的结果是 `[s0, s1]`，相加得到的 `TensorBox` 的 `get_size()` 返回 `[s0, s1]`：

```python
# 输入张量 x 的形状为 [s0, s1]（s0, s1 是 SymPy 变量）
x = TensorBox(StorageBox(InputBuffer(name="x", layout=FixedLayout(
    device=torch.device("cpu"),
    dtype=torch.float32,
    size=[s0, s1],        # 符号形状
    strides=[s1, 1],      # 符号 stride
))))

# x + y 的 shape 推导：broadcast_symbolic_shapes([s0, s1], [1, s1]) → [s0, s1]
# 结果 TensorBox 的 get_size() 返回 [s0, s1]
add_result = make_pointwise(ops_wrapper("add"))(x, y)
```

### 类型推导与形状推导

在编译器中，类型信息和形状信息需要在整个 IR 中传播。这不只是"检查类型是否正确"，正确的类型传播是代码生成的必要前提，原因有三条：编译器需要知道每个变量的大小（shape）和元素类型（dtype），才能分配正确的存储空间；循环的迭代次数由张量的维度大小决定；不同 dtype 的运算需要不同的机器指令，float32 加法和 int64 加法是不同的指令。

传统编译器通过语法制导翻译，在遍历 AST 的过程中传播类型信息：每个 AST 节点的类型由它子节点的类型和语言规则决定。*Engineering a Compiler* 第 4 章（类型信息传播）和第 5 章（IR 中的类型检查）讨论这部分内容。

```
表达式树：          类型传播过程：

    + (float32)      1. x: float32, y: float32  （叶节点类型已知）
   / \               2. float32 + float32 → float32  （类型规则）
  x     y            3. 结果类型: float32
```

Lowering 之后的 IR 节点需要带上明确的 shape 和 dtype，具体有四方面的用途：

1. 内存分配：每个 `ComputedBuffer` 需要精确的大小和元素类型来分配存储空间。
2. 循环生成：`Pointwise` 的 `ranges` 决定生成代码中循环的迭代次数；`Reduction` 的 `reduction_ranges` 决定规约循环的范围。
3. 类型提升：`float16 + int32` 的结果类型是什么，Lowering 必须正确处理类型提升规则。
4. 动态形状：PyTorch 支持动态形状（如 `[batch, seq_len, hidden]` 中 `seq_len` 在运行时才确定），shape 信息必须用符号表示。

没有准确的 shape 和 dtype 信息，后面的代码生成无法正确分配 buffer 和生成循环。

Inductor 通过 `TensorBox`、`StorageBox` 和 `Layout` 类在整个 Lowering 过程中追踪和传播 shape 和 dtype 信息：

```
TensorBox                          ← 张量容器，提供 get_size() / get_dtype() 接口
└── StorageBox                     ← 存储容器，代理底层数据的元信息
    └── Loops (Pointwise/Reduction) ← 计算节点，持有 ranges 和 dtype
        ├── ranges: Sequence[Expr]  ← SymPy 符号表达式（如 [s0, s1]）
        └── dtype: torch.dtype     ← 元素类型（如 torch.float32）
```

dtype 由 Lowering 注册表中的类型提升规则传播。类型提升由 `register_lowering` 的包装层完成，例如 `float16 + float32` 的结果是 `float32`，`TensorBox.get_dtype()` 返回提升后的类型：

```python
@register_lowering([aten.mul], broadcast=True)
def mul(a, b):
    # 类型提升：float16 + float32 → float32
    # TensorBox.get_dtype() 返回提升后的类型
    fn = ops_wrapper(aten.mul.__name__)
    return make_pointwise(fn)(a, b)
```

此外，`DtypePropagationOpsHandler`（在 `V.ops` 切换到这个 handler 时）会遍历整个 `inner_fn` 闭包，通过模拟执行来推断中间结果的 dtype，确保类型一致。

shape 和 dtype 传播的完整流程：

```
placeholder 翻译
├── 提取示例张量的 shape/dtype
├── 符号化：static_sizes_strides() → SymPy 变量
└── 创建 InputBuffer(FixedLayout(dtype, size=[s0, s1]))

call_function 翻译（逐节点）
├── make_pointwise: 输出 shape = broadcast(输入 shapes)
│                    输出 dtype = type_promote(输入 dtypes)
├── make_reduction: 输出 shape = 移除规约维度后的 shape
│                    输出 dtype = override_return_dtype 或类型提升结果
└── make_fallback:   shape/dtype 由 FakeTensor 推断

finalize
└── FlexibleLayout 冻结为 FixedLayout（确定 stride）
```

### 指令选择的概念

指令选择（instruction selection）是编译器后端的核心任务之一：确定用哪些目标机器指令来实现每个 IR 操作。这是一个复杂的映射问题，原因有三点：

1. 一对多：一个 IR 操作可能对应多条机器指令。例如 IR 中的 `a * b + c` 可以映射成一条 FMA（融合乘加）指令，也可以映射成一条 MUL 加一条 ADD。
2. 多对一：多条 IR 操作可能被合并成一条机器指令。例如 `load + load + add + store` 可能被合并成一条内存-内存加法指令。
3. 代价不等：不同选择的执行代价不同。FMA 比分开的 MUL 加 ADD 更快，但不是所有硬件都支持 FMA。

经典的指令选择算法包括树模式匹配（tree pattern matching）、DAG 覆盖（DAG covering）和语法制导翻译。*Engineering a Compiler* 第 10 章讨论指令选择。

```
IR 操作树：              指令选择结果（两种方案）：

    add                  方案 A：FMA (快)
   / | \                 ├── fma c, a, b → r1
  c   mul               └── mov r1 → dst
     / |
    a   b
                        方案 B：MUL + ADD (通用)
                        ├── mul a, b → r1
                        ├── add r1, c → r2
                        └── mov r2 → dst
```

Inductor 面临的指令选择问题有它的特殊性：每个 PyTorch 算子可以根据 dtype、device、layout、后端的不同组合，被翻译成不同的底层实现：

- `aten.add`：在 CPU 后端翻译成 C++ 循环中的 `+` 运算符；在 Triton 后端翻译成 `tl.where` 或 `tl.load + tl.add`。
- `aten.mm`：在 GPU 上可能翻译成 Triton mm 模板（分块矩阵乘法）、cuBLAS 调用或 CUTLASS 调用；在 CPU 上翻译成 oneDNN 调用。
- `aten.relu`：翻译成 `max(x, 0)` 或条件赋值，取决于后端和数据类型。

这些选择不能在 FX 图层完成（那时还不知道后端），必须在 Lowering 阶段根据上下文做出。

Inductor 的指令选择由 `lowerings` 注册表和 `V.ops` 共同完成，分两个粒度。

`lowerings` 注册表负责粗粒度的指令选择。它为每个 ATen 算子注册"怎样翻译为 IR"的函数，不同的算子走不同的翻译路径：

```python
# add → make_pointwise（逐元素）
lowerings[aten.add] = make_pointwise(ops_wrapper("add"))

# sum → make_reduction（规约）
lowerings[aten.sum] = make_reduction("sum")

# convolution → FallbackKernel（外部库调用）
make_fallback(aten.convolution)
```

`V.ops` 负责细粒度的指令选择。同一个 `ops.add(a, b)` 在不同的后端有不同的实现：在 Triton 后端，`ops.add` 生成 `tl.add` 代码；在 C++ 后端，生成 `tmp = a + b` 代码。

```
aten.add(a, b)
    │ lowerings[aten.add] → make_pointwise
    │
    ▼ inner_fn = lambda idx: ops.add(a_loader(idx), b_loader(idx))
    │
    ├── Triton 后端: ops.add → "tl.load(...) + tl.load(...)"
    ├── C++ 后端:    ops.add → "tmp0 + tmp1"
    └── 分析模式:    ops.add → 记录 dtype 和依赖
```

### IR 的 SSA 性质

静态单赋值（static single assignment，SSA）是指每个变量只被赋值一次；原始代码中同一个变量被多次赋值时，SSA 构造算法为每次赋值创建一个新的版本，并在控制流汇合处插入 φ（phi）函数来合并不同路径的值：

```
原始代码：                    SSA 形式：
x = 1                         x₁ = 1
x = 2                         x₂ = 2
y = x + 1                     y₁ = φ(x₁, x₂) + 1
```

SSA 的价值在于让数据流分析变得简单而精确：每个定义只有一个使用点列表（定义-使用链，def-use chain），分析时不需要追踪"这个变量在哪些地方被修改"；常量传播、死代码消除、值编号等优化在 SSA 上更容易实现，也更精确；没有写-写冲突，操作重排序更安全。

Lowering 产出的 IR 需要支持精确的数据流分析，因为后面的调度和融合阶段要知道每个计算结果被谁消费（决定能否融合）、每个输入来自哪个生产者（决定依赖关系）、是否存在重计算（决定 inlining 与 realize 的取舍）。如果 IR 允许同一个变量被多次覆盖，这些分析会变得复杂而且容易出错。Inductor 的 IR 天然具有 SSA 性质：每个 `Pointwise`、`Reduction` 这样的计算节点都是只定义一次的计算单元，`x + y` 产生一个新的 `TensorBox`，`relu(result)` 产生另一个新的 `TensorBox`，不会覆盖已有的变量。`TensorBox`、`StorageBox`、`Loops` 的包装链进一步保证了这一点：每个 `TensorBox` 持有唯一的 `StorageBox`，每个 `StorageBox` 持有唯一的 `Loops` 实例，不存在多个计算共享同一个存储位置的情况（除非通过显式的 View 机制）。

Inductor 的 IR 不是严格意义上的教科书 SSA，它没有显式的 φ 节点。这是因为 IR 按数据流顺序（拓扑序）构建，控制流汇合点由 `GraphLowering` 的线性解释器语义隐式处理。SSA 的完整讨论见 [05-中间表示-数据结构与设计思想](05-中间表示-数据结构与设计思想.md)；*Engineering a Compiler* 第 4 章讨论 SSA 的构造、支配性和 φ 函数。

## 7.9 分解与 lowering 的配合

### 分解优先的三层策略

Inductor 处理算子的策略分三层：

1. 优先分解（decomposition）：如果一个复杂算子可以分解成简单算子的组合，优先使用分解。
2. 自定义 lowering 其次：只有当分解不可行或者不高效时，才编写自定义的 lowering。
3. fallback 最后：只有当 lowering 和分解都不可用时，才 fallback 到 eager 模式。

对复杂算子，Inductor 优先在分解阶段（Lowering 之前）把它分解成更简单的算子。这样 Lowering 只需要处理相对简单的算子集合，翻译的复杂度随之降低；只有无法简单分解的算子（如 `cat`、`matmul`）才需要自定义的 lowering 实现。这种分层策略降低了 Inductor 的维护成本：大部分新算子只需要添加分解规则，不需要编写复杂的 lowering 代码。

### 分解的两个位置

分解发生在两个地方。一处是 AOTAutograd 阶段，在 Inductor 接收 FX 图之前。它的核心是一个全局注册表 `global_decomposition_table`，把 ATen 算子映射到由更简单的算子组成的函数：

```python
# torch/_decomp/__init__.py 中的注册表结构
global_decomposition_table = {
    "post_autograd": {},    # AOTAutograd 使用的分解规则
    "pre_autograd": {},     # Autograd 之前的分解规则
    "meta": {},             # 元数据分解规则
}
decomposition_table = global_decomposition_table["post_autograd"]
```

分解规则通过 `@register_decomposition` 装饰器注册：

```python
# torch/_decomp/decompositions.py 中的示例
@register_decomposition(aten.addcmul)
def addcmul_decomp(self, t1, t2, value=1):
    # addcmul(self, t1, t2, value) = self + value * t1 * t2
    return self + value * t1 * t2
```

分解规则把复杂算子转化成更简单的 ATen 算子序列，Lowering 只需要为分解后的简单算子提供实现。分解在编译管线中的位置是：

```
Python 代码 → Dynamo → FX Graph → AOTAutograd (Decomposition) → 简化后的 FX Graph → Lowering
```

另一处是 Inductor 内部的 `torch/_inductor/decomposition.py`。经过这两处分解，很多复杂算子在 Lowering 之前已经变成更简单的基础操作，Inductor 需要直接处理的算子数量因此大为减少：

```
原始算子                      分解后的基础操作
────────                      ────────────────
torch.batch_norm           →  mean, variance, normalize, scale, shift
torch.cross_entropy       →  log_softmax, nll_loss
torch.gelu                →  tanh, exp, mul, add, div
torch.layer_norm          →  mean, variance, normalize, scale, shift
```

Inductor 只需要为下面四类基础操作编写 lowering 函数：逐元素操作（`add`、`mul`、`sin`、`cos`、`relu`、`sigmoid` 等）、规约操作（`sum`、`max`、`min`、`any`、`all` 等）、线性代数操作（`mm`、`bmm`、`convolution` 等）、视图操作（`reshape`、`permute`、`slice`、`expand` 等）。先分解再 lowering 是现代编译器的常见做法，LLVM 也是先把高级语言的构造（range-based for、structured bindings）转换成基本的 IR 指令，再做优化。

### 分解表的选择与传递

分解表可以随配置变化，由 `select_decomp_table()`（`torch/_inductor/decomposition.py:964-973`）选择：

```python
@functools.cache
def fast_random_decomps():
    return {**decompositions, **extra_random_decomps}

def select_decomp_table():
    """decomps can change based on config"""
    if config.fallback_random:
        return decompositions          # 不包含随机分解
    if config.fallback_embedding_bag_byte_unpack:
        decompositions.pop(torch.ops.quantized.embedding_bag_byte_unpack.default, None)
        return decompositions
    result = fast_random_decomps()     # 默认：基础 + 随机分解
    return result
```

| 配置 | 返回的分解表 |
|---|---|
| `config.fallback_random` 为真 | `decompositions`，不包含随机分解 |
| `config.fallback_embedding_bag_byte_unpack` 为真 | 去掉 `torch.ops.quantized.embedding_bag_byte_unpack.default` 之后的 `decompositions` |
| 默认 | `fast_random_decomps()`，即基础分解加上随机分解（`extra_random_decomps`） |

`fast_random_decomps` 带 `@functools.cache`，两张表的合并只做一次。分解表总共有 1145 条左右：core 部分有 1107 条，由 1001 条通用分解和 106 条 Inductor 特有的分解组成；随机部分有 38 条。

选出来的分解表通过 `get_decomp_fn` 传给 `make_fallback`，用来检查一个算子是否已经有分解规则。

### 分解与 fallback 互斥

`make_fallback`（`lowering.py:2513-2542`）里有一个断言，规定同一个算子不能同时有分解规则和 fallback：

```python
def make_fallback(op, ...):
    check_decomps = get_decomp_fn() if get_decomp_fn is not None else decompositions
    # 关键断言：同一个算子不能同时有分解和 fallback
    assert op not in check_decomps or override_decomp, (
        f"both a fallback and a decomp for same op: {op}"
    )
```

算子有分解规则时优先使用分解，让分解后的基础算子走标准的 lowering；除非显式指定 `override_decomp=True`（7.4 节里 `FALLBACK_ALLOW_LIST` 的处理就是这样做的）。

### 条件分解：`addmm`

分解可以带条件。`torch/_inductor/decomposition.py:378-415` 中的 `addmm` 分解只对特定形状生效：

```python
@register_decomposition([aten.addmm])
@pw_cast_for_opmath
def addmm(self, mat1, mat2, out_dtype=None, beta=1, alpha=1):
    if mat1.device.type not in ["cpu", "mps"]:
        if (statically_known_true(mat1.size(-1) == 1)
            and statically_known_true(mat1.size(0) != 1)
            and statically_known_true(mat2.size(1) != 1)):
            # 小矩阵：分解为逐元素操作更快
            counters["inductor"]["decompose_addmm"] += 1
            out = mat1 * mat2
            return alpha * out + beta * self
    # 条件不满足 → 不分解，保留原始算子走 fallback
    return NotImplemented
```

当 `mat1` 的设备既不是 cpu 也不是 mps，并且 `mat1` 最后一维的大小为 1、第 0 维的大小不为 1、`mat2` 第 1 维的大小不为 1 时，这个 `addmm` 被分解成逐元素操作：`out = mat1 * mat2`，结果是 `alpha * out + beta * self`，同时用 `counters["inductor"]["decompose_addmm"]` 计数。条件不满足时返回 `NotImplemented`，分解不生效，原始算子保留下来（原文注释的写法是"保留原始算子走 fallback"）。

### `log2`：分解与 inlining 配合的例子

`torch.log2(x)` 在 Lowering 之前被分解成 `log(x)` 乘以一个常量，常量是 1/ln(2)，即 1.4426950408889634。分解出来的 `log` 和 `mul` 都是逐元素操作，都走 `register_pointwise` 注册的路径，`log` 的结果被 inline 进 `mul` 的 `inner_fn`，最终只有一个 `Pointwise` 节点，也就是 7.1 节给出的那份 IR：

```python
def inner_fn_buf0(index):
    i0, i1 = index
    tmp0 = ops.load("arg0_1", i0 * s1 + i1)           # 从 buffer 加载
    tmp1 = ops.log(tmp0)                                # 计算 log
    tmp2 = ops.constant(1.4426950408889634, torch.float32)
    tmp3 = ops.mul(tmp1, tmp2)                          # log(x) * (1/ln(2)) = log2(x)
    return tmp3
```

分解把一个算子拆成两个，inlining 又把两个合成一个 `Pointwise` 节点，最后只生成一个 kernel。分解和 inlining 在这里配合起来：前者减少了需要编写 lowering 的算子，后者避免了因为拆分而多出的 kernel launch 和中间结果的物化。

## 7.10 两个例子的 lowering 过程

### 例一：`x * 2 + y`

```python
import torch
from torch._inductor.graph import GraphLowering
from torch._inductor.lowering import lowerings

# 定义一个简单模型
class SimpleModel(torch.nn.Module):
    def forward(self, x, y):
        return x * 2 + y

model = SimpleModel()
x = torch.randn(3, 4)
y = torch.randn(3, 4)
```

用 `backend="eager"` 编译这个模型，Dynamo 只捕获 FX 图，不做后端编译。捕获到的 FX 图如下：

```
# graph():
#     %x : [num_users=2] = placeholder[target=x]
#     %y : [num_users=1] = placeholder[target=y]
#     %mul : [num_users=1] = call_function[target=aten.mul](args = (%x, 2))
#     %add : [num_users=1] = call_function[target=aten.add](args = (%mul, %y))
#     return add
```

对照前面的机制，可以手动推演出 `GraphLowering` 处理这张图的过程：

```python
# === Step 1: placeholder("x") ===
# GraphLowering.placeholder() 被调用
# 创建: TensorBox(StorageBox(InputBuffer(name="x", layout=FixedLayout(...))))
# graph_inputs["x"] = TensorBox(...)
# 返回: tensor_x (TensorBox)

# === Step 2: placeholder("y") ===
# 同上，创建 tensor_y

# === Step 3: call_function(aten.mul, args=[tensor_x, Constant(2)]) ===
# 1. 查找 lowerings[aten.mul] -> mul 函数
# 2. mul(tensor_x, Constant(2)) 被调用
#    a. promote_constants([tensor_x, Constant(2)])
#       -> [tensor_x, ExpandView(Constant(2, dtype=float32), [3, 4])]
#    b. loaders = [tensor_x.make_loader(), expanded_const.make_loader()]
#    c. inner_fn(index) = ops.mul(loader_0(index), loader_1(index))
#    d. Pointwise.create(device, dtype, inner_fn, ranges=[3, 4])
#       -> TensorBox(StorageBox(Pointwise(device, float32, inner_fn, [3, 4])))
# 返回: tensor_mul

# === Step 4: call_function(aten.add, args=[tensor_mul, tensor_y]) ===
# 1. 查找 lowerings[aten.add] -> add 函数 (来自 register_pointwise)
# 2. add(tensor_mul, tensor_y) 被调用
#    a. promote_constants([tensor_mul, tensor_y]) -> 不变
#    b. loaders = [tensor_mul.make_loader(), tensor_y.make_loader()]
#    c. inner_fn(index) = ops.add(loader_0(index), loader_1(index))
#    d. Pointwise.create(...)
#       -> TensorBox(StorageBox(Pointwise(device, float32, inner_fn, [3, 4])))
# 返回: tensor_add

# === Step 5: output ===
# 1. realize 所有输出
# 2. finalize() -> 为所有 buffer 决定 layout
```

其中几步值得对照前面的内容看。Step 3 里 `mul` 的两个输入都不是 bool，走的是通用路径；`promote_constants` 把标量 `2` 变成 `ExpandView(Constant(2, dtype=float32), [3, 4])`。Step 4 里两个输入都是 `TensorBox`，`promote_constants` 不做改动；这时 `tensor_mul.make_loader()` 返回的是 Step 3 创建的那个 `Pointwise` 的 `inner_fn`，所以 Step 4 的 `inner_fn` 实际计算的是 `ops.add(ops.mul(x_loader(index), const_loader(index)), y_loader(index))`，`mul` 被 inline 进了 `add`。Step 5 里，output 节点 realize 所有输出，`add` 的 `Pointwise` 到这时才物化成带名字的 `ComputedBuffer`，注册到 `graph.buffers` 和 `graph.operations` 中；随后 `finalize()` 为所有 buffer 决定布局。

### 例二：`torch.matmul` 加 `torch.relu`

```python
@torch.compile
def f(x, y):
    z = torch.matmul(x, y)   # [M, K] × [K, N] → [M, N]
    w = torch.relu(z)         # 逐元素 relu
    return w
```

经过 TorchDynamo 和 AOTAutograd 之后，Inductor 接收到的 FX 图是：

```python
def forward(self, arg0_1: "f32[M, K]", arg1_1: "f32[K, N]"):
    matmul_1: "f32[M, N]" = torch.ops.aten.mm.default(arg0_1, arg1_1)
    relu_1:   "f32[M, N]" = torch.ops.aten.relu.default(matmul_1)
    return (relu_1,)
```

对应的 FX 节点序列：

```
Node(name="arg0_1",  op="placeholder",    target="arg0_1")
Node(name="arg1_1",  op="placeholder",    target="arg1_1")
Node(name="matmul",  op="call_function",  target=aten.mm.default)
Node(name="relu",    op="call_function",  target=aten.relu.default)
Node(name="output",  op="output",         target="output")
```

#### 阶段一：GraphLowering 实例化

在 `compile_fx_inner` 中，`GraphLowering` 被实例化：

```python
graph = GraphLowering(gm, example_inputs=example_inputs, ...)
with V.set_graph_handler(graph):
    graph.run(*example_inputs)
```

此时 `V.graph` 被设置为此实例，全局状态就绪。初始状态是：

```
V.graph.buffers = []
V.graph.operations = []
V.graph.graph_inputs = {}
V.graph.graph_input_names = []
```

#### 阶段二：逐节点 lowering

FX Interpreter 按拓扑顺序遍历每个节点，调用对应的 `GraphLowering` 方法。

**节点 1：placeholder(arg0_1)。** `GraphLowering.placeholder("arg0_1", ...)` 被调用。它从 `example_inputs` 获取示例张量，提取 shape `(M, K)`、dtype `float32`、device `cuda:0`；创建 `InputBuffer(name="arg0_1", layout=FixedLayout(...))`；包装成 `TensorBox(StorageBox(InputBuffer(...)))`；注册到 `graph_inputs["arg0_1"]`。产出的 IR 是：

```
TensorBox(StorageBox(
  InputBuffer(
    name='arg0_1',
    layout=FixedLayout('cuda:0', torch.float32, [M, K], [K, 1])
  )
))
```

副作用是 `graph_inputs["arg0_1"]` 被添加，`graph_input_names` 变成 `["arg0_1"]`。

**节点 2：placeholder(arg1_1)。** 与节点 1 对称，创建 `InputBuffer('arg1_1')`：

```
TensorBox(StorageBox(
  InputBuffer(
    name='arg1_1',
    layout=FixedLayout('cuda:0', torch.float32, [K, N], [N, 1])
  )
))
```

**节点 3：call_function(aten.mm.default, (arg0_1, arg1_1))。** `GraphLowering.call_function(aten.mm.default, (x_tb, y_tb), {})` 被调用。

1. 查找 lowering 函数：`lowerings[aten.mm.default]` 找到 `tuned_mm`（在 `kernel/mm.py` 中注册）。
2. 调用 `tuned_mm(x_tb, y_tb)`：提取矩阵维度 `m=M`、`n=N`、`k=K`；确定输出布局 `FlexibleLayout('cuda:0', float32, [M, N])`；收集可选的 kernel 实现（ATen fallback、Triton template、CUTLASS 等）；通过 autotuning 选择最优实现；返回 `TensorBox` 包裹的模板 kernel 输出。
3. IR 注册：`tuned_mm` 内部调用 `V.graph.register_buffer()` 和 `V.graph.register_operation()`，把产出的 Buffer 和 Operation 注册到图级别的容器中。

产出的 IR（简化表示）：

```
TensorBox(StorageBox(
  ComputedBuffer(
    name='buf0',
    layout=FlexibleLayout('cuda:0', torch.float32, [M, N], ...),
    data=ExternKernel(...)  # 或模板 kernel IR
  )
))
```

副作用：`buffers` 里添加了 `ComputedBuffer('buf0')`，`operations` 里添加了 `mm_operation`，`name_to_buffer["buf0"]` 被添加。

**节点 4：call_function(aten.relu.default, (matmul,))。** `GraphLowering.call_function(aten.relu.default, (z_tb,), {})` 被调用。

1. 查找 lowering 函数：`lowerings[aten.relu.default]`，找到通过 `register_pointwise(aten.relu)` 注册的 wrapped 函数。
2. 类型提升和广播预处理：`transform_args` 处理输入参数（此处不需要特殊处理）。
3. 调用 lowering 函数，内部的执行链路是：

```python
   # a. ops_wrapper("relu") → 创建 fn = lambda *args: ops.relu(*args)
   # b. make_pointwise(fn) 返回的 inner 函数被调用：
   def inner(z_tb, alpha=None):
       loaders = [z_tb.make_loader()]  # 创建从 z_tb 加载数据的 loader
       ranges = z_tb.get_size()         # [M, N]
       dtype = z_tb.get_dtype()         # float32

       def inner_fn(index):
           # index 是一个元组，如 (i0, i1)
           return ops.relu(loaders[0](index))  # 加载 matmul 结果 → 应用 relu

       return Pointwise.create(
           device='cuda:0',
           dtype=torch.float32,
           inner_fn=inner_fn,
           ranges=[M, N],
       )
```

`Pointwise.create()` 返回的 IR 节点是：

```
TensorBox(StorageBox(
  Pointwise(
    'cuda:0',
    torch.float32,
    inner_fn=lambda index: ops.relu(z_loader(index)),
    ranges=[M, N],
    origins={relu, matmul}  # 来源追踪
  )
))
```

（核心类剖析在这一步直接写出了 `ComputedBuffer(name='buf1', ...)` 和注册到 `buffers`、`operations` 的副作用，并把 `Pointwise.create()` 的内部实现描述成构造 `ComputedBuffer` 之后调用 `V.graph.register_buffer`。按 7.7 节的 `realize()` 代码，逐元素结果在被 realize 之前是未物化的 `Pointwise`，注册发生在 output 节点触发 realize 的时候。）

这个节点有两点需要说明。`inner_fn` 通过闭包捕获了 `z_loader`，也就是 matmul 结果的加载器；如果后面的调度器决定把 matmul 和 relu 融合，这个 loader 直接从 matmul 的输出寄存器读取，不经过全局内存。另外，IR 节点用它的 `origins` 集合记录自己的来源，也就是它来自哪些 FX 节点，例子里是 `relu` 和 `matmul` 两个节点；这些信息用于调试和优化决策。

**节点 5：output((relu,))。** `GraphLowering.output("output", (w_tb,), {})` 被调用。它依次做六件事：获取输出节点 `w_tb`（即 relu 的 `TensorBox`）；调用 `ir.ExternKernel.realize_input(w_tb)` 强制物化输出；处理 stride 对齐；把结果存入 `self.graph_outputs`；检查输入有没有被原地修改（本例中没有）；调用 `self.finalize()`，为所有 Buffer 决定最终布局。

副作用是 `graph_outputs` 里添加了 `[TensorBox(StorageBox(ComputedBuffer('buf1')))]`，所有 Buffer 的 `decide_layout()` 被调用。

#### Lowering 完成后的 `V.graph` 状态

```
V.graph = GraphLowering(
  graph_inputs = {
    "arg0_1": TensorBox(StorageBox(InputBuffer("arg0_1", f32[M,K]))),
    "arg1_1": TensorBox(StorageBox(InputBuffer("arg1_1", f32[K,N]))),
  },
  buffers = [
    InputBuffer("arg0_1", layout=FixedLayout(cuda:0, f32, [M,K], [K,1])),
    InputBuffer("arg1_1", layout=FixedLayout(cuda:0, f32, [K,N], [N,1])),
    ComputedBuffer("buf0", data=ExternKernel(...)),     # matmul 结果
    ComputedBuffer("buf1", data=Pointwise(...)),         # relu 结果
  ],
  operations = [
    mm_operation,     # matmul
    relu_operation,   # relu (Pointwise)
  ],
  graph_outputs = [
    TensorBox(StorageBox(ComputedBuffer("buf1"))),
  ],
)
```

这份状态交给下一个编译阶段，也就是调度器。调度器根据 Buffer 之间的依赖关系做拓扑排序、融合决策和执行计划生成（见 [09-融合策略与调度](09-融合策略与调度.md)）。调度器如果决定融合 matmul 和 relu，不需要修改这里的 IR，做法已在 7.7 节说明；如果决定不融合，matmul 的结果先写进 `buf0`，relu 通过 `z_loader` 从 `buf0` 读数据。

#### 数据流总图

```
上游：TorchDynamo + AOTAutograd → FX GraphModule

FX Graph                         GraphLowering 方法           Inductor IR
────────                         ──────────────────           ──────────

placeholder(arg0_1)        →     placeholder()          →    InputBuffer("arg0_1")
                                                              wrapped in TensorBox
                                                              ↓
placeholder(arg1_1)        →     placeholder()          →    InputBuffer("arg1_1")
                                                              wrapped in TensorBox
                                                              ↓
call_function(mm)          →     call_function()        →    查找 lowerings[aten.mm]
                                    ↓                          ↓
                                 tuned_mm(x, y)          →    ComputedBuffer("buf0")
                                    (kernel/mm.py)             with template kernel IR
                                                              ↓
call_function(relu)        →     call_function()        →    查找 lowerings[aten.relu]
                                    ↓                          ↓
                                 register_pointwise      →    Pointwise.create()
                                    → make_pointwise           ↓
                                      → ops_wrapper           inner_fn 闭包捕获
                                        → Pointwise.create    z_loader (matmul 的 loader)
                                                              ↓
                                                           ComputedBuffer("buf1")
                                                              with Pointwise IR
                                                              ↓
output(relu)               →     output()               →    graph_outputs 标记
                                                              finalize() 布局确定

下游：Scheduler → 融合决策 → Kernel Codegen → Wrapper Codegen
```

### FX 图在 Lowering 过程中的形态变化

把上面的过程按阶段汇总，数据在每一步的形态如下：

```
阶段 0: 优化后的 FX Graph（来自 Phase 2）
│  形态：
│  ├── 所有算子已标准化为 ATen 操作
│  ├── 前后向图已分离
│  ├── SDPA、Conv-BN 等优化已应用
│  └── 节点类型：placeholder / get_attr / call_function / output
│
▼ placeholder 翻译
输入 IR（InputBuffer + TensorBox）
│  形态：
│  ├── 每个 placeholder → InputBuffer(name, FixedLayout)
│  ├── 包装为 TensorBox(StorageBox(InputBuffer))
│  ├── 形状：FixedLayout 包含精确的 SymPy 表达式
│  └── 新增：符号形状（SymPy 变量 s0, s1 等）
│
▼ get_attr 翻译
常量 IR
│  形态：
│  ├── 小常量（≤8 元素）→ Constant（内联值）
│  ├── 大常量 → ConstantBuffer（命名存储）
│  └── 新增：常量值直接嵌入 IR 或分配 buffer
│
▼ call_function 翻译（逐节点）
计算 IR
│  形态：
│  ├── Pointwise IR（逐元素计算）：
│  │   └── inner_fn = 闭包，包含 ops.add / ops.mul 等调用
│  │   └── ranges = SymPy 符号形状
│  │   └── 包装为 TensorBox(StorageBox(Pointwise))
│  │
│  ├── Reduction IR（规约计算）：
│  │   └── inner_fn + reduction_ranges
│  │   └── reduction_type = "sum" / "max" / ...
│  │   └── 通常已 realize → ComputedBuffer
│  │
│  └── ExternKernel / FallbackKernel（外部调用）：
│      └── 封装原始 ATen 算子调用
│      └── 布局约束（require_contiguous 等）
│
│  关键变化：
│  ├── [新增] 延迟求值能力（未物化的闭包）
│  ├── [新增] Inlining 能力（通过 make_loader 组合闭包）
│  ├── [新增] 符号形状信息（SymPy 变量在所有 IR 节点中传播）
│  └── [结构] 从 ATen 算子 → define-by-run 的 54 个原语操作
│
▼ run_node 后处理
带优化信息的 IR
│  变化：
│  ├── [新增] channels-last 布局决策（部分中间 buffer）
│  ├── [新增] Inlining 边界标记（realize 决策）
│  ├── [新增] stride 匹配（输出和 as_strided 输入）
│  └── [优化] 过大的 inner_fn 被强制物化（防 RecursionError）
│
▼ output + finalize
完整 IR DAG
│  形态：
│  ├── graph.operations: 所有 IR 操作列表
│  ├── graph.buffers: 所有命名存储单元列表
│  ├── graph.graph_outputs: 输出 IR 节点列表
│  ├── 所有 buffer 布局已决策（FlexibleLayout → FixedLayout）
│  └── 所有 mutated inputs 已处理
│
▼ 最终产品：完整的 Inductor IR 图
   特性：
   ├── 延迟求值：部分计算仍以闭包形式存在（可被后续融合）
   ├── 符号形状：所有形状用 SymPy 变量表示（支持动态形状）
   ├── 优化决策：布局、Inlining 边界已确定
   └── 完整依赖：所有 buffer 的读写依赖已建立
   └── 准备送入调度与融合阶段（Phase 4）
```

整个过程中有三个转变。

第一个转变是从 ATen 算子到 define-by-run 的闭包：

```
原始：                          翻译后：
FX Node: aten.add(a, b)        Pointwise IR:
                                  inner_fn = lambda idx: ops.add(a_loader(idx), b_loader(idx))
                                  ranges = [s0, s1]

变化：
├── 从"做什么"（ATen 语义）→ "怎么做"（循环体函数）
├── 增加：延迟求值能力（闭包不立即执行）
├── 增加：Inlining 能力（make_loader 返回闭包本身）
└── 增加：V.ops 多态性（同一函数在不同阶段有不同语义）
```

第二个转变是从未物化到物化，也就是 realize：

```
物化前（可 Inlining）：                   物化后（不可 Inlining）：
TensorBox(StorageBox(Pointwise))         TensorBox(StorageBox(ComputedBuffer(
  ├── 无命名 buffer                          name="buf5",
  ├── 无固定布局                              layout=FlexibleLayout,
  ├── inner_fn 可被消费者组合                 data=Pointwise(...)))
  └── 不在 graph.buffers 中                 ├── 有命名 buffer
                                            ├── 布局待优化（FlexibleLayout）
                                            ├── inner_fn 保留（用于代码生成）
                                            └── 已注册到 graph.buffers 和 graph.operations

触发条件：
├── 多用户超过读取阈值
├── 输出节点
├── ExternKernel 输入（需要固定布局）
├── inner_fn 过大
└── 跨 CUDA stream 边界
```

第三个转变是 `FlexibleLayout` 冻结成 `FixedLayout`，见 7.7 节。

## 7.11 注册自定义 lowering 的三种方式

假设有一个自定义算子 `torch.ops.my_lib.custom_add`，需要为它注册 lowering。有三种方式，按需要控制的程度从少到多排列。

**方式一：`register_pointwise`，适合逐元素操作。** 这是逐元素算子最简单的注册方式，`register_pointwise` 自动处理广播和类型提升：

```python
from torch._inductor.lowering import register_pointwise

my_add = register_pointwise(
    torch.ops.my_lib.custom_add,
    broadcast=True,
)
```

**方式二：`@register_lowering` 装饰器，需要更多控制。** 在 lowering 函数里调用已有的 lowering 函数（如 `mul`、`add`）来组合出结果：

```python
@register_lowering(torch.ops.my_lib.custom_add, broadcast=True)
def custom_add_lowering(a, b):
    # 可以在这里添加自定义逻辑
    from torch._inductor.lowering import promote_constants, mul, add

    # 例如：custom_add(a, b) = a + 0.1 * b
    scaled_b = mul(b, 0.1)
    return add(a, scaled_b)
```

**方式三：用 `make_pointwise` 手动构造。** 在函数里自己写描述逐元素计算的函数，其中用 `ops.*` 表示原语操作：

```python
@register_lowering(torch.ops.my_lib.custom_elementwise, broadcast=True)
def custom_elementwise_lowering(a, b):
    def my_fn(a_val, b_val):
        # 在这里使用 ops.* 来描述逐元素计算
        return ops.add(ops.mul(a_val, a_val), b_val)

    return make_pointwise(my_fn)(a, b)
```

三种方式用到的导入是：

```python
import torch
from torch._inductor.lowering import register_lowering, make_pointwise
from torch._inductor import config
from torch._inductor.virtualized import ops
```

通过 `register_lowering` 注册的函数进入 `lowerings` 字典。此外 `user_lowerings` 是留给用户的扩展点，`call_function` 查找时它的优先级高于 `lowerings`（见 7.4 节），用户可以用它扩展或覆盖默认行为。

## 7.12 Lowering 阶段的 inlining 与调度阶段的融合

### 两者不在同一个层面

`GraphLowering` 阶段的"融合"和 `Scheduler` 阶段的"融合"不是同一件事，它们对应 C++ 编译器里两个不同的概念：表达式内联（expression inlining）和循环融合（loop fusion）。

- `GraphLowering` 阶段的"融合"是算术表达式的内联（lazy AST building）。它在构建一个很长的表达式：`y = (a + b) * c / exp(d)`。
- `Scheduler` 阶段的"融合"是物理循环的合并（loop fusion）。它决定 `for (i=0; i<N)` 里面应该放进多少个互相独立的计算公式。

用 C++ 的写法来说明两者的差别。假设图里有三个算子：`T1 = A + B`、`T2 = T1 * C`、`T3 = T1 * D`。

如果 `GraphLowering` 阶段不做内联，把融合全部留给 `Scheduler`，这三行代码会被直接翻译成 3 个独立的物理内存缓冲区（`ComputedBuffer`）。`Scheduler` 拿到的是 3 个 `for` 循环：

```cpp
// 即使 Scheduler 把这三个循环融合进同一个 Kernel，也要用寄存器或本地内存来中转 T1
Buffer T1, T2, T3;
Scheduler: "好，我把这三个循环拼在一起！"
for(int i=0; i<N; ++i) {
    T1[i] = A[i] + B[i];
    T2[i] = T1[i] * C[i];
    T3[i] = T1[i] * D[i];
}
```

Inductor 实际的做法是延迟求值。执行 `T1 = A + B` 时，`GraphLowering` 不分配内存（Buffer），只创建一个 `TensorBox`，里面是表达式 `Pointwise(A + B)`。执行 `T2 = T1 * C` 时，它把 `T1` 的表达式直接 inline 进去，`T2` 变成 `Pointwise((A + B) * C)`。这时不需要 `Scheduler` 出面，表达式自身已经"融合"了。

### Lowering 为什么主动 realize

既然表达式内联能把几十个算子压缩成一个很长的公式，为什么 7.7 节的 `run_node` 里 Inductor 要主动打断这种内联，调用 `result.realize()` 强制生成一个 Buffer？不加限制地内联会带来两个问题。

第一个问题是表达式树过大，导致 Python 递归栈溢出。对应的源码片段是：

```python
# 源码片段:
if curr.has_large_inner_fn(threshold=100):
    result.realize()
```

如果网络有 200 层纯 pointwise 操作（例如几十个 `Linear` 之间很复杂的激活函数或残差连接），一直内联下去，表达式树（`inner_fn`）的深度会达到 200 层。Inductor 的后端代码生成器是用 Python 写的，解析这种深度的树很容易触发 Python 的 `RecursionError: maximum recursion depth exceeded`，编译直接崩溃。同时，Triton 编译器接手一个几百行长的公式时，也会因为寄存器分配（register allocation）算法超时而卡住。`realize` 的做法是：当树长到 100 个节点时，在这里申请一块物理内存（`ComputedBuffer`），把这段中间结果算出来存进去，下游节点直接读内存。

第二个问题是重复计算和内存读取放大。对应的源码片段是：

```python
# 源码片段:
if isinstance(result, TensorBox) and result.has_exceeded_max_reads():
    result.realize_hint()
```

考虑一个发散（fan-out）的结构：`T1 = A + B`，下游有 10 个不同的算子都用到了 `T1`（`T2 = T1 * 2`、`T3 = T1 * 3`，直到 `T11 = T1 * 11`）。如果只做内联，这 10 个下游算子全都变成 `(A + B) * N`。在最终生成的 GPU kernel 里，`A` 和 `B` 这两块显存会被重复读取 10 次，加法会被重复计算 10 次。对受内存带宽限制的 GPU 来说，这样的重复计算不划算。图遍历器记录了每个表达式被读取的次数（`max_reads`），一旦发现 `T1` 被下游读取的次数超过阈值，就触发 `realize_hint()`：与其每次都重新读 `A` 和 `B` 算加法，不如把 `T1` 算出来写到 L2 cache 或 HBM 里，下游直接读 `T1`。

（这两个片段来自笔记，它们和 7.7 节 `run_node` 的代码是两个版本：`has_exceeded_max_reads` 的分支在笔记里调用的是 `realize_hint()`，在骨架分析的代码里调用的是 `result.realize()`。）

### 两个阶段的分工

```
FX Graph (上游) --GraphLowering--> Inductor IR (AST 森林) --Scheduler--> Triton Kernels (后端)
```

图中把 Lowering 的输出称作"AST 森林"，指的是各个 `TensorBox` 里由闭包表示的表达式。

`GraphLowering` 负责把连续的 100 个 `add`、`mul`、`relu` 合成一棵树（一个 `Pointwise` IR 节点）。它的输出是若干长成大树的 `TensorBox`；如果没有触发 `realize`，这 100 个节点就等于 1 个 Buffer。

`Scheduler` 拿到的不再是 100 个碎节点，而是 lowering 输出的比如 3 个 `ComputedBuffer`（中间被强制 `realize` 了两次）。`Scheduler` 检查这 3 个 Buffer：它们各自独立地读写内存，但循环大小是不是一样，依赖关系有没有冲突。如果合适，`Scheduler` 在 kernel 级别把它们放进同一个 `triton.jit` 函数。

### 为什么不把融合全部留给调度器

因为 `Scheduler` 的图分析算法复杂度太高。如果 `GraphLowering` 不做这种 AST 级别的贪心内联，一个大模型会产生上万个微小的 `ComputedBuffer`。`Scheduler` 需要在 O(N²) 甚至更高的复杂度下，计算这上万个 Buffer 之间的读写依赖（read/write aliasing）、生命周期，以及能否做 loop fusion，编译时间会从几秒钟升到几十分钟。

两个阶段的分工可以概括如下：

- `GraphLowering` 负责局部贪心内联（local greedy inlining）：只要是没有分歧的一条线上的计算，直接合成一个公式，速度很快，几乎没有额外开销；遇到树太高、分叉太多，就立刻 realize 成物理 Buffer。
- `Scheduler` 负责全局物理调度（global physical scheduling）：接手那些因为各种原因被迫切断之后留下来的物理 Buffer，在 kernel 级别把它们的 `for` 循环拼在一起。

### 哪些计算在 Lowering 阶段被物化

把本章涉及的条件汇总起来，lowering 阶段的 inlining 和 realize 的分界如下：

| 可以 inline 的计算 | 在 lowering 阶段就被 realize 的计算 | 原因 |
|---|---|---|
| 逐元素计算：消费者通过 `make_loader()` 拿到生产者的 `inner_fn` | 规约 | 输出形状改变，需要独立的存储空间 |
| 视图：只修改索引映射 | fallback 和 extern kernel 的输入 | eager 操作需要数据在内存中 |
| | 输出节点 | 输出需要固定的布局 |
| | `inner_fn` 超过 100 个操作 | 防止 `RecursionError` |
| | 多用户并且超过读取阈值 | 避免重复计算 |
| | 跨 CUDA stream 的边界 | 防止跨 stream inlining |
| | buffer 重用（`should_realize_on_reuse`） | 原文未说明 |

调度器合并循环也有前提：几个 buffer 的循环大小要一样，依赖关系不能冲突；不满足时不合并。规约在 lowering 阶段被物化，它的循环结构与逐元素操作不同，所以 7.6 节的对比表把它列为融合边界。融合怎样决策见 [09-融合策略与调度](09-融合策略与调度.md)。

笔记里讨论这个话题的有两节，一节的标题是"graph 中的融合和 scheduler 的融合有什么区别"，另一节的标题是"有没有什么操作是 graph 可以 inline 的，但是 scheduler 要拆开的"。两节的正文相同，第二节的标题所问的那类操作，原文没有单独列出；上面这些条件来自本章各处引用的源码和说明。

## 7.13 观察 lowering 的过程

系统的调试路线和断点总表见 [18-动手调试-日志-断点与观察点](18-动手调试-日志-断点与观察点.md)。下面三种方法与本章的内容直接对应，可以在 CPU 上运行。

**看日志。** 用 `torch._logging.set_logs` 打开 Inductor 的调试日志：

```python
import torch
import torch._inductor.config as config
import logging

# 开启 Lowering 相关日志
torch._logging.set_logs(
    inductor=logging.DEBUG,
    output_code=logging.DEBUG,
)

@torch.compile(mode="default")
def simple_model(x, y):
    return torch.relu(x + y) * 2.0

x = torch.randn(4, 4, device="cpu")
y = torch.randn(4, 4, device="cpu")
result = simple_model(x, y)
print(f"Match: {torch.allclose(result, torch.relu(x + y) * 2.0)}")
```

要看的几点是：终端输出中 `GraphLowering.run` 的日志；每个 FX 节点被翻译成了哪种 IR 节点；最终有多少个 operation 和 buffer。

**设断点走一遍 `call_function`。** 用 pdb 或者 IDE 的调试器，在三个位置设断点：

```
断点 1: graph.py:1319  call_function()
    → 观察 target 是什么算子
    → 观察 args 的类型（TensorBox? StorageBox? scalar?）
    → 单步进入 lowerings[target] 观察返回值

断点 2: lowering.py:7001  mul() 函数
    → 观察 make_pointwise 如何构造 inner_fn
    → 观察 Pointwise.create() 的返回值

断点 3: ir.py:9420  TensorBox.create()
    → 观察 StorageBox 如何包装 Pointwise
    → 确认返回值的完整结构
```

要看的几点是：`lowerings` 字典中 `target` 对应的函数是什么；返回值的类型层次是不是 `TensorBox(StorageBox(Pointwise(...)))`；`inner_fn` 闭包捕获了哪些变量。

**验证 inlining 的效果。** 在 `graph.run()` 执行完毕之后观察 IR 的结构，比如在 `graph.py:2546` 的 `codegen()` 入口处设断点：

```python
import torch._inductor.virtualized as V

graph = V.graph
print("=== Operations ===")
for op in graph.operations:
    print(f"  {type(op).__name__}: {op.get_name()}")
    if hasattr(op, 'data') and hasattr(op.data, 'inner_fn'):
        print(f"    inner_fn: {op.data.inner_fn}")

print("=== Buffers ===")
for buf in graph.buffers:
    print(f"  {buf.get_name()}: dtype={buf.get_dtype()}, "
          f"size={buf.get_layout().size}")
```

如果 `relu(x + y)` 只产生一个 operation，说明 inlining 成功；inlining 之后中间 buffer 不应该存在；还可以看 `inner_fn` 闭包里能不能看到嵌套的 `ops.add` 和 `ops.relu`。

另外四种观察方法这里不再展开：用一个同时包含逐元素、规约和矩阵乘的模型观察三条 lowering 路径各自返回的 IR 节点类型；在 `ir.py:1541` 的 `Reduction.create()` 处观察不同大小的规约走哪条分支；在 lowering、依赖分析、Triton 代码生成三处观察 `V.ops` 的变化；用 `torch.log2` 观察分解与 inlining 的配合（分解发生在 Lowering 之前，分解出的 `log` 和 `mul` 被 inline 成一个 `Pointwise`）。它们连同完整的断点表见 [18-动手调试-日志-断点与观察点](18-动手调试-日志-断点与观察点.md)。

## 7.14 行号对照表

正文中的行号以骨架分析为准，它依据的是 PyTorch `main` 分支（commit `d63aab0`，2026-04-07）。编译器视角一文注明它的行号只作参考、应当用函数名搜索定位，其中与本章相关的几个行号列在第三列。核心类剖析的行号来自另一个没有注明版本的源码，列在第四列。"-"表示该文没有给出这个位置。

`graph.py` 与 `compile_fx.py`：

| 位置 | 骨架分析 | 编译器视角 | 核心类剖析 |
|---|---|---|---|
| `GraphLowering` 类定义 | `graph.py:356` | `graph.py:356` | `graph.py:288` |
| `__init__` 的参数列表 | - | - | `graph.py:291-312` |
| `run()` | `graph.py:1049` | - | - |
| `placeholder()` | `graph.py:1209` | - | `graph.py:1060` |
| `call_function()` | `graph.py:1319`（到 1476） | - | `graph.py:1163` |
| `get_attr()` | `graph.py:1486` | - | - |
| `output()` | `graph.py:1547` | - | `graph.py:1334` |
| `finalize()` | `graph.py:1655` | - | - |
| `run_node()` | `graph.py:1774`（到 2186） | - | - |
| `codegen()` | `graph.py:2546` | - | - |
| `compile_fx_inner()` | - | - | `compile_fx.py:707` |
| Phase 0 的创建与运行 | - | - | `compile_fx.py` 约 1316-1346 |
| Phase 1 的创建与运行 | `compile_fx.py:1473`，`graph.run()` 在 1503-1508 | - | `compile_fx.py` 约 1348-1377，`graph.run()` 在 1376 |
| `graph.compile_to_module()` | `compile_fx.py:1535` | - | - |

`lowering.py`：

| 位置 | 骨架分析 | 编译器视角 | 核心类剖析 |
|---|---|---|---|
| `lowerings`、`user_lowerings`、`fallbacks` | `lowering.py:115-117` | `lowering.py` | `lowerings` 在 `lowering.py:100` |
| `_register_lowering` | - | - | `lowering.py:402` |
| `register_lowering` | `lowering.py:528` | `lowering.py:528` | `lowering.py:457` |
| `broadcast_symbolic_shapes` | `lowering.py:549-572` | - | - |
| `make_pointwise` | `lowering.py:668`（到 770） | `lowering.py:668` | `lowering.py:556` |
| `register_pointwise` | `lowering.py:997` | - | `lowering.py:813` |
| `make_reduction` | `lowering.py:6644`（到 6671） | - | `lowering.py:5824` |
| `make_fallback` | `lowering.py:2506`（到 2561），断言在 2513-2542 | - | `lowering.py:1981` |
| `fallback_handler` | - | - | `lowering.py:1870` |
| `cat` | - | `lowering.py:1986` | - |
| `mul` | `lowering.py:7001`（到 7008） | `lowering.py:7001` | - |
| `sum_` | `lowering.py:7096`（到 7104） | - | - |
| `avg_pool2d`、`_avg_poolnd` | `lowering.py:6688-6703`、`6036-6135` | - | - |
| `add` 的注册 | `lowering.py:7279` | `lowering.py:7279` | - |

`ir.py`。各个类的定义行号已经标在 7.7 节的类层次图里，这里只列出有出入的或者图中没有的位置：

| 位置 | 行号 |
|---|---|
| `Pointwise.create()` | `ir.py:1004`（编译器视角）；`Pointwise` 类在 `ir.py:1105`，`make_loader()` 在 `ir.py:1106` |
| `Reduction.create()` 的决策逻辑 | `ir.py:1541-1740` |
| 视图类 | `BaseView` 在 `ir.py:2878`，视图类到 3600 |
| `FlexibleLayout` | `ir.py:4145`（到 4554） |
| `FallbackKernel` | `ir.py:6824`（核心类剖析给出的类定义位置）；调用栈中 `FallbackKernel.create()` 在 `ir.py:6181`，与 `ExternKernel` 相同 |
| `TensorBox.create()`（断点） | `ir.py:9420` |
| `StorageBox.realize()` | `ir.py:9443-9470` |

其他文件：

| 位置 | 行号 |
|---|---|
| `ops_wrapper` | 骨架分析标为 `ir.py` |
| `Virtualized<T>` 类 | `virtualized.py:112`（到 159） |
| `_set_handler` | `virtualized.py:125`（核心类剖析） |
| `V` 实例的定义（`_ops`、`_graph`、`_kernel`） | `virtualized.py:187-196` |
| `_V` 统一访问类 | `virtualized.py:364` |
| `RecordLoadStore` 的使用（断点） | `dependencies.py:680` |
| `tuned_mm` | `torch/_inductor/kernel/mm.py:663`（核心类剖析） |
| `select_decomp_table` | `decomposition.py:964-973` |
| `silu` 分解 | `decomposition.py:250` |
| `addmm` 条件分解 | `decomposition.py:378-415` |

## 小结

把本章的各个部分与编译器里的概念对应起来：

| 编译器概念 | Inductor 实现 | 说明 |
|-----------|-------------|------|
| 前端解析器 | `GraphLowering` + FX Interpreter | 遍历 FX 图，逐节点翻译 |
| 语义规则表 | `lowerings` 字典 | ATen 算子到 IR 构建函数的映射 |
| 语义动作 | lowering 函数（如 `tuned_mm`、`register_pointwise` 产出的函数） | 每个算子的翻译规则 |
| IR 指令选择 | `Pointwise` / `Reduction` / `FallbackKernel` / Template | 根据算子的计算模式选择 IR 节点类型 |
| 符号表 | `graph_inputs` / `graph_outputs` / `name_to_buffer` | 名称与 IR 节点的映射 |
| 横切关注点 | `_register_lowering` 的 wrapper（类型提升、广播、IR 校验） | 所有 lowering 共享的预处理逻辑 |
| 回退执行 | `FallbackKernel` | 不能生成代码的算子回退到 eager 模式 |

本章最重要的几点是：

1. Lowering 由三部分组成：`GraphLowering` 驱动 FX 图的遍历，`lowerings` 注册表存放每个 ATen 算子的翻译规则，`ir.py` 定义翻译的产物。`call_function` 只负责查表和分发，IR 的构建写在各个 lowering 函数里；注册表的做法让新算子的规则可以加在任何 Python 文件中，不需要修改 `GraphLowering`。
2. 逐元素、规约、fallback 三类规则的产物不同。`make_pointwise` 产出的 `Pointwise` 节点默认不 realize，可以被 inline 进消费者；`make_reduction` 产出的 `Reduction` 节点立即 realize；`make_fallback` 要求算子的输入全部 realize，因为 eager 操作只能读内存里的数据。
3. inlining 靠 `inner_fn` 闭包的组合实现：`make_loader()` 把生产者的 `inner_fn` 交给消费者。`run_node` 按照 `inner_fn` 的大小、被读取的次数、是否输出等条件调用 `realize()`，把 `Pointwise` 包成带名字的 `ComputedBuffer` 并注册到 `V.graph`。不加限制地内联会导致 `RecursionError` 和重复计算。
4. Lowering 阶段的 inlining 和调度阶段的融合不在同一个层面：前者把一条线上的逐元素计算合成一个表达式，后者把循环大小相同、互不冲突的 buffer 放进同一个 kernel。Lowering 先做局部内联，是为了不让调度器面对上万个微小的 buffer。
5. 处理算子的策略分三层：分解优先，自定义 lowering 其次，fallback 最后。分解把复杂算子拆成基础操作，inlining 再把基础操作合回一个节点，`log2` 的例子说明了这两者的配合。
