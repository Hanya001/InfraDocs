# 05 MLIR 在编译器学科中的位置

这一章回答两个问题。第一个问题是中间表示（Intermediate Representation，IR）应当怎样表示：编译器历史上的 IR 表示可以归为三种流派，各有所长，MLIR 选取了其中一种并做了修改，选取的理由和这种选取带来的结果都在这一章说明。第二个问题是 MLIR 在选定的表示之上增加了什么：五个基本概念（Operation、Region、Block、Attribute、Type），所有数据流赖以建立的 SSA 形式，以及让它区别于 LLVM IR 的可扩展机制，也就是 dialect。后面各章讨论 IR 怎样表示、构造、遍历、重写和销毁，用的都是这一章建立的概念。

## 编译流水线与中间表示

编译器教材的开篇都会画出下面这条流水线，例如 Aho 等人的 *Compilers: Principles, Techniques, and Tools*，即 Dragon Book [Aho 2006]：

```text
源代码 → [词法分析] → [语法分析] → [语义分析] → [中间代码生成]
                                                       │
                                                       ▼
                  机器码 ← [代码生成] ← [优化] ← [中间表示优化]
```

这条流水线里反复出现的是 IR。从源代码到机器码，编译器几乎不会一步翻译到位，而是在中间设置一个或多个 IR，让前端（把源语言翻译成 IR）和后端（把 IR 翻译成机器码）彼此独立。Dragon Book 第 8 章用一整章讨论中间代码生成，因为 IR 是编译器架构的枢纽。

前端和后端独立的直接好处是两者可以自由组合。假设有 M 种源语言、N 种目标机器，没有统一的 IR 时要写 M×N 套编译器；有了统一的 IR，只需要 M 套前端和 N 套后端，数量从 M×N 降到 M+N。这个设想可以追溯到 20 世纪 60 年代的 UNCOL，后来被 LLVM、.NET CLR 和 Java JVM 反复验证。

IR 的作用不止于连接前后端，Dragon Book 第 9 章讲的是它的另一个用途：优化。常量传播、死代码消除、公共子表达式消除、循环不变量外提，这些优化都作用在 IR 上。一个设计良好的 IR 让优化算法不必关心源语言和目标机器的细节，只面对程序的计算结构。IR 的设计因此直接决定了编译器能做多少优化、能做到什么程度。

这一章的核心问题由此而来：在编译器学科里，IR 应当怎样表示？不同的表示流派各有什么取舍？MLIR 选择了哪一派，为什么？

## IR 表示的三种流派

Dragon Book 第 8.4 节把中间表示分成"面向树"和"面向三地址"两类。把视野放宽，编译器历史上的 IR 表示可以归为三种流派，每一种对应一种把程序抽象成数据结构的方式。

抽象语法树（Abstract Syntax Tree，AST）最接近源代码的结构。它是一棵树，内部节点是运算符，叶子是操作数。Clang 用 AST 表示 C/C++ 源码，Roslyn 用 AST 表示 C#。AST 的长处是形状与源码一致，类型检查、作用域分析这些前端工作适合直接在树上做。它不适合数据流优化：赋值 `a = b + c` 在 AST 里是一棵深度为 2 的子树，要分析"哪个变量在哪里被使用"，需要在树上反复上下走。

三地址码（Three-Address Code，TAC）是 Dragon Book 第 8.3 节定义的形式：每条指令最多三个操作数、一个运算，所有指令排成线性的序列。

```text
t1 = b + c
a  = t1
```

LLVM IR 和 GCC 的 GIMPLE 都是三地址码。线性结构让数据流分析变得自然，因为每条指令都显式写出自己的输入（操作数）和输出（结果），分析"值怎样流动"就是在指令序列上跟踪。代价是失去了 AST 的层次结构，控制流必须用显式的跳转和基本块来表达。

图 IR（Graph IR）不用线性序列，而是把数据依赖直接画成图。最经典的是 Cliff Click 提出的 Sea of Nodes [Click 1995]，Java 的 Graal 编译器采用了它。在 Sea of Nodes 里，每个值是一个节点，数据依赖和控制依赖都是边，编译器直接在一幅大图上做优化。图 IR 显式地建模了依赖关系，并行度自动暴露出来；代价是数据结构和算法都比线性序列复杂得多。

| 流派 | 代表 | 结构 | 擅长 | 不擅长 |
|---|---|---|---|---|
| AST | Clang AST、Roslyn | 树（嵌套） | 前端分析、类型检查 | 数据流优化 |
| 三地址码 | LLVM IR、GIMPLE | 线性序列 + 基本块 | 数据流分析 | 表达层次结构 |
| 图 IR | Sea of Nodes（Graal） | 显式依赖图 | 暴露并行度、依赖追踪 | 数据结构复杂 |

## MLIR 的选择：三地址码的主体加上显式的数据流边

MLIR（Multi-Level Intermediate Representation，多级中间表示）由 Chris Lattner 等人在 2019 年提出 [Lattner 2020]。它把三地址码和图 IR 合起来用：主体是类三地址码，同时显式地建模数据流边。MLIR 的 IR 是一个任意多元（N-ary）的 SSA 图，每个 Operation（操作，MLIR 的指令）可以有任意多个输入和输出，输入和输出之间的连接关系，也就是谁的数据流给谁，由 use-def 链显式维护。MLIR 自己的命名不区分方向，把维护这些连接的机制统称为 use-def（头文件名是 `UseDefLists.h`）；按方向细分，从定义出发列出使用的 def-use chain 在 MLIR 里叫 use-list，见 [09-def-use-chain与use-list](09-def-use-chain与use-list.md)。

两个方向的选择都有理由。不全部采用 AST，是因为 MLIR 要服务从高层神经网络图到机器码的全栈编译，高层不需要与某种源代码的形状一致。不全部采用 Sea of Nodes 那样的纯图，一方面是因为图 IR 的工程复杂度高，另一方面是因为 MLIR 要保留层次结构，一个 Operation 可以嵌套包含一整个子 IR，见 [08-Block-Region与控制流](08-Block-Region与控制流.md)。MLIR 把文本形式的 IR 解析回内存对象时也不经过 AST，见 [17-type的parse-print往返](17-type的parse-print往返.md)。

MLIR 的新意不在于把两种表示合并，而在于提出了一组让这种合并可行的抽象，其中最核心的两个是"一切皆 Operation"和 dialect，下一节说明它们的含义。三地址码和图 IR 本身都是编译器学科长期积累下来的表示方式。读 MLIR 的源码时会反复遇到 Dragon Book 第 8、9 章里的概念，例如基本块、数据流分析和死代码消除；MLIR 没有重新发明这些原理，它做的是把已有的原理放进一个可扩展的框架。

## MLIR 的五个基本概念

早期的 LLVM IR 有一套固定的指令集，MLIR 不再预先规定指令，而是提供一套用来定义 IR 的通用语法框架。无论要表达的是接近汇编的底层抽象还是高层的张量运算，搭建任何一层 IR 用的都是同样的五个元素。它们分成两组：结构层级（Operation、Region、Block）构成嵌套的骨架，元数据层级（Attribute、Type）描述 Operation 和数据的状态。

### 结构层级：Operation、Region、Block

这三个元素构成 MLIR 的结构树，决定谁包含谁。

Operation 是 MLIR 中最基础的执行单元和结构单元。传统编译器里，指令、函数、模块是完全不同的概念；MLIR 里一切皆 Operation：一条加法指令是 Operation，一个函数定义是 Operation，最顶层的整个模块也是 Operation。

```mlir
%res = arith.addi %a, %b                  // 加法指令，是一个 Operation
func.func @my_func() { ... }              // 函数定义，也是一个 Operation
builtin.module { ... }                    // 整个模块，还是一个 Operation
```

一个 Operation 接收输入（operand，操作数），产生输出（result，结果），可以挂载属性（attribute），也可以嵌套区域（region）。统一的表示简化了遍历和变换，因为处理所有层次只需要一套机制；代价是需要额外的约定（trait、interface）来区分一个 Operation 是不是函数这一类问题。

Region（区域）是挂载在 Operation 内部的代码块容器，用来表达闭包、作用域或层次化结构。Region 本身没有语义，它的语义由包裹它的 Operation 解释。一个 `for` 循环的循环体是一个 Region；一个 `if` 判断的 `then` 分支是一个 Region，`else` 分支是另一个 Region；函数内部的代码也是一个 Region。Region 提供词法作用域，Region 内部定义的值默认不能被外部直接访问。

Block（基本块）是 Region 内部的组成部分，是一段没有内部控制流分支、顺序执行的 Operation 序列，也就是 Dragon Book 第 8 章定义的基本块。一个 Region 至少包含一个 Block，称为入口块（entry block）；如果涉及跳转，例如循环底部的条件跳转，Region 就会被切分成多个 Block。

Block 有一处设计与传统的 LLVM 不同：Block 可以像函数一样带有参数，称为 Block argument。在传统的 LLVM 里，基本块之间传递值要用复杂的 φ 节点；在 MLIR 里，控制流从一个 Block 跳到另一个 Block 时直接传参。Block argument 是 MLIR 对 SSA φ 节点的替代，见 [08-Block-Region与控制流](08-Block-Region与控制流.md)。

三个元素相互嵌套：Operation 包含 Region，Region 包含 Block，Block 又包含 Operation，可以无限递归下去。

```text
Operation ──包含──► Region ──包含──► Block ──包含──► Operation ──► ...
```

### 元数据层级：Attribute、Type

这两个元素不构成骨架，用来精确描述 Operation 和数据的状态。

Attribute（属性）是附加在 Operation 上、在编译阶段就已完全确定的静态信息，不是程序运行时流动的数据。函数的名字（如 `"@main"`）、卷积操作的步长和填充大小（如 `strides = [1, 1]`）、一整块静态的权重数据（Dense Elements Attribute），都是 Attribute。它们直接影响 Operation 的行为，但不需要分配寄存器或内存来保存运行时的值。

Type（类型）定义 Operation 在运行时处理的数据（operand 和 result）的形态、大小和解释方式。标量有 `i32`（32 位整数）、`f64`（双精度浮点数），复杂类型有 `tensor<4x4xf32>`（4×4 的 32 位浮点张量）、`memref<?x8xf32>`（动态大小的内存引用）。MLIR 是强类型系统，每一根连接两个 Operation 的数据线（Value，值）都必须有明确的 Type。

"基本块"这个概念来自 Dragon Book 第 8.3 节，"属性"对应编译期常量折叠所需的静态信息（Dragon Book 第 8.5 节）。MLIR 没有另造术语，而是沿用编译器教材的词汇。operand 与 attribute 之间的区分是 MLIR 可分析性的根基，见 [07-Operation](07-Operation.md)。

这五个抽象通用而且彼此正交。MLIR 用同一套表示，既能描述高层的神经网络图（如 TensorFlow 的图），也能描述最底层的寄存器分配代码。

## SSA 形式与支配关系

MLIR 的所有数据流都建立在 SSA（Static Single Assignment，静态单赋值）形式之上。SSA 出自 Cytron 等人 1991 年的论文 [Cytron 1991]，是现代编译器的共同选择，LLVM、MLIR 和 Graal 都基于它，GCC 的 GIMPLE 也部分基于它。

SSA 的要求有两条：每个值在它的作用域内只被定义一次，这是名字里"single assignment"的意思；这个定义必须支配（dominate）所有使用它的地方，这是"static"的意思。

下面这段非 SSA 代码里，变量 `x` 被赋值了两次：

```text
// 非 SSA：x 被赋值两次
if (cond) {
    x = 1;
} else {
    x = 2;
}
print(x);    // 这里的 x 是 1 还是 2？取决于控制流
```

转成 SSA 形式时，每个赋值引入一个新的名字，控制流的汇合被显式表达出来：

```text
if (cond) {
    x1 = 1;
} else {
    x2 = 2;
}
x3 = φ(x1, x2);   // φ 节点：根据来自哪个分支选择 x1 或 x2
print(x3);
```

转换之后，每个名字（`x1`、`x2`、`x3`）只被定义一次。`φ` 是 SSA 引入的特殊函数，表示在控制流汇合处根据来路选择哪个定义。MLIR 用 Block argument 取代了 φ 节点，SSA 的核心不变量不变。

### 支配关系

"定义支配使用"里的支配是一个图论概念。给定控制流图（Control Flow Graph，CFG），如果从入口节点到节点 N 的每一条路径都经过节点 D，就说 D 支配 N，记作 `D dom N`。每个节点支配自己。

支配关系构成一棵支配树（dominator tree），可以用 Lengauer-Tarjan 算法高效构造 [Lengauer 1979]。SSA 形式要求一个值的定义点支配它的所有使用点，这保证了执行到使用这个值的地方时，这个值一定已经算出；否则就是使用了未定义的值。支配关系在两处直接起作用：Block argument 用它取代 φ 节点（见 [08-Block-Region与控制流](08-Block-Region与控制流.md)），构造 IR 时靠构造的顺序来保证支配关系（见 [13-use-def链的形成](13-use-def链的形成.md)）。

SSA 带来三条性质：

1. 每个使用的唯一定义立即可得，用 O(1) 时间就能回答"这个操作数是谁算出来的"。
2. 每个定义的所有用户都可以遍历，用 O(users) 时间枚举"这个结果被谁用了"。
3. 死代码消除（dead code elimination，DCE）变得自然，没有使用者的定义就是死的，可以直接删除。

这三条性质是 def-use chain 的物理实现（见 [09-def-use-chain与use-list](09-def-use-chain与use-list.md)）以及 erase 与死代码消除（见 [15-replaceOp-RAUW与erase](15-replaceOp-RAUW与erase.md)）的依据；沿 use-list 遍历使用者的方法在 [10-遍历IR](10-遍历IR.md) 里讲。

### MLIR 怎样实现 SSA

MLIR 用一组数据结构维护 SSA 的不变量，要点有三条：

- 每个值的定义端是一个容器，即 OpResult 或 BlockArgument（见 [07-Operation](07-Operation.md)）。
- 这个容器持有一个使用链的链头（`firstUse`），指向所有使用它的地方。
- 每个使用是一个 OpOperand，它既知道自己引用的值（指向定义端），又串在使用链里。

```text
Value（定义端）
  └─ firstUse ──► [OpOperand A] ──► [OpOperand B] ──► nullptr
                     │                  │
                  owner=opX          owner=opY
                  (opX 的某个操作数引用了这个 Value)
```

这幅图是 def-use chain（定义-使用链）的物理实现，MLIR 称之为 use-list。MLIR 源码里到处可见的 `use`、`def`、`getDefiningOp` 这些名字，指的都是 SSA 下定义与使用之间的关系。两个查询方向的区别、`OpOperand` 的字段，以及这条链表为什么用指针的指针，在 [09-def-use-chain与use-list](09-def-use-chain与use-list.md) 里逐行讲。

## 可扩展性：dialect 机制

如果不考虑可扩展性，MLIR 看起来只是又一个基于 SSA 的三地址码，与 LLVM IR 差别不大。两者的区别在于 MLIR 是可扩展的（extensible）。

LLVM IR 有一套固定的指令集。`add`、`load`、`store`、`call` 等指令由 LLVM 项目预先定义，使用者不能给 LLVM IR 增加一条新指令，除非修改 LLVM 源码并发布新版本。它相当于一套固定的汇编语言。对 LLVM 的定位来说这是合理的：LLVM 是 C/C++/Rust 等语言的通用后端，处在编译栈的较低层，需要的是稳定的、通用的指令。

MLIR 要覆盖的是整个编译栈：从最高层的神经网络计算图（TensorFlow 的图、PyTorch 的图），到中间的算子层，到循环与张量层（`scf`、`linalg`），再到 LLVM IR 层，最后到机器码。这些层次的"指令"差别很大：神经网络层有 `softmax`、`conv2d`，循环层有 `for`、`if`，机器层有 `add`、`mul`。固定的指令集装不下这些语义。

MLIR 的解决办法是 dialect（方言）机制：任何人都可以定义自己的"指令集"，也就是一个 dialect，不限于 MLIR 项目本身。每个 dialect 提供一组 Operation、Type 和 Attribute，像插件一样加载到 MLIR 的 context 里。例如：

- `arith` dialect 提供 `addi`、`mulf` 等算术运算；
- `func` dialect 提供 `func.func`、`func.call` 等函数抽象；
- `llvm` dialect 把 LLVM IR 的指令包装成 Operation；
- 用户可以定义自己的 dialect，例如 NorthStar 教程里的 `north_star` dialect。

```mlir
%1 = arith.addi %a, %b : i32                              // arith dialect 的 addi
%2 = "north_star.softmax"(%1) <{axis = 1 : i64}>          // north_star dialect 的 softmax
```

核心方言的层次关系见 [01-MLIR的Dialect体系](01-MLIR的Dialect体系.md)；Triton 用这套机制定义自己方言的做法见 [../04-Triton编译器/06-MLIR基础设施与TTIR.md](../04-Triton编译器/06-MLIR基础设施与TTIR.md)。dialect 加载进 context 的过程见 [06-MLIRContext](06-MLIRContext.md)，用声明式的 `.td` 文件定义 Operation 的方法见 [12-Operation-create与尾分配](12-Operation-create与尾分配.md)。

## 多层次 IR 与渐进式 lowering

dialect 机制带来的结果是，MLIR 的编译过程不是"源程序到一个 IR 再到机器码"，而是"源程序到高层 dialect，到中层 dialect，……，到 LLVM dialect，到 LLVM IR，到机器码"。每一层是一个 dialect，相邻两层之间通过 Conversion（转换，也就是 lowering）把高层的 op 翻译成低层的 op。高层语义逐步下沉的过程叫渐进式 lowering（progressive lowering）。

```text
神经网络图 dialect ──lowering──► 算子 dialect ──lowering──► 循环/张量 dialect
                                                                 │
                                                                 ▼
              机器码 ◄── LLVM IR ◄── LLVM dialect ◄───────────── ...
```

这是 MLIR 论文 [Lattner 2020] 的核心论点：编译器应当有多层、可组合的 IR，而不是单独的一层。每一层 IR 只负责它那个抽象层次，层与层之间用 lowering 衔接。与"一个 IR 通吃所有层次"相比，这样分工更清晰，每一层的优化也可以做得更精准。

lowering 在实现上是一组重写规则，用它们把高层 op 替换成低层 op。重写机制由三部分组成：匹配与改写（见 [14-matchAndRewrite](14-matchAndRewrite.md)）、替换与删除的原子动作（见 [15-replaceOp-RAUW与erase](15-replaceOp-RAUW与erase.md)）、驱动规则反复执行的工作表（见 [16-驱动-工作表与监听者](16-驱动-工作表与监听者.md)）。它们是 lowering 的核心操作。

## IR 生命周期对应的四个问题

后面的章节围绕 IR 的生命周期展开，回答四个问题。每个问题对应编译器学科里的一个主题：

| 问题 | 对应的编译器学科主题 |
|---|---|
| IR 长什么样？ | IR 表示理论 |
| IR 怎么造出来？ | 前端语义分析到 IR 构造 |
| IR 怎么改？ | 项重写系统、优化 |
| IR 怎样安全销毁？ | 不变量维护、死代码消除 |

贯穿这四个问题的是 SSA 不变量、def-use chain 和 use-list。构建、重写、销毁，每一种数据流操作都建立在这些不变量之上。

## 小结

MLIR 是编译器学科谱系中的一员。三地址码的形式来自 Dragon Book 第 8 章，SSA 的数学基础来自 Cytron 等人 1991 年的工作，显式的数据流边来自 Sea of Nodes。它与 LLVM IR 的区别在于可扩展和多层次：dialect 机制让任何人都能定义自己的指令集，渐进式 lowering 让编译栈从神经网络图一路下沉到机器码，而 LLVM IR 是固定的指令集、单独的一层 IR。一切皆 Operation 是它的统一抽象，指令、函数、模块的差别由 trait 和 interface 表达。五个基本概念分成结构层级（Operation、Region、Block）和元数据层级（Attribute、Type）。SSA 形式是它的数学基础，"每个值只定义一次、定义支配使用"这条不变量由 def-use chain 在物理上实现，在构造时自动维护，在重写和销毁时保持。

## 参考文献

- [Aho 2006] Aho, Lam, Sethi, Ullman. *Compilers: Principles, Techniques, and Tools* (2nd ed.). Addison-Wesley, 2006. 即 Dragon Book，第 8 章讲中间代码生成，第 9 章讲机器无关优化。
- [Click 1995] Cliff Click. "Combining Analyses, Combining Optimizations." PhD Thesis, Rice University, 1995. Sea of Nodes 的提出。
- [Cytron 1991] Ron Cytron, Jeanne Ferrante, Barry Rosen, Mark Wegman, Kenneth Zadeck. "Efficiently Computing Static Single Assignment Form and the Control Dependence Graph." *ACM TOPLAS*, 13(4), 1991. SSA 形式的奠基论文。
- [Lattner 2020] Chris Lattner, Jacques Pienaar, Mehdi Amini, et al. "MLIR: Scaling Compiler Infrastructure for Domain Specific Computation." CGO 2021. arXiv:2002.11054.
- [Lengauer 1979] Thomas Lengauer, Robert Tarjan. "A Fast Algorithm for Finding Dominators in a Flowgraph." *ACM TOPLAS*, 1(1), 1979. 支配树的经典构造算法。
