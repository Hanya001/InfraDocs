# 07 Operation：部件语义与操作数、属性的分野

Operation 是 MLIR IR 里唯一的节点类型：一次加法是 Operation，一个函数是 Operation，整个模块也是 Operation。本章回答两个问题。第一，一个 Operation 在逻辑上由哪些部件组成，每个部件回答关于这个 Operation 的什么问题。第二，操作数（operand）和属性（attribute）都挂在 Operation 上，两者的语义有什么不同。

本章只讲逻辑部件。这些部件在内存里怎样布局，见 [12-Operation-create与尾分配](12-Operation-create与尾分配.md)；操作数的 use-list 怎样实现，见 [09-def-use-chain与use-list](09-def-use-chain与use-list.md)；Operation 怎样嵌套在 Block 和 Region 里，见 [08-Block-Region与控制流](08-Block-Region与控制流.md)。本章的源码行号基于 LLVM 19.1.7。

## 把编译器 IR 抽象为图

*Dragon Book* 第 8.3 节把三地址码指令形式化为"运算符 + 一组操作数 + 一个结果"。这个定义说明，编译器的中间表示可以抽象为一幅图 $G = (V, E)$：节点是指令，边是数据依赖，也就是一条指令的结果成为另一条指令的操作数。图模型能表达什么，决定了编译优化能做多少事。常见的抽象有三种：

| 抽象层 | 典型实现 | 特点 |
|---|---|---|
| AST（语法树） | Clang AST | 形如源码，嵌套深，适合类型检查；不适合数据流分析 |
| 三地址码 | LLVM IR、MLIR SSA | 扁平化，每条指令 1-2 个输入、1 个输出；适合数据流优化 |
| 图 IR | Sea-of-Nodes、MLIR 的 use-def 链 | 显式表示数据依赖边；自动暴露并行度 |

MLIR 选择的是类三地址码、但允许任意多边的 SSA 图：每条 Operation 可以有多个输入（operands）和多个输出（results），节点之间的连通关系完全由 use-def 链定义。

不同的 IR 设计，差别在于节点有哪些种类、边有哪些种类。MLIR 的回答是：节点只有一种，即 Operation，一切计算单元都是 Operation；边有两类，一类是数据流边（operand），另一类是结构边（Region 包含 Block，Block 包含 Operation）。这是 MLIR 与传统编译器最明显的区别。在 LLVM 里，`Instruction`、`Function`、`BasicBlock`、`Module` 是四个不同的类；在 MLIR 里它们都是 Operation，差异由 trait 和 interface 表达。

## SSA 形式

SSA（Static Single Assignment，静态单赋值）是 LLVM 和 MLIR 的基础，它的直观含义见 [05-MLIR在编译器学科中的位置](05-MLIR在编译器学科中的位置.md)。这里回顾它的规则和它带来的好处。规则是：每个值在它的作用域内只被定义一次（"static"），并且这个定义必须支配（dominance）所有使用点。好处有三条。

第一，每个使用点的唯一定义立即可得，获取定义者是 O(1) 的。第二，每个定义的所有使用者都可以遍历到，枚举使用者是 O(users) 的。第三，死代码消除（dead code elimination，DCE）可以直接实现：遍历每条 def-use 链，标记活跃性，删除没有可达用户的值。

MLIR 用一个双向的二部图实现这个模型。`Value` 持有 `firstUse` 链表头，指向所有以它为操作数的 `OpOperand`；每个 `OpOperand` 持有指针，指回它引用的 `Value`。这就是 use-def 链。链表节点的结构以及插入、删除的实现见第 09 章。

## 四类连接关系

MLIR 的 IR 不是一张平坦的邻接表，而是一个分层的结构：Operation、Block、Region 三类节点通过侵入式链表和侵入式的 use-def 链交织在一起。IR 里一共存在四种连接关系，前三种各用一种数据结构实现，四种关系各自独立运转，又互相制约：

```text
Operation A                      Operation B
+------------+                   +-------------+
| OpResult   | ------+           | OpOperand 0 |   <- 数据流边（use-def 链）
|            |       +---------> | OpOperand 1 |   <- 也是数据流边
+------------+                   +-------------+
     |                                |
     v  属于 Block 的 iplist           v  属于 Block 的 iplist    <- 结构边（iplist）
+---------------- Block ----------------------------+
|                                                 |
+-------------------------------------------------+
     |
     v  属于 Region 的 iplist                                  <- 结构边（iplist）
+---------------- Region ---------------------------+
|                                                 |
+-------------------------------------------------+

Block A 里的 TerminatorOp  --BlockOperand-->  Block B   <- 控制流边（BlockOperand + use-list）
```

四种连接关系分别是：

- **数据流边（use-def 链）**：从 `OpResult` 指向使用它的 `OpOperand`，是侵入式的双向链表，维护 SSA 数据依赖。
- **结构边（iplist）**：Operation 属于 Block，Block 属于 Region，用 LLVM 的 `iplist` 维护谁嵌套在谁里面。
- **控制流边**：terminator 的 `BlockOperand` 指向后继 Block。这条边没有单独的数据结构，对前驱的遍历借助 use-list 完成，见第 10 章。
- **操作数与属性的语义分野**：只有 operand 参与数据流图，attribute 不参与。这个区分没有对应的数据结构，也被称为"零架构边"，它是 MLIR 可以分析、可以重写的前提，本章后面详细讨论。

## `Operation` 类的声明

`MLIR-Tutorial/third_party/llvm-project/mlir/include/mlir/IR/Operation.h` 第 31-88 行是 `Operation` 的类定义，它是 MLIR 中最核心的类。其中第 84-88 行的声明如下：

```cpp
// Operation.h:84-88
class alignas(8) Operation final
    : public llvm::ilist_node_with_parent<Operation, Block>,
      private llvm::TrailingObjects<Operation, detail::OperandStorage,
                                    detail::OpProperties, BlockOperand,
                                    Region, OpOperand>
```

这段声明有三个要点。

第一，`Operation` 继承 `ilist_node_with_parent<Operation, Block>`。`Operation` 本身就是一个双向链表节点，通过 LLVM 的侵入式链表（intrusive list）挂在 `Block` 里。所以把一个 `Operation` 插入 `Block`、或者从 `Block` 里移除，都是 O(1) 的。`Operation` 自己就是链表节点，不需要外层再包一个节点对象。链表的细节见第 08 章。

第二，`Operation` 私有继承 `TrailingObjects<...>`。这是 LLVM 的尾分配（trailing objects）框架，它允许在堆上一次性分配 `Operation` 的主体和一批附属对象（`OperandStorage`、`OpProperties`、`BlockOperand`、`Region`、`OpOperand`），不需要额外的 malloc。

第三，`alignas(8)`。尾分配要靠指针算术来定位各个附属对象，这些算术要求内存块按 8 字节对齐。

尾分配本质上是 `create` 时的分配技巧，脱离 `create` 讲布局没有依据，所以尾分配的内存布局和 `Operation::create` 里的分配过程放在第 12 章一起讲。本章只讨论 `Operation` 的逻辑部件。

## `Operation` 的字段

抛开尾分配的内存布局，一个 Operation 在逻辑上由下面这些成员描述。它们是 `Operation.h` 第 1035-1066 行的私有字段：

```cpp
private:
  Block *block = nullptr;                             // :1035  我属于哪个 Block（nullptr = 游离）
  Location location;                                  // :1039  源码位置（用于诊断/调试）
  mutable unsigned orderIndex = 0;                    // :1043  块内序号（遍历优化）
  const unsigned numResults;                          // :1045  结果数量
  const unsigned numSuccs;                            // :1046  后继数量（terminator 才有）
  const unsigned numRegions : 23;                     // :1047  region 数量（23 位域）
  bool hasOperandStorage : 1;                         // :1052  是否有操作数存储
  unsigned char propertiesStorageSize : 8;            // :1057  properties 存储大小（size/8）
  OperationName name;                                 // :1063  操作名，如 "arith.addi"
  DictionaryAttr attrs;                               // :1066  属性字典
```

这些成员并不直接存储 operands、results、regions、successors。后四者都在 `Operation` 主体之前的前缀区或主体之后的尾分配区里，见第 12 章。每个字段回答一个关于这个 Operation 的问题：

| 字段 | 回答的问题 | 逻辑角色 |
|---|---|---|
| `name` | 这个 Operation 是哪种运算 | 身份 |
| `location` | 它来自源码的哪一行 | 追溯（诊断用） |
| `block` | 它挂在哪个块里 | 结构归属 |
| `numResults` | 它产出几个值 | 输出 |
| `numRegions` | 它包含几个 region | 嵌套 |
| `numSuccs` | 它有几个后继块 | 控制流 |
| `attrs` | 它有哪些编译期属性 | 静态配置 |
| 操作数（尾分配） | 它用谁的结果作为输入 | 数据流输入 |

### name：Operation 的身份

`name` 的类型是 `OperationName`，形如 `"arith.addi"`、`"func.func"`、`"north_star.softmax"`，由一个方言（dialect）前缀和一个 op 名组成。它回答"这个 Operation 是哪种运算"。

`name` 不只是一个字符串。`OperationName` 内部持有一个指向 `OperationName::Impl` 的指针，这些 `Impl` 由 `MLIRContext` 持有（见 [06-MLIRContext](06-MLIRContext.md) 里的 `operations` 表）。`Impl` 上记录了这个 op 是否已注册、有哪些 trait 和 interface、properties 的元信息等。所以 `name` 是身份和元信息的合一。

### location：源码位置

每个 `Operation` 都带一个 `Location`（定义在 `MLIR-Tutorial/third_party/llvm-project/mlir/include/mlir/IR/Location.h`），记录它来自源码的哪个位置。这对编译器的诊断（diagnostics）很重要：报错时能精确指出这个 op 来自源文件的哪一行。MLIR 的 `Location` 本身也是一种属性（attribute），存在 context 的对象池里（见第 06 章），有 `FileLineColLoc`、`UnknownLoc`、`FusedLoc` 等变体。

### attrs：属性字典

`attrs` 是一个 `DictionaryAttr`，也就是一个从名字到 attribute 的映射，挂在 Operation 上。例如一个卷积 op 可能有 `attrs = {strides: [1,1], padding: "SAME"}`。attribute 属于 context 的对象池，op 只持有一个指针，所以 op 销毁时不会动 context 的对象池。

### 操作数与结果：数据流的输入和输出

操作数（operand）与结果（result）是 IR 图上的数据流边，它们的物理实现在第 09 章讨论。这里只建立逻辑概念：

- 操作数是这个 Operation 消费的 SSA 值，来自别的 op 的结果或 Block 的参数。
- 结果是这个 Operation 产出的 SSA 值，被别的 op 当作操作数使用。

operand 是指向定义者的入边，result 是被使用者引用的出边。

## `Value` 的两面性

操作数与结果都是 SSA 值，所以需要先说明 SSA 值在 MLIR 里是什么。`MLIR-Tutorial/third_party/llvm-project/mlir/include/mlir/IR/Value.h` 第 96-254 行的 `Value` 是一个轻量级的句柄类，作用类似智能指针：

```cpp
// Value.h:96-254（精简）
class Value {
  detail::ValueImpl *impl;   // :253 — 仅有一个指针成员
public:
  Type getType() const;
  Operation *getDefiningOp() const;
  use_iterator use_begin() const;
  bool use_empty() const;
  bool hasOneUse() const;
};
```

`Value` 只有一个指针成员 `impl`，指向 `ValueImpl`。`ValueImpl` 有两个子类型，通过它的多态区分，对应 SSA 值的两种产生方式：

1. `OpResult`，Operation 的结果。一个加法 op 产出的 `%sum` 就是 `OpResult`。它实际存储在 `Operation` 前缀区的 `InlineOpResult` / `OutOfLineOpResult` 对象中。
2. `BlockArgument`，Block 的参数（见第 08 章）。函数的 `%arg0` 就是 `BlockArgument`。它存储在 Block 的 `std::vector<BlockArgument>` 中。

`InlineOpResult` / `OutOfLineOpResult` 这两种存储对象的进一步细节见 [09-def-use-chain与use-list](09-def-use-chain与use-list.md)，前缀区的布局见 [12-Operation-create与尾分配](12-Operation-create与尾分配.md)。

`Value` 有两面，理解 use-def 机制要从这里开始：

```text
Value:
  (1) 在「产生」端 → 它是一个结果（OpResult）或参数（BlockArgument）
      [定义在此，类型固定，不能赋值，只能被使用]

  (2) 在「消费」端 → 它是一个「use-list 的头部」
      [通过 impl->firstUse 链，追踪所有指向它的 OpOperand]
```

`impl` 指向的 `ValueImpl` 是 `IRObjectWithUseList<OpOperand>` 的子类，定义在 `MLIR-Tutorial/third_party/llvm-project/mlir/include/mlir/IR/UseDefLists.h` 第 189-294 行。它内嵌 `firstUse` 头指针，所有以这个 Value 为操作数的 `OpOperand` 都挂在这条链表上。

这两面对应 SSA 的两个方向：

- 定义-使用链（def-use chain，DU chain）：从一个定义出发，找它的所有使用。`Value` 的 use-list 就是这条链的物理实现。
- 使用-定义链（use-def chain，UD chain）：从一个使用出发，找它的定义。`OpOperand` 持有的 `value` 字段就是这条链。

`Value` 既是被定义的对象，又是被引用的中心，这两种身份由同一个对象承担。MLIR 和 LLVM 里高效的 use-def 查询都建立在这个基础上。use-list 的物理结构，包括 `OpOperand` 的四个字段、`back` 指针、`insertInto` 和 `removeFromCurrent` 的过程，以及 `IRObjectWithUseList` 的实现，见 [09-def-use-chain与use-list](09-def-use-chain与use-list.md)。

## 操作数与属性的语义分野

一个 Operation 上挂着操作数、结果、属性、region。其中最容易混淆的是操作数与属性：二者都挂在 Operation 上，语义却完全不同。这个区分是 MLIR 能做数据流分析、死代码消除和常量折叠的基础。

### 定义与判断准则

- 操作数（operand）是运行时数据流的一边。它的值由别的 Operation 计算得出，或者来自 `BlockArgument`，参与数据流图。
- 属性（attribute）是编译期固定的配置参数。它不随执行变化，不参与数据流图。

判断的准则可以写成两个问题：这个值是否由另一条计算链路产生？它是否随程序执行而变化？答案是"是"，就是 operand；答案是"否"，也就是编译期固定的元数据或配置，就是 attribute。

以 NorthStar 教程里的 `SoftmaxOp` 为例：

```mlir
%1 = "north_star.softmax"(%input) <{axis = 1 : i64}> : (!ns.tensor<...>) -> !ns.tensor<...>
```

`%input` 是 operand，它是别的 op 算出来的张量，随执行变化，参与数据流。`axis = 1` 是 attribute，它在编译期就确定了，不参与数据流。

### 这个分野支撑的四件事

把操作数与属性分开，是 MLIR 有意的设计。它支撑了四件编译器必须做的事。

1. **依赖追踪与死代码消除**。pass 做死代码消除时，沿 operand 边追踪活跃性，也就是查"这个 op 的结果被谁用了"。attribute 不参与这条追踪，`strides` 不是数据依赖。如果 operand 和 attribute 混在一起，死代码消除就分不清"这个输入算完了才能运行"和"这是一个常量配置"。
2. **常量折叠**。attribute 是编译期已知的值，可以直接参与折叠计算，例如 `axis = 1` 可以直接使用。如果它是 operand，编译器在编译期不知道它的值，无法折叠。
3. **图等价判断**。两个 `SoftmaxOp` 如果 operand 相同并且 `axis` 相同，它们就是等价的，可以做公共子表达式消除（common subexpression elimination，CSE）。这个判断依据的是 operand 加 attribute 的精确语义。
4. **文本表示清晰**。在 MLIR 的文本形式里，operand 写在 `(...)` 中，固有属性（inherent attribute）写在 `<{...}>` 或 `{...}` 中，两者可以直接分辨。

"运算输入"与"编译期配置"的这个区分，对应 *Dragon Book* 第 8.5 节讨论的常量折叠所需的静态信息。MLIR 把它从语义约定提升为 IR 的结构化区分：operand 与 attribute 是 Operation 上两类不同的部件，不是同一类事物的两种写法。这是 MLIR 比"纯文本 IR"（如早期的汇编）更适合做自动优化的根本原因。操作数与属性的区分也是后面死代码消除（第 15 章）和 fold（第 16 章）的基础。

### Properties：固有属性的强类型形式

`attrs` 字段是可丢弃属性（discardable attributes）的传统容器。除此之外，较新的 MLIR 还有一套更细的机制，叫 Properties。它大约在 2023 年引入，用来把固有属性（op 固有属性，如 `SoftmaxOp` 的 `axis`）从字符串字典提升为强类型的 struct。

在此之前，固有属性全部存在一个 `DictionaryAttr`（名字到 attribute 的映射）里，有三个缺陷：访问需要字符串查找，速度慢；序列化、哈希、比较都需要逐项重建；没有类型安全。Properties 把已知的固有属性提升为强类型 struct：

```cpp
// NorthStarOps.h.inc:1432-1451（生成的 Properties）
struct Properties {
  using axisTy = ::mlir::IntegerAttr;
  axisTy axis;   // 字段类型是 IntegerAttr，不是 int64_t
  bool operator==(const Properties &rhs) const {
    return rhs.axis == this->axis && true;
  }
};
```

Properties 内部存的仍然是 attribute（这里是 `IntegerAttr`），只是用强类型的 struct 组织起来。访问变成直接读成员 `prop.axis`，这是 O(1) 的、编译期确定的类型；而不是 `dict.get("axis")`，那是运行期的字符串查找。Properties 在 `Operation` 尾分配区的 `OpProperties` blob 里，布局细节见第 12 章。

也就是说，MLIR 用 Properties 把编译期配置做成强类型、O(1) 访问的数据，这是对 operand 与 attribute 分野在工程上的进一步加强。

## 读取各部件的 API

把上面讲的部件汇总成一张表（`Operation.h` 各处）：

| 想获取 | API | 返回类型 | 存储位置 |
|---|---|---|---|
| operands | `getOperands()` | `OperandRange` | 尾分配的 `OpOperand[]` |
| results | `getResults()` | `ResultRange` | 前缀区（反向存储，见第 12 章） |
| regions | `getRegions()` | `MutableArrayRef<Region>` | 尾分配的 `Region[]` |
| successors | `getSuccessors()` | `SuccessorRange` | 尾分配的 `BlockOperand[]` |
| attributes | `getAttrDictionary()` | `DictionaryAttr` | 成员 `attrs` |
| properties | `getPropertiesStorage()` | `OpaqueProperties` | 尾分配的 `OpProperties` blob |
| uses（这个 op 的结果被谁用） | `use_begin()/use_end()` | `use_iterator` | 委托给 `getResults().use_begin()` |
| users（使用者） | `user_begin()/user_end()` | `user_iterator` | `ValueUserIterator`，从 uses 投射而来 |

读 IR 的代码基本都是在查这张表：想知道 Operation 的哪类部件，就调对应的方法。其中 uses 和 users 涉及 use-list，它们的实现见第 09 章，遍历方法见第 10 章。

## "一切皆 Operation"的收益与代价

MLIR 把指令、函数、模块统一为 Operation，这个设计有收益也有代价。

收益有三点。

第一，一套机制可以处理所有层次。遍历（walk）、重写（rewrite）、转换（conversion）只需要写一遍，对 module、func、arith 都适用。第 10 章的 walk 和第 14 章的重写都体现了这一点。

第二，Operation 之间的差异用 trait 和 interface 表达，而不是用子类表达。例如 `func::FuncOp` 有 `FunctionOpInterface`，`arith::AddIOp` 没有，但它们都是 Operation。这种做法让统一的抽象不牺牲灵活性。

第三，可扩展性是现成的。定义一个新 op 就是定义一个新的 Operation 子类（通过 ODS，即 MLIR 声明式地定义 op 的机制，见第 12 章），不需要修改框架。

代价有两点。

第一，类型区分要靠 trait 和 interface，不如强类型的子类直观。读代码时要频繁写 `dyn_cast<FuncOp>(op)` 来判断这个 Operation 是不是函数。

第二，字段是统一的，但不同的 op 用到的字段子集不同。一个加法 op 没有 region，但 Operation 的字段框架仍然为 region 留了位置（尾分配时按需分配，见第 12 章）。

这个代价是 MLIR 为统一和可扩展付出的。*Dragon Book* 里的三地址码只面向单一层次，不需要这种统一；MLIR 要跨层次，统一的 Operation 抽象就成了必然的选择。

## 小结

1. MLIR 的 IR 是一幅图，节点只有 Operation 一种，边有两类：数据流边是 operand，结构边是 Region 和 Block 的嵌套。
2. 指令、函数、模块都是 Operation，差异由 trait 和 interface 表达，所以遍历和重写只需要一套机制。
3. `Operation` 的字段各自回答一个问题，其中操作数、结果、region 是数据流与控制流的核心，`attrs` 是编译期配置。
4. `Value` 既是被定义的对象（`OpResult` 或 `BlockArgument`），又是被引用的中心（use-list 的头部），use-def 查询建立在这个基础上。
5. operand 是运行时的数据流边，attribute 是编译期的配置。这个分野支撑死代码消除、常量折叠和 CSE；Properties 把固有属性做成强类型的 struct。

## 参考文献

- [Aho 2006] Dragon Book，第 8.3 节（三地址码指令定义）、第 8.5 节（常量折叠与静态信息）。
- [Lattner 2020] Lattner C, Amini M et al. "MLIR: A Compiler Infrastructure for the End of Moore's Law." arXiv:2002.11054, 2020.（"一切皆 Operation"与 trait/interface 机制的论述）
- MLIR 官方文档：[Operations](https://mlir.llvm.org/docs/LangRef/#operations)、[Understanding the IR Structure](https://mlir.llvm.org/docs/Tutorials/UnderstandingTheIRStructure/)
- LLVM 19.1.7 源码：`MLIR-Tutorial/third_party/llvm-project/mlir/`
- NorthStar Tutorial（violetDelia/MLIR-Tutorial，Apache 2.0）
