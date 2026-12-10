# 08 Block、Region 与控制流

Operation 不是孤立存在的：它要么挂在一个 Block 里，要么自己包含若干个 Region。本章讨论 Block 和 Region 的源码结构，回答两个问题：MLIR 的 Block 与编译原理里的基本块是什么关系；MLIR 用什么取代了传统 SSA 的 φ 节点。

本章只讲结构边，也就是谁包含谁。数据流边，也就是 operand 和 result 之间的 use-def 关系，见 [09-def-use-chain与use-list](09-def-use-chain与use-list.md)；`Operation` 自身的部件见 [07-Operation](07-Operation.md)。本章的源码行号基于 LLVM 19.1.7。

## 基本块与控制流图

*Dragon Book* 第 8.4 节定义了基本块（basic block）：一段连续的指令序列，只有一个入口（第一条指令）和一个出口（最后一条指令），中间没有跳转进来或出去。把基本块作为节点、基本块之间的跳转作为边，就得到控制流图（Control Flow Graph，CFG）：

```text
          ┌─────────────┐
          │  Block B1   │ ──┐
          │ (入口块)    │   │
          └─────────────┘   ▼
                      ┌─────────────┐
                      │  Block B2   │
                      │ (条件分支)  │
                      └──────┬──────┘
                         ┌───┴───┐
                         ▼       ▼
                    ┌────────┐ ┌────────┐
                    │ Block  │ │ Block  │
                    │  B3    │ │  B4    │
                    └────┬───┘ └────┬───┘
                         └────┬─────┘
                              ▼
                         ┌────────┐
                         │ Block  │
                         │  B5    │
                         └────────┘
```

CFG 是编译器做控制流分析（可达性、循环检测、支配关系）的基础数据结构。*Dragon Book* 第 9 章的数据流分析几乎全部建立在 CFG 之上：到达定值、活跃变量、可用表达式，都是在 CFG 上迭代求解的。

MLIR 的 Block 直接对应这个抽象。一个 Block 是一段 Operation 序列，它的最后一个 Operation 通常是终结指令（terminator），负责跳转到后继 Block。下面看 Block 在 MLIR 里怎样实现，以及它与传统基本块的关键差异。

## `Block` 类的两个基类

`MLIR-Tutorial/third_party/llvm-project/mlir/include/mlir/IR/Block.h` 第 30-31 行的声明显示 `Block` 有两个基类：

```cpp
// Block.h:30-31
class Block : public IRObjectWithUseList<BlockOperand>,
              public llvm::ilist_node_with_parent<Block, Region>
```

两个基类对应 Block 的两个角色。

1. `IRObjectWithUseList<BlockOperand>`。Block 是被引用的容器，持有一条 use-list 的链头。`BlockOperand` 是 terminator op 指向这个 block 的边，也就是控制流边。Block 的 `firstUse` 指向所有跳转到它的 `BlockOperand`。这是前驱遍历的物理基础，见第 10 章；这条 use-list 用于前驱遍历，不用于数据依赖。
2. `ilist_node_with_parent<Block, Region>`。Block 自己又是一个链表节点，挂在父 Region 的 `iplist<Block>` 上。这和 Operation 挂在 Block 的 `iplist` 上是同一套机制。

也就是说，Block 既是被前驱引用的对象（use-list 的头部），又是 Region 内链表的一个节点。

### `Block` 的三个私有成员

`Block.h` 第 392-398 行：

```cpp
llvm::PointerIntPair<Region*, 1, bool> parentValidOpOrderPair;  // 父 Region + order 有效位
OpListType operations;      // = llvm::iplist<Operation>    ← 块内的 Operation 链表
std::vector<BlockArgument> arguments;  // ← 块参数（取代 φ）
```

- `operations`：这个 Block 包含的 Operation 序列，用 `iplist<Operation>`（LLVM 的侵入式链表）组织。这就是基本块内的指令序列，与 *Dragon Book* 描述的基本块内部结构一致。
- `arguments`：这个 Block 的参数列表。它是 MLIR 对 SSA φ 节点的替代，后面详述。
- `parentValidOpOrderPair`：指向父 Region 的指针，同时打包了一个"操作顺序是否有效"的标志位。

`operations` 用 `iplist`，`arguments` 用 `std::vector`，这个差别来自两者的访问模式。Operation 在遍历和重写时要频繁插入、删除，`iplist` 的 O(1) 插入删除是必需的；`BlockArgument` 的增删相对少，用 vector 就够了。MLIR 在这里根据访问模式选择了数据结构。

## iplist：侵入式链表

MLIR 的结构边由 `iplist` 实现。Block 用它持有 Operation，Region 用它持有 Block：

```cpp
// Block.h:134
using OpListType = llvm::iplist<Operation>;
OpListType operations;

// Region.h:44
using BlockListType = llvm::iplist<Block>;
BlockListType blocks;
```

`iplist` 是 LLVM 的侵入式链表（intrusive list）。它和标准库 `std::list` 的区别如下：

| 容器 | 插入/删除 | 节点存储 | 节点内嵌钩子 |
|---|---|---|---|
| `std::list<T>` | O(1) | 外部分配的 list_node | 否，节点被包装 |
| `llvm::iplist<T>` | O(1) | 节点自己就是 list_node | 是，通过继承 `ilist_node_with_parent` |

关键区别在于节点自己就是 list_node。`std::list<Operation>` 会给每个 `Operation` 外面再包一个 list_node，带来额外的内存和额外的指针解引用；`iplist<Operation>` 要求 `Operation` 自己继承 `ilist_node`，链表的 prev、next 钩子就嵌在 `Operation` 内部，没有额外开销。

这就是 `Operation` 继承 `ilist_node_with_parent<Operation, Block>` 的原因（见第 07 章）。这个继承让 `Operation` 自己具备被 `iplist` 链接的能力：把 `Operation` 插入 Block 就是 O(1) 地改几个指针，删除同理。

侵入式链表的优势是没有额外分配、插入删除都是 O(1)；代价是节点必须事先同意被链接，也就是继承钩子。这种取舍很适合编译器 IR：IR 节点数量大、变换频繁，没有额外开销很重要。`iplist` 是 LLVM 的标志性数据结构，这种做法源自 Linux 内核的 `list_head`。LLVM 的 use-list 也是侵入式的，`OpOperand` 自带 `nextUse` 和 `back` 钩子，见第 09 章；第 10 章会看到侵入式结构怎样让遍历没有额外开销。`iplist` 删除节点时的内部过程，以及它与 use-list 的逐项对比，见第 12 章。

## Block argument 取代 φ 节点

传统 SSA 用 φ 节点（phi node）处理控制流的汇合。先看一个例子：

```text
if (cond) { x = 1; } else { x = 2; }
print(x);
```

转成传统 SSA，汇合块的开头要插一个 φ：

```text
if (cond) { x1 = 1; } else { x2 = 2; }
x3 = φ(x1, x2);   // 根据来自哪个分支，选 x1 或 x2
print(x3);
```

φ 是一条"伪指令"：它不在运行时真正计算什么，只是说"如果从分支 A 来，就取 A 的值；从 B 来，就取 B 的值"。φ 的引入让 SSA 形式化得以严格（Cytron 1991），但它在工程上有几个不便：φ 的参数语义特殊（按来路选择）；删除或插入基本块时要维护 φ 的参数；文本表示不直观。

MLIR 给出了另一种做法：把参数直接挂在 Block 上。汇合块不再是"无参块加开头的 φ"，而是"带参数的块，前驱跳转时显式传参"：

```mlir
// MLIR 风格：汇合块 b3 带一个参数 %x，前驱跳转时传值
^b1:
  cond_br %cond, ^b2, ^b3(%c1 : i32)    // 跳 b3，传 %c1
^b2:
  br ^b3(%c2 : i32)                       // 跳 b3，传 %c2
^b3(%x : i32):                            // b3 的参数，相当于传统 SSA 的 φ
  use %x
```

`^b3(%x : i32)` 里的 `%x` 就是 Block argument，它取代了传统 SSA 的 φ。前驱 `^b1` 跳转时传 `%c1`，`^b2` 跳转时传 `%c2`，`%x` 的值就是实际跳进来的那个前驱传来的值。

### 这个设计的收益与代价

收益有四点。

1. 语义统一。Block argument 和函数参数是同一种机制：调用者传参，被调用者用参。terminator 的 successor operand 就是"传参"，没有特殊的伪指令。
2. 文本表示直观。读到 `^b3(%x : i32)` 就知道这个块带一个参数。
3. 维护简单。增删基本块时，只需要调整前驱的 successor operand 和后继的 argument 列表，不需要解析和维护 φ 的特殊参数结构。
4. 支配性容易论证。Block argument 在块入口定义，天然支配块内所有 op，SSA 的不变量自然得到满足。

代价是控制流汇合的信息被分散到所有前驱的 terminator 上，每个前驱都要显式传参；而 φ 把这些信息集中在汇合块的开头。前一种做法把传参明确写在前驱上，遵循"显式优于隐式"，MLIR 以及 Swift SIL 等现代 IR 都选择了它。

φ 是 SSA 形式化的经典机制，但后来不少 IR 选择了用 block argument 替代它，除了 MLIR，还有 Swift SIL、Cranelift 的 IR。这是 SSA 理论在工程实现中的一个普遍做法：用更统一的机制（参数）取代特殊的机制（伪指令）。读 MLIR 源码时看到 `BlockArgument` 类，要知道它是 SSA 控制流汇合的工程实现。

### `BlockArgument` 的存储

`BlockArgument` 存在 Block 的 `arguments` 向量里（`std::vector<BlockArgument>`）。它是 `Value` 的两个子类型之一（另一个是 `OpResult`）。从概念上说，`BlockArgument` 就是这个 Block 的入口参数，它的定义者是 Block 本身，不是某个 Operation。

所以 `BlockArgument` 的 `getDefiningOp()` 返回 nullptr，因为它没有定义 op；它的 use-list 头部在 `BlockArgument` 自己身上。`OpResult` 和 `BlockArgument` 都是 `Value`，但定义方式不同，这个区别在第 09 章讲 use-list 时会再涉及。

## Region：结构化作用域的容器

`MLIR-Tutorial/third_party/llvm-project/mlir/include/mlir/IR/Region.h` 第 24-26 行的 `Region` 是一个简单得多的结构：

```cpp
// Region.h:24-26
class Region {
private:
  BlockListType blocks;             // = llvm::iplist<Block>   (:331)
  Operation *container = nullptr;   // 指向包含此 region 的 Op  (:334)
};
```

Region 就是一个 Block 的链表，加上一个指回父 Operation 的指针。它自身不是一个 Value，也不是一个 IRObject：它没有 use-list、没有 Location、没有名字，只是一个纯粹的块集合容器。Operation、Value、Block 都是一等公民：有身份，有 use-list 或者被 use-list 引用，可以被查询。Region 不是这样，它是 Operation 的内部容器，语义完全由包裹它的 Operation 解释。

### Region 的几个关键事实

- `getContext()` 和 `getLoc()` 委托给 `container`，也就是父 Op。如果 Region 还没有 attach 到任何 Op 上（`container == nullptr`），调用这两个函数会 crash（`MLIR-Tutorial/third_party/llvm-project/mlir/lib/IR/Region.cpp` 第 24-27 行）。游离的 Region 不能使用，这是一个常见的陷阱。
- `getRegionNumber()` 用指针减法在 O(1) 内求得（`Region.cpp` 第 65 行）。因为 Region 对象在 Operation 的尾分配区里是连续存储的，所以 `this - &getParentOp()->getRegions()[0]` 就是它的序号。这是尾分配带来的一个附带结果，见第 12 章。
- `getArguments()`、`addArgument()`、`insertArgument()`、`eraseArgument()` 全部直接转发给 `front()`，也就是入口块（entry block）。所以"Region 的参数"实际上就是"Region 入口块的参数"，二者等价。

### Region 表达的结构化作用域

Region 的核心语义是词法作用域。Region 内部定义的 Value 默认不能被外部直接访问，这是结构化编程里的"作用域"在 IR 层面的体现。

凡是带有内部逻辑结构的 Operation 都有 Region。例如：

- `func.func`：函数体是一个 Region，里面包含若干 Block，表达函数的控制流。
- `scf.for`：循环体是一个 Region。
- `scf.if`：then 分支一个 Region，else 分支另一个 Region。
- `builtin.module`：整个模块是一个 Region。

```mlir
// func.func 的函数体是一个 Region
func.func @f() {
  // ┌── Region 的入口块 ──┐
  %c1 = arith.constant 1 : i32
  %sum = arith.addi %c1, %c1 : i32
  return %sum : i32
  // └─────────────────────┘
}

// scf.if 有两个 Region（then 和 else）
%r = scf.if %cond -> i32 {
  %a = ... 
  scf.yield %a : i32
} else {
  %b = ...
  scf.yield %b : i32
}
```

*Dragon Book* 第 6 章讨论了结构化控制流（structured control flow），即 if、for、while 这类有明确入口和出口的控制结构。MLIR 的 Region 就是结构化控制流在 IR 里的表达：一个 Region 对应一个结构化作用域。LLVM IR 只有显式的基本块和跳转；MLIR 可以同时表达结构化的控制流（用 Region）和非结构化的控制流（Block 之间的跳转）。这种灵活性来自 MLIR 服务多层 IR 的需要：高层 IR（如神经网络计算图）通常是结构化的，低层 IR（如 LLVM dialect）通常是非结构化的。

## 结构树：Operation、Region、Block 的递归嵌套

把第 07 章的 Operation 和本章的 Block、Region 合起来，就得到 MLIR IR 的结构树：

```text
Operation (ModuleOp)
 └─ Region #0
     └─ Block (entry)
         ├─ Operation (func.func @f)
         │   └─ Region #0
         │       └─ Block (entry)
         │           ├─ Operation (arith.constant)
         │           ├─ Operation (arith.addi)
         │           └─ Operation (return)   ← terminator
         ├─ Operation (func.func @g)
         │   └─ Region #0
         │       └─ Block (entry)
         │           └─ ...
         └─ ...
```

这是一个可以无限递归的结构：Operation 包含 Region，Region 包含 Block，Block 包含 Operation，Operation 又可以包含 Region。MLIR 用这种递归嵌套表达从模块到函数到指令的层次结构。

这条嵌套链上有两种方向相反的关系。

一是结构边，由 `iplist` 维护：Block 用 `iplist` 持有 Operation，Region 用 `iplist` 持有 Block。它们维护"谁包含谁"。

二是指向父节点的指针：Operation 有 `block` 指针指回所在的 Block，Region 有 `container` 指针指回父 Operation。有了这些反向指针，从子节点找父节点是 O(1) 的。

结构边只表达谁包含谁，不表达谁的数据流向谁。后者是 operand 和 result 之间的 use-def 边，由 use-list 维护，见第 09 章。结构树是静态的，描述谁嵌套在谁里面；数据流图描述值怎样流动。两者分开之后，各有自己的遍历方法，见第 10 章。

## 沿结构边的遍历

有了结构树，最基本的遍历就是沿 `iplist` 走：

- 遍历一个 Block 内的 Operation：`for (auto &op : *block)`。
- 遍历一个 Region 内的 Block：`for (auto &b : region)`。
- 递归遍历整棵树：`op->walk(callback)`，深度优先访问所有嵌套的 Region、Block 和 Operation。

控制流上的前驱和后继也可以从本章介绍的结构求出来。后继的求法是取这个 Block 的 terminator，读它的 successor operand 列表。前驱没有单独存储，做法是遍历这个 Block 自己的 `BlockOperand` use-list，这正是 Block 继承 `IRObjectWithUseList<BlockOperand>` 的用途。Block 既在 Region 的 `iplist` 里（结构边），又持有 `BlockOperand` 的 use-list（控制流边），这是它身兼二职的体现。这些遍历的源码，以及遍历期间修改 IR 的规则，见 [10-遍历IR](10-遍历IR.md)。

## 小结

1. Block 就是 *Dragon Book* 的基本块，内部用 `iplist` 持有 Operation 序列。它身兼二职：既是被前驱引用的容器（`BlockOperand` use-list 的头部），又是 Region 内链表的一个节点。
2. MLIR 用 Block argument 取代 φ 节点：前驱跳转时显式传参，汇合块用参数接收。
3. Region 是结构化作用域的容器。它自身没有 use-list、Location 和名字，语义由父 Operation 解释。`func.func`、`scf.for`、`scf.if` 等都用 Region 表达内部结构。
4. MLIR IR 是递归嵌套的结构树：Operation ⊃ Region ⊃ Block ⊃ Operation。结构边用 `iplist` 从上往下维护，指回父节点的指针从下往上维护。

## 参考文献

- [Aho 2006] Dragon Book，第 8.4 节（基本块与流图）、第 6 章（结构化控制流）。
- [Cytron 1991] Cytron et al. φ 节点的提出；block argument 替代 φ 的工程趋势。
- [Lattner 2020] Lattner et al. "MLIR"，Region 与 block argument 的设计论述。
