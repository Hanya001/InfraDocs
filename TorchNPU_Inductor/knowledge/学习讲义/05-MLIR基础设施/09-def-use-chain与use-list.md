# 09 def-use chain 与 use-list

IR 的结构部分（Operation、Block、Region）说明的是谁包含谁，这一章说明数据怎样从一个 Operation 流到另一个 Operation。MLIR 在每个值（Value）上挂一条链表，记录所有引用它的操作数（operand），这条链表叫 use-list，是 def-use chain（定义-使用链）的物理实现。数据流分析、死代码消除、重写 IR 时的替换操作，都要靠它回答两个方向的查询：从一个操作数找到它引用的值，从一个值列出所有引用它的操作数。这一章从数据流分析对这两个查询的需要讲起，然后读三个函数：入链的 `insertInto`、出链的 `removeFromCurrent`，以及由两者组合成的 `set`。本章的源码引用基于 LLVM 19.1.7；三个函数都在 `MLIR-Tutorial/third_party/llvm-project/mlir/include/mlir/IR/UseDefLists.h` 里，下文第二次提到同一个文件时只写文件名。

## 数据流分析需要的两个查询方向

Dragon Book 第 9 章的数据流分析，本质上都是在程序的数据依赖关系上做迭代计算。几个典型的分析提出的问题如下：

- 到达定值（reaching definition）：每个使用点能到达的定义有哪些？
- 活跃变量（live variable）：每个定义之后，它的值还会被用到吗？
- 可用表达式（available expression）：某个表达式在某点是否已经算过、值还可用？
- 死代码消除（dead code elimination，DCE）：一个定义如果没有使用，它就是死的，可以删。

这些分析都需要两个方向的查询。

1. 从 use 找 def，方向向上：给定一个操作数引用，它指向哪个值？这是 SSA 天然提供的能力，每个操作数自带一个指向定义的指针。
2. 从 def 找 use，方向向下：给定一个值，它被哪些操作数引用？这需要显式维护一条使用链，也就是 def-use chain。

"每个定义的所有用户可遍历"是 SSA 的三条性质之一（见 [05-MLIR在编译器学科中的位置](05-MLIR在编译器学科中的位置.md)），它在 MLIR 里的物理基础就是 use-list：

```text
Value V（定义端）
  └─ firstUse ──► [OpOperand A] ──► [OpOperand B] ──► nullptr
                     │                  │
                  owner=opX          owner=opY
                  value=V            value=V
```

Value 持有链头 `firstUse`，每个 OpOperand 既知道自己引用的 Value（`value` 字段），又串在链表里（`nextUse` 指向下一个使用者）。链表是单向的：从 Value 出发能走到所有 use；从一个 use 回到它引用的 Value，走的是 `value` 字段，链表里没有反向指针。这样的设计已经够用，因为摘除一个 use 时不需要沿链寻找它的前驱节点，`back` 字段提供了另一种办法。

## use-def 与 def-use

两个名字的方向相反，读 MLIR 的源码和文档时需要分清：

| 术语 | 全称 | 方向 | 含义 | MLIR 里的体现 |
|---|---|---|---|---|
| UD chain（use-def chain） | use-definition chain | use → def（向上） | 从一个使用出发，找它的定义 | `operand.getDefiningOp()`；OpOperand 的 `value` 字段 |
| DU chain（def-use chain） | definition-use chain | def → use（向下） | 从一个定义出发，找它所有的使用 | Value 的 `firstUse` use-list；`value.getUsers()` |

MLIR 的 use-list（`firstUse` 链）就是 def-use chain 的物理实现，两者完全等价。MLIR 自己的命名没有区分这两个方向：存放 use-list 的头文件叫 `UseDefLists.h`，它把维护 use-list 的这一整套机制笼统地叫 use-def。因此，凡是说"改 use-list"或"改 use 链"，指的都是 def-use 方向，即搬迁某个值的使用者；凡是说"找定义"（`getDefiningOp`），指的才是 use-def 方向。

replaceAllUsesWith（RAUW，把一个值的所有使用者改成引用另一个值）用的是 def-use 方向。`RewriterBase::replaceAllOpUsesWith(Operation *from, ValueRange to)` 的 `from` 是一个 Operation，它的结果就是定义；"替换 `from` 的所有使用"就是找出 `from` 结果的所有使用者，也就是遍历这些结果的 def-use chain。源码在 `MLIR-Tutorial/third_party/llvm-project/mlir/lib/IR/PatternMatch.cpp` 第 114–120 行：

```cpp
void RewriterBase::replaceAllOpUsesWith(Operation *from, ValueRange to) {
  if (auto *rewriteListener = dyn_cast_if_present<Listener>(listener))
    rewriteListener->notifyOperationReplaced(from, to);
  replaceAllUsesWith(from->getResults(), to);   // 拿 from 的结果（def），对每个走 use-list
}
```

RAUW 改的是 `from` 的 def-use 边。它不向上找 `from` 的定义，也不改任何定义：`from` 自己就是定义者，它产出结果，RAUW 只动这些结果的下游使用者。

同一条边从两头读，名字不同。一个 `OpOperand` 代表一条 SSA 边，连着使用方 Operation `U` 和被定义的值 `V`：

```text
                 一条 SSA 边 = 一个 OpOperand
   ┌────────────────────┴────────────────────┐
   从 V（def）侧读                              从 U（use）侧读
   它是 V 的 use-list（DU chain）里的一项         它的 value 字段指向 V（UD link）
   "V 被 U 使用"                                "U 的操作数是 V"
   → V.getUsers() 能枚举到 U                     → U 的这个操作数经 getDefiningOp() 找到定义 V 的操作
```

RAUW 因此横跨两个方向。遍历时，它沿 `V` 的 def-use chain（use-list）逐个找到每条边。改写时，它把每条边的 `value` 字段（UD link）从 `V` 改成 `W`，并把节点从 `V` 的 use-list 搬到 `W` 的 use-list，也就是既改了 use-def 指针，又移动了节点在 def-use 链上的归属。两者之中起主要作用的是 def-use 方向。RAUW 的完整过程见 [15-replaceOp-RAUW与erase](15-replaceOp-RAUW与erase.md)。

## Value 的两面

use-list 挂在 Value 上，而 Value 在这条链表的两端各有一个身份。`Value`（`MLIR-Tutorial/third_party/llvm-project/mlir/include/mlir/IR/Value.h` 第 96–254 行）是一个轻量级的句柄类，类似智能指针，只有一个指针成员：

```cpp
class Value {
  detail::ValueImpl *impl;   // :253 — 仅有一个指针成员
public:
  Type getType() const;
  Operation *getDefiningOp() const;
  void replaceAllUsesWith(Value newValue);
  use_iterator use_begin() const { return impl->use_begin(); }
  use_iterator use_end() const { return use_iterator(); }
  bool use_empty() const;
  bool hasOneUse() const;
};
```

`Value` 有两种子类型，由 `ValueImpl` 的多态区分。`OpResult` 是 Operation 的结果，实际存储在前缀区的 `InlineOpResult` / `OutOfLineOpResult` 对象中；`BlockArgument` 是 Block 的参数，存储在 Block 的 `std::vector<BlockArgument>` 中。前缀区和尾分配的内存布局见 [12-Operation-create与尾分配](12-Operation-create与尾分配.md)。

一个 Value 同时扮演两个角色：

```text
Value:
  (1) 在「产生」端 → 它是一个结果（OpResult）或参数（BlockArgument）
      [定义在此，类型固定，不能赋值只能被使用]

  (2) 在「消费」端 → 它是一个「use-list 的头部」
      [通过 impl->firstUse 链，追踪所有指向它的 OpOperand]
```

在产生端，Value 是一个结果或一个参数：定义在这里，类型固定，不能被赋值，只能被使用。在消费端，Value 是一个 use-list 的链头：通过 `impl->firstUse` 链，可以追踪到所有指向它的 `OpOperand`。

## use-list 的数据结构

### 一条单向链表

每个 Value 内部（经 `ValueImpl`）有一个链表头字段 `firstUse`，指向第一个使用它的 `OpOperand`。所有使用这个 Value 的 `OpOperand` 靠各自的 `nextUse` 字段串成一条单向链：

```text
  Value V
  └─ firstUse ──► [OpOperand₁] ──nextUse──► [OpOperand₂] ──nextUse──► nullptr
                       │                         │
                    value=V                    value=V        ← 每个节点的 value 字段都指向 V
```

这条链就是 `V` 的使用者集合，也就是 `V` 的 def-use chain。`V.use_empty()` 等价于 `firstUse == nullptr`；`V.getUsers()` 就是沿 `nextUse` 走一遍。

### Value 一侧：`IRObjectWithUseList`

Value 一侧的 use-list 容器是 `IRObjectWithUseList`（`UseDefLists.h` 第 189–294 行），它只持有一个头指针：

```cpp
// UseDefLists.h:189-294（精简）
template <typename OperandType>
class IRObjectWithUseList {
  detail::IROperandBase *firstUse = nullptr;  // use-list 头
};
```

`ValueImpl` 是 `IRObjectWithUseList<OpOperand>` 的子类，内嵌 `firstUse` 头指针，所有以这个 Value 为操作数的 `OpOperand` 都挂在这条链表上。Block 继承的是 `IRObjectWithUseList<BlockOperand>`，它也持有一个 `firstUse`，但用途是前驱遍历，不是数据依赖（见 [10-遍历IR](10-遍历IR.md)）。这个模板设计让"持有 use-list"成为可以复用的能力：凡是被引用的实体，都能用同一套机制管理自己的使用者。

### OpOperand 一侧：四个字段

维护 use-list 的核心类是 `IROperandBase`，定义在 `UseDefLists.h` 第 35–114 行，每个 OpOperand 继承它：`OpOperand` 继承 `IROperand<OpOperand, Value>`，后者再继承 `IROperandBase`。其中第 96–113 行的三个字段是所有 IR 节点数据流组织的基础：

```cpp
class IROperandBase {
  IROperandBase *nextUse = nullptr;   // 同一 value 的下一个使用
  IROperandBase **back = nullptr;     // 指向"指向本节点的指针的地址"
  Operation *const owner;             // 拥有此 operand 的 Op
};
```

加上子类 `IROperand` 里的 `value`，OpOperand 的关键字段有四个，位于 `UseDefLists.h` 第 106–113 行和第 183 行：

| 字段 | 类型 | 含义 |
|---|---|---|
| `owner` | `Operation* const` | 使用方 Operation（哪个 Operation 用了我），构造时定死，永不变 |
| `value` | `IRValueT`（即 Value） | 被引用的值（我引用了哪个 Value），这是 UD link |
| `nextUse` | `IROperandBase*` | 链表后继（同一 Value 的下一个使用者） |
| `back` | `IROperandBase**` | 指针的指针，指向"指向我自己的那个指针变量"的地址 |

前三个字段的作用是直接的。`owner` 让我们从 use 找到使用方 Operation，遍历 use-list 时靠它得到每个使用者。`value` 让我们从 use 找到被引用的 Value，这是 UD link，RAUW 改的就是它。`nextUse` 把同一 Value 的所有 use 串成链表。

这是一条侵入式链表（intrusive list）：链表节点就是 `OpOperand` 对象本身，`nextUse` 和 `back` 两个钩子是它自己的字段。从节点之间的指针看，它只有 `nextUse` 一个方向，是一条单向链表；它同时具备双向链表的能力，因为 `back` 让每个节点都能在 O(1) 时间内把自己摘掉，起到了双向链表里 `prev` 的作用。

## `back` 为什么是指针的指针

普通双向链表的每个节点存一个前驱指针 `prev`。use-list 没有 `prev`。`back` 存的不是前驱节点，而是指向自己的那个指针变量的内存地址。

先画出链表：

```text
Value V 的 use-list:
V.firstUse ──→ [Op A 的 operand] ──→ [Op B 的 operand] ──→ [Op C 的 operand] ──→ nullptr
```

对于"B 的前驱是谁"这个问题，`back` 记下的不是"A 这个节点的地址"，而是 A 的 `nextUse` 字段，因为 A 是通过这个字段指到 B 的。

`back` 的类型是 `IROperandBase **`，它的值是"谁指向了本节点"的那个指针的地址。分两种情况。

情况 A，节点是链表头：

```text
  Value V
  └─ firstUse ──► [我]
```

指向自己的指针变量是 `V.firstUse`，所以 `back = &(V.firstUse)`。

情况 B，节点在链表中间或末尾：

```text
  Value V
  └─ firstUse ──► [前驱P] ──nextUse──► [我]
```

指向自己的指针变量是前驱 P 的 `nextUse` 字段，所以 `back = &(P.nextUse)`。

| 节点 | `back` 的内容 | 含义 |
|---|---|---|
| 头（A） | `&(V.firstUse)` | 指向我的是 V 的 `firstUse` 字段 |
| 中间（B） | `&(A.nextUse)` | 指向我的是 A 的 `nextUse` 字段 |
| 尾（C） | `&(B.nextUse)` | 指向我的是 B 的 `nextUse` 字段 |

这样设计的理由是：不论节点是头还是中间节点，把它摘掉要做的都是同一件事，就是把指向它的那个指针改成指向它的后继。`back` 恰好是"指向我的那个指针"的地址，所以摘除时一句 `*back = nextUse` 就够了，不需要判断节点是不是头。

不直接存一个指向前驱节点的指针，原因是"头节点由 `firstUse` 指向"和"非头节点由前驱的 `nextUse` 指向"是两种不同的字段，前者在 Value 里，后者在前驱节点里；但它们都是 `IROperandBase*` 类型的存储位置。`back` 用 `IROperandBase**` 统一指向这两种位置，头节点的删除就不需要条件判断。

作为对比，普通双向链表摘一个节点要写：

```cpp
// 普通双向链表
if (我是头) head = next;
else prev->next = next;
```

这里有一个分支。`back` 把"我是不是头"这个分支从删除路径上去掉了：`back` 永远指向该改的那个指针变量。头插和任意位置的删除因此都是 O(1)，`removeFromCurrent()` 只有几行、没有分支，根源也在这里。

指针的指针不是 MLIR 的原创，它是链表删除优化的经典技巧，Linux 内核的 `list_head`（`include/linux/list.h`）的 `pprev` 字段用的是同样的指针的指针。这个技巧用空间（存地址的地址）换分支（消除 if），在链表操作位于热路径的场景下有价值：IR 有百万级 use 边，每条边的增删都走这条路径。RAUW 批量搬迁 use 边时，这个设计让搬迁 100 条 use 边同样是没有分支的 O(uses)。

## `insertInto`：头插四步

`insertInto` 把一个 OpOperand 插入 use-list 的头部（`UseDefLists.h` 第 96–103 行）：

```cpp
template <typename UseListT>
void insertInto(UseListT *useList) {
  back = &useList->firstUse;           // ① 我让 back 指向链表的 firstUse 字段
  nextUse = useList->firstUse;         // ② 我接手当前的头结点
  if (nextUse)
    nextUse->back = &nextUse;          // ③ 老头的 back 现在指到我的 nextUse
  useList->firstUse = this;            // ④ 链表的头现在指向我
}
```

这是头插法：新节点总是插到链表最前面，时间 O(1)。OpOperand 构造时就会调用它，操作数一经构造就在链上，调用时机见 [13-use-def链的形成](13-use-def链的形成.md)。

先在空链表上插入节点 S：

```text
插入前:  V.firstUse = nullptr

Step ①: S.back = &V.firstUse
Step ②: S.nextUse = nullptr       (因为 firstUse 是 nullptr)
Step ③: (跳过，nextUse 为空)
Step ④: V.firstUse = S

结果:  V.firstUse → S
       S.back = &V.firstUse        ← 记住谁指向了它
```

再插入节点 T（链表已有 S）：

```text
插入前:  V.firstUse → S → ∅

Step ①: T.back = &V.firstUse
Step ②: T.nextUse = S
Step ③: S.back = &T.nextUse        ← 现在 S 记住：是 T 在指向我
Step ④: V.firstUse = T

结果:  V.firstUse → T → S → ∅
       T.back = &V.firstUse
       S.back = &T.nextUse
```

注意 Step ③。插入 T 之后，原来的头 S 降为第二个节点，它的 `back` 从 `&V.firstUse` 改成了 `&T.nextUse`，因为现在指向它的是 T 的 `nextUse`，不再是 `firstUse`。不论节点是头还是中间节点，`back` 在任何时候都指向当前指向它的那个指针变量。由于总是头插，后建立的节点在链头。

## `removeFromCurrent`：O(1) 无分支的出链

`removeFromCurrent` 把一个 OpOperand 从 use-list 上摘下来（`UseDefLists.h` 第 87–93 行）：

```cpp
void removeFromCurrent() {
  if (!back)
    return;                 // 我根本没在任何链上（已 drop），直接返回
  *back = nextUse;          // "指向我的指针" 改成 指向我的后继 → 我被绕过
  if (nextUse)
    nextUse->back = back;   // 我后继的 back 改成 原本指向我的那个地址
}
```

除了两个空检查，函数里没有分支，时间 O(1)。两行赋值各做一件事。

- `*back = nextUse` 让"指向我的那个指针"改成指向我的后继 `nextUse`，不论这个指针是 `V.firstUse` 还是前驱的 `nextUse`。这一行就把我从链里摘掉了。
- `if (nextUse) nextUse->back = back` 在我有后继时，让后继的 `back` 接管原本指向我的地址。这样后继以后也能在 O(1) 时间内摘掉自己。

接着上面的例子，链表现在是 `V.firstUse → T → S → ∅`。先摘不在链头的 S：

```text
操作: S.removeFromCurrent()
  *back = nextUse   → *(&T.nextUse) = S.nextUse = nullptr   → T.nextUse = nullptr
  (nextUse 为空，第二行跳过)

结果:  V.firstUse → T → ∅
```

再从 `V.firstUse → T → S → ∅` 出发，摘链头 T。此时两个节点保存的字段是：

```text
初始:
  V.firstUse ──► [T] ──nextUse──► [S] ──► nullptr
                  │                │
               value=V         value=V
               back=&(V.firstUse)  back=&(T.nextUse)
```

```text
T.removeFromCurrent():
  *back = nextUse   → *(&V.firstUse) = T.nextUse = S   → V.firstUse = S   ← V 的链头现在是 S
  S.back = back     → S.back = &(V.firstUse)           ← S 升格为链头

结果:
  V.firstUse ──► [S] ──► nullptr
                  │
               back=&(V.firstUse)
```

最后摘掉 S，它现在是唯一的节点，也是链头：

```text
S.removeFromCurrent():
  *back = nextUse   → V.firstUse = nullptr    ← V 的链头为空
  (nextUse 为空，无后续)

结果:
  V.firstUse = nullptr   ← 链表为空
```

摘 S 时 `*back = nextUse` 展开成 `T.nextUse = nullptr`，摘 T 时它展开成 `V.firstUse = S`。同一句代码，因为 `back` 指向的地址不同，正确处理了非头节点和头节点两种情况。

## `set`：改写一条 use 边

`set` 把一个 OpOperand 从引用旧 Value 改成引用新 Value（`UseDefLists.h` 第 163–169 行）：

```cpp
void set(IRValueT newValue) {
  removeFromCurrent();      // ① 把我从当前 value 的 use 链上摘下来
  value = newValue;         // ② 改我的 value 字段，改指向新 value
  insertIntoCurrent();      // ③ 把我插进新 value 的 use 链
}
```

它是前面两个原语的组合：摘（`removeFromCurrent`）、改指（`value =`）、插（`insertInto`，由 `insertIntoCurrent`（`UseDefLists.h` 第 186 行）转手调用）。三步之后，这个 OpOperand 对象搬了家，但它还是原来那个对象：`owner` 不变，内存地址不变，只是从旧 Value 的使用者变成了新 Value 的使用者。RAUW 本质上就是对所有 use 反复调用 `set`，见 [15-replaceOp-RAUW与erase](15-replaceOp-RAUW与erase.md)。

## 与其他实现的对比

把 MLIR 的 use-list 放到其他编译器的实现里比较：

| 编译器 | def-use chain 实现 | 取舍 |
|---|---|---|
| LLVM | `Value::use_list`，类似的链表，`Use` 对象有 `Prev`/`Next`/`Parent` | 也用侵入式链表，但 LLVM 的 `Use` 用传统的 prev 指针（有分支删除） |
| Sea of Nodes（Graal） | 显式的边对象，节点和边都是一等公民 | 表达力强（边可以带属性），但对象数量翻倍 |
| MLIR | use-list + `back` 指针的指针 | 零分支 O(1) 删除，代价是 `back` 字段难理解 |

MLIR 的选择继承了 LLVM 的侵入式链表传统，用 `back` 指针的指针去掉了删除时的分支。这是用理解成本换运行时性能的取舍：`back` 的含义比 `prev` 难理解，换来的是删除路径上没有分支，而 IR 的 use 边数量在百万级，每条边的增删都要经过这两个函数。

### 与 iplist 的对比

MLIR 的 IR 里还有另一种侵入式链表：Block 里的 Operation、Region 里的 Block 用 LLVM 的 `iplist` 串起来，维护的是结构关系。两种链表的差别如下：

| 属性 | iplist（Operation ∈ Block） | use-list（OpOperand → Value） |
|---|---|---|
| 方向 | 双向（prev + next） | 大致双向（nextUse + back） |
| 存储 | 节点内嵌在 Operation 的 `ilist_node` 基类 | 节点内嵌在 OpOperand 的 `nextUse`/`back` 字段 |
| 头节点 | Block 内嵌的哨兵（sentinel） | `IRObjectWithUseList::firstUse` |
| 删除 | erase(iplist::iterator) | removeFromCurrent（无需 iterator） |
| 遍历 | iplist::iterator（线性） | 从头开始遍历 nextUse |

## 小结

MLIR 的 def-use chain 由三个对象协作：

```text
┌─────────────────────────────────────────────────────────────┐
│  Value V（定义端，IRObjectWithUseList<OpOperand>）          │
│    └─ firstUse ──► （use-list 头）                          │
└─────────────────────────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│  OpOperand（一条 use 边，IROperandBase 子类）                │
│    ├─ owner  = 使用方 op（永不变）                            │
│    ├─ value  = 被引用的 Value（UD link，set 时改）            │
│    ├─ nextUse = 同一 Value 的下一个 use                       │
│    └─ back   = 指向"指向我的指针"的地址（指针的指针）          │
└─────────────────────────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│  Operation（使用方，通过 OpOperand 引用 Value）              │
│    └─ 它的 operand 存储里有一组 OpOperand                    │
└─────────────────────────────────────────────────────────────┘
```

两个方向的查询都落在这几个字段上。UD 方向从 use 到 def，由 OpOperand 的 `value` 字段立即找到被引用的 Value，O(1)。DU 方向从 def 到 use，由 Value 的 `firstUse` 沿 `nextUse` 遍历所有使用者，O(users)。

对链表的修改只有两个原语。`insertInto` 是头插四步，构造新的 use 边时调用。`removeFromCurrent` 是没有分支的三步，删除 use 边时调用。两个原语组合成 `set`，`set` 循环执行就是 RAUW。IR 的构建、重写、销毁中对数据流边的操作，都建立在这两个原语上。

## 参考文献

- [Aho 2006] Dragon Book，第 9 章（数据流分析，def-use / use-def chain 的概念）。
- [Cytron 1991] Cytron et al. SSA 形式，def-use chain 是其工程实现。
- [Click 1995] Sea of Nodes，显式边对象的对比实现。
- Linux kernel `include/linux/list.h`，`list_head` 的 `pprev` 指针的指针设计。
