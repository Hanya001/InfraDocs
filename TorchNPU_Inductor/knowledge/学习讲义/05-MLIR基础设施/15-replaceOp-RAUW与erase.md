# 15 replaceOp、RAUW 与 erase

pattern（rewrite pattern，重写规则）改图时最常用的调用是 `rewriter.replaceOp(op, newValues)`。它做两件事：先把 op 的每个结果的所有使用者改指向新值，这一步叫 RAUW（replaceAllUsesWith，替换全部使用）；再把 op 本身删掉，这一步叫 erase。本章讲这两个动作在数据结构层面具体做了什么：RAUW 怎样沿着 use-list 把一条条使用边搬到新值上，erase 在什么条件下才安全，以及为什么顺序必须是先 RAUW 再 erase。输入是 pattern 匹配成功之后要替换或删除的 op，输出是使用者已经改指新值、旧 op 已经从 IR 中移除的状态；改完的 IR 再交给驱动继续调度。

本章用到的数据结构，也就是 `OpOperand` 的四个字段、`back` 指针、`insertInto()` 和 `removeFromCurrent()`，已经在 [09-def-use-chain与use-list](09-def-use-chain与use-list.md) 讲过。这里先用一段回顾它们，再逐条追踪一次完整的 RAUW。源码基于 LLVM 19.1.7，文件路径相对 `MLIR-Tutorial/third_party/llvm-project/`。

## 15.1 replaceOp 的两个动作

把 `rewriter.replaceOp(op, newValues)` 展开，它是两个动作的组合：

```text
replaceOp(op, newValues)  =
  ① RAUW：把 op 每个结果的所有使用者，改指向 newValues 对应的值
  ② erase：删掉 op（此时它的结果已无人使用，erase 是安全的）
```

以 Toy 方言的 `SimplifyRedundantTranspose` 为例，这条 pattern 在 [14-matchAndRewrite](14-matchAndRewrite.md) 讲过。它调用 `rewriter.replaceOp(外层transpose, {%arg0})`：先把 `%t1`（外层 transpose 的结果）的所有使用者（`return`）改指 `%arg0`，再删掉外层 transpose。

这两步分别维护 SSA 不变量的两个方面。RAUW 维护的是"使用边"，它改的是 use-list，也就是 def-use 链。erase 维护的是"定义点"，它删的是 op 本身以及存放它结果的容器。

顺序必须是先 RAUW 再 erase。如果先 erase，op 的 result 还被下游引用，erase 会让下游的操作数指向已经释放的内存，造成 use-after-free。

`replaceOp` 的默认实现在 `mlir/lib/IR/PatternMatch.cpp` 第 133–142 行：

```cpp
void RewriterBase::replaceOp(Operation *op, ValueRange newValues) {
  assert(op->getNumResults() == newValues.size() && "incorrect # of replacement values");
  replaceAllOpUsesWith(op, newValues);   // ① 把 op 所有结果的使用者改指到 newValues（RAUW）
  eraseOp(op);                           // ② 删掉 op 本身
}
```

`replaceAllOpUsesWith`（`mlir/lib/IR/PatternMatch.cpp` 第 114–120 行）先发出"即将替换"的通知，再对每个结果做 RAUW：

```cpp
void RewriterBase::replaceAllOpUsesWith(Operation *from, ValueRange to) {
  if (auto *rewriteListener = dyn_cast_if_present<Listener>(listener))
    rewriteListener->notifyOperationReplaced(from, to);   // ① 先通知
  replaceAllUsesWith(from->getResults(), to);             // ② 对 from 的每个结果做 RAUW
}
```

通知是发给监听者（listener）的。驱动（driver）把自己注册为 rewriter 的监听者，不过它收到 `notifyOperationReplaced` 时并不更新工作表（worklist），只是把通知转发出去，详见第 16 章。

## 15.2 RAUW 做什么

RAUW 把一个 Value `V` 的所有使用者，也就是所有引用 `V` 的 op 操作数，全部改成引用另一个 Value `W`。改完之后 `V` 没有任何使用者（`use_empty()` 为真），`W` 多出原来 `V` 的那批使用者。

```cpp
// 调用前：addi、return、sub 三个 op 都用 %V
// 调用：V.replaceAllUsesWith(W);
// 调用后：addi、return、sub 三个 op 都改用 %W；%V 无人引用
```

在这个例子里，`addi`、`return`、`sub` 三个 op 本身没有变，变的只是它们的操作数指向哪个值。

RAUW 有三条性质，后面的源码和追踪会说明它们的来历。

- 时间是 O(uses)，只遍历 `V` 的 use 链一次。
- 不分配内存。它不创建任何新对象，而是复用原有的那些 `OpOperand`，把它们从 `V` 的链上摘下来、挂到 `W` 的链上。
- 不删除任何 op。它只改 use-list 的归属，要删 op 得另外调用 `eraseOp`。

源码入口在 `mlir/include/mlir/IR/UseDefLists.h` 第 210–216 行：

```cpp
template <typename ValueT>
void replaceAllUsesWith(ValueT &&newValue) {
  assert((!newValue || this != OperandType::getUseList(newValue)) &&
         "cannot RAUW a value with itself");   // 不允许把 V 换成自己
  while (!use_empty())
    use_begin()->set(newValue);                // 每次处理当前链头上的那一个使用者
}
```

## 15.3 RAUW 改的是哪个方向的链

读 RAUW 时容易卡在一个问题上：它改的是 use-def 链还是 def-use 链。编译原理里这是两个方向相反的术语，第 09 章讲过，这里回顾结论：

| 术语 | 全称 | 方向 | 含义 | MLIR 里的体现 |
|---|---|---|---|---|
| UD chain（use-def） | use-definition chain | use → def（向上） | 从一个使用出发，找它的定义 | `operand.getDefiningOp()`；`OpOperand` 的 `value` 字段 |
| DU chain（def-use） | definition-use chain | def → use（向下） | 从一个定义出发，找它所有的使用 | Value 的 `firstUse` use-list；`value.getUsers()` |

use-list（`firstUse` 链）是 def-use（DU）链的物理实现。MLIR 自己把"存 use-list 的这套机制"笼统地叫 use-def，头文件名就是 `UseDefLists.h`。所以 MLIR 的文字里有时会看到"use-def 边"的说法，严格讲那里指的往往是 DU 链。

RAUW 用的是 def-use（DU）方向，可以从三方面看出来：

- `RewriterBase::replaceAllOpUsesWith(Operation *from, ValueRange to)` 的 `from` 是一个 Operation，它的结果是定义（def）。
- "替换 `from` 的所有使用"，就是找出 `from` 结果的所有使用者，也就是遍历这些结果的 DU 链（use-list）。
- 源码里 `replaceAllUsesWith(from->getResults(), to)` 取的正是 `from` 的结果，对每个结果走它的 use-list。

所以 RAUW 改的是 `from` 的 def-use 边。它不向上找 `from` 的定义，也不改任何定义：`from` 自己就是定义者，RAUW 只动它结果的下游使用者。

同一条边从两头读，名字不一样。一个 `OpOperand` 代表一条 SSA 边，连着使用方 op `U` 和被定义的值 `V`：

```text
                 一条 SSA 边 = 一个 OpOperand
   ┌────────────────────┴────────────────────┐
   从 V（def）侧读                              从 U（use）侧读
   它是 V 的 use-list（DU chain）里的一项         它的 value 字段指向 V（UD link）
   "V 被 U 使用"                                "U 的操作数是 V"
   → V.getUsers() 能枚举到 U                     → U 的这个 operand.getDefiningOp() = V
```

RAUW 做的两件事正好跨这两个方向：

1. 遍历：沿 `V` 的 DU 链（use-list）逐个找到每条边。这一步用的是 def-use 方向。
2. 改写：把每条边的 `value` 字段（UD link）从 `V` 改成 `W`，并把节点从 `V` 的 use-list 搬到 `W` 的 use-list。这一步改了 use-def 指针，同时改了 def-use 链的归属。

读这一章时，凡看到"改 use-list""改 use 链"，指的都是 DU 方向；凡看到"找定义"（`getDefiningOp`），指的才是 UD 方向。

## 15.4 set() 的三个原子动作

先回顾第 09 章的数据结构。每个 Value 内部（经 `ValueImpl`）有一个链表头字段 `firstUse`，指向第一个使用它的 `OpOperand`。所有使用这个 Value 的 `OpOperand` 靠各自的 `nextUse` 字段串成一条单向链，这就是它的 use-list。`V.use_empty()` 等价于 `firstUse == nullptr`，`V.getUsers()` 就是沿 `nextUse` 走一遍。`OpOperand` 继承自 `IROperand`，`IROperand` 再继承 `IROperandBase`。它的关键字段在 `UseDefLists.h` 第 106–113 行和第 183 行：

| 字段 | 类型 | 含义 |
|---|---|---|
| `owner` | `Operation* const` | 使用方 op，构造时定死，永不变 |
| `value` | `IRValueT`（Value） | 被引用的值，RAUW 改的就是它（UD link） |
| `nextUse` | `IROperandBase*` | 链表后继，同一 Value 的下一个使用者 |
| `back` | `IROperandBase**` | 指针的指针，指向"指向我自己的那个指针变量"的地址 |

`use_begin()->set(newValue)` 里的 `set()`（`UseDefLists.h` 第 163–169 行）由三个动作组成：

```cpp
void set(IRValueT newValue) {
  removeFromCurrent();      // ① 把我从当前 value 的 use 链上摘下来
  value = newValue;         // ② 改我的 value 字段，改指向新 value
  insertIntoCurrent();      // ③ 把我插进新 value 的 use 链
}
```

RAUW 就是在 while 循环里反复调用 `set()`：每次搬一条 use 边，循环到 `use_empty()` 为止。三个动作各自的代码如下。

### removeFromCurrent()：从当前链上摘掉自己

`UseDefLists.h` 第 87–93 行：

```cpp
void removeFromCurrent() {
  if (!back)
    return;                 // 我不在任何链上（已经 drop 过），直接返回
  *back = nextUse;          // "指向我的指针"改成指向我的后继，我被绕过
  if (nextUse)
    nextUse->back = back;   // 我的后继的 back 改成原本指向我的那个地址
}
```

`*back = nextUse` 让"指向我的那个指针"改成指向我的后继。这个指针可能是某个 Value 的 `firstUse`，也可能是前驱节点的 `nextUse`，它们是同一个类型的存储位置，所以这一行就把我从链里摘掉了。`if (nextUse) nextUse->back = back` 是在有后继时让后继的 `back` 接管"原本指向我的地址"，这样后继以后也能用 O(1) 摘掉自己。整个函数除了对 `nextUse` 的空检查之外没有分支。

### value = newValue：改指向

这一行赋值把 `OpOperand` 的 `value` 字段（UD link）从旧 Value 改成新 Value。执行完这一行时，这个 `OpOperand` 刚从旧链上摘下来、还没有插进新链，不在任何 value 的 use-list 上；`owner` op 仍然指着它，op 的这个操作数暂时没有归属，下一步就会被插进新链。

### insertIntoCurrent()：头插进新链

`insertIntoCurrent()`（`UseDefLists.h` 第 186 行）转手调用 `insertInto(新value的链)`（`UseDefLists.h` 第 96–103 行）：

```cpp
template <typename UseListT>
void insertInto(UseListT *useList) {
  back = &useList->firstUse;        // ① 我的 back 指向新 value 的 firstUse 字段的地址
  nextUse = useList->firstUse;      // ② 我接手新 value 原来的头节点
  if (nextUse)
    nextUse->back = &nextUse;       // ③ 原头节点的 back 改成指向我的 nextUse
  useList->firstUse = this;         // ④ 新 value 的头现在是我
}
```

这是头插法，把自己插到新 value 链的最前面。四步对应的是"成为新链头"时 `back` 的设置：插完之后我的 `back` 等于 `&新value.firstUse`。

三个动作合起来就是 `set(newValue)`：从旧链摘下，改 `value`，插进新链。`OpOperand` 对象搬了家，但它还是原来那个对象，`owner` 不变，内存地址不变，只是从"旧 value 的使用者"变成了"新 value 的使用者"。

## 15.5 一次完整 RAUW 的逐步追踪

### 初始状态

设 op `S` 和 op `T` 都以 Value `%V` 为操作数，S 先建立，T 后建立。Value `%W` 暂时没有使用者。目标是 `V.replaceAllUsesWith(W)`，让 S、T 都改用 `%W`。

`insertInto` 是头插，后建立的节点在链头，所以初始的 use 链里 T 在链头，S 是第二个也是最后一个节点。节点的命名沿用第 09 章的例子：S 是先插入的节点，T 是后插入的节点：

```text
  Value %V
  └─ firstUse ──► [OpOperand_T] ──nextUse──► [OpOperand_S] ──nextUse──► nullptr
                       │                          │
                    value=%V                   value=%V
                    owner=T                    owner=S
                    back=&(V.firstUse)         back=&(OpOperand_T.nextUse)
                                                  ↑ S 的 back 指向"前驱 T 的 nextUse 字段"

  Value %W
  └─ firstUse ──► nullptr           （空）
```

注意两个节点的 `back` 不同：T 是链头，`back = &(V.firstUse)`；S 是第二个节点，`back = &(T.nextUse)`。这两种情况正好覆盖了头节点和非头节点，下面的追踪会看到 `*back = nextUse` 对两者都成立。

### 进入 while 循环

```cpp
while (!use_empty())        // V.firstUse = T，非空，进入循环
    use_begin()->set(W);    // use_begin() = V.firstUse = OpOperand_T，调用 T.set(%W)
```

### 第一轮：处理 OpOperand_T

`T.set(%W)` 执行三个原子动作。

第一步，`removeFromCurrent()`，把 T 从 V 的链上摘下来：

```cpp
// T.back = &(V.firstUse)，非空
*back = nextUse;     // 即 V.firstUse = T.nextUse = OpOperand_S，V 的链头现在是 S
if (nextUse)         // T.nextUse = S，非空
    nextUse->back = back;   // S.back = &(V.firstUse)，S 现在是链头
```

摘完后 V 的链：

```text
  Value %V
  └─ firstUse ──► [OpOperand_S] ──nextUse──► nullptr
                       │
                    value=%V
                    owner=S
                    back=&(V.firstUse)        ← S 成为链头，back 改指向 V.firstUse
```

T 此刻被绕过，不在任何链上，但 `T.value` 还是 `%V`，`T.owner` 还是 T。

第二步，`value = newValue`：

```text
  T.value = %W          ← T 现在指向 %W（UD link 改向）
```

第三步，`insertIntoCurrent()`，即 `insertInto(%W 的链)`，把 T 头插进 W 的链：

```cpp
back = &useList->firstUse;        // T.back = &(W.firstUse)
nextUse = useList->firstUse;      // T.nextUse = W.firstUse = nullptr（W 原来是空的）
if (nextUse) ...                  // nextUse 为空，跳过
useList->firstUse = this;         // W.firstUse = OpOperand_T
```

插完后 W 的链：

```text
  Value %W
  └─ firstUse ──► [OpOperand_T] ──nextUse──► nullptr
                       │
                    value=%W         ← 已改
                    owner=T
                    back=&(W.firstUse)
```

第一轮结束时的全局状态：

```text
  %V : firstUse ──► [OpOperand_S] ──► null        （只剩 S 一个使用者）
  %W : firstUse ──► [OpOperand_T] ──► null        （T 已搬来）
```

### 第二轮：处理 OpOperand_S

回到 while 顶部重新判断：

```cpp
while (!use_empty())        // V.firstUse = S，非空，仍进入循环
    use_begin()->set(W);    // use_begin() = V.firstUse = OpOperand_S，调用 S.set(%W)
```

`S.set(%W)` 执行三个原子动作。

第一步，`removeFromCurrent()`，把 S 从 V 的链上摘下来：

```cpp
// S.back = &(V.firstUse)，非空
*back = nextUse;     // 即 V.firstUse = S.nextUse = nullptr，V 的链头变成空
if (nextUse) ...     // S.nextUse 为空，跳过
```

摘完后 V 的链：

```text
  Value %V
  └─ firstUse ──► nullptr           ← V 现在没有任何使用者
```

第二步，`value = newValue`：`S.value = %W`。

第三步，`insertIntoCurrent()`，即 `insertInto(%W 的链)`，把 S 头插进 W 的链：

```cpp
back = &useList->firstUse;        // S.back = &(W.firstUse)
nextUse = useList->firstUse;      // S.nextUse = W.firstUse = OpOperand_T（W 现在有 T 了）
if (nextUse)
    nextUse->back = &nextUse;     // T.back = &(S.nextUse)，T 成为第二个节点
useList->firstUse = this;         // W.firstUse = OpOperand_S
```

插完后 W 的链：

```text
  Value %W
  └─ firstUse ──► [OpOperand_S] ──nextUse──► [OpOperand_T] ──nextUse──► nullptr
                       │                          │
                    value=%W                   value=%W
                    owner=S                    owner=T
                    back=&(W.firstUse)         back=&(OpOperand_S.nextUse)
```

第二轮结束时的全局状态：

```text
  %V : firstUse ──► nullptr          （空）
  %W : firstUse ──► [S] ──► [T] ──► null   （S、T 都搬来了，S 在前，因为是头插）
```

### 循环结束

再次回到 while 顶部时，`V.firstUse == nullptr`，`use_empty()` 为真，退出循环。

### 调用前后的对照

| | 调用前 | 调用后 |
|---|---|---|
| `%V` 的使用者 | {S, T} | 空集 |
| `%W` 的使用者 | 空集 | {S, T} |
| op `S` 的操作数指向 | `%V` | `%W` |
| op `T` 的操作数指向 | `%V` | `%W` |
| 新建的 `OpOperand` | — | 0 个（S、T 是原有对象搬家） |
| 删除的 op | — | 0 个（只动 use-list，不动 op） |

S、T 两个 op 的操作数都从 `%V` 改指 `%W`，`%V` 变成无人引用。

有一个细节：RAUW 之后 `%W` 的链里是 `S → T`（S 在前），而调用之前 `%V` 的链里是 `T → S`（T 在前）。顺序反了，因为每次都是头插。这不影响正确性，use 的集合在语义上是无序的，但它说明 RAUW 不保证 use 的顺序。MLIR 另外提供了 `shuffleUseList`（`UseDefLists.h` 第 222 行），某些场景（例如要求编译结果确定、测试结果稳定）需要显式控制 use 的顺序。

## 15.6 RAUW 的四个设计问题

### 为什么 while 里反复调用 use_begin()->set()，而不是遍历链表逐个改

```cpp
while (!use_empty())
    use_begin()->set(newValue);    // 每次都处理当前链头
```

`set()` 会摘掉当前节点（`removeFromCurrent` 改了 `firstUse`）。如果用普通的迭代器"记住 next 再前进"，迭代器保存的 next 会和"链表正在被修改"发生冲突。现在这种写法每次重新取最新的链头，不存在迭代器失效的问题：每次循环时 `firstUse` 都指向还没处理的下一个节点。而且每轮循环链表严格缩短一个节点，循环必然终止。

如果不直接在 use-list 上搬迁，就要先收集所有 user，再逐个修改，相当于重建一遍 use-list。MLIR 借助 `back` 指针让搬迁成为没有分支的 O(uses) 操作，维护 SSA 不变量没有带来额外的时间或空间开销，这是零成本抽象（zero-cost abstraction）的做法。

### 为什么不分配内存

`set()` 全程在搬运现有的 `OpOperand` 对象，只改它的 `value`、`back`、`nextUse` 三个字段，从不 `new`。RAUW 100 个使用者也不分配一个字节。编译器处理的 IR 动辄有百万条 use 边，这一点对编译器的性能很重要。

### 为什么 back 是指针的指针

回到 15.5 节的追踪。摘 T（初始状态下的链头）时，`*back = nextUse` 展开成 `V.firstUse = OpOperand_S`；摘 S（初始状态下的非头节点，T 被摘掉后它已经升为链头）时，`*back = nextUse` 展开成 `V.firstUse = nullptr`。两种情况下写的是同一句代码，区别只在 `back` 指向的地址不同。

普通的链表摘一个节点要写 `if (我是头) head=next; else prev->next=next;`，也就是用普通的 `prev` 指针时，摘头节点需要特判 `if (this == firstUse)`，多出一个难以预测的分支，头节点和非头节点各有一份代码。MLIR 用 `back` 消掉了"我是不是头"这个分支：`back` 永远指向该改的那个指针变量，一句 `*back = nextUse` 对两种情况都成立。`back` 把这个分支挪到了插入时，也就是设置 `back` 的值的那一步，换来摘除时无条件的 O(1)。这是用空间（存地址的地址）换分支，用一个不变量换来代码的简洁。

### 为什么有"不能 RAUW 到自己"的断言

```cpp
// UseDefLists.h 第 212–213 行
assert((!newValue || this != OperandType::getUseList(newValue)) &&
       "cannot RAUW a value with itself");
```

如果 `V` 和 `W` 是同一个 Value，`set()` 会先从 V 的链上摘下节点、再把它插回 V 的链。在有多个使用者时这会产生混乱：节点被摘下一个、又插回去，链结构被破坏。断言在源头挡住这种没有意义的调用。

## 15.7 erase 的安全约束

RAUW 把使用者搬走之后，op 的结果就 `use_empty()` 了，这时才能安全 erase。`Operation::erase` 在 `mlir/lib/IR/Operation.cpp` 第 539–544 行：

```cpp
void Operation::erase() {
  if (auto *parent = getBlock())
    parent->getOperations().erase(this);   // 触发 iplist::erase → deleteNode → destroy()
  else
    destroy();                             // 没有 parent block，直接 destroy
}
```

### erase 与 remove 的区别

`Operation.cpp` 第 539–550 行同时定义了 `erase` 和 `remove`：

```cpp
// 从 parent block 移除并销毁
void Operation::erase() {
  if (auto *parent = getBlock())
    parent->getOperations().erase(this);
  else
    destroy();
}

// 只解除与 parent block 的链接，不销毁
void Operation::remove() {
  if (Block *parent = getBlock())
    parent->getOperations().remove(this);
}
```

两者对应生命周期的不同时刻：

- `erase()` 断开与 block 的链接并销毁对象，释放内存。
- `remove()` 只断开链接，op 仍然存活，用于中途转移，例如 clone 之后的移动。

### ~Operation 的两个断言

`mlir/lib/IR/Operation.cpp` 第 179–205 行：

```cpp
Operation::~Operation() {
  assert(block == nullptr && "operation destroyed but still in a block"); // 始终有效
#ifndef NDEBUG
  if (!use_empty()) {                                                    // 仅 debug 构建
    emitOpError("operation destroyed but still has uses");
    for (Operation *user : getUsers())
      diag.attachNote(user->getLoc()) << "- use: " << *user << "\n";
    llvm::report_fatal_error("operation destroyed but still has uses");
  }
#endif
  // 析构 OperandStorage（自动从上游 use-list 摘掉它的 operand）、BlockOperand、Region、properties 等
}
```

两个断言的有效范围不同。`block == nullptr` 的断言在所有构建中都有效，它保证 op 先从 block 里摘出来再销毁。`use_empty()` 的检查在 `#ifndef NDEBUG` 里，只在 debug 构建中存在；debug 构建下它会报错，并把每个还在使用这个 op 的 op 作为附注打印出来。

由此有一个需要特别注意的后果：在 release 构建下，`use_empty()` 的检查完全不存在。一个还有使用者的 op 被 erase 之后，下游 op 的操作数指向已经释放的内存，是静默的 use-after-free，可能在任意时刻崩溃。安全的做法是在 erase 之前对所有 result 做 RAUW，或者把所有 use 清空。

析构函数的后半部分依次析构 `OperandStorage`、`BlockOperand`、`Region`、properties 等。析构 `OperandStorage` 时，op 的每个操作数自动从上游 value 的 use-list 里摘掉，也就是对每个操作数调用 `removeFromCurrent`。

### RewriterBase::eraseOp 的步骤

rewriter 层面的删除是 `eraseOp`（`mlir/lib/IR/PatternMatch.cpp` 第 161–231 行）。它的第一步是一个硬断言，这是写 pattern 时最常见的崩溃来源：

```cpp
// PatternMatch.cpp 第 161–162 行
void RewriterBase::eraseOp(Operation *op) {
  assert(op->use_empty() && "expected 'op' to have no uses");   // 结果还有人使用，断言失败
  ...
}
```

所以正确的顺序永远是先 `replaceOp` 或 `replaceAllUsesWith` 把使用者引走，再 `eraseOp`。不能对一个结果还有使用者的 op 直接调用 `eraseOp`。

接下来，如果 op 带有嵌套的 region，`eraseOp` 按后序（post-order，先删除被支配者、后定义者）逐个删除嵌套的 op（`eraseTree`，`PatternMatch.cpp` 第 194–228 行），让监听者每次看到的都是一致的 IR。然后是 `dropAllUses()` 加 `op->erase()`（`PatternMatch.cpp` 第 184–189 行）：

```cpp
rewriteListener->notifyOperationErased(op);   // 通知（驱动据此更新工作表）
op->dropAllUses();                            // 显式断掉 op 结果上的全部 use（图区域里可能有环）
op->erase();                                  // 从 block 的 iplist 摘除并释放
```

`dropAllUses`（`UseDefLists.h` 第 202 行）是 `while(!use_empty()) use_begin()->drop()`，`drop()` 调用 `removeFromCurrent()`，用的还是 use-list 的摘除。

`eraseOp` 删除的内容可以分成三部分：

| 删除的对象 | 怎样删除 |
|---|---|
| op 的入边，也就是 op 作为操作数引用的那些 value 上的 use | `OperandStorage`（尾部的 `OpOperand[]`）析构时，每个 `OpOperand` 自动从对应 value 的 use-list 摘掉（见 [13-use-def链的形成](13-use-def链的形成.md)） |
| op 的出边，也就是 op 的结果被哪些 op 使用 | `dropAllUses()` 主动把结果 use-list 上的每个 `OpOperand` 摘掉。由于开头的断言，走到这一步时 use-list 应该已经空了；这一步是给图区域（不要求 SSA 支配的 region）准备的 |
| op 自身 | `op->erase()`（`Operation.cpp` 第 539 行）把它从 block 的 `iplist<Operation>` 摘除，iplist 随即用 `destroy()` 释放这块尾分配的内存（见 [12-Operation-create与尾分配](12-Operation-create与尾分配.md)） |

也就是说，erase 由三部分组成：摘入边（自动完成）、摘出边（`dropAllUses`）、出 block（iplist 的 erase）。它们都是构建 IR 时挂接的反向操作。

### 安全删除的步骤

```text
安全路径：
   1. 确保 op 不在 block 中（或调用 erase 时自动解除）
   2. 对所有 result 调用 result.replaceAllUsesWith(someOtherValue) 或 dropAllUses()
   3. op->erase()（或依赖 PatternRewriter 的 eraseOp）
```

对 pattern 匹配到的 op（matched op），`PatternRewriter` 的流程会先处理它的 uses 再 erase，`replaceOp` 就是先 RAUW 再调 `eraseOp`。对于 matched op 之外的其他 op，必须先调用 `replaceAllUsesWith` 再 erase。这就是"先 RAUW 再 erase"这个顺序的物理根源。`rewriter.replaceOp(op, newValues)` 里的 RAUW 那一步，就是把 op 每个结果的 use-list（DU chain）上的所有 `OpOperand` 逐个 `set()` 搬到新值的 use-list 上。搬完之后旧结果变为 `use_empty()`，紧接着的 `eraseOp` 才不会触发 `assert(use_empty())` 而崩溃。

### 常见错误

| 错误 | 后果 | 正确做法 |
|---|---|---|
| 对仍有 uses 的 op 直接 `erase()` | release 构建下静默 use-after-free | 先 `replaceAllUsesWith`（或 `dropAllUses`），再 erase |
| `delete op` | 前缀区没有释放，原始 malloc 指针丢失 | 使用 `op->erase()` 或 `op->destroy()` |
| erase 之后保留 op 指针继续使用 | 内存已经释放 | 不再使用这个指针 |
| 在 walk 中 erase 其他尚未访问的 op | 未定义行为，文档没有保证 | 先收集，遍历结束后再修改（collect-and-mutate-after） |
| 把一个 value RAUW 到它自己 | 断言失败 | 检查 `this != getUseList(newValue)` |
| 在 attach 之前调用 `region.getContext()` | 断言失败（`container == nullptr`） | Region 必须先关联到父 op |
| 依赖 `getUsers()` 不返回重复项 | 同一个 op 多处使用同一个 value 时，它会重复返回 | 需要时去重 |
| 混淆 `getSinglePredecessor` 和 `getUniquePredecessor` | 条件分支指向同一个 block 时，前者返回 null | 按语义选用 |
| 对带 `ZeroOperands` trait 的 op 动态添加 operands | 断言失败（`setOperands` 检查 `operands.empty()`） | 创建时确保 `hasOperandStorage=true` |

其中几条需要补充说明。

不能对 op 调用 `delete` 的原因是 Operation 的内存布局。Operation 的结果反向存放在前缀区，`Operation*` 指向的是主体开头，不是内存块的开头。`delete` 只释放 `Operation*` 所指的位置，原始的 malloc 指针在前缀区之前，没有被释放。`op->erase()` 和 `op->destroy()` 内部会算出 `prefixAllocSize`，后退到真正的 malloc 指针再释放，布局的细节见 [12-Operation-create与尾分配](12-Operation-create与尾分配.md)。

在 walk 的回调里，允许删除的只有当前这个 op 或 block，而且要求是后序遍历，或者是前序遍历并且删除之后返回 `skip()`。删除其他 op 要等遍历结束，规则见 [10-遍历IR](10-遍历IR.md)。

`getUsers()` 会返回重复项，是因为 `user_iterator` 是 `use_iterator` 的投射：它把每个 `OpOperand` 映射到它的 `owner`，同一个 op 的两个操作数引用同一个 value 时，这个 op 会被枚举两次。

`getSinglePredecessor()` 要求有且只有一条 BlockOperand 边指向这个 block，重复的边也算多条，所以条件分支的两条边指向同一个 block 时它返回 null。`getUniquePredecessor()` 只要求所有边来自同一个 block，重复的边不影响结果。这两个 API 和 Region 的 `getContext()` 见 [08-Block-Region与控制流](08-Block-Region与控制流.md) 与 [10-遍历IR](10-遍历IR.md)。

上表涉及的遍历 API 汇总如下，复杂度和遍历的对象一并列出。遍历规则的细节见 [10-遍历IR](10-遍历IR.md)。

| 操作 | API | 复杂度 | 遍历什么 |
|---|---|---|---|
| 递归遍历 IR（深度优先） | `op->walk(callback)` | O(N) | 所有嵌套的 op、block、region |
| 遍历 op 的所有 uses | `op->use_begin()/use_end()` | O(uses) | 所有使用此 op 结果的 `OpOperand` |
| 遍历 op 的所有 users | `op->getUsers()` | O(uses) | 每个结果的所有使用者的 `Operation*`，可能重复 |
| 遍历 block 的前驱 | `block->getPredecessors()` | O(edges) | 所有以 block 为目标的 `BlockOperand` |
| 遍历 block 的后继 | `block->getSuccessors()` | O(edges) | terminator 的 `BlockOperand[]` |
| 遍历 block 内的 op | `for (auto &op : *block)` | O(ops) | block 的 iplist |
| 遍历 region 内的 block | `for (auto &b : region)` | O(blocks) | region 的 iplist |

## 15.8 replaceOp 的完整过程

把 RAUW 和 erase 合起来看 `replaceOp`，它分三步：

1. 通知监听者：`notifyOperationReplaced(op, newValues)`。这一步在 `replaceAllOpUsesWith` 内部，驱动收到后把它转发给可选的 `config.listener`。
2. RAUW：对 op 的每个结果，把这个结果的所有使用者改指向 `newValues` 里对应的值。
3. erase：现在 op 的结果都 `use_empty()` 了，`eraseOp(op)` 删除它。

对照 `SimplifyRedundantTranspose` 里的 `rewriter.replaceOp(外层transpose, {%arg0})`：

- 第 2 步把 `%t1`（外层 transpose 的结果）的所有使用者（`return`）改指 `%arg0`，做法是沿 `%t1` 的 use-list 把 `return` 的 `OpOperand` 搬到 `%arg0` 的 use-list 上。
- 第 3 步删除外层 transpose，此时 `%t1` 已经 `use_empty()`。

整个过程的物理动作都是第 09 章两个原语的组合：

- RAUW 的每次 `set` 等于 `removeFromCurrent`、改 `value`、`insertInto` 三个动作。
- erase 触发 `~Operation`，析构 `OperandStorage` 时自动从上游 value 的 use-list 摘掉它的每个 operand，也就是对每个 operand 调用 `removeFromCurrent`。

构建、搬迁、拆除 use 边用的是同一套 `back`、`nextUse`、`insertInto`、`removeFromCurrent` 原语。构建时 `OpOperand` 的构造函数调用 `insertInto`，建起一条 use 边（见 [13-use-def链的形成](13-use-def链的形成.md)）；RAUW 用 `removeFromCurrent` 加 `insertInto` 搬迁一条已有的 use 边；`drop` 和 `eraseOp` 用 `removeFromCurrent` 拆除它。

匹配（match）沿着 use-def 链去看一个 op 的操作数由谁定义；替换（replace）用 rewriter 改图。改图的原子动作 `replaceOp` 和 `eraseOp` 在数据结构层面都是 use-def 边的拆除与重接，重写没有引入新的底层数据结构。

### 改图动作与数据结构操作的对应

下表把 `RewriterBase` 的各个改图动作对应到构建 IR 时的挂接。编号沿用构建 IR 时的挂接表（见 [11-从AST到IR-OpBuilder](11-从AST到IR-OpBuilder.md)）：挂接②是属性挂到 op 上，挂接③是 op 挂进父 block，挂接⑥是结果挂到 op 上，挂接⑦是操作数挂到 value 的 use-list 上。重写就是反向拆除这些挂接。

| 改图动作 | 拆除或修改的是哪一步挂接 | 数据结构层面 | rewriter API |
|---|---|---|---|
| 改某条 use-def 边的指向 | 挂接⑦（操作数到 value）的部分修改 | `OpOperand.set(newValue)`，即 `removeFromCurrent`、改 `value`、`insertInto` | `replaceAllUsesWith(from, to)`、`replaceUsesWithIf` |
| 把 op 的结果整体替换 | 改所有引用旧结果的边（挂接⑦），删旧 op 的结果和 op 自身（挂接⑥、③） | 对每条结果做 RAUW，再 `eraseOp` | `replaceOp(op, newValues)` |
| 删一个死 op | op 出 block（挂接③），摘掉它的入边（挂接⑦） | `dropAllUses` 加 `iplist::erase` | `eraseOp(op)` |
| 原地改 op 的属性或操作数 | 修改属性挂接（挂接②）或操作数指向（挂接⑦） | 改字段之后发通知 | `modifyOpInPlace(op, lambda)`（`PatternMatch.h` 第 629 行） |
| 把 op 挪到别的位置 | 重接 op 到 block 的挂接（挂接③） | `iplist::splice` 加通知 | `moveOpBefore`、`moveOpAfter` |

构建和重写共用同一套 use-def 和 iplist 的原语，只是方向相反：`OpBuilder::create<>` 一次完成若干挂接，`rewriter.replaceOp` 和 `eraseOp` 一次反向拆除若干挂接。

## 15.9 死代码消除

"先 RAUW 再 erase"的批量版本是死代码消除（dead code elimination，DCE），也就是 Dragon Book 第 9.4 节讲的经典算法。DCE 的核心是：一个 op 如果没有副作用，并且它的结果无人使用，它就是死的，可以删除。删除之后，它的操作数的定义 op 可能也变成死的，于是继续删除，这是一个递归过程。第 14 章讲的 `addOperandsToWorklist` 的"向上回溯"就是这个递归过程在工作表上的实现方式。MLIR 用 `isOpTriviallyDead` 加 `eraseOp` 实现 DCE，[18-BufferCastOpFold](18-BufferCastOpFold.md) 会用到它。

## 小结

- `replaceOp` 等于 RAUW 加 erase。RAUW 把 op 结果的所有使用者改指向新值，erase 删掉 op。顺序必须先 RAUW 再 erase。
- RAUW 是 O(uses) 且不分配内存的。它在 while 循环里反复调用 `set`，每次搬一条 use 边，不创建任何对象。
- RAUW 沿 def-use 链（use-list）遍历，改的是每条边的 `value` 字段（UD link）。
- `back` 是指针的指针，头节点和非头节点的摘除用的是同一句 `*back = nextUse`。
- erase 有两个断言：`block == nullptr` 始终有效，`use_empty()` 只在 debug 构建中存在。release 构建下删除一个还有使用者的 op 是静默的 use-after-free。
- 不能 `delete op`，因为前缀区使原始的 malloc 指针不在 `Operation*` 所指的位置。用 `erase` 或 `destroy`。
- DCE 是安全删除的批量版本：`isOpTriviallyDead` 加 `eraseOp` 加工作表的向上回溯。

## 本章源码索引

行号以 LLVM 19.1.7 为准。同一个函数的行号范围有几种相近的记法，表中一并列出。

| 位置 | 内容 |
|---|---|
| `mlir/include/mlir/IR/UseDefLists.h` 第 106–113 行、第 183 行 | `OpOperand` 的关键字段 |
| `UseDefLists.h` 第 87–93 行 | `removeFromCurrent`（另一处记作第 86–93 行） |
| `UseDefLists.h` 第 96–103 行 | `insertInto` |
| `UseDefLists.h` 第 163–169 行 | `set` |
| `UseDefLists.h` 第 186 行 | `insertIntoCurrent`，它转手调用 `insertInto` |
| `UseDefLists.h` 第 202 行 | `dropAllUses` |
| `UseDefLists.h` 第 210–216 行 | `replaceAllUsesWith`（另两处记作第 211–216 行；RAUW 循环本身在第 213 行） |
| `UseDefLists.h` 第 212–213 行 | 不允许 RAUW 到自己的断言 |
| `UseDefLists.h` 第 222 行 | `shuffleUseList` |
| `mlir/lib/IR/PatternMatch.cpp` 第 114–120 行 | `replaceAllOpUsesWith`（另一处记作第 114–128 行） |
| `PatternMatch.cpp` 第 133–142 行 | `replaceOp`（其他两处记作第 133–150 行、第 133–157 行） |
| `PatternMatch.cpp` 第 161–231 行 | `eraseOp` 与后序的 `eraseTree`；硬断言在第 161–162 行，`dropAllUses` 加 `op->erase()` 在第 184–189 行，`eraseTree` 在第 194–228 行 |
| `mlir/lib/IR/Operation.cpp` 第 179–205 行 | `~Operation` |
| `Operation.cpp` 第 539–550 行 | `erase` 与 `remove`（其中 `erase` 为第 539–544 行） |

## 参考文献

- [Aho 2006] Dragon Book，第 9.4 节（死代码消除算法）、第 9 章（SSA 变更）。
- [Cytron 1991] Cytron 等，SSA 不变量在重写时的维护。
- [Lattner 2020] Lattner 等，"MLIR"，RAUW 与 erase 的设计。
- LLVM 的 `Value::replaceAllUsesWith`，RAUW 机制的对比实现。
