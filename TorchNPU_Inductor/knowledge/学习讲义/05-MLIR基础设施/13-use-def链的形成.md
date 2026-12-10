# 13 use-def 链的形成

这一章讨论数据流图上的边是怎样建立起来的。第 12 章讲 `Operation::create` 的初始化顺序时提到，第 3 步构造 `OperandStorage` 的同时就建立了 use-def 链，但只指出了它在哪一步发生。这一章讲清楚它的机制：`OpOperand` 的构造函数会把自己插进它所引用的 `Value` 的 use-list（使用者链表），所以一个 op 以另一个 op 的结果为操作数时，两者之间的边不需要任何显式的调用就建立起来了。use-list 本身的数据结构（`nextUse`、`back`、`owner` 三个字段和 `firstUse` 头指针）在第 09 章讲过（参见 [09-def-use-chain与use-list](09-def-use-chain与use-list.md)），这一章从"链在构造时怎样自动形成"的角度来讲，不重复数据结构的介绍。

结构树只决定谁包含谁，数据流边才决定语义依赖，死代码消除、全局值编号（GVN）、公共子表达式消除（CSE）这些优化都建立在 use-def 图上（见第 11 章）。所以这一章除了构造机制，还讨论三件相关的事：SSA 的支配不变量为什么在构造时就自动成立；销毁一个 op 时的 `use_empty` 检查；操作数和属性的语义边界。例子仍然用 NorthStar 方言的 `SoftmaxOp`，源码基于 LLVM 19.1.7，路径相对于 `MLIR-Tutorial/third_party/llvm-project/mlir/`。

## SSA 不变量与构造即入链

SSA（静态单赋值）的核心不变量是每个值只定义一次，并且定义支配所有使用（见 [05-MLIR在编译器学科中的位置](05-MLIR在编译器学科中的位置.md)）。在传统的 SSA 构造里，这个不变量需要显式维护：Cytron 等人 1991 年提出的算法要计算支配边界、插入 φ 节点、给变量重命名，这是 SSA 构造的经典难点。

MLIR 的做法不同：use-def 边的建立是构造的副作用。创建一个 `Operation` 并传入操作数时，use-def 边随之自动建立，因为 `OpOperand` 的构造函数会把自己插进 `Value` 的 use-list。于是 def-use 关系（见第 09 章）在构造完成时就自动正确，不需要单独的"建立边"这一步。

这样设计的动机是让正确性由数据结构的构造来保证，而不是事后检查。传统编译器常常先建好 IR，再运行一个验证 pass 检查它对不对；在 MLIR 里，只要构造完成，use-def 关系就是对的。MLIR 还用 block argument 取代了 φ 节点（见 [08-Block-Region与控制流](08-Block-Region与控制流.md)），传统 SSA 构造里插入 φ 节点的问题因此不存在，支配性则由构建顺序保证，见本章"支配性怎样由构建顺序保证"一节。

## `OperandStorage` 的批量构造

先回到第 12 章讲的第 3 步。`Operation::create` 初始化操作数的代码在 `mlir/lib/IR/Operation.cpp` 第 139-142 行：

```cpp
if (needsOperandStorage) {
  new (&op->getOperandStorage()) detail::OperandStorage(
      op, op->getTrailingObjects<OpOperand>(), operands);
}
```

`OperandStorage` 的构造函数在 `mlir/lib/IR/OperationSupport.cpp` 第 239-246 行：

```cpp
detail::OperandStorage::OperandStorage(Operation *owner,
                                       OpOperand *trailingOperands,
                                       ValueRange values)
    : isStorageDynamic(false), operandStorage(trailingOperands) {
  numOperands = capacity = values.size();
  for (unsigned i = 0; i < numOperands; ++i)
    new (&operandStorage[i]) OpOperand(owner, values[i]);  // placement new
}
```

`OperandStorage` 位于 `Operation` 主体之后的尾分配区，它管理同一个尾分配区里的 `OpOperand` 数组（`trailingOperands`）。构造函数把操作数的个数和容量都设为 `values.size()`，然后对这个数组里的每个位置 placement new 一个 `OpOperand(owner, values[i])`，也就是在数组的这一格上直接调用 `OpOperand` 的构造函数。对 `SoftmaxOp` 来说，`values` 里只有 `%0`，所以只构造一个 `OpOperand`。

## `IROperand` 构造函数的副作用

`OpOperand` 继承 `IROperand<OpOperand, Value>`，继承关系在 `mlir/include/mlir/IR/Value.h` 第 280-285 行（`OpOperand` 的类声明从同一文件第 267 行起），构造函数在 `mlir/include/mlir/IR/UseDefLists.h` 第 130-133 行：

```cpp
IROperand(Operation *owner, IRValueT value)
    : detail::IROperandBase(owner), value(value) {
  insertIntoCurrent();   // 构造即入链
}
```

构造函数先用 `owner` 初始化基类 `IROperandBase`，用 `value` 初始化保存被引用值的字段，然后调用 `insertIntoCurrent()`（`UseDefLists.h` 第 186 行）。`insertIntoCurrent()` 调用 `insertInto(DerivedT::getUseList(value))`。对 `OpOperand` 来说，`getUseList` 的实现在 `Value.h` 第 270-272 行：

```cpp
static IRObjectWithUseList<OpOperand> *getUseList(Value value) {
  return value.getImpl();
}
```

它直接返回 `value.getImpl()`，也就是 `Value` 背后的 `ValueImpl` 对象。`ValueImpl` 继承自 `IRObjectWithUseList<OpOperand>`，use-list 的头指针 `firstUse` 就来自这个基类。所以 `insertInto` 做的事就是把当前这个 `OpOperand` 头插进 value 的 `firstUse` 链表。

`OpOperand` 一旦构造出来，就已经挂在它所引用的 `Value` 的 use-list 上。use-def 链的建立不需要额外的显式调用，它是构造函数的副作用。

以 `SoftmaxOp` 把 `get_tensor_op_1` 的结果 `%0` 用作操作数为例，这一段的调用关系是：

```text
SoftmaxOp 的 OperandStorage 构造
  └─ new OpOperand(softmaxOp, %0)
       └─ insertIntoCurrent()
            └─ insertInto(%0 的 use-list)
                 → %0.firstUse = softmaxOp 的 operand
```

`get_tensor_op_1` 的结果这个 value 的 use-list 上从此多了一个节点，指向 `SoftmaxOp` 的 operand。数据流图上的"边"在数据结构上就是这样实现的，而且它的建立是自动的。

## use-list 上的头插：`insertInto` 的四步

先回顾 use-list 的数据结构，细节见第 09 章。use-list 的节点是 `IROperandBase`（`UseDefLists.h` 第 35-114 行），指针字段嵌在 `OpOperand` 对象自身里，不另外分配链表节点，所以叫侵入式链表（intrusive linked list）。它有三个字段：`nextUse` 指向同一个 value 的下一个使用，`back` 指向前驱节点的 `nextUse` 字段的地址，`owner` 指向拥有这个 operand 的 op。Value 一侧的容器是 `IRObjectWithUseList`（`UseDefLists.h` 第 189-294 行），它只持有一个头指针 `firstUse`，即 `IRObjectWithUseList::firstUse`；每个 value 的使用者列表就由 `IROperandBase` 的节点和这个头指针维护。`back` 的类型是"指向指针的指针"（`IROperandBase**`），而不是指向前驱节点，这使头插和任意位置的删除都是 O(1)，不需要对头节点做特判。

`insertInto` 在 `UseDefLists.h` 第 96-103 行（原始笔记里有一处记作第 97-103 行）：

```cpp
template <typename UseListT>
void insertInto(UseListT *useList) {
  back = &useList->firstUse;        // ① back 指向 value 的 firstUse 字段
  nextUse = useList->firstUse;      // ② 接到原链表头
  if (nextUse)
    nextUse->back = &nextUse;       // ③ 原头节点的 back 改指向当前节点
  useList->firstUse = this;         // ④ 当前节点成为新头
}
```

这是双向链表的头插法，O(1)。用"添加新使用者"的场景走一遍。设 value V 的 use-list 上原来有两个使用者，即 A 的 operand 和 B 的 operand，分别记作 `A_use` 和 `B_use`。现在 `SoftmaxOp` S 新增了对 V 的使用，它对应的 `OpOperand` 记作 `S_use`。`S_use` 构造时的四步是：

```text
① S_use.back    = &V.firstUse
② S_use.nextUse = A_use          （原来的链头）
③ A_use.back    = &S_use.nextUse
④ V.firstUse    = S_use

插入前:  V.firstUse → A_use → B_use → ∅

插入后:  V.firstUse → S_use → A_use → B_use → ∅
         (S_use.nextUse=A_use, A_use.back=&S_use.nextUse)
```

每个 use 节点都可以通过 `owner` 字段回到使用它的 `Operation`，所以遍历 use-list 就能得到所有的使用者，这是 `getUsers()` 的做法（`UseDefLists.h` 第 267-274 行）。同一个 op 的多个 operand 引用同一个 Value 时，`getUsers()` 会把这个 op 返回多次（见 [10-遍历IR](10-遍历IR.md)）。

头插法意味着新使用者排在链头，use-list 的顺序是"后构造的在前"，而不是"先构造的在前"。这不影响正确性，因为 use 集合在 SSA 语义里是无序的；在需要确定性的场景下（例如测试的稳定性），MLIR 另有 `shuffleUseList`（`UseDefLists.h` 第 222 行）来显式控制顺序。

## 从 `builder.create` 到 use-def 边建立的完整路径

把前面的几步连起来，以 `builder.create<AddIOp>(loc, lhs, rhs)` 为例，use-def 边建立的全过程是：

```text
你写：builder.create<AddIOp>(loc, lhs, rhs)
  │
  ├─ OpBuilder::create
  │   ├─ OperationState 收集 operands=[lhs, rhs]
  │   └─ Operation::create(state)
  │       └─ OperandStorage 构造
  │           └─ 对每个 operand：
  │               └─ placement new OpOperand(owner, value)
  │                   └─ 构造函数副作用：insertIntoCurrent()
  │                       └─ insertInto(value 的 use-list)   边在这里建立
  │
  └─ 你拿到 addi 操作（边已经建好）
```

整个过程中，调用方没有写任何一行"建立 use-def 边"的代码，这一步内建于 `OpOperand` 的构造函数：只要 `OpOperand` 被构造，它就一定挂在使用链上。反过来，只要 `Operation` 被正确 erase，它的 operand 就一定从使用链上摘下来，因为析构函数会自动调用 `removeFromCurrent()`（见第 15 章）。

## 支配性怎样由构建顺序保证

构造即入链解释了 use-def 边是怎样建立的，接下来解释它为什么能同时满足 SSA 的支配不变量。MLIR 在构造 IR 时不做显式的支配树计算，支配不变量是靠构建顺序维护的。

第 11 章讲 AST 到 IR 的前端时强调过，递归构建是先算操作数、后算使用者的：

```cpp
mlir::Value lhs = mlirGen(*binop.getLHS());   // 先算左操作数
mlir::Value rhs = mlirGen(*binop.getRHS());   // 再算右操作数
return builder.create<AddOp>(location, lhs, rhs);  // 后算加法
```

这个顺序保证了操作数一定先于使用者被构造。`OpOperand` 构造即入链，所以 use-def 边建立的时候，被引用的 Value 一定已经存在。再加上 `OpBuilder` 的插入点管理（见第 11 章）保证 op 被插入 Block 的位置在操作数的定义之后，三者合在一起，SSA 的支配不变量就在构造时被隐式维护了，不需要显式的支配树计算。

传统 SSA 构造和 MLIR 的做法对应两种不同的场景。Cytron 等人 1991 年的算法处理的是把已有的非 SSA IR 转换成 SSA：从 CFG 计算支配树和支配边界，在支配边界处插入 φ 节点，再用栈给变量重命名。MLIR 的场景是从零构造 IR，前端处理的 AST 天然有顺序，子表达式先于父表达式，所以支配性可以靠构建顺序保证，不需要这个算法。前一种是"转换"，后一种是"构造"，后者的支配性维护成本低得多。

## 销毁时的 `use_empty` 检查

构造时 use-def 链自动建立，销毁时则有一个运行时的检查。`Operation` 的析构函数（`Operation.cpp` 第 179-205 行）里有这样一段：

```cpp
Operation::~Operation() {
  assert(block == nullptr && "operation destroyed but still in a block");
#ifndef NDEBUG
  if (!use_empty()) {
    emitOpError("operation destroyed but still has uses");
    for (Operation *user : getUsers())
      diag.attachNote(user->getLoc()) << "- use: " << *user << "\n";
    llvm::report_fatal_error("operation destroyed but still has uses");
  }
#endif
  // 析构 OperandStorage、BlockOperand、Region、properties...
}
```

`IRObjectWithUseList` 的析构函数（`UseDefLists.h` 第 197-199 行）同样断言 `use_empty()`。这两处检查保证了一条 SSA 的核心不变量：一个仍被引用的 value 不能被销毁。这样就避免了悬挂引用，图的结构保持一致。

这段检查放在 `#ifndef NDEBUG` 里，只在调试构建中存在，release 构建里完全没有。一个还有使用者的 op 被 erase 之后，在 release 构建下是静默的 use-after-free；只有在调试构建下才会触发 `report_fatal_error`，出错时还会把它仍然存在的使用者作为附注打印出来。安全的做法是在 erase 之前先对所有结果做 RAUW（`replaceAllUsesWith`），或者把所有使用都丢弃。

erase 一个 op 之所以要先处理它的结果，是因为两类边的析构行为不对称。op 的 operand 边，也就是它引用上游 value 的那些边，在 `OperandStorage` 析构时自动从上游的 use-list 上摘掉；但 op 的 result 值可能正被下游 op 的 operand 引用，直接释放会让下游指向已经释放的内存。所以必须先调用 `result.replaceAllUsesWith(别的值)`，或者确认 `use_empty()`，再 erase。RAUW 的实现是 `while (!use_empty()) use_begin()->set(newValue)`（`UseDefLists.h` 第 210-216 行），每个 `set` 先 `removeFromCurrent()` 把这个 operand 从旧 value 的链表上摘下来，再把 `value` 字段改成新值，然后 `insertIntoCurrent()` 插进新 value 的链表（`UseDefLists.h` 第 163-169 行）。完整的过程见 [15-replaceOp-RAUW与erase](15-replaceOp-RAUW与erase.md)。

## Operand 与 Attribute 的语义边界

操作数（operand）和属性（attribute）都挂在 `Operation` 上，但语义完全不同。Operand 是运行时数据流的一边，它的值由别的 op 计算得出，参与数据流图。Attribute 是编译期固定的配置参数，不随执行变化，不参与数据流图。对 `SoftmaxOp` 来说，`input`（输入张量）是 operand，`axis = 1`（指定沿第 1 维计算）是 attribute。

设计一个新的 op 时，对每个参数可以用两个问题判断它该放在哪一边：这个值是否由另一条计算链路产生？它是否随程序的执行而变化？答案是"是"，就作为 operand；答案是否，也就是编译期固定的元数据或配置，就作为 attribute。

把 operand 和 attribute 分开，有四方面的收益：

1. 依赖追踪。pass 做死代码消除时，沿 operand 边追踪活跃性，attribute 不参与。
2. 常量折叠。attribute 在编译期已知，可以直接参与折叠计算。
3. 图等价判断。两个 `SoftmaxOp` 如果 operand 相同并且 `axis` 相同，就是等价的；`axis` 的比较由生成的 `Properties::operator==` 完成（`NorthStarOps.h.inc` 第 1443-1447 行）。
4. 文本表示清晰。operand 写在 `(...)` 里，固有属性写在 `{ }` 里。

### `Properties` 机制的由来

`Properties` 是 MLIR 在 2023 年前后引入的机制。在此之前，固有属性全部存在一个 `DictionaryAttr` 里，也就是一个从字符串到 Attribute 的映射。这种做法有三个缺陷：访问要做字符串查找，速度慢；序列化、哈希、比较都要逐项重建；没有类型安全，`dict.get("axis")` 返回的是 `Attribute`，需要手动 cast。

`Properties` 把已知的固有属性提升为强类型的 struct，访问变成直接的成员访问 `prop.axis`，是 O(1) 的，类型在编译期就是 `IntegerAttr`。同时生成的代码保留了 `Properties` 和 `DictionaryAttr` 之间的双向转换，即 `NorthStarOps.cpp.inc` 第 1016-1053 行的 `setPropertiesFromAttr` 和 `getPropertiesAsAttr`，用来兼容文本打印和 bytecode 序列化。可丢弃属性（discardable attribute，存在 `NamedAttrList` 里）则留给 pass 临时做标记，与固有属性严格区分。

## 完整案例：`SoftmaxOp` 的 use-def 链

NorthStar 教程第 5 章的 `main.cpp` 第 291-300 行先创建一个 `GetTensorOp`，再以它的结果为输入创建 `SoftmaxOp`：

```cpp
auto get_tensor_op_1 = builder.create<mlir::north_star::GetTensorOp>(
    loc, tensor_type_1, buffer_op, 0);          // 产生 %0
...
auto softmax_op =
    builder.create<mlir::north_star::SoftmaxOp>(loc, get_tensor_op_1, 1);
```

这个节点的完整构建过程在第 12 章看过，这里只看其中和 use-def 链有关的部分，也就是 `Operation::create` 的第 3 步：

```text
placement new OperandStorage(softmaxOp, trailingOps, [%0])
  └─ new OpOperand(softmaxOp, %0)
       └─ insertIntoCurrent() → %0.useList 头插
            softmaxOp 成为 %0 的 user
```

`create` 返回之后，use-def 链的状态是：

```text
%0 (get_tensor_op_1 的结果)
  └─ firstUse → [SoftmaxOp 的 operand]
                   └─ owner = SoftmaxOp*

SoftmaxOp
  ├─ operands[0] → %0   (OpOperand，持有 value=%0)
  ├─ results[0]  → %1   (新产生的 OpResult)
  └─ properties.axis = IntegerAttr(i64, 1)
```

对应的 IR 文本（`.dump()` 的输出）是：

```mlir
%1 = "north_star.softmax"(%0) <{axis = 1 : i64}>
    : (!ns.tensor<2x2xf32, device = 0>) -> !ns.tensor<2x2xf32, device = 0>
```

输出里的 `%0` 是 operand，是数据流边；`<{axis = 1 : i64}>` 是固有属性，来自 `Properties`。两者共同构成 `SoftmaxOp` 这个 IR 节点。

## `walk` 沿结构树遍历，`getUsers()` 沿 use-list 遍历

IR 构建好之后，要对它做优化和 lowering，第一步是遍历。最常用的遍历入口是 `Operation::walk()`，下文简称 `walk`，它的实现在 `mlir/include/mlir/IR/Visitors.h` 第 127 行起：

```cpp
module->walk([](mlir::Operation *op) {
  llvm::outs() << op->getName() << " @ block " << op->getBlock() << "\n";
});
// 输出顺序（PostOrder 默认）：
//   arith.constant
//   arith.addi
//   func.return
//   func.func
//   module
```

这里遍历的是第 11 章那个计算 `return arg0 + 1` 的函数：`module` 里有一个 `func.func @add_one`，函数体里依次是 `arith.constant`、`arith.addi`、`func.return`。`walk` 沿结构树（region 到 block 到 op）递归下降，对每个 op 调用一次回调。默认的顺序是后序（PostOrder），所以函数体里的三个 op 先被访问，然后是 `func.func`，最后是 `module`。

`walk` 不沿数据流走。要查"谁用了 `%sum`"，得用 `Value::getUsers()`，它沿 `%sum` 的 use-list（`firstUse` 链）遍历。这两类遍历走的是两套数据结构：`walk` 走 Block 和 Region 里的链表，`getUsers()` 走这一章讲的 use-def 链。`walk` 的各种形式和遍历时修改 IR 的规则见第 10 章。

## lowering 中的重写复用构建流程

树构建好之后，lowering 就是在遍历中重写。MLIR 采用渐进式 lowering（progressive lowering）：高层方言（例如 `arith`、`north_star`）的 op 被一组重写模式（Rewrite Pattern）逐个替换成更低层的 op，最终落到 `llvm` 方言。它的骨架是三步：

1. 遍历。`Pass` 框架对每个 op 触发模式匹配，内部用的是 walk 这类遍历。
2. 匹配。模式检查 op 的结构、操作数、属性是否符合要求，这一步是 `match`。
3. 重写。用 `PatternRewriter` 建新 op，这一步又走一遍第 11 章讲的挂接流程；然后把旧 op 的结果 `replaceAllUsesWith` 到新结果，用 `eraseOp` 删掉旧 op。

例如 `arith.addi %arg0, %c1 : i32` 在 lowering 到 LLVM 时会被换成 `llvm.add`：

```text
arith.addi  ──(ConversionPass: walk + match + rewrite)──→  llvm.add
```

重写阶段建新 op 时调用的仍然是 `OpBuilder::create<>`，或者 `PatternRewriter::create`（`PatternRewriter` 继承自 `OpBuilder`），走的仍然是填充 `OperationState`、调用 `Operation::create`、自动挂接这条流程。构建和重写共用同一套挂接动作，所以理解了 IR 是怎样构建出来的，也就理解了它在 lowering 时是怎样被重写的。重写是在已经建好的树上按规则拆除和重组，其中匹配、RAUW 和 erase 的细节分别见第 14、15 章，`BufferCastOpFold` 这个完整例子见第 18 章。

NorthStar 教程的主线也是这样：第 12 章（Conversion）开始把 `north_star` 的 op 逐步 lowering，第 15 章落到 LLVM IR。

## 关键源码文件索引

这一章用到的源码行号如下，路径相对于 `MLIR-Tutorial/third_party/llvm-project/mlir/`（LLVM 19.1.7）：

| 文件 | 内容与行号 |
|---|---|
| `include/mlir/IR/UseDefLists.h` | `IROperandBase` 第 35-114 行；`insertInto` 第 96-103 行（原始笔记里有一处记作第 97-103 行）；`IROperand` 构造函数第 130-133 行；`set` 第 163-169 行；`insertIntoCurrent` 第 186 行；`IRObjectWithUseList` 第 189-294 行，析构函数在第 197-199 行；`replaceAllUsesWith` 第 210-216 行；`shuffleUseList` 第 222 行；`getUsers` 第 267-274 行 |
| `lib/IR/Operation.cpp` | `Operation::create` 初始化操作数的部分在第 139-142 行；析构函数在第 179-205 行 |
| `lib/IR/OperationSupport.cpp` | `OperandStorage` 的构造函数在第 239-246 行 |
| `include/mlir/IR/Value.h` | `OpOperand` 的继承关系在第 280-285 行，类声明从第 267 行起；`getUseList` 在第 270-272 行 |
| `include/mlir/IR/Visitors.h` | `walk` 的实现从第 127 行起 |
| `NorthStarOps.h.inc`、`NorthStarOps.cpp.inc` | `Properties::operator==` 在 `NorthStarOps.h.inc` 第 1443-1447 行；`setPropertiesFromAttr` 和 `getPropertiesAsAttr` 在 `NorthStarOps.cpp.inc` 第 1016-1053 行 |

构建管线上其余文件（`Builders.h`、`Builders.cpp`、`OperationSupport.h`、`Operation.h`）的索引见第 12 章末尾。

## 小结

use-def 链的建立没有对应的显式调用。`OperandStorage` 的构造函数对每个操作数 placement new 一个 `OpOperand`，`OpOperand` 的构造函数调用 `insertIntoCurrent()`，把它头插进所引用 Value 的 use-list。只要构造完成，use-def 关系就是正确的。

支配性由构建顺序保证：前端递归时先构造操作数、后构造使用者，`OpBuilder` 的插入点保证 op 落在操作数定义之后。MLIR 是从零构造 IR，不需要把已有的 IR 转换成 SSA 形式的 Cytron 算法。

析构函数里的 `use_empty` 检查只在调试构建中存在。release 构建下删除一个仍有使用者的 op 是静默的 use-after-free，所以 erase 之前必须先 RAUW 它的结果。头插法使 use-list 的顺序与构造顺序相反，需要确定性时用 `shuffleUseList`。

operand 是数据流边，attribute 是编译期的配置，判断的标准是这个值是否由另一条计算产生、是否随执行变化。`Properties` 用强类型的 struct 代替 `DictionaryAttr` 的字符串查找，并保留与 `DictionaryAttr` 的双向转换以支持打印和序列化。

## 参考文献

- [Cytron 1991] Cytron et al. 传统 SSA 构造算法，与 MLIR 隐式维护的对比。
- [Aho 2006] Dragon Book，第 9 章（SSA 形式与支配关系）。
- [Lattner 2020] Lattner et al. "MLIR"，block argument 与构造即入链的设计。
- MLIR 官方文档 Understanding the IR Structure（https://mlir.llvm.org/docs/Tutorials/UnderstandingTheIRStructure/），渐进式 lowering。
