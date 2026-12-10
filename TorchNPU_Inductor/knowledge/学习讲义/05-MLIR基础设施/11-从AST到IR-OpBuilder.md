# 11 从 AST 到 IR：OpBuilder 与两类挂接

前端把源语言解析成 AST 之后，要把 AST 翻译成 IR。这一章讲这个翻译怎样用 MLIR 的 C++ API 完成。输入是前端解析出的 AST，输出是一棵以 `ModuleOp` 为根的 IR，后面的 pass 在这棵 IR 上遍历和重写。构建时用到三个基础设施：`MLIRContext` 负责持有 Type 和 Attribute（见 [06-MLIRContext](06-MLIRContext.md)），`OpBuilder` 和 `OperationState` 负责创建 op，这一章讲后两个。讲解用一个最小的例子贯穿，一个计算 `return arg0 + 1` 的函数：先手动一步一步把它建出来，每一步说明调用了哪个接口、建立了哪个连接；再看 MLIR 官方 Toy 教程的 `MLIRGen` 怎样用递归下降（recursive descent）的方式遍历 AST 完成同样的事。

这一章的源码引用基于 LLVM 19.1.7，MLIR 源码的路径相对 `third_party/llvm-project/` 目录。按 Dragon Book 的划分，这部分工作属于前端流水线的最后一步：词法、语法、语义分析之后，由语义分析把 AST 翻译成 IR，即语法制导翻译（syntax-directed translation，Dragon Book 第 5 章）。

## IR 由结构树和数据流图组成

MLIR 的 IR 里没有一棵孤立的树。构建 IR 时实际上在同时建立两种结构。

- 结构树：`Operation ⊃ Region ⊃ Block ⊃ Operation` 的嵌套关系，表示谁包含谁。它靠侵入式双向链表 `llvm::iplist` 和 `Region::container` 指针维持。
- 数据流图：`Value → OpOperand → Value` 的 use-def 链，表示谁的数据流向谁。use-def 指"谁使用了哪个值、这个值由谁定义"的关系。数据流图是一张 SSA 图，靠 OpOperand 到 Value 的 use-def 链维持。

```text
【结构树】谁包含谁
  ModuleOp ─region→ [ Block: { FuncOp ─region→ [ Block: { addi, constant, return } ] } ]

【数据流图】谁的数据流向谁
  %arg0 ──┐
          ├──→ addi ──→ %sum ──→ return
  %c1  ──┘
```

构建 IR 的所有动作都归入两类挂接。"挂接"是原文笔记使用的术语，指把一个 IR 对象连接到它的容器或它所引用的对象上的动作。

| 挂接类型 | 做什么 | 底层动作 | 调用的接口 |
|---|---|---|---|
| 结构挂接 | 把一个节点装进容器 | iplist 插入；放置 new（placement-new）`Region(op)` | `OpBuilder::create<>`、`createBlock`、`setInsertionPoint*` |
| 数据流挂接 | 把一个 Value 接成另一个 op 的操作数 | 构造 `OpOperand`，再 `insertInto` 到 Value 的 use-list | `create` 时传入 operands |

每一次 `OpBuilder::create<>` 都会同时触发两类挂接：结构上把 op 插进当前 Block，数据流上把每个 operand 接进对应 Value 的 use-list。两件事都在 `Operation::create` 内部完成。

为了引用方便，下面给构建过程中出现的七种挂接编号：① Region → Op，② Attribute → Op，③ Op → Block，④ Block → Region，⑤ BlockArgument → Block，⑥ OpResult → Op，⑦ Operand → Value。前六种是结构挂接，⑦ 是数据流挂接。

## 这一章在编译栈中的位置

```text
源语言前端 ──AST──→ 【本章范围：AST → MLIR】 ──→ MLIR 多层方言（func / arith / north_star 等）
                                                     │
                                                  lowering
                                                     ↓
                                                  LLVM IR ──→ 机器码
```

本章只讲最前面一段，也就是怎样用 `OpBuilder` 把 AST 翻译成 IR 树。后面的 lowering 是方言之间的逐层转换，做法是在建好的树上继续遍历和重写，见 [13-use-def链的形成](13-use-def链的形成.md)。NorthStar 教程的主线也是这样安排的：CH-5 先把 IR 建出来，CH-12（Conversion）开始把 `north_star` 的 op 逐步 lowering，CH-15 落到 LLVM IR。

## 三个基础设施为什么这样设计

`OpBuilder`、`OperationState` 和 `MLIRContext` 里的 `StorageUniquer` 各解决一个工程问题：

| 要解决的问题 | MLIR 的做法 | 为什么不用更简单的做法 |
|---|---|---|
| 怎样保证 IR 节点被正确地放进容器 | `OpBuilder` 维护一个插入点 `(Block*, iterator)`，`create` 出来的 op 自动插进去 | 如果让调用方手动执行 `block->push_back(op)`，很容易忘记插入，产生不在任何 block 里的游离 op，析构时断言失败。由 builder 统一负责插入就不会遗漏 |
| op 的字段很多（operands、types、attrs、regions、successors），怎样统一传递 | 用 `OperationState` 打包：`OpTy::build` 往里放，`Operation::create` 从里取 | 如果 `create` 直接接收 8 个参数，每个 op 的 build 签名都要重复一遍，而且容易写错 |
| Type 和 Attribute 创建得太频繁，怎样去重 | `MLIRContext` 里的 `StorageUniquer` 做唯一化（intern） | 两个 `i32` 在内存里是同一个指针，比较相等是指针比较，O(1)，而且省内存。见 [06-MLIRContext](06-MLIRContext.md) |

## OpBuilder：带插入点的创建工具

`OpBuilder`（`mlir/include/mlir/IR/Builders.h`）继承自 `Builder`，两类职责分别由基类和派生类承担：

```cpp
// Builders.h 第 50-206 行：Builder 基类，创建 context 级对象（Type / Attr / Loc）
class Builder {
  template <typename Ty, typename... Args> Ty getType(Args&&...);   // getI32Type 等
  template <typename Attr, typename... Args> Attr getAttr(Args&&...);
  IntegerAttr getIntegerAttr(Type type, int64_t value);
  ...
};

// Builders.h 第 210 行：OpBuilder，在 Builder 之上增加"创建 Operation"和插入点
class OpBuilder : public Builder {
  class InsertPoint;                       // 一个 (Block*, Block::iterator) 对
  template <typename OpTy, typename... Args>
  OpTy create(Location location, Args&&... args);     // 核心：建 op 并插入
  Block *createBlock(Region *parent, ...);            // 建 block 并插入 region
  void setInsertionPointToStart(Block *);             // 移动插入点
  ...
private:
  Block *block = nullptr;                  // 当前插入到哪个 block（Builders.h 第 614 行）
  Block::iterator insertPoint;             // block 内的哪个位置（Builders.h 第 617 行）
};
```

`Builder` 基类负责创建 context 级对象：类型（`getI32Type`，`Builders.h` 第 84 行）、属性（`getIntegerAttr`，第 111 行）和位置。

`OpBuilder` 中记录状态的两个字段是 `block` 和 `insertPoint`，它们决定下一个 `create` 出来的 op 落在哪里。移动插入点再 `create`，op 就会出现在那个位置。设置插入点的常用方法如下：

```cpp
void setInsertionPoint(Operation *op);           // op 之前
void setInsertionPointAfter(Operation *op);      // op 之后
void setInsertionPointAfterValue(Value val);     // 在定义 val 的 op 之后
void setInsertionPointToStart(Block *block);     // block 首
void setInsertionPointToEnd(Block *block);       // block 末

// 保存和恢复
InsertPoint saveInsertionPoint() const;
void restoreInsertionPoint(InsertPoint ip);
```

这组方法的行号有两种标注，彼此不一致。素材笔记给出的是具体行号：`setInsertionPointToStart` 在第 434 行，`setInsertionPointToEnd` 在第 439 行，下文按这些具体行号引用。教材给出的是一个范围，第 329–377 行。

`saveInsertionPoint` 和 `restoreInsertionPoint` 用来临时修改插入点、用完后还原，在递归构建里经常需要这样做，后面讲 `MLIRGen` 时会看到。同一件事也可以用 RAII 的 `OpBuilder::InsertionGuard`（`Builders.h` 第 351 行）完成：

```cpp
OpBuilder::InsertionGuard guard(builder);
```

`OpBuilder` 刚构造时 `block == nullptr`，此时直接 `create` 得到的是一个游离 op，不在任何 block 里。所以第一步要先建"根"，再把插入点移进去。

## OperationState：打包创建信息的栈上临时结构

`OperationState`（`mlir/include/mlir/IR/OperationSupport.h` 第 950 行起）是一个栈上的临时结构，把创建一个 op 需要的全部信息打包在一起：

```cpp
// OperationSupport.h 第 950-960 行
struct OperationState {
  Location location;                                 // 第 951 行，这条 op 的源位置
  OperationName name;                                // 第 952 行，"arith.addi" 等
  SmallVector<Value, 4> operands;                    // 第 953 行，操作数（指向别的 Value）
  SmallVector<Type, 4> types;                        // 第 955 行，结果类型
  NamedAttrList attributes;                          // 第 956 行，属性（常量、符号名等）
  SmallVector<Block*, 1> successors;                 // 第 958 行，后继块（终结指令 terminator 才有）
  SmallVector<std::unique_ptr<Region>, 1> regions;   // 第 960 行，它持有的 region
  // 一组 add* 方法往里放内容：addOperands / addTypes / addAttribute / addRegion / addSuccessors
};
```

它的用法是：调用方（或者 `OpTy::build`）先把各项内容写进 `OperationState`，再把它交给 `Operation::create`，由后者读取并分配内存。`addRegion`、`addAttribute` 这些方法就是往里放内容，例如 `state.addRegion()` 放一个空 region，`state.addAttribute(name, attr)` 放一个属性。这时 op 还没有真正建出来，内容只是暂存在这个结构里。

`Operation::create` 怎样读取它、怎样用一次分配放下 op 的所有部件，见 [12-Operation-create与尾分配](12-Operation-create与尾分配.md)，这一章只关心写入和挂接。

需要 `OperationState` 这个中间结构，是为了把两件事分开。如果 `Operation::create` 直接接收 8 个参数（operands、types、attrs、regions、successors 等），每个 op 的 build 签名都要重复一遍，而且容易写错。有了 `OperationState`，`build` 负责表达要创建什么样的 op，`create` 负责实际分配，`build` 可以按任意顺序放入内容，`create` 统一读取。这种中间结构在编译器里很常见，LLVM 的 IRBuilder 也用了类似的做法。

## 目标例子与 MLIR 文本语法

下面从零建出来的 IR，文本形式是这样：

```mlir
module {
  func.func @add_one(%arg0 : i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %sum = arith.addi %arg0, %c1 : i32
    return %sum : i32
  }
}
```

读懂这段文本需要的最小语法集合如下：

| 语法片段 | 含义 | 对应的 IR 实体 |
|---|---|---|
| `module { ... }` | 顶层容器，自带 1 个 Region、1 个 Block | `ModuleOp` |
| `func.func @add_one(...) -> i32 { ... }` | 一个函数；`@add_one` 是符号名属性 | `func::FuncOp`；函数类型以 `TypeAttr` 保存为 `function_type` 属性 |
| `%arg0 : i32` | 函数的入口块参数，类型 `i32` | `BlockArgument`（一种 `Value`） |
| `%c1 = arith.constant 1 : i32` | 常量 op，`1` 是它的属性 | `arith::ConstantOp`；`1` 是一个 `IntegerAttr` |
| `%sum = arith.addi %arg0, %c1 : i32` | 加法，两个操作数 `%arg0` 和 `%c1`，产出一个 `%sum` | `arith::AddIOp`；操作数是 use-def 边 |
| `return %sum : i32` | 终结指令（terminator），把 `%sum` 返回 | `func::ReturnOp` |

四类对象在这个例子里全部出现。

- Attribute：`@add_one`（`StringAttr`，函数名）、`1`（`IntegerAttr`，常量值）、函数类型（`TypeAttr`）。
- Value：`%arg0`（`BlockArgument`）、`%c1` 和 `%sum`（`OpResult`）。
- Block：函数体里那个 `{ ... }` 对应的块；module 也有自己的 body 块。
- Region：`module { }` 和 `func.func { }` 各有一个 Region。

下面逐一把它们建出来。

## 逐步构建 add_one

下面的 C++ 是示意写法，用标准方言 `func` 和 `arith`，便于看清各类挂接。Step 0 是准备，Step 1 到 Step 7 是七步构建。每一步结束时给出当时的 IR 全景，图中以 `+` 开头的行表示本步新增的部分。

### Step 0：准备 context、方言、builder、位置和类型

```cpp
mlir::MLIRContext ctx;
ctx.getOrLoadDialect<mlir::func::FuncDialect>();
ctx.getOrLoadDialect<mlir::arith::ArithDialect>();

mlir::OpBuilder builder(&ctx);                  // builder，插入点暂为空
mlir::Location loc = builder.getUnknownLoc();   // 位置（追溯用，这里用未知位置）
mlir::Type i32 = builder.getI32Type();          // 类型：intern 到 ctx（O(1) 查找或插入）
```

这一步不挂接任何 IR 节点，只是准备。`i32` 是一个被 context 唯一化的 Type 句柄，后面所有地方复用同一个指针。注意 `OpBuilder` 构造后 `block == nullptr`（`Builders.h` 第 614 行），此时直接 `create` 得到的是游离 op，不在任何 block 里。所以下一步必须先建"根"，再把插入点移进去。

这一步结束时：

```text
IR 树：（空，还没有任何 Operation / Region / Block）

context 内部（不在 IR 树里，但已就位）：
  loadedDialects = { "builtin", "func", "arith" }
  typeUniquer 池里有 IntegerTypeStorage(width=32)   ← i32 在这里
  builder.block == nullptr                           ← 插入点为空
```

### Step 1：建根 ModuleOp

```cpp
mlir::ModuleOp module = builder.create<mlir::ModuleOp>(loc);
//    此时插入点仍为空，但 ModuleOp 是根，不需要插进别的 block
```

调用的接口是 `OpBuilder::create<ModuleOp>(loc)`（`Builders.h` 第 508–517 行）。展开它的内部，是 MLIR 构建 op 的标准三段式：

```cpp
template <typename OpTy, typename... Args>
OpTy create(Location location, Args&&... args) {
  OperationState state(location, getCheckRegisteredInfo<OpTy>(ctx)); // ① 创建 OperationState
  OpTy::build(*this, state, std::forward<Args>(args)...);            // ② ModuleOp::build 向 state 写入内容
  auto *op = create(state);    // = Operation::create(state)，然后 insert    ③ 分配并挂接
  return cast<OpTy>(op);
}
```

`ModuleOp::build`（`mlir/lib/IR/BuiltinDialect.cpp` 第 133–140 行）写入的内容是：

```cpp
void ModuleOp::build(OpBuilder &builder, OperationState &state,
                     std::optional<StringRef> name) {
  state.addRegion()->emplaceBlock();   // 给 module 配 1 个 Region，并往里放 1 个 Block
  if (name)
    state.addAttribute("sym_name", builder.getStringAttr(*name));  // 可选属性
}
```

`Operation::create`（`mlir/lib/IR/Operation.cpp` 第 82–153 行）读取这份内容时，与本例有关的是下面两处：

```cpp
for (unsigned i = 0; i != numRegions; ++i)
  new (&op->getRegion(i)) Region(op);     // 挂接①：placement-new Region，并把 Region.container 指向 op
...
op->setAttrs(attributes);                  // 挂接②：把属性字典挂到 op 上
```

本例调用 `create<ModuleOp>(loc)` 时没有传 name，所以没有属性。

Step 1 的挂接清单：

| 挂接 | 谁挂到谁身上 | 持有形式 | 代码位置 |
|---|---|---|---|
| Region → Op ① | `module` 的 1 个 Region，`.container = module` | op 尾部的 `Region[]` 数组加每个 Region 一个 `container` 回指指针 | `Operation.cpp` 第 135–136 行（`new Region(op)`） |
| Block → Region ④ | Region 里放了一个 Block | Region 的侵入式双向链表 | `BuiltinDialect.cpp` 第 135 行（`addRegion()->emplaceBlock()`） |

挂接①的持有方式是这样的。`Operation` 使用 LLVM 的尾分配（trailing objects），在自己这块堆内存的尾部预留一个 `Region[]` 定长数组（`mlir/include/mlir/IR/Operation.h` 第 86 行的 `TrailingObjects<..., Region, ...>`）。`Operation::create` 对每个 region 做 placement-new，构造时传入 `op` 指针，Region 的成员 `Operation *container` 由此回指属主 op（`mlir/include/mlir/IR/Region.h` 第 334 行）。持有形式是 op 尾部的 `Region[]` 数组加每个 Region 一个 `container` 回指指针，属主是 op。

挂接④的持有方式是这样的。Region 持有一个 `llvm::iplist<Block>`，即侵入式双向链表（`Region.h` 第 44 行）；Block 继承 `ilist_node_with_parent<Block, Region>`，自己就是链表节点，不需要另外分配节点。`emplaceBlock()` 把一个 `new Block()` 接进这条链表。持有形式是侵入式双向链表，没有额外的节点分配，插入和删除都是 O(1)，属主是 region。

这一步结束时：

```text
+ ModuleOp                          ← 根；插入点为空，insert 被跳过，它是游离的根
  └─ + region#0
      └─ + Block (空)               ← emplaceBlock 建的 module body 块
          ↑ Region.container 指回 ModuleOp

builder.block == nullptr（仍未设置）
```

### Step 2：把插入点移进 module 的 body

```cpp
builder.setInsertionPointToStart(module.getBody());   // module.getBody() = 那个 Block
```

调用的接口是 `setInsertionPointToStart`（`Builders.h` 第 434 行），它把 builder 的 `block` 设成 module 的 body 块，把 `insertPoint` 设成块首。这一步的动作是先定位、再 create：之后所有 `create` 出来的 op 都会出现在这个 block 里。

这一步结束时，树的结构不变，只移动了 builder 的指针：

```text
ModuleOp
  └─ region#0
      └─ Block (空)
          ↑ ↑ ↑
          + builder.block 现在指向这里，insertPoint = begin()
          （下一次 create 的 op 会落到这个 block 里）

builder.block → module body block 的 begin()
```

### Step 3：建 FuncOp（带 region 和属性）

```cpp
auto fnType = builder.getFunctionType({i32}, {i32});   // (i32) -> i32，也是一个被唯一化的 Type
mlir::func::FuncOp func =
    builder.create<mlir::func::FuncOp>(loc, "add_one", fnType);
```

`FuncOp::build`（`mlir/lib/Dialect/Func/IR/FuncOps.cpp` 第 180–195 行）写入的内容是：

```cpp
void FuncOp::build(OpBuilder &builder, OperationState &state, StringRef name,
                   FunctionType type, ...) {
  state.addAttribute("sym_name", builder.getStringAttr(name));   // 函数名属性
  state.addAttribute("function_type", TypeAttr::get(type));      // 函数类型属性
  state.addRegion();   // 配 1 个空 Region（注意：此时还没有 block）
  ...
}
```

`func::FuncOp::build` 只执行 `addRegion()`，也就是建一个空 region，并不创建入口块，也不创建 `%arg0`。入口块和块参数需要单独一步显式创建，有两种做法。一种是调用 `FunctionOpInterface` 的 `func.addEntryBlock()`，这是便利方法，内部就是 `new Block` 加 `addArguments`。另一种是直接用通用的 `OpBuilder::createBlock(&func.getBody(), {i32}, {loc})`。本章选后一种，因为它把"建 Block"和"建 BlockArgument"两个挂接动作完整地展示出来。

作为对照，Toy 方言的 `toy::FuncOp::build`（`mlir/examples/toy/Ch2/mlir/Dialect.cpp` 第 206 行）直接调用 `buildWithEntryBlock(..., type.getInputs())`，在 build 里一次建好入口块和参数。这是 Toy 方言自愿添加的便利，标准的 `func::FuncOp` 没有这样做。这也是后面 Toy 的 `mlirGen` 能直接用 `function.front()` 拿到带参数的入口块的原因。

`Operation::create` 完成分配后，由 `OpBuilder::insert` 把 func 挂进 module 的 body（`mlir/lib/IR/Builders.cpp` 第 432–439 行）：

```cpp
Operation *OpBuilder::insert(Operation *op) {
  if (block)
    block->getOperations().insert(insertPoint, op);   // 挂接③：把 op 插进当前 block 的 iplist
  return op;
}
```

而 `OpBuilder::create(OperationState&)` 就是 `insert(Operation::create(state))`（`Builders.cpp` 第 468–470 行），先分配，再挂接。

Step 3 的挂接清单：

| 挂接 | 谁挂到谁身上 | 持有形式 | 代码位置 |
|---|---|---|---|
| Attribute → Op ② | `sym_name`、`function_type` | op 的 `attrs` 字段，一个指针，指向 context 池里的字典 | `FuncOps.cpp` 第 183–185 行 |
| Region → Op ① | func 的函数体 Region，`.container = func` | op 尾部 `Region[]` 数组加 `container` 回指指针 | `FuncOps.cpp` 第 187 行、`Operation.cpp` 第 135–136 行 |
| Op → Block ③ | func 插进 module 的 body 块 | 侵入式双向链表 | `Builders.cpp` 第 434 行 |

挂接②的持有方式回答了"属性用什么形式挂到 op 上"。`Operation` 有一个成员字段 `DictionaryAttr attrs`（`mlir/include/mlir/IR/Operation.h` 第 1066 行），它就是一个指针。`DictionaryAttr` 本身是 context 里被唯一化的字典对象的指针包装，指向 `attributeUniquer` 池里的 immortal storage，也就是不单独释放、随 context 一起回收的存储（见 [06-MLIRContext](06-MLIRContext.md)）。所以 op 不保存属性的副本，只保存一个指向 context 拥有的字典的指针：所有属性（`sym_name`、`function_type`、`value` 等）先被打包成一个 `DictionaryAttr`，再让 op 拿到它的指针。持有形式是 op 上的一个 `DictionaryAttr` 指针，属主是 context（`StorageUniquer`），不是 op。

挂接③的持有方式是这样的。Block 持有 `llvm::iplist<Operation>`，即侵入式双向链表（`Block.h` 中的 `OpListType operations`）；Operation 继承 `ilist_node_with_parent<Operation, Block>`，自己就是链表节点。`OpBuilder::insert` 调用 `block->getOperations().insert(insertPoint, op)` 把 op 节点接进链表（`Builders.cpp` 第 434 行）。持有形式是侵入式双向链表，插入和删除都是 O(1)，属主是 block。Step 2 移动插入点的意义就在这里：`insertPoint` 决定 op 接到链表的哪个位置。

这一步结束时：

```text
ModuleOp
  └─ region#0
      └─ Block (module body)                ← builder.block 仍在这里
          └─ + FuncOp @add_one              ← 新增；insert 把它接进 module body 的 iplist
              ├─ attrs: { sym_name="add_one", function_type=(i32)->i32 }   ← 挂接②（指针指向 context）
              └─ region#0                   ← 空的，FuncOp::build 只 addRegion()，没建 block
```

### Step 4：建入口块和块参数 %arg0

Step 3 结束时 func 的 region 还是空的。现在显式创建入口块，并给它配一个 `i32` 类型的块参数。这一步同时完成"Block → Region ④"和"BlockArgument → Block ⑤"两个挂接：

```cpp
// 在 func 的 region 里建一个入口块，带一个 i32 类型、loc 位置的参数
mlir::Block *entry = builder.createBlock(&func.getBody(), {i32}, {loc});
mlir::Value arg0 = entry->getArgument(0);   // %arg0 = 入口块的第 0 个 BlockArgument
```

`createBlock`（`Builders.cpp` 第 441–456 行）一次做四件事：

```cpp
Block *b = new Block();
b->addArguments(argTypes, locs);          // 建块参数，即挂接⑤（BlockArgument → Block）
parent->getBlocks().insert(insertPt, b);  // 块进入 region，即挂接④（Block → Region，iplist）
setInsertionPointToEnd(b);                // 把插入点移进新块
return b;
```

每个块参数由 `Block::addArgument`（`mlir/lib/IR/Block.cpp` 第 152 行）创建：

```cpp
BlockArgument Block::addArgument(Type type, Location loc) {
  BlockArgument arg = BlockArgument::create(type, this, arguments.size(), loc);  // this = entry 块
  arguments.push_back(arg);     // 挂接⑤：BlockArgument 进入 block 的 arguments 向量
  return arg;
}
```

挂接⑤的持有方式是这样的。Block 持有 `std::vector<BlockArgument>`（`Block.h` 中的 `arguments`）。每个 BlockArgument 内部的 impl 显式保存了一个 `Block *owner` 字段（`mlir/include/mlir/IR/Value.h` 第 305 行的 `BlockArgumentImpl::owner`），用来回指属主 block。`addArgument` 创建一个 `BlockArgumentImpl(type, this, index, loc)` 并 push_back 进向量。持有形式是动态数组加每个参数一个 owner 回指指针，属主是 block。

BlockArgument 要保存 owner 指针，而下一步的 OpResult 不保存，原因在于两者所在的存储不同：块参数保存在一个独立的 vector 里，没法靠地址运算定位属主；OpResult 按逆序紧挨在 op 主体之前，可以靠地址运算倒推，见 Step 5 的挂接⑥。

Step 4 的挂接清单：

| 挂接 | 谁挂到谁身上 | 持有形式 | 代码位置 |
|---|---|---|---|
| Block → Region ④ | entry 块插进 `func.region#0` 的 iplist | 侵入式双向链表 | `Builders.cpp` 第 450 行 |
| BlockArgument → Block ⑤ | `%arg0` 这个 Value，owner = entry 块 | `std::vector<BlockArgument>` 加 owner 回指指针 | `Block.cpp` 第 152–155 行 |

`%arg0` 是一个 Value（具体是 `BlockArgument` 子类），但它不是任何 op 的产物，由 Block 拥有。这是 Value 的两种来源之一，另一种是下一步的 OpResult。它现在可以被任何 op 当作操作数使用。

这一步结束时：

```text
ModuleOp
  └─ region#0
      └─ Block (module body)
          └─ FuncOp @add_one
              ├─ attrs: { sym_name, function_type }
              └─ region#0
                  └─ + Block (entry)            ← 新增（createBlock 建的）
                      └─ + arg#0: %arg0 (i32)   ← 新增 BlockArgument
builder.block → entry 块（createBlock 自动把插入点设到 entry 末尾）
```

### Step 5：建 arith.constant（属性挂接与 OpResult 挂接）

```cpp
mlir::Attribute oneAttr = builder.getIntegerAttr(i32, 1);   // 1 : i32，一个 IntegerAttr
mlir::Value c1 = builder.create<mlir::arith::ConstantOp>(loc, oneAttr);
```

`ConstantOp::build`（由 ODS 生成）把 `oneAttr` 作为名为 `value` 的属性放进 `OperationState`，并声明结果类型 `i32`。`Operation::create` 读取时完成三个挂接。

- 挂接②（Attribute → Op）：`op->setAttrs(attributes)`（`Operation.cpp` 第 150 行），把 `{value = 1 : i32}` 这个字典挂到 op 上。
- 挂接⑥（OpResult → Op）：placement-new 一个 `InlineOpResult`（`Operation.cpp` 第 127–132 行），这就是 `%c1` 这个 Value，它的 defining op 是这个 constant。
- 挂接③（Op → Block）：constant 被 insert 进 entry 块。

挂接⑥的持有方式与其余几种不同：OpResult 不保存 owner 指针。结果按逆序保存在 op 的前缀区（`InlineOpResult[0..4]` 加上位于尾部的 `OutOfLineOpResult[]`），内存布局是 `| OutOfLine results | Inline results | Operation |`（`Value.h` 第 368–432 行）。`OpResult::getOwner()` 用反向的地址运算，根据 result number 倒推出 op 的起始地址（`Value.cpp` 中的 `OpResultImpl::getOwner`）。持有形式是 op 前缀区的定长结果数组，没有 owner 字段，靠地址运算定位属主，属主是 op。

与挂接⑤对比：BlockArgument 保存在独立的 vector 里，没法靠地址运算定位，所以必须保存 owner 字段；OpResult 则可以省掉这个字段。每个结果省下一个指针，结果数量很大时节省的内存相当可观。

这一步结束时：

```text
ModuleOp
  └─ region#0 └─ Block (module body)
      └─ FuncOp @add_one
          └─ region#0 └─ Block (entry)
              ├─ arg#0: %arg0 (i32)
              └─ + ConstantOp                 ← 新增，insert 进 entry
                  ├─ attrs: { value = 1 : i32 }   ← 挂接②（指针指向 context）
                  └─ result#0: %c1 (OpResult)     ← 挂接⑥（前缀区，靠地址运算定位 owner）
data-flow 边：无（constant 没有 operand）
```

constant 没有 operand，所以这一步不产生任何 use-def 边。常量值通过属性传递，不经过 SSA 边，operand 与 attribute 的这种分工见 [07-Operation](07-Operation.md)。

### Step 6：建 arith.addi（数据流挂接）

```cpp
mlir::Value sum = builder.create<mlir::arith::AddIOp>(loc, arg0, c1);
//    操作数是 arg0（%arg0）和 c1（%c1），两个已经存在的 Value
```

前几步的挂接（①到⑥）建立的都是结构树，表示谁包含谁。⑥ OpResult → Op 也算结构挂接，因为结果位于 op 自己的前缀区，属于 op 自身的结构，不是跨 op 的数据流边；跨 op 的数据流边只有 ⑦。这一步不同，它建立的是数据流图：`%sum` 依赖 `%arg0` 和 `%c1`。这是 use-def 机制产生的地方。

use-def 是一个逻辑概念，即"谁定义了这个值、谁使用了它"，它背后有一套数据结构支撑。下面先认识这套结构里的对象，再把 use-def 概念逐条对应到数据结构，最后看挂接的动态过程。

#### use-def 机制中的五个对象

按 def 和 use 两半分组：def 一侧是 Value 及其两种来源 OpResult 和 BlockArgument；use 一侧是作为消费者的 Operation 和作为边对象的 OpOperand。

**Value** 是被定义、被使用的那个值，是数据流的主角。抽象地说，它是一个 SSA 值，只定义一次、可被多处使用；本例的 `%arg0`、`%c1`、`%sum` 都是 Value。`Value.h` 第 87–92 行对它的描述是 "a computable value that has a type and a set of users"。Value 只有两种来源：OpResult，即 op 算出的结果，例如 `%c1` 来自 constant、`%sum` 来自 addi；BlockArgument，即块的入口参数，例如 `%arg0` 来自 entry 块。数据结构上，`Value` 类很轻，只是一个指针句柄，全类只有一个成员 `detail::ValueImpl *impl`（`Value.h` 第 96、253 行），所有方法都转给 `impl`。真正保存数据的是 `ValueImpl`，它有 `OpResultImpl` 和 `BlockArgumentImpl` 两个子类；`ValueImpl` 自己的字段是 `typeAndKind`（把 type 和 kind 打包在一起），并经基类 `IRObjectWithUseList` 继承一个 use-list 头 `firstUse`。

**Operation** 既是生产者又是消费者。它产出结果（OpResult），使用操作数（operand Value）。addi 产出 `%sum`，消费 `%arg0` 和 `%c1`。与 use-def 相关的存储有两块：前缀区的 `OpResult[]`，保存它产出的结果，addi 的 `%sum` 在这里；尾部区的一个 `OperandStorage`（trailing object），内部持有 `OpOperand[]` 数组，保存它使用的操作数对应的边记录，addi 有 2 个。

**OpOperand** 是一条"使用"的记录，是数据流边的载体。它代表"op U 的第 i 个操作数槽引用了 Value V"这条关系。它不是节点，也不是 op，是一条边。这里要区分两个词：`operand`（小写，指值）是被使用的 Value，例如 `%arg0`；`OpOperand`（类和对象）是记录这条使用关系的边，例如"addi 的槽 #0 使用了 `%arg0`"。一句话，operand 是箭头指向的目标值，OpOperand 是箭头本身。数据结构上，`OpOperand` 继承自 `IROperand<OpOperand, Value>`（`Value.h` 第 267 行，是 public 继承，不是别名），有四个字段：`owner`（`Operation*`，使用方）、`value`（`Value`，被引用的值）、`nextUse` 和 `back`。后两个字段把它串进一条链表，这条链表挂在被引用的那个 Value 身上，称为该 Value 的 use-list。它还隐含一个 operand number，即自己在 owner 尾部数组里的下标（`getOperandNumber()`），由地址偏移算出，不是独立的字段。"OpOperand 被 op 拥有"指的是它的内存和生命周期归 owner op 管（位于 op 尾部，op 销毁时它也销毁），不是说它是 op 的一种。

**OpResult** 是定义的载体之一，对应 op 产出的那一半。它是 Value 的一种，表示"由某个 op 产出"，作为 `OpResultImpl` 保存在产出它的 op 的前缀区 `OpResult[]` 里，靠地址运算反查属主 op（`getDefiningOp()`），没有独立的 owner 字段。

**BlockArgument** 是定义的载体之二，对应块参数那一半。它是 Value 的另一种，表示"块的入口参数"，作为 `BlockArgumentImpl` 保存在 block 的 `std::vector<BlockArgument>` 里，带有显式的 `Block *owner` 字段用于反查属主块。

两个基类把这些对象连接起来。`IRObjectWithUseList<OpOperand>` 是 `ValueImpl` 的基类，内嵌 `firstUse` 头（`mlir/include/mlir/IR/UseDefLists.h` 第 290 行），每个 Value 都经由 `ValueImpl` 有这样一个头。`IROperandBase` 是 OpOperand 的基类，提供 `owner`、`nextUse`、`back` 三个字段和 `insertInto`、`removeFromCurrent` 两个动作。

MLIR 把 `IROperand` 和 `IRObjectWithUseList` 这套模板也用在控制流上。terminator op 引用后继 Block 时用的是 `BlockOperand`（`IROperand<BlockOperand, Block*>`），它链进 Block 自己的 use-list，Block 因此能 O(1) 反查"谁跳到我"，也就是前驱。数据流边是 OpOperand，控制流边是 BlockOperand，两者是同一套机制。本例的 addi 和 return 没有后继，不涉及 BlockOperand。

#### 逻辑概念与数据结构的对应

use-def 这个逻辑概念，对任何一个 Value `V` 只有两种关系。一是 def，`V` 被恰好一个生产者 `D` 定义，`D` 是某个 op 或某个 block。二是 uses，`V` 可能被零个或多个消费者 `U1, U2, …` 使用。这两句话逐条翻译成数据结构如下：

| 逻辑概念 | 数据结构怎样表示 | 查询 API |
|---|---|---|
| `V` 由 `D` 定义（1 个 def） | OpResult：V 作为 `OpResultImpl` 保存在 D 的前缀区 `OpResult[]`，用地址运算反查 D；BlockArgument：V 在 block 的 vector 里，带 `owner` 字段 | `V.getDefiningOp()` |
| `V` 被 `U` 使用（1 条 use） | 一个 `OpOperand{owner=U, value=V}`：物理上在 U 的尾部 `OpOperand[]`，逻辑上链在 V 的 `firstUse` 链里 | |
| `V` 的全部 uses（use 集合） | V 的 `firstUse → nextUse → …` 单向链，每个节点是一个 OpOperand | `getUses()` 返回 OpOperand（边，含槽位）；`getUsers()` 返回 Operation（消费 op） |
| `D` 产出的全部结果 | D 的前缀区 `OpResult[]`（result #0 到 #n） | `D.getResults()` |
| `U` 消费的全部操作数 | U 的尾部 `OpOperand[]`（operand #0 到 #m） | `U.getOperands()` |

其中第二条说明了 use-def 能双向查询的原因：一条"use"关系对应一个 `OpOperand` 对象，这个对象同时承担两种角色。

```text
              一个 OpOperand{owner=U, value=V}  =  "U 使用了 V" 这条逻辑边
        ┌───────────────────────────────┴───────────────────────────────┐
   从 U（消费者）一侧看                                  从 V（被使用的值）一侧看
   物理上位于 U 的尾部 OpOperand[]                        逻辑上链在 V 的 firstUse 链
   U 能说"我的 operand#i 是 V"（U.getOperand(i)）         V 能说"我有 U 这个 user"（V.getUsers()）
```

同一根箭头（OpOperand），从消费者那一头看是 operand，从被使用的值那一头看是 user。结构挂接（谁包含谁）做不到这种双向查询，所以 use-def 需要单独一套机制。

def 和 uses 的表示方式不对称，原因在于结构差异。use 一侧有 `OpOperand` 这个专门的边对象来承载关系，所以多个 use 各占一个节点、串成链。def 一侧没有独立的边对象，定义关系直接由 Value 自身承担（`OpResultImpl` 和 `BlockArgumentImpl` 就是 Value 本体），所以一个 def 不需要链，反查属主即可。表面上的基数不对称（一个值有多个 use，需要链表 `firstUse → nextUse`；只有一个 def）是这种结构差异的结果，不是原因。

建完 addi 后，本例三个 Value 的 def 和 uses 是：

```text
%arg0 :  def = entry 块（block arg）   uses = { addi }     firstUse → [OpOperand{owner=addi, value=%arg0}] → ∅
%c1  :  def = constant（op result）    uses = { addi }     firstUse → [OpOperand{owner=addi, value=%c1 }] → ∅
%sum :  def = addi（op result）         uses = { }（暂无）     firstUse → ∅   ← 位于 addi 前缀区，getDefiningOp()=addi
```

图中每个 `[OpOperand{…}]` 节点是一个 OpOperand，它的 `value` 字段恒等于左边那一列的 Value，`owner` 字段才是 use 的去向（addi）。

所以 use-def 不是一张额外的图，它由位于 Value 和 op 身上的指针组成：Value 有一条 use 链（`firstUse`），op 有 operand 数组（尾部）和 result 数组（前缀），中间用 `OpOperand` 这条边把它们连起来。

#### 一条 use-def 边怎样建立、查询和摘除

`builder.create<AddIOp>(loc, arg0, c1)` 这一个调用建立两条 use 边。use-list 的实现细节见 [09-def-use-chain与use-list](09-def-use-chain与use-list.md)，下面是建立一条边的过程。

**（1）建 OpOperand。** `Operation::create` 读取 `state.operands`，对每个 operand 执行（`mlir/lib/IR/OperationSupport.cpp` 第 239–246 行）：

```cpp
new (&operandStorage[i]) OpOperand(owner, values[i]);   // addi 的槽 #0 对应 %arg0，槽 #1 对应 %c1
```

**（2）构造即入链。** OpOperand 的构造函数（继承自 `IROperand`）初始化完 `owner` 和 `value` 之后，当场把自己插进那个 value 的 use-list（`UseDefLists.h` 第 130–133 行）：

```cpp
IROperand(Operation *owner, IRValueT value)
    : detail::IROperandBase(owner), value(value) {
  insertIntoCurrent();      // use-def 边在这一行产生
}
// insertIntoCurrent() → insertInto( OpOperand::getUseList(value) )
//   getUseList(value) = value.getImpl()   （取 value 的链头容器，Value.h 第 270 行）
```

**（3）insertInto 的头插法，共四步**（`UseDefLists.h` 第 96–103 行）：

```cpp
void insertInto(UseListT *useList) {
  back = &useList->firstUse;       // ① 我的 back 指向 value 的 firstUse 字段
  nextUse = useList->firstUse;     // ② 我接手原来的头节点
  if (nextUse)
    nextUse->back = &nextUse;      // ③ 原来头节点的 back 改为指向我的 nextUse 字段
  useList->firstUse = this;        // ④ value 的头现在是我
}
```

`back` 是指针的指针，因为它保存的不是前驱节点，而是"指向我的那个指针变量"的地址：在链首时是 `&value->firstUse`，在链中时是 `&前驱->nextUse`。这样摘除自己时一句 `*back = nextUse`（见下）对链首和链中的节点都成立，不需要分情况判断。

**（4）查询。** use 串成 `firstUse → nextUse → …` 单向链，查询就是沿链遍历，开销很低。上面映射表里的各个 API 实际就是这样执行的：

```cpp
%arg0.use_empty();   // = (firstUse == nullptr)               → false（addi 在使用）
%arg0.hasOneUse();   // = firstUse && firstUse->nextUse==null  → true
for (Operation *user : %arg0.getUsers())   // 沿 nextUse 遍历 → { addi }
%sum .getDefiningOp();                       // addi（OpResult 用地址运算，BlockArgument 读 owner 字段）
```

**（5）摘除和替换。** 摘掉一条边用 `removeFromCurrent()`（`UseDefLists.h` 第 86–93 行）：`if(!back) return; *back = nextUse; if(nextUse) nextUse->back = back;`。利用 `back` 这个双指针，一次赋值就把自己摘掉。把一个值的全部使用换成另一个值用 RAUW，即 `replaceAllUsesWith(newValue)`（`UseDefLists.h` 第 210–216 行），它的实现就是 `while(!use_empty()) use_begin()->set(newValue)`，每个 `set` 内部依次执行 `removeFromCurrent()`、`value = newValue`、`insertIntoCurrent()`。开销与 use 的数量成正比，不需要额外空间。

删除一个有结果的 op 之前必须先对它的结果做 RAUW，原因如下。op 的 operand 边（它引用上游 value 的边）由析构函数 `~OperandStorage` 自动从上游的 use-list 里摘掉；但 op 的 result 值可能正被下游 op 当作 operand 引用，下游的 OpOperand 链在它的 `firstUse` 上。直接释放内存会让下游指向已释放的内存，所以必须先执行 `result.replaceAllUsesWith(别的值)`，或者保证它已经 `use_empty()`，然后才能 erase。debug 构建里 `~Operation` 的 `assert(use_empty())` 会检查这一点。

结构挂接只决定 IR 的拓扑形状，数据流挂接才决定语义依赖。DCE、GVN、CSE 这些优化都建立在 use-def 图上，而这张图就是由上面这些位于 Value 和 op 身上的指针组成的。RAUW 和 erase 的完整过程见 [15-replaceOp-RAUW与erase](15-replaceOp-RAUW与erase.md)。

挂接⑦的持有形式是：op 尾部的 `OperandStorage`（内部持有 `OpOperand[]`，物理属主是 op），加上挂进 Value 的 `firstUse` 单向链表（`nextUse`）并配有 `back` 双指针（逻辑边，支持 O(1) 摘除）。一条边对应一个 OpOperand，这个对象同时是 op 的 operand 和 value 的 user。

Step 6 的挂接清单：

| 挂接 | 谁挂到谁身上 | 代码位置 |
|---|---|---|
| Operand → Value（数据流边）⑦，共 2 条 | 两个 `OpOperand` 分别挂进 `%arg0`、`%c1` 的 use-list | `OperationSupport.cpp` 第 239–247 行 |
| OpResult → Op ⑥ | `%sum` 是 addi 的结果 | `Operation.cpp` 第 127–132 行 |
| Op → Block ③ | addi 插进 entry 块 | `Builders.cpp` 第 434 行 |

这一步结束时：

```text
ModuleOp
  └─ region#0 └─ Block (module body)
      └─ FuncOp @add_one
          └─ region#0 └─ Block (entry)
              ├─ arg#0: %arg0 (i32)
              ├─ ConstantOp → %c1
              └─ + AddIOp                         ← 新增
                  ├─ operands: lhs=%arg0, rhs=%c1 ← 挂接⑦ 共 2 条（建立 use-def 边）
                  └─ result#0: %sum (OpResult)    ← 挂接⑥

data-flow 图（新增 2 条边）：
  %arg0 ──(lhs)──┐
                 ├─→ AddIOp → %sum
  %c1  ──(rhs)──┘
```

从容器一侧看，建完 addi 之后各数据结构的内容是这样的，上面的抽象对应在内存里就是这个样子：

```text
--- addi 这个 Operation 的内存（一次 malloc：前缀结果 + 主体 + 尾部操作数）---
addi (Operation)
  ├─ name = "arith.addi"     block = &entry     location = loc
  ├─ 前缀区  OpResult[]   = [ %sum ]                          ← result#0（InlineOpResult, type=i32）
  └─ 尾部区  OperandStorage → OpOperand[] =
        [0] { owner=&addi, value=%arg0, nextUse=nullptr, back=&(%arg0.firstUse) }
        [1] { owner=&addi, value=%c1,  nextUse=nullptr, back=&(%c1 .firstUse) }

--- 每个 Value 的 use-list（firstUse 单向链）---
%arg0  (BlockArgument：type=i32, owner=entry 块, 保存在 entry.arguments 向量里)
  firstUse ──► addi.OpOperand[0] ──► nullptr
                 ↑ 与上面 addi 数组里的 [0] 是同一个对象；它的 back 指回 %arg0.firstUse 这个字段

%c1   (OpResult of constant：type=i32, 位于 constant 前缀区)
  firstUse ──► addi.OpOperand[1] ──► nullptr
                 ↑ 与 addi 数组里的 [1] 是同一个对象

%sum  (OpResult of addi：type=i32, 位于 addi 前缀区)
  firstUse ──► nullptr                ← 还没有 user（Step 7 的 return 才会把它挂进来）
```

这里要看的是同一个对象被两个容器引用。`addi.OpOperand[0]` 这一个对象，既是 addi 尾部数组的一项，让 addi 能说"我的 operand#0 是 `%arg0`"；又是 `%arg0` 的 `firstUse` 链头，让 `%arg0` 能说"我有 addi 这个 user"。两条查询走的是同一个 OpOperand：

- `addi->getOperand(0)` 顺着 `addi.OpOperand[0].value` 得到 `%arg0`。
- `%arg0.getUsers()` 顺着 `%arg0.firstUse`，经 `addi.OpOperand[0].owner` 得到 `addi`。

use-def 边能双向 O(1) 查询的物理基础就在这里：没有保存两份，而是同一根箭头从两头都能访问。

### Step 7：建 func.return（终结指令）

```cpp
builder.create<mlir::func::ReturnOp>(loc, sum);   // sum 作为 return 的操作数
```

和 Step 6 相同：`%sum` 被 `OpOperand` 挂进它自己的 use-list，return 成了 `%sum` 的 user。return 同时带有 `IsTerminator` trait，必须是块的最后一个 op。

到这里整棵树建完，共产生 3 条 use-def 边，entry 块以 terminator 结尾，是 well-formed 的：

```text
ModuleOp                                    ← 根
  └─ region#0
      └─ Block (module body)
          └─ FuncOp @add_one
              ├─ attrs: { sym_name, function_type }
              └─ region#0
                  └─ Block (entry)
                      ├─ arg#0: %arg0 (i32)        ← BlockArgument
                      ├─ ConstantOp → %c1          (value 属性带值)
                      ├─ AddIOp    → %sum          (operands: %arg0, %c1)
                      └─ + ReturnOp                ← 新增（terminator）
                          └─ operands: %sum        ← 挂接⑦（第 3 条 use-def 边）

完整的 data-flow 图（共 3 条 use-def 边）：
  %arg0 ──(lhs)──┐
                 ├─→ AddIOp ──→ %sum ──→ ReturnOp
  %c1  ──(rhs)──┘     │ addi 建出 2 条 │  return 建出 1 条
   ↑ constant 用属性带值，不贡献 use-def 边
```

把它打印出来，就是本章开头那段 `.mlir`。entry 块现在以 `return` 这个 terminator 收尾，整棵树可以被 `verify` 检查，也可以被后续 pass 遍历。

## 七类挂接总表

构建一棵 IR 就是反复执行下面这张表里的动作。

| 编号 | 挂接动作 | 被挂者 | 挂到谁身上 | 持有形式 | 触发它的接口 | 源码位置 |
|---|---|---|---|---|---|---|
| ① | Region → Op | `Region` | `Operation` | 数组（op 尾部 `Region[]`）加每个 Region 一个 `container` 回指指针 | `Operation::create` 内的 `new Region(op)` | `mlir/lib/IR/Operation.cpp` 第 135–136 行 |
| ② | Attribute → Op | `DictionaryAttr` | `Operation` | 一个指针（op 的 `attrs` 字段，指向 context 池里的字典对象） | `op->setAttrs(...)` | `Operation.cpp` 第 150 行 |
| ③ | Op → Block | `Operation` | `Block` | 侵入式双向链表 `iplist<Operation>` | `OpBuilder::insert` | `mlir/lib/IR/Builders.cpp` 第 434 行 |
| ④ | Block → Region | `Block` | `Region` | 侵入式双向链表 `iplist<Block>` | `createBlock`、`emplaceBlock` | `Builders.cpp` 第 450 行 |
| ⑤ | BlockArgument → Block | `BlockArgument`（Value） | `Block` | 动态数组 `std::vector<BlockArgument>` 加每个参数一个 owner 回指指针 | `Block::addArgument` | `mlir/lib/IR/Block.cpp` 第 152–155 行 |
| ⑥ | OpResult → Op | `OpResult`（Value） | `Operation` | 数组（op 前缀区 `InlineOpResult[0..4]` 加尾部 `OutOfLineOpResult[]`），没有 owner 字段，靠地址运算定位 | `Operation::create` 中的 placement-new | `Operation.cpp` 第 127–132 行 |
| ⑦ | Operand → Value（数据流边） | `OpOperand` | `Value` 的 use-list | op 尾部 `OperandStorage`（内部持有 `OpOperand[]`，物理属主是 op）加挂进 Value 的 `firstUse` 单向链表（`nextUse`）并配有 `back` 双指针（逻辑边，支持 O(1) 摘除） | `OperandStorage` 的构造函数调用 `insertInto` | `mlir/lib/IR/OperationSupport.cpp` 第 239 行 |

按持有形式归类：① 和 ⑥ 是数组，① 在 op 尾部，⑥ 在 op 前部；② 是单个指针，指向 context 池；③ 和 ④ 是侵入式双向链表（iplist）；⑤ 是 vector 加回指指针。⑦ 的逻辑一侧是单向链表（`nextUse`）配 `back` 双指针，不是 iplist 那种真正的双向链表，但由于 `back` 保存的是"指向我的指针变量的地址"，摘除时一句 `*back = nextUse` 即可，效果等同于双向链表。⑥ 与其余几种不同，它不保存 owner，靠地址运算倒推。

这张表有两条主线。①②③④⑤⑥ 都是结构挂接，建立的是结构树；除了 ⑤ 和 ⑥，都由 iplist 或 placement-new 在 `Operation::create` 和 `OpBuilder::insert` 里自动完成。⑦ 是数据流挂接，建立的是数据流图，由 `OpOperand` 构造时的 `insertInto` 自动完成。

`OpBuilder::create<>` 这一个调用在内部就完成了 ① 到 ⑦ 中的好几项，具体是这个 op 有没有 region、operands 和 attrs 决定的。MLIR 的构建代码因此写起来很短：大量的挂接细节由 `Operation::create` 完成，调用方只需要说明要一个什么样的 op，剩下的由 `OperationState`、分配、自动挂接这条流水线处理。

## 从 AST 到 IR：Toy MLIRGen 的递归下降

前面的例子是手动一个一个地 create。真实的前端不是这样做的，它递归遍历 AST，每个 AST 节点生成 0 到 1 个 op。MLIR 官方 Toy 教程的 `mlir/examples/toy/Ch2/mlir/MLIRGen.cpp` 是这个模式的标准写法。

Dragon Book 第 2–4 章描述的前端流水线是词法分析、语法分析、语义分析、IR 构造。在 MLIR 里，这一段被简化了：MLIR 假设 AST 已经有了（由前端工具产生，Toy 里是它的 parser），`MLIRGen` 只负责"AST → IR"，也就是语义分析加 IR 构造。它用 `OpBuilder` 把 AST 翻译成 IR 树，每翻译一个节点就执行前面步骤中的一两个挂接。这是所有 MLIR 前端的通用结构。

### 整体结构：一个 OpBuilder 加一个符号表

```cpp
// MLIRGen.cpp 第 59-97 行（精简）
class MLIRGenImpl {
  mlir::OpBuilder builder;                                  // 带插入点
  llvm::ScopedHashTable<StringRef, mlir::Value> symbolTable; // AST 变量名到 SSA Value 的映射
public:
  mlir::ModuleOp mlirGen(ModuleAST &moduleAST) {
    theModule = mlir::ModuleOp::create(builder.getUnknownLoc());  // 建根，即 Step 1
    for (FunctionAST &f : moduleAST) mlirGen(f);                  // 递归处理每个函数
    if (failed(mlir::verify(theModule))) return nullptr;          // 建完后 verify
    return theModule;
  }
};
```

符号表（symbol table）是 AST 与 SSA 之间的桥梁。AST 里变量叫 `a`、`b`，SSA 里是 `%0`、`%1`。符号表把 AST 名字映射到它对应的那个 Value：声明变量时登记，引用变量时查表拿到 Value 当操作数。Dragon Book 第 2.7 节讲的符号表是从名字解析到声明，MLIR 的前端把符号表的 value 一端换成了 SSA Value，"名字到声明"的核心机制没有变。

### 每个 AST 节点对应一段构建代码

**AST 的函数节点生成 `FuncOp`，然后进入函数体**（`MLIRGen.cpp` 第 129–154 行）：

```cpp
mlir::toy::FuncOp mlirGen(FunctionAST &funcAST) {
  builder.setInsertionPointToEnd(theModule.getBody());     // Step 2：移动插入点到 module body
  mlir::toy::FuncOp function = mlirGen(*funcAST.getProto()); // Step 3：建 FuncOp
  mlir::Block &entryBlock = function.front();              // Step 4：取入口块
  // 把函数参数登记进符号表（AST 参数名到 BlockArgument Value）
  for (auto [arg, value] : llvm::zip(protoArgs, entryBlock.getArguments()))
    declare(arg->getName(), value);                        //    %arg0 对应 "arg0"
  builder.setInsertionPointToStart(&entryBlock);           // Step 4：移动插入点进函数体
  mlirGen(*funcAST.getBody());                             // Step 5 到 Step 7：递归生成函数体
}
```

**AST 的二元表达式生成加法 op（数据流挂接）**（`MLIRGen.cpp` 第 181–212 行）：

```cpp
mlir::Value mlirGen(BinaryExprAST &binop) {
  mlir::Value lhs = mlirGen(*binop.getLHS());   // 递归：先算左操作数，返回一个 Value
  mlir::Value rhs = mlirGen(*binop.getRHS());   // 递归：再算右操作数
  ...
  return builder.create<AddOp>(location, lhs, rhs);  // Step 6：lhs、rhs 当操作数，自动建立 use-def 边
}
```

这里的递归顺序是：必须先 create 出 `lhs` 和 `rhs`（它们各自返回一个 Value），再 create 加法 op 把它们当操作数。这样操作数一定先于使用者被定义，SSA 的支配性（dominance）在构建时就得到了保证。SSA 不变量在构建时怎样被隐式维护，见 [13-use-def链的形成](13-use-def链的形成.md)。

**AST 的字面量生成 `ConstantOp`（属性挂接）**（`MLIRGen.cpp` 第 261–284 行）：

```cpp
mlir::Value mlirGen(LiteralExprAST &lit) {
  ...
  auto dataAttribute = mlir::DenseElementsAttr::get(dataType, data);  // 把数据打包成属性
  return builder.create<ConstantOp>(loc(lit.loc()), type, dataAttribute); // Step 5：属性挂到 op
}
```

**AST 的变量引用查符号表，不建任何 op**（`MLIRGen.cpp` 第 217–224 行）：

```cpp
mlir::Value mlirGen(VariableExprAST &expr) {
  if (auto variable = symbolTable.lookup(expr.getName()))  // 查表，拿到已登记的 Value
    return variable;                                       // 直接复用，不建新 op
  ...
}
```

### 把各个节点串成一条流水线

把上面几段代码按 AST 的嵌套关系串起来，就是 `return arg0 + 1` 对应的生成过程。每个 AST 叶子或节点，要么查表复用一个已有的 Value，要么 `create` 一个 op 并自动完成总表里的若干挂接。

```text
ModuleAST
  └─ mlirGen(ModuleAST):  ModuleOp::create()                      → Step 1（建根）
     └─ FunctionAST
        └─ mlirGen(FunctionAST):  create<FuncOp> + 移动插入点 + 登记参数 → Step 2,3,4
           └─ ReturnExprAST
              └─ BinaryExprAST(+)
                 ├─ VariableExprAST(arg0)  → symbolTable.lookup  → %arg0（复用 Value）
                 └─ NumberExprAST(1)       → create<ConstantOp>  → %c1（Step 5，带属性）
                 → create<AddOp>(%arg0, %c1)                       → %sum（Step 6，use-def）
              → create<ReturnOp>(%sum)                             → Step 7
```

这条流水线里的每个动作都对应前面 Step 1 到 Step 7 中的某一步。AST 的嵌套结构变成 IR 的结构树，AST 表达式里子表达式的关系变成 IR 的 use-def 数据流图。前端不是手动一个一个地 create，而是递归遍历 AST，每个节点对应一段构建代码。这就是 Dragon Book 第 5 章的语法制导翻译在 MLIR 里的具体形式。

### 不经过 AST 的写法：NorthStar CH-5

前面的 C++ 是示意写法。NorthStar 教程（violetDelia/MLIR-Tutorial）CH-5 的 `5-define_operation/main.cpp` 中，`CH5()`（第 240 行起，到第 314 行）是可以编译的同类代码。它用 `north_star::ConstOp`、`BufferOp`、`SoftmaxOp` 做相同的事，是同样的模式去掉 AST 之后的版本：

```cpp
mlir::OpBuilder builder(&context);                                    // Step 0
auto module = builder.create<mlir::ModuleOp>(loc, "NorthStar");       // Step 1
builder.setInsertionPointToStart(module.getBody());                   // Step 2

auto const_1 = builder.create<mlir::north_star::ConstOp>(             // Step 5：ConstOp 带 DenseElementsAttr
    loc, tensor_type_1, mlir::DenseElementsAttr::get(...));           //       （属性挂接）
auto buffer_op = builder.create<mlir::north_star::BufferOp>(          // Step 6：BufferOp 以 const_1 等作操作数
    loc, mlir::ValueRange({const_1, const_3}));                       //       （use-def 挂接）
auto softmax_op = builder.create<mlir::north_star::SoftmaxOp>(        // Step 6 续：softmax 以 get_tensor 的结果为操作数
    loc, get_tensor_op_1, 1);
```

类型那几行 `NSTensorType::get(&context, ...)`（`main.cpp` 第 262–264 行）就是 Step 0 的准备，类型被 intern 到 context。整个 CH-5 没有用到 AST，但它逐行执行的挂接动作和 Toy 的 `MLIRGen` 相同，只是 AST 的角色由程序员代替了。

## 后续的遍历和 lowering 复用同一套构建接口

树建好之后，pass 用 `walk()` 沿结构树（region 到 block 到 op）做深度优先遍历，对每个 op 调一次回调；`walk` 不沿数据流走，要查"谁使用了 `%sum`"得用 `Value::getUsers()`。lowering 是在遍历中重写：`PatternRewriter` 继承自 `OpBuilder`，建新 op 走的还是本章这条 create 路径，然后对旧 op 的结果做 RAUW、再 erase 旧 op。构建和重写用的是同一套挂接动作，所以理解了 IR 怎样建出来，也就理解了它在 lowering 时怎样被改写。遍历和重写的过程见 [10-遍历IR](10-遍历IR.md)、[13-use-def链的形成](13-use-def链的形成.md) 和 [14-matchAndRewrite](14-matchAndRewrite.md)。

## 结构树与数据流图的全景

前面是逐步把 IR 建起来。这一节退后一步，看建好的 IR 由哪几套数据结构组成，它们各自维持什么关系。

### 两套独立的结构，交汇点是 Operation

MLIR 的 IR 不是单一的数据结构，而是两套几乎不相关的结构组合在一起。

| 结构 | 回答的关系 | 维持它的数据结构 | 对应的挂接 |
|---|---|---|---|
| 结构树 | 谁包含谁 | 侵入式链表（iplist）、回指指针、尾部和前缀分配的数组 | ①②③④⑤⑥ |
| 数据流图 | 谁的数据流向谁 | OpOperand 边对象、Value 的 use-list | ⑦ |

两套结构唯一的交汇点是 `Operation` 这个对象：它同时是结构树的一个节点（位于某个 Block 的 iplist 里）和数据流图的一个计算节点（消费 operand、产出 result）。除此之外两套结构各管各的，互不干扰。

```text
   ┌──────────── 结构树（谁包含谁）────────────┐
   │  Module ▸ Block ▸ Func ▸ Block ▸ {Op,Op,Op} │   靠 iplist 链表和回指指针逐层连接
   └─────────────────────────────────────────────┘
                       │
              交汇点 = Operation
            （既是树的节点，又是图的计算节点）
                       │
   ┌──────────── 数据流图（谁流向谁）────────────┐
   │   Value ◄── OpOperand ──► Operation          │   靠 OpOperand 边对象和 use-list 维持
   └─────────────────────────────────────────────┘
```

### 结构树全景：嵌套靠链表，向上找属主靠回指指针

把 `add_one` 这段 IR 的结构树连同每层用的数据结构标出来：

```text
ModuleOp
 └─ Region[] (op 尾部数组) ①                         ← Region→Op：数组 + container 回指
     └─ region#0  ─container─► 回指 ModuleOp
         └─ iplist<Block> ④                          ← Block→Region：侵入式双向链表
             └─ Block (module body)
                 └─ iplist<Operation> ③              ← Op→Block：侵入式双向链表
                     └─ FuncOp @add_one
                         ├─ OpResult[] (op 前缀区) ⑥        ← OpResult→Op：前缀数组，靠地址运算反查，无 owner 字段
                         ├─ attrs: DictionaryAttr 指针 ②    ← Attr→Op：单个指针，指向 context 池
                         └─ Region[] ①
                             └─ region#0 (函数体)
                                 └─ iplist<Block> ④
                                     └─ Block (entry)
                                         ├─ arguments: vector<BlockArgument> ⑤   ← BlockArgument→Block：动态数组 + owner 回指
                                         └─ iplist<Operation> ③
                                             ├─ ConstantOp  (前缀 OpResult[] ⑥ / attrs ②)
                                             ├─ AddIOp      (同上)
                                             └─ ReturnOp    (同上)
```

结构树的嵌套靠两条侵入式双向链表逐层连接：Block 里的 `iplist<Operation>` 和 Region 里的 `iplist<Block>`。节点就是 Operation 和 Block 自己，没有额外分配，插入和删除都是 O(1)。每个 Region、Block 和 op 各保存一个回指父节点的指针（`container`、`getParent`、`getBlock`），所以既能向下遍历，又能 O(1) 向上找到属主。op 自己的部件（结果、属性、子 Region）不进链表：它们保存在 op 的前缀或尾部数组里，或者只保存一个指针。六种结构挂接各自的持有形式，前面的七类挂接总表里有完整的一列。

### 数据流图全景：一条边，两个方向

数据流图只有一种核心对象，`OpOperand`，它是一条 SSA 边。同一条边从两头读，名字不同：

```text
                       一条 SSA 边 = 一个 OpOperand 对象
          ┌──────────────────────────┴──────────────────────────┐
   从【def 一侧】读（Value 的视角）                  从【use 一侧】读（op 的视角）
   它是 Value 的 use-list 里的一个节点              它的 value 字段指向 Value
   "Value 被这个 op 使用"                            "这个 op 的操作数是 Value"
        ↓ 这一头叫【def-use (DU)】                       ↓ 这一头叫【use-def (UD)】
```

def-use 是 1 个定义到 N 个使用，用链表表示，由 Value 一端维护：

```text
  Value %sum  (一个【定义/def】)
  ┌───────────────┐
  │ firstUse ─────┼─► [OpOperand] ─nextUse─► [OpOperand] ─nextUse─► null
  └───────────────┘     owner=return           owner=print
                        value=%sum             value=%sum
   ↑ Value 用一条 firstUse 单向链表（配 back 双指针，O(1) 摘除）把所有引用它的 OpOperand 串起来
```

Value 用一条 `firstUse` 单向链表（配 `back` 双指针，实现 O(1) 摘除）把所有引用它的 `OpOperand` 串联起来，每个 OpOperand 的 `owner` 字段指向使用者 op。"1 个 Value 对应 N 个 Operation"的 def-use 关系，由 Value（def 这一端）用一条链表维护。图中第二个使用者 `print` 只是为了说明多个 use 的情况。

use-def 是 N 个使用到 1 个定义，用指针表示，由 OpOperand 一端维护：

```text
  OpOperand(owner=return)        OpOperand(owner=print)
    │ value=%sum ─────┐             │ value=%sum ─────┐
    └─────────────────┼─────────────┴─────────────────┘
                       ▼                           ▼
                     Value %sum ◄──────────────────┘   ← N 个 use 的 value 指针都指向这 1 个 def
                         │  (OpResult？地址算术反查 op ／ BlockArgument？存 owner=Block)
                         ▼
                     AddIOp（定义方 op）
```

每个 OpOperand 保存一个 `value` 指针，指向它引用的 Value，再由 `Value.getDefiningOp()` 反查定义 op（OpResult 靠地址运算，BlockArgument 靠 owner 字段）。"N 个使用对应 1 个定义"的 use-def 关系，由每个 OpOperand（use 这一端）用一个指针维护。SSA 保证每个使用恰好有 1 个定义，所以一个指针就够了，不需要链表。

一边用链表、一边用指针，原因是 SSA 的基数：

| | def-use（DU） | use-def（UD） |
|---|---|---|
| 基数 | 1 到 N（一个定义被多处使用） | N 到 1（多处使用指向一个定义） |
| 数据结构 | 链表（要枚举 N 个 use） | 单指针（只保存 1 个 def） |
| 维护端 | Value（def） | OpOperand（use） |

一个定义可以被 N 处使用，需要枚举，所以 def-use 用链表；一个使用只有一个定义，只需要保存一个，所以 use-def 用指针。这种不对称由基数决定，不是为了对称而设计的。

### 四类持有形式

把本章出现过的数据结构归成四类：

| 持有形式 | 用在哪 | 说明 |
|---|---|---|
| 侵入式双向链表（iplist） | ③ Op → Block、④ Block → Region | 节点就是对象本身，没有额外分配，O(1) 插入和删除，是结构树的主力 |
| 尾部和前缀分配的数组（trailing objects） | ① `Region[]`（尾部）、⑥ `OpResult[]`（前缀） | 一块连续内存保存不定长的部件，省一次 malloc |
| 单个指针 | ② `attrs` 指向 context 池；⑦ use-def 的 `value` 指向 def | 最轻，指向由别处拥有的对象 |
| 动态数组加回指指针 | ⑤ BlockArgument → Block | vector 保存对象，每个对象一个 owner 指针用于反查 |

⑦ 的 OpOperand 是一个特例。作为边对象，它物理上是 op 尾部 `OperandStorage` 数组的一项，让 op 能说"我的 operand#i 是 V"；逻辑上是 Value use-list 的一个链表节点，让 Value 能说"我有这个 op 当 user"。同一个对象被两处引用，这是 def-use 和 use-def 都能双向 O(1) 查询的物理基础。

## 小结

- 构建 IR 就是在同时建立两种结构：结构树表示谁包含谁，数据流图表示谁的数据流向谁。两者的交汇点只有 `Operation`，它既是树的节点，又是图的计算节点。
- 每次 `OpBuilder::create<>` 同时触发结构挂接和数据流挂接。七种挂接各由 `Operation::create`、`OpBuilder::insert` 或 `OpOperand` 的构造函数自动完成，调用方只需要通过 `OperationState` 说明要一个什么样的 op。
- `OpBuilder` 用 `block` 和 `insertPoint` 两个字段记录插入点，决定下一个 op 落在哪里。
- 结构树靠 `iplist<Operation>` 和 `iplist<Block>` 逐层嵌套，加上回指指针，既能向下遍历，又能 O(1) 向上找到属主。op 的部件保存在 op 的前缀或尾部数组里，或者只保存一个指针。
- 数据流图只有一种边对象 `OpOperand`。def-use（1 到 N）由 Value 用 `firstUse` 链表维护，use-def（N 到 1）由每个 OpOperand 用一个 `value` 指针维护；两边不对称是 SSA 基数的结果。
- 前端的写法是递归遍历 AST，加上一张符号表和一个 `OpBuilder`。先递归生成操作数、再 create 使用者，支配性因此得到保证。

## 附录：构建 API 速查

| 要做的事 | 调用 | 出处 |
|---|---|---|
| 建一个 op 并自动插入当前位置 | `builder.create<OpTy>(loc, args...)` | `mlir/include/mlir/IR/Builders.h` 第 508 行 |
| 建一个 block 并插入 region | `builder.createBlock(region, it, argTypes, locs)` | `mlir/lib/IR/Builders.cpp` 第 441 行 |
| 给 block 加参数（产生 BlockArgument Value） | `block.addArgument(type, loc)` | `mlir/lib/IR/Block.cpp` 第 152 行 |
| 把插入点移到块首或块尾 | `builder.setInsertionPointToStart/End(block)` | `Builders.h` 第 434、439 行 |
| 保存和恢复插入点（RAII） | `OpBuilder::InsertionGuard guard(builder);` | `Builders.h` 第 351 行 |
| 取一个 context 级类型 | `builder.getI32Type()` 或 `Ty::get(ctx, ...)` | `Builders.h` 第 84 行 |
| 取一个 context 级属性 | `builder.getIntegerAttr(type, val)` | `Builders.h` 第 111 行 |
| 只建不插（游离 op） | `Operation::create(state)` | `mlir/lib/IR/Operation.cpp` 第 34 行 |
| 遍历结构树 | `op->walk(callback)` | `mlir/include/mlir/IR/Visitors.h` 第 127 行 |

## 附录：关键源码索引

| 文件 | 内容 | 重要行号 |
|---|---|---|
| `mlir/include/mlir/IR/Builders.h` | `Builder`、`OpBuilder`、插入点 | 第 50–206 行（Builder），第 210–618 行（OpBuilder），第 508–517 行（create 模板），第 614–617 行（插入点字段） |
| `mlir/lib/IR/Builders.cpp` | `insert`、`createBlock`、`create` 的实现 | 第 432–439 行（insert），第 441–456 行（createBlock），第 468–470 行（create 调用 insert） |
| `mlir/include/mlir/IR/OperationSupport.h` | `OperationState` | 第 950–1075 行（结构和 add* 方法） |
| `mlir/lib/IR/Operation.cpp` | `Operation::create`，负责分配 | 第 34–48 行（create(state)），第 82–153 行（分配和全部挂接），第 127–150 行（results、regions、operands、attrs） |
| `mlir/lib/IR/OperationSupport.cpp` | `OperandStorage` 的构造函数，建立 use-def 边 | 第 239–247 行 |
| `mlir/lib/IR/BuiltinDialect.cpp` | `ModuleOp::build` 和 `create` | 第 133–146 行 |
| `mlir/lib/IR/Block.cpp` | `Block::addArgument`，BlockArgument 的创建 | 第 152–156 行 |
| `mlir/lib/Dialect/Func/IR/FuncOps.cpp` | `func::FuncOp::build` | 第 180–195 行 |
| `mlir/examples/toy/Ch2/mlir/MLIRGen.cpp` | AST → MLIR 递归下降的范例 | 第 65–82 行（Module），第 129–178 行（Function），第 181–212 行（BinaryExpr），第 261–284 行（Literal 和属性），第 217–224 行（Var 和符号表） |
| `mlir/examples/toy/Ch2/mlir/Dialect.cpp` | `toy::FuncOp::build`，建入口块和参数 | 第 206–212 行 |
| NorthStar `5-define_operation/main.cpp` | 不经过 AST 的直接构建示例 | 第 240–314 行（`CH5()`） |

## 参考资料

- [Aho 2006] Dragon Book，第 2.7 节（符号表）、第 5 章（语法制导翻译）、第 8.3 节（IR 构造）。
- [Lattner 2020] Lattner et al. "MLIR: Scaling Compiler Infrastructure for Domain Specific Computation." arXiv:2002.11054.
- MLIR Toy Tutorial Ch.2，`MLIRGen.cpp`，前端递归下降的标准模式。
- MLIR 官方文档 Understanding the IR Structure：<https://mlir.llvm.org/docs/Tutorials/UnderstandingTheIRStructure/>
- MLIR Toy 教程 Chapter 2: Emitting Basic MLIR：<https://mlir.llvm.org/docs/Tutorials/Toy/Ch-2/>
- NorthStar Tutorial（violetDelia/MLIR-Tutorial，Apache 2.0）
