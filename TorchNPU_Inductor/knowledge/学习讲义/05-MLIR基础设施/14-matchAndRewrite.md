# 14 matchAndRewrite：图重写范式与全生命周期

前面的章节讲的是 IR 怎样表示和构造：`OpBuilder::create<>()` 建出新 op 并完成结构挂接和数据流挂接，一棵 IR 树就建好了。这一章讲 IR 建好之后怎样修改它。修改 IR 的基本单位是重写规则，每条规则说明要找什么样的 op 子图、找到之后换成什么。这一章的输入是一棵已经建好的 IR 和一组重写规则，输出是这组规则无法再改动的 IR。

下文先说明图重写这种做法和它的理论基础，再讲 MLIR 把规则和改图工具组织成的两个继承家族，然后走读贪心重写驱动的主循环，最后用 Toy 方言的 `transpose(transpose(x)) → x` 这个例子，把规则、驱动和工作表的变化逐步追踪一遍。匹配规则时要用到 use-def 链（见 [09-def-use-chain与use-list](09-def-use-chain与use-list.md)），规则里新建 op 时走的仍然是构建阶段的流程（见 [11-从AST到IR-OpBuilder](11-从AST到IR-OpBuilder.md)）。本章的源码引用基于 LLVM 19.1.7，路径都相对于 `MLIR-Tutorial/third_party/llvm-project/`。

## 图重写：带通配符的查找替换

正则替换 `s/foo\(([^)]*)\)/bar(\1)/g` 做的事情是：找到所有形如 `foo(任意内容)` 的文本，换成 `bar(同样的内容)`。编译器优化里的同类做法叫项重写（term rewriting）或图重写（graph rewriting），区别在于被替换的不是文本，而是 IR 图里由操作（operation，下文称 op）组成的子图。

一条重写规则（rewrite pattern，下文称规则）就是一个这样的查找替换模板：左半边是要找的子图的样子，右半边是替换之后的样子。

```text
              左半边：match（要找的子图模样）                  右半边：rewrite（换成什么样）
        ┌─────────────────────────────┐            ┌──────────────────────────┐
        │  transpose                  │            │                          │
        │     ↑                       │   ──→      │   （直接用 x，两个 transpose 抵消）│
        │  transpose                  │            │                          │
        │     ↑                       │            └──────────────────────────┘
        │     x                       │
        └─────────────────────────────┘
```

图中的 `x` 是通配符，可以代表任意的 value。MLIR 的 Toy 教程里，这条规则的名字是 `SimplifyRedundantTranspose`，写成 C++ 之后核心只有几行：

```cpp
// mlir/examples/toy/Ch4/mlir/ToyCombine.cpp 第 28-53 行（精简）
struct SimplifyRedundantTranspose : public OpRewritePattern<TransposeOp> {
  LogicalResult matchAndRewrite(TransposeOp op, PatternRewriter &rewriter) const override {
    Value transposeInput = op.getOperand();                       // 拿到外层 transpose 的操作数
    TransposeOp transposeInputOp =
        transposeInput.getDefiningOp<TransposeOp>();              // 顺着 use-def 链往上看：它是不是又一个 transpose？
    if (!transposeInputOp) return failure();                      // 不是 → 不匹配，放弃
    rewriter.replaceOp(op, {transposeInputOp.getOperand()});      // 是 → 把外层 transpose 换成"内层 transpose 的输入 x"
    return success();
  }
};
```

这段代码已经包含了 `matchAndRewrite` 的基本结构，有三点需要说明。第一，规则以 `OpRewritePattern<TransposeOp>` 为基类，模板参数规定了它匹配的 op 类型，驱动只会拿 `TransposeOp` 类型的 op 来尝试这条规则。第二，匹配是沿着 use-def 链进行的：`op.getOperand()` 取出外层 transpose 的操作数，`transposeInput.getDefiningOp<TransposeOp>()` 顺着这条边找到定义该操作数的 op，并检查它是不是 `TransposeOp`；不是就返回 `failure()`，表示规则不适用。use-def 链和 `getDefiningOp` 的实现见 [09-def-use-chain与use-list](09-def-use-chain与use-list.md)。第三，替换由 `rewriter.replaceOp(op, {...})` 完成，它把 op 的所有结果换成给定的新值，再删掉 op。它内部的两步（先把使用者改指新值，再删除旧 op）在 [15-replaceOp-RAUW与erase](15-replaceOp-RAUW与erase.md) 展开，这一章把它当作一个整体使用。

后面的全部机制，都是为了把这样的一组规则系统化、自动、反复地套用到整棵 IR 树上。

### 重写在编译流程中的位置

```text
源语言 ──AST──→ MLIR 多层方言 ──→ 下层方言 ──→ LLVM IR
                (func/arith/north_star/...)
                    │
                 你在这里：
                 用一组重写规则
                 把高层 op 逐步换成低层 op
```

从源语言到 MLIR 的 IR 是构建阶段的内容（第 11 章）；在一棵已经建好的 MLIR IR 上执行重写，是本章的内容。重写是 MLIR 修改 IR 的基本手段。优化（常量折叠、死代码消除、算术化简）和渐进 lowering（progressive lowering，即把高层的 op 一步一步换成低层的 op，例如把 `arith.addi` 换成 `llvm.add`，把 `north_star.softmax` 换成一串 `scf`/`llvm` 操作），在实现上都是在 IR 上反复套用重写规则。与 Toy 并列的另一个 MLIR 教程项目 NorthStar（它使用 `north_star` 方言）把这部分内容放在它的第 9 章（Rewrite Pattern）。

从数据结构的角度看，重写没有引入新的底层结构，它复用的都是构建阶段已经建立的结构。匹配沿着已经建好的 use-def 链（从 `OpOperand` 到 `Value`）和结构树进行，查看一个 op 的样子以及它的操作数由谁定义。替换由 rewriter 完成，改图的两个原子动作是 `replaceOp` 和 `eraseOp`，它们在数据结构层面做的都是 use-def 边的拆除与重接，用到的原语是 `replaceAllUsesWith` 和 `removeFromCurrent`（见 [09-def-use-chain与use-list](09-def-use-chain与use-list.md) 和 [15-replaceOp-RAUW与erase](15-replaceOp-RAUW与erase.md)）。把规则套用到整棵 IR 上的是驱动（driver），驱动同时是 rewriter 的监听者（listener）。本章的内容因此对应三个要点：一条规则是一个带通配符的子图替换模板；一次替换是把旧 op 的使用者改指新值，再删除旧 op；驱动监听 rewriter 并维护工作表。

### 规则与驱动的分工

MLIR 把重写拆成两部分。规则每条写成一个独立的 `OpRewritePattern`，规则之间互不感知，一个 pass 把一组规则放进 `RewritePatternSet`。调度则交给驱动。这样划分是为了解决四个问题，下表列出每个问题、MLIR 的做法，以及更直接的做法为什么不采用。表中的"接力"指前一条规则改完之后，后一条规则得到了应用的机会。

| 要解决的问题 | MLIR 的做法 | 更直接的做法及其问题 |
|---|---|---|
| 优化规则怎样做到可组合、可复用 | 每条规则是一个独立的 `OpRewritePattern`，互不感知；一个 pass 往 `RewritePatternSet` 里放一组规则 | 如果把所有优化硬编码进一个庞大的 visitor，每加一条规则都要修改这个 visitor，规则之间还会互相干扰；独立的规则相当于插件 |
| 规则之间会接力，怎样让这个过程自动进行到无法再优化 | 驱动维护一个工作表（worklist），每次改图都把受影响的 op 重新入表，循环到收敛（fixpoint，不动点） | 如果让每条规则自己负责"我改完之后该通知谁"，每条规则都要了解全局情况；工作表集中维护之后，规则只管局部，调度交给驱动 |
| 改图（删 op、改 use-def 边）有风险，怎样保证驱动的工作表不会指向已经改了一半的 IR | 驱动是 rewriter 的监听者：所有改图必须经过 rewriter，rewriter 每做一步修改就发出通知，驱动据此更新工作表 | 如果允许规则直接调用 `op->erase()` 绕过 rewriter，驱动的工作表会指向已经释放的 op，导致崩溃；强制经过 rewriter，通知就一定能被驱动收到 |
| 规则可能不适用（匹配失败），怎样处理这种情况 | `matchAndRewrite` 返回 `failure()`，或者写 `return rewriter.notifyMatchFailure(op, "原因")` | 用异常或 C++ 错误码，写法和读法都更重；`LogicalResult` 加上通知既轻量，又能用 `-debug` 观测 |

### 项重写系统的合流性与终止性

编译器教材里的窥孔优化（peephole optimization）是图重写的雏形，它在指令序列上做局部替换（Dragon Book 第 8 章）。MLIR 把这个做法推广到了任意的 op 子图。更形式化的说法是项重写系统（term rewriting system）：一组重写规则 $l \to r$，反复应用到项上，直到无法再应用为止，这时的项处在 normal form（没有任何规则能再改写它的形式）。Baader 和 Nipkow 的 *Term Rewriting and All That*（[Baader 1998]）是这个领域的标准教材。

项重写系统有两个关键性质。合流性（confluence）指规则的应用顺序不影响最终结果，这个性质也叫 Church-Rosser 性质。终止性（termination）指规则的应用不会无限循环。MLIR 的 greedy driver 依赖前者：规则的顺序不影响正确性，只影响效率。终止性由 benefit 控制（见 [16-驱动-工作表与监听者](16-驱动-工作表与监听者.md)）。图重写能够作为优化的框架，理论依据就是这两个性质。

## 两个继承家族：Pattern 与 Rewriter

`matchAndRewrite` 涉及的类分属两个继承家族，二者的职责容易混淆。下图是全景，方括号里是文件名和行号，省略了文件名的行号属于它上方最近的一个文件名。

```text
═══════════════ 家族 A：Pattern（"规则"——描述怎么匹配、怎么换）═══════════════
Pattern  [PatternMatch.h:73]               ← 元数据：匹配谁（root）、收益（benefit）、上下文
  └─ RewritePattern  [:246]                ← 加虚函数 match / rewrite / matchAndRewrite（用户实现）
       ├─ detail::OpOrInterfaceRewritePatternBase<SourceOp>  [:318]   ← 把 Operation* cast 成 SourceOp 类型
       │     ├─ OpRewritePattern<SourceOp>         [:357]   ← 最常用：按具体 Op 类型匹配
       │     └─ OpInterfaceRewritePattern<SourceOp> [:371]   ← 按 Interface 匹配（一族 op 共一个接口）
       └─ OpTraitRewritePattern<TraitType>          [:383]   ← 按 Trait 匹配（注意：直接继承 RewritePattern）

═══════════════ 家族 B：Rewriter（"改图工具"——建新 op、改 use-def、删 op）═══════════════
OpBuilder  [Builders.h:210]                ← create<>、插入点（建 IR）
  └─ RewriterBase  [PatternMatch.h:400]    ← 在 OpBuilder 上加"改图 API"+ Listener（监听者）
       ├─ IRRewriter  [:766]               ← 手动改 IR 时用的改图工具（不在规则里）
       └─ PatternRewriter  [:785]          ← 规则里用的改图工具（驱动会监听它）
```

家族 A（Pattern）是规则，每一个 `struct XxxPattern : OpRewritePattern<FooOp>` 都是一条规则。家族 B（Rewriter）是改图的工具，`matchAndRewrite(op, rewriter)` 的第二个参数 `rewriter` 就属于这个家族，规则用它来创建、替换、删除 op。规则描述"换成什么"，rewriter 执行实际的修改。

图中有四个类的行号只在图里出现，这里按完整形式写出：`OpBuilder` 在 `Builders.h` 第 210 行，提供建 IR 用的 `create<>` 和插入点；`RewritePattern` 在 `PatternMatch.h` 第 246 行，加入 `match`、`rewrite`、`matchAndRewrite` 三个虚函数，由用户实现；`IRRewriter` 在 `PatternMatch.h` 第 766 行，是不在规则里、手动改 IR 时用的改图工具；`OpTraitRewritePattern` 在 `PatternMatch.h` 第 383 行，按 trait 匹配。

### Pattern 类保存规则的元数据

最底层的 `Pattern`（`mlir/include/mlir/IR/PatternMatch.h` 第 73 行）只保存元数据，不包含任何匹配逻辑：

```cpp
// PatternMatch.h 第 73-231 行（摘关键成员）
class Pattern {
  const void *rootValue;        // 要匹配的 root：可能是 op 名 / InterfaceID / TraitID / "any"
  RootKind rootKind;            // 上面那位的"种类"枚举
  const PatternBenefit benefit; // 收益（越大越优先尝试）
  SmallVector<OperationName, 2> generatedOps;  // 这条规则可能生成哪些 op（驱动用来推断工作表）
  ...
};
```

`rootValue` 和 `rootKind` 描述这条规则匹配什么样的 root op。root 指规则匹配的起点，也就是驱动拿出来逐条尝试规则的那个 op。`rootValue` 可能是一个 op 名、一个 interface ID、一个 trait ID，或者表示"任意 op"；`rootKind` 说明它属于哪一种。`benefit` 是收益，类型为 `PatternBenefit`，数值越大越优先尝试。`generatedOps` 列出这条规则可能生成的 op，驱动用它来推断工作表。

`Pattern` 有四种构造方式（`PatternMatch.h` 第 155-198 行），按"用什么匹配 root"区分，对应四种规则：

| 规则类型 | 按什么匹配 | 构造时传入 | 典型用途 |
|---|---|---|---|
| `OpRewritePattern<SourceOp>` | 具体的 op 名 | `SourceOp::getOperationName()` | 只优化某一种 op，例如 `toy.transpose` |
| `OpInterfaceRewritePattern<Iface>` | interface ID | `Iface::getInterfaceID()` | 优化所有实现了某个 interface 的 op，例如所有 `DistributeParallelOp` |
| `OpTraitRewritePattern<Trait>` | trait ID | `TypeID::get<Trait>()` | 优化所有带有某个 trait 的 op，例如所有 `ConstantLike` |
| `RewritePattern` 加 `MatchAnyOpTypeTag` | 任意 op | 特殊的 tag | 极少用，匹配一切 op |

其中 `OpRewritePattern` 最常用。

容易混淆的是 `OpTraitRewritePattern` 在继承树上的位置。`OpRewritePattern` 和 `OpInterfaceRewritePattern` 是兄弟类，都继承自 `detail::OpOrInterfaceRewritePatternBase<SourceOp>`（`PatternMatch.h` 第 357 行和 `PatternMatch.h` 第 371 行）；`OpTraitRewritePattern` 则直接继承 `RewritePattern`（`PatternMatch.h` 第 384 行），比前两者高一级。原因是 trait 不绑定具体的 op 类型，所以它不做 `cast<SourceOp>`。

### 中间层把 `Operation*` 转成具体的 op 类型

`detail::OpOrInterfaceRewritePatternBase<SourceOp>`（`PatternMatch.h` 第 318-351 行）负责把驱动传进来的裸指针 `Operation*` 转换成规则需要的 `SourceOp` 类型：

```cpp
// PatternMatch.h 第 323-332 行（摘）
void rewrite(Operation *op, PatternRewriter &rewriter) const final {          // final
  rewrite(cast<SourceOp>(op), rewriter);   // 把 Operation* cast 成 toy::TransposeOp 等
}
LogicalResult match(Operation *op) const final { return match(cast<SourceOp>(op)); }
LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rewriter) const final {
  return matchAndRewrite(cast<SourceOp>(op), rewriter);
}
```

这三个以 `Operation*` 为参数的函数是 `final` 的，规则作者覆盖的是参数为 `SourceOp` 的那一个。所以写 `matchAndRewrite(TransposeOp op, ...)` 时，拿到的 `op` 已经是 `TransposeOp` 类型，可以直接调用 `.getOperand()`，类型转换由基类完成。

### 两种写法：单步 `matchAndRewrite` 与两步 `match`/`rewrite`

`RewritePattern` 提供两种实现规则的方式，`PatternMatch.h` 第 236-244 行的注释说明了这一点。它给出的默认 `matchAndRewrite` 是：

```cpp
// PatternMatch.h 第 264-271 行：RewritePattern 给出的默认 matchAndRewrite
virtual LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rewriter) const {
  if (succeeded(match(op))) {     // 先 match
    rewrite(op, rewriter);        // 成功才 rewrite
    return success();
  }
  return failure();
}
```

单步写法只覆盖 `matchAndRewrite(SourceOp, rewriter)`，匹配和改写写在同一个函数里，Toy 的 `SimplifyRedundantTranspose` 就是这种写法。两步写法分别覆盖 `match(SourceOp)` 和 `rewrite(SourceOp, rewriter)`，前者只做判断、不修改 IR，后者只做改写、假定已经匹配。两种写法等价，侧重点不同：

| 写法 | 特点 | 适用场景 |
|---|---|---|
| 单步 `matchAndRewrite` | 灵活，可以边匹配边构建新 op | 需要先构建一部分新 op、构建之后才能判断规则是否适用的复杂场景 |
| 两步 `match` 加 `rewrite` | 从结构上强制先匹配后修改：匹配失败时 `rewrite` 根本不会被调用 | 适合初学者，逻辑清晰，不容易写出"改了一半又返回失败"的错误 |

NorthStar 项目里两种写法都有，可以对照，见 [16-驱动-工作表与监听者](16-驱动-工作表与监听者.md)。

### `RewriterBase`：在 `OpBuilder` 之上增加改图 API 和监听者

`RewriterBase`（`PatternMatch.h` 第 400 行）public 继承 `OpBuilder`：

```cpp
class RewriterBase : public OpBuilder {     // PatternMatch.h 第 400 行
  // 继承自 OpBuilder 的全部能力：create<>、插入点、getType/getAttr……
  // 在此之上，新增两块能力：
  //   ① 改图 API（OpBuilder 没有）：replaceOp / eraseOp / replaceAllUsesWith / modifyOpInPlace / ……
  //   ② 一个 Listener（监听者）：每次改图都"广播"通知
  struct Listener : public OpBuilder::Listener { ... };   // 第 402 行
};
```

因为继承了 `OpBuilder`，在规则里调用 `rewriter.create<>()` 走的是和构建阶段相同的流程：填好 `OperationState`，交给 `Operation::create`，再做七类挂接（见 [11-从AST到IR-OpBuilder](11-从AST到IR-OpBuilder.md) 和 [12-Operation-create与尾分配](12-Operation-create与尾分配.md)）。重写阶段建新 op 和构建阶段建 op 用的是同一套原语，所以理解了 IR 怎样构建，也就理解了它怎样被重写。

`RewriterBase` 最常用的改图方法在 `PatternMatch.h` 第 522-707 行：

```cpp
void replaceOp(Operation *op, ValueRange newValues);      // 把 op 的结果换成 newValues，再 erase op
void replaceOp(Operation *op, Operation *newOp);          // 同上，但换成一个新 op 的结果
template <typename OpTy, ...> OpTy replaceOpWithNewOp(Operation *op, ...);  // 建新 op 和替换一步完成
void eraseOp(Operation *op);                              // 删一个 use_empty 的 op
void replaceAllUsesWith(Value from, Value to);            // 把 from 的所有使用者改指 to（不删任何 op）
void replaceAllOpUsesWith(Operation *from, ValueRange to);
// 还有：inlineBlockBefore / mergeBlocks / moveOpBefore / splitBlock ……
```

`replaceAllUsesWith` 简称 RAUW，它把一个 value 的所有使用者改指向另一个 value，细节见 [15-replaceOp-RAUW与erase](15-replaceOp-RAUW与erase.md)。`use_empty` 指 op 的结果没有任何使用者。这些方法底下都连着 `Listener`，每修改一次都会发出通知，这是后文"驱动把自己注册为 rewriter 的监听者"一节所讲机制的基础。

### `PatternRewriter` 与三种工具的选用

`PatternRewriter`（`PatternMatch.h` 第 785 行，类定义占第 785-795 行）在 `RewriterBase` 上只多加一个钩子：

```cpp
class PatternRewriter : public RewriterBase {
  virtual bool canRecoverFromRewriteFailure() const { return false; }   // 唯一新增
};
```

它没有覆盖 `replaceOp` 和 `eraseOp`，用的是 `RewriterBase` 的默认实现：修改立即生效，不保留撤销记录。greedy driver 没有回滚，根源就在这里（见 [16-驱动-工作表与监听者](16-驱动-工作表与监听者.md)）。

三种工具各有使用场合。在规则里始终使用 `PatternRewriter`，因为驱动在监听它。在 pass 里手动修改 IR、又不在规则的上下文里时，使用 `IRRewriter`。只构建 IR、不修改已有的 IR 时，直接使用 `OpBuilder`。

## 驱动把自己注册为 rewriter 的监听者

规则写好之后，由贪心重写驱动（greedy pattern rewrite driver）负责调用它。驱动决定处理哪个 op、按什么顺序尝试规则、改完之后接下来做什么。入口函数是 `applyPatternsAndFoldGreedily`（`mlir/lib/Transforms/Utils/GreedyPatternRewriteDriver.cpp` 第 896 行）。

驱动的类定义在 `GreedyPatternRewriteDriver.cpp` 第 322 行，构造函数在第 411-434 行：

```cpp
// GreedyPatternRewriteDriver.cpp 第 322 行
class GreedyPatternRewriteDriver : public RewriterBase::Listener {   // 驱动"是一个"监听者
  PatternRewriter rewriter;   // 第 359 行  驱动自己持有一个 rewriter
  Worklist worklist;          // 第 366 行  工作表
  PatternApplicator matcher;  // 第 403 行  按 benefit 选规则的引擎
};

// GreedyPatternRewriteDriver.cpp 第 411-434 行（构造函数，精简）
GreedyPatternRewriteDriver(...) : rewriter(ctx), config(config), matcher(patterns) {
  matcher.applyDefaultCostModel();   // ① 按 benefit 给规则排序
  rewriter.setListener(this);        // ② 把驱动自己设成 rewriter 的监听者
}
```

构造函数的第 ② 行是整个机制的关键：`rewriter.setListener(this)` 把驱动对象自己注册成 `rewriter` 的监听者。此后规则里每调用一次 `rewriter` 的方法，rewriter 都会回调驱动的 `notifyXxx` 方法，驱动就在这些回调里维护工作表：

| 规则里的调用 | rewriter 内部做的事 | 驱动收到通知后做的事 |
|---|---|---|
| `rewriter.create<NewOp>(...)` | 建 op、插入 block，发出 `notifyOperationInserted` | `addToWorklist(newOp)` |
| `rewriter.replaceOp(op, vals)` | RAUW 加 erase，发出 `notifyOperationReplaced` 和 `notifyOperationErased` | 把相关 op 重新放入工作表 |
| `rewriter.eraseOp(op)` | 删 op，发出 `notifyOperationErased` | `addOperandsToWorklist` 加 `worklist.remove` |
| `rewriter.notifyMatchFailure()` | 不改图，只通知 | 记一条 debug 日志 |

所以规则作者只管改图，工作表的同步由驱动完成。规则代码看起来只是直接调用创建、替换、删除 op 的方法，但每一次调用都让驱动更新了工作表。反过来，如果绕过 rewriter 直接调用 `op->erase()`，通知不会发出，驱动的工作表会指向已经释放的 op，导致崩溃。所以使用规则的第一条约定是：规则里修改 IR 必须经过 rewriter。

这样划分的理由是两类职责可以分开。规则只负责"改成什么"，这是局部逻辑；驱动负责"改完之后工作表怎样同步"，这是全局调度。如果让每条规则自己负责"我改完之后该通知谁"，每条规则都要了解全局情况，规则之间就不再独立。把通知做成 rewriter 的副作用，由驱动作为监听者自动接收，调度集中在一处，规则可以分布在各处。这是软件工程里常见的 observer/listener 模式。

## 工作表：去重的后进先出栈

工作表（`GreedyPatternRewriteDriver.cpp` 第 198-273 行）是贪心驱动用来记录待处理 op 的数据结构：

```cpp
// GreedyPatternRewriteDriver.cpp 第 198-228 行（摘）
class Worklist {
  std::vector<Operation *> list;             // 第 224 行  实际存 op 的数组（后进先出）
  DenseMap<Operation *, unsigned> map;       // 第 227 行  op → 在 list 里的下标
};
```

它有三个设计要点。

第一，后进先出（LIFO）。`pop()` 从 `list.back()` 取元素（`GreedyPatternRewriteDriver.cpp` 第 256 行）。刚被改出来的 op 优先得到再次处理，一个局部范围内的改写可以先连续做完，这符合贪心策略先把局部优化做完的做法。

第二，去重。`push()` 用 `map.insert({op, size})` 的返回值判断 op 是否已经在表里（`GreedyPatternRewriteDriver.cpp` 第 246 行），已经在表里就不重复入表，同一个 op 因此不会被重复处理。

第三，删除的代价是 O(1)。`remove()` 把 `list[idx]` 置为 `nullptr`（`GreedyPatternRewriteDriver.cpp` 第 270 行），不搬移数组，删除一个已经无用的 op 代价很小；`pop()` 会跳过尾部的 `nullptr`。

工作表由一个 `std::vector`（顺序容器）和一个 `DenseMap`（记录每个 op 在数组里的下标，用来去重和实现 O(1) 删除）组成。这里没有用 `std::set`，因为后进先出加随机置空这两种操作，在数组上比在有序树上更轻。

数据流分析里也有工作表算法（worklist algorithm），Dragon Book 第 9 章讲的就是它：把待分析的节点放进工作表，反复取出处理，处理时如果结果发生变化就把后继节点放回去，直到工作表为空，这时收敛到不动点。MLIR 的 greedy driver 是同一个算法在重写上的对应：数据流分析求的是"信息"的不动点，重写求的是"IR 形态"的不动点，两者都是在单调框架下迭代到收敛。不动点的理论见 [16-驱动-工作表与监听者](16-驱动-工作表与监听者.md)。

## 主循环的四个步骤

`processWorklist`（`GreedyPatternRewriteDriver.cpp` 第 436-633 行，函数从第 436 行开始）的主循环对每个 op 依次尝试四件事，任何一件成功就 `continue` 回到循环开头：

```cpp
// GreedyPatternRewriteDriver.cpp 第 457-633 行（精简为四步）
while (!worklist.empty()) {
  Operation *op = worklist.pop();                                  // Step A：取出一个 op

  // Step B：如果是"显然没用的死 op"（无结果且无副作用/结果无人用），直接删
  if (isOpTriviallyDead(op)) { rewriter.eraseOp(op); changed = true; continue; }

  // Step C：先尝试 fold（常量折叠/局部化简）。注意：ConstantLike 的 op 不 fold（否则无限折叠）
  if (!op->hasTrait<OpTrait::ConstantLike>()) {
    SmallVector<OpFoldResult> foldResults;
    if (succeeded(op->fold(foldResults))) { /* 用 foldResults 替换结果或原地改 */ continue; }
  }

  // Step D：fold 不行，再交给 PatternApplicator 按 benefit 逐条试规则
  LogicalResult r = matcher.matchAndRewrite(op, rewriter, canApply, onFailure, onSuccess);
  if (succeeded(r)) { changed = true; ++numRewrites; }
}
```

四步各自做了什么、修改了什么、驱动收到哪个通知以及工作表怎样变化，见下表：

| 步骤 | 做什么 | 修改了什么 | 驱动收到的通知及其对工作表的影响 |
|---|---|---|---|
| A：pop | 从工作表栈顶取出一个 op | 不修改 IR | 取出后这个 op 就不在表里了 |
| B：死代码检查 | `isOpTriviallyDead` 成立则 `eraseOp` | 删除 op（把它摘出 block） | 收到 `notifyOperationErased`，把它的操作数的定义 op 重新放入工作表（`addOperandsToWorklist`） |
| C：fold | `op->fold()` 尝试局部化简 | 可能原地修改 op，也可能替换它的结果 | 原地修改时收到 `notifyOperationModified`，op 重新入表；替换结果时走 `replaceOp`，同 B |
| D：规则匹配 | `matcher.matchAndRewrite(...)` 按顺序尝试规则 | 规则内部通过 rewriter 修改 IR | 取决于规则调用了什么（创建、替换、删除），对应的通知都被驱动接收 |

### `PatternApplicator` 按 benefit 逐条尝试规则

Step D 里的 `matcher.matchAndRewrite(...)` 是 `PatternApplicator::matchAndRewrite`（`mlir/lib/Rewrite/PatternApplicator.cpp` 第 130 行），它做三件事。

1. 按 op 名查表。`patterns.find(op->getName())`（`PatternApplicator.cpp` 第 145 行）找出所有匹配这个 op 的规则。这张表是 `DenseMap<OperationName, SmallVector<RewritePattern*>>`。
2. 按 benefit 从高到低尝试。规则在 `applyDefaultCostModel` 里已经用 `stable_sort` 按 benefit 降序排好（`PatternApplicator.cpp` 第 106 行）。接着逐条调用 `pattern->matchAndRewrite(op, rewriter)`（`PatternApplicator.cpp` 第 212 行），某一条成功就 `break`。
3. 失败则换下一条。每试完一条规则（无论成败），游标就加一（`PatternApplicator.cpp` 第 185 行），所以同一条规则对同一个 op 不会被重复尝试。

benefit（`PatternMatch.h` 第 34-63 行）是一个 `unsigned short`，取值范围是 0..65534，65535 是"永不匹配"的哨兵值，数值越大越先尝试。它在构造规则时传入，例如 `OpRewritePattern(ctx, /*benefit=*/1)`。NorthStar 项目里，`BufferCastOpDeviceRegionFusion` 的 benefit 是 100，`BufferCastOpFold` 的 benefit 是 2，两条规则的写法和取值理由见 [16-驱动-工作表与监听者](16-驱动-工作表与监听者.md) 和 [18-BufferCastOpFold](18-BufferCastOpFold.md)。benefit 影响的是规则接力的效率，不影响正确性，这是合流性保证的。

### 改图之后工作表怎样更新

规则之间能够接力，关键在于驱动在插入、修改、删除这三类 `notifyXxx` 回调里往工作表里添加 op：

```cpp
// GreedyPatternRewriteDriver.cpp 第 671-692 行（精简）
void notifyOperationInserted(Operation *op, ...) { addToWorklist(op); }   // 新建的 op → 入表
void notifyOperationModified(Operation *op)      { addToWorklist(op); }   // 原地改的 op → 入表
```

删除 op 时的处理更进一步：驱动沿着被删 op 的操作数找到定义它们的 op，并把这些 op 放回工作表（`GreedyPatternRewriteDriver.cpp` 第 694-725 行，`addOperandsToWorklist`）。下文把这种沿操作数回到定义 op 的处理称为向上回溯。

```cpp
// GreedyPatternRewriteDriver.cpp 第 694-725 行（精简）
void addOperandsToWorklist(Operation *op) {
  for (Value operand : op->getOperands()) {
    Operation *defOp = operand.getDefiningOp();
    if (!defOp) continue;                       // 块参数没有定义 op
    // 启发式：只有当该 operand 的使用者 ≤ 2 个时，才把它的定义 op 入表
    if (该 operand 有超过 2 个使用者) continue;  // 见第 708-721 行
    addToWorklist(defOp);
  }
}
void notifyOperationErased(Operation *op) {
  addOperandsToWorklist(op);   // 删 op → 它的操作数可能少了一个 user，也许现在能被简化/删除
  worklist.remove(op);         // 同时把被删的 op 自己从工作表摘掉（避免悬空指针）
}
```

只有在操作数的使用者不超过 2 个时才向上回溯，理由写在源码注释里（`GreedyPatternRewriteDriver.cpp` 第 696-700 行；判断使用者个数的代码在 `GreedyPatternRewriteDriver.cpp` 第 708-721 行）：删掉这个 op 之后，那个操作数最多只剩 1 个使用者。使用者变成 0 个，定义它的 op 就可以删除；只剩 1 个，可能有新的化简机会。如果它本来就有很多使用者，删掉一个并不改变整体情况，不必再处理，工作表也就不会无谓地膨胀。这是一个工程上的启发式剪枝。

删除时的向上回溯使一组规则能够接力。删掉一个 op 之后，它的操作数的定义 op 被重新处理：也许那个 op 现在也没有使用者了，可以再删；也许它现在能被某条规则化简。规则 A 改完，规则 B 接着改，规则 C 再接着改，直到没有任何规则能再应用。

还有一点需要区分：`notifyOperationReplaced`（`GreedyPatternRewriteDriver.cpp` 第 754-762 行）本身不修改工作表，它只把通知转发给可选的 `config.listener`。替换之后工作表的更新是间接发生的：默认的 `replaceOp` 内部最终调用了 `eraseOp`（见 [15-replaceOp-RAUW与erase](15-replaceOp-RAUW与erase.md)），`eraseOp` 触发的 `notifyOperationErased` 才真正修改工作表，不能认为 `replaceOp` 自己直接刷新工作表。

### 外层循环：迭代到收敛

`processWorklist` 把工作表处理到为空只是一轮。真正的收敛发生在 `RegionPatternRewriteDriver::simplify`（`GreedyPatternRewriteDriver.cpp` 第 826-894 行）的外层 `do-while` 循环：

```cpp
// GreedyPatternRewriteDriver.cpp 第 826-894 行（精简）
LogicalResult simplify(...) && {
  bool continueRewrites = false;
  do {
    if (++iteration > config.maxIterations) break;   // 迭代上限（默认 10，防不收敛）
    worklist.clear();                                 // 每轮清空
    region.walk([&](Operation *op){ addToWorklist(op); });  // 把 region 里所有 op 重新入表
    continueRewrites = processWorklist();             // 跑这一轮
    continueRewrites |= succeeded(simplifyRegions(rewriter, region, ...));  // 顺带做区域化简
  } while (continueRewrites);                         // 只要这轮有变化，就再来一轮
  return success(!continueRewrites);                  // 上一轮无变化 = 收敛
};
```

收敛（fixpoint，不动点）的条件是"跑一轮，IR 一点没变"。这就是渐进 lowering 的运转方式：规则反复套用，直到这组规则不再能改动 IR 为止。

前面的章节讲过用 `walk()` 遍历 IR 树（见 [10-遍历IR](10-遍历IR.md)），并把它作为 lowering 的起点（见 [13-use-def链的形成](13-use-def链的形成.md)）。这里的重写不靠手动 `walk`，而是工作表驱动：把 op 放进工作表，反复取出来尝试规则，改图之后再把受影响的 op 放回去，直到工作表为空。

## 完整例子：`transpose(transpose(x)) → x`

下面把前面的内容串起来，追踪 `SimplifyRedundantTranspose` 怎样改写 Toy 方言的一段 IR。Toy 方言的 `transpose` op 对张量做转置，连续两次转置等于没有转置，这是一个典型的可优化模式。

改写前的 IR：

```mlir
func.func @transpose_transpose(%arg0 : tensor<2x3xf32>) -> tensor<2x3xf32> {
  %t0 = toy.transpose %arg0 : tensor<2x3xf32>        // 第一次转置
  %t1 = toy.transpose %t0 : tensor<2x3xf32>          // 第二次转置，抵消了第一次
  return %t1 : tensor<2x3xf32>
}
```

改写后：

```mlir
func.func @transpose_transpose(%arg0 : tensor<2x3xf32>) -> tensor<2x3xf32> {
  return %arg0 : tensor<2x3xf32>                      // 两个 transpose 消失，return 直接用 %arg0
}
```

### IR 的文本语法与 use-def 关系

三行 IR 各自建立了怎样的 use-def 关系，见下表：

| 语法片段 | 含义 | use-def 视角 |
|---|---|---|
| `%t0 = toy.transpose %arg0` | 转置 op，操作数 `%arg0`，结果 `%t0` | `%t0` 是 `OpResult`；一个 `OpOperand{owner=transpose0, value=%arg0}` 挂进 `%arg0` 的 use-list |
| `%t1 = toy.transpose %t0` | 第二次转置，操作数是 `%t0` | `OpOperand{owner=transpose1, value=%t0}` 挂进 `%t0` 的 use-list |
| `return %t1` | 返回 `%t1` | `OpOperand{owner=return, value=%t1}` 挂进 `%t1` 的 use-list |

下文把两个 transpose 分别记作 transpose0（定义 `%t0` 的那个）和 transpose1（定义 `%t1` 的那个）。改写要做的是两件事：让 `return` 不再用 `%t1`，改用 `%arg0`，这是修改 use-def 边；然后把 `%t1`、`%t0` 这两个不再有人使用的 transpose 删掉，这是把 op 摘出 block。第 11 章讲过建 op 时的挂接：op 挂进它所在的 block（挂接③），`OpOperand` 挂进 value 的 use-list（挂接⑦）。重写做的事情就是反过来拆除这些挂接。

### 起始的 use-def 状态与工作表

每个 value 一行的记法如下，`def` 是定义它的 op，`uses` 是使用它的 op 的集合，`firstUse` 指向它的 use-list 里的第一个 `OpOperand`，其中 `owner` 是持有这个 operand 的 op，`value` 是 operand 指向的值（use-list 的结构见 [13-use-def链的形成](13-use-def链的形成.md)）：

```text
%arg0 : def=块参数   uses={transpose0}   firstUse → [OpOperand{owner=transpose0,value=%arg0}]
%t0  : def=transpose0   uses={transpose1}  firstUse → [OpOperand{owner=transpose1,value=%t0}]
%t1  : def=transpose1   uses={return}      firstUse → [OpOperand{owner=return,value=%t1}]
```

驱动首轮把 region 里的所有 op 放进工作表，入表顺序默认是 postorder（`GreedyPatternRewriteDriver.cpp` 第 854 行）。关于初始的工作表顺序，本章的两个来源说法不同：教材的追踪以 return 在栈顶为前提，处理顺序是 return、transpose1、transpose0；素材笔记给出的初始工作表约为 `[ return, transpose1, transpose0 ]`（栈顶在右），并说明 return 和 transpose0 先被取出，都因规则不命中而跳过。两种顺序下每一步发生的修改相同，下面按"每个 op 被处理时发生了什么"来叙述，每一步都说明调用了哪个接口、动了哪条 use-def 边或哪个 op、驱动怎样更新工作表。涉及的调用链是 `OpRewritePattern::matchAndRewrite`、`PatternRewriter::replaceOp`、`replaceAllUsesWith`、`eraseOp`。

### return 被处理

return 被处理时不会产生任何修改：`isOpTriviallyDead` 不成立（有结果被外部用），fold 失败（return 没有 fold 规则），也没有匹配 return 的规则。

### transpose1 被处理：命中 `SimplifyRedundantTranspose`

transpose1 不是死代码，fold 失败，于是交给 `SimplifyRedundantTranspose`（`mlir/examples/toy/Ch4/mlir/ToyCombine.cpp` 第 38-52 行）。

匹配阶段沿着 use-def 链向上看：

```cpp
Value transposeInput = op.getOperand();                       // op=transpose1，操作数 = %t0
TransposeOp transposeInputOp =
    transposeInput.getDefiningOp<TransposeOp>();              // %t0 的定义 op = transpose0，是 TransposeOp ✓
if (!transposeInputOp) return failure();                      // 命中！不 return
```

这一步只用到 use-def 链：`getOperand()` 取出 op 尾部的 `OpOperand[0].value`；`getDefiningOp<>()` 顺着这个 value 找它的定义 op（`%t0` 是 `OpResult`，靠地址算术反查到 transpose0）。匹配就是沿着已经建好的 use-def 链走两步。

改写阶段调用 `replaceOp`：

```cpp
rewriter.replaceOp(op, {transposeInputOp.getOperand()});      // op=transpose1，换成 {%arg0}
return success();
```

`replaceOp(transpose1, {%arg0})` 内部做两件事：

- `replaceAllOpUsesWith(transpose1, {%arg0})`：对 transpose1 的结果 `%t1` 的每个使用者做 RAUW。`%t1` 的使用者是 `return`（`OpOperand{owner=return, value=%t1}`），`set(%arg0)` 把这条边改成 `OpOperand{owner=return, value=%arg0}`，return 现在用 `%arg0` 而不是 `%t1`。这个过程中 return 被原地修改，发出 `notifyOperationModified(return)`，驱动把 return 重新放入工作表。
- `eraseOp(transpose1)`：此时 `%t1` 已经没有使用者，`use_empty()` 断言通过；摘掉 transpose1 的入边（`OpOperand{value=%t0}` 从 `%t0` 的 use-list 摘除）；`op->erase()` 把 transpose1 移出 block。随后发出 `notifyOperationErased(transpose1)`，驱动执行 `addOperandsToWorklist`：transpose1 的操作数是 `%t0`，`%t0` 的使用者原来只有 transpose1，删除后是 0 个（不超过 2），于是把 `%t0` 的定义 op transpose0 放回工作表。

改完之后的状态如下。受影响的 transpose0 和 return 这两个 op 此时都在工作表里：return 是被重新放入的；transpose0 如果还没有出表，去重逻辑不会让它重复入表。

```text
%arg0 : uses={transpose0, return}   ← 边改了：原本 {transpose0}，现在 return 也直接用 %arg0
%t0  : uses={} (空！)               ← transpose1 删了，%t0 没人用了
%t1  : （随 transpose1 一起消失）

IR：
  %t0 = toy.transpose %arg0   ← 还在，但成孤儿（结果无人用）
  return %arg0                ← 改用 %arg0
```

### transpose0 被处理：作为死代码删除

transpose0 被取出时，它的结果 `%t0` 已经没有使用者，transpose 也没有副作用，Step B 的 `isOpTriviallyDead` 成立，驱动调用 `rewriter.eraseOp(transpose0)`。transpose0 没有匹配的规则，这一次删除与 `SimplifyRedundantTranspose` 无关。

- `eraseOp` 断言 `%t0.use_empty()` 通过，摘掉入边（`OpOperand{value=%arg0}` 从 `%arg0` 的 use-list 摘除），把 op 移出 block。
- `notifyOperationErased` 触发 `addOperandsToWorklist`：操作数 `%arg0` 现在有 1 个使用者（return），不超过 2；但 `%arg0` 是块参数，没有定义 op（`GreedyPatternRewriteDriver.cpp` 第 704-706 行），不入表。

如果按素材笔记的工作表顺序，transpose0 在 transpose1 之前先被处理了一次。那一次它的操作数 `%arg0` 是块参数，`getDefiningOp<TransposeOp>()` 返回空，规则不命中；它的结果 `%t0` 当时还被 transpose1 使用，也不会被当作死代码删除。所以它没有任何变化，直到 transpose1 删除之后被重新放入工作表，才在下一次处理时被 Step B 删掉。

最终的 IR：

```mlir
func.func @transpose_transpose(%arg0 : tensor<2x3xf32>) -> tensor<2x3xf32> {
  return %arg0 : tensor<2x3xf32>                      // 两个 transpose 消失
}
```

工作表继续处理，剩下的 return 等 op 都没有再发生变化，于是收敛。

### 两条规则的接力

整个改写由两步接力完成：

```text
SimplifyRedundantTranspose(transpose1)  →  改 return 的 use-def 边 + 删 transpose1
        ↓ （notifyOperationErased 把 transpose0 重塞工作表，因 %t0 变成 ≤2 使用者）
isOpTriviallyDead(transpose0)           →  删 transpose0（它因上一步变成孤儿）
```

`SimplifyRedundantTranspose` 删除 transpose1 的同时，让 transpose0 变成了死代码；驱动通过监听者收到删除通知，把 transpose0 重新放入工作表；下一次处理时 Step B 清掉它。规则的作者不需要知道"删掉一个 op 会让别的 op 变成死代码"，这部分由驱动的工作表机制完成。从规则定义，到驱动调度，到工作表随通知更新，再到收敛，这就是 `matchAndRewrite` 的完整生命周期。其间只写了一条几行的规则，其余都由驱动自动完成。

这个例子也是合流性的一个具体体现：不管驱动先处理 return 还是先处理 transpose，最终结果都是 `%arg0`。规则的应用顺序只影响到达结果所走的步数，不影响结果本身，这是 Church-Rosser 性质在工程上的体现。

## 使用 `matchAndRewrite` 时必须遵守的约定

使用 `matchAndRewrite` 有五条必须遵守的约定。

1. 修改 IR 必须经过 rewriter，不能直接调用 `op->erase()`。绕过 rewriter 时通知不会发出，工作表里会留下悬空指针。
2. 先匹配后修改（match-before-mutate）。匹配阶段不应该修改 IR：改了之后又匹配失败，会留下改了一半的 IR，而驱动没有回滚。两步写法从结构上保证这一点，单步写法要靠作者自己遵守。
3. 没有回滚。greedy driver 不支持事务，改写一旦开始修改 IR 就不能撤销，所以匹配要充分，确认能换再换。
4. 返回 `failure()` 不算错误。匹配失败是正常情况，表示规则不适用；返回 `failure()` 或者调用 `rewriter.notifyMatchFailure(op, "原因")` 即可，后者会记一条 debug 日志，便于排查。
5. 被 erase 的 op 必须满足 `use_empty`。erase 一个仍有使用者的 op，在 debug 构建下会崩溃。`replaceOp` 自动保证这一点，因为它先做 RAUW 再 erase。

这些约定的根源分别在第 15 章（RAUW 和 erase 的机制，见 [15-replaceOp-RAUW与erase](15-replaceOp-RAUW与erase.md)）和第 16 章（驱动的终止性与合流性，见 [16-驱动-工作表与监听者](16-驱动-工作表与监听者.md)）展开。

## 小结

一条重写规则就是一个带通配符的查找替换模板：左半边是匹配的子图，右半边是替换的结果，写成 C++ 是覆盖 `matchAndRewrite(op, rewriter)`。Pattern 家族描述规则，Rewriter 家族执行改图，规则里始终使用 `PatternRewriter`。驱动把自己注册为 rewriter 的监听者（`rewriter.setListener(this)`），规则里每次创建、替换、删除 op 都会触发通知，驱动据此维护工作表；改图因此必须经过 rewriter，绕过它工作表就会悬空。工作表是一个去重的后进先出栈，由 `vector` 和 `DenseMap` 组成，查找、删除、去重都是 O(1)。主循环的四步是取出 op、死代码检查、fold、规则匹配；一步改图之后，受影响的 op 通过通知回到工作表，`addOperandsToWorklist` 在删除时向上回溯到操作数的定义 op。原文的结论是，合流性保证规则的顺序不影响正确性，顺序只影响效率，由 benefit 控制。

## 参考文献

- [Baader 1998] Franz Baader, Tobias Nipkow. *Term Rewriting and All That*. Cambridge University Press, 1998. 项重写系统的标准教材，讲合流性与终止性。
- [Aho 2006] Dragon Book，第 8 章（peephole optimization，图重写的雏形）、第 9 章（工作表算法）。
- [Lattner 2020] Lattner et al. "MLIR"，讲 `OpRewritePattern` 与 greedy driver 的设计。
- [Church 1936] Alonzo Church, J. Barkley Rosser. λ-calculus 的 Church-Rosser 定理，合流性的数学源头。
