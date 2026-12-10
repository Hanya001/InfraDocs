# 18 BufferCastOpFold：一个完整的优化 pass

前面的章节分别讲了 IR 的各个机制：结构（第 07、08 章）、数据流边（第 09 章）、遍历（第 10 章）、构建（第 11 到 13 章）、重写（第 14 到 16 章）、序列化（第 17 章）。本章把这些机制放进一个真实的优化 pass 里，看它们怎样配合。这个 pass 是 NorthStar 教程 CH-9 和 CH-14 里的 `BufferCastOpFold`，它的任务是把冗余的 `buffer_cast` 链折叠掉。它的输入是带有冗余 cast 链的 IR，输出是折叠之后的 IR。

整个过程分三步：用 match 发现可以折叠的模式，用 RAUW 改接使用边，用 erase 删除多余的 op。`BufferCastOpFold` 没有引入新的机制，它用到的每一项都在前面的章节里讲过。本章的源码行号基于 LLVM 19.1.7。

## 优化 pass 的三个阶段

*Dragon Book* 第 8、9 章描述的优化 pass 都遵循一个共同的结构：

```text
发现（detect）  →  变换（transform）  →  清理（cleanup）
```

- 发现：遍历 IR，识别可以优化的模式，例如公共子表达式、死代码、冗余运算。
- 变换：用某种等价的改写，把识别出的模式换成更好的形式。
- 清理：删除变换产生的死代码，整理 IR。

MLIR 的优化 pass 对应这个结构。发现用 walk 或遍历（第 10 章）加 match（第 14 章）；变换用 rewriter 改图（第 15 章）；清理用 erase 加工作表的自动回溯（第 15、16 章）。本章用 `BufferCastOpFold` 把这三个阶段各走一遍。

## 场景：冗余的 buffer_cast 链

`BufferCastOpFold` 处理的是一段冗余的 cast 链：一个 `buffer_cast` 的输入恰好是另一个 `buffer_cast` 的输出。

```mlir
// 输入：冗余的 cast→cast 链条
%t0 = "north_star.buffer_cast"(%a) : (!ns.tensor<...>) -> !ns.tensor<...>
%out = "north_star.buffer_cast"(%t0) : (!ns.tensor<...>) -> !ns.tensor<...>
                                          ↑ 这个 cast 是冗余的（输入就是上面 cast 的输出）
```

这种模式在 lowering 过程中很常见：不同阶段插入的 `buffer_cast` 可能叠加成冗余的链。`BufferCastOpFold` 的任务就是把这种冗余链折叠掉。

源码在 `MLIR-Tutorial/9-rewrite_pattern/src/Dialect/NorthStar/Transforms/DeviceRegionFusion.cpp` 第 203-234 行（NorthStar 教程 CH-9）和 `MLIR-Tutorial/14-fold_and_canonicalization/src/Dialect/NorthStar/IR/NorthStarCanonicalize.cpp` 第 53-82 行（CH-14）。

## match：沿 use-def 链检查前置条件

`BufferCastOpFold` 采用两步写法（第 16 章推荐给初学者的写法），把判断和修改分开：`match` 只做判断，`rewrite` 只做修改。match 阶段的代码在 `DeviceRegionFusion.cpp` 第 203-234 行：

```cpp
LogicalResult BufferCastOpFold::match(BufferCastOp op) const {
  // ① 遍历每个 operand，验证它们来自同一个 defining op（而不是 BlockArgument）
  Operation *above_cast = nullptr;
  for (OpOperand &operand : op->getOpOperands()) {
    // ← 通过 use-def 的反向：operand.get() → value → getDefiningOp()
    Operation *defOp = operand.get().getDefiningOp();
    if (!defOp || (above_cast && defOp != above_cast))
      return failure();               // operand 来自不同 op 或直接来自 BlockArgument
    above_cast = defOp;
  }

  // ② 类型匹配
  for (auto [index, result] : llvm::enumerate(op->getResults())) {
    OpOperand &aboveOperand = above_cast->getOpOperand(index);
    if (result.getType() != aboveOperand.get().getType())
      return failure();
  }

  // ③ 每个中间结果只有一个 use（否则跨越会破坏另外的边）
  for (OpResult result : above_cast->getResults()) {
    if (!result.hasOneUse())          // ← 遍历 uses 检查
      return failure();
  }

  return success();
}
```

三个检查的含义如下。第一步，遍历 `op` 的每个 operand，取它的定义 op；所有 operand 的定义必须是同一个 op，并且不能是空指针，也就是说 operand 不能直接来自 `BlockArgument`。这个 op 就是 `above_cast`。第二步，`op` 的第 index 个结果的类型必须与 `above_cast` 第 index 个 operand 的值的类型相同。第三步，`above_cast` 的每个结果只能有一个使用，否则把使用边跨过去会破坏另外的边。

`match()` 里对图的操作全部是第 09、10 章讲的数据流遍历：

- `getDefiningOp()`（从 operand 到 value，再到定义 op）：O(1)，use-def 链的方向。
- `hasOneUse()`（检查 value 的 `firstUse` 链表恰好一个元素）：O(1)，def-use 链的方向。
- `getOpOperand(index)`（通过 `OperandStorage` 的尾分配数组读 op 的 operand）：O(1)。

match 阶段不修改图，只沿着 use-list 读。`getDefiningOp` 是 use-def 方向，`hasOneUse` 是 def-use 方向，`getOpOperand` 是读 operand 数组，没有任何写入。这三步确认了"两个 cast 可以安全折叠"：操作数同源、类型匹配、中间结果只被使用一次。

## rewrite：RAUW 加 erase

rewrite 阶段的代码在同一位置，`DeviceRegionFusion.cpp` 第 203-234 行：

```cpp
void BufferCastOpFold::rewrite(BufferCastOp op,
                                PatternRewriter &rewriter) const {
  Operation *above_cast = op->getOperand(0).getDefiningOp();

  // ① 将所有结果全部重新引到上面 cast 的输入 (RAUW)
  for (auto [index, result] : llvm::enumerate(op->getResults())) {
    Value replacement = above_cast->getOperand(index).get();
    rewriter.replaceAllUsesWith(result, replacement);
    //   在每个 use 上调用 set(newValue)：
    //     removeFromCurrent()   — 从旧 results 链表移除
    //     value = newValue
    //     insertIntoCurrent()   — 插入新 replacement value 的链表
    //   now all uses → replacement
  }

  // ② 删除两个 op（顺序重要 — 先删外层，再删里层）
  rewriter.eraseOp(op);         // op 此时已无 uses（我们刚 RAUW 掉）
  rewriter.eraseOp(above_cast); // above_cast 也已无 uses（match 时 hasOneUse 验证过）
}
```

这一步由第 15 章的两个动作组合而成，这两个动作是 RAUW 和 erase。

一是 RAUW（`replaceAllUsesWith`）。它在每条使用边上调 `set(newValue)`，也就是循环执行三个原子动作：`removeFromCurrent` 从旧 result 的链表里移除，改 `value`，`insertIntoCurrent` 插入新 replacement 的链表。每次把一条使用边从旧的 result 搬到新的 replacement 上。

二是 erase（`eraseOp`）。它是第 15 章的安全删除：先用 RAUW 保证 `use_empty`，再 erase。

这个顺序是正确的，原因如下（见第 15 章"先 RAUW 再 erase"）：

1. 先对每个 `result` 调用 `replaceAllUsesWith`，把所有引用 `buffer_cast` 结果的边改指向 `above_cast` 的对应 operand。
2. 这时 `op` 的 `use_empty()` 为真，才可以 `eraseOp(op)`。
3. `above_cast` 的结果原本只被 `op` 使用，match 里的 `hasOneUse` 保证了这一点。`op` 删掉以后它也就 `use_empty()`，才能 `eraseOp(above_cast)`。

如果顺序反过来，先 erase `op` 再 RAUW，`op` 已经被销毁，它的 result 也不存在了，RAUW 找不到可以搬运的边，这是典型的 use-after-free。

## driver 的调度：工作表的回溯

rewrite 执行时，每次 `rewriter.eraseOp` 都会触发 `notifyOperationErased`（见第 14、16 章）。driver 收到通知后做两件事：

- `addOperandsToWorklist(op)`：把被删 op 的 operand 的定义 op 重新放回工作表。`op` 的 operand 来自 `above_cast`，`above_cast` 被删以后，它的 operand（`%a`）的定义 op 也可能被重新放回工作表，条件是 `%a` 的使用者不超过 2 个（这是第 14 章讲的 driver 的启发式）。
- `worklist.remove(op)`：把被删的 op 自己从工作表摘掉，避免悬空指针。

这种向上回溯让一次重写可以带出更多的化简：删除一个 cast 之后，可能触发上游 op 的进一步化简。在 `BufferCastOpFold` 的场景里，`above_cast` 被删后，如果它的 operand 的定义 op（产生 `%a` 的那个）也是冗余的，driver 在下一轮会再次尝试匹配。

## 折叠过程中图的状态

用图把整个折叠过程的状态变化画出来（画法同第 15 章）：

```text
应用前：
  %a ──→ buffer_cast(above) ──→ %t0 ──→ buffer_cast(op) ──→ %out ──→ (下游的 softmax)

match() 后确认可折叠：
  %a ──→ [buffer_cast_above] ──→ %t0 ──→ [buffer_cast_op] ──→ %out ──→ (下游)

rewrite 后（RAUW + erase 完成）：
  %a ──→ (下游的 softmax)  ← 两个 buffer_cast 消失了
  use-def 链上的所有 use 从 %out 重新指向了 %a
```

下面按时刻逐个追踪 use-def 边的变化。

rewrite 开始之前，`%out` 的 use-list 是：

```text
%out firstUse ──► [OpOperand{owner=softmax, value=%out}] ──► nullptr
```

RAUW(`%out`, `%a`) 之后（搬迁过程见第 15 章）：

```text
%out firstUse ──► nullptr           ← 搬空了
%a   firstUse ──► [OpOperand{owner=softmax, value=%a}] ──► ...（原本 %a 的使用者）
```

softmax 的那个 `OpOperand` 从 `%out` 的链上摘下，把 `value` 改指向 `%a`，再头插进 `%a` 的链。整个过程没有 new，也没有销毁 op，只是搬运 `OpOperand` 对象。

`eraseOp(op)` 之后：外层 cast 从 block 中摘出并销毁。它的 operand（指向 `%t0` 的 `OpOperand`）由 `~OperandStorage` 的析构自动从 `%t0` 的 use-list 摘下。

`eraseOp(above_cast)` 之后：`above_cast` 也被销毁。它的 operand（指向 `%a` 的 `OpOperand`）自动从 `%a` 的 use-list 摘下。

最终，两个 cast op 消失，softmax 直接使用 `%a`。整条链从 `%a → cast → %t0 → cast → %out → softmax` 变成 `%a → softmax`。

## 模式注册与 pass 管道

`BufferCastOpFold` 写好之后，要注册进 pattern 集合，并由 pass 调度。有两种集成方式（见第 16 章）。

第一种是显式的 `RewritePatternSet`（CH-9）。在 pass 的 `runOnOperation` 里：

```cpp
void DeviceRegionFusionPass::runOnOperation() {
  RewritePatternSet patterns(&getContext());
  populateBufferCastOpCanonicalizationPatterns(patterns);   // 注册 BufferCastOpFold
  GreedyRewriteConfig cfg; cfg.maxIterations = 10;
  applyPatternsAndFoldGreedily(getOperation(),
      FrozenRewritePatternSet(std::move(patterns)), cfg);
}
```

`populateBufferCastOpCanonicalizationPatterns` 内部就是 `patterns.add<BufferCastOpFold>(ctx, /*benefit=*/2);`。注册代码在 `DeviceRegionFusion.cpp` 第 237-249 行，pass 的入口在第 259-286 行。

第二种是 ODS（MLIR 里声明式定义 op 的机制，见第 12 章）的 `hasCanonicalizer`（CH-14）。在 ODS 里声明：

```tablegen
def NorthStar_BufferCastOp : NorthStar_Op<"buffer_cast", ...> {
    let hasCanonicalizer = 1;   // 声明这个 op 有 canonicalization pattern
}
```

然后实现 `BufferCastOp::getCanonicalizationPatterns(RewritePatternSet &results, MLIRContext *context)`，把 `BufferCastOpFold` 注册进去。`--canonicalize` pass 会自动调用所有 op 的 `getCanonicalizationPatterns`，把它们收集成一个大的 pattern 集合，再运行 greedy driver。

两种方式对应两类不同的用途。显式的 pattern 集合用于某个特定 pass 想做的优化，例如 device region fusion 顺带做 cast 折叠；`hasCanonicalizer` 用于一个 op 的通用规范化规则，任何运行 `--canonicalize` 的地方都会自动应用它。*Dragon Book* 第 8.5 节的 local optimization 对应前一种，canonical form 对应后一种。

## 这个 pass 用到的机制

`BufferCastOpFold` 是一个简单的折叠，但它用到了前面讲过的几乎所有机制：

| 机制 | 在 `BufferCastOpFold` 里的作用 | 讲义章节 |
|---|---|---|
| use-list 数据结构 | match 沿 use-def 链读、RAUW 沿 use-list 搬 | [第 09 章](09-def-use-chain与use-list.md) |
| `back` 指针的指针 | RAUW 的零分支搬迁靠它 | [第 09 章](09-def-use-chain与use-list.md) |
| walk 与遍历 | driver 用 walk 把所有 op 放入工作表 | [第 10 章](10-遍历IR.md) |
| `use_empty`、`hasOneUse` | match 的前置条件检查 | 第 09、10 章 |
| `OpRewritePattern` | `BufferCastOpFold` 继承它 | [第 14 章](14-matchAndRewrite.md) |
| 两步 match/rewrite 写法 | 从结构上保证先 match 后修改 | 第 14、16 章 |
| `PatternRewriter` | rewrite 里调用 `replaceAllUsesWith` 和 `eraseOp` | 第 14、15 章 |
| RAUW 的三个原子动作 | rewrite 第一步把使用边搬走 | [第 15 章](15-replaceOp-RAUW与erase.md) |
| erase 的安全条件（先 RAUW 再 erase） | rewrite 第二步删 op 前保证 `use_empty` | [第 15 章](15-replaceOp-RAUW与erase.md) |
| driver 作为监听者 | `eraseOp` 触发 `notifyOperationErased`，工作表随之更新 | 第 14、16 章 |
| 工作表的回溯 | 删掉 cast 后上游 op 重新进入工作表，可能触发更多化简 | 第 14、16 章 |
| benefit | `BufferCastOpFold` 的 benefit 是 2（在它的 pattern 集合内） | [第 16 章](16-驱动-工作表与监听者.md) |
| 死代码消除 | 删除产生的死 cast 被 driver 自动清理 | [第 15 章](15-replaceOp-RAUW与erase.md) |
| 不动点收敛 | driver 反复运行，直到 IR 不再变化 | [第 16 章](16-驱动-工作表与监听者.md) |

`BufferCastOpFold` 本身是一条重写规则，由 driver 系统地反复套用，这属于项重写（term rewriting）的做法。发现、变换、清理是任何优化 pass 的标准结构，公共子表达式消除和规范化在工程上都是按这个结构实现的。MLIR 把它实现为 pattern 加 driver 的分工：pattern 描述发现和变换（`matchAndRewrite`），driver 负责清理和调度（工作表、死代码消除、不动点收敛）。有了这个分工，优化规则可以写得很局部，作者只需要描述"这个模式换成什么"，全局的调度交给框架。

## 小结

1. 优化 pass 的标准结构是发现、变换、清理。`BufferCastOpFold` 用 match 发现，用 RAUW 变换，用 erase 清理。
2. match 沿 use-def 链导航：`getDefiningOp` 是 use-def 方向，`hasOneUse` 是 def-use 方向，`getOpOperand` 读 operand 数组。这些都是遍历，不修改图。
3. rewrite 是 RAUW 加 erase：先用 RAUW 保证 `use_empty`，再 erase。
4. `eraseOp` 触发 `notifyOperationErased`，`addOperandsToWorklist` 向上回溯，连带的死代码由 driver 清理。
5. 两种集成方式：显式的 `RewritePatternSet`，用于某个特定 pass 的局部优化；`hasCanonicalizer`，用于通用的规范化。

## 参考文献

- [Aho 2006] Dragon Book，第 8.5 节（局部优化、公共子表达式消除、规范化）、第 9.4 节（死代码消除）。
- [Lattner 2020] Lattner et al. "MLIR"，canonicalization pattern 与 driver 的设计。
- [Baader 1998] Baader & Nipkow. *Term Rewriting and All That*.（重写规则系统化套用的理论基础）
