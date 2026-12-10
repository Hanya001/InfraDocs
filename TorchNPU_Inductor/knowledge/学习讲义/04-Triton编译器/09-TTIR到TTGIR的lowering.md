# 09 TTIR 到 TTGIR 的 lowering

TTIR 是与硬件无关的中间表示，只表达计算的数据流：张量类型写作 `tensor<128xf32>`，不说明这些元素怎样分布到线程上。TTGIR（TritonGPU IR）在张量类型上附加 encoding，也就是 layout，用来说明数据怎样分布到线程块（CTA）内的 warp 和线程的寄存器里。从前者得到后者的是 `ConvertTritonToTritonGPU` pass，它的命令行名是 `convert-triton-to-tritongpu`，定义在 `Passes.td:6`。这个 pass 的输入是不带 encoding 的 TTIR module，输出是所有 `RankedTensorType` 都带有 encoding 的 TTGIR module。

在编译器里，lowering 是中端的主要步骤之一：它把与硬件无关的计算描述翻译成与硬件相关、可以被后端代码生成直接使用的表示。在 Triton 中，这一步翻译的主要内容是数据 layout 的分配与传播。`ConvertTritonToTritonGPU` 做三件事：按编译参数（`numWarps`、`threadsPerWarp`、`numCTAs`）和操作语义，为每个没有 layout 的张量值分配 encoding；在 layout 不一致的地方插入 `ConvertLayoutOp`；改写少数需要特定 layout 的操作。它没有另外实现一套类型推断引擎，而是建立在 MLIR 的 Dialect Conversion（方言转换）框架上：向框架说明哪些操作是合法的，为每类操作注册重写模式（pattern），由框架迭代到所有操作都合法为止。

本章先讲 Dialect Conversion 框架的工作方式和这个 pass 的组成，再讲 layout 的分配、前向传播与后向传播，然后逐类看操作的转换策略、`ConvertLayoutOp` 的插入和正确性检查，最后用两个 kernel 观察 lowering 前后的 IR。TTIR 方言和 TTGIR 的 layout 系统分别见 [06-MLIR基础设施与TTIR](06-MLIR基础设施与TTIR.md) 与 [07-TTGIR设计](07-TTGIR设计.md)。

## lowering 要解决的问题

把这一步 lowering 抽象出来，它是一个类型标注问题（type annotation problem）。输入是一个 TTIR 函数，其中所有 `RankedTensorType` 都没有 encoding，layout 未知；输出是同一个函数，其中所有 `RankedTensorType` 都有确定的 encoding。求解时要满足三条约束：

1. 每个操作对输入和输出的 layout 有要求，例如 `tt.dot` 的输入必须是 `dot_op` layout。
2. 同一个 SSA value 的所有使用必须看到相同的 layout。
3. 尽量减少 `ConvertLayoutOp` 的数量，因为 layout 转换有性能代价。

这个问题本质上是一个类型推断问题，被推断的"类型"是 layout encoding。约束的传播方向有两种：有的顺着数据流从输入传到输出，有的逆着数据流从输出传到输入，所以求解要把前向传播和后向传播结合起来。

layout 推迟到这一步才分配，而不在生成 TTIR 时就确定，有两个原因。第一是决策时机：编译参数（如 `numWarps`）在生成 TTIR 时还没有确定，autotuner 之后可能调整它们，过早分配的 layout 未必合适。第二是关注点：TTIR 由前端（从 Python DSL 生成 TTIR 的过程，见 [08-语义分析与类型系统](08-语义分析与类型系统.md)）产生，前端不应关心 GPU 线程级别的细节；TTIR 表达"计算什么"，layout 表达"数据如何分布到线程"，后者属于 TTGIR 的范围。把 layout 分配放进专门的 lowering pass，是两级 IR 设计带来的关注点分离。两级 IR 的总体设计动机见 [04-编译器导论与Triton全景](04-编译器导论与Triton全景.md)。

## MLIR 的 Dialect Conversion 框架

### 语法导向翻译

经典编译器理论把一种 IR 转换成另一种 IR 的系统方法叫作语法导向翻译（syntax-directed translation，*Engineering a Compiler* 第 5 章）：源 IR 的每条语法规则（产生式）对应一条翻译规则，翻译过程递归地遍历 IR 树，对每个节点应用对应的规则。在 MLIR 里，语法规则就是操作（operation），这套方法的实现框架是 Dialect Conversion，它是 MLIR 的主要基础设施之一。MLIR 中操作、类型、属性的基本概念见 [附录B-MLIR速查](附录B-MLIR速查.md)。

### 三个组件

Dialect Conversion 框架由三个组件构成。

`ConversionTarget`（转换目标）定义哪些操作是合法的（转换后可以保留），哪些是非法的（必须被转换掉）。一个操作在转换后要么被标记为 legal，要么被标记为 illegal。`ConversionTarget` 支持动态合法性（dynamic legality）：一个操作是否合法可以取决于它操作数的类型，而不仅取决于操作的种类。

`TypeConverter`（类型转换器）定义源类型到目标类型的映射规则。它的核心方法是 `convertType(Type)`，返回目标类型。大多数标量类型（如 `i32`、`f32`）的转换是恒等的；对 `RankedTensorType`，转换的主要动作是为没有 encoding 的 tensor 附加一个默认的 encoding。

`RewritePattern`（重写模式）定义每种操作具体怎样被转换。每个 pattern 对应一个 `matchAndRewrite` 方法，它接收原始操作和已经转换过的操作数（adaptor），返回一个新的、类型正确的操作。

### 类型转换的传播

方言转换有一个难题是类型转换的传播。两个操作的操作数类型被转换之后必须保持一致。例如一个 `arith.addf` 的左操作数是 TTIR 类型 `tensor<128xf32>`，右操作数经转换变成了 TTGIR 类型 `tensor<128xf32, #blocked>`，那么左操作数的类型也必须转换成带 encoding 的版本。Dialect Conversion 框架自动处理这种类型不一致：它发现某个值的实际类型与使用处期望的类型不同时，调用 materialization（物化）回调插入一个桥接操作。在 Triton 中，这个桥接操作就是 `ConvertLayoutOp`。

### applyPartialConversion 的执行过程

Triton 的 TTIR → TTGIR lowering 直接调用 MLIR 的 `mlir::applyPartialConversion(module, target, patterns)`。框架按四步工作。

第一步是收集非法操作。框架遍历整个 IR module，对每个操作调用 `ConversionTarget::isLegal(op)` 检查合法性，非法的操作被加入工作队列。

第二步是应用 `RewritePattern`。对工作队列中的每个非法操作，框架尝试匹配已注册的 pattern，匹配成功后调用：

```text
matchAndRewrite(原始Op, Adaptor(已转换的操作数), rewriter)
```

adaptor 的意义在于：rewrite 发生之前，框架已经递归地转换了该操作的所有操作数，adaptor 提供的就是这些已经转换过的操作数，其类型已经经过 `TypeConverter::convertType()` 处理。

第三步是 materialization，也就是插入桥接操作。框架发现某个操作数的实际类型与期望类型不一致时（例如操作数是没有 encoding 的 `tensor<128xf32>`，而期望的是 `tensor<128xf32, #blocked>`），调用通过 `addTargetMaterialization` 注册的回调。Triton 注册的回调是：

```cpp
// 位置：triton/lib/Conversion/TritonToTritonGPU/TritonGPUConversion.cpp
addTargetMaterialization([](OpBuilder &builder, RankedTensorType tensorType,
                            ValueRange inputs, Location loc) {
  auto cast = triton::gpu::ConvertLayoutOp::create(builder, loc, tensorType, inputs);
  return cast.getResult();
});
```

这段代码的含义是：每当需要把一个值转换成目标类型时，就插入一个 `ConvertLayoutOp`。这是 `ConvertLayoutOp` 进入 IR 的两个入口之一，另一个入口是 pattern 内部的显式创建，见后文"ConvertLayoutOp 的两种插入时机"。

第四步是迭代直到不动点。以上过程重复执行，直到没有非法操作需要转换，或者检测到循环依赖导致转换无法继续，此时报错。

### 为什么用部分转换而不是完整转换

Triton 用的是 `applyPartialConversion`（部分转换），而不是 `applyFullConversion`（完整转换）。原因在于 TTIR 中有大量标量操作（如 `arith.addi`、`arith.cmpi`）和指针操作（如 `tt.addptr`），它们在 lowering 前后没有本质区别，始终是合法的；只有涉及 `RankedTensorType` 的操作需要被转换。部分转换对应的正是这个实际需求：不要求转换所有操作，只要求所有 tensor 都有合法的 encoding。

## ConvertTritonToTritonGPU pass 的组成

### 在编译流水线中的位置

```mermaid
flowchart TD
    TTIR["TTIR<br/>无 encoding 的 tensor"] --> Convert["ConvertTritonToTritonGPU<br/>Part 1: 分配 layout<br/>Part 2: 插入 ConvertLayoutOp<br/>Part 3: 转换特定操作"]
    Convert --> Base["TTGIR<br/>所有 tensor 有 encoding"]
    Base --> Coalesce["TritonGPUCoalesce<br/>优化 load/store 的 layout"]
    Base --> Accel["TritonGPUAccelerateMatmul<br/>优化 dot 操作的 layout"]
    Base --> Remove["TritonGPURemoveLayoutConversions<br/>消除冗余的 ConvertLayoutOp"]
    Base --> OptDot["TritonGPUOptimizeDotOperands<br/>融合转置操作"]
    Coalesce --> Final["TTGIR<br/>优化后的 layout"]
    Accel --> Final
    Remove --> Final
    OptDot --> Final
    Final --> Pipeline["Pipeline<br/>软件流水线"]
    Pipeline --> LLVM["TTGIR → LLVM IR<br/>代码生成"]
```

`ConvertTritonToTritonGPU` 接收不带 encoding 的 TTIR，输出每个 tensor 都有 encoding 的 TTGIR，内部分成三部分：分配 layout、插入 `ConvertLayoutOp`、转换特定操作。在这之后，若干 TTGIR 层面的 pass 继续调整 layout：`TritonGPUCoalesce` 优化 load 和 store 的 layout，`TritonGPUAccelerateMatmul` 优化 dot 操作的 layout，`TritonGPURemoveLayoutConversions` 消除不必要的 layout 转换，`TritonGPUOptimizeDotOperands` 融合转置操作。这些 pass 完成之后才进入软件流水线和 TTGIR → LLVM IR 的代码生成。合并访问和 layout 的后续调整见 [11-内存优化](11-内存优化.md)，软件流水线见 [13-软件流水线与Warp-Specialization](13-软件流水线与Warp-Specialization.md)。

### 核心类

| 类 | 位置 | 职责 |
|----|------|------|
| `ConvertTritonToTritonGPU` | `TritonToTritonGPUPass.cpp:722` | 主 pass：组装 TypeConverter、Target、Patterns，调用 `applyPartialConversion` |
| `TritonGPUTypeConverter` | `TritonGPUConversion.cpp:19` | 类型转换器：把没有 encoding 的 tensor 转成带默认 `blocked` encoding 的 tensor |
| `TritonGPUConversionTarget` | `TritonGPUConversion.cpp:65` | 合法性目标：定义哪些操作在转换后是合法的，动态检查所有操作数和结果都有 encoding |
| `GenericOpPattern<Op>` | `TritonToTritonGPUPass.cpp:33` | 通用转换 pattern：对大多数操作只转换操作数的类型，操作的种类不变 |
| `TritonDotPattern` | `TritonToTritonGPUPass.cpp:192` | dot 操作的转换：为输入构造 `dot_op` encoding，为输出构造 `blocked` encoding |
| `RelayoutTritonGPU` | `RelayoutTritonGPU.cpp:86-128` | warp specialization 之后的重新 layout：warp 划分变化后重新分配 layout |

主 pass 在调用 `applyPartialConversion` 之前，把 `numWarps`、`threadsPerWarp`、`numCTAs` 和 `target` 写入 module 属性（`TritonToTritonGPUPass.cpp:756-760`）；调用 `applyPartialConversion` 的位置在 `TritonToTritonGPUPass.cpp:762`。这些都是 pass 的选项，定义在 `Passes.td:25-41`，除上面四个之外还有 `enableSourceRemat`。其中 `--target`（`Passes.td:26`）取 `cuda:80`、`hip:gfx942` 这样的值，它决定后续 pass 的行为。

### 实现策略的三个支点

Triton 的实现策略有三个支点。

1. MLIR 的 Dialect Conversion 框架。Triton 用部分转换机制做迭代式的、由类型驱动的重写，自己不写类型转换的传播逻辑。
2. 由类型驱动的 layout 前向传播。`TritonGPUTypeConverter` 给没有 encoding 的 tensor 自动赋予默认的 `blocked` encoding。
3. 按操作定制的 layout 后向传播。每个操作的 `RewritePattern` 在必要时显式构造特定的 layout，例如 `tt.dot` 的 pattern 为输入构造 `dot_op` encoding；layout 怎样跨操作传播，由 `inferSrcEncoding` 和 `inferDstEncoding` 两个函数推导。

## Layout 的分配与前向传播

### 默认的 blocked encoding

前向传播顺着数据流方向进行：给定操作的输入 layout，推断输出的 layout。对大多数逐元素操作，输出 layout 与输入 layout 相同。

在实现上，前向传播主要发生在 `TritonGPUTypeConverter` 的 `convertType` 方法里。一个 `RankedTensorType` 还没有 encoding 时，`convertType` 为它分配一个默认的 blocked encoding：

```cpp
// 位置：triton/lib/Conversion/TritonToTritonGPU/TritonGPUConversion.cpp, 第28-37行
addConversion([this](RankedTensorType tensorType) -> RankedTensorType {
    if (tensorType.getEncoding())
        return tensorType;  // 已有 encoding，无需转换
    ArrayRef<int64_t> shape = tensorType.getShape();
    triton::gpu::BlockedEncodingAttr encoding =
        getDefaultBlockedEncoding(this->context, shape, this->numWarps,
                                  this->threadsPerWarp, this->numCTAs);
    return tensorType.cloneWithEncoding(encoding);
});
```

默认的 blocked encoding 由 `getDefaultBlockedEncoding` 函数生成：

```cpp
// 位置：triton/lib/Dialect/TritonGPU/IR/Dialect.cpp, 第650-664行
triton::gpu::BlockedEncodingAttr
getDefaultBlockedEncoding(MLIRContext *context, ArrayRef<int64_t> shape,
                          int numWarps, int threadsPerWarp, int numCTAs) {
    int rank = shape.size();
    llvm::SmallVector<unsigned> order(rank);
    std::iota(order.begin(), order.end(), 0);
    llvm::reverse(order.begin(), order.end());  // order = [rank-1, ..., 0]
    llvm::SmallVector<unsigned> sizePerThread(rank, 1);  // 每个 thread 每个维度 1 个元素
    return BlockedEncodingAttr::get(context, shape, sizePerThread,
                                     order, numWarps, threadsPerWarp, numCTAs);
}
```

这个函数的行号有两处记录：代码注释标注的范围是第 650-664 行，后文函数表中记的是第 653 行。

默认 blocked encoding 有三个关键属性。

- `sizePerThread = [1, 1, ..., 1]`：每个线程在每个维度上只持有一个元素，这是最简单的分配。
- `order = [rank-1, ..., 0]`：内存访问顺序与维度顺序相反，保证最内层维度的连续性。
- `threadsPerWarp` 和 `warpsPerCTA` 由 shape 自动推导，通过 `BlockedEncodingAttr::get` 的带 shape 参数的版本自动计算。

### 前向传播的规则

不同操作的输出 layout 按下面的伪代码从输入 layout 推出：

```text
function forward_propagate(op, input_layouts):
    if op has trait SameOperandsAndResultEncoding:
        return input_layouts[0]    // 输出 = 第一个输入的 layout
    elif op is ReduceOp:
        // 规约操作：去除被规约维度的 layout 信息
        return drop_dimension(input_layouts[0], axis)
    elif op is ExpandDimsOp:
        // 扩展维度：在指定位置插入 size=1 的维度
        return insert_dimension(input_layouts[0], axis)
    elif op is TransOp:
        // 转置：重排 layout 的各维度
        return permute_layout(input_layouts[0], order)
    else:
        return input_layouts[0]    // 默认：保持相同
```

对应的实现函数是 `inferDstEncoding(op, srcEncoding)`：给定操作的输入 encoding，推断操作的输出 encoding。

## Layout 的后向传播

后向传播逆着数据流方向进行：给定某个操作的输出 layout 约束，反向推断输入需要的 layout。有些操作对 layout 有硬性要求，例如 `tt.dot` 需要输入是 `dot_op` layout，这些要求从操作本身向后传播到它的输入。

```text
function backward_propagate(root, desired_layout):
    queue = [(root, desired_layout)]
    while queue not empty:
        (operand, layout) = queue.pop()
        if operand.layout == layout:
            continue  // 已经满足，停止传播
        set_layout(operand, layout)  // 冲突则失败
        def_op = operand.defining_op()
        if def_op is IfOp:
            // 控制流：传播到 then/else 分支的 yield 操作数
            queue.push((then_yield_input, layout))
            queue.push((else_yield_input, layout))
        elif def_op is ConvertLayoutOp and is_free_convert:
            // 无代价转换：跳过，继续向前传播
            queue.push((convert_op.input, layout))
        elif canUseResultEncoding(def_op, layout):
            // 该 op 可以接受这个 layout 作为输出，停止
            continue
        else:
            // 需要该 op 的输入也转换
            for operand in def_op.operands:
                src_layout = inferSrcEncoding(def_op, layout)
                queue.push((operand, src_layout))
```

伪代码对四类情况分别处理。值由 `IfOp` 定义时，目标 layout 传给 then 分支和 else 分支的 yield 操作数。值由一个没有代价的 `ConvertLayoutOp` 定义时，跳过它，继续向它的输入传播。定义该值的操作可以直接以目标 layout 作为输出（`canUseResultEncoding` 返回 true）时，传播停止。其余情况下，用 `inferSrcEncoding` 由目标输出 layout 算出该操作各输入需要的 layout，继续传播。

后向传播的核心实现是 `getConvertBackwardSlice` 函数：

```cpp
// 位置：triton/lib/Dialect/TritonGPU/Transforms/Utility.cpp, 第890-999行
LogicalResult getConvertBackwardSlice(
    OpOperand &root, SetVector<Value> &slice, Attribute rootEncoding,
    DenseMap<Value, Attribute> &layout,
    std::function<bool(Operation *)> stopPropagation,
    std::function<Value(OpOperand &, Attribute)> getExistingConversion);
```

这个函数从一个根操作数出发，按广度优先的顺序沿着 use-def 链逆向遍历，收集所有需要改变 layout 的 `Value`（存入 `slice`），并为每个 `Value` 记录目标 layout（存入 `layout` map）。遍历在四种情况下停止：

1. 某个值的当前 layout 已经等于目标 layout。
2. 遇到 `canUseResultEncoding` 返回 true 的操作，该操作本身可以直接产生目标 layout 的输出。
3. `stopPropagation` 回调返回 true。
4. 遇到 `scf::ForOp`、`scf::WhileOp` 等结构化控制流，当前实现在这种情况下会失败。

### Layout 传播涉及的五个函数

| 函数 | 位置 | 方向 | 职责 |
|------|------|------|------|
| `inferDstEncoding(op, srcEncoding)` | `Utility.cpp:612` | 前向 | 给定操作的输入 encoding，推断操作的输出 encoding |
| `inferSrcEncoding(op, dstEncoding)` | `Utility.cpp:574` | 后向 | 给定操作的期望输出 encoding，推断操作的输入需要的 encoding |
| `canUseResultEncoding(op, targetEncoding)` | `Utility.cpp:661` | 后向 | 判断操作能否直接用给定的 encoding 作为输出，不再进一步传播 |
| `getConvertBackwardSlice(root, slice, encoding, layout)` | `Utility.cpp:890` | 后向 | 从根操作数沿 use-def 链逆向收集需要 layout 转换的 value |
| `getDefaultBlockedEncoding(context, shape, numWarps, threadsPerWarp, numCTAs)` | `Dialect.cpp:653` | 前向 | 生成默认的 blocked encoding |

## 前向与后向的不动点迭代

在实际的 lowering 中，前向传播和后向传播不是先后执行的两个独立阶段，而是通过 `applyPartialConversion` 框架隐式地交替进行，构成不动点迭代（fixed-point iteration）：

```text
repeat:
    foreach illegal_op in IR:
        if pattern matches(illegal_op):
            rewrite(illegal_op)
            forward_propagate(result types)  // 通过 TypeConverter
            materialize(mismatched types)     // 插入 ConvertLayoutOp
until no illegal ops remain
```

这个迭代过程是 MLIR Dialect Conversion 框架内置的，Triton 只需要注册好 `Target`、`TypeConverter` 和 `Patterns`。

三部分的复杂度如下。

- 前向传播是 O(|Ops|)，每个操作的 layout 在 TypeConverter 中以 O(1) 确定。
- 后向传播最坏是 O(|Values| * |Ops|)，因为每个值的 layout 冲突可能导致回溯遍历；由于有 `stopPropagation` 条件，传播路径通常很短。
- 不动点迭代每次至少消除一个非法操作，因此最多 O(|Ops|^2) 次迭代；实际中通常在 2-3 次迭代内收敛。

上面的伪代码是对实际算法的简化。Triton 实际的 layout 推导比这里的描述更复杂，`RemoveLayoutConversions` 等后续 pass 里还有进一步的 layout 优化逻辑（例如按代价模型选择 layout）；这些内容没有在本章依据源码展开。

## ConvertLayoutOp 的两种插入时机

`ConvertLayoutOp` 在两种情况下被插入。

**第一种：TypeConverter 的 target materialization。** Dialect Conversion 框架检测到某个操作数的实际类型与期望类型不一致时（例如期望 `tensor<..., #blocked>`，实际是 `tensor<..., #dot_op>`），调用 `addTargetMaterialization` 注册的回调，回调创建一个 `ConvertLayoutOp`。这段代码在 `TritonGPUConversion.cpp:54-59`，就是前文"applyPartialConversion 的执行过程"里列出的那段。

**第二种：pattern 内部显式创建。** 有些 pattern（如 `TritonDotPattern`）在 rewrite 过程中直接调用 `ConvertLayoutOp::create`：

```cpp
// TritonToTritonGPUPass.cpp:240-244
if (!mlir::isa<triton::gpu::DotOperandEncodingAttr>(aEncoding)) {
    Attribute encoding = triton::gpu::DotOperandEncodingAttr::get(
        getContext(), 0, dEncoding, aEltType);
    auto dstType = aType.cloneWithEncoding(encoding);
    a = triton::gpu::ConvertLayoutOp::create(rewriter, a.getLoc(), dstType, a);
}
```

这段代码处理 dot 的输入 a：a 的 encoding 不是 `DotOperandEncodingAttr` 时，构造一个 `DotOperandEncodingAttr`，用 `aType.cloneWithEncoding(encoding)` 得到带这个 encoding 的新类型 `dstType`，然后创建 `ConvertLayoutOp`，把 a 转换成 `dstType`。变量 `a` 被赋成转换后的结果，后面的 dot 操作使用的是转换之后的 a。

pattern 内部创建的 `ConvertLayoutOp` 属于 `TritonGPUDialect` 中的合法操作，不会被再次转换。

## 各类操作的转换策略

### 转换 pattern 的继承关系

所有转换 pattern 都继承 MLIR 的 `OpConversionPattern<OpT>`。它声明 `matchAndRewrite(OpT, Adaptor, Rewriter)`，并提供受保护的 `getTypeConverter()`。`TritonToTritonGPUPass.cpp` 里的 pattern 分成两类：`GenericOpPattern<OpT>` 用同一段逻辑处理大多数操作，其余的是为特定操作手写的 pattern。下面的图只画继承关系，每个子类的 `matchAndRewrite` 处理的是与类名对应的操作（`TritonDotPattern` 处理 `DotOp`，`SCFForPattern` 处理 `ForOp`，以此类推）。

```mermaid
classDiagram
    class OpConversionPattern~OpT~ {
        +matchAndRewrite(OpT, Adaptor, Rewriter) LogicalResult
        #getTypeConverter() TypeConverter
    }
    class GenericOpPattern~OpT~
    class TritonDotPattern
    class TritonReducePattern
    class TritonExpandDimsPattern
    class TritonBroadcastPattern
    class TritonCatPattern
    class TritonTransPattern
    class TritonSplitPattern
    class SCFForPattern
    class SCFIfPattern
    class SCFWhilePattern
    class ArithConstantPattern
    OpConversionPattern <|-- GenericOpPattern
    OpConversionPattern <|-- TritonDotPattern
    OpConversionPattern <|-- TritonReducePattern
    OpConversionPattern <|-- TritonExpandDimsPattern
    OpConversionPattern <|-- TritonBroadcastPattern
    OpConversionPattern <|-- TritonCatPattern
    OpConversionPattern <|-- TritonTransPattern
    OpConversionPattern <|-- TritonSplitPattern
    OpConversionPattern <|-- SCFForPattern
    OpConversionPattern <|-- SCFIfPattern
    OpConversionPattern <|-- SCFWhilePattern
    OpConversionPattern <|-- ArithConstantPattern
```

### 逐元素操作（arith、math）

逐元素操作带有 `SameOperandsAndResultEncoding` trait，输入和输出的 encoding 必须相同。它们由 `GenericOpPattern` 直接替换，类型转换由 TypeConverter 完成。以 `arith.addf` 为例：

```text
// Before lowering (TTIR):
%0 = tt.make_range ... : tensor<128xi32>
%1 = tt.splat %x : tensor<128xf32>
%2 = arith.sitofp %0 : tensor<128xf32>    // 无 encoding
%3 = arith.addf %1, %2 : tensor<128xf32>  // 无 encoding

// After lowering (TTGIR):
%0 = tt.make_range ... : tensor<128xi32, #blocked>
%1 = tt.splat %x : tensor<128xf32, #blocked>
%2 = arith.sitofp %0 : tensor<128xf32, #blocked>
%3 = arith.addf %1, %2 : tensor<128xf32, #blocked>
```

### tt.dot

`tt.dot` 的转换在各类操作里步骤最多。`TritonDotPattern` 做四件事：

1. 为输出构造 `blocked` encoding，具体参数根据 shape、`numWarps` 等计算。
2. 为输入 A 构造 `dot_op<opIdx=0>` encoding。
3. 为输入 B 构造 `dot_op<opIdx=1>` encoding。
4. 插入 2-3 个 `ConvertLayoutOp`，把输入和累加器转换到所需的 layout。

转换过程见 `TritonToTritonGPUPass.cpp:192-261`。

```text
// Before lowering (TTIR):
%c = tt.splat %zero : tensor<128x64xf32>
%a = ... : tensor<128x256xf32>
%b = ... : tensor<256x64xf32>
%d = tt.dot %a, %b, %c : tensor<128x64xf32>

// After lowering (TTGIR):
%c_enc = tt.splat %zero : tensor<128x64xf32, #blocked>
%a_enc = ... : tensor<128x256xf32, #blocked>
%b_enc = ... : tensor<256x64xf32, #blocked>
%a_dot = ttg.convert_layout %a_enc : tensor<128x256xf32, #dot_op<0>>
%b_dot = ttg.convert_layout %b_enc : tensor<256x64xf32, #dot_op<1>>
%c_blocked = ttg.convert_layout %c_enc : tensor<128x64xf32, #blocked<{sizePerThread=[2,2], ...}>>
%d = tt.dot %a_dot, %b_dot, %c_blocked : tensor<128x64xf32, #blocked<{sizePerThread=[2,2], ...}>>
```

dot 输出 layout 中每个线程持有多少个元素，由下面的规则决定（`TritonToTritonGPUPass.cpp` 第 206-218 行）：

- 元素总数 >= 4 * numWarps * threadsPerWarp 时，最后两维的 `sizePerThread` 至少为 2。
- 元素总数 >= 16 * numWarps * threadsPerWarp 时，最后两维的 `sizePerThread` 至少为 4。
- 不能超过对应维度的 shape 大小。

这样每个线程分到的工作量不至于太少，避免线程闲置。

### tt.reduce

`TritonReducePattern` 不改变操作的种类。它通过 `tt::ReduceOp::create` 创建新的 ReduceOp，新操作的 region 用 `cloneRegionBefore` 复制过来。输出 layout 的推断在后续的 `RemoveLayoutConversions` pass 中完成。

### tt.expand_dims

`TritonExpandDimsPattern`（`TritonToTritonGPUPass.cpp:134-190`）除了添加维度，还要做三件事：

1. 在 encoding 的 `sizePerThread`、`threadsPerWarp`、`warpsPerCTA` 数组的指定位置插入 1。
2. 更新 order 和 CGA layout。
3. 为输入插入 `SliceEncodingAttr`，把 `axis` 维度的 `SliceEncodingAttr` 应用于输入。

```text
// slice encoding 的作用：
//   原始: tensor<128xf32, #blocked>
//   操作: tt.expand_dims %x, axis=0
//   新输入 encoding: #slice<dim=0, parent=#blocked<128x1>>
//   新输出 encoding: #blocked<1x128>
```

### tt.cat

`TritonCatPattern`（`TritonToTritonGPUPass.cpp:263-305`）要处理一个特殊情况：拼接会改变元素总数。`sizePerThread` 要用 `nextPowOf2` 向上取整，保证每个线程持有的元素总数是 2 的幂，这是 Triton 对 tensor 大小的约束。

### 控制流操作（scf::ForOp、IfOp、WhileOp）

控制流操作的转换比数据流操作复杂，因为要处理区域的类型转换。以 `scf::ForOp` 为例（`SCFForPattern`，`TritonToTritonGPUPass.cpp:540-580`）：

1. 克隆操作，但不克隆 region。
2. 把原始 region inline 到新操作中。
3. 调用 `rewriter.convertRegionTypes()` 转换区域内的所有类型。
4. 更新操作数和结果的类型。

这个过程中，`convertRegionTypes` 会自动为区域入口的 block argument 插入必要的 `ConvertLayoutOp`。

### tt.load 和 tt.store

在 `ConvertTritonToTritonGPU` pass 中，`tt.load` 和 `tt.store` 由 `GenericOpPattern` 处理：操作的种类不变，仍是 `tt.load` 和 `tt.store`，只是操作数的 tensor type 被赋予了 encoding。把 `tt.load` 变成 `ttg.local_load`、`ttg.async_copy_global_to_local` 这类硬件感知操作的转换，发生在后续的 pipeline pass（如 `TritonGPUPipeline`）里，不属于 TTIR → TTGIR 的 lowering。

```text
TTIR:        tt.load %ptr, %mask       // 无 encoding
    ↓ ConvertTritonToTritonGPU
TTGIR:       tt.load %ptr, %mask       // 有 #blocked encoding
    ↓ TritonGPUPipeline
TTGIR:       ttg.async_copy_global_to_local %ptr, %alloc
             ttg.async_wait %token
             ttg.local_load %alloc
```

`TritonGPUPipeline` 的内容见 [13-软件流水线与Warp-Specialization](13-软件流水线与Warp-Specialization.md)。

## 合法性检查与正确性保障

lowering 过程中要维护四条不变量：

1. 类型一致性：所有 `RankedTensorType` 都携带 encoding，不能留在 TTIR 的无 encoding 状态。
2. 操作合法性：每个操作的操作数 layout 必须满足该操作的要求，例如 `tt.dot` 要求 `dot_op` encoding。
3. SSA 值一致性：同一个 SSA value 的所有使用必须看到相同的类型，包括 encoding。
4. 函数边界一致性：FuncOp 的参数和返回值类型必须全部转换完成。

这些不变量由三层机制保障：`ConversionTarget` 的合法性检查确保每个操作的操作数和结果都有合法的 encoding；`TypeConverter` 确保所有 `RankedTensorType` 都被赋予 encoding；Verifier 在构造 IR 和 dump IR 时验证 layout 的内部一致性。

### TritonGPUConversionTarget 的合法性检查

`TritonGPUConversionTarget::isDynamicallyLegal`（`TritonGPUConversion.cpp:102-112`）对每个操作检查两点：所有 region 中的所有类型经 TypeConverter 转换后是合法的；所有操作数和结果的类型经 TypeConverter 转换后是合法的。只要有任何一个操作数或结果是未带 encoding 的 `RankedTensorType`，该操作就是非法的，必须被 rewrite。

`TritonGPUConversionTarget` 的构造函数对 `tt.dot` 另有一条合法性检查（`TritonGPUConversion.cpp:81-90`）：

```cpp
addDynamicallyLegalOp<triton::DotOp>([](triton::DotOp dotOp) -> bool {
    Attribute aEncoding = cast<RankedTensorType>(dotOp.getA().getType()).getEncoding();
    Attribute bEncoding = cast<RankedTensorType>(dotOp.getB().getType()).getEncoding();
    if (aEncoding && isa<triton::gpu::DotOperandEncodingAttr>(aEncoding) &&
        bEncoding && isa<triton::gpu::DotOperandEncodingAttr>(bEncoding))
        return true;
    return false;
});
```

也就是说，`tt.dot` 只有在输入 A 和 B 都使用 `DotOperandEncodingAttr` 时才合法。输入是普通的 `blocked` encoding 或其他 encoding 时，`tt.dot` 被标记为非法，触发 `TritonDotPattern` 重写。

对函数边界也有检查：

```cpp
addDynamicallyLegalOp<triton::FuncOp>([](triton::FuncOp funcOp) -> bool {
    auto check = [](auto types) {
        return llvm::all_of(types, [](auto type) {
            auto tensor = dyn_cast<RankedTensorType>(type);
            return !tensor || tensor.getEncoding();
        });
    };
    return check(funcOp.getArgumentTypes()) && check(funcOp.getResultTypes());
});
```

函数参数和返回值中的所有 `RankedTensorType` 都必须有 encoding。

### Verifier

每个 TTGIR 操作和类型都有对应的 verifier（验证器），在 MLIR 构造操作和 dump IR 时自动执行。与本章相关的有三个。

- `BlockedEncodingAttr::verify()`（`Dialect.cpp:629-648`）验证 sizePerThread、threadsPerWarp、warpsPerCTA、order 和 CGA layout 的维度是否一致。
- `DotOperandEncodingAttr::verify()` 验证 opIdx 是 0 或 1，opIdx=0 的 layout 按 K 维连续，opIdx=1 的 layout 按非 K 维连续。
- 每个 TTGIR 操作的 verifier 检查该操作在 `.td` 文件中指定的类型约束和形状约束。

### Layout 不兼容时的处理

lowering 中 layout 无法匹配时，有四种处理机制：

1. pattern 返回 `failure()`。例如 `TritonExpandDimsPattern` 在输入没有 encoding 时返回 `failure()`（`TritonToTritonGPUPass.cpp` 第 146 行）。
2. `inferSrcEncoding` 或 `inferDstEncoding` 返回空，表示传播失败，调用方检测到空值后失败。
3. Dialect Conversion 框架检测死锁。没有 pattern 可以匹配某个非法操作时，框架报告错误。
4. Verifier 检测到格式错误。IR 构造后立即验证，layout 不兼容会触发断言。

## 示例：逐元素 kernel 的 IR 转换

下面用一个逐元素相加的 kernel 观察 lowering 前后的 IR。

```python
import triton
import triton.language as tl

@triton.jit
def simple_kernel(x_ptr, y_ptr, output_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)
```

### 转换前的 TTIR（简化版）

```text
module {
  tt.func @simple_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>,
                         %arg2: !tt.ptr<f32>, %arg3: i32) {
    %c32_i32 = arith.constant 32 : i32
    %c0_i32 = arith.constant 0 : i32

    // program_id 和 offsets 计算
    %pid = tt.get_program_id x : i32
    %block_start = arith.muli %pid, %c32_i32 : i32
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %offsets = arith.addi %block_start, %0 : tensor<32xi32>

    // mask 生成
    %1 = tt.splat %arg3 : i32 -> tensor<32xi32>
    %mask = arith.cmpi slt, %offsets, %1 : tensor<32xi1>

    // load x 和 y
    %x_ptr = tt.splat %arg0 : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %x_add = tt.addptr %x_ptr, %offsets : tensor<32x!tt.ptr<f32>>
    %x = tt.load %x_add, %mask : tensor<32xf32>

    %y_ptr = tt.splat %arg1 : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %y_add = tt.addptr %y_ptr, %offsets : tensor<32x!tt.ptr<f32>>
    %y = tt.load %y_add, %mask : tensor<32xf32>

    // 计算和存储
    %output = arith.addf %x, %y : tensor<32xf32>
    %out_ptr = tt.splat %arg2 : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %out_add = tt.addptr %out_ptr, %offsets : tensor<32x!tt.ptr<f32>>
    tt.store %out_add, %output, %mask : tensor<32xf32>
    tt.return
  }
}
```

这里所有 `tensor<32xf32>` 和 `tensor<32xi32>` 都没有 encoding。

### 转换后的 TTGIR（简化版）

```text
module attributes {ttg.num-warps = 4, ttg.threads-per-warp = 32, ttg.num-ctas = 1} {
  tt.func @simple_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>,
                         %arg2: !tt.ptr<f32>, %arg3: i32) {
    %c32_i32 = arith.constant 32 : i32
    %c0_i32 = arith.constant 0 : i32

    // program_id -- 标量操作，类型未变
    %pid = tt.get_program_id x : i32
    %block_start = arith.muli %pid, %c32_i32 : i32
    %0 = tt.make_range ... : tensor<32xi32, #blocked{sizePerThread=[1],
           threadsPerWarp=[32], warpsPerCTA=[4], order=[0]}>
    %offsets = arith.addi %block_start, %0 : tensor<32xi32, #blocked>

    // mask -- splat 传播了 encoding
    %1 = tt.splat %arg3 : i32 -> tensor<32xi32, #blocked>
    %mask = arith.cmpi slt, %offsets, %1 : tensor<32xi1, #blocked>

    // load -- 操作数类型带 encoding，结果也一样
    %x_ptr = tt.splat %arg0 : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #blocked>
    %x_add = tt.addptr %x_ptr, %offsets : tensor<32x!tt.ptr<f32>, #blocked>
    %x = tt.load %x_add, %mask : tensor<32xf32, #blocked>

    %y_ptr = tt.splat %arg1 : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #blocked>
    %y_add = tt.addptr %y_ptr, %offsets : tensor<32x!tt.ptr<f32>, #blocked>
    %y = tt.load %y_add, %mask : tensor<32xf32, #blocked>

    // addf -- SameOperandsAndResultEncoding，所有操作数和结果都是 #blocked
    %output = arith.addf %x, %y : tensor<32xf32, #blocked>

    %out_ptr = tt.splat %arg2 : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #blocked>
    %out_add = tt.addptr %out_ptr, %offsets : tensor<32x!tt.ptr<f32>, #blocked>
    tt.store %out_add, %output, %mask : tensor<32xf32, #blocked>
    tt.return
  }
}
```

前后对比有四处变化：

1. module 级别多了 `ttg.num-warps`、`ttg.threads-per-warp`、`ttg.num-ctas` 三个属性。
2. 每个 `tensor<32xf32>` 都带上了 `#blocked{...}` encoding，这是 `TritonGPUTypeConverter` 做的。
3. 标量值（`i32`、`!tt.ptr<f32>`）保持不变，这是 TypeConverter 的恒等规则。
4. 不需要任何 `ConvertLayoutOp`，因为所有操作都是逐元素操作，遵循 `SameOperandsAndResultEncoding`。

## 示例：带 tt.dot 的 kernel

再看一个包含矩阵乘法的 kernel：

```python
@triton.jit
def matmul_kernel(A, B, C, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                  BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        a = tl.load(A + offs_m[:, None] * K + offs_k[None, :])
        b = tl.load(B + offs_k[:, None] * N + offs_n[None, :])
        acc += tl.dot(a, b)
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc)
```

lowering 过程分两步。

1. 所有 load、splat、arange 得到的 tensor 被赋予 `#blocked` encoding。
2. `tt.dot` 的 pattern 被触发：
   - 输出被赋予为 dot 定制的 `#blocked` encoding。`TritonDotPattern` 创建 `BlockedEncodingAttr` 时，`sizePerThread` 根据总元素数动态计算：达到 4 倍阈值设为 2，达到 16 倍阈值设为 4。
   - 输入 a 被一个 `ConvertLayoutOp` 从 `#blocked` 转成 `#dot_op<opIdx=0>`。
   - 输入 b 被一个 `ConvertLayoutOp` 从 `#blocked` 转成 `#dot_op<opIdx=1>`。
   - 累加器 acc 被一个 `ConvertLayoutOp` 从 `#blocked` 转成 dot 输出的 `#blocked` encoding。

得到的 IR 片段如下：

```text
  // 在循环体内：
  %a_blocked = tt.load %a_ptrs ... : tensor<128x64xf32, #blocked>
  %b_blocked = tt.load %b_ptrs ... : tensor<64x64xf32, #blocked>

  // 通过 ConvertLayoutOp 转换到 dot 操作需要的 layout
  %a_dot = ttg.convert_layout %a_blocked :
           tensor<128x64xf32, #blocked> -> tensor<128x64xf32, #dot_op<opIdx=0>>
  %b_dot = ttg.convert_layout %b_blocked :
           tensor<64x64xf32, #blocked> -> tensor<64x64xf32, #dot_op<opIdx=1>>
  %acc_dot = ttg.convert_layout %acc_blocked :
             tensor<128x64xf32, #blocked> -> tensor<128x64xf32, #blocked<{sizePerThread=[2,2], ...}>>

  %acc_new = tt.dot %a_dot, %b_dot, %acc_dot :
             tensor<128x64xf32, #blocked<{sizePerThread=[2,2], ...}>>

  // 通过 ConvertLayoutOp 转回 blocked encoding
  %acc_blocked = ttg.convert_layout %acc_new :
                 tensor<128x64xf32, #blocked<{sizePerThread=[2,2], ...}>> -> tensor<128x64xf32, #blocked>
```

dot 的输出使用的是按参数定制的 `BlockedEncodingAttr`，不是 `NvidiaMmaEncodingAttr`。`TritonDotPattern`（`TritonToTritonGPUPass.cpp` 第 223-226 行）为 dot 输出创建 `BlockedEncodingAttr`，其中的 `sizePerThread` 根据元素总数调整：元素总数达到 4 * numWarps * threadsPerWarp 时设为 `[2,2]`，达到 16 倍时设为 `[4,4]`。IR 里的 `#blocked<{sizePerThread=[2,2], ...}>` 表示的就是这种 encoding。后续的 `RemoveLayoutConversions` pass 会合并或消除这些显式的 `ConvertLayoutOp`，并在必要时生成实际的共享内存重排代码。

## 为什么 Triton 不用 MLIR 的 gpu 方言

MLIR 标准方言里有一个 `gpu` 方言，提供 `gpu.launch`、`gpu.block_id` 等操作。Triton 没有直接使用它，而是定义了一整套自己的方言（TTIR、TTGIR 和各种 Transform），原因有三个。

- `gpu` 方言缺少 tile 抽象。`gpu` 方言是线程级别的抽象，与 CUDA 编程模型对齐；Triton 的基本抽象在 tile 这一级，一个线程块内的线程协作处理一块数据，单个线程的概念被隐藏起来。
- layout 是 Triton 类型系统里的一等成员。Triton 把数据 layout 编码成 IR type 上的 attribute，这是它做编译优化的基础，标准 `gpu` 方言没有对应的概念。
- pass 流水线需要定制。Triton 在 lowering 过程中要插入大量自定义 pass（coalescing、pipelining、prefetch、warp specialization），它们都与 Triton 特有的 layout 系统深度绑定，无法基于标准 `gpu` 方言实现。

## Triton 概念与 CUDA 编程模型的对应关系

| Triton 概念 | CUDA 概念 | 在 lowering 中的体现 |
|-------------|----------|---------------------|
| `numWarps` | 每个 thread block 中的 warp 数量 | `TritonGPUTypeConverter` 的构造参数 |
| `threadsPerWarp` | 每个 warp 的线程数（通常 32） | 同上 |
| `numCTAs` | CGA（Cooperative Grid Array）中的 CTA 数量 | 同上 |
| `blocked` encoding | 数据在寄存器文件中的分布 | TypeConverter 的默认 encoding |
| `dot_op` encoding | MMA（Tensor Core）指令的操作数布局 | `TritonDotPattern` 显式构造 |
| `ConvertLayoutOp` | 线程间的数据重排（shuffle + shared memory） | Materialization 回调自动插入 |

## tile 编程模型在 lowering 中的三处体现

Triton 以 tile 而不是线程作为基本编程单元，这一点在 lowering 中有三处体现。

- layout 表达的是从 tile 到 thread 的映射。`BlockedEncodingAttr` 描述一个 tile 内的数据怎样分布到 warp 和线程。在 TTIR 中用户看到的是 tile 级别的操作；lowering 之后，这些操作被标注上数据怎样分布在寄存器文件中。
- 默认每个线程一个元素。`getDefaultBlockedEncoding` 给每个线程在每个维度分配 1 个元素，这是最简单的 tile 分解；后续的 coalescing、optimize-dot-operands 等 pass 可以根据需要调整。
- dot 需要单独处理。dot 需要的 `dot_op` encoding 是针对 Tensor Core 的 MMA 指令的操作数布局，与逐元素操作的 `blocked` encoding 在数据排列上不同。

## 通用 pattern 与手工 pattern 的分工

Triton 的 lowering 里有两类 pattern。通用 pattern（`GenericOpPattern`）占大多数，它们机械化地转换类型。手工 pattern 针对的是 `tt.dot`、`tt.expand_dims`、`tt.cat`、`tt.reduce`、`tt.join`、`tt.split` 等需要特殊 layout 处理的操作。

这样分工是因为大多数操作的 layout 需求很简单，输入和输出的 layout 相同，用通用 pattern 就够了；少数操作需要特殊处理，手写 pattern 能提供最大的灵活性。如果追求完全自动化，例如基于操作的语义自动推导 layout，pattern 的代码量会减少，但会引入复杂的自动推导逻辑，而且难以处理硬件特有的优化，例如 Tensor Core 的 `dot_op` layout。

## 基于 MLIR Dialect Conversion 框架的四个好处

1. 代码复用：不需要自己实现类型转换的传播逻辑，MLIR 框架自动处理。
2. 可扩展性：新增一个操作的转换只需要添加一个 pattern，不影响其他 pattern。
3. 可组合性：多个方言的 pattern 可以共存，框架自动处理它们之间的依赖。
4. 调试支持：MLIR 提供 `--debug-only=dialect-conversion` 这样的调试 flag。

## layout 系统与硬件可移植性

layout 系统是 Triton 硬件可移植性的基础。在 NVIDIA、AMD、Ascend 等不同的 GPU 架构上：

- 相同的 `blocked` encoding 有不同的底层实现：在 NVIDIA 上映射到寄存器文件的线程局部访问，AMD 上类似。
- `dot` 的 encoding 由各后端自己实现：NVIDIA 使用 `NvidiaMmaEncodingAttr`（Tensor Core），AMD 使用 `AMDMfmaEncodingAttr` 或 `AMDWmmaEncodingAttr`。
- `convert-triton-to-tritongpu` pass 的 `target` 参数决定后续 pass 的行为，即 `Passes.td:26` 中的 `--target` 选项，取值如 `cuda:80`、`hip:gfx942`。

`triton-ascend` 在这一步是否另有 layout 类型和转换规则，这里没有经过源码确认的内容。

## 小结

TTIR → TTGIR 的 lowering 是一个类型标注问题：给每个 `RankedTensorType` 确定 encoding，同时满足各操作对 layout 的要求，并尽量少插入 `ConvertLayoutOp`。求解过程由 MLIR 的 Dialect Conversion 框架驱动。前向传播由 `TritonGPUTypeConverter` 完成，它在做类型转换时给没有 encoding 的 tensor 分配默认的 `blocked` encoding；后向传播由各操作的 pattern 控制，`tt.dot` 这类操作在 pattern 里显式构造特定的 layout。框架迭代到没有非法操作为止。

`ConvertLayoutOp` 有两个来源：框架在类型不连续处调用 materialization 回调插入，以及 pattern 在内部显式创建。后续的 `RemoveLayoutConversions` 等 pass 负责优化这些转换。`tt.load` 和 `tt.store` 在这一步只是被补上 encoding，变成 `ttg.local_load`、`ttg.async_copy_global_to_local` 等操作是后续 pipeline pass 的工作。

## 延伸阅读

| 材料 | 内容 |
|------|------|
| MLIR 官方文档 [Dialect Conversion](https://mlir.llvm.org/docs/DialectConversion/) | PartialConversion 与 FullConversion 的区别和配置 |
| *Engineering a Compiler* 第 5 章 Syntax-Directed Translation | 把 lowering 看作语法导向翻译的理论框架 |
| Triton 论文（Tillet et al., 2019）第 4 节 The Triton Intermediate Representation | 两级 IR 设计的最初动机 |
| `triton/lib/Conversion/TritonToTritonGPU/TritonToTritonGPUPass.cpp` | 完整的 lowering pass 实现 |
| `triton/lib/Dialect/TritonGPU/Transforms/Utility.cpp` | `getConvertBackwardSlice` 和 `inferSrcEncoding`、`inferDstEncoding` 函数 |

