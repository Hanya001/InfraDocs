# 02 Linalg 方言与变换

Linalg 方言（Linalg dialect）是 MLIR 结构化代码生成的入口。在它之前，TF、TFLite、Torch、MHLO、TOSA 这些方言负责表达原始的机器学习程序；从 Linalg 开始，编译器对程序做一系列变换，让它逐步贴合目标硬件。这一层的输入是上层送来的张量程序；经过分块（tiling）、融合（fusion）、分配（distribution）和向量化（vectorization）之后，输出的是划分出来的小规模子问题，交给 Vector 方言做下一步的代码生成。

本章先说明 Linalg 方言要处理的问题和设计上的取舍，再讲结构化 op 的统一 IR 结构和 `linalg.generic` 的语法，然后逐个讨论分块、融合、分配、向量化四类变换以及转换到循环，最后解释为什么 linalg op 能让循环融合变成仿射映射的求逆与复合。

## Linalg 要处理的问题

### 机器学习算子的几类计算模式

机器学习尤其是深度学习有着非常规整的计算模式，模型内部通常是一些基础模块的重复堆叠。

这些基础模块里有很多算子负责计算，例如矩阵乘（matmul）和卷积（convolution）。这两者按朴素定义写出来，都是内含乘加（multiply-accumulation）运算的完美嵌套循环（perfect loop nest），本质上都是规约（reduction）的一种。模型里也常见更简单直接的规约，例如求一个张量中的最大值、最小值或平均值。除了规约，另一类结构性更好、也更轻量、容易处理的计算算子是逐元素算子（elementwise operation）。

计算只是产生张量的一种方式。模型里还有 broadcast、转置（transpose）、concatenate 等纯粹的数据搬运算子，它们搬移张量元素的方式符合仿射变换（[affine transformation](https://eli.thegreenplace.net/2018/affine-transformations/)）。某些模型里还会出现更复杂的数据搬移方式，例如 gather、scatter、topK，这些算子搬移张量元素的方式不符合仿射变换，更不规则，也更难处理。

### 硬件对代码生成的要求

通用可编程的 CPU 和 GPU 采用的都是 tiled-based 架构，通过多级的内存缓存系统向 SIMD/SIMT 计算单元供数。缓存层次虽多，访存速度总体上仍然远慢于计算单元，所以要提高每秒实际执行的指令数，就必须提高数据的利用率。要高效地利用硬件，需要做两件事：对原问题分块（tile），产生规模更小的子问题，再分配（distribute）给不同的计算单元；同时尽可能多地利用近处的高速缓存，以取得高比例的数据复用。

### 每一类算子是一个不同的代码生成问题

从代码生成的角度看，上面每一类算子都是一个不同的问题。方形（square）矩阵乘按定义需要 N² 次访存和 N³ 次乘加运算，所以每次访存在理论上可以复用 N 次。卷积按理论定义可以提供更高的数据利用率。即使映射到硬件时没办法把所有数据都加载到离计算单元最近的高速缓存里，达不到理论上的复用率，矩阵乘和卷积相对而言仍然比较容易达到较高的每秒运算量。逐元素算子从定义上就没有数据复用，单独计算的话总是受限于访存带宽（memory bound）；不过逐元素算子的输入和输出是一一对应的，所以可以灵活地融合到矩阵乘或卷积的计算过程中，从而避免额外的代价。规约涉及数据交换，是更有挑战性的问题，对拥有大量并行计算单元的 GPU 来说尤其如此。

### 统一流程和特化之间的取舍

总之，代码生成的策略因算子类别而异。但我们也不希望为每种不同的算子和目标硬件各写一个编译器，那样会给软件栈带来太高的复杂度；我们希望用统一的流程处理一大类具有共同特性的问题。另一方面，一般化也不能做得太彻底。如果把所有问题都用同一套代码生成流程解决，就必须放弃本来可以直接利用的特异性假设，在流程中重新证明所有的性质；能用的也只有最通用的方法，代码分析（analysis）和变换（transformation）都会变得保守而低效。编译器的设计里充满这类现实的折中。

Linalg 方言就是这种折中的体现。它试图在 IR 的通用性和变换的简洁有效之间取得平衡：只处理具有完美嵌套循环、并且通过仿射变换引用数据元素的问题，并提供分块、融合、向量化等工具。

这个范围覆盖了矩阵乘、卷积、规约等计算算子，以及 broadcast、转置等数据搬运算子，解决了很大一部分机器学习算子的代码生成问题。gather、scatter 这类算子则是有意排除在外的：要支持它们，就得在假设上做出很大的让步，放弃完美嵌套循环和仿射变换，连同由此才能使用的一些有力工具一起放弃，例如 affine composition（仿射映射的复合）和 back slice analysis（反向切片分析），整个编译流程也会因此更复杂。

### 完美嵌套循环

上面反复提到的完美嵌套循环，是指所有循环都严格嵌套，全部计算都在最内层循环里，循环之间不夹着别的语句，也没有非循环的控制流：

```python
for i in range(I):           ← 最外层
    for j in range(J):       ← 严格嵌套
        for k in range(K):   ← 最内层
            ...              ← 所有计算都在最内层
```

下面这种不是完美嵌套循环，linalg 不表示这种形式：

```python
for i in range(I):
    A[i] = ...               ← 在外层循环体内，不在最内层
    for j in range(J):
        B[i][j] = ...
```

完美嵌套循环的关键性质是：循环维度形成一个单纯形的迭代空间（iteration domain），可以用一个仿射映射精确描述每个操作数在这个空间中的访问模式。这正是 `indexing_maps` 能够存在的前提。

## Linalg 方言在代码生成流程中的位置

Linalg 方言是 MLIR 渐进式（progressive）代码生成的重要抽象之一。下图是 MLIR 代码生成所涉及的各方言的整体流程，它是 [01-MLIR的Dialect体系](01-MLIR的Dialect体系.md) 里那张流程图的更新版本，图中加粗的是与 Linalg 方言相关的步骤。就 Linalg 而言，它出现在"高维张量抽象"的两行里：第一行的"控制流/结构"一列只有 Linalg，经过 Tile、Fuse、(Distribute) 之后，第二行变成 Linalg + SCF；再经过 Vectorize 进入"高维向量抽象"，这一列就只剩 SCF。

![Linalg 方言在 MLIR 代码生成流程中的位置](../assets/linalg-dialect-in-codegen-flow.svg)

图中每一层都有它的用途：

- 最顶层，TF、TFLite、Torch 等方言用于机器学习框架的接入；MHLO 和 TOSA 方言把来自各种框架、各不相同的算子集（op set）收敛整合，转化成统一的表示，作为下层 MLIR 代码生成栈的输入程序。
- Vector 方言这一层（见 [03-Vector-Dialect与Patterns](03-Vector-Dialect与Patterns.md)）把小规模的子问题进一步分解，映射到硬件寄存器和原生向量指令上。
- Memref 方言这一层主要用来做内存规划和读写。这一层的位置比较灵活，既可以在转换成向量抽象之前，也可以在它之后。
- 最底层是 llvm 和 spirv 方言。转换到这一层，是为了调用 LLVM 编译器栈做更底层的代码生成，或者生成最终程序的 SPIR-V 二进制表示。

把这张图按抽象层级粗分，就是下面的三层。Linalg 位于中间一层，它的上面是模型描述，下面是对目标的描述：

```text
高层（模型描述）           mhlo / tosa
                            │
                     ┌──────▼──────┐
中间层（结构化代码生成） │  linalg      │
                     │  + tensor    │
                     └──────┬──────┘
                            │ tiling / fusion / vectorization
                     ┌──────▼──────┐
                     │  vector      │
                     │  + scf       │
                     └──────┬──────┘
                            │ bufferization + lowering
底层（目标描述）            llvm / spv
```

Linalg 方言承担的职责，是在张量这一级提供一套统一的、便于分析和变换的循环表示，使分块、融合、向量化这些关键变换可以高效实现。它实际上是 MLIR 结构化代码生成的入口抽象：在它之前的方言是为了表达原始的机器学习程序；从 Linalg 方言开始，编译器不断做变换，让程序逐步贴合目标硬件。这些变换包括分块、融合、分配和向量化，它们的共同目标是对原问题进行划分并分配到不同的计算单元，然后把小规模的子问题交给 Vector 方言去做下一步的代码生成。

Linalg 方言在 MLIR 中还承担着试验场所的角色：很多新的代码生成技术先在 Linalg 方言里试验，成熟之后再移到合适的方言或文件目录。因此 Linalg 方言演进和变化得很快。经过多年的发展，它已经是 MLIR 渐进式、结构化代码生成的重要一环。

## Linalg op 的结构

Linalg 方言的[文档](https://mlir.llvm.org/docs/Dialects/Linalg/)对 Linalg op（operation，操作）的结构有宏观的概述，这里做一个小结，以便进一步讨论。

Linalg op 既可以接受张量，也可以接受 buffer。总体上有两类 Linalg op：结构化的和非结构化的。非结构化的 op 只有少数几个，例如 `linalg.index` 和 `linalg.yield`。它们是辅助性的 op，每一个都不太一样。

`linalg.matmul`、`linalg.conv_*`、`linalg.generic` 等大量的 Linalg op 是结构化的。其中 `linalg.generic` 是最核心的 op；其他的 op 称为具名 op（[named ops](https://github.com/llvm/llvm-project/blob/c54bc8b/mlir/python/mlir/dialects/linalg/opdsl/ops/core_named_ops.py)），只是 `linalg.generic` 某个特例的语法糖（syntax sugar）。结构化的 Linalg op 都实现了 [`LinalgOp` 接口](https://github.com/llvm/llvm-project/blob/c54bc8b/mlir/include/mlir/Dialect/Linalg/IR/LinalgInterfaces.td#L181)，并[如文档所述](https://mlir.llvm.org/docs/Dialects/Linalg/#high-level-description-of-linalg-opsa-namelinalg_opsa)具有统一的 IR 结构：

- 每个 op 本身都隐含一个完美嵌套循环，每个循环都有显式定义的迭代器类型（iterator type），如 parallel、reduction 等。
- 如果操作的是张量，那么 op 的每个结果在操作数中都有一个对应的输出操作数（output operand），用来提供计算该结果的初始值。如果操作的是 buffer，那么 op 没有结果，输出操作数就是直接可读可写的。
- 每个输入、输出操作数（input/output operand）都有一个相关的 indexing map（访问映射），指定在隐式嵌套循环中如何访问该操作数的元素。隐式嵌套循环的迭代空间（iteration space）完全由 Linalg op 的操作数决定。
- Linalg op 的具体计算由一个 region（内嵌在该 op 里的一段 IR）定义，这提供了很大的灵活性。

第二条的设计，即张量形式下每个结果对应一个输出操作数，有两个作用。一是让张量和 buffer 的 IR 表示可以统一起来。更重要的是它让 bufferization（把张量转成 buffer 的过程）变得简单：通过分析输出操作数和结果之间的绑定关系，就可以复用 buffer，避免过多的拷贝。

这些特性使 Linalg 层的变换大为简化。通常只需要写一个针对 `LinalgOp` 接口的 pattern（重写模式，见 [14-matchAndRewrite](14-matchAndRewrite.md)），就能统一处理所有结构化的 Linalg op。循环嵌套是隐含的，所以可以避免对复杂的嵌套循环做分析和变换。

如前所述，Linalg 方言在设计上只想解决具有完美嵌套循环和仿射元素访问的问题，其他的算子需要另外的流程。在 IREE 中，LinalgExt 方言被用来试验性地支持 `gather`、`scatter`、`scan`、`topk`、`fft` 等算子。这些 op 被证明可行之后，会逐渐合并到上游更合适的地方。比如现在 Tensor 方言里就有 `tensor.gather` 和 `tensor.scatter` op。

### 循环结构的两种表示：命令式与声明式

linalg op 的本质是完美嵌套循环的声明式表示。它把循环结构和循环体的计算分开：循环结构编码为属性（`indexing_maps` 和 `iterator_types`），循环体的计算编码为 region 里的标量操作。

理解 linalg 的关键，是比较表示循环的两种方式：一种是 `scf.for` 这样的命令式表示，另一种是 `linalg.generic` 的声明式表示。

| 对比的方面 | 命令式（`scf.for`） | 声明式（`linalg.generic`） |
|---|---|---|
| 循环结构 | 写在代码中，是 IR 的一部分 | 编码为属性，是数据 |
| 循环变量与数组索引的关系 | 隐含在 load/store 操作中 | 显式编码为 AffineMap |
| 循环语义（parallel 还是 reduction） | 看不出来，需要分析 | 显式标注为 `iterator_types` |
| 做变换时需要做什么 | 遍历 IR、分析语句、改写代码 | 操作 AffineMap，做数学运算 |

linalg 的出发点是：如果把循环的结构从 IR 中抽出来变成数据（AffineMap 属性），那么对循环结构的变换就不再是 IR 改写，而是纯粹的数学运算。

## `linalg.generic` 的语法

`linalg.generic` 定义在 `llvm-project/mlir/include/mlir/Dialect/Linalg/IR/LinalgStructuredOps.td` 的第 55–224 行；其中 `indexing_maps` 和 `iterator_types` 两个属性的定义在第 143–146 行，第 87–140 行是一个矩阵乘的示例。它的完整形式如下：

```text
linalg.generic {
  indexing_maps = [ <affine_map_0>, <affine_map_1>, ..., <affine_map_N> ],
  iterator_types = [ "parallel" | "reduction" | "window", ... ]
}
ins(<input_0>, <input_1>, ... : <type_0>, <type_1>, ...)
outs(<output_0>, <output_1>, ... : <type_0>, <type_1>, ...)
{
  ^bb0(<elem_0>: <scalar_type_0>, <elem_1>: <scalar_type_1>, ...):
    <标量计算>
    linalg.yield <result_0>, <result_1>, ... : <type_0>, <type_1>, ...
}
-> (<result_tensor_types>)
```

### 各字段的含义

#### `indexing_maps`：从循环变量到操作数索引的映射

`indexing_maps` 的类型是 `ArrayAttr<AffineMapAttr>`，每个输入操作数和输出操作数各对应一个 AffineMap。每个 AffineMap 的域（domain）是循环变量空间，值域（codomain）是对应操作数的索引空间。它要满足的不变量是：每个 AffineMap 的维数等于 `iterator_types` 的长度，也就是循环层数；结果数等于对应操作数的 rank。

这个映射回答的问题是：当循环变量取定一组值时，从每个操作数的哪个位置取元素。以矩阵乘 `C[m,n] += A[m,k] * B[k,n]` 为例，循环变量空间是 `(m, n, k)`，三个操作数的映射分别是：

```text
操作数 A 的 map：(m, n, k) -> (m, k)    ← 在循环 (m,n,k) 下，A 用索引 (m,k) 访问
操作数 B 的 map：(m, n, k) -> (k, n)    ← 在循环 (m,n,k) 下，B 用索引 (k,n) 访问
操作数 C 的 map：(m, n, k) -> (m, n)    ← 在循环 (m,n,k) 下，C 用索引 (m,n) 访问
```

#### `iterator_types`：循环维度的语义

`iterator_types` 的类型是 `ArrayAttr<enum>`，每个循环维度各有一个，取值是 `"parallel"`、`"reduction"` 或 `"window"`。这三个取值的区别不在循环的语法形式上（写出来都是 `for i in range(...)`），而在这个循环维度与输出张量的数学关系上：

| 取值 | 含义 | 判断方法 |
|---|---|---|
| `"parallel"` | 这个维度的不同迭代值写入输出的不同位置 | 这个维度出现在输出的 indexing map 中 |
| `"reduction"` | 这个维度的不同迭代值写入输出的同一位置，做累加 | 这个维度没有出现在输出的 indexing map 中 |
| `"window"` | 滑动窗口式的访问，用于卷积 | 输入索引是多个循环变量的线性组合 |

仍以 `C[m,n] += A[m,k] * B[k,n]` 为例，看输出 C 的 indexing map `(m, n, k) -> (m, n)`，逐个维度判断：

```text
m 出现在输出 map 中 → parallel   （m=0 写 C[0,:], m=1 写 C[1,:]，各写各的）
n 出现在输出 map 中 → parallel   （n=0 写 C[:,0], n=1 写 C[:,1]，各写各的）
k 不在输出 map 中   → reduction  （k=0 和 k=1 都写同一个 C[m,n]，做累加）
```

所以这个例子的 `iterator_types = ["parallel", "parallel", "reduction"]`。

#### `ins(...)` 和 `outs(...)`：操作数

`ins` 列出输入操作数，只读，类型为 `tensor` 或 `memref`。`outs` 列出输出操作数，可写，类型同样是 `tensor` 或 `memref`。它要满足的不变量是：`indexing_maps` 的数量等于 `ins` 的数量加上 `outs` 的数量。

#### Region（`^bb0`）：标量计算体

Block 的参数：每个操作数（输入和输出）各提供一个标量参数，代表该操作数在当前循环迭代位置的元素值。终结符（terminator）是 `linalg.yield`，为每个输出位置返回计算结果。关键的设计是：region 内只有标量操作，不包含任何循环或索引逻辑。Block 和 region 的结构见 [08-Block-Region与控制流](08-Block-Region与控制流.md)。

#### `doc`（可选）：文档字符串

类型是 `OptionalAttr<StrAttr>`，用来标注这个 op 的数学语义，例如 `"C(m,n) += A(m,k) * B(k,n)"`。

#### `library_call`（可选）：外部库名

类型是 `OptionalAttr<StrAttr>`，指定一个外部库函数的名字。lowering 时，`linalg.generic` 可以选择调用这个外部函数，而不展开成循环。

### 不变量

`linalg.generic` 有严格的不变量，由 verifier（校验器）检查：

1. `len(indexing_maps)` = `len(ins)` + `len(outs)`
2. 每个 AffineMap 的维数 = `len(iterator_types)`
3. 第 i 个 AffineMap 的结果数 = 第 i 个操作数的 rank
4. Region 的 Block 参数数量 = `len(ins)` + `len(outs)`
5. `linalg.yield` 的操作数数量 = `len(outs)`

### 三个例子：矩阵乘、逐元素加法、矩阵转置

第一个例子是矩阵乘法。`#matmul_trait` 把 `indexing_maps` 和 `iterator_types` 放在一起定义，`linalg.generic` 直接引用它：

```mlir
#matmul_accesses = [
  (m, n, k) -> (m, k),     // A 的 indexing map
  (m, n, k) -> (k, n),     // B 的 indexing map
  (m, n, k) -> (m, n)      // C 的 indexing map (output)
]
#matmul_trait = {
  indexing_maps = #matmul_accesses,
  iterator_types = ["parallel", "parallel", "reduction"]
}

linalg.generic #matmul_trait
  ins(%A, %B: tensor<?x?xf32>, tensor<?x?xf32>)
  outs(%C: tensor<?x?xf32>) {
  ^bb0(%a: f32, %b: f32, %c: f32):
    %mul = arith.mulf %a, %b: f32
    %sum = arith.addf %c, %mul: f32
    linalg.yield %sum: f32
} -> tensor<?x?xf32>
```

region 的三个 Block 参数 `%a`、`%b`、`%c` 分别是 A、B、C 在当前循环位置的元素，其中 `%c` 就是输出操作数提供的初始值。这个 op 等价于下面三重循环，写成具名 op 就是 `linalg.matmul`：

```python
for m in range(M):         # parallel
    for n in range(N):     # parallel
        for k in range(K): # reduction
            C[m][n] += A[m][k] * B[k][n]
```

第二个例子是逐元素加法。三个操作数的 indexing map 相同，所以只有 parallel 维度：

```mlir
#add_accesses = [
  (i, j) -> (i, j),    // A
  (i, j) -> (i, j),    // B
  (i, j) -> (i, j)     // C (output)
]

linalg.generic {
  indexing_maps = #add_accesses,
  iterator_types = ["parallel", "parallel"]
} ins(%A, %B: tensor<?x?xf32>, tensor<?x?xf32>)
  outs(%C: tensor<?x?xf32>) {
  ^bb0(%a: f32, %b: f32, %c: f32):
    %sum = arith.addf %a, %b: f32
    linalg.yield %sum: f32
} -> tensor<?x?xf32>
```

第三个例子是矩阵转置。输入 A 的 indexing map 把两个维度交换了，region 只是把输入的元素交给输出：

```mlir
#transpose_accesses = [
  (m, n) -> (n, m),    // A: 注意 map 交换了维度
  (m, n) -> (m, n)     // B (output)
]

linalg.generic {
  indexing_maps = #transpose_accesses,
  iterator_types = ["parallel", "parallel"]
} ins(%A: tensor<?x?xf32>)
  outs(%B: tensor<?x?xf32>) {
  ^bb0(%a: f32, %b: f32):
    linalg.yield %a: f32
} -> tensor<?x?xf32>
```

矩阵乘的例子在讲分块时接着用，转置的例子在讲融合时接着用。

## Linalg 层的变换

Linalg 方言在定义 op 的时候就考虑到与变换的配合。有意限定目标问题空间之后，可以做一些特殊的假设，并利用由此得到的简洁高效的分析和变换。实际上，MLIR 中整个结构化代码生成都遵循这种把 op 语义和变换协同设计的做法：在 op 语义中引入结构、保证某些特性，以此来简化分析和变换。

Linalg 层重要的变换有分块、融合、分配、向量化，以及转换到循环：

| 变换 | 作用 | 依靠的机制 |
|---|---|---|
| 分块（tiling） | 把大规模的问题切分成小规模的；可以多级分块以贴合目标硬件的计算体系；把动态的问题变成静态的 | `TilingInterface` 提供分块信息，`scf.for` 等循环 op 产生显式循环，`tensor.*_slice` op 描述块的输入和输出切片 |
| 融合（fusion） | 把生产者（producer）op 及其相关的输入切片引入消费者（consumer）的嵌套循环 | 生产者、消费者 indexing map 的复合：`inverse(producerIndexingMap).compose(consumerIndexingMap)`；走 `TilingInterface` 时借助 `makeTiledShapes` |
| 分配（distribution） | 把划分好的块指定给不同的计算单元 | 分块时给出处理器 ID 和数量，用作循环下界和步长；张量上的语义问题由 `scf.foreach_thread` 回应 |
| 向量化（vectorization） | Linalg 层 lowering 的最后一步，衔接 Vector 层 | 机械地转换成与张量同 shape 的向量以及相关的 op，再由 Vector 层的变换产生低维向量 |
| 转换到循环 | 备用的 lowering 途径和参考实现 | 创建显式的循环 op，inline region 中的内容 |

下面逐个讨论。

### 分块

分块把大规模的问题切分成小规模的，对于拥有多个计算单元的现代 CPU 和 GPU 是非常重要的变换。可以做多级分块，以便贴合目标硬件的计算体系。分块的另一个作用是把动态的问题变成静态的，从而能够进一步做 Vector 层的变换。

分块一般作用在 Linalg op 上，但并不局限于 Linalg op。在 MLIR 中，分块变换正在改成通过 [`TilingInterface`](https://github.com/llvm/llvm-project/blob/c54bc8b/mlir/include/mlir/Interfaces/TilingInterface.td) 实现。这样就可以用同一种手段对其他方言中的 op 分块，例如 IREE 中 LinalgExt 方言的 op 就实现了这个接口。Linalg op 对 `TilingInterface` 的实现在 [`TilingInterfaceImpl.cpp`](https://github.com/llvm/llvm-project/blob/c54bc8b/mlir/lib/Dialect/Linalg/Transforms/TilingInterfaceImpl.cpp)。

分块会产生显式的嵌套循环。`TilingInterface` 本身只提供 op 如何分块的信息，产生显式循环还需要具体的循环 op，这里同样有多种选择，例如 `scf.for`，[这里](https://github.com/llvm/llvm-project/blob/c54bc8b/mlir/lib/Dialect/SCF/Transforms/TileUsingInterface.cpp#L267-L404)是它对应的代码。

分块之后的代码需要仔细看。对下面的 `linalg.matmul`：

```mlir
func.func @matmul(%lhs : tensor<?x?xf32>, %rhs : tensor<?x?xf32>,
                  %init : tensor<?x?xf32>) -> tensor<?x?xf32> {
  %0 = linalg.matmul
         ins(%lhs, %rhs : tensor<?x?xf32>, tensor<?x?xf32>)
         outs(%init : tensor<?x?xf32>) -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}
```

用 (`M`, `N`) = (16, 32) 的块大小分块之后：

```mlir
func.func @matmul(%lhs: tensor<?x?xf32>, %rhs: tensor<?x?xf32>,
                  %init: tensor<?x?xf32>) -> tensor<?x?xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %dimM = tensor.dim %arg0, %c0 : tensor<?x?xf32>
  %dimK = tensor.dim %arg0, %c1 : tensor<?x?xf32>
  %dimN = tensor.dim %arg1, %c1 : tensor<?x?xf32>
  %0 = scf.for %arg3 = %c0 to %dimM step %c16 iter_args(%arg4 = %arg2) -> (tensor<?x?xf32>) {
    %1 = affine.min affine_map<(d0)[s0] -> (-d0 + s0, 16)>(%arg3)[%dimM]
    %2 = scf.for %arg5 = %c0 to %dimN step %c32 iter_args(%arg6 = %arg4) -> (tensor<?x?xf32>) {
      %3 = affine.min affine_map<(d0)[s0] -> (-d0 + s0, 32)>(%arg5)[%dimN]
      %sliceA = tensor.extract_slice %arg0[%arg3, 0] [%1, %dimK] [1, 1]...
      %sliceB = tensor.extract_slice %arg1[0, %arg5] [%dimK, %3] [1, 1]...
      %sliceC = tensor.extract_slice %arg6[%arg3, %arg5] [%1, %3] [1, 1]...
      %4 = linalg.matmul
             ins(%sliceA, %sliceB : tensor<?x?xf32>, tensor<?x?xf32>)
             outs(%sliceC : tensor<?x?xf32>) -> tensor<?x?xf32>
      %insert = tensor.insert_slice %4 into %arg6[%arg3, %arg5] [%1, %3] [1, 1]...
      scf.yield %insert : tensor<?x?xf32>
    }
    scf.yield %2 : tensor<?x?xf32>
  }
  return %0 : tensor<?x?xf32>
}
```

IR 里的 `%arg0`、`%arg1`、`%arg2` 就是函数的三个参数 `%lhs`、`%rhs`、`%init`。上面产生了显式的 `scf.for` 嵌套循环，循环的步长（step）与指定的 `M`、`N` 方向的块大小一致。在嵌套循环之内就是一个小块上的计算。`tensor.extract_slice` op 定义了原输入张量的哪一个切片（slice）会被当前这个块读取，`tensor.insert_slice` op 定义了原输出张量的哪一个切片会被当前这个块写入，`affine.min` op 计算每个切片的尺寸边界。这段代码有四点需要说明。

第一，`tensor.extract_slice` 和 `tensor.insert_slice` 定义了当前这个块的输入和输出切片。它们仍然维持着原始的维度：每个 op 都记录一个二维的 (offset, size, stride) 元组。`tensor.*_slice` op 的这种语义简化了逐层获取原问题的块，需要的只是对 (offset, size, stride) 元组做简单的变换。分块产生了显式的嵌套循环，需要面对的细节变多，回到原问题不再简单，所以这是一种 lowering。不过 `tensor.*_slice` op 本身也体现了尽量保持高层语义、不过早 lowering 的意图。

第二，循环内部是同一个 `linalg.matmul` 问题，只是规模更小。如果要再分块，只需要重新调用同一个变换。

第三，这时需要一系列 op 组合在一起，才能表示完整的分块后的语义：嵌套循环、`tensor.*_slice` op 和内层的 `linalg` op。这种结构比较脆弱，难以维持。像针对单个 op 的、看起来无害的规范化（canonicalization）pattern 这样的 IR 变换，都可能破坏它；bufferization 需要维持上述结构，所以 bufferization 现在就有这个问题。这个问题也正是要有结构化的 Linalg op、要把结构内化在 op 语义里的原因，这方面还需要进一步的工作来改进。

最后，`tensor.*_slice` op 可以用来描述把数据加载到更近、更快的缓存层次中。

### 融合

如前所述，`tensor.*_slice` op 定义了分块所用的输入、输出切片。融合只是在此基础上再进一步：分块时，嵌套循环中只引入了消费者 op 的输入切片；融合时，进一步把生产者 op 以及与它相关的输入切片也引入循环。

在 Linalg op 中，每个输入、输出操作数的仿射访问关系由 indexing map 指定，隐式嵌套循环的迭代空间完全由操作数的 shape 确定。比如对 `linalg.matmul` 的 A 矩阵有 `affine_map<(m, n, k) -> (m, k)>`；如果知道 A 矩阵的 shape 是 8x16，那么对应 `M` 和 `K` 的循环的尺寸自然就可以推导为 8 和 16。计算生产者 op 的输入切片，只是把生产者 op 和消费者 op 的仿射变换做 compose（复合）运算，再对每个维度单独推导出 offset 和 size。对于是排列（permutation）的生产者访问映射，这种复合运算可以通过 `inverse(producerIndexingMap).compose(consumerIndexingMap)` 来实现。这就是逐元素算子融合的[实现方式](https://github.com/llvm/llvm-project/blob/c54bc8b/mlir/lib/Dialect/Linalg/Transforms/ElementwiseOpFusion.cpp#L356)。如果通过 `TilingInterface` 来做，实现则借助 [`makeTiledShapes`](https://github.com/llvm/llvm-project/blob/c54bc8b/mlir/lib/Dialect/Linalg/Utils/Utils.cpp#L990-L1009) 这个辅助函数。具体过程可以看 `scf.for` 的[完整分块与融合过程](https://github.com/llvm/llvm-project/blob/c54bc8b/mlir/lib/Dialect/SCF/Transforms/TileUsingInterface.cpp#L415-L589)。`inverse + compose` 为什么成立，在后面讲链式映射的一节里推导。

### 分配

分配把划分好的块指定给不同的计算单元。这对 GPU 尤其重要，因为需要利用所有的同构 workgroup 和 workitem 来并行计算。

当前的做法是在分块的同时，给出用来获取处理器 ID 和数量（count）的 SSA 值。生成的嵌套循环用它们作为循环的下界和步长参数：

```mlir
%idy   = gpu.thread_id y
%dimy  = gpu.block_dim y
%lby   = affine.apply affine_map<()[s0, s1] -> (s0 * s1)>()[%idy, %c4]
%stepy = affine.apply affine_map<()[s0, s1] -> (s0 * s1)>()[%dimy, %c4]
scf.for %ivy = %lby to %c8 step %stepy {
  %idx   = gpu.thread_id  x
  %dimx  = gpu.block_dim  x
  %lbx   = affine.apply affine_map<()[s0, s1] -> (s0 * s1)>()[%idx, %c4]
  %stepx = affine.apply affine_map<()[s0, s1] -> (s0 * s1)>()[%dimx, %c4]
  scf.for %arg3 = %lbx to %c32 step %stepx {
    ...
  }
}
```

不过上面的方式有一个问题。对 `memref` 分块之后做分配是可行的：buffer 允许针对单个元素读写，所以可以对整个 `memref` 并行读写。对 `tensor` 分块，语义就不再明确了。无论维度和 shape 如何，一个张量都是一个不可分的整体。张量不支持部分读写；哪怕改动一个元素，也会产生一个全新的、与原张量 shape 相同的张量。用 `tensor.insert_slice` 对张量做并行读写，没有良好的语义支持。bufferization 把张量变成 buffer 之后，这个问题会被"解决"，但在张量这一层依然存在这个语义问题。所以上游引入了 [`scf.foreach_thread` op](https://mlir.llvm.org/docs/Dialects/SCFDialect/#scfforeach_thread-mlirscfforeachthreadop)，通过它 region 中的 `scf.foreach_thread.perform_concurrently` 和 `tensor.parallel_insert_slice` 给出一种答案。

### 向量化

向量化是 Linalg 层 lowering 过程中的最后一步，起的是衔接 Vector 层的作用。MLIR 中的向量化并不是把标量程序转换成向量程序来提高并行性；它基本上是机械地转换成与张量有着同样 shape 的向量以及相关的 op，之后再利用 Vector 层的变换产生更低维的向量。Vector 层的向量化见 [03-Vector-Dialect与Patterns](03-Vector-Dialect与Patterns.md)。

### 转换到循环

转换到循环提供了一条备用的 lowering 途径和一份参考实现，有的时候很有用。Linalg op 本身只是隐式的嵌套循环，所以转换成循环非常简单：创建显式的循环 op，并把 region 中的内容 inline 进去。

## 为什么 Linalg op 能简化融合

上面的融合公式说明，在 linalg 里计算生产者的输入切片只是 indexing map 上的运算。这一节用一对具体的生产者和消费者做比较：同样一次融合，循环用 `scf.for` 表示和用 `linalg.generic` 表示，编译器各需要做什么。

### 例子：融合转置和加法

设有下面这样一对生产者和消费者：

```text
Producer:  D = transpose(A)      即 D[m,n] = A[n,m]
Consumer:  E = D + C             即 E[m,n] = D[m,n] + C[m,n]
```

融合的目标是消除中间张量 D，把两个操作合并成一个循环。

### 用 `scf.for` 表示时，融合需要分析什么

```mlir
// ---- Producer ----
scf.for %m = %c0 to %M step %c1 {
  scf.for %n = %c0 to %N step %c1 {
    %a = memref.load %A[%n, %m] : memref<?x?xf32>   // ← 注意索引
    memref.store %a, %D[%m, %n] : memref<?x?xf32>
  }
}

// ---- Consumer ----
scf.for %m = %c0 to %M step %c1 {
  scf.for %n = %c0 to %N step %c1 {
    %d = memref.load %D[%m, %n] : memref<?x?xf32>
    %c = memref.load %C[%m, %n] : memref<?x?xf32>
    %sum = arith.addf %d, %c : f32
    memref.store %sum, %E[%m, %n] : memref<?x?xf32>
  }
}
```

要融合它们，编译器需要回答下面四个问题。

**循环边界是否兼容？** 生产者的外层循环范围是 `[0, M)`，内层是 `[0, N)`；消费者的外层循环范围是 `[0, M)`，内层是 `[0, N)`。需要逐层比较上下界，确认两者匹配。这需要追踪 `%M`、`%N` 的定义链，可能涉及复杂的 SSA 分析。

**中间张量 D 在消费者中怎样被访问？** 消费者读 `D[m, n]`，生产者写 `D[m, n]`，需要分析 load/store 的索引表达式，确认它们访问的是同一个位置。如果索引表达式不是简单的变量，例如 `D[i+1, j*2]`，分析会更复杂。

**融合之后，生产者的操作数 A 在消费者的循环中怎样索引？** 生产者用 `A[n, m]`，但融合后是在消费者的 `(m, n)` 循环空间里，需要知道用什么索引访问 A。这需要人工推演索引变换：在消费者的循环 `(m, n)` 中，生产者原来用的是 `A[n, m]`，所以融合后也用 `A[n, m]`；而这个推演过程需要理解生产者的 load 语句中的索引表达式。

**有没有其他依赖？** 如果 D 在其他地方还被使用，就不能简单融合，需要做活跃区间（live range）分析。

这些问题在 `scf.for` 层面都需要过程式的代码分析：遍历 IR、理解 load/store 的语义、匹配索引表达式、追踪 SSA 定义链。每一步都是针对具体情形写的实现（ad hoc），难以推广到一般情况。

### 用 `linalg.generic` 表示时，融合需要什么

```mlir
// ---- Producer: D = transpose(A) ----
linalg.generic {
  indexing_maps = [
    (m, n) -> (n, m),     // A
    (m, n) -> (m, n)      // D (output)
  ],
  iterator_types = ["parallel", "parallel"]
} ins(%A: tensor<?x?xf32>) outs(%D: tensor<?x?xf32>) { ... }

// ---- Consumer: E = D + C ----
linalg.generic {
  indexing_maps = [
    (m, n) -> (m, n),     // D (input)
    (m, n) -> (m, n),     // C
    (m, n) -> (m, n)      // E (output)
  ],
  iterator_types = ["parallel", "parallel"]
} ins(%D, %C: tensor<?x?xf32>, tensor<?x?xf32>) outs(%E: tensor<?x?xf32>) { ... }
```

对同样四个问题，答案如下。

**循环边界是否兼容？** 不需要分析。`linalg.generic` 没有显式的循环边界，循环范围由操作数的 shape 和 indexing map 隐式推导（`getShapesToLoopsMap()`）。只要 indexing map 可以计算出合法的迭代范围，就自动兼容。

**中间张量 D 怎样被访问？** 直接看 indexing map。消费者中 D 的 indexing map 是 `(m,n) -> (m,n)`，生产者输出 D 的 map 也是 `(m,n) -> (m,n)`。信息就在属性里，不需要分析 load/store 语句。

**融合后 A 怎样索引？** 一次 `inverse + compose` 运算。这是核心，下一节详细展开。

**有没有其他依赖？** SSA 的 def-use 链直接回答。张量是不可变的 SSA 值，def-use 链就是天然的依赖图（见 [09-def-use-chain与use-list](09-def-use-chain与use-list.md)）。

### 两种表示的差别

| 对比的方面 | `scf.for` | `linalg.generic` |
|---|---|---|
| 循环结构 | IR 的一部分，需要遍历分析 | 属性，即数据，可以直接读取 |
| 索引关系 | 在 load/store 里，隐含在语句中 | AffineMap，显式编码 |
| 融合变换 | 遍历 IR，改写语句 | 数学运算：`inverse + compose` |

`linalg.generic` 把循环融合从一个"IR 分析与改写问题"变成了一个"仿射映射的函数复合问题"。前者需要过程式的代码分析，后者只需要初等代数运算。

## 融合中的链式映射：`inverse + compose`

### 要求的映射

沿用上面的例子。融合之后要生成一个新的 `linalg.generic`，它的循环变量空间沿用消费者的 `(m, n)`。关键问题是：在这个新的循环空间中，A 的 indexing map 是什么？

已知的映射有三个：

```text
Producer 的 result indexing map:
    prod_result_map: (m, n) → (m, n)
    语义：producer 循环变量 (m,n) → D 的索引 (m,n)

Producer 的 A 操作数 indexing map:
    prod_A_map: (m, n) → (n, m)
    语义：producer 循环变量 (m,n) → A 的索引 (n,m)

Consumer 的 D 操作数 indexing map:
    cons_D_map: (m, n) → (m, n)
    语义：consumer 循环变量 (m,n) → D 的索引 (m,n)
```

要求的是：

```text
fused_A_map: (m, n) → ?
语义：融合后的循环变量 (m,n) → A 的索引 (?)
```

### 三步推导

思路是沿着"融合后的循环 → 张量索引 → 生产者循环 → A 的索引"这条链走：

```text
consumer_loop ──①──> tensor_index ──②──> producer_loop ──③──> A_index
    (m, n)           (m, n)            (m, n)            (n, m)
```

**第 ① 步，从 consumer 循环到张量索引。** 直接用消费者中 D 操作数的 indexing map：

```text
cons_D_map: (m, n) → (m, n)
```

含义：在消费者的循环变量 `(m, n)` 下，D 被访问的索引是 `(m, n)`。

**第 ② 步，从张量索引到 producer 循环。** 这一步要求逆。生产者的 result indexing map 是 `(m,n) → (m,n)`，它的逆是：

```text
inv(prod_result_map): (m, n) → (m, n)
```

含义：如果知道 D 的索引是 `(m, n)`，那么生产者的循环变量就是 `(m, n)`。要求逆的原因是：生产者的 result map 的方向是"producer 循环 → D 的索引"，而现在已知的是 D 的索引，要求的是 producer 循环，所以得反过来走。

**第 ③ 步，从 producer 循环到 A 的索引。** 直接用生产者中 A 操作数的 indexing map：

```text
prod_A_map: (m, n) → (n, m)
```

含义：在生产者的循环变量 `(m, n)` 下，A 被访问的索引是 `(n, m)`。

**把三步合成起来。**

```text
fused_A_map = prod_A_map ∘ inv(prod_result_map) ∘ cons_D_map
```

代入具体的映射：

```text
cons_D_map:    (d0, d1) → (d0, d1)
inv(prod_res): (d0, d1) → (d0, d1)       ← 恒等映射的逆还是恒等
prod_A_map:    (d0, d1) → (d1, d0)

合成结果：(d0, d1) → (d1, d0)
```

验证：融合后用 `(d0, d1) → (d1, d0)` 访问 A，也就是 `A[n, m]`，这和原来生产者中的行为一致。

### 生产者和消费者都带转置的例子

再看一个带有非平凡 permutation 的例子。生产者仍然是转置，但消费者访问 D 时又做了一次转置：

```text
Producer:  D = transpose(A)  其中 D[i,j] = A[j,i]
            indexing_maps = [
              (p, q) -> (q, p),    // A
              (p, q) -> (p, q)     // D (output)
            ]

Consumer:  E[i,j] = D[j,i] + C[i,j]
            indexing_maps = [
              (i, j) -> (j, i),    // D (input)  ← 注意：consumer 对 D 做了转置访问
              (i, j) -> (i, j),    // C
              (i, j) -> (i, j)     // E (output)
            ]
```

求融合后 A 的 indexing map：

```text
① cons_D_map:      (i, j) → (j, i)

② inv(prod_res):   inv((p, q) → (p, q)) = (d0, d1) → (d0, d1)

③ prod_A_map:      (p, q) → (q, p)

合成：
  先做 ② ∘ ①: (i, j) → (j, i)   （tensor_index → producer_loop）
  再做 ③ ∘ 上一步: (j, i) → (i, j)  （producer_loop → A_index）

最终结果：(i, j) → (i, j)
```

融合之后，A 的访问模式变成了直接按下标 `(i, j)` 索引，两次转置互相抵消了。这里没有用到任何模式匹配或特判，数学运算自动给出了最优的结果。

### 对应的源码

上面的推导过程直接对应 MLIR 源码中的实现。下面的源码版本是 MLIR（llvm-project），文件路径都相对于 workspace 的根目录。

#### `getIndexingMapOfProducerOperandsInCoordinatesOfFusedOp`

文件是 `llvm-project/mlir/lib/Dialect/Linalg/Transforms/ElementwiseOpFusion.cpp` 的第 48–75 行：

```cpp
static AffineMap getIndexingMapOfProducerOperandsInCoordinatesOfFusedOp(
    OpOperand *producerOpOperand, AffineMap producerResultIndexMap,
    AffineMap fusedConsumerArgIndexMap) {

  // ② tensor_index -> producer_loop
  AffineMap invProducerResultIndexMap =
      inversePermutation(producerResultIndexMap);

  // ③ producer_loop -> producer_arg_tensor_index
  AffineMap argMap = producer.getMatchingIndexingMap(producerOpOperand);

  // ③ ∘ ②: tensor_index -> producer_arg_index
  AffineMap t1 = argMap.compose(invProducerResultIndexMap);

  // (③ ∘ ②) ∘ ①: consumer_loop -> producer_arg_index
  return t1.compose(fusedConsumerArgIndexMap);
}
```

#### `inversePermutation` 的实现

文件是 `llvm-project/mlir/lib/IR/AffineMap.cpp` 的第 788–810 行：

```cpp
AffineMap mlir::inversePermutation(AffineMap map) {
  SmallVector<AffineExpr, 4> exprs(map.getNumDims());
  for (const auto &en : llvm::enumerate(map.getResults())) {
    auto expr = en.value();
    if (auto d = dyn_cast<AffineDimExpr>(expr)) {
      if (exprs[d.getPosition()]) continue;
      exprs[d.getPosition()] = getAffineDimExpr(en.index(), d.getContext());
    }
  }
  // ... 如果不是满射排列，返回空 map
}
```

它的工作原理是：对于排列映射 `(d0, d1) -> (d1, d0)`，把结果中的每个维度编号映射回它的位置，得到逆映射 `(d0, d1) -> (d1, d0)`。

关键约束是它只对 permutation map 有效，也就是每个维度恰好出现一次。这就是融合前置条件要求 `producerResultIndexMap.isPermutation()` 的原因（`ElementwiseOpFusion.cpp` 第 179 行）。

#### `AffineMap::compose` 的实现

文件是 `AffineMap.cpp` 的第 554–576 行：

```cpp
AffineMap AffineMap::compose(AffineMap map) const {
  // `this` 的维度数 = `map` 的结果数
  // 将 `this` 的维度替换为 `map` 的结果表达式
  auto newMap = map.replaceDimsAndSymbols(newDims, newSymbols, ...);
  for (auto expr : getResults())
    exprs.push_back(expr.compose(newMap));
  return AffineMap::get(numDims, numSymbols, exprs, ...);
}
```

`map1.compose(map2)` 的语义是函数复合：先过 `map2`，再过 `map1`，即 `map1 ∘ map2`。

### 从 consumer 循环到 producer 循环的映射

除了计算每个操作数的新 indexing map，融合还需要一个额外的映射：从消费者的循环变量到生产者的循环变量的映射。它用来在融合后的 region 里改写 `linalg.index` 操作。

文件是 `ElementwiseOpFusion.cpp` 的第 436–447 行：

```cpp
// consumer loop -> tensor index
AffineMap consumerResultIndexMap = consumer.getMatchingIndexingMap(fusedOperand);
// tensor index -> producer loop
AffineMap invProducerResultIndexMap = inversePermutation(producerResultIndexMap);
// consumer loop -> producer loop
AffineMap consumerToProducerLoopsMap =
    invProducerResultIndexMap.compose(consumerResultIndexMap);
```

这就是 `inverse(producerIndexingMap).compose(consumerIndexingMap)` 的精确定义。

### 融合的前置条件

不是所有的生产者—消费者对都可以融合。`areElementwiseOpsFusable`（`ElementwiseOpFusion.cpp` 第 140–215 行）检查以下条件：

1. 两者都是 `GenericOp`。
2. 生产者使用纯张量语义，没有 memref 别名（aliasing）的风险。
3. 生产者的所有 iterator 都是 parallel，不允许有 reduction。
4. 被融合的操作数是消费者的 input，而不是 output。
5. 消费者对应的 indexing map 的结果数等于生产者的循环层数。
6. 生产者的 result indexing map 是一个 permutation，保证 `inversePermutation` 可行。
7. 如果消费者有 reduction 维度，融合后所有维度仍然有对应的操作数来定义范围。

其中第 3 条和第 6 条是核心的数学约束：逐元素融合只适用于"每个循环维度一对一映射到输出维度"的情况，这样才能通过求逆加复合来计算新的 indexing map。

## 循环结构是数据，变换是运算

Linalg op 能简化变换，可以归结为下面三点。

1. **循环的结构信息是数据。** 循环的迭代空间、各个维度的语义、操作数的访问模式，这些结构信息不再是散落在 IR 各处的隐含语义，而是编码为 `indexing_maps`（一个 AffineMap 数组）和 `iterator_types` 这两个属性。属性是数据，可以直接读取和操作。
2. **对循环结构的变换是数学运算。** 它不再是"分析 IR、理解语义、改写语句"的过程式操作，而是对 AffineMap 做求逆和函数复合。`inverse + compose` 就是融合，不需要任何特判或模式匹配。
3. **正确性由数学保证。** AffineMap 的 `inverse` 和 `compose` 是良定义的数学运算，即反函数和函数复合。只要前置条件满足（permutation map 可逆），变换的正确性就由数学定理保证，不需要逐一验证。

`scf.for` 做不到这一点，因为在它那里循环结构是 IR 的一部分：

```text
scf.for 内的 load/store 语句 → 索引关系隐含在表达式中
scf.for 的上下界          → 循环范围散落在操作数中
是否有数据依赖            → 需要活跃变量分析
```

要把这些隐含的信息提取出来做变换，等于做逆向工程：从过程式代码中恢复出原本的数学结构。传统编译器的循环融合实现往往极其复杂、容易出错，原因就在这里。`linalg.generic` 的做法是一开始就把数学结构保留为数据，不让它在 IR lowering 的过程中丢失。

更一般地看，两种做法的区别如下：

| 传统编译器的做法 | linalg 的做法 |
|---|---|
| 先把高结构的信息 lowering 成低级 IR，再在低级 IR 上做分析和变换 | 尽可能久地保留高结构的信息，在高结构层级做变换，最后才 lowering |
| 变换是遍历 IR、模式匹配加改写 | 变换是对结构化数据做数学运算 |
| 每种变换需要独立的实现逻辑 | 不同的变换共享同一套数学基础设施，即 AffineMap 运算 |

这一思路与 Halide 的 "schedule decoupled from algorithm"（调度与算法分离）和 TVM 的 tensor expression 相近：把"计算什么"和"如何执行"分开，变换就可以在干净的数学基础上进行。`linalg` 用 MLIR 的 attribute 加 region 机制实现了这一点：attribute 编码"如何执行"，即循环结构；region 编码"计算什么"，即标量操作。变换只触碰 attribute，不动 region；融合时按循环映射改写 `linalg.index`，是前面说过的那处需要动到 region 的地方。

## 源码引用索引

下表是本章引用的源码位置。源码版本为 MLIR（llvm-project），路径相对于 workspace 根目录。

| 内容 | 文件路径 | 行号 |
|---|---|---|
| `GenericOp` 定义 | `llvm-project/mlir/include/mlir/Dialect/Linalg/IR/LinalgStructuredOps.td` | 55-224 |
| `indexing_maps` / `iterator_types` 属性定义 | 同上 | 143-146 |
| Matmul 示例 | 同上 | 87-140 |
| Elementwise fusion 入口 | `llvm-project/mlir/lib/Dialect/Linalg/Transforms/ElementwiseOpFusion.cpp` | 339-461 |
| `getIndexingMapOfProducerOperandsInCoordinatesOfFusedOp` | 同上 | 48-75 |
| `areElementwiseOpsFusable` 前置条件 | 同上 | 140-215 |
| `consumerToProducerLoopsMap` 计算 | 同上 | 436-447 |
| `inversePermutation` 实现 | `llvm-project/mlir/lib/IR/AffineMap.cpp` | 788-810 |
| `AffineMap::compose` 实现 | 同上 | 554-576 |

正文中来自博客的源码链接都固定在 llvm-project 的 `c54bc8b` 提交上，对应的文件和行号如下：

| 内容 | 文件（相对于 llvm-project 仓库根目录） | 行号 |
|---|---|---|
| named ops 的 Python 定义 | `mlir/python/mlir/dialects/linalg/opdsl/ops/core_named_ops.py` | |
| `LinalgOp` 接口 | `mlir/include/mlir/Dialect/Linalg/IR/LinalgInterfaces.td` | 181 |
| `TilingInterface` | `mlir/include/mlir/Interfaces/TilingInterface.td` | |
| Linalg op 的 `TilingInterface` 实现 | `mlir/lib/Dialect/Linalg/Transforms/TilingInterfaceImpl.cpp` | |
| `scf.for` 的分块代码 | `mlir/lib/Dialect/SCF/Transforms/TileUsingInterface.cpp` | 267-404 |
| `scf.for` 的完整分块与融合过程 | 同上 | 415-589 |
| 逐元素融合 | `mlir/lib/Dialect/Linalg/Transforms/ElementwiseOpFusion.cpp` | 356 |
| `makeTiledShapes` | `mlir/lib/Dialect/Linalg/Utils/Utils.cpp` | 990-1009 |

---

出处：本章内容改写自 Lei Zhang 的博客文章《MLIR Linalg Dialect 以及 Patterns》（[原文链接](https://www.lei.chat/zh/posts/mlir-linalg-dialect-and-patterns/)，CC 4.0 BY-SA 许可）。本章的配图（`assets/linalg-dialect-in-codegen-flow.svg`）同样出自该博客，遵循同一许可。
