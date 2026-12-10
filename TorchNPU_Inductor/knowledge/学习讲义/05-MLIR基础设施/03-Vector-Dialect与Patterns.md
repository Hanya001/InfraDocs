# 03 Vector 方言与 Pattern

Vector 方言（`vector` dialect）及其相关变换是机器学习代码生成流程中的重要一环。它在原问题分块并映射到硬件计算单元之后起作用，处理的是作用在静态形状的子块上的 `linalg`、`tensor`、`memref` 操作，目的是把这些小规模子问题进一步分解，映射到硬件寄存器和原生向量指令上。

这一章先说明 vector 方言在流程中的位置、它的两个特点，以及它的操作分成的三级；然后以 IREE 生成 SPIR-V 的一条 pass pipeline（pass 流水线）为例，按向量化（vectorization）、展开（unrolling）、清理高维向量、Hoisting、递降（lowering）五个步骤，讲每一步做了什么、为什么要做，以及这些步骤怎样组合成一条完整的变换流程。matmul 和 convolution 两个例子贯穿全章。各步的 IR 片段取自 `iree-compile` 的输出，正文只说明每一步前后 IR 的变化；逐段的语法解释见 [04-Vector变换实例的IR语法详解](04-Vector变换实例的IR语法详解.md)。

## Vector 方言在代码生成流程中的位置

MLIR 用渐进的方式生成代码。和其他框架、编译器栈相比，MLIR 有更多的抽象层次，程序经过这些抽象层次逐步向下降。下图是 MLIR 的代码生成流程，其中与 vector 方言相关的部分用粗体标出。

![MLIR 代码生成流程中的 vector 方言](../assets/vector-dialect-in-codegen-flow.svg)

图从上到下列出程序依次经过的抽象层次。中间三栏分别是类型（Type）、计算载荷（Computation / Payload）和控制流结构（Control flow / Structure），行与行之间标出把程序从上一行变到下一行的变换。粗体的部分是高维向量抽象和低维向量/标量执行这两行里的 `Vector + Tensor` 和 `Vector + Arith + Math`。

| 抽象层次 | 类型 | 计算载荷 | 控制流结构 | 到下一行的变换 |
|---|---|---|---|---|
| 源模型（Source ML model）：TF、TFLite（tensorflow/tensorflow），Torch（llvm/torch-mlir） | | | | Convert |
| 输入的 ML 模型（Input ML model）：MHLO（tensorflow/mlir-hlo），TOSA | | | | Convert |
| 高维张量抽象（High-D tensor abstraction） | Tensor | Tensor + Arith + Math | Linalg | Tile, Fuse, (Distribute) |
| 高维张量抽象 | Tensor | Tensor + Arith + Math | Linalg + SCF | Vectorize |
| 高维向量抽象（High-D vector abstraction） | **Vector + Tensor** | **Vector + Arith + Math** | SCF | Unroll, Decompose |
| 低维向量/标量执行（Low-D vector / scalar execution） | **Vector + Tensor** | **Vector + Arith + Math** | SCF/CF | Bufferize |
| 低维 buffer 抽象（Low-D buffer abstraction，层的位置灵活） | Vector + MemRef | Vector + Arith + Math | SCF/CF | Full Dialect Conversion |
| 输出的可执行 kernel（Output kernel executable）：LLVM、SPIR-V | | | | |

图右侧的标注把前两行归为编程模型（Programming model），把高维向量抽象和低维向量/标量执行两行归为机器模型（Machine model），并在低维 buffer 抽象这一行旁边标出 Tensor 和 Buffer 的分界。

流程里的每一层都有自己的意图：

| 层 | 方言 | 意图 |
|---|---|---|
| 最顶层 | `tf`、`tflite`、`torch` | 机器学习框架的接入 |
| 最顶层 | `mhlo`、`tosa` | 把来自各种框架的多种算子集（op set）收缩整合，转化成统一的表示，作为下层 MLIR 代码生成栈的输入程序 |
| 再往下一层 | `linalg` | 对原问题分块（tiling），并映射到硬件的计算层次（compute hierarchy） |
| `memref` 所在的一层 | `memref` | 内存规划和读写。这一层的位置比较灵活，既可以在转换成向量抽象之前，也可以在它之后 |
| 最底层 | `llvm`、`spirv` | 转换到这一层，是为了调用 LLVM 编译器栈做进一步的、更底层的代码生成，或者产生最终的 SPIR-V 二进制表示 |

在以上流程中，转换到向量抽象发生在原问题分块、并映射到硬件计算单元（CPU 线程、GPU 的 warp/subgroup 等）之后，用来在一个 SIMD/SIMT 计算单元上处理结构相同、规模更小的问题。所以 vector 方言的目的是：**将小规模子问题进一步分解，并映射到硬件寄存器和原生向量指令**。各方言在整体上的层次关系见 [01-MLIR的Dialect体系](01-MLIR的Dialect体系.md)。

## Vector 方言的两个特点

Vector 方言的定位决定了它的两个重要特性。

第一，原问题分块之后，每个子块各个维度的尺寸（dimension size）都是静态（static）常量，所以 vector 方言使用的全部是静态维度尺寸。

第二，栈上层所用的高维张量和目标硬件上原生支持的低维向量之间有很大的语义（semantic）差距。为了实现这两者之间的转换，vector 方言本身也必须是多层次的，里面既有与目标硬件无关的操作，也有与目标硬件相关的操作。

## 操作的三级分层

按照第二个特点，vector 方言里的操作由上而下可以分成三级。

1. **接受高维向量的、与目标硬件无关的操作。** 例如 `vector.transfer_read` 和 `vector.transfer_write`。这些操作可以支持各种使用场景，因此比较通用和灵活。它们一般没有相对应的硬件指令；它们的存在使得从上层往下 lowering 变得简单，接近机械化（mechanical）的过程。
2. **接受低维向量的、与目标硬件相关的操作。** 这些操作可能有直接对应的硬件指令，在编译的过程中可能会被直接映射到对应的指令上。例如，两个输入都是 16x16 的二维向量的 `vector.contract`，可以转换成 NVIDIA 的 [TensorCore wmma 指令](https://developer.nvidia.com/blog/programming-tensor-cores-cuda-9/)。
3. **接受一维向量的基础操作。** 例如 `vector.insertelement` 和 `vector.extractelement`。这些操作直接映射到对应的 `llvm` 或者 `spirv` 指令，通常充当向量拆分（decomposition）中粒度最细的指令，有助于把向 `llvm` 或者 `spirv` 操作的转换机械化。

各个层级之间的分界并不很清楚。有时同一个操作，按照它输入输出向量的维度，可以归到不同的类里。例如，`vector.contract` 的输入如果是四维向量，并且它的 indexing map（索引映射）里含有转置（transposition），那么它应当归入第一级。所以上面的划分只是一种便于理解的粗略划分。

按照这个划分，常见的 `vector` 操作如下面两张表所示。

| 级别 \ 种类 | Load/Store | Insert/Extract |
|---|---|---|
| 目标硬件无关操作 | `vector.transfer_{read \| write}` | `vector.{insert \| extract}_strided_slice` |
| 目标硬件相关操作 | `vector.{load \| store}` | `vector.{insert \| extract}` |
| 基础操作 | `vector.masked{load \| store}` | `vector.{insert \| extract}element` |

| 级别 \ 种类 | Transpose | Reduce/Contract | Elementwise |
|---|---|---|---|
| 目标硬件无关操作 | | `vector.contract` | |
| 目标硬件相关操作 | `vector.transpose` | `vector.multi_reduction` | |
| 基础操作 | `vector.shuffle` | `vector.reduction` | `vector.fma`，以及 `arith`、`math` 操作 |

关于这两张表，有几点需要说明。表中列出的位置大致指明了各个操作的 lowering 方向。如前所述，有的操作可以划分到多个层级里，表中把它放在最常见的层级。另外，一个操作的拆分和 lowering 不一定要严格按照表格一步不落。例如，对于产生 `vector<4xf32>` 的 `vector.transfer_read` 或者 `vector.load`，可以直接把它转换成 `memref.load`。所以这两张表仍然只是便于理解的粗略划分。

除此之外，vector 方言里还有一些常见的操作没有这样分级，例如用来复制元素的 `vector.splat` 和 `vector.broadcast`，表示特殊内存读写模式的 `vector.{gather \| scatter}`，以及对 shape 进行变换的 `vector.reshape` 和 `vector.shape_cast`。本章不展开这些操作。vector 方言自己的[文档](https://mlir.llvm.org/docs/Dialects/Vector/)对它的宏观设计理念有介绍，可以配合本章阅读。

## 用展开和最小 pattern 完成 lowering

Vector 方言的特点决定了我们在这一抽象层次应当采用的方法。静态的维度尺寸使得利用向量展开把高维向量拆分成低维向量成为可能。完全展开可以产生足够的向量指令来填充计算单元；同时，展开之后不需要引入循环，流水线能够得到充分利用。同一个方言内部的不同层级，也让展开之后从高层抽象往低层抽象的转换变得机械化：我们只需要把这些转换写成简单的、最小化的折叠（folding）或者规范化（canonicalization）pattern。pattern 是 MLIR 中粒度最细的 IR 转换工具，它和 pass、pass pipeline 的关系在下一节说明。

## 变换的组织方式：pattern、pass 和 pass pipeline

Vector 方言中的各种变换，一般以两种形态存在：一对一的、机械化的操作转换，或者最小化的 canonicalization pattern。这样做想达到的目标有两个：各个转换彼此正交；各种转换能够有机地结合在一起。最小化的 pattern 也有助于代码测试和维护。

它带来的问题是各种功能散落在各处，对开发者、尤其是刚刚接触 MLIR 的开发者不够友好。我们需要把这些灵活的抽象和最小化的 pattern 恰当地组合在一起，让它们变得一致而且有条理，这并不是一个简单的任务。本章用一个实例来说明应当怎样做到这一点。

在 MLIR 中，这些变换按三种粒度组织：

- pattern 是粒度最细的 IR 转换工具。开发者把相关的 pattern 收集在一起，通过 `applyPatternsAndFoldGreedily()` 或者其他类似的 API 在 IR 上运行，来完成一个步骤。
- pass 是 IR 一致性和合法性的边界。一个 pass 里面可以含有很多不同的步骤，内部的步骤甚至可以产生不一致的 IR；但 pass 运行完成后，整个 IR 必须是合法的。
- 比 pass 粒度更大的是 pass pipeline。pass pipeline 组合不同的 pass，一步步完成整个代码生成流程。

pattern 的匹配和重写过程见 [14-matchAndRewrite](14-matchAndRewrite.md)，驱动这些 pattern 的工作表算法见 [16-驱动-工作表与监听者](16-驱动-工作表与监听者.md)。

## 实例：IREE 生成 SPIR-V 的 pass pipeline

实例取自 [`iree-org/iree@a8e4c38c`](https://github.com/iree-org/iree/commit/a8e4c38c) 中产生 SPIR-V 的 pass pipeline，针对下面两个函数分别举例：matmul 的入口函数是 `@dot`，convolution 的入口函数是 `@conv`。两个函数都是在主计算之后再减去一个同形状的张量。

```mlir
func.func @dot(%lhs: tensor<128x256xf32>, %rhs: tensor<256x64xf32>,
               %sub: tensor<128x64xf32>) -> tensor<128x64xf32> {
  %0 = "mhlo.dot"(%lhs, %rhs) : (tensor<128x256xf32>, tensor<256x64xf32>) -> tensor<128x64xf32>
  %1 = mhlo.subtract %0, %sub : tensor<128x64xf32>
  return %0 : tensor<128x64xf32>
}


func.func @conv(%input: tensor<1x224x224x3xf32>, %filter: tensor<3x3x3x32xf32>,
                %sub: tensor<1x112x112x32xf32>) -> tensor<1x112x112x32xf32> {
  %0 = mhlo.convolution(%input, %filter)
          dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
          window = {stride = [2, 2], pad = [[0, 1], [0, 1]], rhs_dilate = [1, 1]}
          {batch_group_count = 1 : i64, feature_group_count = 1 : i64}
        : (tensor<1x224x224x3xf32>, tensor<3x3x3x32xf32>) -> tensor<1x112x112x32xf32>
  %1 = mhlo.subtract %0, %sub : tensor<1x112x112x32xf32>
  return %1: tensor<1x112x112x32xf32>
}
```

`iree-compile` 的详细输出见两个 gist：[matmul 的完整输出](https://gist.github.com/antiagainst/d555247460af2e4e153e8087dcde7e80)和 [convolution 的完整输出](https://gist.github.com/antiagainst/dbdb1535c5cf0972ff50768f5579b0d2)。核心的 vector pass 的代码在 `compiler/src/iree/compiler/Codegen/SPIRV/SPIRVVectorize.cpp`（[源码](https://github.com/iree-org/iree/blob/a8e4c38c/compiler/src/iree/compiler/Codegen/SPIRV/SPIRVVectorize.cpp)），里面对每一步都有注释。

这个 pipeline 主要用来生成手机端 GPU 的代码，但它调用的大部分都是 MLIR 代码库中的函数，整体流程和 pattern 的顺序具有普适性。另外，生成 SPIR-V 意味着不能利用 LLVM 本身的编译器栈来进一步清理生成的向量指令，所以对向量层转换的要求更高：我们必须精确控制生成的 `vector` 操作。

`@dot` 的片段有一处和后面的 IR 不一致：片段里 `return` 返回的是 `%0`，也就是 `mhlo.dot` 的结果，而不是减法的结果 `%1`。后面各步的 IR 里都有这个减法，而且减法的结果被写回了输出张量，所以实际编译的程序应当返回的是 `%1`；本章没有改动这个片段。

下面省略向量化之前的步骤，也就是在张量上做的分块和融合；这部分内容见 [02-Linalg-Dialect与变换](02-Linalg-Dialect与变换.md)，原始的讨论见[作者的博客](https://www.lei.chat/posts/mlir-codegen-dialects-for-machine-learning-compilers/#tensors-tiling-and-fusion)。我们同样忽略外层用来分块和映射到硬件计算单元的循环，只着眼于循环内部。向量化之前的输入如下：[matmul 输入](https://gist.github.com/antiagainst/d555247460af2e4e153e8087dcde7e80#file-mhlo-dot-mlir-L245-L261)和 [convolution 输入](https://gist.github.com/antiagainst/dbdb1535c5cf0972ff50768f5579b0d2#file-mhlo-conv-mlir-L607-L644)。

```mlir
%14 = tensor.extract_slice ...
%15 = tensor.extract_slice %arg5...
%16 = linalg.fill {...} ins(%cst : f32) outs(%15 : tensor<4x4xf32>) -> tensor<4x4xf32>
%17 = tensor.extract_slice ...
%18 = tensor.extract_slice ...
%19 = scf.for %arg6 = %c0 to %c256 step %c4 iter_args(%arg7 = %16) -> (tensor<4x4xf32>) {
  %22 = tensor.extract_slice %17[0, %arg6] [4, 4] [1, 1] : tensor<4x256xf32> to tensor<4x4xf32>
  %23 = tensor.extract_slice %18[%arg6, 0] [4, 4] [1, 1] : tensor<256x4xf32> to tensor<4x4xf32>
  %24 = linalg.matmul {...}
        ins(%22, %23 : tensor<4x4xf32>, tensor<4x4xf32>)
        outs(%arg7 : tensor<4x4xf32>) -> tensor<4x4xf32>
  scf.yield %24 : tensor<4x4xf32>
}
%20 = linalg.generic {
  indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
  iterator_types = ["parallel", "parallel"]
} ins(%14 : tensor<4x4xf32>) outs(%19 : tensor<4x4xf32>) attrs =  {...} {
^bb0(%arg6: f32, %arg7: f32):
  %22 = arith.subf %arg7, %arg6 : f32
  linalg.yield %22 : f32
} -> tensor<4x4xf32>
%21 = tensor.insert_slice %20 into %arg5...


%26 = tensor.extract_slice ...
%27 = tensor.extract_slice %arg6...
%28 = linalg.fill {...} ins(%cst : f32) outs(%27 : tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
%35 = tensor.extract_slice ...
%36 = tensor.extract_slice ...
%37 = scf.for %arg7 = %c0 to %c3 step %c1 iter_args(%arg8 = %28) -> (tensor<1x1x2x4xf32>) {
  %40 = scf.for %arg9 = %c0 to %c3 step %c1 iter_args(%arg10 = %arg8) -> (tensor<1x1x2x4xf32>) {
    %49 = tensor.extract_slice ...
    %50 = tensor.pad %49 low[0, 0, 0, 0] high[0, %44, %48, 0] {
    ^bb0(%arg11: index, %arg12: index, %arg13: index, %arg14: index):
      tensor.yield %cst : f32
    } : tensor<1x?x?x3xf32> to tensor<1x1x3x3xf32>
    %51 = tensor.extract_slice ...
    %52 = linalg.conv_2d_nhwc_hwcf
          {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>}
          ins(%50, %51 : tensor<1x1x3x3xf32>, tensor<1x1x3x4xf32>)
          outs(%arg10 : tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
    scf.yield %52 : tensor<1x1x2x4xf32>
  }
  scf.yield %40 : tensor<1x1x2x4xf32>
}
%38 = linalg.generic {
  indexing_maps = [
    affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
    affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
  ],
  iterator_types = ["parallel", "parallel", "parallel", "parallel"]
} ins(%26 : tensor<1x1x2x4xf32>) outs(%37 : tensor<1x1x2x4xf32>) attrs =  {...} {
^bb0(%arg7: f32, %arg8: f32):
  %40 = arith.subf %arg8, %arg7 : f32
  linalg.yield %40 : f32
} -> tensor<1x1x2x4xf32>
%39 = tensor.insert_slice %38 into %arg6...
```

matmul 这一部分的结构是这样的。输出子块的形状是 `tensor<4x4xf32>`。循环之前，`linalg.fill` 用常量 `%cst` 把输出子块清零。`scf.for` 沿规约维度迭代，范围是 `%c0` 到 `%c256`，步长是 `%c4`；循环携带的值（`%arg7`）就是 4x4 的累加张量。循环体里对两个 4x4 的子块做 `linalg.matmul`，结果通过 `scf.yield` 传给下一次迭代。循环之后，`linalg.generic` 对两个张量逐元素做 `arith.subf`，对应入口函数里的 `mhlo.subtract`；结果由 `tensor.insert_slice` 写回。

convolution 这一部分的骨架相同，区别在循环体。输出子块是四维的 `tensor<1x1x2x4xf32>`。循环有两层，变量 `%arg7` 和 `%arg9` 都从 0 迭代到 3，步长是 1，外层循环的迭代值直接作为内层循环的迭代初值。循环体里先对输入子块做 `tensor.pad`：只在下标为 1 和 2 的两个维度的末尾填充，填充量 `%44`、`%48` 是动态的，填充值是 `%cst`，结果从 `tensor<1x?x?x3xf32>` 变成 `tensor<1x1x3x3xf32>`。然后用它和 filter 的子块（`tensor<1x1x3x4xf32>`）做 `linalg.conv_2d_nhwc_hwcf`，其中 `strides = dense<2>`、`dilations = dense<1>`，结果同样通过 `scf.yield` 传给下一次迭代。

## 第一步：向量化（Vectorization）

分块之后，我们得到具有静态维度尺寸的子块。向量化把这些子块上的 `linalg`、`tensor`、`memref` 操作转换成 `vector` 操作。这个过程会生成 `vector.transfer_read`，从张量或者 buffer 中读取高维的向量；生成 `vector`、`arith`、`math` 操作进行计算；之后生成 `vector.transfer_write`，把结果写回张量或者 buffer。

### 向量化 pattern 的来源

Linalg 的结构化操作（structured op）有统一的 pattern 来进行向量化，即 [`linalg::LinalgVectorizationPattern`](https://github.com/llvm/llvm-project/blob/4c186707/mlir/include/mlir/Dialect/Linalg/Transforms/Transforms.h#L925-L948)，它声明在 `mlir/include/mlir/Dialect/Linalg/Transforms/Transforms.h`。能做到这一点，有赖于 linalg structured op 背后的设计思想：[named op](https://github.com/llvm/llvm-project/blob/4c186707/mlir/python/mlir/dialects/linalg/opdsl/ops/core_named_ops.py) 只是 `linalg.generic` op 之上的语法糖。因此所有的操作都可以用 [`vectorizeAsLinalgGeneric()`](https://github.com/llvm/llvm-project/blob/4c186707/mlir/lib/Dialect/Linalg/Transforms/Vectorization.cpp#L614)（`mlir/lib/Dialect/Linalg/Transforms/Vectorization.cpp`）来进行向量化。唯一的特例是 convolution，因为它有着独特的 indexing map，原因在后面说明。

其他的 `linalg`、`tensor`、`memref` 操作需要各自独立的 pattern。例如，[`linalg::populatePadOpVectorizationPatterns()`](https://github.com/llvm/llvm-project/blob/4c186707/mlir/include/mlir/Dialect/Linalg/Transforms/Transforms.h#L1209-L1216) 提供向量化 `tensor.pad` 操作的 pattern。不过，因为上游的 pattern 不能满足手机端 GPU 的特殊需要，作者在 IREE 代码库里[另外写了 pattern](https://github.com/iree-org/iree/blob/a8e4c38c/compiler/src/iree/compiler/Codegen/SPIRV/SPIRVVectorizePad.cpp)（`compiler/src/iree/compiler/Codegen/SPIRV/SPIRVVectorizePad.cpp`），在向量化的时候生成 `scf.if`，判断是否越界，从而决定是否读取内存。

总的来说，完成向量化就是把感兴趣的操作的向量化 pattern 收集在一起。这些 pattern 存在于各种 `populate*Patterns()` API 之中。有时候我们还需要自己写一些 pattern，来实现上游没有提供的向量化方式。因为 MLIR 的模块化，组合这些 pattern 是非常简单的。

### matmul 向量化之后的 IR

向量化之后的 [matmul](https://gist.github.com/antiagainst/d555247460af2e4e153e8087dcde7e80#file-mhlo-dot-mlir-L303-L322) 和 [convolution](https://gist.github.com/antiagainst/dbdb1535c5cf0972ff50768f5579b0d2#file-mhlo-conv-mlir-L763-L848) 分别如下。先看 matmul：

```mlir
%14 = tensor.extract_slice ...
%15 = tensor.extract_slice %arg5...
%16 = vector.transfer_write %cst, %15[%c0, %c0] {in_bounds = [true, true]} : vector<4x4xf32>, tensor<4x4xf32>
%17 = tensor.extract_slice ...
%18 = tensor.extract_slice ...
%19 = scf.for %arg6 = %c0 to %c256 step %c4 iter_args(%arg7 = %16) -> (tensor<4x4xf32>) {
  %25 = tensor.extract_slice %17[0, %arg6] [4, 4] [1, 1] : tensor<4x256xf32> to tensor<4x4xf32>
  %26 = tensor.extract_slice %18[%arg6, 0] [4, 4] [1, 1] : tensor<256x4xf32> to tensor<4x4xf32>
  %27 = vector.transfer_read %25[%c0, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<4x4xf32>
  %28 = vector.transfer_read %26[%c0, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<4x4xf32>
  %29 = vector.transfer_read %arg7[%c0, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<4x4xf32>
  %30 = vector.contract {
          indexing_maps = [
            affine_map<(d0, d1, d2) -> (d0, d2)>,
            affine_map<(d0, d1, d2) -> (d2, d1)>,
            affine_map<(d0, d1, d2) -> (d0, d1)>
          ],
          iterator_types = ["parallel", "parallel", "reduction"],
          kind = #vector.kind<add>
        } %27, %28, %29 : vector<4x4xf32>, vector<4x4xf32> into vector<4x4xf32>
  %31 = vector.transfer_write %30, %arg7[%c0, %c0] {in_bounds = [true, true]} : vector<4x4xf32>, tensor<4x4xf32>
  scf.yield %31 : tensor<4x4xf32>
}
%20 = vector.transfer_read %14[%c0, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<4x4xf32>
%21 = vector.transfer_read %19[%c0, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<4x4xf32>
%22 = arith.subf %21, %20 : vector<4x4xf32>
%23 = vector.transfer_write %22, %19[%c0, %c0] {in_bounds = [true, true]} : vector<4x4xf32>, tensor<4x4xf32>
%24 = tensor.insert_slice %23 into %arg5...
```

向量化把三个 linalg 操作分别换成了对应的 `vector` 操作。

- `linalg.fill` 变成一个 `vector.transfer_write`（`%16`），把常量向量 `%cst` 写进输出子块。
- `linalg.matmul` 变成三个 `vector.transfer_read`（`%27`、`%28`、`%29`，分别读入左矩阵、右矩阵和累加值，结果都是 `vector<4x4xf32>`）、一个 `vector.contract`（`%30`）和一个 `vector.transfer_write`（`%31`，把结果写回 `%arg7`）。`vector.contract` 的 `indexing_maps` 和 `linalg.matmul` 的三个 indexing map 相同；`iterator_types` 是两个 parallel 维度加一个 reduction 维度；`kind = #vector.kind<add>` 表示按加法累加。
- 做 `arith.subf` 的 `linalg.generic` 变成两个 `vector.transfer_read`（`%20`、`%21`）、一个作用在 `vector<4x4xf32>` 上的 `arith.subf`（`%22`）和一个 `vector.transfer_write`（`%23`）。

每一步 linalg 计算都被改写成了读入向量、用向量计算、写回的形式。循环携带的值仍然是张量 `tensor<4x4xf32>`，所以每次迭代都要用 transfer 操作把累加值读出来，计算之后再写回去。

### convolution 向量化之后的 IR

```mlir
%26 = tensor.extract_slice ...
%27 = tensor.extract_slice %arg6...
%28 = vector.transfer_write %cst, %27[%c0, %c0, %c0, %c0] {in_bounds = [true, true, true, true]} : vector<1x1x2x4xf32>, tensor<1x1x2x4xf32>
%35 = tensor.extract_slice ...
%36 = tensor.extract_slice ...
%37 = scf.for %arg7 = %c0 to %c3 step %c1 iter_args(%arg8 = %28) -> (tensor<1x1x2x4xf32>) {
  %43 = scf.for %arg9 = %c0 to %c3 step %c1 iter_args(%arg10 = %arg8) -> (tensor<1x1x2x4xf32>) {
    %50 = tensor.extract_slice ...
    %56 = scf.if ... -> (vector<3xf32>) {
      %93 = vector.transfer_read %50[%c0, %c0, %c0, %c0], %cst_2 {in_bounds = [true]} : tensor<1x?x?x3xf32>, vector<3xf32>
      scf.yield %93 : vector<3xf32>
    } else {
      scf.yield %cst_1 : vector<3xf32>
    }
    %57 = vector.insert_strided_slice %56, %cst_0 {offsets = [0, 0], strides = [1]} : vector<3xf32> into vector<3x3xf32>
    %61 = scf.if ... -> (vector<3xf32>) {
      %93 = vector.transfer_read %50[%c0, %c0, %c1, %c0], %cst_2 {in_bounds = [true]} : tensor<1x?x?x3xf32>, vector<3xf32>
      scf.yield %93 : vector<3xf32>
    } else {
      scf.yield %cst_1 : vector<3xf32>
    }
    %62 = vector.insert_strided_slice %61, %57 {offsets = [1, 0], strides = [1]} : vector<3xf32> into vector<3x3xf32>
    %66 = scf.if ... -> (vector<3xf32>) {
      %93 = vector.transfer_read %50[%c0, %c0, %c2, %c0], %cst_2 {in_bounds = [true]} : tensor<1x?x?x3xf32>, vector<3xf32>
      scf.yield %93 : vector<3xf32>
    } else {
      scf.yield %cst_1 : vector<3xf32>
    }
    %67 = vector.insert_strided_slice %66, %62 {offsets = [2, 0], strides = [1]} : vector<3xf32> into vector<3x3xf32>
    %68 = linalg.init_tensor [1, 1, 3, 3] : tensor<1x1x3x3xf32>
    %69 = vector.transfer_write %67, %68[%c0, %c0, %c0, %c0] {in_bounds = [true, true]} : vector<3x3xf32>, tensor<1x1x3x3xf32>
    %70 = tensor.extract_slice %36[%arg7, %arg9, 0, 0] [1, 1, 3, 4] [1, 1, 1, 1] : tensor<3x3x3x4xf32> to tensor<1x1x3x4xf32>
    %71 = vector.transfer_read %70[%c0, %c0, %c0, %c0], %cst_2 {in_bounds = [true, true]} : tensor<1x1x3x4xf32>, vector<3x4xf32>
    %72 = vector.extract_strided_slice %71 {offsets = [0, 0], sizes = [1, 4], strides = [1, 1]} : vector<3x4xf32> to vector<1x4xf32>
    %73 = vector.extract_strided_slice %71 {offsets = [1, 0], sizes = [1, 4], strides = [1, 1]} : vector<3x4xf32> to vector<1x4xf32>
    %74 = vector.extract_strided_slice %71 {offsets = [2, 0], sizes = [1, 4], strides = [1, 1]} : vector<3x4xf32> to vector<1x4xf32>
    %75 = vector.transfer_read %69[%c0, %c0, %c0, %c0], %cst_2 {in_bounds = [true, true]} : tensor<1x1x3x3xf32>, vector<1x3xf32>
    %76 = vector.transfer_read %arg10[%c0, %c0, %c0, %c0], %cst_2 {in_bounds = [true, true]} : tensor<1x1x2x4xf32>, vector<1x4xf32>
    %77 = vector.extract_strided_slice %75 {offsets = [0, 0], sizes = [1, 1], strides = [1, 1]} : vector<1x3xf32> to vector<1x1xf32>
    %78 = vector.contract {
            indexing_maps = [
              affine_map<(d0, d1, d2) -> (d0, d2)>,
              affine_map<(d0, d1, d2) -> (d2, d1)>,
              affine_map<(d0, d1, d2) -> (d0, d1)>
            ],
            iterator_types = ["parallel", "parallel", "reduction"],
            kind = #vector.kind<add>
          } %77, %72, %76 : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
    %79 = vector.extract_strided_slice %75 {offsets = [0, 1], sizes = [1, 1], strides = [1, 1]} : vector<1x3xf32> to vector<1x1xf32>
    %80 = vector.contract {...} %79, %73, %78 : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
    %81 = vector.extract_strided_slice %75 {offsets = [0, 2], sizes = [1, 1], strides = [1, 1]} : vector<1x3xf32> to vector<1x1xf32>
    %82 = vector.contract {...} %81, %74, %80 : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
    %83 = vector.transfer_write %82, %arg10[%c0, %c0, %c0, %c0] {in_bounds = [true, true]} : vector<1x4xf32>, tensor<1x1x2x4xf32>
    %84 = vector.transfer_read %69[%c0, %c0, %c2, %c0], %cst_2 {in_bounds = [true, true]} : tensor<1x1x3x3xf32>, vector<1x3xf32>
    %85 = vector.transfer_read %arg10[%c0, %c0, %c1, %c0], %cst_2 {in_bounds = [true, true]} : tensor<1x1x2x4xf32>, vector<1x4xf32>
    %86 = vector.extract_strided_slice %84 {offsets = [0, 0], sizes = [1, 1], strides = [1, 1]} : vector<1x3xf32> to vector<1x1xf32>
    %87 = vector.contract {...} %86, %72, %85 : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
    %88 = vector.extract_strided_slice %84 {offsets = [0, 1], sizes = [1, 1], strides = [1, 1]} : vector<1x3xf32> to vector<1x1xf32>
    %89 = vector.contract {...} %88, %73, %87 : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
    %90 = vector.extract_strided_slice %84 {offsets = [0, 2], sizes = [1, 1], strides = [1, 1]} : vector<1x3xf32> to vector<1x1xf32>
    %91 = vector.contract {...} %90, %74, %89 : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
    %92 = vector.transfer_write %91, %83[%c0, %c0, %c1, %c0] {in_bounds = [true, true]} : vector<1x4xf32>, tensor<1x1x2x4xf32>
    scf.yield %92 : tensor<1x1x2x4xf32>
  }
  scf.yield %43 : tensor<1x1x2x4xf32>
}
%38 = vector.transfer_read %26[%c0, %c0, %c0, %c0], %cst_2 {in_bounds = [true, true, true, true]} : tensor<1x1x2x4xf32>, vector<1x1x2x4xf32>
%39 = vector.transfer_read %37[%c0, %c0, %c0, %c0], %cst_2 {in_bounds = [true, true, true, true]} : tensor<1x1x2x4xf32>, vector<1x1x2x4xf32>
%40 = arith.subf %39, %38 : vector<1x1x2x4xf32>
%41 = vector.transfer_write %40, %37[%c0, %c0, %c0, %c0] {in_bounds = [true, true, true, true]} : vector<1x1x2x4xf32>, tensor<1x1x2x4xf32>
%42 = tensor.insert_slice %41 into %arg6...
```

上例中 convolution 生成的代码比 matmul 更复杂，产生的操作也远比 matmul 多。一部分复杂度来自 padding：向量化 `tensor.pad` 时生成了很多 `scf.if`（`%56`、`%61`、`%66`），用来在读取的时候判断是否越界；一个分支里做 `vector.transfer_read`，另一个分支里直接得到常量 `%cst_1`。另一部分复杂度来自 convolution 本身的计算特性。

循环体的内容可以分成四段。

1. **准备输入窗口。** 三个 `scf.if` 各读入输入子块最后一个维度上的 3 个元素（`vector<3xf32>`）；三次 `vector.insert_strided_slice`（`%57`、`%62`、`%67`）把它们拼成一个 `vector<3x3xf32>`；`vector.transfer_write`（`%69`）再把它写进用 `linalg.init_tensor` 创建的 `tensor<1x1x3x3xf32>`。这一段对应向量化之前的 `tensor.pad`。
2. **读入 filter。** `%70` 从 filter 中取出 `%arg7`、`%arg9` 指定的位置上的 `tensor<1x1x3x4xf32>` 子块，读成 `vector<3x4xf32>`（`%71`），再用三次 `vector.extract_strided_slice` 按输入通道拆成三个 `vector<1x4xf32>`（`%72`–`%74`）。
3. **对第一个输出位置做乘加。** 从输入窗口中读出一个 `vector<1x3xf32>`（`%75`），用 `vector.extract_strided_slice` 从中逐个取出 `vector<1x1xf32>`，分别和三个输入通道的 filter 做 `vector.contract`。三个 contract 首尾相接：第一个的累加值是从 `%arg10` 读入的 `%76`，`%80` 以 `%78` 的结果作为累加值，`%82` 以 `%80` 的结果作为累加值。结果由 `%83` 写回 `%arg10` 的同一个位置。
4. **对第二个输出位置做同样的乘加。** 从输入窗口的另一个位置读出一个 `vector<1x3xf32>`（`%84`），做三个 contract（`%87`、`%89`、`%91`），累加值从 `%arg10` 的第二个位置读入（`%85`），结果由 `%92` 写回。

也就是说，在 `%arg7`、`%arg9` 这两个循环变量固定之后，每个输出位置上做的是输入窗口里的元素和 filter 之间的矩阵乘法：每个 `vector.contract` 把输入窗口中的一个元素（`vector<1x1xf32>`）和 filter 在一个输入通道上的 4 个值（`vector<1x4xf32>`，对应 4 个输出通道）相乘，累加到输出的 4 个通道上；3 个输入通道的 3 次累加由 3 个 contract 依次完成。

### Indexing map 与 projected permutation

上面这些操作有一个共同的特性：它们都支持通过 indexing affine map 来表达访问模式。structured op 有这个特性，`vector` 的 transfer 操作也有，`vector.contract` 同样有。这些 indexing map 可以表示转置以及各种内存读写模式。区别在于，`vector` 操作要求它的 indexing map 是 projected permutation（投影置换），也就是一个不含符号（symbol-less）的 permutation map 的子集或者投影；linalg structured op 则没有这个要求。这体现了 `vector` 操作更接近底层机器，它的抽象有更多的限制。

对比 [`linalg.matmul`](https://github.com/llvm/llvm-project/blob/4c186707/mlir/include/mlir/Dialect/Linalg/IR/LinalgNamedStructuredOps.yaml#L192-L194) 和 [`linalg.conv2d_nhwc_hwcf`](https://github.com/llvm/llvm-project/blob/4c186707/mlir/include/mlir/Dialect/Linalg/IR/LinalgNamedStructuredOps.yaml#L1268-L1273)（两者都定义在 `mlir/include/mlir/Dialect/Linalg/IR/LinalgNamedStructuredOps.yaml`）的 indexing maps：

```yaml
- affine_map<(m, n, k)[s0, s1, s2] -> (m, k)>
- affine_map<(m, n, k)[s0, s1, s2] -> (k, n)>
- affine_map<(m, n, k)[s0, s1, s2] -> (m, n)>


// oh/ow: output height/width, fh/fw: filter height/width
// sh/sw: stride height/width, dh/dw: dilation height/width
// ic/oc: input/output channel, n: batch
- affine_map<(n, oh, ow, oc, fh, fw, ic)[s0, s1, s2, s3, dh, s5, sw, s7, dw, s9, s10]
  -> (n, oh * sh + fh * dh, ow * sw + fw * dw, ic)>
- affine_map<(n, oh, ow, oc, fh, fw, ic)[s0, s1, sh, s3, dh, s5, sw, s7, dw, s9, s10]
  -> (fh, fw, ic, oc)>
- affine_map<(n, oh, ow, oc, fh, fw, ic)[s0, s1, sh, s3, dh, s5, sw, s7, dw, s9, s10]
  -> (n, oh, ow, oc)>
```

matmul 的三个 indexing map，结果的每个维度都直接是某一个循环变量（`m`、`n` 或者 `k`）。convolution 的 `input` 的访问模式是 `(n, oh * sh + fh * dh, ow * sw + fw * dw, ic)`：结果的维度是循环变量乘上步长或者膨胀系数之后再相加得到的。这样的表达式不是 projected permutation，所以没办法在 `vector` 操作的 indexing map 中表示出来。

### 把 1x1 filter 的 convolution 当作 matmul

处理 convolution 时经常用到的一个做法，是把 filter 的两个 window 维度（`fh`、`fw`）按尺寸 1 分块。分块之后，内部的 convolution 的 filter 就是 1x1 的，这时就可以像对 matmul 一样对它向量化。从 indexing map 的角度讲，1x1 的 filter 意味着 `fh == fw == 0`，indexing map 会简化成 `(n, oh * sh, ow * sw, ic)`，其中 `sh` 和 `sw` 都是常数。这也是上面的 convolution 例子多出两个循环的原因：两个循环变量 `%arg7` 和 `%arg9` 分别遍历 filter 的两个 window 维度。

不过，对 filter 的 window 维度按尺寸 1 分块只是第一步。如果步长（`sh`/`sw`）不是 1，对 `input` 的读取依然不是连续的，所以还需要进一步展开输出的 window 维度（`oh`/`ow`）来简化问题。展开之后，`input` 的 indexing map 变成 `(n, <constant>, <constant>, ic)`，这已经完全是 matmul 中 `(m, k)` 的形式了。上面的 IR 就是这样得到的：输出子块在 `ow` 方向上有 2 个位置，向量化之后它们各对应一组 `vector.contract`。两组 contract 读入的输入向量分别是 `%75` 和 `%84`，它们读取输入窗口 `%69` 时，第三个下标分别是 `%c0` 和 `%c2`，相差的 2 就是步长。

对输出 window 维度的展开是向量化 pattern 的一部分。一般而言不希望这样做，因为我们希望向量化的 pattern 是最小化和机械化的；向量展开有单独的 pattern，就是下一步要讲的展开。但对 convolution，现在这是不可能的。这也是以后统一向量化需要解决的一个问题。

向量化之后，convolution 也被转换成了 `vector.contract`，形式更加繁复，本质上却和 matmul 一样。所以下面的各步只以 matmul 为例。convolution 的整个转换流程可以在 [gist](https://gist.github.com/antiagainst/dbdb1535c5cf0972ff50768f5579b0d2) 中看到。

## 第二步：展开（Unrolling）

之后的大步骤是向量展开。如前所述，因为维度尺寸是静态常量，我们可以依靠展开把高维向量转换成低维向量。这一步骤符合 vector 方言的抽象层次和目标：在一个 SIMD/SIMT 计算单元上最优地利用寄存器和向量指令。**展开让我们能够把大的高维向量存入小的低维寄存器中，并产生足够的线性排列的向量指令来高效利用 SIMD/SIMT 流水线。**

### 展开的 pattern 和控制方式

在 MLIR 中，向量展开对应的 pattern 定义在 [`vector::populateVectorUnrollPatterns()`](https://github.com/llvm/llvm-project/blob/4c186707/mlir/include/mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h#L304-L335) 中，它声明在 `mlir/include/mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h`；具体[实现](https://github.com/llvm/llvm-project/blob/4c186707/mlir/lib/Dialect/Vector/Transforms/VectorUnrollDistribute.cpp#L823-L829)则分布在各个操作自己的 pattern 里（`mlir/lib/Dialect/Vector/Transforms/VectorUnrollDistribute.cpp`）。可以展开的操作会实现 [`VectorUnrollOpInterface`](https://github.com/llvm/llvm-project/blob/4c186707/mlir/include/mlir/Interfaces/VectorInterfaces.td#L18-L46)（`mlir/include/mlir/Interfaces/VectorInterfaces.td`），并实现 `getShapeForUnroll()` 方法，指定应当使用哪个输入或者输出向量的形状，作为展开所依据的原始尺寸。

向量展开在使用时可以通过 [`UnrollVectorOptions`](https://github.com/llvm/llvm-project/blob/4c186707/mlir/include/mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h#L102-L144) 来控制，它声明在同一个头文件里。其中 `setNativeShapeFn()` 接受一个函数，用来指定每个 `vector` 操作在硬件目标上的原生尺寸（native shape）。比如，我们可以把 `vector.contract` 除最后一个 parallel 维度之外的其他所有维度的展开尺寸都设置为 1，最后一个 parallel 维度则设置为 4。这样，所有的 `vector.contract` 操作都会被展开成输入向量只含 4 个元素的形式，之后我们就可以把它们 lowering 到 `vector.fma` 操作了。

对用于内存访问的 transfer 操作做展开，和对用于计算的其他操作做展开，可能会需要不同的维度尺寸，在针对 GPU 的代码生成时尤其如此。对 GPU 而言，我们通常希望每次读取 128 比特，以便内存访问合并（memory coalescing），所以需要根据元素的比特数来确定原生向量可以包含的元素个数。比如，对 `f32` 而言使用 `vector<4xf32>`，对 `f16` 而言使用 `vector<8xf16>`。

### 展开后的 matmul

向量展开的结果有三个特征：它会生成一系列同一种 `vector` 操作；这些操作的输入是用 `vector.extract_strided_slice` 操作产生的、原生尺寸的向量；计算的结果通过 `vector.insert_strided_slice` 操作插回一个原尺寸的向量。

展开后，matmul 的例子[变成](https://gist.github.com/antiagainst/d555247460af2e4e153e8087dcde7e80#file-mhlo-dot-mlir-L489-L570)：

```mlir
%14 = tensor.extract_slice ...
%15 = tensor.extract_slice %arg5...
%16 = vector.extract_strided_slice %cst {offsets = [0, 0], sizes = [1, 4], strides = [1, 1]} : vector<4x4xf32> to vector<1x4xf32>
%17 = vector.transfer_write %16, %15[%c0, %c0] {in_bounds = [true, true]} : vector<1x4xf32>, tensor<4x4xf32>
%18 = vector.extract_strided_slice %cst {offsets = [1, 0], sizes = [1, 4], strides = [1, 1]} : vector<4x4xf32> to vector<1x4xf32>
%19 = vector.transfer_write %18, %17[%c1, %c0] {in_bounds = [true, true]} : vector<1x4xf32>, tensor<4x4xf32>
%20 = vector.extract_strided_slice %cst {offsets = [2, 0], sizes = [1, 4], strides = [1, 1]} : vector<4x4xf32> to vector<1x4xf32>
%21 = vector.transfer_write %20, %19[%c2, %c0] {in_bounds = [true, true]} : vector<1x4xf32>, tensor<4x4xf32>
%22 = vector.extract_strided_slice %cst {offsets = [3, 0], sizes = [1, 4], strides = [1, 1]} : vector<4x4xf32> to vector<1x4xf32>
%23 = vector.transfer_write %22, %21[%c3, %c0] {in_bounds = [true, true]} : vector<1x4xf32>, tensor<4x4xf32>
%24 = tensor.extract_slice %9[%arg2, 0] [4, 256] [1, 1] : tensor<8x256xf32> to tensor<4x256xf32>
%25 = tensor.extract_slice %10[0, %arg4] [256, 4] [1, 1] : tensor<256x32xf32> to tensor<256x4xf32>
%26 = scf.for %arg6 = %c0 to %c256 step %c4 iter_args(%arg7 = %23) -> (tensor<4x4xf32>) {
  %44 = tensor.extract_slice ...
  %45 = tensor.extract_slice ...
  %46 = vector.transfer_read %44[%c0, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<1x4xf32>
  %47 = vector.transfer_read %44[%c1, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<1x4xf32>
  %48 = vector.transfer_read %44[%c2, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<1x4xf32>
  %49 = vector.transfer_read %44[%c3, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<1x4xf32>
  %50 = vector.transfer_read %45[%c0, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<1x4xf32>
  %51 = vector.transfer_read %45[%c1, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<1x4xf32>
  %52 = vector.transfer_read %45[%c2, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<1x4xf32>
  %53 = vector.transfer_read %45[%c3, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<1x4xf32>
  %54 = vector.transfer_read %arg7[%c0, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<1x4xf32>
  %55 = vector.transfer_read %arg7[%c1, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<1x4xf32>
  %56 = vector.transfer_read %arg7[%c2, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<1x4xf32>
  %57 = vector.transfer_read %arg7[%c3, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<1x4xf32>
  %58 = vector.extract_strided_slice %46 {offsets = [0, 0], sizes = [1, 1], strides = [1, 1]} : vector<1x4xf32> to vector<1x1xf32>
  %59 = vector.contract {...} %58, %50, %54 : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
  %60 = vector.extract_strided_slice %46 {offsets = [0, 1], sizes = [1, 1], strides = [1, 1]} : vector<1x4xf32> to vector<1x1xf32>
  %61 = vector.contract {...} %60, %51, %59 : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
  %62 = vector.extract_strided_slice %46 {offsets = [0, 2], sizes = [1, 1], strides = [1, 1]} : vector<1x4xf32> to vector<1x1xf32>
  %63 = vector.contract {...} %62, %52, %61 : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
  %64 = vector.extract_strided_slice %46 {offsets = [0, 3], sizes = [1, 1], strides = [1, 1]} : vector<1x4xf32> to vector<1x1xf32>
  %65 = vector.contract {...} %64, %53, %63 : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
  %66 = vector.extract_strided_slice %47 {offsets = [0, 0], sizes = [1, 1], strides = [1, 1]} : vector<1x4xf32> to vector<1x1xf32>
  %67 = vector.contract {...} %66, %50, %55 : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
  %68 = vector.extract_strided_slice %47 {offsets = [0, 1], sizes = [1, 1], strides = [1, 1]} : vector<1x4xf32> to vector<1x1xf32>
  %69 = vector.contract {...} %68, %51, %67 : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
  %70 = vector.extract_strided_slice %47 {offsets = [0, 2], sizes = [1, 1], strides = [1, 1]} : vector<1x4xf32> to vector<1x1xf32>
  %71 = vector.contract {...} %70, %52, %69 : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
  %72 = vector.extract_strided_slice %47 {offsets = [0, 3], sizes = [1, 1], strides = [1, 1]} : vector<1x4xf32> to vector<1x1xf32>
  %73 = vector.contract {...} %72, %53, %71 : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
  %74 = vector.extract_strided_slice %48 {offsets = [0, 0], sizes = [1, 1], strides = [1, 1]} : vector<1x4xf32> to vector<1x1xf32>
  %75 = vector.contract {...} %74, %50, %56 : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
  %76 = vector.extract_strided_slice %48 {offsets = [0, 1], sizes = [1, 1], strides = [1, 1]} : vector<1x4xf32> to vector<1x1xf32>
  %77 = vector.contract {...} %76, %51, %75 : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
  %78 = vector.extract_strided_slice %48 {offsets = [0, 2], sizes = [1, 1], strides = [1, 1]} : vector<1x4xf32> to vector<1x1xf32>
  %79 = vector.contract {...} %78, %52, %77 : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
  %80 = vector.extract_strided_slice %48 {offsets = [0, 3], sizes = [1, 1], strides = [1, 1]} : vector<1x4xf32> to vector<1x1xf32>
  %81 = vector.contract {...} %80, %53, %79 : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
  %82 = vector.extract_strided_slice %49 {offsets = [0, 0], sizes = [1, 1], strides = [1, 1]} : vector<1x4xf32> to vector<1x1xf32>
  %83 = vector.contract {...} %82, %50, %57 : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
  %84 = vector.extract_strided_slice %49 {offsets = [0, 1], sizes = [1, 1], strides = [1, 1]} : vector<1x4xf32> to vector<1x1xf32>
  %85 = vector.contract {...} %84, %51, %83 : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
  %86 = vector.extract_strided_slice %49 {offsets = [0, 2], sizes = [1, 1], strides = [1, 1]} : vector<1x4xf32> to vector<1x1xf32>
  %87 = vector.contract {...} %86, %52, %85 : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
  %88 = vector.extract_strided_slice %49 {offsets = [0, 3], sizes = [1, 1], strides = [1, 1]} : vector<1x4xf32> to vector<1x1xf32>
  %89 = vector.contract {...} %88, %53, %87 : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
  %90 = vector.transfer_write %65, %arg7[%c0, %c0] {in_bounds = [true, true]} : vector<1x4xf32>, tensor<4x4xf32>
  %91 = vector.transfer_write %73, %90[%c1, %c0] {in_bounds = [true, true]} : vector<1x4xf32>, tensor<4x4xf32>
  %92 = vector.transfer_write %81, %91[%c2, %c0] {in_bounds = [true, true]} : vector<1x4xf32>, tensor<4x4xf32>
  %93 = vector.transfer_write %89, %92[%c3, %c0] {in_bounds = [true, true]} : vector<1x4xf32>, tensor<4x4xf32>
  scf.yield %93 : tensor<4x4xf32>
}
%27 = vector.transfer_read %14[%c0, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<1x4xf32>
%28 = vector.transfer_read %14[%c1, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<1x4xf32>
%29 = vector.transfer_read %14[%c2, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<1x4xf32>
%30 = vector.transfer_read %14[%c3, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<1x4xf32>
%31 = vector.transfer_read %26[%c0, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<1x4xf32>
%32 = vector.transfer_read %26[%c1, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<1x4xf32>
%33 = vector.transfer_read %26[%c2, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<1x4xf32>
%34 = vector.transfer_read %26[%c3, %c0], %cst_0 {in_bounds = [true, true]} : tensor<4x4xf32>, vector<1x4xf32>
%35 = arith.subf %31, %27 : vector<1x4xf32>
%36 = arith.subf %32, %28 : vector<1x4xf32>
%37 = arith.subf %33, %29 : vector<1x4xf32>
%38 = arith.subf %34, %30 : vector<1x4xf32>
%39 = vector.transfer_write %35, %26[%c0, %c0] {in_bounds = [true, true]} : vector<1x4xf32>, tensor<4x4xf32>
%40 = vector.transfer_write %36, %39[%c1, %c0] {in_bounds = [true, true]} : vector<1x4xf32>, tensor<4x4xf32>
%41 = vector.transfer_write %37, %40[%c2, %c0] {in_bounds = [true, true]} : vector<1x4xf32>, tensor<4x4xf32>
%42 = vector.transfer_write %38, %41[%c3, %c0] {in_bounds = [true, true]} : vector<1x4xf32>, tensor<4x4xf32>
%43 = tensor.insert_slice %42 into %arg5...
```

和展开之前相比，循环体里的变化有两处。上一步中读入两个操作数和累加值的三个 `vector<4x4xf32>`（向量化之后的 IR 里的 `%27`、`%28`、`%29`）各被拆成四次按行读取，每次读入一个 `vector<1x4xf32>`（`%46`–`%57`）；原来的一个 `vector.contract` 被拆成 16 个（`%59`–`%89`）。

每个 contract 的三个操作数分别取自左矩阵的某一行、右矩阵的某一行和输出的某一行。以输出的第 0 行为例：左操作数是从第 0 行（`%46`）里用 `vector.extract_strided_slice` 依次取出的 4 个 `vector<1x1xf32>`（`%58`、`%60`、`%62`、`%64`），右操作数是右矩阵的四行（`%50`–`%53`），累加值的初值是输出第 0 行的读入值 `%54`。四个 contract 依次以 `%54`、`%59`、`%61`、`%63` 为累加值，得到第 0 行的结果 `%65`。输出另外三行的结果分别是 `%73`、`%81`、`%89`，这四个结果再用四次 `vector.transfer_write`（`%90`–`%93`）写回 `%arg7` 的第 0 到第 3 行。

循环之外也做了同样的拆分。循环之前对输出清零的一次 `vector.transfer_write` 变成四次（`%17`、`%19`、`%21`、`%23`），每次先用 `vector.extract_strided_slice` 从常量 `%cst` 中取出一行；循环之后的 `arith.subf` 变成四个作用在 `vector<1x4xf32>` 上的 `arith.subf`（`%35`–`%38`），相应的读取和写回也各变成四次。

尽管这里用的仍然是高层次的、与目标硬件无关的 `vector` 操作，经过向量展开之后，IR 离最终形态已经非常接近了。不过在 lowering 到低层次的目标硬件相关的操作之前，我们还需要对这个 IR 做一些清理：

1. 各个 `vector` 操作的输入输出向量依然超过一维，例如 `vector<1x4xf32>`，虽然多出来的那个维度的大小是 1。我们需要把这些向量都转换成普通的一维向量。
2. 内层循环开始前，有 `vector.transfer_write` 操作对输出张量清零；之后在第一次循环内部，我们又用 `vector.transfer_read` 操作从张量中重新读取。我们可以通过 Hoisting（外提）把配对的 transfer 操作移到循环之外，取消配对的 transfer write-read 操作，避免通过张量传递数据，从而避免额外的访存。

## 第三步：去掉高维向量中的单位维度

在 Hoisting 之前，我们需要先处理各个多维向量中尺寸为 1 的维度（单位维度）。这是因为 Hoisting 会把向量变成循环携带的（loop carried）值。到那时，这些向量的类型会同时出现在 `scf.for` 的 `iter_args`、循环体内的操作和 `scf.yield` 里，循环本身就会成为后续各种 IR 变换的边界。这时再去掉这些单位维度并清理 IR，就需要写跨循环的 pattern，而这种 pattern 一般难写、难读、难维护。

每个操作的清理由不同的 pattern 实现。[`vector::populateCastAwayVectorLeadingOneDimPatterns()`](https://github.com/llvm/llvm-project/blob/4c186707/mlir/lib/Dialect/Vector/Transforms/VectorDropLeadUnitDim.cpp#L438-L447) 是这类 pattern 的收集函数，实现在 `mlir/lib/Dialect/Vector/Transforms/VectorDropLeadUnitDim.cpp`。

对于一些输入 IR，我们可能会遇到 `vector.insert_strided_slice` 操作把一维的原生向量插回高维向量的情况。前面的 pattern 并不能处理这种情况，我们进一步需要使用 [`vector::populateVectorInsertExtractStridedSliceDecompositionPatterns()`](https://github.com/llvm/llvm-project/blob/4c186707/mlir/include/mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h#L258-L281) 来拆分剩下的高维向量，它声明在 `mlir/include/mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h`。这是一种 lowering，它按照前面两张表格中的层级，从 `vector.{insert | extract}_strided_slice` 操作产生 `vector.{insert | extract}` 操作。

经由上面的步骤，matmul 的例子[变成](https://gist.github.com/antiagainst/d555247460af2e4e153e8087dcde7e80#file-mhlo-dot-mlir-L745-L826)：

```mlir
%14 = tensor.extract_slice ...
%15 = tensor.extract_slice %arg5...
%16 = vector.transfer_write %cst, %15[%c0, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%17 = vector.transfer_write %cst, %16[%c1, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%18 = vector.transfer_write %cst, %17[%c2, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%19 = vector.transfer_write %cst, %18[%c3, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%20 = tensor.extract_slice ...
%21 = tensor.extract_slice ...
%22 = scf.for %arg6 = %c0 to %c256 step %c4 iter_args(%arg7 = %19) -> (tensor<4x4xf32>) {
  %40 = tensor.extract_slice ...
  %41 = tensor.extract_slice ...
  %42 = vector.transfer_read %40[%c0, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %43 = vector.transfer_read %40[%c1, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %44 = vector.transfer_read %40[%c2, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %45 = vector.transfer_read %40[%c3, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %46 = vector.transfer_read %41[%c0, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %47 = vector.broadcast %46 : vector<4xf32> to vector<1x4xf32>
  %48 = vector.transfer_read %41[%c1, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %49 = vector.broadcast %48 : vector<4xf32> to vector<1x4xf32>
  %50 = vector.transfer_read %41[%c2, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %51 = vector.broadcast %50 : vector<4xf32> to vector<1x4xf32>
  %52 = vector.transfer_read %41[%c3, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %53 = vector.broadcast %52 : vector<4xf32> to vector<1x4xf32>
  %54 = vector.transfer_read %arg7[%c0, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %55 = vector.transfer_read %arg7[%c1, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %56 = vector.transfer_read %arg7[%c2, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %57 = vector.transfer_read %arg7[%c3, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %58 = vector.extract_strided_slice %42 {offsets = [0], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %59 = vector.contract {...} %58, %47, %54 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %60 = vector.extract_strided_slice %42 {offsets = [1], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %61 = vector.contract {...} %60, %49, %59 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %62 = vector.extract_strided_slice %42 {offsets = [2], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %63 = vector.contract {...} %62, %51, %61 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %64 = vector.extract_strided_slice %42 {offsets = [3], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %65 = vector.contract {...} %64, %53, %63 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %66 = vector.extract_strided_slice %43 {offsets = [0], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %67 = vector.contract {...} %66, %47, %55 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %68 = vector.extract_strided_slice %43 {offsets = [1], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %69 = vector.contract {...} %68, %49, %67 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %70 = vector.extract_strided_slice %43 {offsets = [2], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %71 = vector.contract {...} %70, %51, %69 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %72 = vector.extract_strided_slice %43 {offsets = [3], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %73 = vector.contract {...} %72, %53, %71 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %74 = vector.extract_strided_slice %44 {offsets = [0], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %75 = vector.contract {...} %74, %47, %56 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %76 = vector.extract_strided_slice %44 {offsets = [1], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %77 = vector.contract {...} %76, %49, %75 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %78 = vector.extract_strided_slice %44 {offsets = [2], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %79 = vector.contract {...} %78, %51, %77 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %80 = vector.extract_strided_slice %44 {offsets = [3], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %81 = vector.contract {...} %80, %53, %79 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %82 = vector.extract_strided_slice %45 {offsets = [0], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %83 = vector.contract {...} %82, %47, %57 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %84 = vector.extract_strided_slice %45 {offsets = [1], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %85 = vector.contract {...} %84, %49, %83 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %86 = vector.extract_strided_slice %45 {offsets = [2], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %87 = vector.contract {...} %86, %51, %85 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %88 = vector.extract_strided_slice %45 {offsets = [3], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %89 = vector.contract {...} %88, %53, %87 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %90 = vector.transfer_write %65, %arg7[%c0, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
  %91 = vector.transfer_write %73, %90[%c1, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
  %92 = vector.transfer_write %81, %91[%c2, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
  %93 = vector.transfer_write %89, %92[%c3, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
  scf.yield %93 : tensor<4x4xf32>
}
%23 = vector.transfer_read %14[%c0, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
%24 = vector.transfer_read %14[%c1, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
%25 = vector.transfer_read %14[%c2, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
%26 = vector.transfer_read %14[%c3, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
%27 = vector.transfer_read %22[%c0, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
%28 = vector.transfer_read %22[%c1, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
%29 = vector.transfer_read %22[%c2, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
%30 = vector.transfer_read %22[%c3, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
%31 = arith.subf %27, %23 : vector<4xf32>
%32 = arith.subf %28, %24 : vector<4xf32>
%33 = arith.subf %29, %25 : vector<4xf32>
%34 = arith.subf %30, %26 : vector<4xf32>
%35 = vector.transfer_write %31, %22[%c0, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%36 = vector.transfer_write %32, %35[%c1, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%37 = vector.transfer_write %33, %36[%c2, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%38 = vector.transfer_write %34, %37[%c3, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%39 = tensor.insert_slice %38 into %arg5...
```

和上一步相比，这一步的 IR 有三处变化。

- **向量的形状。** transfer 操作每行读写的仍然是一行 4 个元素，但向量从 `vector<1x4xf32>` 变成了一维的 `vector<4xf32>`；`vector.contract` 的左操作数从 `vector<1x1xf32>` 变成了 `vector<1xf32>`。循环前的四个清零操作（`%16`–`%19`）和循环后的减法（`%31`–`%38`）也做了同样的变化。
- **`vector.extract_strided_slice` 的属性。** 例如 `{offsets = [0, 0], sizes = [1, 1], strides = [1, 1]}` 变成了 `{offsets = [0], sizes = [1], strides = [1]}`，表示从 `vector<4xf32>` 中取出第 0 个元素，得到 `vector<1xf32>`（`%58`）。
- **右矩阵的四个读入值。** 它们现在是 `vector<4xf32>`（`%46`、`%48`、`%50`、`%52`），在送入 `vector.contract` 之前，各经过一个 `vector.broadcast`（`%47`、`%49`、`%51`、`%53`）变成 `vector<1x4xf32>`。所以 `vector.contract` 的操作数类型是 `vector<1xf32>`、`vector<1x4xf32>` 和 `vector<4xf32>`，结果类型是 `vector<4xf32>`。

到这一步，向量都只含 1 个或者 4 个元素。除了 `vector.contract` 的第二个操作数还是二维的 `vector<1x4xf32>` 之外，其余的向量都是一维的。接下来可以进行 Hoisting 了。

## 第四步：Hoisting（外提）

我们需要分析循环携带的张量在循环内部的使用情况，来决定是否可以 Hoist。合适的情况需要有配对的 transfer 操作：在循环的开始，`vector.transfer_read` 读入张量中的内容；在循环的结束，`vector.transfer_write` 把计算结果写回张量。除此之外，对这些张量读写所用的 index 都需要是同样的静态常量。满足这些条件之后，我们就可以 Hoist 相应的 transfer 操作。

对张量而言，实现在 [`linalg::hoistRedundantVectorTransfersOnTensor()`](https://github.com/llvm/llvm-project/blob/4c186707/mlir/lib/Dialect/Linalg/Transforms/Hoisting.cpp#L338-L349)；如果是对 buffer 进行读写，则用同一个文件里的 [`linalg::hoistRedundantVectorTransfers()`](https://github.com/llvm/llvm-project/blob/4c186707/mlir/lib/Dialect/Linalg/Transforms/Hoisting.cpp#L401)。这个文件是 `mlir/lib/Dialect/Linalg/Transforms/Hoisting.cpp`。

经过 Hoisting 之后的[输出](https://gist.github.com/antiagainst/d555247460af2e4e153e8087dcde7e80#file-mhlo-dot-mlir-L872-L944)如下：

```mlir
%15 = tensor.extract_slice ...
%16 = tensor.extract_slice %arg5...
%17 = vector.transfer_write %cst, %16[%c0, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%18 = vector.transfer_write %cst, %17[%c1, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%19 = vector.transfer_write %cst, %18[%c2, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%20 = vector.transfer_write %cst, %19[%c3, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%21 = tensor.extract_slice ...
%22:4 = scf.for %arg6 = %c0 to %c256 step %c4
          iter_args(%arg7 = %cst, %arg8 = %cst, %arg9 = %cst, %arg10 = %cst)
        -> (vector<4xf32>, vector<4xf32>, vector<4xf32>, vector<4xf32>) {
  %40 = tensor.extract_slice ...
  %41 = tensor.extract_slice ...
  %42 = vector.transfer_read %40[%c0, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %43 = vector.transfer_read %40[%c1, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %44 = vector.transfer_read %40[%c2, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %45 = vector.transfer_read %40[%c3, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %46 = vector.transfer_read %41[%c0, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %47 = vector.broadcast %46 : vector<4xf32> to vector<1x4xf32>
  %48 = vector.transfer_read %41[%c1, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %49 = vector.broadcast %48 : vector<4xf32> to vector<1x4xf32>
  %50 = vector.transfer_read %41[%c2, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %51 = vector.broadcast %50 : vector<4xf32> to vector<1x4xf32>
  %52 = vector.transfer_read %41[%c3, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %53 = vector.broadcast %52 : vector<4xf32> to vector<1x4xf32>
  %54 = vector.extract_strided_slice %42 {offsets = [0], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %55 = vector.contract {...} %54, %47, %arg10 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %56 = vector.extract_strided_slice %42 {offsets = [1], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %57 = vector.contract {...} %56, %49, %55 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %58 = vector.extract_strided_slice %42 {offsets = [2], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %59 = vector.contract {...} %58, %51, %57 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %60 = vector.extract_strided_slice %42 {offsets = [3], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %61 = vector.contract {...} %60, %53, %59 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %62 = vector.extract_strided_slice %43 {offsets = [0], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %63 = vector.contract {...} %62, %47, %arg9 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %64 = vector.extract_strided_slice %43 {offsets = [1], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %65 = vector.contract {...} %64, %49, %63 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %66 = vector.extract_strided_slice %43 {offsets = [2], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %67 = vector.contract {...} %66, %51, %65 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %68 = vector.extract_strided_slice %43 {offsets = [3], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %69 = vector.contract {...} %68, %53, %67 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %70 = vector.extract_strided_slice %44 {offsets = [0], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %71 = vector.contract {...} %70, %47, %arg8 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %72 = vector.extract_strided_slice %44 {offsets = [1], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %73 = vector.contract {...} %72, %49, %71 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %74 = vector.extract_strided_slice %44 {offsets = [2], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %75 = vector.contract {...} %74, %51, %73 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %76 = vector.extract_strided_slice %44 {offsets = [3], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %77 = vector.contract {...} %76, %53, %75 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %78 = vector.extract_strided_slice %45 {offsets = [0], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %79 = vector.contract {...} %78, %47, %arg7 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %80 = vector.extract_strided_slice %45 {offsets = [1], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %81 = vector.contract {...} %80, %49, %79 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %82 = vector.extract_strided_slice %45 {offsets = [2], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %83 = vector.contract {...} %82, %51, %81 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  %84 = vector.extract_strided_slice %45 {offsets = [3], sizes = [1], strides = [1]} : vector<4xf32> to vector<1xf32>
  %85 = vector.contract {...} %84, %53, %83 : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
  scf.yield %85, %77, %69, %61 : vector<4xf32>, vector<4xf32>, vector<4xf32>, vector<4xf32>
}
%23 = vector.transfer_write %22#3, %20[%c0, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%24 = vector.transfer_write %22#2, %23[%c1, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%25 = vector.transfer_write %22#1, %24[%c2, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%26 = vector.transfer_write %22#0, %25[%c3, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%27 = vector.transfer_read %15[%c0, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
%28 = vector.transfer_read %15[%c1, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
%29 = vector.transfer_read %15[%c2, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
%30 = vector.transfer_read %15[%c3, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
%31 = arith.subf %22#3, %27 : vector<4xf32>
%32 = arith.subf %22#2, %28 : vector<4xf32>
%33 = arith.subf %22#1, %29 : vector<4xf32>
%34 = arith.subf %22#0, %30 : vector<4xf32>
%35 = vector.transfer_write %31, %26[%c0, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%36 = vector.transfer_write %32, %35[%c1, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%37 = vector.transfer_write %33, %36[%c2, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%38 = vector.transfer_write %34, %37[%c3, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%39 = tensor.insert_slice %38 into %arg5...
```

上一步的 IR 满足这些条件：累加值的四行在循环体开始处被 `vector.transfer_read` 读入，在循环体结束处被 `vector.transfer_write` 写回，读和写针对的都是 `%arg7` 的第 0 到第 3 行，索引是相同的常量。Hoisting 之后，IR 有三处变化。

- **循环携带的值从张量变成了向量。** `scf.for`（`%22`）有四个 `vector<4xf32>` 类型的迭代参数，初值都是常量 `%cst`；`scf.yield` 返回的是输出第 3、2、1、0 行对应的四个 contract 的结果（`%85`、`%77`、`%69`、`%61`）。
- **循环体里对累加值的读写没有了。** 上一步中读入累加值四行的四个 `vector.transfer_read` 和写回的四个 `vector.transfer_write` 都被删除。第 0 到第 3 行的四个 contract（`%55`、`%63`、`%71`、`%79`）直接用迭代参数 `%arg10`、`%arg9`、`%arg8`、`%arg7` 作为累加值，每行内部后面的三个 contract 照旧依次用前一个的结果作为累加值。
- **循环的结果在循环之后被两处使用。** `%22` 是一个四元组。它的四个分量一方面被 `vector.transfer_write` 写回张量（`%23`–`%26`），另一方面被后面的 `arith.subf` 直接使用（`%31`–`%34`，依次是 `%22#3` 到 `%22#0`）。

现在循环携带的值也由张量变成了向量。再运行 canonicalization，把 `vector.transfer_write` 的结果传递到之后的 `vector.transfer_read`，我们也就不需要再经由张量来进行结果初始化了。

至此为止，我们完成了转换到最终形态的所有准备步骤。接下来就是把高层次的操作 lowering 到低层次。因为有了上面的各个步骤，这一步基本上只是简单的、机械化的一对一操作转换。

## 第五步：递降（Lowering）

这一步同样需要收集各种相关的 pattern。这些 pattern 存在于各种 `vector::populateVector*LoweringPatterns()` 之中。比如，`vector::populateVectorContractLoweringPatterns()` 是用来 lowering `vector.contract` 操作的，`vector::populateVectorTransposeLoweringPatterns()` 是用来 lowering `vector.transpose` 操作的，等等。这些 pattern 允许[控制](https://github.com/llvm/llvm-project/blob/4c186707/mlir/include/mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h#L27-L68) lowering 的方向，比如是把 `vector.contract` 转换成 `vector.outerproduct`（对 GPU 比较友好）还是其他的形式。`vector.outerproduct` 则进一步转换成 `vector.fma` 操作。

经过这一步之后，我们得到了[最终形态](https://gist.github.com/antiagainst/d555247460af2e4e153e8087dcde7e80#file-mhlo-dot-mlir-L1384-L1460)的 IR：

```mlir
%15 = tensor.extract_slice ...
%16 = tensor.extract_slice %arg5...
%17 = tensor.extract_slice ...
%18:4 = scf.for %arg6 = %c0 to %c256 step %c4
          iter_args(%arg7 = %cst, %arg8 = %cst, %arg9 = %cst, %arg10 = %cst)
        -> (vector<4xf32>, vector<4xf32>, vector<4xf32>, vector<4xf32>) {
  %32 = tensor.extract_slice %13[0, %arg6] [4, 4] [1, 1] : tensor<4x256xf32> to tensor<4x4xf32>
  %33 = tensor.extract_slice %17[%arg6, 0] [4, 4] [1, 1] : tensor<256x4xf32> to tensor<4x4xf32>
  %34 = vector.transfer_read %32[%c0, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %35 = vector.transfer_read %32[%c1, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %36 = vector.transfer_read %32[%c2, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %37 = vector.transfer_read %32[%c3, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %38 = vector.transfer_read %33[%c0, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %39 = vector.transfer_read %33[%c1, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %40 = vector.transfer_read %33[%c2, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %41 = vector.transfer_read %33[%c3, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
  %42 = vector.extract %34[0] : vector<4xf32>
  %43 = vector.splat %42 : vector<4xf32>
  %44 = vector.fma %43, %38, %arg10 : vector<4xf32>
  %45 = vector.extract %34[1] : vector<4xf32>
  %46 = vector.splat %45 : vector<4xf32>
  %47 = vector.fma %46, %39, %44 : vector<4xf32>
  %48 = vector.extract %34[2] : vector<4xf32>
  %49 = vector.splat %48 : vector<4xf32>
  %50 = vector.fma %49, %40, %47 : vector<4xf32>
  %51 = vector.extract %34[3] : vector<4xf32>
  %52 = vector.splat %51 : vector<4xf32>
  %53 = vector.fma %52, %41, %50 : vector<4xf32>
  %54 = vector.extract %35[0] : vector<4xf32>
  %55 = vector.splat %54 : vector<4xf32>
  %56 = vector.fma %55, %38, %arg9 : vector<4xf32>
  %57 = vector.extract %35[1] : vector<4xf32>
  %58 = vector.splat %57 : vector<4xf32>
  %59 = vector.fma %58, %39, %56 : vector<4xf32>
  %60 = vector.extract %35[2] : vector<4xf32>
  %61 = vector.splat %60 : vector<4xf32>
  %62 = vector.fma %61, %40, %59 : vector<4xf32>
  %63 = vector.extract %35[3] : vector<4xf32>
  %64 = vector.splat %63 : vector<4xf32>
  %65 = vector.fma %64, %41, %62 : vector<4xf32>
  %66 = vector.extract %36[0] : vector<4xf32>
  %67 = vector.splat %66 : vector<4xf32>
  %68 = vector.fma %67, %38, %arg8 : vector<4xf32>
  %69 = vector.extract %36[1] : vector<4xf32>
  %70 = vector.splat %69 : vector<4xf32>
  %71 = vector.fma %70, %39, %68 : vector<4xf32>
  %72 = vector.extract %36[2] : vector<4xf32>
  %73 = vector.splat %72 : vector<4xf32>
  %74 = vector.fma %73, %40, %71 : vector<4xf32>
  %75 = vector.extract %36[3] : vector<4xf32>
  %76 = vector.splat %75 : vector<4xf32>
  %77 = vector.fma %76, %41, %74 : vector<4xf32>
  %78 = vector.extract %37[0] : vector<4xf32>
  %79 = vector.splat %78 : vector<4xf32>
  %80 = vector.fma %79, %38, %arg7 : vector<4xf32>
  %81 = vector.extract %37[1] : vector<4xf32>
  %82 = vector.splat %81 : vector<4xf32>
  %83 = vector.fma %82, %39, %80 : vector<4xf32>
  %84 = vector.extract %37[2] : vector<4xf32>
  %85 = vector.splat %84 : vector<4xf32>
  %86 = vector.fma %85, %40, %83 : vector<4xf32>
  %87 = vector.extract %37[3] : vector<4xf32>
  %88 = vector.splat %87 : vector<4xf32>
  %89 = vector.fma %88, %41, %86 : vector<4xf32>
  scf.yield %89, %77, %65, %53 : vector<4xf32>, vector<4xf32>, vector<4xf32>, vector<4xf32>
}
%19 = vector.transfer_read %15[%c0, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
%20 = vector.transfer_read %15[%c1, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
%21 = vector.transfer_read %15[%c2, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
%22 = vector.transfer_read %15[%c3, %c0], %cst_0 {in_bounds = [true]} : tensor<4x4xf32>, vector<4xf32>
%23 = arith.subf %18#3, %19 : vector<4xf32>
%24 = arith.subf %18#2, %20 : vector<4xf32>
%25 = arith.subf %18#1, %21 : vector<4xf32>
%26 = arith.subf %18#0, %22 : vector<4xf32>
%27 = vector.transfer_write %23, %16[%c0, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%28 = vector.transfer_write %24, %27[%c1, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%29 = vector.transfer_write %25, %28[%c2, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%30 = vector.transfer_write %26, %29[%c3, %c0] {in_bounds = [true]} : vector<4xf32>, tensor<4x4xf32>
%31 = tensor.insert_slice %30 into %arg5...
```

在最终的 IR 里，每个 `vector.contract` 都被替换成三个操作。以输出第 0 行的第一个 contract 为例：`vector.extract`（`%42`）从一维的左操作数 `%34` 中取出下标为 0 的元素，`vector.splat`（`%43`）把这个元素复制成 `vector<4xf32>`，`vector.fma`（`%44`）用它和右矩阵的第 0 行（`%38`）做乘加，累加值是迭代参数 `%arg10`。循环里的 16 个 contract 就这样变成了 16 组 `vector.extract`、`vector.splat`、`vector.fma`（`%42`–`%89`），同一行内部的后一组用前一组的 `vector.fma` 结果作为累加值。

上一步里为 `vector.contract` 准备操作数的 `vector.extract_strided_slice` 和 `vector.broadcast` 都消失了：左操作数向量直接被 `vector.extract` 按下标取出，右操作数直接使用读入的 `vector<4xf32>`。到最后这一步，IR 里的向量都是一维的 `vector<4xf32>`。

其余部分和 Hoisting 之后相同：循环仍然携带四个 `vector<4xf32>`，循环之后是四次读入、四个 `arith.subf` 和四次写回，最后由 `tensor.insert_slice` 把结果写回原来的张量。循环之前对输出张量清零的四个 `vector.transfer_write` 也不在了，累加值的初值直接是常量 `%cst`。

## 小结

vector 方言处在代码生成流程中分块和硬件映射之后、`llvm` 和 `spirv` 方言之前。它的操作分三级：与目标硬件无关的操作接受高维向量，与目标硬件相关的操作接受低维向量，基础操作接受一维向量。因为它使用的全是静态维度尺寸，所以可以完全展开，并把每一级的转换写成最小化的 pattern。这些 pattern 分散在各种 `populate*Patterns()` 函数里，要合理使用 vector 方言，需要非常仔细地安排各个 pattern 的顺序。

对向量化之后的 IR，matmul 例子里的安排是五步。每一步的职责和用到的 API 汇总如下。

| 步骤 | 做什么 | 为什么做 | 相关 API |
|---|---|---|---|
| 向量化 | 把子块上的 `linalg`、`tensor`、`memref` 操作换成 `vector` 操作：`vector.transfer_read` 读入，`vector`、`arith`、`math` 操作计算，`vector.transfer_write` 写回 | 把子块上的计算表达成向量操作，作为后面各步的输入 | `linalg::LinalgVectorizationPattern`、`vectorizeAsLinalgGeneric()`、`linalg::populatePadOpVectorizationPatterns()` |
| 展开 | 把高维向量拆成原生尺寸的低维向量 | 把大的高维向量存入小的低维寄存器，并产生足够的向量指令来利用 SIMD/SIMT 流水线 | `vector::populateVectorUnrollPatterns()`、`VectorUnrollOpInterface`、`UnrollVectorOptions` |
| 去掉单位维度 | 去掉各维向量里尺寸为 1 的维度，把剩下的高维向量拆开 | 必须在 Hoisting 之前做；向量一旦成为循环携带的值，循环就成为后续变换的边界 | `vector::populateCastAwayVectorLeadingOneDimPatterns()`、`vector::populateVectorInsertExtractStridedSliceDecompositionPatterns()` |
| Hoisting | 把循环内配对的 transfer 操作外提，循环携带的值由张量变成向量 | 避免每次迭代都经由张量读写累加值 | `linalg::hoistRedundantVectorTransfersOnTensor()`、`linalg::hoistRedundantVectorTransfers()` |
| Lowering | 把高层的操作换成低层的、目标硬件相关的操作，例如 `vector.contract` 经 `vector.outerproduct` 变成 `vector.fma` | 得到最终的 IR 形态 | `vector::populateVector*LoweringPatterns()` |

matmul 的例子在这五步中的形态对比如下。

| 阶段 | 循环携带的值 | 矩阵乘法的形态 | 向量的形状 |
|---|---|---|---|
| 向量化之前 | `tensor<4x4xf32>`，初值由 `linalg.fill` 写入 | `linalg.matmul` | 没有向量 |
| 向量化之后 | `tensor<4x4xf32>`，每次迭代用 transfer 操作读写 | 1 个 `vector.contract` | `vector<4x4xf32>` |
| 展开之后 | 同上 | 16 个 `vector.contract` | `vector<1x4xf32>`、`vector<1x1xf32>` |
| 去掉单位维度之后 | 同上 | 16 个 `vector.contract` | `vector<4xf32>`、`vector<1xf32>`；`vector.contract` 的一个操作数仍是 `vector<1x4xf32>` |
| Hoisting 之后 | 4 个 `vector<4xf32>`，初值是常量 `%cst` | 16 个 `vector.contract` | 同上 |
| Lowering 之后 | 同上 | 16 组 `vector.extract`、`vector.splat`、`vector.fma` | `vector<4xf32>` |

本章介绍的是向量化之后的主要转换步骤。限于篇幅，也为了不干扰主线，流程中一些很细节的内容没有展开；[`SPIRVVectorize.cpp`](https://github.com/iree-org/iree/blob/a8e4c38c/compiler/src/iree/compiler/Codegen/SPIRV/SPIRVVectorize.cpp) 里对每一步都有注释。

vector 方言还有一些比较新的工作本章没有介绍，比如 [`vector.warp_execute_on_lane_0`](https://mlir.llvm.org/docs/Dialects/Vector/#vectorwarp_execute_on_lane_0-mlirvectorwarpexecuteonlane0op)：把这个操作的 region 内部的操作移出来，分配到同一 GPU warp 里面的线程上，就可以渐进地将 SIMD 模式转换成 SIMT 模式。

---

本章内容由 Lei Zhang 的博客文章《MLIR Vector Dialect 以及 Patterns》（[原文链接](https://www.lei.chat/zh/posts/mlir-vector-dialect-and-patterns/)，CC 4.0 BY-SA）改写而成。本章的配图（`assets/vector-dialect-in-codegen-flow.svg`）出自同一篇博客，遵循同一许可。

