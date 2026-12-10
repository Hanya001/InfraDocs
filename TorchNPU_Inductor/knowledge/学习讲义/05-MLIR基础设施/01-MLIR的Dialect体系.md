# 01 MLIR 的方言（dialect）体系

MLIR 是编译器基础设施，可以用来编写各种领域专用编译器，并不限于机器学习。不过机器学习确实是 MLIR 得到最活跃开发和应用的领域，尤其是用来转换各种 ML 模型，以及支持各种异构硬件。本章分析机器学习相关的方言体系。

要解决的问题可以这样描述。输入是用某个框架编写的模型，它操作的是高维张量；输出是能在加速器上执行的 kernel 和在 CPU 上运行的调度同步逻辑，而硬件只提供低维向量或标量的指令，两端之间隔着巨大的语义鸿沟。MLIR 的做法是把方言作为比操作更高层次的基础组件：每种抽象层次有自己的方言，方言之间通过 lowering（降低抽象层次的转换）衔接；上层方言种类很多，底层的目标只有少数几个，整体呈沙漏形。

本章先讲方言作为基础组件的三个特性，再沿着代码生成的流程自上而下看各方言的分工，然后比较张量和向量这两种抽象，最后看 pass（转换遍历）和 pattern（重写规则）是怎样驱动方言之间转换的。Operation、Region 这些概念的内部结构在后面的章节展开，这里只用到它们在流程中的角色。

## 可组合性与方言

编译器的一大优势是可组合性（composability）。如果甲、乙、丙三项功能分别得到了实现，那么它们的各种组合也就自然而然得到支持。这是编译器与算子库（library）的核心区别之一：在算子库中，不同的组合可能需要经由完全不同的手写代码来实现。编译器把指数级的问题变成线性问题，长期来看可以缩减大量的工程投入。

为了实现这种可组合性，需要把问题分解，再开发合适的基础组件（building block）。在中间表示中，基础组件一般定义成各种操作。但对机器学习而言，仅用操作很难组织出结构清晰的软件栈，因为输入模型和生成代码之间存在着巨大的语义鸿沟（semantic gap）；除此之外，输入模型和目标硬件也种类繁多，有各式各样的需求。为此，MLIR 通过方言机制实现了更高层次的基础组件。

一个方言基本上可以理解为一个命名空间。在这个命名空间中，可以定义一系列互补协作的操作，以及这些操作所需的类型（type）和属性（attribute）。一个具体的机器学习编译器只需要组合现有的方言，再加上自己的扩展或定制。MLIR 的方言有三个特性与这件事直接相关。

## 方言的三个特性

### 操作通过 region 内嵌结构

操作无论对表示还是对转换而言，都是编译器中的原子组件。可以把操作放进基本块，再把基本块放进函数，但这只是浅浅的两层结构：语义仍然依赖于每一个单独的操作，模式匹配（pattern matching）仍然发生在一个或者一组松散的操作上。想定制已有的操作，或者把几个操作紧紧结合起来、给模式匹配设定清晰的边界，依然很困难。

MLIR 中操作的一个突出特性，是可以通过 [region](https://mlir.llvm.org/docs/LangRef/#regions) 来内嵌结构。MLIR 中很多可以添加负载操作（payload op）的结构化操作（structured op）都依赖这个特性。结构化操作本身只定义某种结构性语义，比如控制流；具体的计算性语义来自添加进去的负载操作。结构化操作与负载操作相互组合、相互扩展。一个突出的例子是 [`linalg.generic` 操作](https://mlir.llvm.org/docs/Dialects/Linalg/#payload-carrying-opsa-namepayload_opsa)；函数和模块其实也是这种结构化操作。region 给负载操作设定了明确的边界，这有助于简化中间表示转换时所需的模式匹配。

Operation 和 Region 的内部结构分别在 [07-Operation](07-Operation.md) 与 [08-Block-Region与控制流](08-Block-Region与控制流.md) 中讲，这里只需要知道 region 让一个操作可以在内部容纳其他操作。

### 类型代表抽象层次

操作归根到底是针对某种类型的值（value）所做的某种计算，类型才是抽象层次（abstraction level）的代表。张量（tensor）、buffer 和标量（scalar）都可以支持加减乘除等各种操作，这些操作在本质上并没有多少区别，但它们明显属于不同的抽象层次。张量存在于机器学习框架或编程模型这一高层抽象中。buffer 存在于执行系统（system）和内存体系（memory hierarchy）这一中层抽象中。标量存在于执行芯片（chip）和寄存器（register）这一底层抽象中。

一个方言可以自由地定义各种类型，MLIR 的核心基础设施会无差别地对待来自不同方言的类型，用统一的机制支持它们。比如[类型转换（type conversion）](https://mlir.llvm.org/docs/DialectConversion/#type-conversion)就是通用的转换类型的机制。方言 A 可以重用来自方言 B 的类型，也可以对其进一步扩展和组合，例如把基础类型（primitive type）放进容器类型（container type）中。一个方言也可以定义规则，实现自身类型和其他方言类型的相互转换。把这些规则加入 type converter 之后，所有的规则会相互组合，类型转换机制会自行找出转换通路。不过总的来说，与操作的组合和转换相比，类型的组合和转换通常有更多的限制，也更复杂，因为类型的匹配奠定了操作可以衔接的基础。

### 方言作为建模粒度

通过定义和组织操作与类型，方言给编译器提供了粗粒度、高层次的建模方式。如果两个方言涉及的类型相同，它们基本上属于同一个抽象层次；反过来，对涉及不同类型的方言进行转换，本质上就是在转换抽象层次。

为了简化实现，一般把高层次抽象 lower 到低层次抽象。lowering 的过程通常会做某种形式的问题分解（decomposition）或资源分配（resource assignment），逐步贴近底层硬件。前者的例子有分块（tiling）、向量化（vectorization）等，后者的例子有 bufferization（把张量转换成内存中的 buffer）、寄存器分配（register allocation）等。即便如此，lowering 仍然不是简单的问题，因为不同的抽象层次有不同的目的，对正确性和性能的理解也不同。编程模型这一层考虑的是代码的表示能力和简洁性，很少涉及具体的硬件特性；硬件这一层考虑的是资源的最佳使用，很少考虑是否易于编程。因此在 MLIR 的诸多机制中，[方言转换（dialect conversion）](https://mlir.llvm.org/docs/DialectConversion/)可能是最复杂的一个。

## 机器学习编译器的问题空间：深度与广度

前面已经提到语义鸿沟和软硬件的多样性，这里把问题空间说清楚，也划定讨论的边界。机器学习编译器面临深度和广度两方面的挑战。

深度方面的挑战是编程模型和机器模型之间的距离。在最上层，模型通常基于某种框架用 Python 编写，输入程序（也就是编程模型）通常是对高维张量的操作。而在最底层，模型的主要计算部分通常由某种具有向量或者 SIMD 单元的加速器执行，底层硬件（也就是机器模型）只提供低维向量或标量的指令，低维通常指一维或者二维。

广度方面的挑战是框架和硬件的数量。现在有各种各样的框架可以用来编写机器学习模型，同样有许许多多的硬件可以执行它们。硬件可能提供不同的计算和内存组织结构；在 CPU、GPU 以及各种加速器中，基于块的（tile-based）架构是比较常见的一种。

整个模型的执行还需要各种控制流和同步机制，而 GPU 或一般的加速器在这方面通常表现平平，所以 CPU 依然处在中心位置，负责调度和协调。真正的端到端的机器学习编译器，需要把输入的模型同时转换成运行在加速器上的 kernel 和运行在 CPU 上的调度同步逻辑。MLIR 生态对这两部分都有对应的方言体系。本章的侧重点是 kernel 的代码生成；调度同步相关的方言，例如 MLIR 中的 [`async` 方言](https://mlir.llvm.org/docs/Dialects/AsyncDialect/) 和 IREE 中的 [`stream` 方言](https://github.com/google/iree/tree/5947c0837f8bba664babd4b4383a955a7249be64/iree/compiler/Dialect/Stream)，与传统运行时系统的功能相关。

## 代码生成流程里的方言层次

从类型的角度看，分层合理的软件栈需要支持对张量、buffer、向量、标量等的建模，并支持把它们一步步分解和 lower。从操作的角度看，需要计算和控制流；控制流可以是显式的基本块跳转，也可以内含在结构化操作之中。下图从这两个角度把后面要讨论的方言放在同一个流程里。下面只涉及流程中的主要方言，不对所有的方言做详细分析。

![MLIR 代码生成相关的方言层次](../assets/codegen-dialect-hierarchy.svg)

图的左列自上而下是抽象层级和进入下一层要做的转换，中间两列分别是承担计算或负载的方言和承担控制流或结构的方言。按行读下来是：

| 层级 | 计算 / 负载 | 控制流 / 结构 | 进入下一层的转换 |
|---|---|---|---|
| 源模型（Source ML model） | TF、TFLite、Torch | | |
| 输入模型（Input ML model） | MHLO、TOSA | | |
| 高维张量抽象（High-D tensor abstraction） | Tensor、Arith | Linalg | Tile, Fuse, Bufferize |
| 高维 buffer 抽象（High-D buffer abstraction） | MemRef、Arith | Linalg | Vectorize |
| 高维向量抽象（High-D vector abstraction） | Vector、Arith | SCF | Unroll, Decompose |
| 低维向量 / 标量执行（Low-D vector / scalar execution） | Vector、Arith | CF | Full Dialect Conversion |
| 输出可执行 kernel（Output kernel executable） | LLVM、SPIR-V | | |

图上有几处细节与正文的讲法对应。TF、TFLite、Torch、MHLO 外围的虚线框标出它们所在的代码库（分别是 `tensorflow/tensorflow`、`llvm/torch-mlir`、`tensorflow/mlir-hlo`），下面会讲到这些方言通常存在于相应框架的代码库中。Arith 画成一叠方块，对应 `arith`、`math` 这类操作几乎出现在每一层。高维 buffer 抽象这一层注明了“层位置灵活”，对应后面讲的 bufferization 可以推后。右侧的花括号把源模型和输入模型两层归为编程模型，把低维向量 / 标量执行这一层归为机器模型；张量层和 buffer 层之间的分界线旁标着 Tensor 和 Buffer。

## 高层：描述模型的方言

自顶向下看，原始模型是用某一个框架来表示的。原始模型通过直接转换成这个框架相对应的方言导入到 MLIR 系统中，例如 TensorFlow 的 [`tf` 方言](https://github.com/tensorflow/tensorflow/tree/1cffc0a1946413f8d0237e67d29891649f789c87/tensorflow/compiler/mlir/tensorflow/ir)、TFLite 的 [`tfl` 方言](https://github.com/tensorflow/tensorflow/tree/1cffc0a1946413f8d0237e67d29891649f789c87/tensorflow/compiler/mlir/lite/ir)、PyTorch 的 [`torch` 方言](https://github.com/llvm/torch-mlir/tree/abbde7d439836ab359f64f84ba1f1740f06c765b/include/torch-mlir/Dialect/Torch/IR)。这些对应具体框架的方言，目的是准确地表示原模型的结构和语义；因为和框架的联系紧密，它们通常存在于相应框架的代码库中。

面对深度和广度的双重挑战，复杂度可控的编译器栈需要有沙漏（hourglass）结构。模型导入之后，要把各种框架的表示转换成统一的、用于表示模型的方言，作为接下来 lowering 过程的输入。MLIR 在这一层的支持还在迅速演进中。将来的目标是有一系列协调的定义（存在于一个或多个方言中），完整地表示来自各种框架的各种模型，并提供所需的兼容性支持。就目前而言，这一层有 [`mhlo` 方言](https://github.com/tensorflow/mlir-hlo) 和 [`tosa` 方言](https://mlir.llvm.org/docs/Dialects/TOSA/)。前者由 [XLA](https://www.tensorflow.org/xla) 而生，是 TensorFlow 系与 MLIR 之间的桥梁；后者是 TOSA 规范的具体实现。TOSA 规范明确定义了很多计算的数值要求，被越来越多的框架转换所采用。

## 中间层：用于 lowering 的方言

高层和低层的方言通常处在 MLIR 系统的边界上，所以需要准确地描述 MLIR 之外的某个对象。中间层的方言没有这个限制，因此有更大的设计空间和更高的设计灵活性。

传统的中间表示，如 LLVM IR 或 SPIR-V，通常是完备的，它们包含表示整个 CPU 或 GPU 程序所需的所有指令。相比之下，中间层的方言可以认为是部分的中间表示。这种组织结构有助于解耦和可组合性：可以混用这一层的不同方言来表示原始模型，不同的方言也可以独立发展演进。这些方言有的用来表示计算或负载，有的用来表示控制流或某种结构。

### `linalg` 方言

[`linalg` 方言](https://mlir.llvm.org/docs/Dialects/Linalg/)是用来表示结构的最重要的方言之一。`linalg` 操作的本质是完美嵌套循环（perfect loop nest）。`linalg` 操作通过它的索引映射（indexing map）指定循环归纳变量（loop induction variable）如何访问操作数和结果，region 内的负载操作则指定循环内部所做的计算。完美嵌套循环在 `linalg` 操作中是隐式的，这个核心特性简化了很多分析和转换。例如，融合（fusion）两个完美嵌套循环，传统做法需要分析每个循环变量的范围以及它们怎样访问元素，分析逻辑比较复杂，之后的转换也同样复杂；用 `linalg` 操作的 indexing map 隐式地表示嵌套循环之后，上面的过程可以[简化为 `inverse(producerIndexMap).compose(consumerIndexMap)` 这一步](https://github.com/llvm/llvm-project/blob/8f310d1967c20d348c617af3a30999031c71fee0/mlir/lib/Dialect/Linalg/Transforms/Fusion.cpp#L537)。除此之外，[`linalg` 方言的文档](https://mlir.llvm.org/docs/Dialects/Linalg/#high-level-description-of-linalg-opsa-namelinalg_opsa)中还有许多其他的设计考虑。

`linalg` 方言中有很多结构化操作，分为两大类：generic 操作和 named 操作。generic 类只有 [`linalg.generic`](https://mlir.llvm.org/docs/Dialects/Linalg/#linalggeneric-mlirlinalggenericop) 一个操作。它是核心的结构化操作，也是所有结构化 `linalg` 操作未经包装的原始形态。named 操作（例如 [`linalg.matmul`](https://github.com/llvm/llvm-project/blob/8f310d1967c20d348c617af3a30999031c71fee0/mlir/python/mlir/dialects/linalg/opdsl/ops/core_named_ops.py#L10-L21) 以及[各种 `linalg.conv*` 操作](https://github.com/llvm/llvm-project/blob/8f310d1967c20d348c617af3a30999031c71fee0/mlir/python/mlir/dialects/linalg/opdsl/ops/core_named_ops.py#L222-L336)）只是语法糖（syntactic sugar），包装的是带有特定 indexing map 和负载操作的 `linalg.generic`。named 操作可以很简单地[转换成](https://github.com/llvm/llvm-project/blob/8f310d1967c20d348c617af3a30999031c71fee0/mlir/lib/Dialect/Linalg/Transforms/Generalization.cpp)对应的 generic 形式。`linalg` 操作背后统一的结构有助于简化转换的逻辑，因为转换只需要针对 indexing map 和 region 进行操作，不用考虑这具体是哪一个 `linalg` 操作。

`linalg` 操作既可以操作张量，也可以操作 buffer，分别对应 MLIR 中的 `tensor` 和 `memref` 类型。两者都是高维的抽象，都支持动态形状（dynamic shape）。

`linalg` 方言的设计考虑，以及分块、融合、分配、向量化四类变换，在 [02-Linalg-Dialect与变换](02-Linalg-Dialect与变换.md) 中展开。

### 张量上的分块与融合

`mhlo` 和 `tosa` 方言都可以转换成 `linalg` 方言。这种转换保持在张量这一抽象层级，所以目的不是 lowering，而是为接下来的转换做准备。[`mhlo.dot_general`](https://www.tensorflow.org/mlir/hlo_ops#mhlodot_general_mlirmhlodotgeneralop) 操作和 [`tosa.matmul`](https://mlir.llvm.org/docs/Dialects/TOSA/#tosamatmul-mlirtosamatmulop) 操作都可以表示 batch matmul，那么 [`linalg.batch_matmul`](https://mlir.llvm.org/docs/Dialects/Linalg/#linalgbatch_matmul-mlirlinalgbatchmatmulop) 操作的意义在哪里？意义在于隐式的嵌套循环：[分块和融合](https://github.com/llvm/llvm-project/blob/14f143c9084fc49b45f30a199dc8a16b7506f959/mlir/lib/Dialect/Linalg/Transforms/FusionOnTensors.cpp#L412)这些对基于块的架构非常重要的变换，在 `linalg.batch_matmul` 上进行起来更加方便，只需要创建显式的嵌套循环，把原来的 `linalg` 操作转移到循环内，并把 `linalg` 操作的范围缩小到一个切片（slice）。

例如下面的 `tosa.conv2d` 操作：

```mlir
%0 = "tosa.conv2d"(%input, %filter, %bias)
       {dilation = [1, 1], pad = [0, 0, 0, 0], stride = [2, 2]}
     : (tensor<1x225x225x3xf32>, tensor<32x3x3x3xf32>, tensor<32xf32>)
     -> tensor<1x112x112x32xf32>
```

转换成 `linalg` 操作，再做分块和融合之后：

```mlir
%0 = scf.for %iv0 = ... to ... step ... iter_args(...) -> (tensor<1x112x112x32xf32>) {
  %1 = scf.for ... {
    %input_slice = tensor.extract_slice ...
    %filter_slice = tensor.extract_slice ...
    %bias_slice = tensor.extract_slice ...
    %conv = linalg.conv_2d_nhwc_hwcf {...} ins(%input_slice, %filter_slice) ...
    %generic = linalg.generic ins(%conv, %bias_slice) ... {
      %add = arith.addf ...
      linalg.yield %add ...
    }
    scf.yield %generic
  }
  scf.yield %1
}
```

从 IR 上看，卷积（`linalg.conv_2d_nhwc_hwcf`）和对卷积结果、偏置切片做加法的 `linalg.generic` 被放进了两层 `scf.for` 循环，循环里处理的不再是完整的张量，而是用 `tensor.extract_slice` 取出的切片，结果通过 `scf.yield` 一层层传出去。在嵌套循环内部，依然保持 `linalg` named 操作的形态，以便进一步做分块和融合，或者做其他的模式匹配和转换。

### bufferization 与 distribution

到此只讨论了张量。张量是不可变的、不可分割的整体，不具有副作用，张量的 SSA def-use 链可以用于数据流分析，针对张量的转换因此比较简单。但在整个流程的某一步，需要把张量转换成 buffer，这一转换在 MLIR 中称为 [bufferization](https://mlir.llvm.org/docs/Bufferization/)。buffer 是可变的，可以互为别名；buffer 上的转换通常需要比较复杂的依赖分析和别名分析。所以在 MLIR 中，趋势是把 bufferization 尽量推后，放在向量化之后。这样 bufferization 可能会完全变成机械性的转换，不需要特别复杂的逻辑，因为向量化之后可以通过 read/write forwarding/cancelling 等手段减少中间的张量结果，从而去掉对 buffer 的需求。

bufferization 是不同抽象层次之间的 lowering：抽象的值被安排到了内存中的具体资源上。怎样分配，既有技术方面的考量，也有策略方面的考量，既要避免资源冲突（hazard），也要避免无谓的数据复制。这一部分在 MLIR 中还在快速演进。

bufferization 之后，可以进行 distribution，把问题空间里的块（problem tile）分配到硬件上的块（hardware tile），例如 CPU 线程（CPU thread）、GPU workgroup、GPU workitem 等。沿用前面的例子，bufferization 和 distribution 之后，代码变成：

```mlir
scf.for %ivz = (%idz * %tilez) to %ubz step (%countz * %tilez) {
  scf.for ... {
    %input_subview = memref.subview ...
    %filter_subview = memref.subview ...
    %bias_subview = memref.subview ...
    %output_subview = memref.subview ...
    linalg.conv_2d_nhwc_hwcf {...}
      ins(%input_subview, %filter_subview) outs(%output_subview) ...
    linalg.generic
      ins(%output_subview, %bias_subview) outs(%output_subview) ... {
      %add = arith.addf ...
      linalg.yield %add ...
    }
  }
}
```

和上一步相比，IR 里可以直接看到的变化有三处：切片改由 `memref.subview` 从 buffer 上取出；两个 `linalg` 操作都带有 `outs(...)`，结果写进 `%output_subview`，循环体里不再有 `iter_args` 和 `scf.yield`；循环的范围写成了从 `%idz * %tilez` 到 `%ubz`、步长 `%countz * %tilez`。

### `tensor`、`memref`、`arith`、`math` 方言

上面的流程还涉及 [`tensor` 方言](https://mlir.llvm.org/docs/Dialects/TensorOps/)、[`memref` 方言](https://mlir.llvm.org/docs/Dialects/MemRef/)、[`arith` 方言](https://mlir.llvm.org/docs/Dialects/ArithmeticOps/) 和 [`math` 方言](https://mlir.llvm.org/docs/Dialects/MathOps/)。

`tensor` 和 `memref` 方言包含对张量和 buffer 的操作。比如在前面的流程中，`tensor.*slice` 和 `memref.subview` 操作辅助表示分块之后的 IR 结构。这两个方言中还有别的操作，用来产生 `tensor`/`memref` 值、对形状进行操作，或者表示一些难以归入结构化操作或负载操作的操作。

`arith` 和 `math` 的操作用来表示整数或浮点数计算。它们通常作为负载操作，可以支持各种抽象层级，包括张量、向量、标量等，所以在前面的流程图中，它们基本出现在每一层。

### `vector` 方言

除 `linalg` 方言之外，`vector` 方言是另一个重要的用于结构化代码生成的方言。

如果说张量处于抽象的编程模型这一层级，buffer 属于具体的系统内存这一层级，那么向量处于芯片寄存器这一层级。向量更加贴近硬件实现，限制也更多。在一个模型中，通常可以使用无限多个张量。bufferization 是一次资源分配，它把张量分配到了内存中的 buffer，在这个过程中可以重用同一个 buffer 来减小内存使用量，或者避免不必要的数据复制。一般而言，内存比较灵活，比如支持动态索引，容量也大。向量则不同，一般要求静态索引，并且数量稀少。如何有效利用寄存器和 vector/SIMD/SIMT 计算单元来高效地存取和处理向量，是另一次资源分配，限制和折中都更多。

在 MLIR 中，[`vector` 方言本身即是多层次的](https://mlir.llvm.org/docs/Dialects/Vector/#components-of-a-generic-retargetable-vector-level-dialect)。除了支持机器原生（machine-native）的向量操作之外，它也支持高维的、机器无关的（machine-agnostic）虚拟向量（virtual vector）。核心思想是通过渐进式 lowering，把高维的、机器无关的虚拟向量分解成低维的、机器原生的向量。

### 向量化、展开、hoisting 与规范化

`linalg` 方言可以通过分块创建大小已知的块。之后可以通过[向量化](https://github.com/llvm/llvm-project/blob/14f143c9084fc49b45f30a199dc8a16b7506f959/mlir/lib/Dialect/Linalg/Transforms/Vectorization.cpp)把每个张量或 buffer 上的块转换成形状相同的向量块。向量化生成 [`vector.transfer_read`](https://mlir.llvm.org/docs/Dialects/Vector/#vectortransfer_read-mlirvectortransferreadop) 操作，把张量/buffer 中的内容读取到虚拟向量中；然后生成 `vector` 方言的操作（例如 [`vector.contract`](https://mlir.llvm.org/docs/Dialects/Vector/#vectorcontract-mlirvectorcontractop)）或者 `arith` 方言的操作，对虚拟向量进行计算；最后生成 [`vector.transfer_write`](https://mlir.llvm.org/docs/Dialects/Vector/#vectortransfer_write-mlirvectortransferwriteop) 操作，把结果写回张量/buffer。vector transfer 操作可以表示各种模式的内存读取与写入，也包括对步长（stride）和填充（padding）的支持。

这里所说的向量化并非传统的向量化。传统的向量化需要把抽象层级从标量 raise 到向量。在 MLIR 中，向量化同样是在转换抽象层级，不过方向是 lower，而且基本是机械性的，因为向量化过程中并不改变形状。

向量化之后，可以进一步用[展开（unrolling）](https://github.com/llvm/llvm-project/blob/14f143c9084fc49b45f30a199dc8a16b7506f959/mlir/include/mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h#L280-L311)和分解（decomposition），把高维的向量 [lower](https://github.com/llvm/llvm-project/blob/14f143c9084fc49b45f30a199dc8a16b7506f959/mlir/include/mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h#L130-L175) 成符合目标架构的低维向量。机器无关的 `vector` 操作可以进一步转换成机器原生的，比如由 `vector.contract` 操作转换到 [`vector.fma`](https://mlir.llvm.org/docs/Dialects/Vector/#vectorfma-mlirvectorfmaop) 操作。

展开、分解和 lowering 之后，[hoisting](https://github.com/llvm/llvm-project/blob/14f143c9084fc49b45f30a199dc8a16b7506f959/mlir/include/mlir/Dialect/Linalg/Transforms/Hoisting.h) 以及各种规范化（canonicalization）有助于进一步清理中间表示。这其中各种 read/write 的 forward/cancel，以及 insert/extract 操作对的转换，尤其重要。`vector` 方言的操作分层和完整的变换管线在 [03-Vector-Dialect与Patterns](03-Vector-Dialect与Patterns.md) 中讲，那条管线里 IR 的语法逐行解释见 [04-Vector变换实例的IR语法详解](04-Vector变换实例的IR语法详解.md)。

经过这些转换，前面的例子变成：

```mlir
scf.for %ivz = (%idz * %tilez) to %ubz step (%countz * %tilez) {
  scf.for ... {
    %input_subview = memref.subview ...
    %filter_subview = memref.subview ...
    %bias_subview = memref.subview ...
    %output_subview = memref.subview ...
    vector.transfer_read %input_subview ...
    vector.transfer_read %filter_subview ...
    ...
    %v0 = vector.fma ...
    %v1 = vector.fma ...
    ...
    vector.transfer_write %v0, %output_subview ...
    vector.transfer_write %v1, %output_subview ...
    ...
  }
}
```

`linalg` 操作不见了，循环体里列出的是 `vector.transfer_read`、两条 `vector.fma` 和 `vector.transfer_write`。`vector` 方言使用方言内部的转换来进行渐进式 lowering，因此单条 pattern 一般比较简单、机械化，组合起来才能显出作用；但要把它们恰当地排列和使用却比较难，在这方面 `vector` 方言需要进一步改善。

### `scf` 与 `cf` 方言

`linalg` 方言之后的各层使用 [`scf` 方言](https://mlir.llvm.org/docs/Dialects/SCFDialect/)的结构化操作。`scf` 方言包含结构化控制流操作，比如用于分支的 [`scf.if`](https://mlir.llvm.org/docs/Dialects/SCFDialect/#scfif-mlirscfifop) 和用于循环的 [`scf.for`](https://mlir.llvm.org/docs/Dialects/SCFDialect/#scffor-mlirscfforop)。这些操作显式地表示循环变量的范围，不过依然使用 region 来标明边界，这有助于简化分析和转换。一旦生成了最终形态的控制流，只执行一次的分布式循环嵌套（trip-one distributed loop nest）可以被彻底消除，剩下的循环可以进一步转换成基本块以及 [`cf` 方言](https://mlir.llvm.org/docs/Dialects/ControlFlowDialect/)的操作。

到此已经接近整个转换流程的终点。下一步是进行整体的方言转换，导出到其他系统。

## 底层：描述目标的方言

MLIR 中目前有两个底层方言：[`llvm` 方言](https://mlir.llvm.org/docs/Dialects/LLVM/) 和 [`spv` 方言](https://mlir.llvm.org/docs/Dialects/SPIR-V/)，分别用来对 LLVM IR 和 SPIR-V 建模（LLVM IR 和 SPIR-V 各自的设计见 [00-编译器与中间表示的演进](00-编译器与中间表示的演进.md)）。转换成其中任何一个，都是在为导出到外部系统做准备。因为这两个方言描述的是外部的中间表示，它们在类型和指令方面受相应的限制。lower 到 `llvm` 或 `spv` 方言需要进行整体的方言转换，完成之后 IR 中不再有任何非 `llvm` 或非 `spv` 方言的操作。

一般而言，上层应该已经完成各种优化，在这个层次不会再有优化。这个层次的转换多是通用的规范化和清理，以及一些用来保障合法性的转换。

## 张量与向量的抽象差异

前面的例子里，数据要先经 `vector.transfer_read` 从张量或 buffer 取到向量里，计算完再经 `vector.transfer_write` 写回去。这里回答的问题是：为什么在 MLIR 的 lowering 过程中，张量必须不停地 `transfer_read`/`transfer_write`，而向量可以在 SSA 链中直接传递？

### 张量是容器抽象，向量是计算单元抽象

张量的设计意图是数据容器。它描述“一块多维数据存放在那里”，但不能直接对它做计算。`tensor<4x4xf32>` 表示一块 4×4 的浮点数据。要对张量做计算，必须经过三步：

1. 先从张量中提取数据到可以计算的形式（`transfer_read`，得到向量）；
2. 在向量上做计算（`vector.fma`、`arith.addf` 等）；
3. 把计算结果放回张量（`transfer_write`）。

这就是 read/write 循环的根源：张量是一个只能存取的容器，不是计算单元。

向量的设计意图是计算单元。它描述“一组可以直接运算的数据”，`vector<4xf32>` 表示 4 个可以直接做 SIMD 运算的浮点数。可以直接写 `%c = arith.addf %a, %b : vector<4xf32>`。向量有完整的逐元素算术操作，包括 `arith.addf`、`arith.mulf`、`vector.fma` 等。计算结果直接就是向量，不需要经过任何中间容器。

差异的直接来源，是两种类型上可用的操作不同：

| | 张量（`tensor`） | 向量（`vector`） |
|---|---|---|
| 可用的操作 | `linalg.*`、`vector.transfer_read`、`vector.transfer_write`、`tensor.extract_slice`、`tensor.insert_slice` | `arith.*`、`vector.*`、`math.*` |
| 计算方式 | 不能直接计算，必须先取出，再计算，再放回 | 直接计算 |

用 Python 来类比：

```python
# tensor 像 numpy 数组，但不能直接做算术
A = Tensor([4, 4], dtype=f32)          # 一个容器
B = Tensor([4, 4], dtype=f32)
# C = A + B   ← 不允许！tensor 没有算术操作

# 必须走“取出 → 计算 → 放回”的流程
a_vec = transfer_read(A, [0, 0])       # 取出数据
b_vec = transfer_read(B, [0, 0])
c_vec = fma(a_vec, b_vec, acc)          # 在 vector 上计算
C = transfer_write(c_vec, C, [0, 0])   # 放回容器

# vector 像直接可运算的变量
a = Vector([1.0, 2.0, 3.0, 4.0])       # 一个计算单元
b = Vector([5.0, 6.0, 7.0, 8.0])
c = a + b                               # 直接计算，结果就是 vector
d = c * 2.0                             # 继续计算，不需要任何中间步骤
```

需要说明的是，`arith` 的操作能否直接写在张量上，本章依据的两份材料表述并不一致：上面的说法来自配套笔记；博客则说 `arith` 和 `math` 的操作可以支持包括张量在内的各个抽象层级，在流程图里几乎每一层都出现。从本章的例子能看到的是，在张量层级，计算由 `linalg` 操作承载，`arith.addf` 作为负载操作出现在 `linalg.generic` 的 region 里；数据要进入向量，必须经过 `vector.transfer_read`。

### 两种 SSA 链的长短

两者其实都是 SSA 值语义：不可变，每次“修改”都产生新值。但张量的 SSA 链天然更长，每次迭代都要经过一轮“取出、放回”：

```text
Tensor 的 SSA 链（每次迭代）:

%tensor_v0                                      ← 初始张量
  │
  ├─ transfer_read ──→ %vec0                    ← 取出
  │                      │
  │                    fma ──→ %vec_result      ← 计算（在 vector 上）
  │                                │
  ├─ transfer_write ──→ %tensor_v1              ← 放回（新张量）
  │
  ├─ transfer_read ──→ %vec1                    ← 下次迭代又得取出
  │                      │
  │                    fma ──→ %vec_result2
  │                                │
  ├─ transfer_write ──→ %tensor_v2              ← 又放回
  ...

Vector 的 SSA 链（hoisting 后）:

%vec_init                                       ← 初始向量
  │
  ├─ fma ──→ %vec_result                        ← 直接计算
  │             │
  │           fma ──→ %vec_result2              ← 继续计算
  │                      │
  │                    fma ──→ %vec_result3     ← 继续
  ...
```

关键区别在于，向量的 SSA 链可以直接传递计算结果，张量的 SSA 链每传递一次都要经过“取出、放回”。这是张量作为容器抽象的直接后果：容器的设计意图是存放数据，所以要用数据就得取出来，要存结果就得放回去。向量作为计算单元，设计意图就是直接参与运算，所以计算结果本身就是向量，不需要中间步骤。

### 这样设计的理由

张量的纯容器设计带来三点好处。

第一，高层变换的自由度。张量不绑定具体的存储位置和布局（layout），编译器可以自由地做融合、分块等变换，不需要考虑内存分配。两个 `linalg` 操作如果操作同一个张量，编译器可以轻松地把它们融合成一个操作，因为张量是抽象的，融合只是改变 indexing map，不涉及物理数据的搬运。

第二，正确性易于保证。张量是不可变的 SSA 值，没有别名问题，两个不同的张量值一定指向不同的数据。数据流分析和依赖分析因此极其简单，看 SSA def-use 链就够了。

第三，与内存解耦。张量刻意不定义布局、步长（stride）和对齐，这使 bufferization（从 `tensor` 到 `memref` 的转换）可以被推迟到最后，在此之前所有变换都在“纯粹的数学世界”中进行。

向量的计算单元设计带来两点好处。

第一，直接映射到硬件。向量的大小是静态的，直接对应硬件寄存器的宽度；`vector.fma` 直接映射到硬件的 FMA 指令，没有中间抽象层。

第二，SSA 链直接传递。向量值可以在 SSA 链中直接传递，包括作为 `scf.for` 的 `iter_args`，不需要经过任何存取步骤。这就是 hoisting 能消除 read/write 的前提条件：向量本身就是计算结果，不需要容器中转。

### 两者的配合

| | 张量 | 向量 |
|---|---|---|
| 所提供的能力 | 高层变换的自由度 | 低层映射的精确性 |
| 抽象 | 纯容器抽象 | 纯计算抽象 |
| 特点 | 不关心布局 | 直接可计算 |
| 数量 | 无限量 | 对应寄存器 |
| 维度 | 动态维度 | 静态维度 |

张量一头是高层变换的自由度，向量一头是低层映射的精确性，两者之间由 `transfer_read`/`transfer_write` 连接。如果只有张量，编译器可以自由做高层变换，但无法生成可执行的代码；如果只有向量，编译器可以直接生成硬件指令，但缺乏做融合、分块等高层变换所需的信息。两者配合，MLIR 在高层享有变换的自由度，在低层享有映射的精确性，靠 `transfer_read`/`transfer_write` 在两者之间搭桥。hoisting 的本质则是：一旦数据进入了向量的世界，就不再需要退回张量的世界。

## pass、pattern 与方言的组合

前面讲的每一种转换，在实现上都是对 IR 的图重写。MLIR 为此提供了一组分工明确的实体：`Operation`、`Op`、`Pattern`、`Pass` 和 `PassManager`。从它们的职责，以及它们在一条编译流水线里的配合，可以看出 MLIR 的架构是什么样的：一个面向图重写、高度模块化、多层级并发调度的编译器基础设施。

### 五个实体的职责

| 实体 | 技术本质 | 职责 |
|---|---|---|
| `Operation` | 底层 IR 数据结构。MLIR 的基本 IR 节点，是一个类型擦除（type-erased）的 C++ 类实例，由 `MLIRContext` 统一进行内存分配和管理 | 承载所有图拓扑信息和元数据，包含指向操作数、结果、属性字典（`DictionaryAttr`）、后继基本块以及内部嵌套区域的指针集合 |
| `Op` | 零成本的强类型抽象。基于奇异递归模板模式（CRTP）的轻量级 C++ 包装器，本质上只包含一个指向 `Operation` 的指针 | 提供编译期强类型约束和领域特定的 API，把 `Operation` 上按索引访问的通用数据（如 `op->getOperand(0)`）转化成具名的语义接口（如 `addOp.getLhs()`），不带来任何运行时内存开销 |
| `Pattern` | 图重写规则。继承自 `RewritePattern` 的无状态对象，定义局部图转换的静态逻辑，通常由 TableGen（ODS/DRR）自动生成，或者用 C++ 手写 | 封装具体的指令选择、规范化或 lowering 算法。逻辑上分成严格解耦的两部分：match 负责基于 DAG 拓扑的子图同构匹配和合法性校验，rewrite 通过 `PatternRewriter` 对 `Operation` 做增、删、改 |
| `Pass` | IR 转换流水线的一个阶段。继承自 `OperationPass<T>` 的多态执行单元，针对某种特定类型的操作（锚点，通常具备 `IsolatedFromAbove` 特质，如 `FuncOp`）定义局部的遍历和转换上下文 | 构建逻辑上隔离的优化阶段：初始化特定的 `RewritePatternSet`，配置相关的分析，调用底层的遍历驱动引擎（如 `GreedyPatternRewriteDriver` 或 `DialectConversion` 引擎）执行重写 |
| `PassManager` | 并发调度与执行引擎。编译流水线的顶层控制器，维护一个有序的 `Pass` 队列，管理多线程执行池（ThreadPool） | 负责全局 IR 校验（verification）和动态并发分发（concurrent dispatch）：分析 IR 树的嵌套结构，把互相不具有 SSA 数据依赖的子 `Operation` 提取出来，分发给多个线程上的 `Pass` 实例并行执行 |

关于 `Pattern` 有两点需要说明。把 match 和 rewrite 分开来写，说的是逻辑上的两步；在 MLIR 的实现里，每个 pattern 的入口是一个 `matchAndRewrite`，这两步都在这个函数里完成。rewrite 一旦开始修改 IR 就不能中途放弃，greedy 驱动没有回滚机制，相关的约束在 [16-驱动-工作表与监听者](16-驱动-工作表与监听者.md) 中讲。

### 实体之间的组合与调用关系

在 MLIR 的 C++ 架构里，这五个实体遵循严格的组合关系和作用域控制。

配置期的组合关系是：`PassManager` 拥有 1 到 N 个 `Pass`；`Pass` 拥有 0 到 N 个 `Pattern`，后者注册在 `RewritePatternSet` 中。

运行时的作用关系有四条。`PassManager` 直接遍历最顶层的 `Operation`，通常是 `ModuleOp`。`Pass` 绑定并局限于它的泛型参数所声明的锚点 `Operation` 及其子图。`Pattern` 的 match 逻辑以特定 `Op` 的类型标签（Name）为 key，被底层的哈希路由表索引。`Pattern` 的 rewrite 逻辑通过 `PatternRewriter` 实例修改底层的 `Operation` 结构。

### 一条编译流水线的五个阶段

下面的图展示代码从送入 MLIR 编译器到最终输出的完整生命周期里，这五个实体在哪个阶段、什么作用域内发挥作用。图中的 Worklist 即工作表，也就是任务队列。

```text
[阶段 1：流水线构建期]
  |--> 开发者调用 PassManager::addPass(createMyPass())
  |--> Pass 实例被创建
  |--> 在 Pass 的构造或初始化回调中，实例化具体的 Pattern 对象
  |--> Pattern 被聚合为 RewritePatternSet，冻结，并构建底层的哈希路由表
  |
  v
[阶段 2：顶层调度与并发派发期]
  |--> PassManager::run(Operation* module) 被调用
  |--> PM 开始执行第 1 个 Pass（假设为 OperationPass<FuncOp>）
  |--> [PM 扫描 IR 树]   定位所有类型为 FuncOp 的 Operation（如 Func_A、Func_B）
  |--> [PM 验证]         检查顶层 IR 的 SSA 形式和方言合法性
  |--> [PM 派发]         启动线程池
  |
  v
[阶段 3：Pass 执行与图遍历期] ---------------- 多线程环境开始
  +--- 线程 1：Pass 实例 A 作用于 Func_A                    +--- 线程 2：Pass 实例 B 作用于 Func_B
  |                                                         |
  |--> 进入 Pass::runOnOperation()                          |--> 进入 Pass::runOnOperation()
  |--> [实例化引擎] 创建 GreedyPatternRewriteDriver         |--> [实例化引擎] 创建 GreedyPatternRewriteDriver
  |--> [引擎前序遍历] 把 Func_A 内所有 Operation            |--> [引擎前序遍历] 把 Func_B 内所有 Operation
                   推入 Worklist（任务队列）                推入 Worklist（任务队列）
  |
  v
[阶段 4：模式匹配与 IR 修改期] ---------------- 微观核心逻辑
  |--> [While Worklist Not Empty]:
  |       |-- Pop：弹出一个 Operation
  |       |-- Hash Lookup：取 Operation->getName()，在路由表中 O(1) 查找对应的 Pattern 列表
  |       |
  |       |-- For Each 候选 Pattern:
  |       |      |-- cast<MyOp>(Operation)：把底层泛型 Operation 转成具体的 Op 视图
  |       |      |-- match：检查数据依赖、类型属性等合法性
  |       |      |
  |       |      |-- IF match == success:
  |       |      |     |-- rewrite(MyOp, PatternRewriter)：PatternRewriter 分配新的 Operation，
  |       |      |     |                                   修改 Use-Def Chain
  |       |      |     |-- 引擎捕获 Rewriter 事件，把新生成的和受影响的 Operation 重新压入 Worklist
  |       |      |     |-- Break（当前 Operation 处理完毕，触发拓扑刷新）
  |
  |--> Worklist 清空，当前 Pass 实例结束生命周期
  |
  v
[阶段 5：收尾与流水线推进期] ---------------- 多线程环境结束
  |--> PassManager 汇合所有线程（Thread Join）
  |--> [PM 验证] 强制校验所有被 Pattern 修改过的 Operation 是否满足 MLIR 规范约束
  |              失败则触发编译断言；成功则 PassManager 取出队列中的下一个 Pass
  |--> 回到阶段 2 重复，直到所有 Pass 执行完毕
  |
  v
[编译流水线结束，输出最终 IR]
```

阶段 1 是流水线构建期。开发者调用 `PassManager::addPass(createMyPass())`，`Pass` 实例被创建；在 `Pass` 的构造或初始化回调中，实例化具体的 `Pattern` 对象；`Pattern` 被聚合为 `RewritePatternSet`，冻结之后构建底层的哈希路由表。

阶段 2 是顶层的调度与并发派发。`PassManager::run(Operation* module)` 被调用，开始执行第一个 `Pass`，假设它是 `OperationPass<FuncOp>`。`PassManager` 扫描 IR 树，定位所有类型为 `FuncOp` 的 `Operation`（例如 `Func_A`、`Func_B`），验证顶层 IR 的 SSA 形式和方言合法性，然后启动线程池。

阶段 3 是各个 `Pass` 的执行与图遍历，从这里开始进入多线程环境。线程 1 上的 `Pass` 实例 A 作用于 `Func_A`，线程 2 上的实例 B 作用于 `Func_B`。两边都进入 `Pass::runOnOperation()`，实例化驱动引擎 `GreedyPatternRewriteDriver`；引擎做前序遍历，把各自函数内所有的 `Operation` 推入工作表。

阶段 4 是模式匹配与 IR 修改。只要工作表不为空，引擎就反复做下面几步。弹出一个 `Operation`；取它的 `getName()`，在路由表里以 O(1) 的代价查到对应的 `Pattern` 列表；对列表里的每个候选 `Pattern`，先用 `cast<MyOp>(Operation)` 把底层泛型的 `Operation` 转成具体的 `Op` 视图，再调用 match 检查数据依赖、类型属性等合法性；match 成功就调用 rewrite，由 `PatternRewriter` 分配新的 `Operation`、修改 use-def 链；引擎捕获 Rewriter 的事件，把新生成的和受影响的 `Operation` 重新压入工作表，然后 break，当前 `Operation` 处理完毕，并触发拓扑刷新。工作表清空时，当前 `Pass` 实例的生命周期结束。

阶段 5 是收尾与流水线推进，多线程环境到此结束。`PassManager` 汇合所有线程，强制校验所有被 `Pattern` 修改过的 `Operation` 是否满足 MLIR 的规范约束；校验失败就触发编译断言，成功则取出队列中的下一个 `Pass`，回到阶段 2。所有 `Pass` 执行完毕，流水线结束，输出最终的 IR。

### 配置、调度、重写三个层面的结论

从上面的流程可以得出三个结论。

静态层级上，也就是构建期，`PassManager`、`Pass`、`Pattern` 是一种自顶向下的配置打包关系。

动态调度上，也就是宏观的执行期，`PassManager` 关注全局拓扑结构，它唯一的目的是找出合法的隔离边界，把 `Operation` 切割并投递给 `Pass`，以最大化编译器的并行吞吐量。

动态重写上，也就是微观的执行期，`Pass` 放弃线性的控制流，把执行权移交给驱动引擎；引擎使用基于工作表的拓扑排序，驱动 `Pattern` 通过强类型的 `Op` 接口，对底层泛型的 `Operation` 做增删改查。

`Operation` 的部件语义在 [07-Operation](07-Operation.md) 中讲，`Pattern` 的继承体系和 `matchAndRewrite` 的完整过程在 [14-matchAndRewrite](14-matchAndRewrite.md) 中讲，工作表算法、不动点和监听者机制在 [16-驱动-工作表与监听者](16-驱动-工作表与监听者.md) 中讲。

## 小结

机器学习编译器面临深度和广度两方面的挑战，MLIR 用方言这一更高层次的基础组件来应对。理想情况下，具体的机器学习编译器只需要组合现有的方言，再加上自己的扩展或定制。相对于组合来自各个层次的操作，这是粒度更粗的一种构建方式；每个方言包含一套协调的操作和类型，更易于管理，也带来层次更清晰的软件栈。这个愿景需要一些时间才能完全实现。

本章列出的转换流程，覆盖了与代码生成相关的主要方言和转换。MLIR 的做法是把高层次抽象逐步 lower 到低层次抽象，lowering 的过程中做某种形式的问题分解或资源分配来逐渐贴近底层硬件：分块和向量化属于前者，bufferization 和寄存器分配属于后者。张量是不绑定存储的容器，变换的自由度在它这一层；向量是直接可运算的计算单元，对应寄存器；两者靠 `transfer_read`/`transfer_write` 连接。方言和 pattern 都是为这条路径服务的，它们的设计注重尽量减少分析和转换的工作量，并最大化可组合性。

除了本章的内容，Alex 在 Discourse 上的[文章](https://llvm.discourse.group/t/codegen-dialect-overview/2723)和[一篇论文](https://arxiv.org/abs/2202.03293)（arXiv 2202.03293）也有对代码生成流程的讨论。

---

本章内容由 Lei Zhang 的博客文章《机器学习编译器代码生成相关 MLIR Dialect》（[原文链接](https://www.lei.chat/zh/posts/mlir-codegen-dialects-for-machine-learning-compilers/)，CC 4.0 BY-SA）改写而成，并合并了两篇配套笔记的内容：《MLIR 流水线》（五个实体与流水线图）和《Tensor 与 Vector 的抽象差异》（“张量与向量的抽象差异”一节）。本章的配图（`assets/codegen-dialect-hierarchy.svg`）出自同一篇博客，遵循同一许可。
