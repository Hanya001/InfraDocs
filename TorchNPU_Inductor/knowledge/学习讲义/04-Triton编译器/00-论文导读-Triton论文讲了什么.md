# 00 论文导读：Triton 论文讲了什么

本章介绍的是 Philippe Tillet、H. T. Kung 和 David Cox 发表于 MAPL '19 的论文 *Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations*（2019 年 6 月 22 日，美国亚利桑那州凤凰城，DOI 10.1145/3315508.3329973）。论文讨论的问题是：cuBLAS、cuDNN 这类厂商库覆盖不到的算子，怎样在不手写微内核的条件下得到接近厂商库的性能，并且能够移植到不同的硬件。论文给出的答案是 Triton，一种以块（tile）为核心抽象的语言和编译器。块是静态形状的多维子数组。

论文的方法有两部分：一种基于 C 的语言和一个建立在 LLVM 之上的中间表示（IR），用参数化的块变量上的运算来表达张量程序；一组块级的优化 pass，把这些程序编译成高效的 GPU 代码。用 Triton 写出的矩阵乘法和卷积 kernel 可以移植，性能与手工调优的厂商库（cuBLAS、cuDNN）相当；shift convolution 这样的新想法也可以用它高效地实现。

本章按论文原有的章节组织：先看论文要解决的问题和它与其他系统的区别，再依次读 Triton-C 语言、Triton IR、Triton-JIT 编译器和数值实验，最后是结论。论文描述的系统以类 C 的语言 Triton-C 为前端，中间表示建立在 LLVM 之上；[01-导论-kernel全流程](01-导论-kernel全流程.md) 描述的实现以 Python 函数为前端，中间表示建立在 MLIR 之上，两套说法的对应关系列在本章末尾。论文发表在 ACM 数字图书馆（DOI 10.1145/3315508.3329973），本章说明的图都在论文原文里，可以对照查看：[ACM DL](https://doi.org/10.1145/3315508.3329973)。

## 论文要解决的问题

深度学习里新想法的验证和部署，常常受限于基本原语有没有高效的计算 kernel。用不上厂商库（例如 cuBLAS、cuDNN）的操作，如果不是由专家编写自定义实现，设备利用率就会很低；而专家写出的实现通常以牺牲可移植性为代价。因此需要新的编程抽象，让人以很小的性能代价描述自定义的深度学习工作负载。

深度神经网络（DNN）的复兴在很大程度上得益于可编程并行计算设备的普及 [24]。众核架构（例如 GPU）的性能持续提升，研究人员和工程师因此能够用越来越多的数据训练规模越来越大的模型。厂商库（cuBLAS、cuDNN）的作用是尽快把最新的硬件特性带给使用者，但它们只支持一组有限的张量操作，新原语的实现留给了领域专家 [13, 17, 25]。

这种局面推动了多种面向 DNN 的领域特定语言（DSL）的出现。它们基于多面体模型（polyhedral model，例如 Tensor Comprehensions [43]），或者基于循环综合技术（例如 Halide [37]、TVM [10] 和 PlaidML [22]）。这些系统在某些类别的任务上通常表现良好，深度可分离卷积就是一例（MobileNet [20] 使用这种卷积）。但它们在实践中往往比厂商库慢得多（论文图 1），而且表达能力不足，实现不了那些不能在嵌套循环中用仿射数组索引直接描述的结构化稀疏模式 [28, 31, 47]。

**论文图 1**（PDF 第 1 页）在 Roofline 模型 [46] 下比较了各种 `C = AB^T` 的实现，测试平台是 NVIDIA GeForce GTX1070。A 是 1760×1760 的矩阵，B 是 N×1760 的矩阵，N 用来调节算术强度（arithmetic intensity）。横轴是算术强度（单位 TFLOP/GB，对数刻度），纵轴是性能（TFLOPS）。图中的黑色折线是 Roofline 模型给出的上界，其余五种标记是 cuBLAS 10.0、Triton、Auto-TVM、Tensor Comprehensions 和 PlaidML。Triton 和 cuBLAS 的点都在 Roofline 折线附近，另外三种 DSL 的点都明显低于它们。

这类问题常用微内核（micro-kernel）[11, 21] 来解决，也就是手写的块级内联函数。微内核需要大量手工劳动，而且不能移植。针对分块（tiling）近来也出现了一些高级编程抽象 [23, 41]，但底层的编译器后端仍然不支持块级的操作和优化。论文因此提出 Triton（论文图 2）：一个开源的中间语言和编译器，用来描述分块程序（tiled program），并把它们编译成高效的 GPU 代码。项目地址是 http://triton-lang.org。

**论文图 2**（PDF 第 2 页）是 Triton 的整体结构。Triton-C 的程序先变成 Triton-IR，再交给 Triton-JIT。另有一个"与现有 DSL 的接口"通向 Triton-C 和 Triton-IR，论文不讨论这个接口。Triton-JIT 内部是一个循环：自动调优器（auto-tuner）之后依次是机器无关 pass 和机器相关 pass，最后得到机器码；机器码还有一条线通向基准测试模块（benchmark），再由它反馈给自动调优器。

论文把贡献分成四项：

- **Triton-C（论文第 3 节）**：一种类似 C 的语言，用参数化的块变量表达张量程序。它的目标是为现有的 DNN 转译器（例如 PlaidML、Tensor Comprehensions）和熟悉 CUDA 的程序员提供一个稳定的接口。
- **Triton-IR（论文第 4 节）**：一种基于 LLVM 的中间表示，适合做块级的程序分析、变换和优化。在这项工作里，Triton-IR 程序在解析 Triton-C 的过程中直接构建；论文也指出，将来可以从嵌入式 DSL 或者更高层的 DNN 编译器（例如 TVM）自动生成。
- **Triton-JIT（论文第 5 节）**：一个即时（JIT）编译器和代码生成后端，把 Triton-IR 程序编译成高效的 LLVM 位码（bitcode）。它包含三部分：一组块级的、与机器无关的 pass，用来在不依赖具体编译目标的前提下简化输入的计算 kernel；一组块级的、与机器相关的 pass，用来生成能在 GPU 上高效运行的 LLVM-IR；一个自动调优器，用来优化前面这些 pass 关联的元参数。
- **数值实验（论文第 6 节）**：验证 Triton 能做到三件事：生成的矩阵乘法实现与 cuBLAS 性能相当，并且在循环网络和 transformer 网络上比替代的 DSL 最多快 3 倍；重新实现 cuDNN 用于密集卷积的 `IMPLICIT_GEMM` 算法而不损失性能；为 shift-conv [47] 模块这类新的研究想法创建高效的实现。

## 与三类 DNN 编译系统的区别

深度学习框架 [1, 9, 36] 和深度学习库对新型网络结构和算法的出现起了重要作用。线性代数编译器的分析型 [5, 48] 和经验型 [6, 30] 启发式方法虽然都有进展，这些软件仍然不可避免地依赖手工优化的子程序（例如 cuBLAS 和 cuDNN）。于是出现了多种用于 DNN 的 DSL 和编译器，它们大体基于下面三种方法之一：

| 方法 | 代表系统 | 做法 |
|---|---|---|
| 张量级 IR（tensor-level IR） | XLA [16]、Glow [38] | 通过模式匹配，把张量程序转换成预定义的 LLVM-IR 和 CUDA-C 操作模板（例如张量收缩、逐元素操作） |
| 多面体模型 [18] | Tensor Comprehensions（TC）[43]、Diesel [14] | 把一个或多个 DNN 层到 LLVM-IR、CUDA-C 程序的编译过程参数化并自动化 |
| 循环综合器（loop synthesizer） | Halide [37]、TVM [10] | 把张量计算转换成循环嵌套，再用用户定义的调度手动优化；调度可以参数化 [11] |

Triton 的做法是在传统编译管线中加入块级的操作和优化。与这三种方法相比，它有三点不同：比 XLA 和 Glow 更灵活；支持非仿射的张量索引，TC 和 Diesel 不支持；自动推断可行的执行调度，不需要像 Halide 或 TVM 那样手动指定。这些好处的代价是编程量增加。下面是同一矩阵乘法 `C = A × B^T` 在这几种 DSL 中的实现，每种都只有一行：

```c
C = tf.matmul(A, tf.transpose(B))                    // TF
C[i, j: I, J] = +(A[i, k] * B[j, k]);               // PlaidML
C(i, j) +=! A(i, k) * B(j, k)                        // TC
tvm.sum(A[i, k] * B[j, k], axis=k)                   // TVM
```

用 Triton-C 写同一个计算需要三十行左右，见本章的"矩阵乘法示例"一节。

## Triton-C 语言

Triton-C 的目标是为现有的（以及将来的）DNN 转译器和熟悉底层 GPU 编程的程序员提供一个稳定的前端。它的语法接近 CUDA，语义接近 NumPy [35]，编程模型是单程序多数据（SPMD）。

### 语法扩展

Triton-C 的语法以 ANSI C（更具体地说是 CUDA-C）为基础，为了适应后两节的语义和编程模型做了修改和扩展。扩展分为四类。

**块声明。** Triton-C 用专门的语法声明多维数组，例如 `int tile[16, 16]`，以强调它与 ANSI C 中的嵌套数组 `int tile[16][16]` 在语义上的区别。块的形状必须是常量，也可以用 `tunable` 关键字让它参数化。一维的整数块可以用省略号初始化，例如 `int range[8] = 0 ... 8`。

**内建函数。** 逐元素的数组运算（`+`、`-`、`&&`、`*` 等）沿用 C 的语法，另外增加了 `dot`、`trans`、`get_global_range` 三个内建函数，用来支持块语义和 SPMD 编程模型。

**广播。** N 维块可以沿任意轴广播，写法是 `newaxis` 关键字加通常的切片语法，例如 `int broadcast [8, 8] = range[:, newaxis]` 用来堆叠出列。对块做切片来取标量或者子数组，除此以外是不允许的。

**谓词化。** 块操作内部的基本控制流（论文 4.3 节）用带 `@` 前缀的谓词化语句实现。

论文代码清单 3 给出了这些扩展的语法：

```
// 广播语义
slice       : ':' | 'newaxis'
slice_list  : slice | slice_list ',' slice
slice_expr  : postfix_expr | expr '[' slice_list ']'
// 范围初始化
constant_range : expr '...' expr
// 内建函数
global_range  : 'get_global_range' '(' constant ')'
dot           : 'dot' '(' expr ',' expr ')'
trans         : 'trans' '(' expr ',' expr ')'
intrinsic_expr : global_range | dot | trans
// 谓词化
predicate_expr : '@' expr
// 抽象声明符的块扩展
abstract_decl : abstract_decl | '[' constant_list ']'
// C 表达式的扩展
expr          : expr | constant_range | slice_expr | intrinsic_expr
// C 说明符的扩展
storage_spec  : storage_spec | 'kernel'
type_spec     : type_spec | 'tunable'
// C 语句的扩展
statement     : statement | predicate_expr statement
```

### 块语义

Triton-C 内建的块类型和块运算（论文称为块语义，tile semantics）带来两个好处。第一，块内部的内存合并 [12]、缓存管理 [32] 和专用硬件的利用 [27] 这些影响性能的细节被隐藏起来，张量程序的结构因此更简单。第二，编译器可以自动执行这些优化，论文第 5 节讲的就是这些优化。

### 广播语义

Triton-C 中的块是强类型的：有些指令在静态层面就要求操作数遵守严格的形状约束。例如，标量不能直接加到数组上，必须先把标量广播成合适的形状。广播语义 [35] 用下面两条规则隐式地完成这些转换：

1. 填充（padding）：用 1 把较短的操作数的形状从左边补齐，直到两个操作数的维数相同。
2. 广播（broadcasting）：按需要复制两个操作数的内容，直到它们的形状相同；做不到时就报错。

```c
int a[16], b[32, 16], c[16, 1];
// a 先被重塑为 [1, 16]，然后被广播到 [32, 16]
int x_1[32, 16] = a[newaxis, :] + b;
// 同上，但隐式完成
int x_2[32, 16] = a + b;
// a 先被重塑为 [1, 16]
// a 被广播到 [16, 16]
// c 被广播到 [16, 16]
int y[16, 16] = a + c;
```

### 编程模型

GPU 上的 CUDA 代码依靠 SPMD 编程模型 [4] 执行，每个 kernel 与启动网格（launch grid）中一个可识别的线程块对应。Triton 的编程模型与此相似，但有两点不同：每个 kernel 是单线程的，并行化由编译器自动完成；每个 kernel 实例对应一组全局范围（global range），不同实例的全局范围各不相同（论文图 3）。这样写出的 kernel 更简单，里面不存在 CUDA 那样的并发原语（共享内存同步、线程间通信等）。

**论文图 3**（PDF 第 4 页）对比了两种编程模型。CUDA 一侧，主机（Host）上的 kernel 启动设备（Device）上的网格（Grid），网格里有若干线程块，图中是 `Block (0,0)` 到 `Block (1,2)`；每个线程块里有若干线程，图中是 `Thread (0,0)` 到 `Thread (2,1)`。Triton 一侧，网格里的每个块（图中是 `Block (1,1)`）里只有一个 `Program`，它带着自己的全局范围，图中是沿两个方向的 `Range(0)` 和 `Range(1)`。

与 kernel 关联的全局范围用内建函数 `get_global_range(axis)` 查询，查询的结果可以用来构造指针块，下面的矩阵乘法示例就是这样用的。

### 矩阵乘法示例

论文代码清单 1 是 `C = A × B^T` 在 Triton-C 中的实现。其中 `tunable`、`kernel`、`newaxis`、`get_global_range`、`dot`、`trans` 和 `@` 前缀是 Triton 特有的，其余是 C 的语法。

```c
// 块的形状是参数化的，
// 可由编译后端优化
const tunable int TM = {16, 32, 64, 128};
const tunable int TN = {16, 32, 64, 128};
const tunable int TK = {8, 16};
// C = A * B.T
kernel void matmul_nt(float *a, float *b, float *c,
                       int M, int N, int K) {
  // 索引的一维块
  int rm[TM] = get_global_range(0);
  int rn[TN] = get_global_range(1);
  int rk[TK] = 0 ... TK;
  // 累加器的二维块
  float C[TM, TN] = 0;
  // 指针的二维块
  float *pa[TM, TK] = a + rm[:, newaxis] + rk * M;
  float *pb[TN, TK] = b + rn[:, newaxis] + rk * K;
  for (int k = K; k >= 0; k -= TK) {
    bool check_k[TK] = rk < k;
    bool check_a[TM, TK] = (rm < M)[:, newaxis] && check_k;
    bool check_b[TN, TK] = (rn < N)[:, newaxis] && check_k;
    // 加载块操作数
    float A[TM, TK] = check_a ? *pa : 0;
    float B[TN, TK] = check_b ? *pb : 0;
    // 累加
    C += dot(A, trans(B));
    // 更新指针
    pa = pa + TK * M;
    pb = pb + TK * N;
  }
  // 写回累加器
  float *pc[TM, TN] = c + rm[:, newaxis] + rn * M;
  bool check_c[TM, TN] = (rm < M)[:, newaxis] && (rn < N);
  @check_c *pc = C;
}
```

程序可以按下面的顺序读。

- 开头的三个 `const tunable int` 声明定义三个块形状参数 `TM`、`TN`、`TK`，每个参数列出候选值：`TM` 和 `TN` 从 16、32、64、128 里选，`TK` 从 8、16 里选。选哪一组值由编译后端优化。
- `kernel void matmul_nt(...)` 用 `kernel` 说明符声明一个 kernel。
- `rm`、`rn` 是一维的索引块，分别是沿轴 0 和轴 1 查询到的全局范围；`rk` 是从 0 到 `TK` 的整数范围。
- `C` 是 `TM × TN` 的累加器，初值是 0。
- `pa`、`pb` 是二维的指针块。`rm[:, newaxis]` 把 `rm` 变成一列，`rk * M` 是一行，两者相加时按广播语义得到 `TM × TK` 的块，所以 `pa` 的第 m 行第 k 列是 `a + rm[m] + rk[k] * M`。
- `for` 循环沿 K 维每次前进 `TK`。循环体里，`check_k` 标出 `rk` 中小于 `k` 的下标；`check_a`、`check_b` 是二维的谓词块，要求行下标在界内（`rm < M`、`rn < N`）并且 `check_k` 成立。`check_a ? *pa : 0` 在谓词为真的位置解引用指针加载数据，其余位置填 0。`C += dot(A, trans(B))` 做一次块级的矩阵乘法并累加，然后两个指针块各前进一步。
- 循环结束后写回。`pc` 是输出的指针块，`check_c` 标出输出矩阵范围内的位置，`@check_c *pc = C;` 是谓词化的赋值语句，只在 `check_c` 为真的位置写入。

## Triton IR

Triton-IR 是一种基于 LLVM 的中间表示，目的是为块级的程序分析、变换和优化提供合适的环境。在这项工作里，Triton-IR 程序在解析 Triton-C 的过程中直接构建，将来也可以直接从更高层的 DSL 生成。

Triton-IR 程序与 LLVM-IR 程序的高级结构相同，另外增加了若干扩展，用来支持块级的数据流分析和控制流分析。这些扩展是执行论文第 5 节那些优化的前提，也是安全访问任意形状张量的前提（论文第 6 节）。

### 程序结构：模块、函数和基本块

Triton-IR 的结构与 LLVM-IR 相同，分三层。

**模块（module）。** 最高的层次上，一个 Triton-IR 程序由一个或多个模块组成。模块是基本的编译单元，彼此独立编译，最后由链接器聚合；链接器负责解析前向声明，并适当地合并全局定义。每个模块由函数、全局变量、常量和其他符号（例如元数据、函数属性）组成。

**函数。** 函数定义由返回类型、名称和参数列表（可以为空）组成。可以按需要加上可见性、对齐和链接说明符。函数属性（例如内联提示）和参数属性（例如只读、别名提示）也可以指定，编译器后端借此执行更激进的优化，例如更好地利用只读内存缓存。函数头之后是函数体，由一组基本块组成，基本块之间的依赖关系构成函数的控制流图（CFG）。

**基本块（basic block）。** 基本块是一段直线代码，只能在末尾包含终止指令（分支或返回）。

Triton-IR 使用静态单赋值形式（SSA）：每个基本块里的每个变量只能被赋值一次，并且在使用之前已经定义。因此每个基本块隐式地定义了一张数据流图（DFG），图中的不同路径对应程序 SSA 表示里的 use-def 链。这种形式可以直接从抽象语法树（AST）构造出来 [7]。

### 块的类型和重分块指令

多维块是 Triton-IR 中数据流分析的核心，声明语法类似 LLVM-IR 中的向量声明。例如 `i32<8, 8>` 是 8×8 的 32 位整数块的类型。Triton-IR 里没有 `tunable` 关键字，所以参数化的形状必须在生成程序之前解析成确定的值。论文里这件事由 Triton-JIT 的自动调优器完成（论文 5.3 节）。

为了支持广播语义，Triton-IR 引入了一组重分块（retiling）指令：

- `reshape` 指令用输入参数中的数据创建指定形状的块。它特别适合用来把变量重新解释成维数更高的数组：先用 1 把输入的形状补齐，为隐式或显式的广播做准备。
- `broadcast` 指令沿大小为 1 的维度把输入参数复制需要的次数，创建指定形状的块。

**论文图 4**（PDF 第 5 页）是 `broadcast <3, 3>` 指令。输入是 3×1 的列向量 `[a, b, c]` 时，结果的每一行是同一个元素（`a a a`、`b b b`、`c c c`）；输入是 1×3 的行向量 `[a b c]` 时，结果的三行相同（每行都是 `a b c`）。

常规的标量指令（`cmp`、`getelementptr`、`add`、`load` 等）都保留下来，并做了扩展，用来表示对块操作数逐元素执行的操作。Triton-IR 还为转置（`trans`）和矩阵乘法（`dot`）提供了专用的算术指令。

### 块内的控制流：谓词化 SSA

块级操作带来一个问题：块内部的分歧控制流无法表达。例如，程序可能需要有选择地保护块级加载、避免内存访问违规，但这不能用分支实现，因为块的元素不能单独访问。

论文用谓词化 SSA 形式（PSSA）[8] 和 ψ 函数 [39] 解决这个问题，为此在 Triton-IR 中加入两类指令。论文代码清单 6 是一个例子：

```
;pt[i,j], pf[i,j] = (true, false) 如果 x[i,j] < 5
;pt[i,j], pf[i,j] = (false, true) 如果 x[i,j] >= 5
%pt, %pf = icmpp slt %x, 5
@%pt %x1 = add %y, 1
@%pf %x2 = sub %y, 1
; 合并来自不同谓词的值
%x = psi i32 <8,8> [%pt, %x1], [%pf, %x2]
%z = mul i32<8,8> %x, 2
```

- `cmpp` 指令 [8] 类似通常的比较指令（`cmp`），区别是它返回两个互为相反的谓词，而不是一个。论文正文把它写作 `cmpp`，清单里写的是 `icmpp`。在这段清单里，`%pt, %pf = icmpp slt %x, 5` 把块 `x` 的每个元素与 5 比较，`x[i,j] < 5` 的位置上 `(pt[i,j], pf[i,j])` 是 `(true, false)`，否则是 `(false, true)`。
- `psi` 指令合并来自不同谓词化指令流的指令。清单里 `@%pt` 和 `@%pf` 开头的两条语句各只在自己的谓词为真的元素上生效，一条计算 `%y + 1`，另一条计算 `%y - 1`；`psi` 按谓词把两个结果合并成 `%x`，后面的 `mul` 就可以对整块统一计算。

### ReLU 示例

论文代码清单 5 是 `A = max(A, 0)` 在 Triton-IR 中的实现。清单里的块形状（8×8）不是参数化的；论文中它们的值由 Triton-JIT 实例化。

```
define kernel void @relu(float* %A, i32 %M, i32 %N) {
prologue:
  %rm = call i32 <8> get_global_range(0);
  %rn = call i32 <8> get_global_range(1);
  ; 广播形状
  %1 = reshape i32 <8, 8> %M;
  %M0 = broadcast i32 <8, 8> %1;
  %2 = reshape i32 <8, 8> %N;
  %N0 = broadcast i32 <8, 8> %2;
  ; 广播全局范围
  %3 = reshape i32 <8, 1> %rm;
  %rm_bc = broadcast i32 <8, 8> %3;
  %4 = reshape i32 <1, 8> %rn;
  %rn_bc = broadcast i32 <8, 8> %4;
  ; 计算掩码
  %pm = icmp slt %rm_bc, %M0;
  %pn = icmp slt %rn_bc, %N0;
  %msk = and %pm, %pn;
  ; 计算指针
  %A0 = splat float*<8, 8> %A;
  %5 = getelementptr %A0, %rm_bc;
  %6 = mul %rn_bc, %M0;
  %pa = getelementptr %5, %6;
  ; 计算结果
  %a = load %pa;
  %_0 = splat float <8, 8> 0;
  %result = max %float %a, %_0;
  ; 写回
  store fp32 <8, 8> %pa, %result
}
```

程序只有一个基本块 `prologue`，按注释分成几段。

- 前两条指令调用 `get_global_range`，得到两个一维的索引块 `%rm`、`%rn`，各含 8 个 32 位整数。
- "广播形状"一段用 `reshape` 和 `broadcast` 把标量 `%M`、`%N` 变成 8×8 的块 `%M0`、`%N0`。
- "广播全局范围"一段先把 `%rm` 重整成 8×1、把 `%rn` 重整成 1×8，再用 `broadcast` 沿大小为 1 的维度复制，得到两个 8×8 的块 `%rm_bc`、`%rn_bc`。
- "计算掩码"一段用 `icmp slt` 逐元素比较：`%pm` 标出行下标小于 `M` 的位置，`%pn` 标出列下标小于 `N` 的位置，两者取 `and` 得到掩码 `%msk`。
- "计算指针"一段先用 `splat` 把基指针 `%A` 复制成 8×8 的指针块 `%A0`，再做两次 `getelementptr`：第一次按行下标 `%rm_bc` 偏移，第二次按 `%rn_bc * %M0` 偏移，得到指针块 `%pa`。
- 最后两段，`load` 从 `%pa` 取出块 `%a`，`splat` 生成一个全是 0 的块 `%_0`，`max` 逐元素取较大的值得到 `%result`，再把它 `store` 回 `%pa` 指向的位置。

## Triton-JIT 编译器

Triton-JIT 的目标是用一组与机器无关的 pass（论文 5.1 节）和一组与机器相关的 pass（论文 5.2 节）简化 Triton-IR 程序，并把它们编译成高效的机器码；自动调优引擎（论文 5.3 节）为这些 pass 搜索参数。

### 与机器无关的 pass

**预取。** 循环内的块级内存操作可能带来问题：如果没有足够多的相互独立的指令，这些操作引起的延迟就无法隐藏。Triton-JIT 直接在 Triton-IR 中检测循环，在需要的地方加入适当的预取代码（论文代码清单 7）。

```
// 预取前
B0:
  %p0 = getelementptr %1, %2
B1:
  %p = phi [%p0, B0], [%p1, B1]
  %x = load %p
  ; 递增指针
  %p1 = getelementptr %p, %3

// 预取后
B0:
  %p0 = getelementptr %1, %2
  %x0 = load %p0
B1:
  %p = phi [%p0, B0], [%p1, B1]
  %x = phi [%x0, B0], [%x1, B1]
  ; 递增指针
  %p1 = getelementptr %p, %3
  ; 预取
  %x1 = load %p
```

变换前，循环体 `B1` 里先对指针 `%p` 做 `load`，然后递增指针。变换后，循环之前的 `B0` 里多了一次 `load %p0`，把第一个值提前取出来；循环体里的 `%x` 改由 `phi` 指令得到；循环体末尾对递增后的指针再做一次 `load`，取出下一轮要用的 `%x1`。这样每一轮迭代加载的是下一轮的数据。

**块级窥孔优化。** Triton-IR 中的块级操作给窥孔优化器（peephole optimizer）[29] 带来了新的机会。例如，对任意块 X 可以用恒等式 `X = (X^T)^T` 化简连续的转置。作者认为，与对角块有关的其他代数性质将来也可以利用。

### 机器模型和四项与机器相关的优化

论文的机器相关 pass 针对的是论文图 5 所示的高层机器模型。Triton-JIT 在这一层做四项优化：层次化分块（hierarchical tiling）、内存合并（memory coalescing）、共享内存分配（shared memory allocation）和共享内存同步（shared memory synchronization）。

**论文图 5**（PDF 第 6 页）的左边是层次化分块，右边是机器模型。左边，一个 kernel 实例里有若干大小可以不同的块；每个块由若干微块（micro-tile）组成，微块再由若干纳米块（nano-tile）组成。右边自上而下是设备（device）、核心（core）和 SIMD 单元：一个设备有四个核心 `Core1` 到 `Core4` 以及 DRAM；每个核心有两个 SIMD 单元（`SIMD1`、`SIMD2`），共享内存里有 `B0` 到 `B3` 四个缓冲区，另有一个寄存器堆（register file）；每个 SIMD 单元有四个 ALU 和两个 LD/ST 单元，LD/ST 单元与 DRAM 相连。图中的连线给出两边的对应关系：块对应核心，微块对应 SIMD 单元，纳米块对应 ALU 和 LD/ST 单元。

**层次化分块。** 嵌套的分块策略（论文图 5）把块分解成微块，再分解成纳米块，目的是尽可能贴合机器的计算能力和内存层次结构。这种技术在自动调优框架 [34, 40] 中很常用；Triton-IR 的结构使编译器可以为任何可表达的程序自动枚举并优化有效的嵌套分块配置，而且不需要多面体模型那套机制。

**内存合并。** 相邻线程同时访问相近的内存位置时，这样的内存访问称为合并的（coalesced）。这一点重要，因为内存通常以较大的块为单位从 DRAM 中读取。Triton-IR 程序是单线程的，并行化由编译器完成，所以编译器后端可以安排每个微块内部线程的顺序，在可能的情况下避免非合并的内存访问。这样减少了加载一列块元素所需的内存事务数（论文图 6）。

**论文图 6**（PDF 第 6 页）对比了非合并 (a) 和合并 (b) 两种 DRAM 访问，不同颜色代表不同线程，左侧的箭头表示依次处理 `ptr0`、`ptr1` 两个微块。(a) 中微块用到的元素在内存里和用不到的元素交错，按 I/O 粒度读进来的数据有一部分被加载却没有用到（图中画斜线的格子，注为 "Loaded but not used"）；(b) 中一个微块用到的元素在内存里连在一起，读进来的数据全部有用。

**共享内存分配。** 算术强度高的块级操作（例如 `dot`）把操作数暂时存放在快速的共享内存里会更快。共享内存分配 pass 要决定何时、把哪些块暂存到这块空间。做法（论文图 7）：先计算每个相关变量的活跃区间（live range），再使用文献 [15] 提出的线性时间存储分配算法。

**论文图 7**（PDF 第 6 页）的左边是时间轴上的四个活跃区间，大小依次是 4kB、4kB、4kB、8kB，相邻的区间两两重叠。右边是把它们放进内存后的结果，纵轴是内存容量，横轴是时间：第二个 4kB 的区间叠在第一个上面，因为两者在时间上重叠；第三个 4kB 的区间接在第一个后面，两者不重叠，可以复用同一块空间；8kB 的区间接在后两个之后。这样需要的容量是 8kB，小于四个区间大小之和。

**共享内存同步。** 在论文的机器模型里，对共享内存的读写是异步的。共享内存同步 pass 的目标是在生成的 GPU 源代码中自动插入屏障（barrier），保持程序的正确性。做法是用下面四个数据流方程做前向的数据流分析，检测写后读（RAW，read-after-write）和读后写（WAR，write-after-read）冲突。记号 s 表示一条语句，`pred(s)` 是它的前驱语句：

```
in(RAW)_s  = ⋃_{p ∈ pred(s)} out(RAW)_p
in(WAR)_s  = ⋃_{p ∈ pred(s)} out(WAR)_p

out(RAW)_s = ∅                      如果 in(RAW)_s ∩ read(s)  ≠ ∅ （触发 barrier）
out(RAW)_s = in(RAW)_s ∪ write(s)   否则
out(WAR)_s = ∅                      如果 in(WAR)_s ∩ write(s) ≠ ∅ （触发 barrier）
out(WAR)_s = in(WAR)_s ∪ read(s)    否则
```

方程的含义可以这样读。一条语句的 `in` 集合是所有前驱的 `out` 集合的并集。`out(RAW)` 记录到当前语句为止、还没有被屏障隔开的所有写操作：如果当前语句读了其中的某个位置，就插入一个屏障并把集合清空，否则把这条语句自己的写操作并进集合。`out(WAR)` 同理，只是读和写互换：集合记录的是读操作，当前语句写了其中的某个位置时插入屏障并清空集合。论文里共享内存同步只有这一组方程；Triton 源码里屏障和 Membar 的插入见 [11-内存优化](11-内存优化.md)。

### 自动调优器

传统的自动调优器 [42, 45] 依赖手写的参数化代码模板，在预先定义的工作负载上取得好的性能。Triton-JIT 不用模板：它把前面每个优化 pass 关联的元参数拼接起来，直接从 Triton-IR 程序中提取优化空间。

这项工作只考虑层次化分块 pass，每个块的每一维最多 3 个分块参数。这些参数用穷举搜索优化，候选值是 2 的幂，范围是：块大小在 32 到 128 之间，微块大小在 8 到 32 之间，纳米块大小在 1 到 4 之间。作者指出将来可以使用更好的自动调优方法。Triton 源码里的自动调优见 [17-Autotuning](17-Autotuning.md)。

## 数值实验

论文在来自深度学习文献的各种工作负载上评估 Triton 的性能。实验平台是 NVIDIA GeForce GTX1070。比较对象是当时最新的厂商库（cuBLAS 10.0、cuDNN 7.0）和相关的编译器技术（Auto-TVM、TC、PlaidML）。在适用的情况下，按照官方文档的指南针对每个具体的问题大小对这些 DSL 分别做了自动调优。

### 矩阵乘法

形如 `A = D × W^T` 的矩阵乘法（D 是 M×K 矩阵，W 是 N×K 矩阵）是神经网络计算的核心。这里考虑的任务取自循环网络（DeepSpeech2 [3]）和 transformer 网络 [44]，结果见论文图 8。

**论文图 8**（PDF 第 7 页）是三组任务的柱状图，纵轴是 TFLOPS，五种颜色分别是 Triton、cuBLAS 10.0、AutoTVM、Tensor Comprehensions 和 PlaidML。横轴的标签是任务的形状：

| 任务组 | 形状 |
|---|---|
| Square（M=N=K） | 512、1024、2048 |
| DeepSpeech2（M, N, K） | (35, 8457, 1760)、(6144, 32, 1536)、(3072, 128, 1024)、(1760, 128, 1760)、(7680, 64, 2560)、(1760, 7133, 1760) |
| Transformer（M, N, K） | (512, 32, 512)、(512, 32, 2048)、(2048, 32, 512) |

论文对图 8 的结论有三条。

- Triton 和 cuBLAS 总体上不相上下，在某些任务上达到设备峰值性能的 90% 以上。
- 对于较浅的（shallow）transformer 网络，cuBLAS 仍然比 Triton 快。原因是 cuBLAS 使用了三维算法 [2]，这种算法把很深的归约拆成互相独立的段，在 M 和 N 太小时提供更多的并行性。图 8 的 Transformer 一组里三个任务的 N 都是 32，这一组里 cuBLAS 的柱比 Triton 高。
- 在其他情况下，现有的 DSL 比 Triton 慢 2 到 3 倍。例外是 TVM：当输入形状是 32 的倍数时，它慢不到 2 倍。

### 卷积

卷积神经网络（CNN）是一类重要的机器学习模型，DSL 和编译器应当很好地支持它们。CNN 的基础是卷积层（论文图 9a），把卷积层实现成矩阵乘法（论文图 9b）才能利用专用的张量处理硬件，而现有的 DSL 还不支持这种实现。这一节评测两部分内容：Triton 对 cuDNN 的 `IMPLICIT_GEMM` 算法的重新实现（论文 6.2.1 节），以及为移位卷积提供的第一个融合 kernel（论文 6.2.2 节）。这些例程用指针增量的查找表来实现，见后面的代码清单 8。

**论文图 9**（PDF 第 7 页）分上下两部分。上半部分 (a) 是一个卷积层：密集卷积（Dense-Conv）把数据（尺寸 C×H×W）与一组滤波器（每个 R×S，共 K 个）做卷积，得到激活值（尺寸 K×P×Q）；移位卷积（Shift-Conv）先把每个通道的数据各自平移一个偏移，再用逐点的（point-wise）滤波器做卷积，得到同样的激活值。下半部分 (b) 是等价的矩阵乘法：数据排成 `C(RS) × HW` 的矩阵，行是 `d0`、`d1` 等；滤波器排成 `C(RS) × K` 的矩阵，列是 `f0`、`f1` 到 `fk`；两者相乘得到 `K × HW` 的激活值矩阵，行是 `a0`、`a1` 等。

#### 密集卷积

这一小节考虑的卷积层来自深度学习文献，参数见论文表 1。

| 任务 | H | W | C | B | K | R | S | 应用 |
|---|---|---|---|---|---|---|---|---|
| Task 1 | 112 | 112 | 64 | 4 | 128 | 3 | 3 | ResNet [19] |
| Task 2 | 56 | 56 | 128 | 4 | 256 | 3 | 3 | ResNet |
| Task 3 | 28 | 28 | 256 | 4 | 512 | 3 | 3 | ResNet |
| Task 4 | 14 | 14 | 512 | 4 | 512 | 3 | 3 | ResNet |
| Task 5 | 7 | 7 | 512 | 4 | 512 | 3 | 3 | ResNet |
| Task 6 | 161 | 700 | 1 | 8 | 64 | 5 | 5 | DeepSpeech2 [3] |
| Task 7 | 79 | 341 | 32 | 8 | 32 | 5 | 10 | DeepSpeech2 |

表头中 C、H、W、R、S、K 的含义与论文图 9 相同：C 是数据的通道数，H、W 是数据的高和宽，R、S 是滤波器的高和宽，K 是滤波器的个数。B 一栏论文没有解释，取值是 4 或 8。

**论文图 10**（PDF 第 8 页）是隐式矩阵乘法的性能柱状图：两组柱分别是 Triton 和 cuDNN 7.0 的 `IMPLICIT_GEMM`，横轴是 Task 1 到 Task 7，前五个属于 ResNet，后两个属于 DeepSpeech2。结论有两条。

- 对 ResNet 的五个任务，Triton 优于 cuDNN 的 `IMPLICIT_GEMM` 实现。作者推测原因是 cuDNN 还为 3×3 卷积维护着更好的算法（即 Winograd [25]），留给优化这个次要 kernel 的工程资源较少。
- 当快速算法不可用时（例如 DeepSpeech2 的两个任务），cuDNN 和 Triton 不相上下。

#### 移位卷积

最后，论文把表 1 中的 Task 1 到 5 实现为移位卷积，这是一种新的 CNN 方法（论文图 9a）。比较两种实现：朴素实现依赖手写的 shift kernel，再单独调用 cuBLAS；另一种是 Triton 中融合的 shift-conv 模块（论文代码清单 8）。论文还报告了不做 shift 时（也就是 1×1 卷积）能够达到的最大性能。**论文图 11**（PDF 第 8 页）给出了结果：横轴是 Task 1 到 Task 5，三组柱分别是 Naive shift、Fused shift 和 Maximum attainable performance，纵轴是 TFLOPS。Fused shift 的柱紧挨着最大可获得性能的柱，Naive shift 的柱低于另外两组，Triton 的实现几乎完全隐藏了 shift 的代价。

论文代码清单 8 是 shift-convolution 在 Triton-C 中的实现：

```c
const tunable int TM = {16, 32, 64, 128};
const tunable int TN = {16, 32, 64, 128};
const tunable int TK = {8};
__constant__ int* delta = alloc_const int [512];
for(int c = 0; c < C; c++)
  delta[c] = c*H*W + shift_h[c]*W + shift_w[c]
void shift_conv(restrict read_only float *a,
                restrict read_only float *b, float *c,
                int M, int N, int K){
  int rxa[TM] = get_global_range[TM](0);
  int ryb[TN] = get_global_range[TN](1);
  int rka[TK] = 0 ... TK;
  int rkb[TK] = 0 ... TK;
  float C[TM, TN] = 0;
  float* pxa[TM, TK] = a + rxa[:, newaxis];
  float* pb[TN, TK] = b
      + ryb[:, newaxis] + rkb*N;
  __constant__ int* pd[TK] = delta + rka;
  for(int k = K; k > 0; k = k - TK){
    int delta[TK] = *pd;
    float *pa[TM, TK] = pxa + delta[newaxis, :];
    float a[TM, TK] = *pa;
    float b[TN, TK] = *pb;
    C = dot(a, trans(b), C);
    pb = pb + TK*N;
    pd = pd + TK;
  }
  int rxc[TM] = get_global_range[TM](0);
  int ryc[TN] = get_global_range[TN](1);
  float* pc[TM, TN] = c + rxc[:, newaxis] + ryc*M;
  bool checkc0[TM] = rxc < M;
  bool checkc1[TN] = ryc < N;
  bool checkc[TM, TN] = checkc0[:, newaxis] && checkc1;
  @checkc *pc = C;
}
```

程序可以按下面的顺序读。

- 开头同样是三个 `tunable` 的块形状参数，`TK` 的候选值只有 8。
- `delta` 是放在常量内存里的偏移表。初始化循环对每个通道 c 计算 `delta[c] = c*H*W + shift_h[c]*W + shift_w[c]`，这是把通道 c 的数据平移 `(shift_h[c], shift_w[c])` 之后对应的地址偏移。这张表就是论文所说的"指针增量的查找表"。
- `shift_conv` 的前两个参数带 `restrict read_only`，对应论文 4.1.2 节提到的参数属性（只读、别名提示）。
- `pxa` 是指向 a 各行的指针块，`pb` 是 b 的指针块，`pd` 是指向偏移表 `delta` 的指针块。
- 循环沿 K 维每次前进 `TK`。每轮先从偏移表读出这一段的偏移量 `delta`，用 `pxa + delta[newaxis, :]` 得到平移之后的指针块 `pa`，再解引用 `pa`、`pb` 得到 `a`、`b`，执行 `C = dot(a, trans(b), C)` 累加，最后让 `pb`、`pd` 各前进 `TK`。
- 循环之后写回。行、列范围用 `get_global_range` 重新取一次，`checkc` 由两个一维谓词组合而成（`checkc0[:, newaxis] && checkc1`），`@checkc *pc = C;` 是谓词化的赋值。

清单 8 有几处写法与论文 3.1 节的语法清单不同：`get_global_range[TM](0)` 带了块形状作下标；`dot` 多了第三个参数，也就是累加器 `C`。另外，语法清单里 `trans` 写成两个参数，清单 1 和清单 8 里都只带一个。

## 结论与后续方向

论文提出了 Triton，一个开源的语言和编译器，用来表达分块的神经网络计算并把它们编译成高效的机器码。论文说明，只需在 LLVM-IR 上加入少量的数据流扩展和控制流扩展，就可以实现多种块级优化 pass，它们合在一起带来了与厂商库相当的性能。论文还提出了更高级的语言 Triton-C，用它可以为面向 CNN 的新型网络结构简洁地写出高效的 kernel。

后续的方向有三项：支持 tensor core；实现量化 kernel [26]；与更高层的 DSL 集成。论文的致谢部分说明这项工作得到了 NVIDIA Graduate Fellowship 的支持。

## 论文概念在第 01 章里的对应写法

论文和 [01-导论-kernel全流程](01-导论-kernel全流程.md) 描述的不是同一套实现：前者的前端是 Triton-C，后者的前端是 Python 函数。下表把两边对同一类概念的说法并列出来，便于对照，每一格的内容都取自各自的材料。

| 概念 | 论文中的写法 | 第 01 章中的写法 |
|---|---|---|
| 前端语言 | Triton-C，类 C 的语法，例如 `kernel void matmul_nt(...)` | Python 函数加 `@triton.jit`，运算写成 `tl.load`、`tl.program_id`、`tl.arange` |
| kernel 实例的标识 | `get_global_range(axis)` 返回与实例关联的全局范围 | `tl.program_id(0)`，TTIR 中是 `tt.get_program_id x`，PTX 中读寄存器 `%ctaid.x` |
| 块的形状 | `const tunable int TM = {16, 32, 64, 128}`，候选值由自动调优器实例化 | `BLOCK_SIZE: tl.constexpr` 是编译时常量，在 TTIR 中成为 `tensor<1024xi32>` 的静态形状 |
| 块的内存访问保护 | `@check_c *pc = C;`，IR 中是谓词化语句 | `tl.load(x_ptr + offsets, mask=mask)`，TTIR 中是 `tt.load %8, %6` |
| 标量变成块 | `reshape` 加 `broadcast` | `tt.splat %scalar -> tensor<...>` |
| IR 的载体 | Triton-IR 建立在 LLVM-IR 上，块类型写作 `i32<8, 8>` | TTIR、TTGIR 是 MLIR 的 dialect，块类型写作 `tensor<1024xi32>`，到 LLIR 阶段才转成 LLVM dialect |
| 块到硬件线程的分布 | 层次化分块，块、微块、纳米块分别对应核心、SIMD 单元、ALU 和 LD/ST 单元 | TTGIR 的 `#ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>` |
| 留给使用者的调优参数 | 自动调优器对分块参数穷举搜索 2 的幂 | `BLOCK_SIZE`、`num_warps`、`num_stages` 由使用者显式指定 |

## 小结

论文把块（静态形状的多维子数组）作为语言和编译器的核心抽象。Triton-C 用块变量写程序，块的形状是常量或者是 `tunable` 参数；kernel 是单线程的、由编译器自动并行化的程序，每个实例对应一组全局范围。

Triton-IR 在 LLVM-IR 的结构上增加了块类型、`reshape` 和 `broadcast` 两种重分块指令，以及用 `cmpp` 和 `psi` 表达的谓词化控制流。

Triton-JIT 的机器相关 pass 有四项：层次化分块（块、微块、纳米块对应核心、SIMD 单元、ALU），内存合并，共享内存分配（先算活跃区间，再用线性时间的分配算法），共享内存同步（用数据流方程检测 RAW 和 WAR 冲突并插入屏障）。自动调优器直接从 IR 程序中提取分块参数的搜索空间。

在 GTX1070 上，Triton 的矩阵乘法与 cuBLAS 10.0 相当，比其他 DSL 快 2 到 3 倍；它对 cuDNN `IMPLICIT_GEMM` 的重新实现在 ResNet 的任务上更快；融合的 shift-conv 几乎完全隐藏了 shift 的代价。

## 参考文献

下面的编号与论文正文中的引用编号一致。

- [1] Martín Abadi, Paul Barham, Jianmin Chen, Zhifeng Chen, Andy Davis, Jeffrey Dean, Matthieu Devin, Sanjay Ghemawat, Geoffrey Irving, Michael Isard, Manjunath Kudlur, Josh Levenberg, Rajat Monga, Sherry Moore, Derek G. Murray, Benoit Steiner, Paul Tucker, Vijay Vasudevan, Pete Warden, Martin Wicke, Yuan Yu, and Xiaoqiang Zheng. 2016. TensorFlow: A System for Large-scale Machine Learning. In *Proceedings of the 12th USENIX Conference on Operating Systems Design and Implementation (OSDI'16)*.
- [2] R. C. Agarwal, S. M. Balle, F. G. Gustavson, M. Joshi, and P. Palkar. 1995. A three-dimensional approach to parallel matrix multiplication. *IBM Journal of Research and Development* 39, 5 (Sep. 1995), 575–582.
- [3] Dario Amodei, et al. 2015. Deep Speech 2: End-to-End Speech Recognition in English and Mandarin. *CoRR* abs/1512.02595 (2015). arXiv:1512.02595
- [4] M. Auguin and F. Larbey. [n. d.]. Opsila: an advanced SIMD for numerical analysis and signal processing. ([n. d.]), 311–318.
- [5] Bin Bao and Chen Ding. 2013. Defensive Loop Tiling for Shared Cache. In *Proceedings of CGO '13*. 1–11.
- [6] Muthu Manikandan Baskaran, et al. 2010. Parameterized Tiling Revisited. In *Proceedings of CGO '10*. 200–209.
- [7] Matthias Braun, et al. 2013. Simple and Efficient Construction of Static Single Assignment Form. In *Proceedings of CC'13*. 102–122.
- [8] Lori Carter, Beth Simon, Brad Calder, Larry Carter, and Ferrante. [n. d.]. Predicated Static Single Assignment. In *Proceedings of the PACT 1999 Conference on Parallel Architectures and Compilation Techniques*.
- [9] Tianqi Chen, et al. 2015. MXNet: A Flexible and Efficient Machine Learning Library for Heterogeneous Distributed Systems. *CoRR* abs/1512.01274 (2015).
- [10] Tianqi Chen, et al. 2018. TVM: End-to-End Optimization Stack for Deep Learning. *CoRR* abs/1802.04799 (2018).
- [11] Tianqi Chen, et al. 2018. TVM: End-to-End Optimization Stack for Deep Learning. *CoRR* abs/1802.04799 (2018).
- [12] Jack W. Davidson and Sanjay Jinturkar. 1994. Memory Access Coalescing: A Technique for Eliminating Redundant Memory Accesses. In *Proceedings of PLDI '94*. 186–195.
- [13] Greg Diamos, et al. 2016. Persistent RNNs: Stashing Recurrent Weights On-Chip. In *Proceedings of ICML 2016*.
- [14] Venmugil Elango, et al. 2018. Diesel: DSL for Linear Algebra and Neural Net Computations on GPUs. In *Proceedings of MAPL 2018*. 42–51.
- [15] Jordan Gergov. 1999. Algorithms for Compile-time Memory Optimization. In *Proceedings of SODA '99*.
- [16] Google Inc. 2017. Tensorflow XLA. <https://www.tensorflow.org/performance/xla/>
- [17] Scott Gray and Alex Radford and Diederik P. Kingma. 2017. GPU kernels for block-sparse weights. *CoRR* abs/1711.09224 (2017).
- [18] M. Griebl, C. Lengauer, and S. Wetzel. 1998. Code generation in the polytope model. In *Proceedings of PACT 1998*. 106–111.
- [19] K. He, X. Zhang, S. Ren, and J. Sun. 2016. Deep Residual Learning for Image Recognition. In *CVPR 2016*. 770–778.
- [20] Andrew G. Howard, et al. 2017. MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications. *CoRR* abs/1704.04861 (2017). arXiv:1704.04861
- [21] Jianyu Huang and Robert A. van de Geijn. 2016. BLISlab: A Sandbox for Optimizing GEMM. FLAME Working Note #80, TR-16-13. The University of Texas at Austin.
- [22] Intel AI. 2018. PlaidML. <https://www.intel.ai/reintroducing-plaidml>
- [23] Andrew Kerr, Duane Merrill, Julien Demouth, and John Tran. [n. d.]. CUTLASS: Fast Linear Algebra in CUDA C++. ([n. d.]). <https://devblogs.nvidia.com/cutlass-linear-algebra-cuda/>
- [24] Alex Krizhevsky, Ilya Sutskever, and Geoffrey E. Hinton. 2012. ImageNet Classification with Deep Convolutional Neural Networks. In *Proceedings of NIPS'12*.

- [25] Andrew Lavin and Scott Gray. 2016. Fast Algorithms for Convolutional Neural Networks. *CVPR'16*.
- [26] Darryl D. Lin, Sachin S. Talathi, and V. Sreekanth Annapureddy. 2016. Fixed Point Quantization of Deep Convolutional Networks. In *Proceedings of ICML'16*. 2849–2858.
- [27] Matt Martineau, Patrick Atkinson, and Simon McIntosh-Smith. 2017. Benchmarking the NVIDIA V100 GPU and Tensor Cores. Springer.
- [28] Bradley McDanel, Surat Teerapittayanon, and H.T. Kung. 2017. Embedded Binarized Neural Networks. In *Proceedings of EWSN '17*. 168–173.
- [29] W. M. McKeeman. 1965. Peephole Optimization. *Commun. ACM* 8, 7 (July 1965), 443–444.
- [30] Sanyam Mehta, et al. 2016. TurboTiling: Leveraging Prefetching to Boost Performance of Tiled Codes. In *Proceedings of ICS '16*. Article 38, 12 pages.
- [31] Sharan Narang, Eric Undersander, and Gregory F. Diamos. 2017. Block-Sparse Recurrent Neural Networks. *CoRR* abs/1711.02782 (2017).
- [32] Rajib Nath, Stanimire Tomov, and Jack Dongarra. 2011. Accelerating GPU Kernels for Dense Linear Algebra. In *Proceedings of VECPAR'10*. 83–92.
- [33] John Nickolls, Ian Buck, Michael Garland, and Kevin Skadron. 2008. Scalable Parallel Programming with CUDA. *Queue* 6, 2 (March 2008), 40–53.
- [34] Cedric Nugteren. 2017. CLBlast: A Tuned OpenCL BLAS Library. *CoRR* abs/1705.05249 (2017). arXiv:1705.05249
- [35] Travis Oliphant. 2006–. NumPy: A guide to NumPy. USA: Trelgol Publishing.
- [36] PyTorch. 2016. <https://github.com/pytorch/pytorch>
- [37] Jonathan Ragan-Kelley, et al. 2013. Halide: A Language and Compiler for Optimizing Parallelism, Locality, and Recomposition in Image Processing Pipelines. In *Proceedings of PLDI '13*.
- [38] Nadav Rotem, et al. 2018. Glow: Graph Lowering Compiler Techniques for Neural Networks. *CoRR* abs/1805.00907 (2018).
- [39] Arthur Stoutchinin and Francois de Ferriere. 2001. Efficient Static Single Assignment Form for Predication. In *Proceedings of MICRO 34*. 172–181.
- [40] Philippe Tillet and David Cox. 2017. Input-aware Auto-tuning of Compute-bound HPC Kernels. In *Proceedings of SC '17*. ACM.
- [41] Didem Unat, et al. 2016. TiDA: High-Level Programming Abstractions for Data Locality Management.
- [42] Field G. Van Zee and Robert A. van de Geijn. 2015. BLIS: A Framework for Rapidly Instantiating BLAS Functionality. *ACM Trans. Math. Softw.* 41, 3 (June 2015).
- [43] Nicolas Vasilache, et al. 2018. Tensor Comprehensions: Framework-Agnostic High-Performance Machine Learning Abstractions. *CoRR* abs/1802.04730 (2018).
- [44] Ashish Vaswani, et al. 2017. Attention Is All You Need. *CoRR* abs/1706.03762 (2017). arXiv:1706.03762
- [45] R. Clint Whaley, Antoine Petitet, and Jack J. Dongarra. 2000. Automated Empirical Optimization of Software and the ATLAS Project. *PARALLEL COMPUTING* 27 (2000), 2001.
- [46] Samuel Williams, Andrew Waterman, and David Patterson. 2009. Roofline: An Insightful Visual Performance Model for Multicore Architectures. *Commun. ACM* 52, 4 (April 2009), 65–76.
- [47] Bichen Wu, et al. 2017. Shift: A Zero FLOP, Zero Parameter Alternative to Spatial Convolutions. *CoRR* abs/1711.08141 (2017).
- [48] Jiacheng Zhao, et al. 2018. Revisiting Loop Tiling for Datacenters: Live and Let Live. In *Proceedings of ICS '18*. 328–340.

