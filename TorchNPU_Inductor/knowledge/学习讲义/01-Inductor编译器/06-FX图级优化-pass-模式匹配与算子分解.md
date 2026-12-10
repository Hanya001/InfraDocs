# 06 FX 图级优化：pass、模式匹配与算子分解

Inductor 的编译管线可以简化为 `FX Graph → Decomposition → FX Passes → Lowering → IR → Scheduling → Codegen`。本章讲其中的分解（Decomposition）和 FX pass 两步。这一步的输入是 Dynamo 和 AOTAutograd 产出的 FX 图（FX Graph）：一个 GraphModule，节点是 `call_function`、`call_method`、`call_module`、`get_attr` 四类，另外带着 `example_inputs` 提供的形状和类型，以及 `shape_env` 里的符号变量环境。输出是一个优化过的 FX GraphModule，交给 `torch/_inductor/graph.py` 里的 `GraphLowering.run()` 做 lowering。在这一步里，编译器在不改变程序语义的前提下变换计算图：消除冗余、折叠常量、把低效的子图替换成高效的算子。

优化并不只发生在这一层。FX 图上做的是图级的模式替换和常量折叠；lowering 之后，IR 层做公共子表达式消除（Common Subexpression Elimination，CSE）和算子融合；kernel 代码生成时做指令级的 CSE。本章讨论 FX 图上的优化，以及 kernel 代码生成阶段的 CSE（`CSE` 类）。分解之后的 ATen 算子怎样 lower 成 Inductor IR 见 [07-Lowering](07-Lowering-从FX图到Inductor-IR.md)，调度阶段的融合见 [09-融合策略与调度](09-融合策略与调度.md)。

本章引用的行号来自骨架分析原文所依据的源码：`main` 分支，最近变更为 commit `d63aab0`（2026-04-07）。行号会随代码演进偏移，阅读时以实际源码为准。

## 6.1 为什么在 FX 图上做优化

FX 图级优化位于 lowering 之前，操作的是 FX 节点级的图结构。它要解决三类问题。

第一，很多低效模式只有在图级别才能识别。例如 conv 和 batchnorm 在推理时可以折叠成一个 conv；用户手写的 attention（若干个 matmul 加一个 softmax）可以替换成 `scaled_dot_product_attention`（SDPA）的高效 kernel。

第二，越早消除冗余，后面的 lowering 和调度需要处理的节点就越少。

第三，有些优化需要理解数学语义，例如 Flash Attention 融合，这只能在图级别完成。

之所以有这些问题，要从 Dynamo 生成 FX 图的方式说起。Dynamo 通过追踪（tracing）Python 字节码来记录程序：它忠实记下 Python 执行路径上的每一个函数调用，不做任何判断。于是产出的 FX 图里大量存在下面四类情况：

1. 冗余计算。Python 代码里多次出现的相同表达式被重复追踪成独立的节点。
2. 低效模式。用户手写的 attention 包含多个 matmul 和 softmax，而不是一个 SDPA 调用。
3. 无意义的操作链。例如 view → view → reshape、permute → permute，这些序列可以消除。
4. 规范化差异。同一个数学运算可能有多种 ATen 表示，例如 `log2` 和 `log` 乘以常数。

如果不做图级优化，这些低效模式会直接传到 lowering 和代码生成阶段，生成次优的 kernel 代码。FX 图级优化的作用，就是在图级别消除这些可以识别的低效模式，给后面的阶段一个更干净、更紧凑的输入。

## 6.2 经典优化在 Inductor 中的对应

*Engineering a Compiler* 第 8 章（Introduction to Optimization）讨论了四项经典优化，它们各自依赖一种分析：

| 优化技术 | 分析基础 | 效果 |
|---|---|---|
| 公共子表达式消除（CSE） | 可用表达式（Available Expressions） | 避免重复计算 |
| 死代码消除（Dead Code Elimination，DCE） | 活跃变量分析（Liveness Analysis） | 删除无用代码 |
| 常量传播（Constant Propagation） | 定值-引用链（Def-Use Chains） | 编译期求值 |
| 常量折叠（Constant Folding） | 类型加常量信息 | 简化运算 |

这四项优化遵循同一个模式：先用数据流分析收集程序的语义信息，再用这些信息证明某个变换是安全的（safe）、保持语义等价的（semantics-preserving），最后执行变换。

Inductor 在 FX 图上用三个机制来实现这些优化：

| 机制 | 对应的经典优化 | 实现 | 所处位置 |
|---|---|---|---|
| 模式匹配引擎（`PatternMatcherPass`） | 代数化简、特定模式替换 | 28 个 SDPA 模式、Conv-BN 融合、`pointless_view` 等 | 分布在 pre-grad、joint-graph、post-grad 三个阶段 |
| 算子分解表（Decomposition Table） | 把复杂表达式展开为基本运算 | `log2 → log * constant`、`silu → x / (1 + exp(-x))` 等 | 在 pass 之前和期间触发 |
| 图变换 | DCE、no-op 消除、in-place 转换 | `eliminate_dead_code()`、`remove_noop_ops()`、`reinplace_inplaceable_ops()` | 集中在 post-grad 阶段 |

把 *Engineering a Compiler* 各章的内容和 Inductor 的 FX 优化逐项对照，关系如下：

| *Engineering a Compiler* | Inductor FX 优化 |
|---|---|
| 第 8 章 CSE | 节点重定向加 DCE（post-grad） |
| 第 8 章 DCE | `eliminate_dead_code()`（post-grad） |
| 第 8 章 常量传播、常量折叠 | `ConstantFolder`、`UniformValueConstantFolder` |
| 第 8 章 代数化简 | `pointless_view`、`pointless_permute` |
| 第 9 章 循环融合 | Attention 融合、Conv-BN 融合、Group Batch 融合 |
| 第 10 章 指令选择 | 模式匹配引擎（`PatternMatcherPass`）加算子分解表 |

每一个 FX pass 都可以对应到经典编译器里的一项已知技术，差别只在 Inductor 操作的是张量计算图，而不是标量的控制流图。下面逐项看这些经典优化的定义，以及 Inductor 是怎样实现的。

### 公共子表达式消除

两个表达式 `e1` 和 `e2` 是公共子表达式，当且仅当下面两个条件同时成立：

1. `e1` 和 `e2` 在语法结构上相同，或者经过规范化之后相同；
2. 从 `e1` 的计算点到 `e2` 的计算点之间，`e1` 的任何一个输入操作数都没有被修改。

形式化地说，设表达式 `e` 的输入变量集为 `Vars(e)`。如果 `e1` 在程序点 `p1` 处计算，`e2` 在程序点 `p2` 处计算，并且对所有 `v ∈ Vars(e1)`，从 `p1` 到 `p2` 的每条路径上 `v` 都没有被重新定值（killed），那么 `e2` 可以被替换为 `e1` 的结果。

```text
优化前：                     优化后：
t1 = a + b                   t1 = a + b
t2 = a + b      -->          t2 = t1        (复用 t1)
t3 = t1 * t2                 t3 = t1 * t1   (t2 已被替换)
```

同一个例子可以从两个角度看。从数据流分析的角度看，在基本块 b1 的入口处 `x + y` 是可用表达式，所以 `b = x + y` 可以替换成 `b = a`。从图优化的角度看，`Node_2: add(x, y)` 与 `Node_1: add(x, y)` 是两个结构相同的节点，`Node_2` 是冗余的，把它的用户重定向到 `Node_1` 就完成了消除：

```text
           数据流分析视角                图优化视角

   b1: a = x + y                 Node_1: add(x, y) → a
       b = x + y                 Node_2: add(x, y) → b   ← 与 Node_1 相同
       c = a * b                 Node_3: mul(a, b) → c

   优化后：
   b1: a = x + y                 Node_1: add(x, y) → a
       c = a * a                 Node_3: mul(a, a) → c   ← 直接引用 a
```

经典教材把 CSE 分成两步。第一步是可用表达式分析：这是一种前向数据流分析，对每个程序点计算"在此处一定已经被计算过的表达式集合"。

```text
IN[b]  = ∩ OUT[p]    对所有前驱 p
OUT[b] = (IN[b] - KILL[b]) ∪ GEN[b]

其中：
  GEN[b]  = b 中新产生的表达式（如 b 计算了 x+y）
  KILL[b] = b 中被杀死的表达式（如 b 修改了 x，则含 x 的表达式不再可用）
```

第二步是替换：如果表达式 `e` 在点 `p` 可用，并且 `e` 的操作数没有被修改，就用之前保存的值替换这次计算。

在图 IR 上，CSE 变得特别简单。图 IR 里没有控制流，或者控制流已经被显式建模成节点，可用表达式分析退化成结构等价检查：如果两个节点有相同的操作符和相同的输入，它们计算的就是相同的值。

```text
优化前：
n1 = add(x, y)
n2 = mul(n1, z)
n3 = add(x, y)    ← 与 n1 结构等价
n4 = mul(n3, w)

优化后：
n1 = add(x, y)
n2 = mul(n1, z)
n3 = n1            ← 替换为对 n1 的引用
n4 = mul(n1, w)    ← n3 的用户重定向到 n1
（n3 成为死代码，可由 DCE 清除）
```

全局值编号（Global Value Numbering，GVN）是 CSE 的经典实现策略。它为每个表达式分配一个规范化的"编号"（即哈希值），编号相同的表达式保证计算出相同的结果。Inductor 在 kernel 里的 CSE 并不是 GVN，而是以 IR 表达式的字符串表示为哈希键的公共子表达式消除，用来检测重复计算。GVN 的理论可以帮助理解 CSE 的本质，Inductor 的实现则更简单直接。

CSE 在 Inductor 里有必要，原因有几方面。第一，Python 代码结构：用户函数在多处调用了相同的子表达式（例如多次 `x.relu()`），Dynamo 会把它们追踪成独立的节点。第二，分解的副作用：分解一个算子可能产生与其他地方重复的子表达式。第三，Autograd 的前向-反向重计算：联合图中前向和反向可能各自计算了相同的中间值。再如 softmax，`x - x.amax(dim)` 和 `x.exp()` 都需要 `x` 的 amax 值，如果这部分计算有冗余，CSE 可以把它消除。在 kernel 代码生成阶段还有另一种情况：多个循环迭代可能在不同的 index 下加载同一个地址，CSE 能把这些加载合并成一次。不做 CSE，这些重复计算会在代码生成阶段变成重复的 kernel 调用，浪费计算资源和内存带宽。

Inductor 的 CSE 分布在几个层面上。

在 FX 图层面，FX 框架本身没有显式的 CSE pass。去重的效果来自模式匹配：模式匹配引擎替换节点时，旧节点的用户被迁移到新节点上，起到子图级去重的作用；随后 `post_grad_passes` 里的 `gm.graph.eliminate_dead_code()` 清除被重定向之后不再使用的节点。lowering 之后，Inductor 的 IR 层面有显式的 CSE pass 处理 buffer 级别的重复计算；按骨架分析原文的说法，它位于 `ir.IRGenerator`，按 buffer 的名字去重，是调度器（Scheduler）的重要优化之一。

在 kernel 代码生成时，`CSE` 类（`torch/_inductor/codegen/common.py`）以表达式字符串为哈希键做指令级的去重。`CSE.generate()` 方法首先调用 `self.try_get(cache_key)` 查找是否已经存在相同的表达式：命中就直接复用已有的变量，否则生成新的变量。这部分见 6.12 节。

### 死代码消除

一条指令 `i` 是死代码，当且仅当 `i` 的结果在程序的任何执行路径上都不被使用，或者只被其他死代码使用。形式化地，定义 `Def(i)` 为指令 `i` 定值的变量集合，`Use(v)` 为使用变量 `v` 的指令集合；变量 `v` 是死变量，当且仅当 `Use(v) ⊆ DeadInstructions`。

DCE 的前提是确定哪些变量是活跃的。活跃变量分析是一种逆向数据流分析（backward data-flow analysis），转移函数是 `OUT[n] = (IN[n] - DEF[n]) ∪ USE[n]`，交汇算子取并集。经典实现用 Worklist Algorithm：先把所有程序点的格值初始化为 TOP/BOTTOM，然后反复应用转移函数直到不动点。格的单调性保证算法必然收敛。

迭代数据流分析之所以能收敛到最大不动点（MFP），靠的是转移函数的单调性和格高度的有界性。格高度决定了最坏情况下的迭代次数：对于用位向量实现的活跃变量分析，格高度为 2，总迭代次数最多是 `|V| * |N|` 次。

在 Inductor 的编译过程中，lowering 的分解、pattern 替换等操作经常产生中间节点。例如 `remove_noop_ops` 把 no-op 操作替换掉之后，可能留下没人使用的计算。`torch.fx.Graph.eliminate_dead_code()` 是 FX 框架提供的 DCE 实现，它从输出节点反向追踪可达节点，删除不可达的节点。Inductor 在两个地方调用它：`torch/_inductor/fx_passes/post_grad.py` 第 131 行，`config.dce` 为 True 时调用；`torch/_inductor/constant_folding.py` 第 344 行的 `constant_fold` 函数里，常量折叠之后紧接着调用 `gm.graph.eliminate_dead_code()`，清理折叠之后不再需要的节点。

### 常量传播与常量折叠

常量传播的经典理论建立在半格（Semilattice）上。值域为 `TOP`（未知）> `Constant(val)`（已知常量）> `BOTTOM`（非常量），三者构成偏序关系。转移函数按拓扑序传播格值：如果输入全是 `Constant`，就在编译时算出结果；只要有一个输入是 `BOTTOM`，输出也是 `BOTTOM`。格的高度是 3，这保证迭代数据流分析在有限步内收敛。在 φ 节点处取两个前驱的 meet（最大下界）：两个值是相同的常量就取这个常量，不同就降到 `BOTTOM`。

Inductor 的常量折叠没有用迭代数据流分析，而是用 `torch.fx.Interpreter` 的单遍执行模式：按拓扑序逐节点求值。上面的格论是理解常量传播原理的背景。

深度学习模型里有大量参数在推理时是固定的常量，例如 BatchNorm 的 running mean/var 和量化参数。常量折叠在编译时预先算出这些值，运行时就不必重复计算。实现它的是 `ConstantFolder` 类，见 6.11 节。

### 代数化简

代数化简不需要数据流分析，它依赖代数恒等式，把复杂表达式替换成更简单的形式：

```text
x + 0 → x      x * 1 → x      x * 0 → 0
x - x → 0      x / x → 1      pow(x, 0) → 1
```

这些规则可以看作模式匹配的最简形式：编译器在 AST 或图上扫描，遇到匹配的模式就直接替换。Inductor 在 FX 图上实际应用的代数化简规则有下面 17 条，表中注明了每条规则对应的源码位置：

| # | 规则 | 恒等式依据 | Inductor 源码位置 |
|---|------|-----------|------------------|
| 1 | `x + 0 = x` | 加法单位元 | `joint_graph.py` 的 `remove_no_ops` |
| 2 | `x - 0 = x` | `a - 0 = a` | 同上 |
| 3 | `x * 1 = x` | 乘法单位元 | 同上 |
| 4 | `x / 1 = x` | `a / 1 = a` | 同上 |
| 5 | `x * 0 = 0` | 零化律 | `joint_graph.py` 的 `_add_peephole_patterns` |
| 6 | `view(x, shape) = x`（当 shape 不变） | 恒等映射 | `joint_graph.py` 的 `pointless_view` |
| 7 | `view(view(x, s1), s2) = x`（当 s2 等于原始 shape） | 复合 view 抵消 | `joint_graph.py` 的 `pointless_view_pair` |
| 8 | `permute(permute(x, p1), p2) = x`（当 `p1[p2[i]]=i`） | 置换群逆元 | `joint_graph.py` 的 `pointless_permute_pair` |
| 9 | `convert(convert(x, d1), d2) = convert(x, d2)` | 类型转换链化简 | `joint_graph.py` 的 `pointless_convert` |
| 10 | `slice(x, dim, 0, end>=size) = x` | 完整切片即恒等 | `post_grad.py` 的 `slice_noop` |
| 11 | `clone(x) = x` | 无意义拷贝 | `post_grad.py` 的 `true_noop` |
| 12 | `alias(x) = x` | 别名即恒等 | `post_grad.py` 的 `true_noop` |
| 13 | `repeat(x, [1,1,...]) = x` | 重复因子全为 1 | `post_grad.py` 的 `repeat_noop` |
| 14 | `pad(x, [0,0,...]) = x` | 零填充即恒等 | `post_grad.py` 的 `constant_pad_nd_noop` |
| 15 | `cat([x], dim) = x` | 单元素拼接即恒等 | `post_grad.py` 的 `cat_noop` |
| 16 | `pow(x, 1) = x` | 幂的单位元 | `post_grad.py` 的 `pow_noop` |
| 17 | `split_with_sizes(cat(x, ...), ...) = x` | split-cat 抵消 | `post_grad.py` 的 `splitwithsizes_cat_replace` |

其中 `remove_no_ops` 定义在 `torch/_inductor/fx_passes/joint_graph.py` 第 69 行，`noop_registry` 定义在 `post_grad.py` 第 1048 行。每条规则的正确性依据是算术公理（单位元、逆元、零化律）或者集合论恒等式。这些规则的共同点是：在特定条件下，一个或多个操作可以被安全地替换为它的输入，从而减少计算量和图的复杂度。

### 融合的判据与 Inductor 的两个融合层级

*Engineering a Compiler* 第 9 章（Loop Optimizations）讨论了循环融合的判据。循环融合把多个相邻的循环合并成一个，消除中间数组的读写。它的收益有三点：

1. 减少内存带宽消耗。中间结果不需要写回内存再读入，而是留在寄存器或缓存里直接传给下一个操作。
2. 减少内存分配。中间数组不需要真正分配存储空间。
3. 增加指令级并行（ILP）。融合后的循环体里有更多可以调度的操作。

能不能融合是有判据的，并非只要相邻就能融合：

```text
循环 A: for i in range(N): a[i] = f(x[i])
循环 B: for i in range(N): y[i] = g(a[i])

可以融合 ⟺
  ├── 数据依赖满足：B 的每次迭代只依赖 A 的对应迭代（无跨迭代依赖）
  ├── 不引入额外计算：融合后不增加总运算量
  └── 寄存器压力可控：融合后循环体不会因寄存器溢出而变慢
```

在 ML 编译器里，上面的"循环"对应逐元素操作的隐式循环。对逐元素操作来说，融合判据天然成立：每个输出元素只依赖对应的输入元素，不存在跨迭代依赖。

```text
未融合（两次内存读写）：
temp[i] = relu(x[i])          ← 写 temp，读 x
y[i]    = sigmoid(temp[i])    ← 写 y，读 temp

融合后（一次内存读写）：
y[i] = sigmoid(relu(x[i]))    ← 写 y，读 x（temp 消失）
```

ML 工作负载通常受内存带宽限制（memory-bound），而不是受计算限制（compute-bound）。一个逐元素 ReLU 的执行时间主要花在从显存读数据上，而不是算 `max(0, x)` 上。两个相邻的逐元素操作（如 ReLU 和 Sigmoid）如果分别执行，数据要走一遍写、读、写、读，带宽消耗翻倍；融合成一个 kernel 之后，数据只需要读、计算、计算、写，中间结果留在寄存器里。

```text
内存带宽瓶颈示意：

  ┌────────────────────┐                  ┌────────────────────┐
  │ GPU 计算单元 (SM)  │ ←── 带宽瓶颈 ──→ │ GPU 显存 (HBM)     │
  │ 计算力充裕         │     ~2 TB/s      │ 数据量大           │
  │ (TFLOPS)           │                  │ (GBs)              │
  └────────────────────┘                  └────────────────────┘

  对于逐元素操作：
  FLOPs/Byte ≈ 1（每字节只做 ~1 次运算）
  → SM 大部分时间在等待数据 → 内存受限
  → 融合减少访存次数 → 直接提升性能
```

对逐元素操作，每读入一个字节大约只做一次运算（FLOPs/Byte ≈ 1），而计算单元和显存之间的带宽在 2 TB/s 量级，所以计算单元大部分时间在等待数据。融合减少了访存次数，也就直接提升了性能。Inductor 把算子融合作为核心优化，原因就在这里。

Inductor 的融合发生在两个层级。

图级融合在 FX pass 阶段进行，靠模式匹配识别特定的融合机会，把一段子图替换成语义等价但更高效的单个算子。调度级融合在 lowering 之后进行，调度器把连续的逐元素操作自动融合成一个 kernel，依据的就是上面循环融合的思想（见 [09-融合策略与调度](09-融合策略与调度.md)）。本章只讨论图级融合。

FX pass 阶段的融合分两类。一类是语义级融合，需要理解计算的数学语义：

| 融合 | 变换 | 收益 |
|---|---|---|
| Attention 融合 | matmul + scale + softmax + matmul → SDPA | 可以使用 Flash Attention 等针对硬件特化的 kernel |
| Conv-BN 融合 | conv + batch_norm → conv（权重预先折叠） | 消除 BN 的均值、方差计算和额外的内存访问 |
| Group Normalization 融合 | 多个小操作 → 标准化算子 | 减少 kernel launch 开销 |

另一类是结构级融合，只需要分析图结构：

| 融合 | 变换 |
|---|---|
| Cat/Permute 融合 | 合并相邻的 cat、permute 操作 |
| Split/Cat 消除 | split 之后立即 cat，等价于恒等变换 |
| Group Batch 融合 | 把独立的操作批量化执行 |

Attention 融合是语义级融合里最有代表性的例子：只有理解 Q·K^T、softmax、乘 V 这串计算的数学语义是 attention，才能把它替换为 SDPA 算子，进而在运行时调用 Flash Attention 这类 IO 感知的高效实现。Attention 融合和 Conv-BN 融合的实现分别在 6.8 节和 6.9 节。

## 6.3 三个阶段的 pass 体系

FX 优化分布在三个阶段，每个阶段操作的 IR 形态不同：

| 阶段 | 入口函数 | IR 形态 | 特点 |
|---|---|---|---|
| pre-grad | `torch/_inductor/fx_passes/pre_grad.py` 的 `pre_grad_passes()` | 原始 Torch IR，未功能化 | IR 中存在别名、原地修改和非规范化的参数。写 pass 最难，但能捕获最多的优化机会 |
| joint graph | `torch/_inductor/fx_passes/joint_graph.py` 的 `joint_graph_passes()` | 前向加反向的联合图，已功能化 | IR 已规范化、已功能化，可以在前向和反向之间找到优化机会 |
| post-grad | `torch/_inductor/fx_passes/post_grad.py` 的 `post_grad_passes()` | 拆分后的独立前向图和反向图 | IR 已规范化、已功能化、已拆分，写 pass 最安全 |

`pre_grad.py` 第 296-301 行的源码注释说明了 pre-grad 阶段的难度：

```python
# WARNING:
# The IR before grad is not functional or normalized, so it is harder
# to write passes on this IR.  Passes must be safe with respect to
# aliasing and mutation and need to handle all possible arg schemas.
#
# Consider adding a new pass to post_grad.py or joint_graph.py which
# are after functionalization and normalization.
```

在不同阶段做不同的优化，有三个原因。

1. 信息的可用性不同。pre-grad 阶段能看到 nn.Module 的语义（例如 Conv 加 BN），post-grad 阶段只能看到 ATen 算子。不同的信息要在不同的阶段利用。
2. IR 的规范化程度不同。pre-grad 的 IR 是非规范化的，带有别名和原地修改；post-grad 的 IR 经过功能化（functionalization）之后是纯函数式的。不同的规范程度适合不同类型的优化。
3. 编译速度。在早期阶段过滤掉无效操作，可以减少后续阶段的工作量。

### 三个阶段在编译管线中的位置

下面是原文给出的调用栈示意（`compile_fx.py` 即 `torch/_inductor/compile_fx.py`）：

```text
compile_fx.py:787  compile_fx_inner(gm, example_inputs, ...)
    │
    ├── compile_fx.py:1234  _InProcessFxCompile.codegen_and_compile()
    │       │
    │       │  ┌───────── FX 优化三阶段 ─────────┐
    │       │  │                                 │
    │       ├── [阶段 1] fx_passes/pre_grad.py:286  pre_grad_passes(gm)
    │       │       ├── lazy_init()  ← 懒加载模式注册
    │       │       ├── fuse_fx(gm)  ← 基础融合（permute fusion, sink_cat 等）
    │       │       ├── normalization_pass.apply()
    │       │       ├── group_batch_fusion_passes()
    │       │       ├── config.pre_grad_fusion_options 中逐个应用
    │       │       ├── efficient_conv_bn_eval_pass.apply()
    │       │       └── stable_topological_sort(gm.graph)
    │       │
    │       ├── [阶段 2] fx_passes/joint_graph.py:619  joint_graph_passes(graph)
    │       │       ├── lazy_init(input_device)
    │       │       ├── canonicalize_aten_ir_passes()
    │       │       ├── early_patterns.apply()
    │       │       ├── pass_patterns[0].apply()  ← SDPA/Pad-MM/Misc 模式
    │       │       ├── pass_patterns[1].apply()
    │       │       └── stable_topological_sort()
    │       │
    │       ├── AOTAutograd 分离前向/反向图
    │       │
    │       ├── [阶段 3] fx_passes/post_grad.py:114  post_grad_passes(gm)
    │       │       ├── remove_noop_ops()
    │       │       ├── group_batch_fusion_passes(pre_grad=False)
    │       │       ├── pass_patterns[0..2].apply()  ← 三轮模式匹配
    │       │       └── reinplace_inplaceable_ops()
    │       │
    │       │  └─────────────────────────────────┘
    │       │
    │       ├── graph.py:356  GraphLowering(gm)  ← FX 优化完成后进入 Lowering
    │       └── ...
    │
    └── ...
```

三个阶段的输入、输出和各自的主要内容如下：

```mermaid
sequenceDiagram
    participant D as Dynamo
    participant PG as pre-grad passes
    participant JG as joint-graph passes
    participant AOT as AOTAutograd
    participant PS as post-grad passes
    participant L as Lowering
    participant K as Kernel CSE

    D->>PG: FX 图（pre-dispatch ATen）
    Note over PG: fuse_fx、normalization_pass、remove_noop_pass<br/>fuse_conv_bn、linear_permute_fusion<br/>group_batch_fusion、pattern_matcher passes
    PG->>JG: 功能化后的图
    Note over JG: canonicalize_aten_ir、remove_noop_ops<br/>constant_fold_uniform_value<br/>early_patterns、pass_patterns（attention、softmax）<br/>replace_random
    JG->>AOT: 优化后的联合图
    Note over AOT: min-cut 分离
    AOT->>PS: 独立的前向图和反向图
    Note over PS: DCE、reorder_for_locality<br/>group_batch_fusion、remove_noop_ops、remove_assert_ops<br/>pass_patterns[0..2]<br/>reinplace_inplaceable_ops
    PS->>L: 优化后的 FX 图
    L->>K: Inductor IR
    Note over K: CSE.generate()，按表达式缓存
```

post-grad 阶段对前向图和反向图各执行一次：前向图是第一次，反向图是第二次，两次执行相同的步骤。FX 优化全部完成后，图交给 `GraphLowering`，进入 lowering 阶段。

### pre-grad 阶段的内容

pre-grad 的入口是 `pre_grad_passes(gm, example_inputs)`（`pre_grad.py` 第 286 行）。它在 autograd 分离之前运行，处理 nn.Module 级别的融合，例如 Conv-BN 融合和 linear-permute 融合。按执行顺序，它做下面这些事。

1. `lazy_init()`（`pre_grad.py` 第 172 行）延迟执行模式的注册。它 import `efficient_conv_bn_eval`、`split_cat` 等模块，这些 import 触发模块级别的 `@register_graph_pattern` 装饰器执行。
2. `fuse_fx(gm, example_inputs)` 做基础融合，包括 `sink_cat_after_pointwise` 和 `permute_fusion`。这一步调整图结构，消除可以合并的 permute 和 cat，减少后续阶段要处理的节点数。
3. `numpy_compat_normalization(gm.graph)` 把 numpy 风格的操作规范化成 torch 的等价形式，消除 numpy 兼容层。
4. `normalization_pass.apply(gm.graph)` 用模式匹配做规范化，例如把 layernorm 换成 `native_layer_norm`。
5. `group_batch_fusion_passes(graph, pre_grad=True)` 把多个小算子合并成批量执行，提高 GPU 利用率。
6. 逐个应用 `config.pre_grad_fusion_options` 里的 pass。执行哪些优化由配置决定，可以禁用特定的 pass。
7. `efficient_conv_bn_eval_pass.apply()` 把 conv 和 batchnorm 折叠成单个 conv，消除 BN 的计算，减少推理延迟（见 6.9 节）。
8. `stable_topological_sort(gm.graph)` 重新整理节点的顺序（见 6.6 节）。

pre-grad 用到的各个 `PatternMatcherPass` 实例（`efficient_conv_bn_eval` 等）在 `pre_grad.py` 第 46-78 行创建。

### joint-graph 阶段的内容

joint-graph 的入口是 `joint_graph_passes(graph, input_device)`（`joint_graph.py` 第 619 行）。它在前向加反向的联合图上运行，做常量折叠、no-op 消除、view 化简等优化。

1. `lazy_init(input_device)`（`joint_graph.py` 第 58 行）的注册方式与 pre-grad 略有不同：

   ```python
   @init_once_fakemode
   def lazy_init(input_device=None):
       from .fuse_attention import _sfdp_init
       from .pad_mm import _pad_mm_init
       _sfdp_init(input_device)   # 注册 28+ 个 SDPA 模式
       _pad_mm_init(input_device) # 注册 matmul padding 模式
   ```

   这里不是靠 import 触发装饰器，而是显式调用两个初始化函数：`_sfdp_init` 注册 28 个 SDPA 模式，`_pad_mm_init` 注册矩阵乘 padding 的模式。
2. `canonicalize_aten_ir_passes(graph)` 规范化 ATen IR 的表示，确保算子使用统一的 ATen 操作。
3. `remove_noop_ops(graph)` 删除 no-op 节点，规则就是 6.2 节代数化简表里标为 `joint_graph.py` 的那几条。
4. `early_patterns.apply(graph.graph)` 应用早期模式，例如 `pointless_view`、`pointless_permute_pair`，消除冗余的 view 和 permute 操作。早期模式和 `pass_patterns` 的实例在 `joint_graph.py` 第 47-55 行创建。
5. `pass_patterns[0].apply()` 和 `pass_patterns[1].apply()` 依次执行，它们承载的是 SDPA、Pad-MM、Misc 这几组模式。SDPA 模式匹配把手写的 attention 替换成 `scaled_dot_product_attention`，节点数大幅减少，并且可以用上 Flash Attention 等高效 kernel（见 6.8 节）；pad_mm 做矩阵乘的 padding；misc_patterns 是一些杂项优化。
6. 这个阶段还有 `constant_fold_uniform_value`（折叠 `full(shape, val)` 这类均匀值构造，见 6.11 节）和 `replace_random`。这两个步骤出现在上面的时序图里，调用栈里没有列出，相对顺序也没有给出。
7. `stable_topological_sort()`。

经过这个阶段，联合图里还发生了这样一些变化：`bmm` 在 batch 等于 1 时换成 `mm`；pad_mm 优化之后的 matmul 出现在图里；如果启用了自动分块（auto_chunker），图里会增加分块后的计算。此时图里的 SDPA 节点在运行时可以调用 Flash Attention 或者 Memory Efficient Attention，ATen IR 也已经规范化。

### AOTAutograd 分离

联合图由 AOTAutograd 分离成独立的前向图和反向图。min-cut 算法决定哪些中间值保留下来传给反向图、哪些在反向图里重新计算。分离之后，两张图各自独立优化。

### post-grad 阶段的内容

post-grad 的入口是 `post_grad_passes(gm, is_inference)`（`post_grad.py` 第 114-200 行）：

```python
def post_grad_passes(gm, is_inference):
    """
    Passes that run on after grad. Called once on forwards, once on backwards.
    IR has been normalized and functionalized.
    """
    # 步骤 1: 消除死代码
    if config.dce:
        gm.graph.eliminate_dead_code()

    # 步骤 2: 推理模式下的局部性重排序
    if is_inference and config.reorder_for_locality:
        reorder_for_locality(gm)

    # 步骤 3: 用户自定义 pre-pass
    if post_grad_custom_pre_pass := config.post_grad_custom_pre_pass:
        post_grad_custom_pre_pass(gm)

    # 步骤 4: MKL-DNN 相关优化
    if torch._C._has_mkldnn:
        ...

    # 步骤 5: 模式匹配核心
    if config.pattern_matcher:
        lazy_init()
        group_batch_fusion_passes(pre_grad=False)
        remove_noop_ops(gm)
        remove_assert_ops(gm)

        # 三轮模式匹配——为什么三轮？
        # 因为第一轮的替换可能暴露出新的匹配机会
        for i, patterns in enumerate(pass_patterns):
            patterns.apply(gm)

        # 特定后梯度模式
        for pass_name in config.post_grad_fusion_options:
            pattern_matcher_pass = POST_GRAD_PATTERNS[pass_name]
            pattern_matcher_pass.apply(gm)

    # 步骤 6: in-place 转换
    reinplace_inplaceable_ops(gm)
```

函数的文档字符串说明了它运行的时机：前向图调用一次，反向图调用一次，此时 IR 已经规范化和功能化。各步骤的含义如下。

1. `config.dce` 打开时调用 `gm.graph.eliminate_dead_code()` 删除死代码，即 6.2 节讲的 DCE。
2. 推理模式下（`is_inference` 为真）并且 `config.reorder_for_locality` 打开时，调用 `reorder_for_locality(gm)` 做局部性重排序。
3. 如果配置了 `config.post_grad_custom_pre_pass`，先执行用户自定义的 pre-pass。
4. `torch._C._has_mkldnn` 为真时执行 MKL-DNN 相关的优化。
5. `config.pattern_matcher` 打开时进入模式匹配：先 `lazy_init()`，然后执行 `group_batch_fusion_passes(pre_grad=False)`、`remove_noop_ops(gm)`、`remove_assert_ops(gm)`，再把 `pass_patterns` 里的 `PatternMatcherPass` 逐个 `apply(gm)`。之后对 `config.post_grad_fusion_options` 里的每个 pass 名字，从 `POST_GRAD_PATTERNS` 取出对应的 `PatternMatcherPass` 并应用；需要额外的模式处理时，就通过这个配置注册更多的 pass。
6. 最后调用 `reinplace_inplaceable_ops(gm)`，把可以原地执行的 out-of-place 操作转换成 in-place 操作，减少内存分配。

这个阶段之后，图里的死代码节点、no-op 操作节点、冗余的 split/cat 模式被删除，in-place 操作和通信融合（DDP 的 allreduce、FSDP 的 all_gather 和 reduce_scatter）被加进来。节点的列表得到精简，目的是让 kernel launch 的数量尽量少；转换成 in-place 的操作带有相应的标记。

post-grad 阶段有三轮模式匹配。`pass_patterns`（`post_grad.py` 第 83-87 行）是一个含三个 `PatternMatcherPass` 的列表，函数依次对每个元素调用 `apply(gm)`。三轮并不是同一个 pass 反复执行直到收敛，而是三组不同的模式依次应用：不同类别的模式（例如 attention 融合模式、matmul 融合模式）注册到 `pass_patterns` 的不同位置上。关于这个列表怎样构造，有两种写法：骨架分析正文说列表由三个独立构造的 `PatternMatcherPass()` 组成；另一种写法是 `[PatternMatcherPass()] * 3`，这时三个元素是同一个对象。两种写法的差别在于三个 pass 实例是否互相独立，原文没有说明依据，需要时请对照 `torch/_inductor/fx_passes/post_grad.py` 确认。

### pass 执行顺序要维持的不变量

post-grad 之前的所有 pass 都要维持函数式 IR 这个不变量。`reinplace_inplaceable_ops` 必须最后执行，因为它引入了原地修改，之后图不再是纯函数式的。`stable_topological_sort` 在每个阶段结束时调用一次，保证节点按正确的拓扑序排列。

## 6.4 多层级优化的取舍与配置

Inductor 的图优化是一套多层级、可组合的、基于模式的变换系统：在编译管线的不同阶段，以不同的粒度对计算图做保持语义的化简和替换。优化在三个层级上实施，每个层级对应一种抽象层次：

```text
┌────────────────────────────────────────────────────────────┐
│ Level 1: FX 图优化（pre-grad / joint-graph / post-grad）   │
│   - Pattern Matcher：子图匹配替换                          │
│   - 常量折叠：编译时求出常量的值                           │
│   - no-op 消除：代数化简                                   │
│   - 融合：Conv-BN 融合、linear-permute 融合                │
├────────────────────────────────────────────────────────────┤
│ Level 2: IR 优化（lowering 之后）                          │
│   - Lowering Pattern：ATen → IR 的优化替换                 │
│   - 调度：算子融合、内存布局优化                           │
├────────────────────────────────────────────────────────────┤
│ Level 3: kernel CSE（代码生成时）                          │
│   - 表达式级 CSE：消除 kernel 内的冗余计算                 │
│   - Store Cache：避免重复 store                            │
└────────────────────────────────────────────────────────────┘
```

Level 1 是 FX 图优化，也是主要的优化层。通过 `PatternMatcherPass` 注册的模式在 FX 图上做子图的匹配和替换，这些 pass 分布在 6.3 节讲的三个阶段里：pre-grad 在 autograd 分离之前运行，处理 nn.Module 级别的融合，例如 Conv-BN 融合和 linear-permute 融合；joint-graph 在前向加反向的联合图上运行，做常量折叠、no-op 消除和 view 化简；post-grad 在前向图和反向图分离之后运行，做更多的 ATen 级优化。

Level 2 是 IR 优化，在 lowering 之后进行。通过 `register_lowering_pattern` 注册的模式把 ATen 子图替换成优化的 IR 序列，例如把 `mm_plus_mm` 替换成融合的 kernel。

Level 3 是 kernel CSE，在代码生成时进行。`CSE` 类用字符串哈希消除 kernel 内的重复表达式。

把优化分散到多个层级而不是集中在一个层级，原因就是 6.3 节开头说的三点：不同阶段能拿到的信息不同，IR 的规范化程度不同，在早期过滤掉无效操作可以减少后面阶段的工作量。

### 与 LLVM Pass Manager 的对比

| 方面 | LLVM Pass Manager | Inductor Pattern Matcher |
|---|---|---|
| 分析结果的传递 | AnalysisManager 缓存和复用 | 通过 `node.meta` 字典传递 |
| 迭代控制 | 可以配置迭代次数 | 每个模式最多匹配一次（单 pass） |

LLVM 声明 pass 之间的依赖，按拓扑排序执行；Inductor 按阶段（pre-grad → joint → post-grad）以固定的顺序执行。这个差别反映了传统编译器和 ML 编译器在优化管线设计上的不同取向：前者追求全局最优的 pass 编排，后者追求编译速度和确定性。

### eager-first 对优化的影响

PyTorch 的核心设计是 eager-first：用户代码直接执行，不需要编译。这对优化有三点影响。

1. 优化必须是可选的。所有优化 pass 都可以用 `config` 开关关闭，例如 `config.pattern_matcher`、`config.dce`、`config.joint_graph_constant_folding`。
2. 优化不能改变数值结果。这对 ML 应用尤其重要，因为浮点精度的差异可能导致训练不收敛。Inductor 通过 `fx_passes_numeric_check` 配置项在优化前后做数值验证。
3. fallback 路径必须存在。任何优化都要有不优化的 fallback 路径。当模式匹配失败或者配置关闭时，程序仍然能正确执行。

### 用 Python 定义模式的利弊

好处有三点。模式用纯 Python 函数定义（一个 search 函数加一个 replace 函数），开发者不需要学习新的 DSL。`extra_check` 函数可以执行任意的 Python 逻辑，很灵活。调试方便，可以打印、设断点、trace。

代价也有三点。追踪模式（`make_fx`）有编译时的开销，每次 `register_replacement` 都要追踪 search 函数和 replace 函数。Python 的动态特性使某些静态分析做不了。运行时的类型检查增加了编译时间。

### 动态 shape 的影响

1. 常量折叠受限。如果 shape 依赖运行时的值，编译时就无法确定 tensor 的大小。`UniformValueConstantFolder` 通过 `_support_dynamic_shape()` 支持动态 shape，在 symint 未知时用 `deferred_value` 延迟求值。
2. 模式匹配需要符号推理。`statically_known_true()` 函数在符号表达式上做约束求解，判断一个条件在编译时是否已知为真，例如判断两个 symint 是否相等。
3. 某些优化必须保守。`_needs_spmd_graph_preservation()` 的检查确保分布式训练时保留 no-op 操作，以维持 SPMD 的不变性。

symint 和符号形状本身的机制见 [03-前端与周边系统](03-前端与周边系统-Dynamo-guard与符号形状.md)。

### 可组合性

Inductor 的优化系统通过下面三个机制做到可组合。

1. 配置驱动。`config.pre_grad_fusion_options`、`config.post_grad_fusion_options` 两个字典控制每个 pass 的启用、禁用和迭代次数。
2. 自定义 pass 注入。`config.pre_grad_custom_pass`、`config.post_grad_custom_pre_pass`、`config.joint_custom_pre_pass` 等配置项允许用户在管线中注入自定义的 pass。
3. 模式的注册独立于执行。模式通过 `@register_graph_pattern` 装饰器声明式地注册，与 pass 的执行顺序没有耦合。

## 6.5 模式匹配引擎的数据结构

模式（pattern）的匹配和替换是 FX 图优化的主要手段。开发者用模式描述两件事：匹配什么（search pattern）和替换成什么（replace pattern），匹配的逻辑由框架负责。本节先看引擎里有哪些类，6.6 节再看一次匹配是怎样完成的。

所有模式都是 `PatternExpr`（`torch/_inductor/pattern_matcher.py` 第 473 行）的子类。类的层次和每个类的作用如下（括号里是 `pattern_matcher.py` 中的行号）：

```text
PatternExpr (:473)                         抽象基类，所有模式类型的父类
    _match(node, ctx)                      返回 Match 或 FailedMatch，抽象方法
    match(node)                            返回 Match 或 FailedMatch，入口方法
    has_multiple_users()                   返回 bool
    find_anchor_nodes(ctx, searched)       返回 list[Node]
    pattern_eq(other)                      返回 bool
    │
    ├── Arg (:508)                         匹配任意参数，并把它捕获到 args 里
    ├── Ignored (:518)                     匹配，但不传递
    ├── KeywordArg (:533)                  按名称匹配命名参数
    ├── _TargetExpr (:579)                 按 node.target 过滤
    │   └── _TargetArgsExpr (:664)         同时匹配 target 和 args
    │       ├── CallFunction (:842)        匹配 call_function 节点
    │       ├── CallMethod (:850)          匹配 call_method 节点
    │       ├── CallModule (:858)          匹配 call_module 节点
    │       └── _TargetExprVarArgs (:866)  匹配变长参数
    ├── ListOf (:898)                      匹配重复出现的子模式（如 unbind 之后）
    ├── MultiOutputPattern (:945)          匹配多输出的模式（如 attention 的训练版本）
    └── RepeatedExpr (:1018)               匹配重复出现的子模式（如 split 之后）
```

先看 `Arg`、`KeywordArg`、`Ignored` 和 `CallFunction` 这四个类。

`Arg` 是通配符，匹配任意节点，并把匹配到的值捕获到 `args` 中，用来表达"这里可以是任何节点"。

`KeywordArg` 是带名字的通配符。它匹配任意节点，但以指定的名字存到 `kwargs` 中，这样替换函数就能通过名字引用匹配到的节点。

`Ignored` 匹配任意节点但不捕获，用来表达"这里有一个值，但我们不关心它"。

`CallFunction` 是最核心的匹配模式。它检查目标节点是不是 `call_function` 操作，target 是不是在指定的函数列表里，然后递归地匹配参数的子模式。它的字段有 `fns`（函数列表）、`args`、`kwargs`、`users`。`CallFunction` 的 `_match` 方法分四步：

1. 检查 `node.op == "call_function"`，并且 `node.target` 在 `self.fns_set` 中；
2. 检查节点的用户数是否与 `self.users` 相符；
3. 把节点的参数和模式的子表达式对齐，递归匹配；
4. 匹配成功时，把结果合并到 `Match` 对象中。

`MULTIPLE` 是一个哨兵值。`CallFunction` 的 `_users` 参数设为 `MULTIPLE` 时，表示这个节点可以有多个用户，不限制用户的数量。要匹配中间节点，也就是被后面多个操作使用的节点，必须允许这种情况。

### Match、MatchContext 与 FailedMatch

一次匹配的结果要么是 `Match`，要么是 `FailedMatch`。`Match`（`pattern_matcher.py` 第 183-470 行）封装了匹配成功之后的全部信息：

| 字段 | 含义 |
|---|---|
| `pattern` | 被匹配的模式 |
| `args` | 匹配过程中按深度优先顺序收集的输入节点 |
| `kwargs` | 通过 `KeywordArg` 捕获的命名节点 |
| `nodes` | 匹配覆盖的所有 FX 节点 |
| `targets` | `CallFunction` 到实际 target 的映射 |
| `ctx` | 所属的 `MatchContext` |

`Match` 上有三个方法：`replace_by_example()`、`erase_nodes()` 和 `output_node()`。其中 `replace_by_example()`（第 266 行）是最常用的替换方法：它接受一个替换函数和一个参数列表，用 `make_fx` 追踪替换函数，生成新的子图，再把这个子图嵌入原图，替换匹配到的节点。

`FailedMatch` 表示匹配失败，它的 `__bool__()` 返回 false，所以调用方可以直接用真值判断匹配是否成功。它带一个 `format_string` 字段，这个字符串是惰性构造的，没有启用调试时不产生格式化的开销。

`MatchContext` 维护匹配过程中的内部状态，字段有 `outputs`、`pattern_to_node`、`graph`、`exclusive_node_set`，方法是 `match(pattern, node)`。其中最关键的是 `pattern_to_node` 字典，它记录每个 `PatternExpr` 匹配到了哪个 FX 节点。有了它，DAG 形式的模式（而不是树形式的模式）里的共享节点才能被正确匹配：同一个 `PatternExpr` 在模式里出现多次时，第二次匹配必须命中与第一次相同的节点。

把 `PatternExpr`、`Match`、`MatchContext`、`PatternMatcherPass` 和 `PatternEntry` 之间的关系画在一起（`PatternExpr` 的子类见上面的层次图）：

```mermaid
classDiagram
    class PatternExpr {
        <<abstract>>
        +_match(node, ctx) MatchResult
        +match(node) MatchResult
        +has_multiple_users() bool
        +find_anchor_nodes(ctx, searched)
    }
    class Match {
        +pattern: PatternExpr
        +args: list
        +kwargs: dict
        +nodes: list
        +targets: dict
        +ctx: MatchContext
        +replace_by_example(fn, args)
        +erase_nodes()
        +output_node() Node
    }
    class FailedMatch {
        +format_string: str
        +__bool__() false
    }
    class MatchContext {
        +outputs: list
        +pattern_to_node: dict
        +graph: Graph
        +exclusive_node_set: list
        +match(pattern, node) MatchResult
    }
    class PatternMatcherPass {
        +patterns: defaultdict
        +pass_name: str
        +subsystem: str
        +apply(gm) int
    }
    class PatternEntry {
        <<abstract>>
        +pattern: PatternExpr
        +extra_check: Callable
        +apply(match, graph, node)
    }
    class ReplacementPatternEntry {
        +replacement_graph: GraphModule
        +apply(match, graph, node)
    }
    PatternEntry o-- PatternExpr
    PatternEntry <|-- ReplacementPatternEntry
    PatternMatcherPass o-- PatternEntry
    MatchContext --> PatternExpr : 记录每个模式匹配到的节点
    Match --> MatchContext : 属于
    PatternExpr ..> Match : 返回
    PatternExpr ..> FailedMatch : 返回
```

### PatternMatcherPass

一个 `PatternMatcherPass`（`pattern_matcher.py` 第 2053 行）就是一组注册好的模式：

```python
class PatternMatcherPass:
    def __init__(self, pass_name=None, subsystem=None):
        self.patterns = defaultdict(list)  # (op, target) -> [PatternEntry]
        self.pass_name = pass_name
        self.subsystem = subsystem
```

各个字段的含义如下。

| 字段 | 含义 |
|---|---|
| `patterns` | 以 `(op, target)` 为键的模式注册表，值是 `PatternEntry` 的列表。例如 `("call_function", aten.add.Tensor)` 对应所有匹配 `aten.add` 的模式 |
| `pass_name` | 用于日志和追踪的 pass 名称 |
| `subsystem` | 标识 pass 所属的子系统（如 `"post_grad_passes"`、`"joint_graph"`），用于性能监控 |
| `seen_patterns` | 类型是 `dict[str, list[str]]`。原文的类图里列出了这个字段，没有说明它的用途 |

核心的执行方法是 `apply(gm)`，它返回一个整数。流程分五步：

1. 按照注册时指定的 target，用 `graph.find_nodes` 收集图中所有的候选节点；
2. 把候选节点按逆拓扑序排序，也就是从输出向输入遍历，先处理靠近输出的节点；
3. 对每个候选节点，查找它的 `(op, target)` 对应的模式列表；
4. 逐个尝试匹配，匹配成功并且 `extra_check` 通过，就执行替换；
5. 返回成功匹配的总次数。

### PatternEntry 的三种类型

`PatternEntry`（`pattern_matcher.py` 第 1100-1470 行）是模式注册的基本单元，它包含一个 `PatternExpr`（匹配模式）和一个 `extra_check`（额外验证函数），方法 `apply(match, graph, node)` 决定匹配成功之后做什么。按这个动作的不同，它有三种类型：

| 类型 | 行号 | 匹配成功之后的动作 |
|---|---|---|
| `GraphPatternEntry` | 1163 | 直接调用注册的 handler 函数 `handler(match, graph, node)`，handler 可以做任意的图变换 |
| `ReplacementPatternEntry` | 1176 | 用追踪 replace 函数得到的替换图（`replacement_graph`）自动替换匹配到的子图 |
| `LoweringPatternEntry` | 原文未给出 | 用于 IR 级别的模式：匹配 ATen 子图之后，替换成 Inductor IR 的构造 |

## 6.6 一次匹配是怎样完成的

模式匹配引擎的核心是把 Python 函数转换成模式 DAG，然后在 FX 图上做子图同构匹配。下面是 `PatternMatcherPass.apply()` 内部的调用结构：

```text
pattern_matcher.py:2079  PatternMatcherPass.apply(gm)  # 类定义在 L2053
    │
    ├── 计算原地修改区域的 ID（如有必要）
    ├── 收集所有候选节点：graph.find_nodes(op, target)
    ├── 按逆拓扑序遍历节点：for node in sorted(nodes, reverse=True)
    │       ├── 对每个注册的模式尝试匹配：for entry in self.patterns[(node.op, target)]
    │       │       ├── entry.pattern.match(node)
    │       │       │       ├── PatternExpr._match(node, ctx)  ← 递归匹配
    │       │       │       │     ├── CallFunction._match()  ← 匹配函数调用
    │       │       │       │     ├── Arg._match()           ← 匹配任意参数
    │       │       │       │     └── KeywordArg._match()    ← 匹配命名参数
    │       │       │       └── 返回 Match 或 FailedMatch
    │       │       ├── 检查原地修改区域的约束
    │       │       ├── 执行 extra_check(match)
    │       │       └── 匹配成功：entry.apply(match, graph, node)
    │       │               ├── GraphPatternEntry.apply()       ← 自定义图变换
    │       │               └── ReplacementPatternEntry.apply() ← 自动替换
    │       └── 返回匹配计数
    └── return count
```

### PatternMatcherPass.apply() 的代码

`apply()` 位于 `pattern_matcher.py` 第 2079-2155 行。下面的摘录省略了 `count` 等局部变量的初始化，也省略了 `has_call_module` 之后的处理：

```python
def apply(self, gm: torch.fx.GraphModule | torch.fx.Graph) -> int:
    if not self.patterns:
        return 0
    # 获取底层 Graph 对象
    graph = gm.graph if isinstance(gm, GraphModule) else gm

    # 步骤 1: 计算原地修改区域的 ID（防止跨 mutation 边界匹配）
    if should_compute_mutation_region_ids(graph):
        compute_mutation_region_ids(graph)

    # 步骤 2: 收集所有候选节点
    nodes = []
    has_call_module = False
    for op, target in self.patterns:
        if op == "call_module":
            has_call_module = True
        else:
            nodes.append(graph.find_nodes(op=op, target=target, sort=False))

    # 步骤 3: 逆拓扑序遍历——为什么是逆序？
    # 因为替换操作可能删除当前节点后的节点，逆序更安全
    for node in sorted(itertools.chain.from_iterable(nodes), reverse=True):
        # 步骤 4: 对每个注册的模式尝试匹配
        for entry in self.patterns[(node.op, target)]:
            if node._erased:
                break

            # 核心匹配调用
            m = entry.pattern.match(node)

            # 步骤 5: 原地修改区域检查
            # 模式匹配不能跨越 mutation 边界
            if is_match(m) and len(
                OrderedSet(map(get_mutation_region_id_partial, m.nodes))
            ) != 1:
                continue

            # 步骤 6: extra_check 验证
            if is_match(m) and guard_or_false(entry.extra_check(m)):
                count += 1
                entry.apply(m, graph, node)  # 执行替换
    return count
```

读这段代码时要注意四个设计决策。

1. 逆拓扑序遍历。替换操作可能删除节点，逆序遍历保证后面的遍历不受影响。逆拓扑序还有一个好处：先匹配的模式得到的中间结果可以被后面的模式利用。
2. 原地修改区域的隔离。`mutation_region_id` 防止模式匹配跨越原地修改的边界。步骤 5 检查匹配到的所有节点（`m.nodes`）的 `mutation_region_id` 是不是同一个，不是同一个就跳过这个匹配：两个节点分别处在不同的原地修改区域时，不能把它们合并替换。
3. 惰性的失败信息。`FailedMatch` 的字符串是惰性构造的，没有启用调试时不产生格式化的开销。
4. 用 config 做条件检查。`guard_or_false(entry.extra_check(m))` 允许模式在编译时做符号化的条件检查。

替换之后，被替换的原节点的 `_erased` 属性变为 `True`，内层循环靠这个标志提前结束。

### 逆拓扑序与按 target 组织的模式

Inductor 的模式匹配采用子图同构的方法：给定一个模式 DAG `P` 和一张目标图 `G`，找出 `G` 中所有与 `P` 同构的子图。

当模式是一棵树，也就是模式里没有共享节点时，匹配比较简单：对目标图中的每个候选节点，自顶向下或者自底向上地尝试匹配模式的每个节点。这是树模式匹配的做法。

`PatternMatcherPass.apply()` 按目标函数（target）组织模式：对图中的每个节点，查找以它的 target 为键的模式列表，然后逐个尝试匹配。候选节点按逆拓扑序排序（`reverse=True`），这样后面的模式可以利用前面匹配的中间结果。

### 模式 DAG 的构建

`register_replacement()` 走的路线是先写一个 Python 函数，再把它转换成模式。转换由 `fx_to_pattern()`（`pattern_matcher.py` 第 2165-2350 行）完成：先追踪这个函数得到 FX 图，再把图里的节点翻译成 `PatternExpr`。下面用一个 attention 形状的函数说明这个过程：

```text
Python 函数：
def pattern(query, key, value, scale):
    attn = torch.matmul(query, key.transpose(-2, -1))
    attn = attn.mul(scale)
    attn = attn.softmax(dim=-1)
    return torch.matmul(attn, value)

trace 后的 FX 图：
  %transpose : call_function(aten.transpose, [key, -2, -1])
  %matmul_1 : call_function(aten.matmul, [query, %transpose])
  %mul       : call_function(aten.mul, [%matmul_1, scale])
  %softmax   : call_function(aten._softmax, [%mul, -1, False])
  %matmul_2 : call_function(aten.matmul, [%softmax, value])

转换为 PatternExpr DAG：
  CallFunction(aten.transpose.default,
      KeywordArg("key"), Ignored(), Ignored())
      │
      ▼
  CallFunction(aten.mm.default,
      KeywordArg("query"), ^^^)
      │
      ▼
  CallFunction(aten.mul.Tensor,
      ^^^, KeywordArg("scale"))
      │
      ▼
  CallFunction(aten._softmax.default,
      ^^^, Ignored(), Ignored())
      │
      ▼
  CallFunction(aten.mm.default,
      ^^^, KeywordArg("value"))
```

`^^^` 表示上面已经构造好的那个子表达式。转换时按下面的规则把 FX 节点翻译成 `PatternExpr`：

| FX 图节点 | PatternExpr |
|---|---|
| `placeholder` | `KeywordArg(name)` 或 `ExclusiveKeywordArg` |
| `call_function(aten.X)` | `CallFunction(aten.X, args...)` |
| `getitem` | 保持不变，不忽略整数参数 |
| 标量常量 | 直接匹配这个值 |

此外，参数位置的匹配方式还有几种：`Ignored` 表示匹配但不捕获，`_users=MULTIPLE` 表示不限制用户数。

### 匹配算法

对一个候选节点，匹配分三步。

1. 选择锚点。从目标图的叶子节点开始，因为 `find_anchor_nodes` 是从输出向输入搜索的。
2. 递归匹配。`_TargetArgsExpr._match()` 做三项检查：`node.target` 是否匹配 `self.fns`；`node.args` 是否递归地匹配 `self.args`；用户的数量是否匹配（`_users=MULTIPLE` 时允许多个用户）。
3. 维护上下文。`MatchContext` 跟踪已经匹配的 PatternExpr 到 Node 的映射，保证同一个 `PatternExpr` 不会匹配到不同的节点。这就是 6.5 节讲的 `pattern_to_node` 的作用。

### FakeTensor 与两次匹配

`extra_check` 函数需要访问张量的形状和类型信息，这些信息由 `FakeTensor` 提供（`FakeTensor` 的机制见 [03-前端与周边系统](03-前端与周边系统-Dynamo-guard与符号形状.md)）。`register_replacement` 内部的 `check_fn`（`pattern_matcher.py` 第 1518-1565 行）的做法如下：

```python
def check_fn(match):
    # 从匹配的节点获取 FakeTensor 元数据
    fake_args = []
    for argname in argnames:
        node = match.kwargs[argname]
        fake_val = node.meta["val"]  # FakeTensor
        fake_args.append(fake_val)

    # 用 FakeTensor 重新 trace 搜索函数
    specific_graph = trace_fn(search_fn_new, fake_args, ...)
    specific_pattern = fx_to_pattern(specific_graph, ...)

    # 用具体形状的模式进行精确匹配
    m = specific_pattern.match(node)
    return m
```

每个被 `KeywordArg` 捕获的节点，它的 `node.meta["val"]` 里存放着 `FakeTensor`。`check_fn` 用这些 `FakeTensor` 重新追踪 search 函数，得到一个带有具体形状的模式，再用这个模式做一次精确匹配。

于是同一个候选要匹配两次，两次的分工不同。第一次用通用模式匹配，忽略具体的形状，只匹配算子的类型和图的结构，用来快速过滤掉不可能的候选。第二次用具体模式匹配，拿匹配到的节点的实际形状信息重新 trace，做精确的验证。

### stable_topological_sort

模式匹配和替换之后，图的拓扑序可能被打乱。`stable_topological_sort()`（`pattern_matcher.py` 第 2357-2391 行）保证节点始终按稳定的拓扑序排列。它使用 Kahn 算法的一个变体，在排出拓扑序的同时保持节点原来的先后顺序。下面是原文给出的节选：

```python
def stable_topological_sort(graph: torch.fx.Graph) -> None:
    # 使用 Kahn 算法的变体
    # 关键：保持原始顺序作为 tie-breaker
    pending = list(reversed(graph.nodes))
    ready = OrderedSet()
    waiting = defaultdict(list)

    while pending:
        node = pending.pop()
        # 检查所有依赖是否已就绪
        if all(dep in ready for dep in node.all_input_nodes):
            ready.add(node)
        else:
            # 等待最后一个依赖就绪
            last_dep = max(
                (d for d in node.all_input_nodes if d not in ready),
                key=lambda d: ready.index(d) if d in ready else -1,
            )
            waiting[last_dep].append(node)
```

`pending` 是按原顺序的反序排好的待处理节点，每次从末尾取出一个。如果一个节点的全部输入节点都已经在 `ready` 里，它就加入 `ready`；否则它被挂到 `waiting` 里，登记在它最后一个尚未就绪的依赖下面。处理 `waiting` 的后续代码，原文没有给出。

### 一个模式从注册到应用的三个阶段

```text
1. 模式注册阶段（模块被 import 时）
   register_graph_pattern / register_replacement → PatternEntry 加入 PatternMatcherPass.patterns

2. pass 执行阶段（编译时）
   PatternMatcherPass.apply() → 遍历候选节点
     → PatternExpr._match() 递归匹配
     → Match.replace_by_example() 生成替换子图

3. 后续清理阶段
   gm.graph.eliminate_dead_code()      清理死节点
   gm.graph.lint()                     验证图完整性
   gm.recompile()                      重新编译
```

注册发生在定义模式的模块被 import 的时候。Inductor 自己的那些模块（`efficient_conv_bn_eval`、`fuse_attention` 等）并不是在启动时 import 的，而是由 `lazy_init()` 延迟 import，所以注册也被推迟到第一次执行相应 pass 的时候（见 6.7 节）。

## 6.7 注册模式的方式

向 `PatternMatcherPass` 注册模式有三种方式，分别对应 6.5 节 `PatternEntry` 的三种类型。

### register_replacement()

`register_replacement()`（`pattern_matcher.py` 第 1477-1709 行）是最常用的注册方式，生成的条目是 `ReplacementPatternEntry`。使用时只需提供两个函数，search 函数描述要匹配的模式，replace 函数描述替换之后的计算，其余的事情由框架处理：

```python
def register_replacement(
    search_fn,         # 搜索函数：描述要匹配的模式
    replace_fn,        # 替换函数：描述替换后的计算
    example_inputs,    # 示例输入：用于 trace
    trace_fn,          # 追踪方式：fwd_only 或 joint_fwd_bwd
    pass_dicts,        # 目标 Pass 字典
    extra_check=_return_true,  # 额外验证
    scalar_workaround=None,    # 标量值处理
    ...
):
```

`trace_fn` 有两种取值。`fwd_only` 只追踪前向；`joint_fwd_bwd` 联合追踪前向和反向，用于训练场景。它的工作流程是：

```text
search_fn（Python 函数）
    │
    ▼ trace_fn(search_fn, example_inputs)
FX GraphModule（搜索图的 trace）
    │
    ▼ fx_to_pattern(gm, argnames, ...)
PatternExpr DAG（模式 DAG）
    │  转换过程：
    │  ├── placeholder 节点 → KeywordArg / Arg
    │  ├── call_function 节点 → CallFunction
    │  └── 参数匹配：Ignored、_users=MULTIPLE 等
    │
    ▼ 注册到 pass_dicts
ReplacementPatternEntry(pattern, check_fn, normalize_args)
    │
    ▼ apply() 时：
replace_fn（Python 函数）
    │
    ▼ trace_fn(replace_fn, matched_args)
FX GraphModule（替换图的 trace）
    │
    ▼ 插入到原始图中
替换完成
```

search 函数在注册时就被追踪一次，得到模式 DAG。replace 函数在 `apply()` 时才追踪，追踪的输入是实际匹配到的参数，得到的替换图插入原图。

### register_graph_pattern()

`register_graph_pattern()`（`pattern_matcher.py` 第 1942-1961 行）是一个装饰器，生成的条目是 `GraphPatternEntry`。替换逻辑不是简单地用另一个子图替换、而是需要自定义的图操作时，用这个装饰器。用法是把模式写在装饰器的参数里，被装饰的函数就是 handler：

```python
@register_graph_pattern(
    CallFunction(
        torch.ops.prims.iota.default,
        KeywordArg("length"),
        start=KeywordArg("start"),
        step=KeywordArg("step"),
        ...
    ),
    pass_dict=patterns,
)
def fix_iota_device(match: Match, length, start, step, dtype, device, requires_grad):
    """将 CPU arange 改写为 CUDA arange，避免隐式 host-device-copy"""
    (node,) = match.nodes
    user_devices = OrderedSet[torch.device]()
    for user in node.users:
        # 收集下游节点的设备信息
        ...
    # 自定义的图修改逻辑
```

handler 的第一个参数是 `Match`，后面的参数对应模式里声明的各个 `KeywordArg`。这个例子匹配 `prims.iota` 调用，handler 收集下游节点所在的设备，把 CPU 上的 arange 改写成 CUDA 上的 arange，避免隐式的 host 到 device 的拷贝。

### register_lowering_pattern()

`register_lowering_pattern()`（`pattern_matcher.py` 第 1918 行）用于 lowering 阶段的 IR 级替换，生成的条目是 `LoweringPatternEntry`。它同样匹配 ATen 子图，但替换的目标不是 FX 节点，而是直接构造 Inductor IR 对象。工作流程如下：

1. lowering 时，`LoweringPatternEntry` 对每个候选 FX 节点调用匹配；
2. 匹配成功之后调用注册的 handler 函数，handler 直接返回 `ir.Pointwise`、`ir.Reduction` 等 IR 构造；
3. 这些 IR 构造绕过了标准的 ATen 到 IR 的逐算子 lowering 路径，得到语义等价但更优的 IR 序列。

典型的应用是 `mm_plus_mm`（把两个矩阵乘加融合成一次调用）和 `batch_norm`（把 BN 分解成优化的 IR 序列）。它和 FX 图层模式的关键区别在于 handler 的返回值：IR 级模式的 handler 返回的是 Inductor IR 对象，而不是 FX 子图，因此可以更精细地控制 lowering 之后的循环结构和内存访问模式。lowering 阶段的情况见 [07-Lowering](07-Lowering-从FX图到Inductor-IR.md)。

### init_once_fakemode 与懒加载

注册模式需要追踪函数来生成 FX 图，这比较耗时。Inductor 用 `@init_once_fakemode` 装饰器（`pattern_matcher.py` 第 2393-2422 行）实现懒加载：模式到第一次实际执行 pass 时才注册，避免了启动时的开销。

```python
def init_once_fakemode(fn):
    """
    Decorator to lazily initialize pattern passes.
    Runs once inside FakeTensorMode, then caches result.
    """
    @functools.cache
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with FakeTensorMode():
            result = fn(*args, **kwargs)
        # 清除初始化期间产生的计数器
        counters["inductor"].clear()
        return result
    return wrapper
```

被装饰的函数只在 `FakeTensorMode` 里运行一次，结果由 `functools.cache` 缓存；运行完之后清除 `counters["inductor"]`，初始化期间产生的计数不会留到编译阶段。

pre-grad 和 joint-graph 两个阶段都是通过带这个装饰器的 `lazy_init()` 完成注册的（post-grad 在 6.3 节的代码里同样先调用 `lazy_init()`）。pre-grad 的写法是（`pre_grad.py` 第 172 行）：

```python
@init_once_fakemode
def lazy_init(input_device=None):
    from . import efficient_conv_bn_eval, split_cat, ...
    # 这些 import 触发模块级别的 @register_graph_pattern 装饰器执行
```

joint-graph 的 `lazy_init()` 则显式调用 `_sfdp_init()` 和 `_pad_mm_init()`，见 6.3 节。

### gen_register_replacement 与预编译模式

`gen_register_replacement()` 的目的是避免每次启动都追踪 28 个 SDPA 模式的开销。它把追踪的结果预先保存成 Python 文件，流程是：

1. 开发时设置 `PYTORCH_GEN_PATTERNS=1`；
2. `gen_register_replacement()` 把生成的 Python 文件写到 `serialized_patterns/` 目录；
3. 生产环境直接加载预编译的 Python 文件。

预编译文件放在 `torch/_inductor/fx_passes/serialized_patterns/` 下：

```text
serialized_patterns/
├── _sfdp_pattern_1.py     ← 28 个 SDPA 预编译模式
├── _sfdp_pattern_2.py
├── ...
├── _sfdp_pattern_28.py
├── addmm_pattern.py       ← addmm 预编译模式
├── bmm_pattern.py         ← bmm 预编译模式
└── mm_pattern.py          ← mm 预编译模式
```

每个文件是一个自动生成的 Python 模块，直接构造 `CallFunction` 的嵌套结构，运行时不做追踪。`_sfdp_pattern_1.py` 的内容开头是这样的：

```python
expand_default = CallFunction(aten.expand.default, KeywordArg('query'), Ignored())
view_default = CallFunction(aten.expand.default, expand_default, Ignored(), _users=2)
# ... 更多嵌套的 CallFunction ...
```

### 自定义 pass 和自定义模式的例子

下面的例子把 `register_graph_pattern` 和自定义 pass 的注入连起来。例子只观察匹配，不做实际的替换：

```python
import torch
import torch._inductor.config as config
from torch._inductor.fx_passes.pre_grad import PatternMatcherPass
from torch._inductor.pattern_matcher import (
    register_graph_pattern, CallFunction, KeywordArg, Match, Arg
)

# 创建自定义 Pass
my_pass = PatternMatcherPass(pass_name="my_relu_optimization")

@register_graph_pattern(
    CallFunction(torch.nn.functional.relu, Arg("x"), inplace=KeywordArg("inplace")),
    pass_dict=my_pass,
)
def optimize_relu(match: Match, x, inplace):
    """将 relu(x) 替换为 clamp(min=0) 作为实验"""
    print(f"[Custom Pass] Matched relu node: {match.nodes[0]}")
    # 这里我们不实际替换，只观察匹配
    return

# 注入自定义 Pass
original_pre_grad = config.pre_grad_custom_pass
def my_pre_grad(gm):
    count = my_pass.apply(gm)
    print(f"[Custom Pass] Matched {count} relu patterns")
    if original_pre_grad:
        original_pre_grad(gm)

config.pre_grad_custom_pass = my_pre_grad

@torch.compile(mode="default")
def model(x):
    return torch.relu(x * 2.0 + 1.0)

x = torch.randn(4, 4)
result = model(x)
```

这个例子里有几点需要说明。模式 `CallFunction(torch.nn.functional.relu, Arg("x"), inplace=KeywordArg("inplace"))` 匹配 `relu` 调用，第一个位置参数用 `Arg("x")` 捕获，关键字参数 `inplace` 用 `KeywordArg` 捕获，handler 的签名 `optimize_relu(match, x, inplace)` 与之对应。参数名虽然叫 `pass_dict`，例子传进去的却是一个 `PatternMatcherPass` 实例。自定义的 pass 通过 `config.pre_grad_custom_pass` 注入到 pre-grad 阶段；`my_pre_grad` 先执行自己的 pass，再调用原先配置的自定义 pass（如果有）。运行之后可以检查三件事：自定义 pass 有没有被调用，`my_pass.patterns` 里有哪些注册的模式，匹配到的 `Match` 对象包含哪些信息。

第二个例子用 `register_replacement` 注册一个完整的模式替换，匹配 `x * y + z`：

```python
import torch
from torch._inductor.pattern_matcher import (
    register_replacement, fwd_only, PatternMatcherPass
)

# 创建 Pass 实例
my_patterns = PatternMatcherPass(pass_name="my_mul_add_fusion")

# 搜索函数：匹配 x * y + z
def search_mul_add(x, y, z):
    return torch.add(torch.mul(x, y), z)

# 替换函数：替换为 fused_addmm 或保持不变（这里仅做示例）
def replace_mul_add(x, y, z):
    # 示例：仅打印，不实际替换
    return torch.add(torch.mul(x, y), z)

# 注册模式
example_inputs = [
    torch.randn(4, 4),
    torch.randn(4, 4),
    torch.randn(4, 4),
]

register_replacement(
    search_mul_add,
    replace_mul_add,
    example_inputs,
    fwd_only,
    [my_patterns],
    pattern_name="mul_add_fusion",
)

print(f"Registered patterns: {dict(my_patterns.patterns)}")
```

`example_inputs` 给 trace 提供示例输入，`fwd_only` 指定只追踪前向，`[my_patterns]` 指定注册到哪个 `PatternMatcherPass`。注册之后要确认 `register_replacement` 是否成功：`my_patterns.patterns` 是一个以 `(op, target)` 为键的字典，把它打印出来可以看到它的结构；如果 trace 失败，要看清错误信息是什么。

还有一个更简短的注册示例，模式是 `aten.mul.Tensor`，第一个参数用 `KeywordArg("input")` 捕获，第二个参数用 `Arg()` 匹配任意值，handler 的替换逻辑省略：

```python
import torch
from torch._inductor.pattern_matcher import (
    PatternMatcherPass,
    CallFunction,
    KeywordArg,
    Match,
    register_graph_pattern,
    Arg,
)

# 创建一个自定义 pass
my_pass = PatternMatcherPass(pass_name="my_custom_pass")

# 注册一个模式：匹配 x * 2.0 并替换为 x + x
# （这只是演示模式注册机制，实际 Inductor 内部已有类似优化）
@register_graph_pattern(
    CallFunction(
        torch.ops.aten.mul.Tensor,
        KeywordArg("input"),
        Arg(),  # 匹配任意第二个参数
    ),
    pass_dict=my_pass,
)
def mul_to_add_pattern(match: Match, input, *args):
    """注意：这是一个教学示例，展示模式注册的完整流程"""
    pass  # 实际替换逻辑省略

print("Custom pattern registered successfully")
# 可以通过 config.pre_grad_custom_pass 注入到编译管线中
```

这个示例的预期输出是 `Custom pattern registered successfully`。这几个示例都没有经过运行验证。

## 6.8 Attention 融合

`torch/_inductor/fx_passes/fuse_attention.py` 把 28 种手写实现的 attention 模式替换成 `scaled_dot_product_attention`（SDPA）。最基础的模式的 search 函数和 replace 函数是这样的：

```python
# fuse_attention.py:24
def _sfdp_pattern_1(query, key, value, inv_scale):
    return (
        torch.matmul(query, key.transpose(-2, -1))   # Q @ K^T
        .div(inv_scale)                                # / scale
        .softmax(dim=-1)                               # softmax
        .matmul(value)                                 # @ V
    )

# fuse_attention.py:33
def _sfdp_replacement_1(query, key, value, inv_scale):
    counters["inductor"]["fuse_attention"] += 1
    return aten.scaled_dot_product_attention(
        query, key, value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=1.0 / inv_scale,
    )
```

search 函数描述的是标准的 attention 计算：Q 乘 K 的转置，施加 scale，做 softmax，再乘 V。replace 函数返回一个 SDPA 调用，并把 `counters["inductor"]["fuse_attention"]` 加一，所以可以通过这个计数器知道融合发生了多少次。

手写的 attention 有很多变体，所以模式有 28 个：

| 模式编号 | 覆盖的变体 |
|---|---|
| Pattern 1-4 | 基础 attention（用 div 还是 mul 来施加 scale） |
| Pattern 5-8 | 带 causal mask 的 attention |
| Pattern 9-12 | 带 attention mask 的 attention |
| Pattern 13-16 | 带 dropout 的 attention |
| Pattern 17-20 | half precision 变体 |
| Pattern 21-24 | batch_size=1 的特化 |
| Pattern 25-28 | 混合 mask 和 dtype 的变体 |

每种变体都有推理和训练两个版本，分别用 `fwd_only` 和 `joint_fwd_bwd` 追踪。训练版本用 `MultiOutputPattern` 匹配多个输出，即前向的输出加上梯度。

模式的注册在 `_sfdp_init()`（`fuse_attention.py` 第 1368-1371 行）：

```python
@functools.cache
def _sfdp_init(input_device=None):
    for kwargs in _get_sfdp_patterns(input_device):
        gen_register_replacement(key, **kwargs)
        # gen_register_replacement 检查是否有预编译的序列化模式
        # 如果有 → 直接导入 serialized_patterns/_sfdp_pattern_X.py
        # 如果没有 → 运行时 trace search_fn 并注册
```

`_get_sfdp_patterns(input_device)` 给出各个模式的参数，`gen_register_replacement` 对每个模式做注册：有预编译的序列化模式（`serialized_patterns/_sfdp_pattern_X.py`，见 6.7 节）就直接导入，没有就在运行时追踪 search 函数再注册。`_sfdp_init` 由 `joint_graph.py` 的 `lazy_init()` 调用，自身带 `@functools.cache`，只注册一次。

替换前后的对比如下：

```text
原始：                               替换后：
matmul(Q, K^T)                       SDPA(Q, K, V, attn_mask=None,
  │                                       is_causal=False, scale=1/√d)
  ▼                                    │
mul(scale)                             ▼
  │                                  一个节点替代 4 个节点
  ▼                                    └── 运行时可以调用
softmax()                                Flash Attention（GPU）
  │                                      Memory Efficient Attention
  ▼                                      或标准 Attention
matmul(attn, V)
```

四个节点被一个 SDPA 节点取代。SDPA 在运行时可以调用 Flash Attention、Memory Efficient Attention 或者标准的 attention 实现。在各项 FX 优化里，这一项带来的加速最大（数字见 6.13 节的表）。

### 观察 Attention 融合

下面的函数手写了一个 attention，它应当被 `fuse_attention.py` 里的模式匹配到：

```python
import logging
import torch

@torch.compile(mode="default")
def manual_attention(q, k, v):
    # 手动实现的 attention——应该被 fuse_attention.py 的模式匹配捕获
    scale = q.shape[-1] ** -0.5
    attn = torch.matmul(q, k.transpose(-2, -1)) * scale
    attn = attn.softmax(dim=-1)
    return torch.matmul(attn, v)

q = torch.randn(2, 4, 64, device="cpu")
k = torch.randn(2, 4, 64, device="cpu")
v = torch.randn(2, 4, 64, device="cpu")

# 开启 fusion 日志观察
torch._logging.set_logs(fusion=logging.DEBUG)

result = manual_attention(q, k, v)
```

编译之后看三件事：日志里 `fuse_attention` 计数器有没有增加，编译出来的代码里有没有 `scaled_dot_product_attention`，以及在 `fuse_attention.py` 第 1368 行的 `_sfdp_init()` 上设断点时，28 个模式是怎样注册的。

## 6.9 Conv-BN 融合

`torch/_inductor/fx_passes/efficient_conv_bn_eval.py` 里的 pass 利用结合律，把推理模式下 BatchNorm 的参数折叠进 Conv 的权重，从而消除 BN 的计算。这项优化参考的论文是 *Efficient ConvBN Blocks for Transfer Learning and Beyond*（arXiv:2305.11624）。

### 折叠的数学原理

```text
BN(Conv(x)) = γ * (Conv(x) - μ) / √(σ² + ε) + β
            = (γ / √(σ² + ε)) * Conv(x) - (γ * μ / √(σ² + ε)) + β
            = Conv'(x)  ← 折叠后的等价 Conv

其中：
  W' = W * (γ / √(σ² + ε)).reshape(target_shape)
  b' = β + (γ / √(σ² + ε)) * (b - μ)
```

把 BN 的仿射变换展开之后，BN 作用在 Conv 输出上的结果等于另一个卷积 `Conv'`：权重 `W'` 是原来的 `W` 乘上每个通道的缩放系数 `γ / √(σ² + ε)`，偏置 `b'` 由 `β`、`μ` 和原来的偏置 `b` 算出。实现这段计算的代码在 `efficient_conv_bn_eval.py` 第 17-75 行。

### 三种匹配形态

BN 在 FX 图里有三种形态，分别用三个模式来匹配：

```python
# 形态 1: F.batch_norm 函数调用
@register_graph_pattern(
    CallFunctionVarArgs([torch.nn.functional.batch_norm]),
    pass_dict=efficient_conv_bn_eval_pass,
)
def efficient_conv_bn_eval_graph_transform_inlined(match, ...):
    # 检查：eval 模式、track_running_stats、conv 只有一个用户
    # 调用 efficient_conv_bn_eval_decomposed() 折叠权重

# 形态 2: aten.batch_norm 算子调用
@register_graph_pattern(
    CallFunctionVarArgs([torch.ops.aten.batch_norm.default]),
    pass_dict=efficient_conv_bn_eval_pass,
)
def efficient_conv_bn_eval_graph_transform_decomposed(match, ...):
    # 类似逻辑，但处理分解后的 BN 算子

# 形态 3: nn.BatchNorm 模块调用
@register_graph_pattern(
    CallModuleVarArgs([nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d]),
    pass_dict=efficient_conv_bn_eval_pass,
)
def efficient_conv_bn_eval_graph_transform(match, ...):
    # 从 GraphModule 中获取实际 BN 模块参数
    # 直接调用 efficient_conv_bn_eval()
```

| 形态 | 匹配用的模式 | handler | 折叠权重的函数 |
|---|---|---|---|
| `F.batch_norm` 函数调用 | `CallFunctionVarArgs([torch.nn.functional.batch_norm])` | `efficient_conv_bn_eval_graph_transform_inlined` | `efficient_conv_bn_eval_decomposed()` |
| `aten.batch_norm` 算子调用 | `CallFunctionVarArgs([torch.ops.aten.batch_norm.default])` | `efficient_conv_bn_eval_graph_transform_decomposed` | 处理分解后的 BN 算子 |
| `nn.BatchNorm` 模块调用 | `CallModuleVarArgs([nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d])` | `efficient_conv_bn_eval_graph_transform` | `efficient_conv_bn_eval()` |

handler 检查三个条件：模型处于 eval 模式，BN 的 `track_running_stats` 打开，conv 节点只有一个用户。折叠公式里的 μ 和 σ² 用的是 BN 的 running 统计量，所以 handler 要求前两个条件。检查通过之后折叠权重：第一种形态调用 `efficient_conv_bn_eval_decomposed()`；第二种形态的逻辑类似，处理的是分解之后的 BN 算子；第三种形态从 GraphModule 里取出实际的 BN 模块参数，直接调用 `efficient_conv_bn_eval()`。

替换前后：

```text
原始：                           替换后：
Conv2d(x)                        Conv2d'(x)
  │                                │
  ▼                                └── 权重已折叠：
BatchNorm2d(conv_out)                  W' = W * γ / √(σ² + ε)
  │                                    b' = β + (γ / √(σ² + ε)) * (b - μ)
  ▼
额外的 BN 计算和内存访问
```

### 验证折叠的结果

用下面的模型可以验证折叠的正确性。模型要先切到 eval 模式再编译：

```python
import torch
import torch.nn as nn

class ConvBN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, padding=1)
        self.bn = nn.BatchNorm2d(16)

    def forward(self, x):
        return self.bn(self.conv(x))

model = ConvBN().eval()  # eval 模式！
compiled = torch.compile(model)

x = torch.randn(1, 3, 32, 32)
result = compiled(x)

# 对比 eager 结果
eager_result = model(x)
print(f"Match: {torch.allclose(result, eager_result, atol=1e-5)}")
```

脚本用 `torch.allclose`（`atol=1e-5`）比较编译结果和 eager 结果。要在调试器里看折叠的过程，可以在 `efficient_conv_bn_eval.py` 第 137 行设断点，观察 `bn.running_mean`、`bn.running_var`、`bn.weight`、`bn.bias` 的值，并验证折叠之后的 conv 权重和偏置。

## 6.10 算子分解

### 指令选择的两个步骤

*Engineering a Compiler* 第 10 章（Instruction Selection）介绍了两种经典的指令选择算法。树模式匹配（Tree Pattern Matching）把目标机器的指令集建模成树模式，在表达式树上做最大消耗（Maximal Munch）匹配或者动态规划匹配。DAG 覆盖（DAG Covering）把树模式匹配扩展到有向无环图，用来处理公共子表达式。

这些技术背后的想法是：一个高级语言的操作可能有多种等价的底层实现，编译器的任务是从中选出最优的一个。这个选择过程可以分成两步：

```text
Step 1: Decomposition（分解）
  高级操作 → 一组基本操作的组合
  例如：log2(x) → log(x) * (1/ln(2))

Step 2: Pattern Matching（模式匹配，即指令选择）
  在基本操作的组合中，识别出可以映射到高效底层实现的模式
  例如：识别 log(x) * constant → 映射到硬件的 log2 指令（如果存在）
```

在传统编译器中，分解由 IR 的层级决定（HIR → MIR → LIR），指令选择由目标机器的描述（machine description）驱动。在 Inductor 中，这两个步骤分别对应算子分解表和模式匹配引擎：

| 机制 | 源码位置 | 注册方式 |
|---|---|---|
| 算子分解 | `torch/_inductor/decomposition.py` | `@register_decomposition([aten.op])` |
| 模式匹配 | `pattern_matcher.py` 加 `fx_passes/` | `register_replacement()` 或 `register_graph_pattern()` |

### 为什么需要分解

PyTorch 的算子层次很多，从高层的 `torch.nn.functional.scaled_dot_product_attention` 到底层的 `aten.mm`、`aten.add`，有数百个 ATen 算子。这带来一个问题：一个高层算子可能有多种等价的分解方式，而不同的分解方式对后续优化的友好程度不同。以 SiLU 激活函数为例：

```text
数学定义：silu(x) = x * sigmoid(x) = x / (1 + exp(-x))

分解方式 A：x * sigmoid(x)
  → 节点：mul(x, sigmoid(x))
  → sigmoid 又需分解：1 / (1 + exp(-x))
  → 最终：mul(x, div(1, add(1, exp(neg(x)))))

分解方式 B：x / (1 + exp(-x))
  → 节点：div(x, add(1, exp(neg(x))))
  → 更简洁，数值更稳定

Inductor 选择 B，因为它与 eager 模式的数值行为精确匹配
```

另一个原因是，Dynamo 追踪出的 FX 图里用的是用户代码中实际调用的算子，这些算子可能不在 Inductor 的 lowering 表里，因为 Inductor 只为大约 200 个基础 ATen 算子提供 lowering。分解保证所有的算子都被展开成 Inductor 能处理的基础操作。

骨架分析原文还给出了三条关于分解的事实，数字和结论出自 PyTorch 2 论文的 Section 4.2 和 4.3。第一，论文写作时 Inductor 有 191 个分解、433 个 lowering；433 与上面说的"大约 200 个基础 ATen 算子"出处不同，原文没有解释两个数字的差别。第二，分解不能有环（acyclic）。第三，分解是递归追踪到不动点的，分解函数返回 `NotImplemented` 时不分解该算子，使用原始算子。

### 分解和模式匹配的配合

```text
                      原始 FX 图
                           │
                           ▼
┌─────────────── 算子分解（Decomposition） ────────────────┐
│   高层算子 → 基础算子的组合                              │
│   log2 → log * constant                                  │
│   silu → x / (1 + exp(-x))                               │
│   addmm → 条件分解，或保留原算子                         │
│                                                          │
│   效果：节点数增加，但粒度更细                           │
└──────────────────────────┬───────────────────────────────┘
                           ▼
┌────────────── 模式匹配（Pattern Matching） ──────────────┐
│   在细粒度的图上识别高效的模式                           │
│   matmul + scale + softmax + matmul → SDPA               │
│   conv + bn → fused_conv                                 │
│   pointless_view → 消除                                  │
│                                                          │
│   效果：节点数减少，替换为高效的形式                     │
└──────────────────────────┬───────────────────────────────┘
                           ▼
                    优化后的 FX 图
```

分解使节点数增加、粒度变细；模式匹配在变细的图上识别高效的形态，使节点数减少。两者要配合使用：分解把大算子拆碎，模式匹配把碎片重新组合成高效的形式。PyTorch 2 论文（ASPLOS 2024）Table 4 的消融实验说明了这一点：去掉 Fusion 加 Inlining 之后，推理的加速从 1.91 倍降到了 0.80 倍，比 eager 模式还慢。分解把算子拆碎了，如果没有模式匹配把它们重新组合成高效的形式，拆碎之后的细粒度操作反而比原来的单个高层算子更慢，因为 kernel launch 更多、中间张量也更多。Inlining 的机制见 [07-Lowering](07-Lowering-从FX图到Inductor-IR.md)。

两条路径的差别如下：

| | 算子分解 | 模式匹配 |
|---|---|---|
| 目标 | 把复杂算子拆解成更基础的组合，如 `log2` → `log * constant` | 识别特定的计算子图，替换成更高效的等价形式 |
| 时机 | 在 pass 之前和期间都能触发 | 在 FX pass 的三个阶段中执行 |
| 注册方式 | `@register_decomposition` | `register_replacement()` 或 `register_graph_pattern()` |
| 对图的影响 | 节点数增加，但让后面的优化（Inlining 加 Fusion）在更细的粒度上工作 | 节点数减少，或者替换成更高效的算子 |

### 分解表的选择

```python
# decomposition.py:964-973
def select_decomp_table():
    """分解表可以基于配置变化"""
    if config.fallback_random:
        return decompositions
    if config.fallback_embedding_bag_byte_unpack:
        decompositions.pop(torch.ops.quantized.embedding_bag_byte_unpack.default, None)
        return decompositions
    result = fast_random_decomps()
    return result
```

分解表由 `select_decomp_table()`（`decomposition.py` 第 964-973 行）根据配置动态决定，支持运行时切换不同的分解策略。`config.fallback_random` 打开时返回 `decompositions` 表；否则，如果 `config.fallback_embedding_bag_byte_unpack` 打开，就从表里去掉 `torch.ops.quantized.embedding_bag_byte_unpack.default` 的分解之后返回；两个配置都没有打开时，返回 `fast_random_decomps()` 的结果。

### 三个分解的例子

```python
# 论文 Section 4.2 的经典例子
log2_scale = 1 / math.log(2)

@register_decomposition([aten.log2])
def log2(x):
    return torch.log(x) * log2_scale
    # log2(x) 被分解为 log(x) * (1/ln(2))
    # 后续可以通过 Inlining + Fusion 重新融合

# SiLU 的精确分解
@register_decomposition([aten.silu])
@pw_cast_for_opmath
def silu(x):
    return x / (1 + x.neg().exp())
    # 使用 x / (1 + exp(-x)) 而非 x * sigmoid(x)
    # 确保与 eager 执行的数值精确匹配

# addmm 的条件分解
@register_decomposition([aten.addmm])
@pw_cast_for_opmath
def addmm(self, mat1, mat2, ...):
    if mat1.device.type not in ["cpu", "mps"]:
        if statically_known_true(mat1.size(-1) == 1) and statically_known_true(mat2.size(0) == 1):
            # 小矩阵分解为逐元素操作可能更快
            out = mat1 * mat2
            return alpha * out + beta * self
    return NotImplemented  # NotImplemented → 不分解，使用原始算子
```

三条注册对应三种不同的情况。

`log2` 是 PyTorch 2 论文 Section 4.2 举的例子。`log2(x)` 被分解成 `torch.log(x) * log2_scale`，也就是 `log(x) * (1/ln(2))`。分解出来的两个操作可以在后面通过 Inlining 加 Fusion 重新融合。

SiLU 的分解用的是 `x / (1 + exp(-x))`，而不是 `x * sigmoid(x)`，为的是和 eager 执行的数值精确匹配。它在 `decomposition.py` 第 245 行。

`addmm` 的分解是有条件的。设备类型不是 `cpu` 也不是 `mps`，并且 `mat1` 最后一维的大小为 1、`mat2` 第 0 维的大小为 1 时（两个判断都用 `statically_known_true()`，即 6.4 节讲的符号推理），它把 `mat1 * mat2` 这个规模很小的矩阵乘法分解成逐元素的操作，返回 `alpha * out + beta * self`；其余情况返回 `NotImplemented`。

返回 `NotImplemented` 表示这个分解不适用：系统保留原始算子，交给 lowering 阶段作为 fallback kernel 处理。有了这个约定，分解函数就可以做条件判断。

### 分解和 lowering 不能重复注册

`torch/_inductor/lowering.py` 第 2513-2543 行有一处断言，检查分解和 lowering 有没有重复：

```python
check_decomps = get_decomp_fn()
assert op not in check_decomps or override_decomp, (
    f"both a fallback and a decomp for same op: {op}"
)
```

同一个算子不能同时有分解和 lowering，否则会造成无限循环。断言的条件是：算子 `op` 不在分解表里，或者显式指定了 `override_decomp`。

## 6.11 常量折叠：ConstantFolder

实现常量折叠的是 `ConstantFolder` 类（`torch/_inductor/constant_folding.py` 第 82 行），它继承自 `torch.fx.Interpreter`：

```python
class ConstantFolder(torch.fx.Interpreter):
    def __init__(self, gm, skip_constructors=False, ...):
        self.node_replacements = {}     # 节点 -> 常量值的映射
        self.replaced_uses = Counter()  # 节点 -> 被替换次数
        self.unknown_value = object()    # 哨兵：未知值
        self.skip_constructors = skip_constructors
```

这个类的四个设计决策如下。

继承 `torch.fx.Interpreter`，用解释器模式逐个节点遍历 FX 图。每个节点的输入从 `env` 字典里取，也就是已经求值过的节点的结果，所以常量传播自然地按拓扑序进行。这也是 6.2 节说的"单遍执行、不需要迭代数据流分析"的由来。

`unknown_value` 是一个哨兵对象，用来区分"无法在编译时求值"和"求值结果恰好是 `None`"这两种情况。任何依赖 unknown 输入的节点自动成为 unknown。

`skip_constructors` 让常量折叠默认跳过构造器（如 `torch.zeros`、`torch.ones`）。构造器本身已经不需要从全局内存读取数据，如果把它们折叠成常量 tensor，反而会增加一次全局内存的读取。

`node_to_last_non_output_use()` 计算每个节点最后一次被非输出节点使用的位置，用来在合适的时候释放常量值占用的内存。

核心逻辑在 `ConstantFolder.run_node()`（第 194 行）。它先检查节点的输入是否全部已知；如果是，就调用 `_deduce_value()` 尝试求值。求值成功后，结果存入 `node_replacements` 字典，之后通过 `replace_node_with_constant()` 用常量替换原图里的节点。`constant_fold` 函数（第 344 行）在折叠之后调用 `gm.graph.eliminate_dead_code()`，清理被折叠后不再需要的节点。

`UniformValueConstantFolder`（`joint_graph.py`）是 `ConstantFolder` 的扩展版本。它额外支持动态 shape 和均匀值的检测，能把 `full(shape, val)` 这样的构造器折叠成更紧凑的形式。6.3 节执行顺序图里 joint-graph 阶段的 `constant_fold_uniform_value` 对应的就是这一步，它由 `config.joint_graph_constant_folding` 控制。动态 shape 下的处理方式见 6.4 节：`_support_dynamic_shape()` 判断是否支持，symint 未知时用 `deferred_value` 延迟求值。

## 6.12 kernel 级 CSE：CSE 与 CSEVariable

在 kernel 代码生成阶段，同一个表达式可能被多次生成，例如多个循环迭代在不同的 index 下加载同一个地址。消除这些重复的是 `CSE` 类（`torch/_inductor/codegen/common.py` 第 1903-2124 行）。它涉及的三个类的关系如下：

```mermaid
classDiagram
    class CSEVariable {
        +name: str
        +bounds: ValueRanges
        +use_count: int
        +dtype: dtype
        +shape: BlockShapeType
        +update_on_args(name, args, kwargs)
    }
    class CSE {
        +prefix: str
        +suffix: str
        +_cache: MutableMapping
        +store_cache: MutableMapping
        +reduction_cache: MutableMapping
        +varname_map: dict
        +generate(buffer, expr, ...) CSEVariable
        +try_get(cache_key) CSEVariable
        +put(cache_key, val)
        +invalidate(keep_vars)
        +clone() Self
        +scoped_copy() Self
    }
    class Kernel {
        +cse: CSE
        +loads: IndentedBuffer
        +compute: IndentedBuffer
        +stores: IndentedBuffer
        +load(name, index) CSEVariable
        +store(name, index, value)
    }
    Kernel *-- CSE : 拥有
    CSE --> CSEVariable : 产生
```

`CSEVariable`（第 1903 行）是经过 CSE 之后得到的命名变量，它的字段如下：

| 字段 | 含义 |
|---|---|
| `name` | 变量名（如 `"tmp0"`），用作 kernel 代码里的变量标识符 |
| `bounds` | 值范围信息，用于运行时的优化，例如去掉不必要的边界检查 |
| `use_count` | 被使用的次数，用于后续的优化决策 |
| `dtype`、`shape` | 类型和形状信息，由后端（如 Triton）用于注解 |

`CSE` 类（第 1952 行）的字段如下：

| 字段 | 含义 |
|---|---|
| `_cache` | 以表达式字符串（或增强的键）为索引的缓存。键是代码表达式的规范化字符串，值是对应的 `CSEVariable` |
| `store_cache` | store 操作的缓存，避免向同一个地址重复写入 |
| `reduction_cache` | 规约操作的缓存 |
| `varname_map` | 变量名到 `CSEVariable` 的映射 |

每个 `Kernel` 拥有一个 `CSE` 实例（`kernel.cse` 在 `codegen/common.py` 第 2161 行初始化），并且把代码分别写进 `loads`、`compute`、`stores` 三个 `IndentedBuffer`。

`CSE.generate()`（第 2023 行）是 CSE 的入口，流程分四步：

1. 输入已经是 `CSEVariable`：把它的 `use_count` 加一，返回它。
2. 否则取出缓存的键。输入是 `str` 时直接用表达式的字符串，是 `IndentedBuffer` 时从中取出表达式字符串，是 `DeferredLineBase` 时取出 line 作为键。
3. 用这个键查找 `_cache`。命中就是一次 CSE 命中：把已有变量的 `use_count` 加一并收紧它的 `bounds`，返回这个变量。
4. 没有命中：创建一个新的 `CSEVariable`，`write=True` 时生成赋值代码写进 buffer，否则只缓存、不写代码；把它存入 `_cache`，然后返回。

```mermaid
flowchart TD
    A[CSE.generate] --> B{输入的类型}
    B -->|CSEVariable| C[use_count 加一]
    C --> D[返回已有的变量]
    B -->|IndentedBuffer| E[取出表达式字符串作为键]
    B -->|str| E
    B -->|DeferredLineBase| F[取出 line 作为键]
    F --> E
    E --> G{缓存是否命中}
    G -->|是| H[use_count 加一，收紧 bounds]
    H --> D
    G -->|否| I[创建新的 CSEVariable]
    I --> J{write 为真}
    J -->|是| K[生成赋值代码，写入 buffer]
    J -->|否| L[只缓存，不写代码]
    K --> M[存入 _cache]
    L --> M
    M --> N[返回新的变量]
```

这样得到的是指令级的 CSE：生成 kernel 代码时，之前已经生成过的相同表达式不会再生成一次，而是直接复用之前的变量。kernel 生成的整体过程见 [14-Kernel代码生成](14-Kernel代码生成.md)。

## 6.13 FX 图在三个阶段中的形态变化

把 6.3 节的三个阶段连起来看，一张 FX 图从 Dynamo 产出到进入 lowering，形态经历下面几次变化：

```text
原始 FX 图（Dynamo 产出）
    │  节点类型混杂，带有原地修改，参数没有规范化，前向图和反向图没有分离
    ▼
pre-grad 之后：规范化的 FX 图
    │  算子已经规范化，前向图和反向图还没有分离
    ▼
joint-graph 之后：联合优化后的图
    │  跨前向和反向的优化已经完成
    ▼
AOTAutograd 分离
    │  得到独立的前向图和独立的反向图
    ▼
post-grad 之后（两张图各执行一次）：最终优化的图
    │
    ▼
交给 GraphLowering.run()
```

**原始的 FX 图。** 它是一张 Python 计算图，节点有 `call_function`、`call_method`、`call_module`、`get_attr` 四种类型，混在一起。图里有原地修改（in-place 操作、带别名的 view），参数没有规范化（有各种 Python 原生的参数类型），还存在冗余操作。这时前向图和反向图没有分离。

**pre-grad 之后。** 图上的变化如下：

| 变化 | 内容 |
|---|---|
| 减少 | numpy 兼容操作换成了 torch 的标准操作 |
| 减少 | conv 加 bn 换成了单个融合的 conv，权重已经折叠 |
| 增加 | `native_layer_norm`，替代手写的 normalization |
| 规范化 | split、cat、stack、unbind 操作 |
| 减少 | 冗余的 reshape、permute 操作，可以合并的 cat、permute 被消除或者合并 |

这个阶段结束时，算子全部使用 ATen 的标准表示，图已经经过 ShapeProp 的传播，但前向图和反向图还没有分离。

**joint-graph 之后。** 图上的变化如下：

| 变化 | 内容 |
|---|---|
| 减少 | 手写的 attention 换成了 SDPA（28 种模式），节点数大幅减少 |
| 减少 | 成对的冗余 view、permute 被消除 |
| 减少 | batch 等于 1 的 `bmm` 换成了 `mm` |
| 增加 | pad_mm 优化之后的 matmul |
| 增加 | 自动分块（auto_chunker）产生的计算，仅在启用时 |

这个阶段结束时，最大粒度的跨前向、跨反向优化已经完成。图里的 SDPA 节点在运行时可以调用 Flash Attention 或 Memory Efficient Attention，ATen IR 已经规范化。

**AOTAutograd 分离。** 联合图被分成独立的前向图和独立的反向图。min-cut 算法决定哪些中间值保留下来、哪些重新计算。之后两张图各自独立优化。

**post-grad 之后。** 前向图和反向图各执行一遍，图上的变化如下：

| 变化 | 内容 |
|---|---|
| 减少 | 死代码节点 |
| 减少 | no-op 操作节点 |
| 减少 | 冗余的 split/cat 模式 |
| 增加 | in-place 操作（out-of-place 操作转换成 in-place） |
| 增加 | 通信融合：DDP 的 allreduce，FSDP 的 all_gather 和 reduce_scatter |

这个阶段结束时，节点的列表得到精简，目的是让 kernel launch 的数量最少；转换成 in-place 的操作带有标记。

**最终的 FX GraphModule。** 与原始的图相比，它新增了 SDPA 节点（替换了手写的 attention）和融合后的 conv-bn 节点；冗余的 view、permute、cat 节点以及死代码、no-op 操作减少了；所有算子使用 ATen 的标准表示；前向图和反向图已经分离。它接下来进入 lowering 阶段。

上面各阶段里有三个主要的转变。前两个是 6.8 节和 6.9 节讲的 attention 换成 SDPA、Conv 加 BN 换成融合的 Conv。第三个是冗余操作的消除，例如连续的 view 和 reshape 合并成一个：

```text
原始：                           优化后：
view(x, shape1)                 reshape(x, final_shape)
  │
  ▼
view(x, shape2)  ← 无效操作
  │
  ▼
reshape(x, final_shape)
```

### 每项优化在管线中的价值

| 优化 | 阶段 | 价值 |
|------|------|------|
| Conv-BN 融合 | pre-grad | 推理加速 10-30%（消除 BN 计算） |
| Attention 融合 | joint-graph | 加速的最大来源，Flash Attention 比朴素实现快 3-5 倍 |
| 冗余 view/permute 消除 | joint-graph | 减少内存操作和 kernel launch |
| 组批融合 | pre-grad、post-grad | 提高 GPU 利用率 |
| in-place 转换 | post-grad | 减少内存分配 10-30% |
| 死代码消除 | post-grad | 消除不必要的计算 |
| 算子分解 | 贯穿全流程 | 为后续的融合创造条件 |

表里的百分比和倍数是骨架分析原文给出的数字，原文没有说明它们的测量条件。

## 6.14 观察这些优化

这些代码示例都没有经过运行验证。

### 用日志看 pass 的执行

打开 `fusion` 类别的日志，可以看到三个阶段的 pass 执行的情况：

```python
import logging
import torch

# 开启 FX Pass 相关日志
torch._logging.set_logs(
    fusion=logging.DEBUG,
    post_grad_graph=False,     # 打开后可以看到优化后的图
)

@torch.compile(mode="default")
def model(x, w):
    return torch.relu(x @ w)

x = torch.randn(32, 64, device="cpu")
w = torch.randn(64, 128, device="cpu")
result = model(x, w)
```

日志里要看的几件事：`[pre_grad_passes]`、`[joint_graph_passes]`、`[post_grad_passes]` 的输出；每个阶段替换了多少节点；图里哪些节点被添加、删除、替换。把 `post_grad_graph` 打开可以看到优化之后的图。

与本章内容对应的几个观察点如下：

| 观察点 | 位置 | 能看到什么 |
|---|---|---|
| `PatternMatcherPass.apply()` | `pattern_matcher.py` 第 2109 行 | `self.patterns` 里注册了哪些模式，候选节点 `nodes` |
| `entry.pattern.match(node)` | `pattern_matcher.py` 第 2124 行 | 步入 `PatternExpr._match()`，看递归匹配的过程 |
| `entry.apply(m, graph, node)` | `pattern_matcher.py` 第 2139 行 | 替换怎样执行，替换前后图的变化 |
| `_sfdp_init()` | `fuse_attention.py` 第 1368 行 | 28 个 SDPA 模式怎样注册 |
| Conv-BN 融合 | `efficient_conv_bn_eval.py` 第 137 行 | 折叠的过程，以及 `running_mean`、`running_var`、`weight`、`bias` 的值 |

在 `entry.pattern.match(node)` 处可以留意 `self.patterns` 的键是 `(op, target)` 元组，以及 `Match` 和 `FailedMatch` 怎样区分匹配的成败。在 `entry.apply(m, graph, node)` 处可以看到，替换之后原节点的 `_erased` 属性变为 `True`。

`TORCH_LOGS` 各个类别的用法、把日志输出到文件的开关，以及按编译阶段整理的完整断点表和逐步的调试路线，见 [18-动手调试](18-动手调试-日志-断点与观察点.md)。

### 观察 kernel 级 CSE

```python
import torch
import torch._inductor.config as config

# 确保 pattern matcher 启用
config.pattern_matcher = True

@torch.compile
def model(x, y):
    # 两个相同的加法，理想情况下应被 CSE 合并
    a = x + y
    b = x + y  # 冗余计算
    return a * b

x = torch.randn(4, 4)
y = torch.randn(4, 4)
result = model(x, y)
print("CSE demo result shape:", result.shape)
# 预期输出: CSE demo result shape: torch.Size([4, 4])
```

这个模型就是 6.2 节的例子 `t1 = a + b`、`t2 = a + b`、`t3 = t1 * t2`。脚本本身只打印结果的形状，示例要观察的现象写在注释里：两个相同的加法应当被 CSE 合并。

### 观察常量折叠

```python
import torch

@torch.compile
def model(x):
    # 这些值在编译时完全可以确定
    const_a = torch.tensor([1.0, 2.0, 3.0])
    const_b = torch.tensor([4.0, 5.0, 6.0])
    const_sum = const_a + const_b  # 应该在编译时被折叠
    return x + const_sum

x = torch.randn(3)
result = model(x)
print("Constant folding result:", result)
# 预期输出: tensor([6.0341, 8.1234, 10.5678]) (x + [5.0, 7.0, 9.0])
```

`const_a + const_b` 的两个输入在编译时都是已知的，它应当被折叠成常量 `[5.0, 7.0, 9.0]`，于是运行时只需要计算 `x + [5.0, 7.0, 9.0]`。

### 观察死代码消除

```python
import torch

@torch.compile
def model(x):
    # dead_value 的结果从未被使用，应被 DCE 移除
    dead_value = x * 123.456  # 死代码
    useful_value = x + 1.0    # 有用代码
    return useful_value

x = torch.randn(4)
result = model(x)
print("DCE demo result:", result)
# 预期输出: DCE demo result: tensor([1.xxxx, 1.xxxx, 1.xxxx, 1.xxxx])
# Inductor 编译产物中应不包含 dead_value 的计算
```

`dead_value` 从未被使用，Inductor 的编译产物里应当不包含 `x * 123.456` 这个计算。

### 观察分解

```python
import torch

@torch.compile(mode="default")
def test_decomp(x):
    return torch.log2(x)  # 应该被分解为 log(x) * (1/ln(2))

x = torch.randn(4, 4)
result = test_decomp(x)

# 用 TORCH_LOGS 查看分解
# TORCH_LOGS="graph" python script.py
```

用环境变量 `TORCH_LOGS="graph"` 运行这个脚本，可以在编译日志里看到图。要确认三件事：`log2` 有没有被分解成 `log` 加 `mul`；分解出来的两个操作有没有在后面被融合进同一个 kernel；以及 `decomposition.py` 里 `log2` 的分解规则是不是 6.10 节的那一条。

## 6.15 小结

- FX 图级优化在 lowering 之前进行，输入是 Dynamo 产出的 FX 图，输出是优化后的 FX 图。它要解决的是 Dynamo 机械追踪带来的四类问题：冗余计算、低效模式、无意义的操作链和规范化差异。
- CSE、DCE、常量折叠、代数化简这些经典优化在 Inductor 里都有实现，但形式和教材不同。FX 图上的 CSE 靠模式替换引起的节点重定向加 DCE 来完成；DCE 用 `torch.fx.Graph.eliminate_dead_code()`；常量折叠用继承 `torch.fx.Interpreter` 的 `ConstantFolder`，单遍求值，不做迭代数据流分析；代数化简靠 `remove_no_ops` 和 `noop_registry` 里的规则。
- 优化分布在 pre-grad、joint-graph、post-grad 三个阶段，分别面对三种 IR：未功能化的原始 IR、前向加反向的联合图、拆开的前向图和反向图。pre-grad 能看到 nn.Module 的语义，但写 pass 最难；post-grad 的 IR 最规范，写 pass 最安全。
- 模式匹配引擎以 `PatternMatcherPass` 为单位组织模式，按 `(op, target)` 索引，按逆拓扑序遍历候选节点，用 `MatchContext` 支持 DAG 形式的模式。注册方式有 `register_replacement()`、`register_graph_pattern()` 和 IR 级的 `register_lowering_pattern()` 三种。模式通过 `init_once_fakemode` 懒加载注册，SDPA 的模式另外有预编译的版本。
- 分解把算子拆细，模式匹配再把碎片组合成高效的形式，两者要配合使用。分解函数返回 `NotImplemented` 表示这个分解不适用；同一个算子不能同时有分解和 lowering。
- pass 的执行顺序维持着两个不变量：post-grad 之前的图保持函数式，`reinplace_inplaceable_ops` 最后执行。

## 参考资料

- PyTorch 2 论文（ASPLOS 2024）：*PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*，Section 4.2（Decomposition）。[ACM DL](https://dl.acm.org/doi/10.1145/3620665.3640366)，[PDF](https://docs.pytorch.org/assets/pytorch2-2.pdf)。
- TorchInductor 设计帖：[dev-discuss.pytorch.org/t/torchinductor](https://dev-discuss.pytorch.org/t/torchinductor-a-pytorch-native-compiler-with-define-by-run-ir-and-symbolic-shapes/747)。
- *Efficient ConvBN Blocks for Transfer Learning and Beyond*，arXiv:2305.11624。
- PyTorch SDPA 文档：[torch.nn.functional.scaled_dot_product_attention](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)。
- *Engineering a Compiler*，Cooper & Torczon，第 8 章 Introduction to Optimization（本章还参考了第 9 章 Loop Optimizations 和第 10 章 Instruction Selection）。
- *Compilers: Principles, Techniques, and Tools*（Dragon Book），Aho 等，第 9 章 Machine-Independent Optimizations。
- *Advanced Compiler Design and Implementation*，Muchnick，第 12 章 Introduction to Global Optimizations。
- PyTorch Inductor 源码 `torch/_inductor/pattern_matcher.py` 中的模块文档字符串。
- FX Passes README：`torch/_inductor/fx_passes/README.md`，其中有关于 mutation 不变量的讨论。

