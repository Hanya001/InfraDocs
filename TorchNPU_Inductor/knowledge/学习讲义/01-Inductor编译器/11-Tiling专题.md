# 11 Tiling 专题

若干算子被融合进同一个 kernel 之后，编译器还要决定这个 kernel 内部怎样组织计算：迭代域切成多大的块，这些块怎样分配给并行的 program，每个 program 怎样算出它所负责元素的地址。这就是本章要讲的分块（tiling）。它在流水线里的位置是：节点级的融合决策已经做出，哪些算子进入同一个 kernel 已经确定（融合策略见 [09-融合策略与调度](09-融合策略与调度.md)）；分块系统接着为这个融合 kernel 决定遍历和寻址的方案，把方案记录在 `SIMDKernel` 的一组数据结构里，最后由代码生成把这些数据结构翻译成 Triton kernel 里的循环、`tl.arange` 和索引计算。kernel 代码生成的整体结构见 [14-Kernel代码生成](14-Kernel代码生成.md)，本章只讲其中和分块有关的部分。

本章的源码位置和行号来自 PyTorch 2.13.0 + torch_npu 2.13.0 triton_experimental，在 Ascend NPU 上运行；文中数据结构的取值都是实际运行时导出的结果。源码引用分两处。`torch/_inductor/` 下是上游 Inductor，是 GPU 的参考实现，NPU 后端继承了其中大部分；下文用 `simd.py:258` 这样的形式引用它，其中 `simd.py` 和 `triton.py` 位于 `torch/_inductor/codegen/` 目录。`torch_npu/_inductor/triton_experimental/codegen/` 下是 NPU 的 override（对上游函数的覆盖实现），走线性化（linearize）和 group-dispatch 路径，会绕过上游的一部分代码生成函数；凡是被绕过的上游函数，文中都写明由 NPU 的哪个函数取代。

本章用两个例子贯穿。规约（reduction）实例 `out = randn(256, 4096).sum(-1)` 是主线，从决策到代码生成的每一步都给出数据结构的取值。非连续实例是逐元素（pointwise）计算 `out = big[::2, :]`，其中 `big = randn(32768, 8)`。它的输入是视图 `big[::2, :]`，shape 为 `(16384, 8)`，strides 为 `(16, 1)`；输出 `out` 是同样形状的连续张量。这个实例用来对照：输入不连续，两维无法合并成一条轴。

## 11.1 分块要解决的问题和目标

若干算子被融合进同一个 kernel（下文称融合 kernel）之后，它的输出在逻辑上是一个“对每个元素计算一次”的循环，理想情况下 kernel 可以写成 `for i in range(numel): out[i] = …`。硬件有三方面的限制，使这种写法不能直接实现。

第一，并行执行单元的数量有限。GPU 的 SM、NPU 的 Vector Core 都是几十个的量级，不可能为 `numel` 个元素各开一个执行单元，只能把这些元素分摊到有限多个 program 上。第二，每个 program 能用的寄存器和 Unified Buffer 有限，一个 program 一次只能“看见”有限多个元素，也就是一个 block size 所对应的那一部分，放不下整个迭代域。第三，规约还需要在 program 内部或者跨 program 做累加。

分块（tiling）就是把迭代域划分成若干块（block，也叫 tile），每一块由一个 program 处理：

```
   迭代域                                          例 [0, 8192)
   ┌─────────────────────────────────────┐
   │ 0   1   2   3 ...        numel-1    │      理想：一次遍历全部
   └─────────────────────────────────────┘
            │  tiling: 按 block_size 切
            ▼
   ┌────────┬────────┬────────┬────────┐
   │ block0 │ block1 │ block2 │  ...   │     每个 block = 一个 program
   │ 0..B-1 │ B..2B-1│2B..3B-1│        │     program 内：tl.arange(0,B) 看见本块
   └────────┴────────┴────────┴────────┘
      pid=0    pid=1    pid=2    ...          跨 block：tl.program_id(pid) 并行
```

图中每个 block 交给一个 program：program 内部用 `tl.arange(0, B)` 看到自己这一块里的元素，不同的 block 之间靠 `tl.program_id` 并行。所以分块回答的是两个由硬件事实决定的问题。一是“切成多大的块”，即 block size，它受寄存器和 Unified Buffer 的约束。二是“用多少个 program、它们怎样分工”，即 grid，它受并行单元数量的约束。

上图把迭代域画成一条扁平的 `[0, numel)`，这是简化的画法。迭代域在数学上并不是一条线，而是一个有结构的空间。“切块”切的到底是什么、切完之后 program 内部怎样定位到一个具体的内存位置，都要回到这个结构上才能讲清楚。

## 11.2 迭代域的数学结构

`[0, numel)` 是迭代域的扁平视图。要真正理解分块，包括一个 kernel 为什么有这样的 rank、为什么有些轴合并了而有些没有、地址表达式为什么是生成的那个样子，需要先看清一个 kernel 里涉及哪些坐标系，以及它们之间怎样用线性映射连接。

### 三个线性空间

一个 Triton kernel 运行时，有三个性质不同的“坐标系”同时工作。它们各自是线性的：维数有限，每个维度是一段半开区间 `[0, size)`，索引靠整数加法。三者两两之间用线性映射连接：迭代空间先经 entry 分解得到各张量坐标系的坐标，再经 strides 仿射映射到内存。entry 是把迭代空间的坐标拆成各维分量的一个数位，精确定义放在后面的“混合进制”一节，这里先知道它承担坐标系之间翻译的角色即可。

```
  迭代空间（kernel 的格子）            张量空间（每个 tensor 的坐标系）
  ┌──────────────────┐                 ┌────────────────────────────────────┐
  │ program_id 坐标  │                 │  T_A: 形状(d₀_A,…,dₙ_A)            │
  │ + tl.arange 坐标 │    ──┬──►       │  T_B: 形状(d₀_B,…,dₙ_B)            │
  │ = 格点 坐标      │      │          │  各自有各自的维数、各自 strides    │
  └──────────────────┘      │          └─────────────────┬──────────────────┘
                            │                            │
                            │  entry 分解                │ strides 仿射
                            │  (混合进制)                │ Σ coordₖ · strideₖ
                            ▼                            ▼
                         ┌──────────────────────────────────────────────┐
                         │  内存空间：一条 1D 长线                      │
                         │  offset ∈ [0, byte_len)                      │
                         │  没有轴概念——所有 tensor 都落脚到这里        │
                         │  同一个字节可能被不同 tensor 的不同坐标命名  │
                         └──────────────────────────────────────────────┘
```

**空间 1：迭代空间**（kernel 的“格子”，记作 `I_kern`）。这是 kernel 自己选定的覆盖方案。kernel 启动一个多维 grid，每个 program 由它的 `program_id` 坐标标识，program 内部再用 `tl.arange` 铺开一组坐标。把 `program_id` 坐标和所有 `tl.arange` 坐标合在一起，得到一个有限的笛卡尔积 `I_kern = [0,d₀)×…×[0,d_{r-1})`，这是 kernel 用来安排工作的迭代坐标格子。r 是 kernel 的 rank，`|I_kern|` 是格点总数。`I_kern` 的维数 r 正是分块要决定的量。

`I_kern` 和下面要定义的张量坐标空间 `I_T` 是两个不同的数学对象，即使两者的形状碰巧相同，例如某些逐元素计算里 `I_kern` 恰好和张量的形状一致。`I_kern` 是 kernel 自己选的格子，`I_T` 是张量自己的坐标系。kernel 为什么需要自己的格子、这个格子怎样从各张量的 `I_T` 定出来，在下一小节讲。

本章把 `I_kern` 这个格子里的一个格点（lattice point）称为一个“工位”，也就是一个具体的坐标 `p ∈ I_kern`，kernel 在这个坐标位置上对一个元素做 compute、load 或 store。并不是每个工位都在做计算，有些工位可能被 mask 挡掉，或者因为超出 numel 边界而无效；但 kernel 能访问到的每一个元素位置都落在某个工位上，所有工位合起来覆盖了这个 kernel 要处理的全部元素位置。

有了 kernel 自己的格子，再看各个张量自己的坐标空间。张量 `T` 的形状为 `(d₀, d₁, …, d_{n-1})`，它的本征坐标空间记作 `I_T`（区别于 `I_kern`），同样是一个有限的笛卡尔积：

```
I_T   = [0,d₀) × [0,d₁) × … × [0,d_{n-1})          （张量 T 自己的坐标空间）
|I_T| = numel = d₀·d₁·…·d_{n-1}
naive rank(I_T) = n                   ← n 个自由坐标，朴素地就是 n 层循环
```

`I_T` 是张量 T 的“本征视角”。它不直接决定 kernel 怎样写循环、怎样划分 program，那是 `I_kern` 的事。`I_kern` 和 `I_T` 的关系有三种可能。连续的逐元素计算里，两者形状恰好一致。规约里 `I_kern` 比 `I_T` 多一维：输出 `I_out=[0,256)`，而 `I_kern=[0,256)×[0,4096)` 含规约轴。输入非连续时，`I_kern` 的同一维跨着 `I_T` 的两条轴：`I_T` 的 `(16384,8)` 两轴被压进 `I_kern` 的一条 x-root（以 `x` 为前缀的那棵 root），由两个 entry 分拆。两个空间之间的翻译由 entry 完成。

例如 `(256,4096).sum(-1)` 的输入张量迭代域 `I_T = [0,256) × [0,4096)`，naive rank 为 2，numel = 256·4096。

**空间 2：张量空间**（每个张量的“本征坐标系”，记作 `S_T`）。张量空间描述的是张量 T 自己的坐标：横轴纵轴各有多少格、沿哪条轴走一格跳几个字节。`I_T` 是它的坐标集合，strides 是附在坐标上的信息。各个张量互不共享坐标系：形状不同的两个张量 `T_A` 和 `T_B`，它们的逻辑轴 `(i₀,i₁,…)` 各自独立。张量空间不需要和迭代空间对齐，同一个 kernel 里可以处理形状完全不同的张量，例如一个逐元素 kernel 里 output 是 `(16384,)`、weight 是 `(16384,1)`、input 是 `(16384,8)`。这正是 entry 要做的事：把迭代格点的坐标翻译成各张量自己坐标系里的坐标。

**空间 3：内存空间**（一维仿射直线）。内存空间是一维的，没有坐标轴，只有地址偏移。所有张量的所有元素最终都落在这里，一个张量是“内存的一块区域加一个坐标命名系统”。不同的张量、不同的 strides，只是对同一段一维内存的不同线性参数化。同一个物理元素可能同时出现在两个张量的参数化里，这是原地修改（in-place）、别名（alias）或视图（view）的情况；它不是两个元素，而是同一个点被两套坐标系命名。

建立直观印象的办法是把内存看成一条直线，每个张量对应直线上的一段，strides 相当于这段内存上的采样间隔。两个内存区间重叠的张量，等于对同一段直线做了两种采样：左边张量的坐标 (3,0) 和右边张量的坐标 (0,1) 可能指向同一个地址，因为两者的 strides 不同，坐标系也不一样。kernel 的迭代空间是“这次计算要用到的格子”，它先按 entry 翻译成每个张量坐标系里的坐标，再由 strides 映射到直线上的地址。

### 融合 kernel 的共享几何：kernel 的 rank 从哪里来

上一小节说清了三个空间。接下来回答一个问题：当 N 个张量（形状可能不同、strides 也可能不同）被融合进同一个 kernel 时，kernel 的迭代空间 `I_kern` 是什么，它怎样从这些张量的 `{I_T, S_T}` 决定出来，kernel 的 rank 在几何上意味着什么。

**每个张量在迭代空间上定义一个坐标系。** kernel 不是对每个张量单独遍历，而是走同一个格子。在这个格子 `I_kern` 上，kernel 为每个迭代坐标 `p ∈ I_kern` 规定一个地址公式：

```
addr_T(p) = base_T + Σₖ coords_T_ₖ(p) · stride_T_ₖ
```

其中 `coords_T(p)` 是坐标转换，也就是 entry，负责把迭代格点 `p` 翻译成张量 `T` 自己的坐标。于是三个空间连成一条链：

```
I_kern  ──entry分解──►  S_T  ──strides仿射──► 内存（1D 直线）
```

同一个迭代格点 `p`，经过不同张量的 entry 翻译和 strides 仿射，映射到一维内存的不同地址；如果两组仿射恰好相等，也会映射到同一地址。

**调度器求“覆盖多面体”。** 融合 kernel 里有多个张量。调度器的工作是找到最小的超矩形 `I_kern`，使得对于每个参与融合的张量 `T`，`I_kern` 的坐标能通过某种重新排列或拆开，一对一遍历 `T` 需要的每一个元素坐标。这里的调度器指 `simplify_and_reorder`（`ir.py` + `sizevars.py`），它作用在融合结果之上，决定的是一个 kernel 内部按什么格子遍历；节点之间怎样融合见第 09 章。每个张量 `T` 的 `_sizes` 列表（`simplify_and_reorder` 产出的、每条循环维一个长度）定义了该张量在这个 kernel 的迭代格子上需要几条独立的轴，数目等于它没有被合并掉的张量轴数，同时给出每条轴的宽度（size）。把所有张量的 `_sizes` 按 prefix 分组对齐后取并集，就得到 kernel 的覆盖多面体 `I_kern`。prefix 是一组循环维共用的名字前缀，例如 X / R / Y，对应存活维的 `x`、规约维的 `r0_` 这类名字。同一个 prefix 下共用一套长度序列，不同张量在这个 prefix 下的 rank 可能不同，但代码生成期间 kernel 的 `set_ranges` 用的是同一个序列，调度器保证这种一致性。

**kernel 的 rank 的几何含义和代数含义。** 几何上，rank 就是 `dim(I_kern)`，即覆盖超矩形有几条正交边；它表示需要多少个独立的、互不化简的坐标才能唯一确定 `I_kern` 里的一个格点（一个工位），也就是 kernel 迭代格子真实的独立方向数。代数上，kernel 的 rank 等于所有分到该 prefix 的、size>1 的、并且无法被连续合并掉的张量轴数（见本节后面的 rank 公式）；它是 `I_kern` 作为自由 `Z`-模（整数加法群上的自由模）的秩，即 `I_kern` 里按整数线性组合线性无关的迭代方向的条数。

对应到生成的 Triton kernel，rank 就是独立循环变量的层数，即 `for` 的层数加上 `tl.arange` 覆盖的独立方向的条数。规约实例的 kernel 有 2 层独立变量：x0 由 grid 并行覆盖，r0_1 由 `for` 循环覆盖，所以 rank 为 2。一条 rank 为 1 的单纯逐元素 kernel（连续情况下所有轴全部合并）在生成的代码里只有一层 `xoffset + tl.arange`。

rank 的几何意义，也就是“坍缩”的含义，在“连续合并”一小节讨论。在此之前，先建立一条事实：从任何坐标都能在一维内存直线上算出地址。

### 物理内存是一维的：张量 = buffer + 仿射映射

不管张量几维，DRAM 和 buffer 永远是一段一维的字节数组。一个 N 维张量本质上是

```
张量  =  一段 1D 连续内存（base 起）
       + 一个仿射映射  (i₀,…,i_{n-1})  ↦  offset = Σₖ iₖ · strideₖ
```

stride 是这个仿射映射的系数。所以 N 维的逻辑坐标落到内存上永远是一个一维的整数偏移。这条事实决定了分块的最后一步：不管迭代域有几维、块切成什么形状，program 内算出的每个元素地址最终都要收敛到一个一维 offset。

### 坍缩：rank 的代数化简与几何条件

上一小节说明了 kernel 的迭代空间是一个覆盖多面体，它的朴素维数等于所有参与张量的所有轴的初始维数（去掉 size-1 的轴之后）。Inductor 不会按这个朴素维数枚举 `I_kern` 的全部格点，而是对 `I_kern` 做一串代数化简，尽量降低独立迭代方向的数目，也就是 rank；这个过程称为坍缩。坍缩后每条保留下来的迭代方向就是一个 entry，所以 entry 的数量等于 rank。降低 rank 的操作只有三种，其中唯一需要几何条件的是第三种。

#### 规约划分：直积分解，把轴分到不同子空间

对 `T.sum(dim=k)`，索引集按“是否被消去”正交分裂：

```
I = I_iter × I_reduce,    I_iter = ∏_{j≠k}[0,d_j)（存活/输出轴 → X-root）
                          I_reduce = [0,d_k)      （规约轴 → R-root）
```

规约轴和非规约轴不相交，并且并起来覆盖全部轴，所以这是集合的直积分解，`rank(I) = rank(I_iter) + rank(I_reduce)`。它不降低总的 rank，只是把 rank 切分到不同的 root：存活的输出轴归入 X-root，规约轴归入 R-root。几何上这是积空间的一个直和分解，不需要任何条件，完全由算子语义决定，也就是由哪个轴被 `sum` 消掉决定。

#### 去掉 size-1 的轴：商掉单点空间

`dₖ = 1` 时 `[0,1) = {0}` 是单点空间（积空间的终端元），`A × {0} ≅ A`，乘上它不增加任何自由度。所以

```
rank_effective = #{ k : dₖ > 1 }        ← size-1 轴直接删除，不计入 rank
```

广播维就是这样消失的：多一个 broadcast 轴不会多一个 entry。几何上这是点的退化：单点集合不贡献维数，也不需要任何条件，永远可以去掉。

#### 连续合并：平坦同构坍缩，唯一需要几何条件的“两维合一”

这是整个坍缩过程里唯一需要几何条件的操作。两个相邻的维，外维 a、内维 b，size 为 `(s_a, s_b)`，stride 为 `(δ_a, δ_b)`。合并成立当且仅当

```
δ_a = δ_b · s_b          （外维 stride = 内维 stride × 内维 size，即存储上连续）
且对核内所有共享这两维的 buffer 都成立（sound test）
```

此时偏移 `i_a·δ_a + i_b·δ_b = δ_b·(i_a·s_b + i_b)`，括号里的 `(i_a·s_b + i_b) ∈ [0, s_a·s_b)` 是一个单一的平坦坐标，于是

```
[0,s_a) × [0,s_b)  ≅  [0, s_a·s_b)     ← 两维坍缩成一维，rank −1
```

stride 条件为什么等价于存储连续，可以这样看。迭代空间里取一个 2D 的矩形区域 `(a,b) ∈ [0,s_a)×[0,s_b)`，它是一张格子网。每个张量用一个线性映射（strides 仿射）把这张 2D 格子网投影到一维内存直线上。当 `δ_a = δ_b·s_b` 时，沿 a 走一格相当于沿 b 走 `s_b` 格，a 方向上相邻的两个格点在内存直线上中间没有空洞，整个矩形的像是一段连通的区间 `[0, s_a·s_b·δ_b)`。这时 2D 格子网在一维直线上构成一段密集的均匀采样，a 轴和 b 轴在直线上分不开，可以用单一的均匀步长 `δ_b` 覆盖全部 `s_a·s_b` 个点。

当 `δ_a ≠ δ_b·s_b` 时，a 方向的步长不等于“沿 b 方向走完一行、再回到 a 的下一行”所对应的内存偏移，a 方向上相邻的格点在内存直线上中间有空洞，整个 2D 矩形的像在一维直线上是间断的。a 轴和 b 轴在内存上分得开：a 的步长不等于 b 的步长乘 `s_b`，它们定义了不同的采样方向。因此不能合成“一个坐标加一个 stride”，必须保留两个独立的坐标，也就是两个 entry。

两种情形的差别还可以从另一个角度看。连续时，直线上是一串等距紧密排列的偏移，从这串偏移本身看不出它们原来分成几行几列，两个轴的信息合成了一维。非连续时，行与行之间有空缺，仅凭一维上的位置无法还原一个点原来的行号和列号，必须同时记住行号和列号两个坐标，才能定位它在矩形里的位置。

用非连续实例验证：输入视图 `randn(32768,8)[::2,:]` 的 shape 是 `(16384,8)`，strides 是 `(16,1)`。外维 stride 为 16，内维 stride 为 1，内维 size 为 8，`δ_外=16 ≠ 1·8=8`，不连续，合并被 stride 条件挡住，rank 保持 2，需要 2 个 entry。

**非连续为什么一定不能合并。** 合并两维，是让它们共享一个坐标和一个 stride；而一个 entry 只能携带一个均匀的 stride。两维只有在连续时才能合成一个平坦下标、共用一个 stride，从而共享一个 entry。非连续的两维需要不同的 stride，一个 entry 装不下两个 stride，必须拆成两个 entry。这就是“只要不满足 size-1 和连续合并两个条件，两维就无法坍缩”的根本原因，它直接来自“物理内存是一维的”一节的事实：地址是仿射映射，每个 entry 对应求和式里的一项。

需要注意，非连续实例里 `δ_外=16 ≠ 1·8` 导致不能合并，这是数学事实，与后端无关。NPU 上 `should_merge_loops=False` 还会额外抑制合并，连连续的两维也不合并，那是后端策略，不是数学。

**rank 公式**：

```
rank(root) = (#分到该 root 且 size>1 的轴数)  −  (#该 root 内完成的连续合并数)
```

一棵 root 的 rank 等于它的 entry 数。公式里的 root 在讲数据结构的一节正式定义，这里只需知道：经过规约划分后，迭代域被切分成若干子空间（X-root、R-root 等），每个子空间独立坍缩。

### 混合进制：rank 为 r 的子空间的规范型

rank 为 r 的一棵 root，它的平坦索引 `idx ∈ [0, numel)` 被唯一地分解成 r 个数位，也就是混合进制（mixed-radix）表示：

```
idx  ↔  (c₀, c₁, …, c_{r-1}),    cₖ ∈ [0, ℓₖ),    ∏ ℓₖ = numel

c₀      = idx mod ℓ₀                                   ← 最内位（快维）
c₁      = (idx // ℓ₀)            mod ℓ₁
c₂      = (idx // ℓ₀ℓ₁)          mod ℓ₂
…
c_{r-1} = idx // (ℓ₀·…·ℓ_{r-2})                       ← 最外位（慢维）
```

这是 `[0,numel)` 和积空间 `∏[0,ℓₖ)` 之间的标准同构。每个数位恰好对应一个 entry：

| 属性 | 取值 | 数学含义 |
|---|---|---|
| 基数 | `ℓₖ` | 这一位的基数（radix），即本层循环的长度 |
| 权重 | `∏_{j<k} ℓ_j` | 这一位的权重，即所有更内层的 length 之积 |
| 坐标 | `FloorDiv(idx, divisor)` 或 `ModularIndexing(idx, divisor, ℓₖ)` | 取这一位的坐标 |

entry、数位、迭代方向、子空间的轴指的是同一个对象：一个 entry 就是一个数位，一个数位就是一条迭代方向，也就是子空间的一条轴；rank 等于数位个数，也等于 entry 个数。Inductor 里 `lookup(divisor, length)`（`simd.py:258`）是执行这个同构、按需创建 entry 的唯一入口。

**合并与分裂互为逆映射。** 这一事实把连续合并和本小节连在一起。合并发生在 simplify 里：`(i_a, i_b) ↦ i_a·s_b + i_b`，2 条轴变成 1 条轴，rank 减 1。分裂发生在 lookup 里：`idx ↦ (idx // s_b, idx % s_b)`，1 条轴变回 2 个坐标。lookup 用的 `divisor = s_b` 就是“更内层 length 之积”，它正是合并时内维的 size；即使实际没有发生合并，“divisor 等于更内层 length 之积”也恒成立。所以“一棵 root 有几个 entry”的最终答案是：simplify 的连续合并走了多远，rank 就降到多低；降不下去、剩下几条独立方向，lookup 就把它们分裂成几个 entry。

**权重不等于数据 stride。** entry 的权重（divisor）是混合进制意义下的权重，即内层 length 之积，它不是数据 stride，两者只是恰好都出现在地址公式里。非连续实例可以说明这一点：慢维 entry 的 `divisor=8`（等于快维的 length），但它在输入地址里的系数是 `16`，即 `[::2]` 带来的真实 stride，`8 ≠ 16`。

**地址收束。** r 个 entry 是 r 个坐标分量，最终地址把它们按各自的数据 stride 加权求和，收敛到一个一维偏移：

```
offset = Σₖ entryₖ · (该维 data stride)
```

### 坍缩的流程

把三种操作按执行顺序排开，就是下面的流程。其中 ① 是规约划分，② 是去掉 size-1 的轴，③ 是重排，④ 是连续合并。

```
                 ┌──────────────────────────────────────────────────┐
  naive 迭代域   │  I = [0,d₀) × [0,d₁) × … × [0,d_{n-1})           │
  rank = n      │  numel = ∏ dₖ                                     │
                 └──────────────────────────────────────────────────┘
                                   │
                                   ▼  ① 规约划分（直积分解）
                                       每维判 iter / reduce → 分到 X-root / R-root
                                       【不降低 rank，只把 rank 切分到不同 root】
                                   │
                                   ▼  ② 丢 size-1（商掉单点空间，[0,1)={0}，A×{0}≅A）
                                       dₖ==1 的维直接删除
                                       【rank −= #singletons】
                                   │
                                   ▼  ③ 重排（把连续相邻维挪到一起）
                                   │
                                   ▼  ④ 连续合并（平坦同构坍缩）  ← 唯一的“两维合一”机会
                                       对每对相邻 (a外, b内)，逐 buffer 测：
                                          δ_a == δ_b · s_b  且  sound？
                                            是 → [0,s_a)×[0,s_b) ≅ [0,s_a·s_b)，rank−1
                                            否 → 保留两维（各成一个 entry）
                                       【rank −= #成功合并】
                                   │
                                   ▼
                 ┌──────────────────────────────────────────────────┐
  坍缩后         │  每 root rank r  →  r 个 entry（混合进制数位）   │
                 │  地址 = Σ entryₖ · strideₖ  →  1D 物理偏移       │
                 └──────────────────────────────────────────────────┘
```

四步的作用如下。② 和 ④ 降低 rank：② 去掉 size-1 的轴，④ 做连续合并。③ 只是重排，让相邻的维满足合并需要的位置条件，本身不降低 rank。① 不降低总的 rank，只是把 rank 分到不同的 root。四步走完，剩下几条独立方向，就有几个 entry。

**用非连续实例走一遍。** 它不连续，坍缩不动，最后得到 2 个 entry：

```
in  = randn(32768,8)[::2,:]    shape (16384,8)    strides (16,1)    pointwise

naive:  I = [0,16384) × [0,8)                              rank 2
  ① 无 reduction → 两维都进 X-root
  ② 无 size-1
  ③ (16384外, 8内) 已相邻
  ④ δ_外=16,  δ_内·s_内 = 1·8 = 8  ≠ 16  → 不连续 → 不合并
▼
坍缩后: X-root rank 2  →  2 entries
   entry 快维: ℓ=8,    divisor=1,  c = idx mod 8        ← 低位
   entry 慢维: ℓ=16384, divisor=8,  c = idx // 8        ← 高位
   地址 = 快维·1 + 慢维·16  →  1D 偏移   （16 = [::2] 的真实 stride）
```

**对照连续的情况。** `T = randn(16384,8)` 的 strides 是 `(8,1)`，naive rank 为 2，第 ④ 步 `δ_外=8 = 1·8`，连续，于是合并 `[0,16384)×[0,8) ≅ [0,131072)`，rank 降为 1，只有 1 个 entry。这是 GPU 上的结果；NPU 因为 `should_merge_loops=False`，仍然保持 2 个 entry。

## 11.3 Inductor 的分块系统

到这里，数学模型已经建立：迭代空间、张量空间、内存空间三个坐标系的链式映射，融合多面体的 rank，坍缩的几何条件，混合进制的规范分解。一个分块系统要把这套数学翻译成可运行的 kernel，必须决定四件事。Inductor 的做法是一个数学量对应一个数据结构字段，由这些字段相互配合，把决策带到代码生成。本节依次讲四个决策要素、承载它们的数据结构、数据结构在规约实例上的取值、两段映射在生成的 Triton 代码里的样子，以及数据结构从创建到被使用的四个阶段。

### 从数学导出的四个决策要素

一个分块方案要变成可运行的 kernel，必须回答四个决策，下面把它们记作要素 (a) 到 (d)。它们的来源不同，但互相关联。(a) 和 (d) 由迭代域的数学结构强制，即积空间每条轴的大小和地址的仿射映射；(b) 由硬件约束强制，Unified Buffer 和寄存器有限，一个 program 只能看见积空间的一小块；(c) 由 program 怎样覆盖坍缩后的积空间强制，即块间分派加块内 arange。

| # | 分块要素 | 为什么必须决定（来源） | 何时定 |
|---|---|---|---|
| **(a)** | **每维迭代空间 numel** | 积空间每条轴的大小 `dₖ`；坍缩后每棵 root 的 `numel` | codegen 期 |
| **(b)** | **tile 形状 / block size** | 硬件约束：一个 program 受 Unified Buffer 和寄存器所限，只能看见积空间的一小块 | **launch 期**（autotune） |
| **(c)** | **遍历计划** | program 如何覆盖坍缩后的积空间：块间（跨 program 分派）加块内（一条轴上的 arange） | codegen 期 |
| **(d)** | **块内寻址** | tile 内的坐标怎样收敛到一维 offset：`offset = Σ entryₖ · strideₖ` | codegen 期 |

**一个容易误解的区分。** (a)(c)(d) 在 codegen 期（编译时）决定，并固化进数据结构；(b) block size 在 launch 期（启动 kernel 时）由 Triton 的 autotune（自动调优）或 heuristics 决定。`range_tree` 里没有 block size 的具体数值，只有一个占位符号 `XBLOCK`，具体值是 launch 时传进 kernel 的 constexpr。这条区分贯穿后面的所有讨论。

**要素 (c) 要拆成三个正交的子决策。**

- (c1) 块间并行：哪些轴跨 program 并行分派，成为 grid 的 `program_id` 维。也就是把一整条轴切成若干段，每个 program 只处理其中的一段。
- (c2) 块间串行：哪些轴在一个 program 内用 `for` 循环串行走完。也就是一个 program 负责整条轴，一段接一段地处理。
- (c3) 块内并行：每棵 root 的 arange 铺在多维 tile 的哪条轴上，这是块内的并行通道。

(c1) 和 (c2) 是块间遍历的两种互斥模式，一条轴要么跨 program 并行分派，要么由单个 program 串行循环处理。(c3) 是块内的事，和 (c1)(c2) 正交，一棵 root 可以同时有块间角色和块内轴。

**三种典型的分块形态。** 同一个分块系统对不同算子产出不同形状的 tiling dict（`create_tiling`，`simd.py:3872`）。tiling dict 是 `create_tiling` 返回的字典，键是 prefix，值是该维的 numel：

| 算子 | tiling dict | 形态 |
|---|---|---|
| pointwise | `{'x': numel}` | 一个存活维（一棵 root） |
| reduction | `{'x': numel, 'r0_': rnumel}` | 一个存活维加一个规约维 |
| matmul（native） | `{'y': M, 'x': N, 'r0_': K}` | 两个存活维加一个规约维（`simd.py:4366-4371`） |

本章主线用规约，它最常见，也足够综合；逐元素和 matmul 的差异在本章最后一节简述。

### 核心数据结构：root、entry 和 range_tree_nodes

四个要素的决策定了之后，需要有数据结构把它们带到代码生成阶段。Inductor 的做法是一个数学量对应一个字段。下表列出承载四个要素的核心字段，它们都是 `SIMDKernel` 的实例字段（`simd.py:522`）；表中也列出了代码生成期需要的簿记字段和状态字段，它们不承载数学量：

| 字段 | 类型 | 承载的要素 / 数学量 | init |
|---|---|---|---|
| `features` | `SIMDKernelFeatures` | 整个分块问题（积空间规模 `numel`/`reduction_numel`、`node_schedule`） | `simd.py:535` |
| `numels` | `dict[str, sympy]` | simplify 后的 tile 几何（prefix→numel），即要素 (a) | `simd.py:539` |
| `tiling` | `dict[str, sympy]` | 原始的分块决策（prefix→numel，未 simplify；供 memory_stats 和 meta 使用） | `simd.py:552` |
| `range_trees` | `list[IterationRangesRoot]` | 每个 tile 维一棵根树，承载要素 (c)（`grid_dim`/`is_loop`/`tensor_dim`），并且是要素 (d) 的入口 | `simd.py:542` |
| `range_tree_nodes` | `dict[Symbol, Entry]` | kernel 级的全局反向索引（符号→entry），承载要素 (d) 的查询 | `simd.py:543` |
| `tiling_scores` | `dict \| None` | （簿记）每个 prefix 的访存合并打分；简单的 case 为 `None` | `simd.py:551` |
| `iter_vars_count` | `count()` | （簿记）生成 `x0/x1/r0_1` 命名的全局计数器 | `simd.py:544` |
| `inside_reduction` | `bool` | （状态）当前 codegen 是否打开了规约维 | `simd.py:545` |
| `persistent_reduction` | `bool` | （状态）规约走 persistent 还是 looped（`for` 循环）两种生成策略中的哪一种 | `simd.py:553` |

下面展开三个最核心的结构：root 承载要素 (c)，entry 承载要素 (d)，`range_tree_nodes` 是查询 entry 的通道。

#### root：一个坍缩后的迭代轴，承载要素 (c)

一棵 `IterationRangesRoot` 就是 tiling dict 里的一个分块维度，也就是坍缩后的一条迭代轴。它不是一个张量轴：一棵 root 可以跨多个张量轴，非连续实例的 x-root 就覆盖了 `(16384,8)` 两轴。root 用三个字段分别承载要素 (c) 的三个子决策：

| 字段 | 承载 | 含义 | 规约实例取值 |
|---|---|---|---|
| `grid_dim`（c1） | 块间并行 | 这棵 root 的轴跨 program 并行分派，program 由 grid 第 `grid_dim` 维的 `program_id` 区分 | x-root：`0`；r0_-root：`None` |
| `is_loop`（c2） | 块间串行 | 这棵 root 的轴由一个 program 用 `for` 循环串行走完 | x-root：`False`；r0_-root：`True` |
| `tensor_dim`（c3） | 块内 arange 轴 | 这棵 root 的迭代铺在多维 block tile 的第几条轴上 | x-root：`0`（行）；r0_-root：`1`（列） |

三者的关系如下。`grid_dim` 和 `is_loop` 是块间遍历的两种互斥模式，断言 `simd.py:206` 要求循环维必须 `grid_dim=None`。`tensor_dim` 是块内的事，和二者正交：一棵 root 可以同时有 `grid_dim`（块间并行分派）和 `tensor_dim`（块内沿某条轴铺开），x-root 就是 `grid_dim=0` 和 `tensor_dim=0` 并存。`tensor_dim` 不是“root 是 tiling 里的第几个轴”，那是 root 的身份 `prefix`；它是“root 的 arange 在块内多维 tile 里占第几轴”，直接用来索引块形状数组（`shape[tensor_dim] = block_size`，`simd.py:239`）。`triton_tensor_ndim()`（`triton.py:3155`）统计的就是 `tensor_dim` 不为 `None` 的个数，即块内 tile 的维数。

#### entry：混合进制的一个数位，承载要素 (d)

11.2 节已经从数学上定义了 entry：一棵 root 的 entry 数等于它的 rank，也就是坍缩后剩下的独立方向数；每个 entry 是混合进制分解里的一个数位。这里说清楚两件容易混淆的事：一棵 root 挂几个 entry，以及 entry 不携带 stride。

一棵 root 挂几个 entry，由它的 rank 决定，也就是由坍缩的结果决定，而不是由张量维数或者 stride 的条数决定。规约实例里 X 组是 rank 1 `[256]`，R 组是 rank 1 `[4096]`，所以每棵 root 只有 1 个 entry，即 `x0` 和 `r0_1`，两者的 `divisor=1`。非连续实例里 X 组是 rank 2 `[16384,8]`，合并被非连续的 stride 挡住，x-root 有 2 个 entry，即快维和慢维。

entry 不携带 stride。entry 的 `divisor` 是混合进制的权重（内层 length 之积），不是数据 stride。数据 stride 在另一条线上，即 load 和 store 的数据地址表达式里；entry 只提供坐标分量，地址由 `Σ entryₖ·strideₖ` 组合得到。非连续实例里 `divisor=8` 而真实 stride 是 `16`，就是证据。

entry 的字段，每个都是一个数学量的载体：

| 字段 | 含义 | 数学量 |
|---|---|---|
| `name` | 块内索引变量名 `f"{prefix}{N}"`（`N` 来自全局的 `iter_vars_count`） | 生成代码里的变量（`x0`/`r0_1`/`x1`） |
| `length` | 本层循环长度 | 这一位的基数 `ℓₖ` |
| `divisor` | 本层在扁平索引里的步长基数，等于所有更内层 entry 的 `length` 之积（`simd.py:292-296`） | 这一位的权重 `∏_{j<k}ℓ_j` |
| `expr` | 把扁平逻辑索引 `xindex` 解码成本层坐标的公式 | 取这一位坐标的同构 |

`expr` 有两种形式。`lookup`（`simd.py:262-265`）按 `divisor*length==numel?` 判定走哪一个分支，对应 11.2 节混合进制分解里 FloorDiv 和 ModularIndexing 的两个分支：

```
若 divisor*length == numel :  expr = FloorDiv(xindex, divisor)                 # 最外位：整维无余数
否则                         :  expr = ModularIndexing(xindex, divisor, length) # 内层位：余数子块
```

`divisor=1` 时 `FloorDiv(xindex,1)` 被 sympy 简化成裸的 `xindex`，所以规约实例的 entry `expr` 看起来是恒等，而不是 `FloorDiv` 的字面形式。

entry 登记在两张表里：`root.nodes: dict[expr, entry]` 是正向表，按 expr 去重；`range_tree_nodes: dict[symbol, entry]` 是反向表，按符号查。同一个 entry 对象在两张表里是同一份。

#### range_tree_nodes：kernel 级的反向索引

`range_tree_nodes` 的类型是 `dict[sympy.Symbol, IterationRangesEntry]`（`simd.py:543`），全 kernel 共用一张表，跨所有树，唯一的写点是 `lookup` 里的 `simd.py:275`。

需要它的原因在于代码生成的方式。代码生成时，load 和 store 的索引表达式是 sympy 形式，里面会出现 entry 的符号，例如 `x0`、`r0_1`。要把表达式翻译成代码、判断 broadcast、算 stride、取 block 形状，代码生成必须从符号反查回 entry，拿到它的 `.expr`、`.root`、`.length`、`.divisor`。`range_tree_nodes` 就是这张反查表，读它的地方分布在 `codegen_indexing`（`simd.py:1184`）、`is_broadcasted`（`:1067`）、`get_strides_of_load`（`:1250`）、`get_block_shape`（`triton.py:304`）。

它和每棵 root 自己的正向表 `root.nodes`（`simd.py:198`）互补。正向表的键是 FloorDiv 或 ModularIndexing 表达式，用来“给定切分 (divisor,length) 找到或创建 entry”；反向表按符号查。两张表在 `lookup` 里同时写入，正向在 `:278`，反向在 `:275`。

### 数据结构全景：在规约实例上填入真实值

在讲完整的流程之前，先把所有数据结构在规约实例 `out = randn(256,4096).sum(-1)` 上填入真实值，用一棵树串起来。要素 (b) block size 故意不在图里：它不存在这些结构中，是 launch 期由 autotune 注入的 constexpr。

```
SIMDKernel 实例   ◄── case: out = randn(256,4096,npu).sum(-1)   （一个 kernel 对象）
│
├─ features : SIMDKernelFeatures              ◄── 把 tiling 问题带进 kernel
│    ├─ numel            = 256                ── 存活维迭代空间（积空间存活轴大小）
│    ├─ reduction_numel  = 4096               ── 规约维迭代空间
│    └─ is_reduction()   = True
│
├─ tiling   (dict) = {'x': 256, 'r0_': 4096}  ◄── select_tiling 原始决策
├─ tiling_scores    = None                    ── 简单 reduction 走 default_tiling，不产 scores
├─ numels   (dict)  = {'x': 256, 'r0_': 4096} ◄── simplify 后的 tile 几何             [要素 a]
├─ inside_reduction = True
├─ persistent_reduction = False               ── NPU 强制 looped（走 for，不走 persistent）
│
├─ range_trees : list[root_x, root_r0_]       ◄── 每个 tile 维一棵 root
│    │
│    ├─ root_x  (IterationRangesRoot)         ── 存活维（rank 1 → 1 entry）
│    │    ├─ prefix     = 'x'
│    │    ├─ numel      = 256                 ◄──                                     [要素 a]
│    │    ├─ grid_dim   = 0    ──► tl.program_id(0) 跨核并行           ◄──            [要素 c1]
│    │    ├─ tensor_dim = 0    ──► tl.arange 放张量轴 0                ◄──            [要素 c3]
│    │    ├─ is_loop    = False               ◄── 不走 for（这维走并行，非串行）
│    │    └─ nodes : { xindex ─► entry_x0 }   ◄── 正向表（按 expr）
│    │         └─ entry_x0 (IterationRangesEntry)
│    │              ├─ name    = 'x0'         ◄── 全局 iter_vars_count = 0
│    │              ├─ divisor = 1            ◄── 混合进制权重（≠ data stride！）
│    │              ├─ length  = 256          ◄── 基数
│    │              └─ expr    = xindex       ◄── 连续恒等：扁平索引即坐标            [要素 d]
│    │
│    └─ root_r0_ (IterationRangesRoot)        ── 规约维（rank 1 → 1 entry）
│         ├─ prefix     = 'r0_'
│         ├─ numel      = 4096                ◄──                                     [要素 a]
│         ├─ grid_dim   = None                ◄── 不占 grid（这维走 loop）            [要素 c1]
│         ├─ tensor_dim = 1    ──► tl.arange 放张量轴 1                ◄──            [要素 c3]
│         ├─ is_loop    = True ──► for r0_offset in tl.range(0,...)    ◄──            [要素 c2]
│         └─ nodes : { r0_index ─► entry_r0_1 }
│              └─ entry_r0_1
│                   ├─ name    = 'r0_1'       ◄── iter_vars_count = 1（x0 占了 0）
│                   ├─ divisor = 1
│                   ├─ length  = 4096
│                   └─ expr    = r0_index     ◄── 连续恒等                            [要素 d]
│
└─ range_tree_nodes : { x0 ─► entry_x0 ,  r0_1 ─► entry_r0_1 }   ◄── 反向索引（按符号）
```

读这张图的顺序是：`features` 把“256×4096 的规约问题”带进 kernel；`tiling` 和 `numels` 承载要素 (a)，即每一维的 numel；`range_trees` 里每棵 root 用 `grid_dim`、`is_loop`、`tensor_dim` 承载要素 (c)；root 下挂的 entry 用 `expr` 承载要素 (d)，即块内寻址；`range_tree_nodes` 是代码生成阶段反查 entry 的表。要素 (b) block size 不在这些结构里，它是 launch 期 autotune 注入的 constexpr（`XBLOCK`、`R0_BLOCK`）。`entry_x0` 和 `entry_r0_1` 在 `root.nodes`（正向）和 `range_tree_nodes`（反向）里是同一份对象。

### 两段映射在 Triton 代码中的体现

到这里，entry 和 stride 还是抽象概念。它们在生成的 Triton 代码里是什么样，用非连续实例 `out = big[::2,:]` 来演示。这个例子足够简单（逐元素，没有规约），又有足够的信息量（不连续带来 2 个 entry，两个张量的 strides 不同）。

这个 kernel 融合了两个张量：

| 张量 | 形状 | strides |
|---|---|---|
| 输入 `in`（`big[::2,:]` 的 view） | `(16384, 8)` | `(16, 1)` |
| 输出 `out` | `(16384, 8)` | `(8, 1)` |

两个张量的 strides 不同，两维都无法合并，x-root 的 rank 为 2，迭代空间是二维的：`I_kern = [0, 16384) × [0, 8)`，挂两个 entry，即快维（列，`ℓ=8, divisor=1`）和慢维（行，`ℓ=16384, divisor=8`）。

取 `I_kern` 的一个具体格点，第 10368 行、第 5 列。在 kernel 的扁平编号里，`idx = 10368·8 + 5 = 82949`。下面是 kernel 真正生成的 Triton 代码，以及每一段对应哪段映射：

```python
# ---- 空间 1：迭代空间 I_kern，kernel 的格子，一维扁平编号 xindex ----
# xindex 来自 tile header：kernel 给 I_kern 里每个工位一个一维扁平编号
xindex  = x0offset + tl.arange(0, real_block_x0)[:, None]
# 例：工位 (行=10368, 列=5) → idx = 10368·8 + 5 = 82949

# ---- 第一段映射：entry，把 I_kern 的一维扁平 idx 拆成 r 个一维标量分量 ----
# 每个 entry 输出一个标量；r 个标量合在一起才是 I_T 里的 r 维坐标
#   xindex = 82949
#   entry 快维(ℓ=8, divisor=1):      x1  = idx mod 8   = 5      ← 列坐标分量（标量）
#   entry 慢维(ℓ=16384, divisor=8):  x0  = idx // 8    = 10368  ← 行坐标分量（标量）
#   ── (x0=10368, x1=5) 合在一起 = I_T 里的 2D 坐标 ──
x0 = xindex // 8           # 慢维 entry: ℓ=16384, divisor=8,  expr = FloorDiv(xindex,8)
x1 = xindex % 8            # 快维 entry: ℓ=8,      divisor=1, expr = ModularIndexing(xindex,1,8)
# entry 映射到此结束：已经拿到每个张量坐标系里的坐标分量

# ---- 空间 2 → 空间 3，第二段映射：strides 仿射 ----
# 把张量坐标 (x0,x1) 映射到一维内存地址，每个张量用自己的 strides

# 张量「输入 in」: strides = (16,1) → addr_in = x1·1 + x0·16
# （in 是 big[::2,:] 的 view，行 stride = 16 = 原 tensor 行 stride 8 × [::2] 步长 2）
tmp0 = tl.load(in_ptr0  + (x1 + 16*x0), ...)
#                         ──┬──   ──┬──
#                   x1·1 = col stride   x0·16 = row stride

# 张量「输出 out」: strides = (8,1) → addr_out = x1·1 + x0·8
tl.store(out_ptr0 + (x1 + 8*x0), tmp0, ...)
#                   ──┬──  ──┬──
#              x1·1 = col stride  x0·8 = row stride（连续，8 = 内轴长度）
```

**entry 做的不是“把一维变成二维”，而是“把一个一维编号拆成两个一维标量”。** `x0` 和 `x1` 各自是一个一维标量，也就是一个整数；看代码里的 `x0 = xindex // 8` 这一行，赋值结果就是单个整数。但两个整数放在一起，`(x0=10368, x1=5)`，才是张量空间 `I_T = [0,16384) × [0,8)` 里的一个二维坐标点。扁平编号 `82949` 本身是一维的，它对应的位置却要用“第 10368 行、第 5 列”来表示：行号和列号各自是一维标量，合在一起才是二维坐标。

entry 的数量等于 rank，也就是 `I_T`（以及 `I_kern`）的维数。每个 entry 输出一个轴上的一维坐标分量，r 个 entry 的输出合在一起才是 r 维坐标。这就是混合进制：r 个 entry 对应 r 个数位，每个数位是一个一维标量，合起来构成 r 维坐标。entry 的 `divisor` 是这一位在扁平索引里的权重，不是张量的 stride。

**两段映射的分工。** 第一段（`xindex → x0,x1`）是 kernel 共享的：in 和 out 用同一组 entry，同一组 `x0=xindex//8, x1=xindex%8` 赋值。第二段（`x0,x1 → 地址`）是每个张量独立的：in 的代码里 `x0` 乘 `16`，out 的代码里 `x0` 乘 `8`，因为两者的 strides 不同。同一个点 `(x0=10368, x1=5)` 在 in 的内存里偏移 `x1·1 + x0·16 = 5 + 165888 = 165893`，在 out 的内存里偏移 `x1·1 + x0·8 = 5 + 82944 = 82949`，相差 82944，正好等于 `x0·(16−8) = 10368·8`。

### 生命周期：DECISION → BUILD → POPULATE → CONSUME

上面讲的是数据结构“是什么”。下面把它们放进时间线：从分块决策到代码生成，数据结构经历四个阶段。DECISION 决策出 tiling dict；BUILD 建起空架，即 root 已经建好但还没有 entry；POPULATE 填 entry；CONSUME 把 range_trees 翻译成 Triton 源码。

```
=========== DECISION（决策 tiling dict）===========
 select_tiling(simd.py:4324) ──► tiling dict {'x':N,'r0_':K}

=========== BUILD（建空架：root 已建好，还没有 entry）===========
 SIMDKernel.__init__(simd.py:522) ──► self.numels  = simplify(tiling)        ◄── 要素(a)
                                      self.tiling  = tiling                  ◄── 原版(给 meta)
                                      self.tiling_scores                     ◄── 访存打分(簿记)
                                      self.range_trees = []                  ◄── 待填
                                      self.range_tree_nodes = {}             ◄── 反向索引,待填
       initialize_range_tree(simd.py:703) → construct_range_trees(simd.py:648)
         每个 prefix 建一棵 IterationRangesRoot（标好 grid_dim/is_loop/tensor_dim） ◄── 要素(c)
         root.nodes = {}   ◄── 本树正向表(待填)

=========== POPULATE（填 entry）===========
 set_ranges(simd.py:811) → construct_entries → lookup(simd.py:258)        ←唯一建 entry 的位置
   按混合进制：expr = FloorDiv/ModularIndexing(index_sym, divisor, length)  ◄── 要素(d)
   entry = IterationRangesEntry(name, divisor, length, expr)
   root.nodes[expr] = entry              ◄── 正向登记(按 expr)
   V.kernel.range_tree_nodes[entry.symbol()] = entry   (simd.py:275) 反向登记(按符号)

=========== CONSUME（翻译成 triton 源码）===========
 codegen_indexing(simd.py:1181): 拿到含 x0 符号的索引表达式
   → range_tree_nodes[x0] 反查回 entry → entry.root → root.block_size()  ◄── 反向索引的用途
   → entry.codegen() 发 "x0 = xindex"
 codegen_node_schedule(NPU triton.py:4428) → POPULATE → _apply_linearize(:5381)
   → codegen_range_tree(NPU triton.py:2902): x 树→npu_header:207 group-dispatch;
                                            r0_ 树→自定义 elif(:2941)
   → codegen_kernel(NPU triton.py:3228) → codegen_body(:3624→上游:5790)
```

NPU 的代码生成和上游 GPU 路径有一个关键差异：x 树不走上游的 `codegen_range_tree`（`triton.py:3287`）和 `iteration_ranges_codegen_header`（`:6960`），而是走 NPU 自己的 group-dispatch（`npu_header.py:207`）；entry 的赋值也不走上游的 `codegen_iteration_ranges_entry`（`:6738`），而是走 NPU 的 `triton.py:2965`。r0_ 树的循环头仍然沿上游路径。

## 11.4 贯穿实例：规约 `(256, 4096).sum(-1)` 的完整过程

前三节建立了框架：分块是什么（11.1），迭代域的数学结构（11.2），Inductor 怎样用数据结构承载分块决策（11.3）。本节拿规约实例，按照上面的生命周期，从决策到代码生成把整条链走一遍，每个阶段给出断点位置、数据结构的取值和输入输出。

### 问题设定

- 输入：`out = randn(256, 4096).sum(-1)`
- 迭代域：`[0,256) × [0,4096)`，规约轴是 dim=1
- 期望的 tiling：存活轴 256 对应 `'x'` prefix，规约轴 4096 对应 `'r0_'` prefix
- 下面六步覆盖完整管线：DECISION → BUILD → POPULATE → block size → CONSUME

每一步给出四项信息：断点位置 `<file:line>`，这一步发生什么，数据结构的取值，以及输入和输出。

### 六步单步走

**Step 1｜问题。** 输入张量的迭代域是 `[0,256)×[0,4096)`，规约轴是 dim=1。分块要决定的是：256 和 4096 各怎么切、怎么遍历、块内怎么寻址。

**Step 2｜DECISION：`select_tiling` 决策出 tiling dict。** 断点设在 `simd.py:4324` 的 `SIMDKernel.select_tiling`，它依次调用 `get_tiling_and_scores`（`:4336`）和 `create_tiling`（`:3872`）。此时的真实值是 `tiling = {'x': 256, 'r0_': 4096}`，`features.numel=256`，`features.reduction_numel=4096`。调度器在这一步按直积分解处理积空间：存活轴 `[256]` 右对齐到 `'x'`，规约轴 `[4096]` 给 `'r0_'`。`create_tiling` 用到的名字表是 `pw_prefixes=("z","y","x")` 和 `reduction_prefixes=("r0_","r1_")`（`simd.py:3878-3888`）。这一步的输入是 `features.numel` 和 `features.reduction_numel`，输出是 tiling dict `{'x':256,'r0_':4096}`，要素 (a) 的决策到此完成。

**Step 3｜BUILD：把 tiling dict 固化成数据结构的空架。** 断点设在 `simd.py:522` 的 `SIMDKernel.__init__`，它经 `initialize_range_tree`（`simd.py:703`）进入 `construct_range_trees`（`:648`）。此时的真实值是 `self.numels={'x':256,'r0_':4096}`，`self.range_trees` 有 2 棵还没有挂 entry 的 root，`self.range_tree_nodes={}`。两棵 root 的元数据是：

- root `x`：`numel=256, tensor_dim=0, grid_dim=0, is_loop=False`。它是存活维，走跨核并行。
- root `r0_`：`numel=4096, tensor_dim=1, grid_dim=None, is_loop=True`。它是规约维，走单核 `for` 串行。

这一步把 tiling dict 固化成 `numels`（要素 a），并为每个 prefix 建一棵带元数据、`nodes={}` 的 root（要素 c）。输入是 tiling dict，输出是 `numels` 加 2 棵空架。

**Step 4｜POPULATE：`set_ranges` 建 entry，写反向索引。** 断点设在 `simd.py:811` 的 `set_ranges`，调用时 `lengths=((256,),(4096,))`，之后进入 `simd.py:258` 的 `lookup`。真实值是 `lookup(1,256)` 返回 entry `x0`（`expr=xindex`），`lookup(1,4096)` 返回 entry `r0_1`（`expr=r0_index`）。每个 node 做代码生成时，把“每棵树覆盖的长度”告诉 root，触发 `lookup` 按混合进制建 entry。两维都是 rank 1，整维覆盖走 `FloorDiv`，被 sympy 简化成裸符号；`lookup` 同时写正向表 `root.nodes` 和反向索引 `range_tree_nodes`（`simd.py:275/278`）。这一步的输入是 `(divisor=1,length=256/4096)`，输出是 entry `x0`、`r0_1` 以及填充后的 `range_tree_nodes`，要素 (d) 的决策到此完成。

**Step 5｜block size 估值：launch 期 autotune 定 `XBLOCK` 和 `R0_BLOCK`。** 断点设在 `triton_heuristics.py` 的 `reduction()`（`:4571`）和 `Grid1D.generate`（`:5270`）。在 codegen 期，`XBLOCK` 和 `R0_BLOCK` 只是符号，来自 `root.block_size()`（`simd.py:217`）；到了 launch 期，heuristics 生成若干 `{XBLOCK, R0_BLOCK}` 候选 configs，autotune 选出一个（例如 `R0_BLOCK=1024`），`Grid1D.generate` 用 `ceildiv("xnumel", XBLOCK)`（`:5271`/`:5156`）算出 grid 大小。这一步的输入是 `numels` 和候选 configs，输出是具体的 `XBLOCK`、`R0_BLOCK` 和 grid，要素 (b) 的决策到此完成。这一步不改动 `range_trees`：block size 是 launch 期的 constexpr，range_tree 始终只存符号。

**Step 6｜CONSUME：遍历 range_trees，翻译成 `@triton.jit` 源码。** 代码生成的真实触发点是调度器的 `codegen_node_schedule`（NPU `triton.py:4428`），它在 POPULATE 完成之后调用 `_apply_linearize`（`:5381`）重新发出真实的 header，再调用 `codegen_kernel`（`:3228`）。调用顺序如下：

```
codegen_node_schedule (NPU triton.py:4428)
  → [Step4 POPULATE 已完成]
  → _apply_linearize (:5381) → 重调 codegen_range_tree (:2902) 发真实 header
       x 树 (is_loop=F) → _codegen_header_npu_for_tree (npu_header.py:207)  NPU group-dispatch
       r0_ 树 (is_loop=T) → 自定义 elif (:2941-2953) 发 r0_base arange
       （上游 iteration_ranges_codegen_header 在此不被调用——x 树被 NPU 绕过）
  → codegen_kernel (:3228) → codegen_body (:3624 → super() 上游 :5790)
       上游 codegen_body 发 `for r0_offset in tl.range(...)` (上游:5894)，再调
       iteration_ranges_codegen_header (上游:6960) 仅给 r0_ 树发 r0_index
```

在这个调用顺序里，上游的 `codegen_range_tree`（`triton.py:3287`）和 `codegen_iteration_ranges_entry`（`:6738`）被 NPU 的对应函数取代，调用次数为 0。上游的 `iteration_ranges_codegen_header`（`:6960`）和 `codegen_body`（`:5790`）仍被调用（经 NPU 的 super()），但只服务 r0_ 树。这一步的输入是 `range_trees`（含 entry）加 launch 期的 block size，输出是完整的 kernel 源码。

### 生成的 Triton 代码逐行注解

下面是规约实例真实生成的 kernel（节选，中间省略了若干行），每行注明它由哪个数据结构的哪个字段发出：

```python
def KERNEL(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK: tl.constexpr, R0_BLOCK: tl.constexpr):
    #                           ─┬─      ─┬─      ─┬─                    ─┬─
    #                  numels['x'] numels['r0_']   root.block_size()（符号）
    ...
    for i in range(group_size):                                     # NPU linearize group-dispatch
        x0offset = (group_base + i) % x0_blocks * real_block_x0     # root.grid_dim=0 (c1)，NPU 的 group-dispatch
        x0index  = x0offset + tl.arange(0, real_block_x0)[:, None]  # root.tensor_dim=0 (c3) + XBLOCK
        x0 = x0index; x0mask = x0index < x0numel                    # root.numel=256 (a) → mask
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):           # root.is_loop=True (c2) + R0_BLOCK
            r0_index = r0_offset + r0_base                          # r0_ 树头 (上游:6960)
            r0_1 = r0_index                                         # entry_r0_1.codegen() (d, NPU:2965)
            tmp0 = tl.load(in_ptr0 + (r0_1 + 4096*x0), ...)         # Σ entry·stride: 4096=x0 行 stride, 1=r0_ stride (d)
        tmp2 = tl.sum(_tmp2, 1)[:, None]
        tl.store(out_ptr0 + (x0), tmp2, x0mask)
```

形参 `xnumel` 和 `r0_numel` 来自 `numels['x']` 和 `numels['r0_']`；`XBLOCK` 和 `R0_BLOCK` 是 `root.block_size()` 的符号形式，launch 期才代入具体值。`x0offset` 那一行由 x-root 的 `grid_dim=0` 决定，在 NPU 上由 group-dispatch 发出，取代了上游的 `program_id*XBLOCK`（`triton.py:7001`）。`x0index` 那一行由 x-root 的 `tensor_dim=0` 决定，`tl.arange` 铺在张量轴 0 上；mask 由 `root.numel=256` 得到。`for r0_offset` 循环由 r0_-root 的 `is_loop=True` 决定，步长是 `R0_BLOCK`。`r0_1 = r0_index` 是 `entry_r0_1.codegen()` 发出的赋值。load 的地址 `r0_1 + 4096*x0` 是 `Σ entry·stride` 的结果：`x0` 的 stride 是 4096（行 stride），`r0_1` 的 stride 是 1。生成的 kernel 源码里的每一行都能对应到某个数据结构的某个字段：四个要素由数据结构承载，最后被翻译成代码。

### 非连续实例的对照

同样的机制放到非连续实例 `big[::2,:]` 上。它是逐元素计算，没有规约，所以只有一棵 x-root，没有 `r0_` 树，也没有 `for r0_offset` 循环。但因为 strides `(16,1)` 不连续，x-root 坍缩到 rank 2，挂了 2 个 entry：

- 快维 entry：`x1 = xindex % 8`（ℓ=8, divisor=1），对应 ModularIndexing；
- 慢维 entry：`x0 = xindex // 8`（ℓ=16384, divisor=8），对应 FloorDiv。

两个张量共享同一组 entry，但各自用不同的 strides 做地址仿射：in 的地址里 `x0` 乘 16，out 的地址里 `x0` 乘 8。完整代码见 11.3 节“两段映射在 Triton 代码中的体现”。

| | root | 每棵 root 的 rank | 遍历模式 |
|---|---|---|---|
| 规约实例 | 2 棵（X 和 R） | 各为 1，各 1 个 entry | grid 并行加 `for` 串行，两棵 root 的模式不同 |
| 非连续实例 | 1 棵（X） | 2，2 个 entry | 纯 grid 并行，entry 拆分更复杂 |

同样的数据结构、同样的生命周期，坍缩的结果不同，生成的代码形态就不同。分块系统的设计意图就在这里：把不同的数学结构（连续与非连续、有无规约）装进统一的数据结构框架，由代码生成机械地翻译成并行代码。

## 11.5 总结与总表

### 总表：要素 → 决策点 → 数据结构 → 代码

下表把四个要素的完整链路一次列出：从决策点，到承载数据结构，到发出的代码。最后一列写的是 NPU 上的实际位置；NPU 后端绕过的上游函数，表中写明由哪个 NPU 函数取代。

| 分块要素 | 决策点 | 承载数据结构 | 发出的代码（NPU 实际位置） |
|---|---|---|---|
| **(a) 每维 numel** | `get_tiling_and_scores` `simd.py:4336` | `kernel.numels` `simd.py:539`；`root.numel` `simd.py:142`（写）/ `:191`（转发） | 形参 `xnumel/r0_numel`（`SizeArg`，上游 `triton.py:6415`）；`{p}mask = {p}index < {p}numel`（上游 `triton.py:7009`） |
| **(b) block size** | **launch 期**：heuristics 产出 configs `triton_heuristics.py:4571`；autotune 选择 | `Config.kwargs["XBLOCK"]`；`root.block_size()` 仅有符号 `simd.py:217` | `XBLOCK: tl.constexpr=…`（上游 `triton.py:6438`）；`tl.arange(0,XBLOCK)`；`tl.range(…,R0_BLOCK)`；launcher 的 grid `ceildiv(xnumel,XBLOCK)` `triton_heuristics.py:5271` |
| **(c1) 并行 grid 维** | `construct_range_trees` 分配 `grid_dim` `simd.py:666/685` | `root.grid_dim` `simd.py:211` | NPU：`x0offset=(group_base+i)%x0_blocks*real_block_x0`，`npu_header.py:207`，取代上游的 `program_id*XBLOCK` `triton.py:7001` |
| **(c2) 串行 loop 维** | `is_loop = is_reduction and not persistent_reduction` `simd.py:695` | `root.is_loop` `simd.py:207` | `for r0_offset in tl.range(0,r0_numel,R0_BLOCK):` 上游 `triton.py:5894-5895`（NPU 的 `codegen_body` `:3624` 经 super() 进入） |
| **(c3) 块内 arange 维** | 每棵 `tensor_dim!=None` 的树 | `root.tensor_dim` `simd.py:209` | x 树：NPU 的 `x0index=x0offset+tl.arange(...)[:,None]`，`npu_header.py:207`；r0_ 树：NPU `triton.py:2941-2953` 加上游 header |
| **(d) 块内寻址** | `lookup` 建 entry `simd.py:258`（按混合进制） | `IterationRangesEntry(divisor,length,expr)` `simd.py:345`；`root.nodes` `:198`；`range_tree_nodes` `:543` | NPU：`{name}={expr}`（如 `r0_1=r0_index`），`codegen_iteration_ranges_entry` `triton.py:2965`，取代上游 `:6738`；地址项由 `indexing()` 组合（`Σ entry·stride`） |

### 其他分块形态

本章主线是规约，它只是分块系统三种基本形态之一。同一个系统对不同算子产出不同形状的 tiling dict，但四个要素不变，数据结构不变，生命周期不变。

逐元素计算的 `tiling={'x':N}`，少一棵存活维的 root（没有 `r0_`），没有 `for r0_offset` 规约循环。坍缩的理论、数据结构和生命周期对它完全适用。

matmul（native）的 `tiling={'y':M,'x':N,'r0_':K}`（`simd.py:4366-4371`），多一棵 `y` 存活维的 root（`grid_dim=1`），三维 tile 是三个 block 的笛卡尔积。机制相同，只是多一棵 root。需要注意，matmul 可能走模板路径（`fixed_config`），这时 block size 由模板决定，而不是由通用的 autotune 决定。

嵌套规约、grouped reduction、scan 和 TMA 不在主线之内，这里只列出它们分别是本章哪个要素的扩展。嵌套规约和 grouped reduction 在规约轴上叠了第二层坍缩：`DerivedIterationRangesRoot`（`simd.py:407`）是第二棵 root，另有 `_GroupedReductionLayout`（`:1540`）；此时 `SIMDKernel` 会激活额外的字段 `mix_order_reduction`、`rsplit_size`、`min_xblock`、`saved_partial_accumulate`。scan 使用 `TritonSplitScanKernel`。主线（DECISION→BUILD→POPULATE→CONSUME）对它们同样适用，只是 BUILD 和 POPULATE 阶段多了派生树和分块。

### 小结

分块是把一个融合 kernel 的迭代域翻译成并行执行计划的一步，它要决定四件事：每一维的 numel、block size、遍历计划、块内寻址。其中只有 block size 是 launch 期由 autotune 或 heuristics 决定的，其余三件都在编译期固化进 `SIMDKernel` 的数据结构：`numels` 承载 numel，root 的 `grid_dim`、`is_loop`、`tensor_dim` 承载遍历计划，entry 的 `divisor`、`length`、`expr` 承载块内寻址，`range_tree_nodes` 是从符号反查 entry 的表。

一棵 root 挂几个 entry 由它的 rank 决定，rank 由三种坍缩操作决定。规约划分不降低 rank，只把它分到不同的 root；去掉 size-1 的轴和连续合并降低 rank；其中只有连续合并需要几何条件，即外维 stride 等于内维 stride 乘以内维 size，并且对 kernel 内共享这两维的所有 buffer 都成立。

entry 的 `divisor` 是混合进制的权重，不是数据 stride；地址是 `Σ entryₖ·strideₖ`。第一段映射（扁平编号到坐标）由 kernel 内所有张量共享，第二段映射（坐标到地址）每个张量用自己的 strides。同样的数据结构和生命周期，面对连续与非连续、有无规约这些不同的数学结构，生成不同形态的代码。

