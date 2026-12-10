# 基础算子篇导言

这一篇是面向 torch-inductor 开发者（包括 torch-npu 的 `_inductor_new` 后端的开发者）的算子功能手册，目标是系统地、全面地说明 PyTorch 基础算子到底在做什么，尤其是那些从功能描述上看不出在做什么、也看不出为什么需要它的操作类算子。本篇不讲算子开发（不教怎样写新算子），只讲算子功能：数学公式、操作逻辑、实现复杂度、在模型里的角色。

## 为什么需要这一篇

Inductor 的工作是把一张由 `aten.*` 算子组成的 PyTorch 计算图编译成后端可执行的 kernel（在 NPU 上是 Triton 到 CANN）。要做好这件事，第一步是看懂图里每个算子在干什么。这一步的难度因算子而异：

- 数学类算子（`add`、`mul`、`matmul` 等）容易看懂，它们就是数学公式的代码翻译。
- 操作类算子（`as_strided`、`gather`、`scatter`、`expand`、`sort` 等）难懂。它们不做数学运算，而是在搬运、重排、索引数据；从功能描述很难直接看出它为什么存在、模型的哪一部分需要它。

因此本篇把重点放在操作类算子（第二部分，Part II），每个算子都详细讲它在干什么、功能是什么、为什么需要它。数学类算子（第一部分，Part I）讲得更紧凑，重点是数学本身和数值精度。

## 怎样使用

[第 0 章](00-张量基底.md)《张量基底》是后面各章共用的背景：shape、stride、广播、类型提升，以及全篇的分类轴。后面各章会反复引用这一章的内容，尤其是广播和类型提升两条规则。

要查某个算子属于哪一章，看[附录 A 全 161 算子速查表](附录A-全161算子速查表.md)。对 Inductor 开发者，每个详解算子的末尾都有一段"Inductor 视角"，说明它归 pointwise、reduction、template、fallback 中的哪一类；[附录 C](附录C-Inductor-lowering路径速查.md) 按算子类别汇总了这些 lowering 路径。

## 范围规则：什么算"基础算子"

> 基础算子 = Core ATen Ops = `torch.export(..., aten_graph=True)` 之后在图里能看到的、不可再分解的算子集 = `native_functions.yaml` 里带 `core` 标签的算子（共 161 个基名、190 个重载）。

这条规则排除了两类常见的疑问。

第一类是"为什么没有 `silu`"。`silu` 是复合算子，分解成 `sigmoid` 和 `mul`，这两个算子分别在[第 1 章](01-逐元素算术.md)和[第 6 章](06-激活函数.md)讲解；`silu` 本身只在[附录 B](附录B-复合算子到基础算子的分解.md) 给出分解式。

第二类是"`transpose`、`reshape`、`contiguous`、`to`、`zeros`、`linspace`、`eye` 呢"。这些也是复合算子：`transpose` 分解为 `permute`，`reshape` 分解为 `view` 加拷贝，`contiguous` 分解为 `clone`，`to` 分解为 `_to_copy`，`zeros`、`linspace`、`eye` 分解为 `full` 或 `arange`。主章节只讲它们分解到的那些基础算子，复合算子的分解式统一放在[附录 B](附录B-复合算子到基础算子的分解.md)。

主章节精选了约 100 个最主流的 core 算子做讲解；其余约 60 个用得较少的算子（`fft_r2c`、`col2im`、`_local_scalar_dense`、`_pdist_forward`、3D 池化变体、`reflection_pad1d` 等）只在[附录 A](附录A-全161算子速查表.md) 里各占一行。

## 详解与速查两个层次

为了兼顾全面和篇幅，每个算子事先归入下面两个层次之一。

- 详解（Tier D）：按固定模板完整展开。分配给两类算子。一类是 Part II 的所有操作类算子。另一类是数学或数值上不平凡的算子，例如 `_softmax`、`var`、`cumsum`、`mm`、`gelu`、`native_layer_norm`、`convolution`、`div`、`pow`、`clamp`、`where`、`erf`。
- 速查（Tier C）：在章首的速查表里用一行带过，四个栏目是算子、功能一句话、形状/风险、Inductor 归类。分配给公式一目了然的算子，例如 `abs`、`neg`、`add`、`cos`、`sin`、`exp`、`log`、`relu`、`eq`、`lt`、`logical_*`、`bitwise_*`，并且把同类算子打包在一起（三角族、六个比较算子、logical 一组、bitwise 一组）。

## 分类轴：位置保持与位置变化

本篇把算子分成位置保持（position-preserving）和位置变化（position-changing）两类，这是贯穿全篇的分类。两个术语的定义和判别方法见[第 0 章 0.6 节](00-张量基底.md)，下表是三个部分在这条轴上的位置。

| 部分 | 内涵 | 形状 | 重点 | Inductor 中的类别 | 章节 |
|---|---|---|---|---|---|
| Part I 数学语义类 | `out[i]` 的读地址是闭式的仿射表达式，与数据值无关，不重新解释存储（逐元素 1:1、规约 N:1、矩阵乘的行块与列块） | 可以直接推出 | 数学与数值 | pointwise / reduction / template | 第 1–6 章 |
| Part II 张量操作类 | `out[i]` 依赖输入中别处的地址，或重新解释存储 | 以结构逻辑为主 | 为什么存在，以及操作逻辑 | 多为 fallback、scatter、gather | 第 7–12 章（本篇重点） |
| Part III 模型层计算原语 | 计算量大的算子，Inductor 用 template 实现 | 有专门的规则 | 数学，以及 im2col 与数值稳定性 | template / fallback | 第 13–16 章 |

## 章节地图

前置内容有两份：

- [第 0 章 张量基底](00-张量基底.md)：shape、dtype、stride、连续性、广播、类型提升、SSA 约定。
- [stride 的本质](00b-stride的本质.md)：一块一维内存怎样表示任意多维的张量，以及 stride 能做和不能做的事情的精确边界。它是[第 0 章](00-张量基底.md)和[第 7 章](07-形状与视图.md)的深度补充。

### Part I 数学语义类（位置保持）

| 章 | 标题 | 核心算子 |
|---|---|---|
| 1 | [逐元素算术](01-逐元素算术.md) | add/sub/mul/div/pow/clamp/exp/log/… |
| 2 | [三角与超越函数](02-三角与超越函数.md) | sin/cos/atan2/sigmoid/erf/… |
| 3 | [比较与布尔/位运算](03-比较与布尔位运算.md) | eq/lt/where/logical_*/bitwise_*/isinf/isnan |
| 4 | [规约](04-规约.md) | sum/mean/var/amax/argmax/cumsum/… |
| 5 | [线性代数核心](05-线性代数核心.md) | mm/bmm/addmm（`matmul` 分解到的算子） |
| 6 | [激活函数](06-激活函数.md) | relu/gelu/sigmoid/_softmax/native_dropout |

### Part II 张量操作/结构类（位置变化，本篇重点）

| 章 | 标题 | 核心算子 |
|---|---|---|
| 7 | [形状与视图](07-形状与视图.md) | as_strided/view/expand/permute/select/slice |
| 8 | [拼接与切分](08-拼接与切分.md) | cat/repeat/split_with_sizes |
| 9 | [索引家族](09-索引家族.md) | gather/scatter/index_put/embedding/nonzero |
| 10 | [排序与选取](10-排序与选取.md) | sort/topk |
| 11 | [创建与填充](11-创建与填充.md) | empty/full/arange/rand/randn |
| 12 | [内存布局与类型转换](12-内存布局与类型转换.md) | clone/copy/_to_copy/resize_ |

### Part III 模型层计算原语

| 章 | 标题 | 核心算子 |
|---|---|---|
| 13 | [卷积](13-卷积.md) | convolution（+im2col/col2im） |
| 14 | [池化](14-池化.md) | max_pool2d/avg_pool2d/_adaptive_avg_pool2d |
| 15 | [归一化](15-归一化.md) | native_layer_norm/native_group_norm/batch_norm |
| 16 | [填充/上采样/采样](16-填充-上采样与采样.md) | constant_pad_nd/upsample_*/grid_sampler_2d |

### 附录

- [附录 A 全 161 算子速查表](附录A-全161算子速查表.md)：每个 core 算子属于哪一章、是详解还是速查。
- [附录 B 复合算子到基础算子的分解](附录B-复合算子到基础算子的分解.md)：`silu`、`gelu`、`softmax`、`bce`、`mse`、`std`、`stack` 等怎样分解成基础算子。
- [附录 C Inductor lowering 路径速查](附录C-Inductor-lowering路径速查.md)：每类算子走 pointwise、reduction、template、fallback 中的哪一条路（torch 2.7.1）。

## 单算子讲解模板

所有详解层次的算子都按同一个模板讲解：

```text
## aten.<op>(签名) — 一句话功能
作用与语义　　数学公式 / 操作定义；输入→输出形状；返回值/别名
示例　极简的「输入→输出」实例（`>>>` REPL + 真实 torch 输出，值经 `operator/_examples/verify_chNN.py` 实跑）；
       难点结构算子（as_strided/gather/scatter/conv/grid_sampler 等）在 REPL 后再加一张「输入张量→输出张量」标注图
为什么需要这个算子 / 数值与精度　（自适应二选一）
  · 操作类：解决什么结构变换 + 模型域用途 + 与相邻算子的边界
  · 数学类：数值稳定性 / 精度陷阱
实现逻辑与复杂度　伪代码（NumPy 风格）+ 时间/空间复杂度 + 是否零拷贝
边界与陷阱　负索引/空输入/accumulate/非连续/类型提升/NaN
Inductor 视角（一行）　pointwise/reduction/template/fallback + 为什么
```

模板里的"为什么需要这个算子 / 数值与精度"一段按算子的类型二选一：操作类算子讲它解决什么结构变换、在模型里的用途、与相邻算子的边界；数学类算子讲数值稳定性和精度陷阱。

## 示例的来源与验证

详解条目里的示例都是 REPL 转录，输出值全部来自实际运行，没有手写或推测的数值。这一节说明示例是怎样写的，以及怎样复现。

每个详解条目恰好有一个示例段；一个条目如果覆盖两个算子（例如 `fmod` 与 `remainder`），也只给一个合并的示例。示例统一用高层的 `torch.<op>(...)` 调用，不用 `aten.` 前缀的裸调用。张量尽量取 2×3 或 3×4 的形状，优先用小整数，因为小整数比浮点数直观。脚本在需要时于开头设置 `torch.set_printoptions(precision=4, sci_mode=False)`，所以文档里的浮点输出显示四位小数，不使用科学计数法。

对难以看出结构的算子（`as_strided`、`gather`、`scatter`、`conv`、`grid_sampler` 等），REPL 之后再加一张标注图，画出从输入张量到输出张量的映射，也就是下标到地址、坐标到源坐标的对应关系，标注里的值必须与实际运行的结果一致。其余算子只有 REPL。下面是 `gather` 的标注图的例子：

```text
a   = [[10, 11, 12]    idx = [[2, 0]      out = [[12, 10]   # a[0,2], a[0,0]
       [20, 21, 22]]           [1, 1]]            [21, 21]]   # a[1,1], a[1,1]
```

每章有一个验证脚本，放在教程仓库 `Pytorch-Inductor-Tutorial` 的 `operator/_examples/` 下，命名为 `verify_chNN.py`（NN 是两位章号）；stride 专题的脚本是 `verify_topic_stride.py`。脚本把本章每个示例的输入和调用放进去并打印结果，文档里的输出就是从这些脚本的运行结果逐字复制的。脚本只依赖 torch。原书写作时的运行方式是在当时的仓库根目录下执行 `source env.sh new && python docs/docs/aten/_examples/verify_chNN.py`（`env.sh` 在仓库根目录，必须在根目录 source）；当时脚本所在的目录是 `docs/docs/aten/_examples/`，在本教程仓库里它们位于 `operator/_examples/`。

随机类算子（`rand`、`randn`、`randperm`、`dropout` 等）的示例，在脚本和正文的开头都加 `torch.manual_seed(0)`，使数值可以复现，正文注明"已设种子，实际为随机"。

## 验证基准

本篇的示例在 torch 2.7.1 + torch-npu 2.7.1.post4 上验证。一个算子是否属于 core-aten 基础集，以 `torchgen/.../native_functions.yaml` 里的 `core` 标签为准；算子在 Inductor 里走哪条 lowering 路径，以 `torch/_inductor/lowering.py` 为准。

## 与其他几篇的关系

本篇是其余编译器教程的算子前置知识。Inductor 的输入就是一张由 `aten.*` 算子组成的计算图，理解每个算子在做什么，是理解 Inductor 怎样 lower 它们的前提。

- [Inductor 编译器](../01-Inductor编译器/)：本篇每个算子的"Inductor 视角"标注（pointwise、reduction、template、fallback）直接对应 Inductor 的 lowering 路径。
- [Triton 编译器](../04-Triton编译器/)：Inductor 默认生成 Triton kernel，算子的类别决定了它走哪条代码生成路径。
- [MLIR 编译器基础设施](../05-MLIR基础设施/)：Triton 本身基于 MLIR 构建，理解底层的 IR 有助于建立完整的技术栈视图。

