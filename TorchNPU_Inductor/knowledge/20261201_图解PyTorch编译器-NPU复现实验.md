# PyTorch Inductor 编译器：NPU 复现实验笔记

> 这份笔记不是把原笔记中的 GPU 数字替换成 NPU 数字，而是沿着原笔记的 13 章问题，在昇腾 NPU 上重新做一遍，并解释每一步为什么这样做、产物说明什么、结果为什么会这样。
>
> 阅读时可以把每一章都分成四部分：**要解决的问题 → 实验设计 → 产物和数字 → 原因分析**。原笔记的结论只作为待验证的假设，不作为本次结论。
>
> 原始结果：[server-results/npu-compiler-notes/20261201_shengteng116](../../server-results/npu-compiler-notes/20261201_shengteng116)。实验脚本：[server-scripts/benchmark-diagnosis/20261201_npu_compiler_notes](../../server-scripts/benchmark-diagnosis/20261201_npu_compiler_notes)。

## 实验环境、主线与读数方法

### 环境

本次使用 `shengteng116` 上的 Ascend 910B3。单卡有 40 个 AI Core 和 64 GiB HBM，不同批次使用物理卡 1、2、3、4、6；容器通过设备映射后都显示为 `npu:0`，所以日志中的 `device=0` 不应直接理解为物理 0 号卡。

| 组件 | 版本 |
|---|---|
| CANN | 9.3.0-beta.1 |
| torch | 2.13.0+cpu |
| torch_npu | 2.13.0.post1+gitddd0c9f |
| Triton / triton-ascend | 3.6.0 / 3.6.0.post2 |
| bishengir-compile | 2.0.0 |
| Inductor NPU 代码生成后端 | `triton_experimental` |

所有 Python 命令都在代码工作区执行 `source env.sh` 后运行。每项实验有独立的 Inductor、Triton 和 debug 缓存，避免旧缓存改变冷启动时间；只有第 9 章刻意共享缓存来观察跨进程复用。

### 本次实际走的编译链

```mermaid
flowchart TB
    A["Python 函数"] --> B["Dynamo<br/>FX Graph + Guard"]
    B --> C["AOTAutograd<br/>ATen、分解、函数化；训练时处理反向"]
    C --> D["Inductor lowering<br/>inner_fn、范围、缓冲区"]
    D --> E["Inductor scheduler<br/>依赖分析与融合"]
    E --> F["triton_experimental<br/>Triton kernel + Python wrapper"]
    F --> G["triton-ascend<br/>TTIR、TTAdapter、MLIR"]
    G --> H["bishengir-compile + CANN"]
    H --> I["Ascend 910B3 可执行代码"]
```

这条链里有三种容易混淆的“原生代码”：

1. PyTorch eager 直接调用的 ATen/ACLNN 算子，例如 Add、ReLU、ReduceSum；
2. Inductor 生成的 Triton kernel，例如 `triton_unk_fused_add_relu_sum_0`；
3. Inductor 生成的 Python wrapper，它负责分配缓冲区，并按顺序调用原生矩阵乘和 Triton kernel。

后文比较“eager 与 compiled”时，实际是在比较第一条路径与“第二、第三条混合”的路径，而不是单纯比较 Python 与机器码。

### 时间和显存怎么测

- 稳态时间：使用 `torch.npu.Event`，每组通常测 5 轮，每轮 20 次调用，取中位数。它主要反映设备执行时间。
- 冷启动：调用前后都同步，记录墙钟，包含抓图、编译、自动调优和第一次真实执行。
- CPU 提交时间：从调用返回到同步前的墙钟，用来分析第 11 章的 kernel 启动开销。
- 显存：预热后重置峰值统计，再测一次调用的峰值增量。它不是进程总 HBM 占用。
- 正确性：与 eager 输出比较最大绝对误差。规约顺序改变可能带来小误差，但数千、数万的差异绝不是浮点舍入问题。

不同批次会有少量主机和频率抖动，因此约 1% 的差异只作现象记录，不强行解释成稳定优化。

# Inductor是什么 主要解决什么问题？

Inductor 的目标不是“把所有运算都变成 Triton”，而是从整张计算图出发，选择哪些运算调用原生实现、哪些运算生成新 kernel、哪些中间结果可以只在芯片上短暂存在。它可能减少显存读写、减少 kernel 启动、减少保存给反向传播的数据，也可能因为生成的 kernel 不如原生实现而变慢。

因此，本次始终同时问三个问题：

1. **图上做了什么优化？** 看 FX、IR 和融合日志。
2. **最后真正执行了什么？** 看 wrapper、Triton 源码和 profiler。
3. **优化是否转化为收益？** 看设备时间、CPU 时间、显存和正确性。

---

## 第 1 章 为什么需要编译器：融合的动机

### 1.1 函数是什么

本章使用一个简单的完整函数：

```python
def f(x, y):
    return torch.relu(x @ y + 1).sum(dim=1)
```

输入为：

- `x`：4096×1024，float32；
- `y`：1024×4096，float32；
- 中间矩阵 `x @ y`：4096×4096，float32，占 64 MiB；
- 最终输出：4096 个 float32，每行一个数，占 16 KiB。

函数包含四个运算：

```text
① 矩阵乘：x @ y
② 加 1
③ ReLU
④ 每行求和
```

### 1.2 时间花在什么地方

先看不使用 Inductor 的原始 eager 路径。完整函数总时间为 **669.509 μs**。用 profiler 拆分后，各部分如下：

| 阶段 | 时间 | 占完整函数比例 | 说明 |
|---|---:|---:|---|
| 矩阵乘 | 478.210 μs | 71.42% | 原生 MatMul kernel |
| 加 1 | 30.588 μs | 4.57% | 原生 Add kernel |
| ReLU | 27.522 μs | 4.11% | 原生 ReLU kernel |
| 每行求和 | 43.028 μs | 6.43% | 原生 ReduceSum kernel |
| **尾部合计** | **101.138 μs** | **15.10%** | 加 1、ReLU、求和三个 kernel |
| 其他开销 | 90.161 μs | 13.46% | 调用、调度、启动和异步差异 |
| **完整函数** | **669.509 μs** | **100%** | NPU Event 稳态中位数 |

因此，时间由三部分组成：

```text
矩阵乘 478.210 μs
+ 尾部三个算子 101.138 μs
+ 其他开销 90.161 μs
= 完整函数 669.509 μs
```

矩阵乘是主要计算，但它不是本章融合优化的对象。加 1、ReLU、求和这三步计算量较小，却各自都要读取和写入整块 4096×4096 矩阵，并各启动一次 kernel。它们是 Inductor 可以尝试优化的部分。

eager 执行时，中间矩阵 C、D、E 分别来自矩阵乘、加 1、ReLU。D、E 写回 HBM 后，下一步马上又读回来。融合要消除的正是这些中间读写和额外启动。

### 1.3 Inductor 编译收益及其来源

#### 最终生成代码

Inductor 将加 1、ReLU、每行求和合成一个 Triton kernel，矩阵乘仍调用原生实现。[最终 output_code.py](../../server-results/npu-compiler-notes/20261201_shengteng116/ch01_final_profile_compiled/debug/torch_compile_debug/run_2026_12_01_14_59_06_953492-pid_1097813/torchinductor/model__0_inference_0.0/output_code.py) 的关键调用为：

```python
buf0 = empty_strided_npu((4096, 4096), (4096, 1), torch.float32)
extern_kernels.mm(arg0_1, arg1_1, out=buf0)

buf1 = empty_strided_npu((4096,), (1,), torch.float32)
triton_unk_fused_add_relu_sum_0.run(
    buf0, buf1, 4096, 4096, stream=raw_stream0)
```

这里没有 D、E 两块 64 MiB 中间矩阵，也没有 workspace 和第二个 combine kernel。add、ReLU、sum 在读取矩阵乘结果后，于同一个 kernel 内完成并直接累加。

#### 编译前后的完整函数时间

![完整函数原始与编译后的时间线](assets/npu-final-fusion-timing.svg)

| 阶段 | 原始 eager | Inductor 编译后 | 变化 |
|---|---:|---:|---:|
| 矩阵乘 | 478.210 μs | 478.205 μs | 基本不变 |
| 加 1 | 30.588 μs | 并入融合 kernel | 不再独立执行 |
| ReLU | 27.522 μs | 并入融合 kernel | 不再独立执行 |
| 每行求和 | 43.028 μs | 并入融合 kernel | 不再独立执行 |
| **尾部合计** | **101.138 μs** | **36.217 μs** | **节省 64.921 μs（64.18%）** |
| 其他开销 | 90.161 μs | 109.341 μs | 增加 19.180 μs |
| **完整函数** | **669.509 μs** | **623.763 μs** | **节省 45.746 μs（6.83%）** |

注：完整函数时间为 NPU Event 稳态中位数，预热 20 次后测 10 轮、每轮 100 次，冷编译和 autotune 不计入。算子时间来自 profiler；“其他开销”按总时间减去各算子时间计算。

#### 收益是怎么来的

1. **三个 kernel 变成一个**：加 1、ReLU、求和在同一个 Triton kernel 中执行，减少两次 kernel 启动以及中间结果交接。
2. **中间矩阵不再写回**：D、E 不再分别占用 64 MiB，也不需要在下一步重新读取。推理峰值显存增量从 **128.00 MiB** 降到 **64.64 MiB**，减少 **63.36 MiB（49.5%）**。
3. **尾部计算显著缩短**：尾部从 101.138 μs 降到 36.217 μs，节省 **64.921 μs**。
4. **完整函数净收益略小**：编译后的其他开销增加 19.180 μs，与尾部节省相抵：

```text
尾部节省 64.921 μs
− 其他开销增加 19.180 μs
= 完整函数净节省约 45.741 μs
```

这与 NPU Event 直接测得的完整函数稳态时间差 **45.746 μs** 基本一致。最终输出最大差为 0，没有 eager 回退。

本章的结论是：Inductor 的收益主要来自**减少中间结果读写和 kernel 启动**，而不是优化矩阵乘本身。后续章节继续分析 FX 图、Guard、IR、调度和 Triton 代码生成怎样形成这一结果。

---

## 第 2 章 Dynamo 抓图：字节码、帧与符号化执行

### 2.1 问题：编译器没看到完整函数，怎么做全局优化？

第 1 章的融合要求编译器提前知道“矩阵乘以后还要加 1、ReLU、求和”。如果像 eager 一样执行到哪一步才知道哪一步，就无法在矩阵乘之前规划后续融合。

但直接调用一次 `f` 来记录运算也不可行：矩阵乘会真的执行，约 172 亿次乘法一次也少不了。Dynamo 要解决的是：**怎样执行这段 Python 的控制流程，却不真正执行其中的张量计算？**

### 2.2 方法：接管函数执行，用 FakeTensor 记录运算

Python 调用函数时，不是直接逐字阅读源码，而是为函数建立一个帧，帧里有参数、局部变量和字节码。Dynamo 通过帧求值机制在真正执行前接管这个帧，逐条解释字节码。

对于普通 Python 对象，它按正常语义处理；对于张量，则创建带有形状、stride、dtype、设备等元信息的 FakeTensor。FakeTensor 没有真实数据，因此：

- `x @ y` 只记录一个矩阵乘节点，并推导输出形状 4096×4096；
- `+1` 记录 add；
- `torch.relu` 记录 relu；
- `.sum(dim=1)` 记录 sum，并推导输出形状 4096。

这就是符号化执行：走了一遍函数，但没有做真实矩阵乘。

### 2.3 本次抓到的产物

原始 [Python 字节码](../../server-results/npu-compiler-notes/20261201_shengteng116/ch01_02/bytecode.txt) 已保存。`torch._dynamo.explain` 报告 1 张图、0 次图中断；[Dynamo FX 图](../../server-results/npu-compiler-notes/20261201_shengteng116/ch01_02/dynamo_graph_0.py) 为：

```python
def forward(self, L_x_, L_y_):
    matmul = L_x_ @ L_y_
    add = matmul + 1
    relu = torch.relu(add)
    sum_1 = relu.sum(dim=1)
    return (sum_1,)
```

这张图与源代码一一对应，但它已经是数据结构：每个节点有操作类型、输入和输出，后续编译器不必再理解 Python 的 `@`、方法调用或属性查找。

`explain` 的编译指标显示，字节码追踪约 10 ms。这个时间远小于真实编译和首次执行，因为此处只处理图和元信息。真正的矩阵乘发生在生成的 wrapper 被调用以后。

### 2.4 一张图怎样变成后续所有产物

本次 debug trace 把各阶段保存在同一目录中：

```text
Dynamo / AOT 层       fx_graph_readable.py
图变换后             fx_graph_transformed.py
Inductor lowering    ir_pre_fusion.txt
调度融合后           ir_post_fusion.txt
最终代码             output_code.py
```

第 1 章 wrapper 中的 `fused_add_relu_sum` 并不是 Dynamo 起的名字。Dynamo 只负责把四个运算完整抓下来；后面的 AOTAutograd、lowering 和调度器才逐步决定它们如何融合。

### 2.5 这种方法的边界

FakeTensor 能回答“输出形状是什么”，不能回答“这个数到底大于 0 还是小于 0”。因此普通张量运算可以抓图，而依赖真实数值的 `if h.mean() > 0` 无法直接符号化执行。第 3 章的图中断实验会实际展示这个边界。

下一章还要解决另一个问题：第一次抓图用了 4096 行输入，第二次换成 2048 行时，旧图和旧 kernel 能不能继续用？这就是 Guard 和动态形状的职责。

---

## 第 3 章 guard 与动态形状：编译结果什么时候还能用

### 3.1 问题：不必比较输入数据，怎样判断旧编译结果仍适用？

第一次编译时，Dynamo 和 Inductor 利用了输入的许多属性：形状、stride、dtype、设备、`requires_grad`，甚至还使用了 `torch.relu` 这个函数对象。下一次调用时，如果这些属性变化，旧代码可能不再正确。

逐元素比较两个输入显然没有必要：图并不关心 x 的每个数，只关心生成代码时做过的假设。Guard 就是这些假设组成的检查列表。

### 3.2 本次 Guard 的内容与成本

[Guard 日志](../../server-results/npu-compiler-notes/20261201_shengteng116/logs/ch01_02.log) 第 44～74 行是 `f` 第一次编译后安装的全部 Guard，原文如下。只去掉了每行开头的日志前缀、`accessed_by=…`/`tag_safe=…` 这类访问器信息和结尾重复的代码位置注释；`GLOBAL_STATE` 里 autocast 的两个长数组用 … 代替。

```text
GUARDS:
TREE_GUARD_MANAGER:
+- RootGuardManager
| +- LAMBDA_GUARD: torch._functorch.aot_autograd.utils.top_saved_tensors_hooks ids == None
| +- GLOBAL_STATE: ___check_global_state() against {"allow_bf16_reduce":0,"allow_fp16_reduce":0,"allow_tf32":false,"autocast_state":{"cached_enabled":true,"dtype":[…],"enabled":[…]},"default_dtype":6,"deterministic_algorithms":false,"deterministic_algorithms_warn_only":false,"grad_mode":true,"num_threads":256,"torch_function":true,"torch_function_all_disabled":false}
| +- TORCH_FUNCTION_MODE_STACK: ___check_torch_function_mode_stack()
| +- DEFAULT_DEVICE: utils_device.CURRENT_DEVICE == None
| +- GuardManager: source=L['x'], type=<class 'torch.Tensor'>
| | +- TENSOR_MATCH: check_tensor(L['x'], Tensor, DispatchKeySet(PrivateUse1, BackendSelect, ADInplaceOrView, AutogradPrivateUse1), torch.float32, device=0, requires_grad=False, size=[4096, 1024], stride=[1024, 1])
| | +- DIMENSION_DYNAMIC_MARKING_GUARD: hasattr(L['x'], '_dynamo_dynamic_indices') == False
| | +- DIMENSION_DYNAMIC_MARKING_GUARD: hasattr(L['x'], '_dynamo_weak_dynamic_indices') == False
| | +- DIMENSION_DYNAMIC_MARKING_GUARD: hasattr(L['x'], '_dynamo_unbacked_indices') == False
| | +- DIMENSION_DYNAMIC_MARKING_GUARD: hasattr(L['x'], '_dynamo_strict_unbacked_indices') == False
| | +- DIMENSION_DYNAMIC_MARKING_GUARD: hasattr(L['x'], '_dynamo_static_indices') == False
| | +- NO_TENSOR_ALIASING: check_no_aliasing(L['x'], L['y'])
| +- GuardManager: source=L['y'], type=<class 'torch.Tensor'>
| | +- TENSOR_MATCH: check_tensor(L['y'], Tensor, DispatchKeySet(PrivateUse1, BackendSelect, ADInplaceOrView, AutogradPrivateUse1), torch.float32, device=0, requires_grad=False, size=[1024, 4096], stride=[4096, 1])
| | +- DIMENSION_DYNAMIC_MARKING_GUARD: hasattr(L['y'], '_dynamo_dynamic_indices') == False
| | +- DIMENSION_DYNAMIC_MARKING_GUARD: hasattr(L['y'], '_dynamo_weak_dynamic_indices') == False
| | +- DIMENSION_DYNAMIC_MARKING_GUARD: hasattr(L['y'], '_dynamo_unbacked_indices') == False
| | +- DIMENSION_DYNAMIC_MARKING_GUARD: hasattr(L['y'], '_dynamo_strict_unbacked_indices') == False
| | +- DIMENSION_DYNAMIC_MARKING_GUARD: hasattr(L['y'], '_dynamo_static_indices') == False
| | +- NO_TENSOR_ALIASING
| +- GuardManager: source=G['torch'], type=<class 'module'>
| | +- ID_MATCH: ___check_obj_id(G['torch'], 281473041822272), type=<class 'module'>
| | +- GuardManager: source=G['torch'].relu, type=<class 'builtin_function_or_method'>
| | | +- ID_MATCH: ___check_obj_id(G['torch'].relu, 281473032557952), type=<class 'builtin_function_or_method'>
Guard eval latency = 44.37 us
```

按类型读这张表：

| Guard | 检查什么 |
|---|---|
| `TENSOR_MATCH` | 输入的类型、dispatch key、dtype、设备、`requires_grad`、size、stride，就是 3.1 说的“抓图时用到的输入属性” |
| `DIMENSION_DYNAMIC_MARKING_GUARD` | 输入没有被 `mark_dynamic` 等手段标过动态维；x、y 各 5 条，对应 5 种标记方式 |
| `NO_TENSOR_ALIASING` | x 和 y 的存储不重叠 |
| `ID_MATCH` | `G['torch']` 和 `G['torch'].relu` 仍是编译时那个对象，防止中途有人替换了 `torch.relu` |
| `GLOBAL_STATE` | grad mode、默认 dtype、deterministic、autocast、TF32、线程数等全局开关 |
| `TORCH_FUNCTION_MODE_STACK` / `DEFAULT_DEVICE` / `LAMBDA_GUARD` | 没有启用的 TorchFunctionMode、没有改默认设备、没有 saved_tensors_hooks |

多次日志中的 Guard eval latency 为 35.64、37.31、44.37 μs。与约 0.6 ms 的函数执行相比，它不是主要成本；但如果函数本身只有几微秒，Guard 也可能变得重要。

Guard 通过就直接复用进程内编译结果，不通过就重新抓图并编译一个新版本，旧版本仍保留。

### 3.3 `dynamic` 参数：三个取值，默认 `None`

| 取值 | 第一次编译 | 形状变化后 |
|---|---|---|
| `None`（默认，也叫自动动态） | 按具体形状编译，所有维度都是常数 | 哪一维变了，重编译时就把那一维换成符号；之后这一维取任何值都复用这个版本 |
| `True` | 第一次就把维度换成符号 | 符号覆盖的形状都复用；个别操作仍可能强制具体化 |
| `False` | 按具体形状编译 | 每种新形状都重编译；超过 `recompile_limit` 回退 eager |

这里的“符号”指 Inductor 图里的 `s77`、`s27` 这类变量：编译时不知道具体值，运行时由 wrapper 传进去。

`dynamic=True` 并不挑选维度：它把每个张量输入的每一维都尝试符号化，再由两条规则决定哪些维度共用同一个符号。一是 duck sizing，示例值相同的维度合并（3.6）；二是真实的形状约束，比如矩阵乘要求 x 的列数等于 y 的行数。大小为 0 或 1 的维度（例如 `[1, 1024]` 的 batch 维、`[0, 1024]` 这种没有行的空张量）默认仍按常数处理：1 参与广播规则，0 涉及空张量的运算语义，符号化会丢掉这些信息。

日志里的 FX 图签名直接体现了三种设置的区别：

| 设置 | x | y | `mm` 输出 |
|---|---|---|---|
| `None` 第 1 次 | `[4096, 1024]` | `[1024, 4096]` | `[4096, 4096]` |
| `None` 第 2 次 | `[s77, 1024]` | `[1024, 4096]` | `[s77, 4096]` |
| `True` 第 1 次 | `[s77, s27]` | `[s27, s77]` | `[s77, s77]` |
| `True` 第 2 次 | `[s77, s27]` | `[s27, s94]` | `[s77, s94]` |
| `True` + 关闭 duck sizing | `[s77, s17]` | `[s17, s94]` | `[s77, s94]` |

`None` 只把 guard 失败的那一维（x 的第 0 维）换成 `s77`，其余仍是常数；`True` 第一次就四个维度全是符号。`True` 第 1 次的 `mm` 输出被推成了 `[s77, s77]`，即一个方阵，因为 duck sizing 把 x 的行数和 y 的列数合并了，第 2 次编译才把它们分开。关闭 duck sizing 后，x 的列数和 y 的行数仍共用 `s17`，这来自矩阵乘本身的约束，与 duck sizing 无关。

### 3.4 实验设计：11 种行数、4 种动态设置

函数仍是 `relu(x @ y + 1).sum(dim=1)`。y 固定为 `[1024, 4096]`，x 为 `[行数, 1024]`，每次调用只改 x 的第 0 维，依次取 4096、2048、1024、512、256、128、64、32、16、8、8192；x 的第 1 维、y 的两个维度、dtype、设备都不变。输出是长度等于行数的一维张量。

本章四组实验都关闭了 NPU 后端的 `rsplit_outer`（`torch_npu._inductor.triton_experimental.config.rsplit_outer = False`）。默认路径在动态形状下有一个正确性问题，记录在同目录的 [torch_npu_rsplit动态形状错误](torch_npu_rsplit动态形状错误.md)，这里不展开。

脚本：[ch03_dynamic_recheck.py](../../server-scripts/benchmark-diagnosis/20261201_npu_compiler_notes/ch03_dynamic_recheck.py)。

### 3.5 编译次数：静态 8 版后回退 eager，动态 1～2 版

| `dynamic` | 编译次数 | 每次编译由什么触发 | 之后的行为 | 与 eager 的最大绝对误差 |
|---|---:|---|---|---:|
| `False` | 8 | 每换一种行数编译一版：4096 行 5.12 s，之后每版约 8.3～11.4 s | 第 9 种形状（16 行）达到上限，回退 eager；8 行和 8192 行也走 eager | ≤ 0.0078 |
| `None` | 2 | 第 1 次 4096 行静态编译 4.94 s；第 2 次由 2048 行触发，行数改为符号 `s77`，8.50 s | 其余 9 种形状直接复用，每次 0.36～11.9 ms | 0 |
| `True` | 2 | 第 1 次 5.25 s，第一次就是符号形状；第 2 次由 duck sizing 的一条 guard 触发（3.6），8.60 s | 其余形状复用 | ≤ 0.0078 |
| `True` + 关闭 duck sizing | 1 | 只在 4096 行时编译一次，5.28 s | 其余 10 种形状全部复用，每次 0.39～11.8 ms | ≤ 0.0078 |

静态路径第 9 次调用的日志：

```text
torch._dynamo hit config.recompile_limit (8)
```

`None` 第 2 次编译的日志给出了原因：

```text
Recompiling function f_sum ... triggered by the following guard failure(s):
- 0/0: tensor 'x' size mismatch at index 0. expected 4096, actual 2048
```

这正是 3.3 表格描述的行为：Dynamo 发现行数变了，于是把行数符号化后重编译，之后 8192 行这样的新形状也不再触发编译。四种设置里，只有 `False` 产生大量编译；其余三种都把 11 种形状压到 1～2 个版本，而且复用版本的输出与 eager 一致。

`dynamic=True` **不挑选**，它把每个张量输入的每一维都尝试符号化。之后“哪些维度共用同一个符号”由两条规则决定：

1. **duck sizing**：示例值相同的维度合并成一个符号（3.6 讲的那个）；
2. **真实的形状约束**：比如矩阵乘要求 `x.size(1) == y.size(0)`，这两维必然同号，关掉 duck sizing 也一样。

两个例外：大小为 0 或 1 的维度默认仍当常数（`ShapeEnv` 的 `specialize_zero_one=True`，因为 1 有广播语义、0 有空张量语义）；用 `mark_static_tensor` / `mark_static_index` 标过的张量或维度保持静态。

还有一个细节：动态版本生成之后，再输入最初的 4096 行也不会回到第一个静态版本。补一组 4096 → 2048 → 4096 → 1024 → 4096 的调用（[结果](../../server-results/npu-compiler-notes/20261201_shengteng116/ch03_dyn_recheck_revisit/result.json)，这次是在默认 rsplit 路径下跑的，输出数据受 3.4 提到的后端问题影响，只看编译图数），编译图数始终停在 2，后两次 4096 都在 1.3 ms 内返回。Dynamo 按 guard 匹配来选版本，动态版本的 guard 对 4096 同样成立，所以最初的静态版本不会再被用到。

结果文件：[`False`](../../server-results/npu-compiler-notes/20261201_shengteng116/ch03_dyn_recheck_false_rsplit_off/result.json)、[`None`](../../server-results/npu-compiler-notes/20261201_shengteng116/ch03_dyn_recheck_auto_rsplit_off/result.json)、[`True`](../../server-results/npu-compiler-notes/20261201_shengteng116/ch03_dyn_recheck_true_rsplit_off/result.json)、[`True` + 关闭 duck sizing](../../server-results/npu-compiler-notes/20261201_shengteng116/ch03_dyn_recheck_explicit_rsplit_off/result.json)。

### 3.6 duck sizing：为什么 `dynamic=True` 也编译了两次

按 3.3 的定义，`dynamic=True` 第一次就把维度符号化，之后行数怎么变都不该重编译。实际却编译了 2 次，原因是一个叫 duck sizing 的默认行为。

**它是什么**：符号化时，如果两个维度在示例输入上大小相等，Dynamo 就给它们分配同一个符号，并加一条“两者必须相等”的 guard。名字来自 duck typing：大小一样，就当成同一个大小。

**为什么要有它**：很多模型里的维度确实相等，比如方阵的行列、`h` 和 `h.T` 的两个维度。合并后符号更少，形状推导更简单。

**本例怎么触发的**：第一次调用 x 是 `[4096, 1024]`、y 是 `[1024, 4096]`，四个维度两两相等：

| 维度 | 示例值 | 分到的符号 | 合并是否合理 |
|---|---:|---|---|
| x 的行数 | 4096 | `s77` | — |
| y 的列数 | 4096 | `s77` | 不合理：x 的行数和 y 的列数没有关系，只是碰巧相等 |
| x 的列数 | 1024 | `s27` | 合理：矩阵乘本来就要求二者相等 |
| y 的行数 | 1024 | `s27` | 同上 |

于是 guard 多了一条 `y.size()[1] == x.size()[0]`。第二次 x 变成 2048 行、y 仍是 4096 列，`2048 == 4096` 不成立，重编译。日志原话：

```text
- 0/0: y.size()[1] == x.size()[0]
  # duck sizing added this equality because these variables had the same size 4096
  (to avoid this specialization, set torch.fx.experimental._config.use_duck_shape = False)
```

重编译时 Dynamo 已知这条等式被违反过，不再合并，两者各拿独立符号，之后不再重编译。

**为什么 `None` 没碰到它**：`None` 第一次是纯静态编译，没有符号；第二次只把 x 的行数变成 `s77`，其他维度仍是常数 1024、4096，2048 没有可以合并的对象。duck sizing 只在两个维度同时被符号化且示例值相等时才起作用。

**怎么关**：`torch.fx.experimental._config.use_duck_shape = False`（默认 `True`）。关掉后就是 3.5 表里的第 4 行，11 种形状只编译 1 次。代价是一般情况下符号更多，真正相等的维度编译器也用不上了。

duck sizing 猜错的代价是多编译一次，之后结果仍然正确。

### 3.7 图中断：为什么数据分支既破坏融合又增加同步

进一步把函数改为：

```python
h = x @ y + 1
if h.mean() > 0:
    print("positive")
return torch.relu(h).sum(dim=1)
```

`h.mean()` 是 FakeTensor 无法回答的数值问题，Dynamo 只能在 `if` 前切开：

```mermaid
flowchart LR
    A["图1：mm、add、mean、gt"] --> B["取得真实判断值<br/>Python 执行 if"]
    B --> C["图2：ReLU、sum"]
```

[图中断结果](../../server-results/npu-compiler-notes/20261201_shengteng116/ch03_graph_break/result.json)：

- 2 张图、1 次图中断；
- 日志原因为 `Data-dependent branching`；
- 第一段生成 `fused_add_gt_mean`，第二段生成 `fused_relu_sum`；
- eager 为 723.66 μs，compiled 为 2,530.38 μs，约慢 3.50 倍。

慢的原因不只是 add 和 ReLU 被切到不同图中，还包括：Python 必须等待 NPU 把 `h.mean()>0` 的真实结果算出来，才能决定分支。设备计算与 Python 控制流之间插入了一次同步。

### 3.8 本章结论

- Guard 检查本身有效，静态重编译上限也符合预期；
- `dynamic` 只有 `None`、`True`、`False` 三个取值，默认 `None`。本例 11 种形状：`False` 编译 8 版后回退 eager，`None` 和 `True` 编译 2 版，`True` 加关闭 duck sizing 只编译 1 版，复用版本的输出都与 eager 一致；
- 动态版本一旦生成，Dynamo 按 guard 匹配选版本，最初的静态版本不会再被用到；
- duck sizing 会把示例时大小相等的维度合并成同一个符号，猜错时多编译一次，结果仍然正确；
- 数据依赖分支会切断融合并引入同步，应该优先改写为 `torch.where` 等无分支运算。

到这里，前向图的获取和复用已经清楚。下一章转向训练：反向传播并不写在函数 `f` 里，编译器怎样提前得到它？

---

## 第 4 章 AOTAutograd：提前编译反向传播

AOTAutograd 是夹在 Dynamo 和 Inductor 之间的一层。它的主职是提前把反向传播编译出来：不等 `backward()` 被调用，就在编译前向时把前向和反向一起追成联合图，再切成前向图、反向图和两者之间要保存的中间量。本章讲的就是这件事。

除此之外，它还负责把 Dynamo 交出来的图规范化成 Inductor 能用的样子：统一成 ATen 算子、把原地修改函数化、按 Inductor 给的分解表拆算子。这部分和反向无关，放在第 5 章。维护者在官方论坛的概括是：它负责反向，同时也负责函数化、张量子类、dispatcher 里实现的其他 PyTorch 行为（如 functorch、AMP）的追踪，以及把图从 torch IR 规范化为 ATen IR（[How does torch.compile work with autograd?](https://dev-discuss.pytorch.org/t/how-does-torch-compile-work-with-autograd/1621)）。

### 4.1 问题：前向执行前，怎样决定给反向留下什么？

训练时，调用 `backward()` 之前，前向必须保留一些中间结果。例如 ReLU 的反向需要知道哪些位置小于等于 0；矩阵乘的反向需要 x 和 y。

如果等调用 `backward()` 时才编译反向，就太晚了：前向已经决定了保留哪些张量。AOTAutograd 因此在编译前向时，就用 FakeTensor 把前向和反向都追一遍，形成联合图，再切成：

- 运行时先执行的前向图；
- 调用 `backward()` 时执行的反向图；
- 两图之间必须保留的 saved tensors。

### 4.2 不调用 `backward()`，反向图也会编译吗？

如果一次都不调用 `backward()`，反向传播的编译还会不会做？反向的 kernel 会不会跑？分三条回答。

- **反向图会被编译，哪怕从不调用 `backward()`。** 只要输入 `requires_grad=True` 且 grad mode 开着，第一次调用编译函数时，AOTAutograd 就在前向返回之前把前向图和反向图都编完。本次[训练日志](../../server-results/npu-compiler-notes/20261201_shengteng116/logs/ch04_train_default.log)的时间线，全部发生在脚本第一次 `fn(x, y)` 内部，那时还没调用过 `backward()`：

  ```text
  13:09:52.5  AOTAutograd cache miss，开始追踪联合图 def forward(self, primals, tangents)
  13:09:53.5  拆成 Forward graph 0 和 Backward graph 0
  13:09:56.9  model__0_forward_1 编译完成
  13:10:03.8  model__0_backward_3 编译完成
  ```

  所以训练函数的第一次前向要等两张图都编完才返回，哪怕这次只打算做前向。
- **反向 kernel 不会执行。** 编好的反向函数挂在输出的 `grad_fn` 上，只有 `loss.backward()` 才会让 autograd 引擎去跑它。只做 forward 就只跑 forward 的 kernel。
- **不需要梯度时，连编译都不做。** 输入 `requires_grad=False` 时（第 1 章的推理实验），产物里只有一张 `model__0_inference` 图，没有反向。

### 4.3 默认优化：保留 1 字节掩码，而不是 4 字节 ReLU 输出

ReLU 输出有 4096×4096 个 float32，占 64 MiB。反向实际上只需要知道每个位置是否 `<=0`，这个判断每位置只占 1 字节，合计 16 MiB。

本次 [前向 FX 图](../../server-results/npu-compiler-notes/20261201_shengteng116/ch04_train_default/debug/torch_compile_debug/run_2026_12_01_13_09_35_244701-pid_965496/torchinductor/model__0_forward_1.0/fx_graph_readable.py) 确实多出：

```python
le = torch.ops.aten.le.Scalar(relu, 0)
return (sum_1, le, ...)
```

生成 kernel 名为：

```text
triton_unk_fused_add_relu_sum_threshold_backward_0
```

也就是说，前向在计算 ReLU 和求和时，顺手生成 bool 掩码 `le`，反向图直接读取它。这就是 min-cut rematerialization 在“保存、移动、重算”之间做出的选择。

### 4.4 实验设计：比较 eager、默认编译和尽量重算

让 x、y 都为 `requires_grad=True`，预热后分三步测量：

1. 前向刚结束、输出仍存活时，除最终输出外额外保留多少数据；
2. 完整前向加 `out.sum().backward()` 的设备时间；
3. 输出和 x/y 梯度是否与 eager 一致。

另外设置 `torch._functorch.config.activation_memory_budget=0`，让编译器尽量不在前向保存中间结果，反向需要时重新计算。

结果文件：[eager](../../server-results/npu-compiler-notes/20261201_shengteng116/ch04_train_eager/result.json)、[默认编译](../../server-results/npu-compiler-notes/20261201_shengteng116/ch04_train_default/result.json)、[强制重算](../../server-results/npu-compiler-notes/20261201_shengteng116/ch04_train_recompute/result.json)。

### 4.5 结果：省显存与省时间可以同时成立，但重算有明确代价

| 方式 | 前向额外保留量 | 前向+反向中位数 | 正确性 |
|---|---:|---:|---|
| eager | 约 64 MiB | 1,802.35 μs | 基准 |
| 默认 AOTAutograd + Inductor | 约 16 MiB | 1,638.02 μs | 输出和 x/y 梯度差均为 0 |
| 强制重算 | 约 0 | 2,264.82 μs | 输出差 0.0078125，梯度差为 0 |

测量字节数有 16 KiB 的基线波动，所以保留量按实际张量大小取整。

默认编译比 eager 快约 10%，说明 bool 掩码和前向融合不仅省显存，也减少了反向准备工作的开销。强制重算比默认编译慢约 38.3%，其 [反向 FX 图](../../server-results/npu-compiler-notes/20261201_shengteng116/ch04_train_recompute/debug/torch_compile_debug/run_2026_12_01_13_10_19_241388-pid_967538/torchinductor/model__0_backward_3.1/fx_graph_readable.py) 中重新出现矩阵乘、add 和 ReLU，解释了为什么时间增加。

### 4.6 本章结论

本章在 NPU 上完整复现了原笔记的因果链：

```text
编译时提前追反向
→ 知道前向真正需要保存什么
→ 便宜的比较提前做，只保存 bool 掩码
→ 64 MiB 降为 16 MiB
→ 默认训练路径加速
```

也验证了另一个方向：一点不保存并不等于最优，重复矩阵乘会让训练明显变慢。

下一章看 AOTAutograd 交出来的这张 aten 图是怎么从 Python 写法变过来的，以及它怎样被进一步简化。PyTorch 有几千个算子，Inductor 并不需要给每一个都写一套生成规则，关键是分解、函数化和必要时的原生回退。

---

## 第 5 章 分解与函数化：把三千多个算子变成少数基础形式

### 5.1 问题：Python 写法很多，编译器究竟统一到哪一层？

同一件事在 Python 里有多种写法：

```python
torch.softmax(h, dim=1)
torch.nn.functional.softmax(h, dim=1)
h.softmax(dim=1)
```

编译器不按写法来支持。AOTAutograd 追踪时把这些入口统一成 ATen 节点，例如 `aten._softmax`，同一次追踪里再把大算子分解成基础算子（5.2），把原地修改改成普通运算（5.3）。

### 5.2 统一到 ATen，再分解成基础算子

下面用 `torch.softmax(torch.relu(x @ y + 1), dim=-1)` 这一个函数看 Inductor 收到的图是怎么变出来的。

**第一步，统一到 ATen。** Dynamo 交出来的图还是 Python 写法（[dynamo_graph_0.py](../../server-results/npu-compiler-notes/20261201_shengteng116/ch05_softmax_dynamo_graph/dynamo_graph_0.py)）：

```python
def forward(self, L_x_: "f32[4096, 1024]", L_y_: "f32[1024, 4096]"):
    l_x_ = L_x_
    l_y_ = L_y_
    matmul: "f32[4096, 4096]" = l_x_ @ l_y_;  l_x_ = l_y_ = None
    add: "f32[4096, 4096]" = matmul + 1;  matmul = None
    relu: "f32[4096, 4096]" = torch.relu(add);  add = None
    softmax: "f32[4096, 4096]" = torch.softmax(relu, dim = -1);  relu = None
    return (softmax,)
```

AOTAutograd 用 FakeTensor 把这张图在 `__torch_dispatch__` 下重新跑一遍，每个 Python 调用都经过 dispatcher 落到真正要执行的 aten 算子上，记录下来，于是变成纯 aten 图（[fx_graph_readable.py](../../server-results/npu-compiler-notes/20261201_shengteng116/ch05_softmax_stages_v2/debug/torch_compile_debug/run_2026_12_01_16_59_01_263039-pid_1166133/torchinductor/model__1_inference_1.1/fx_graph_readable.py)）：

```python
mm: "f32[4096, 4096]" = torch.ops.aten.mm.default(arg0_1, arg1_1);  arg0_1 = arg1_1 = None
add: "f32[4096, 4096]" = torch.ops.aten.add.Tensor(mm, 1);  mm = None
relu: "f32[4096, 4096]" = torch.ops.aten.relu.default(add);  add = None
_softmax: "f32[4096, 4096]" = torch.ops.aten._softmax.default(relu, -1, False);  relu = None
```

`torch.softmax`、`F.softmax`、`h.softmax()` 到这一步都是同一个 `aten._softmax`。这张图里 `_softmax` 还没有被拆，原因见第三步。

**第二步，分解。** Inductor 每支持一个算子就要写一段规则，上千个 ATen 算子一个一个写，工作量太大。办法是把大算子换成基础算子的组合。PyTorch 里登记了很多这样的分解规则，比如 softmax 的规则是“减去行最大值、求 exp、除以行的和”；Inductor 从中挑出一张表交给 AOTAutograd，上面那次追踪每遇到一个算子就查这张表，表里有就换成小算子再记录。

y 取 `[1024, 128]` 时，Inductor 收到的图是（[fx_graph_readable.py](../../server-results/npu-compiler-notes/20261201_shengteng116/ch05_softmax_stages_v2/debug/torch_compile_debug/run_2026_12_01_16_59_01_263039-pid_1166133/torchinductor/model__0_inference_0.0/fx_graph_readable.py)）：

```python
mm: "f32[4096, 128]" = torch.ops.aten.mm.default(arg0_1, arg1_1);  arg0_1 = arg1_1 = None
add: "f32[4096, 128]" = torch.ops.aten.add.Tensor(mm, 1);  mm = None
relu: "f32[4096, 128]" = torch.ops.aten.relu.default(add);  add = None
amax: "f32[4096, 1]" = torch.ops.aten.amax.default(relu, [-1], True)
sub: "f32[4096, 128]" = torch.ops.aten.sub.Tensor(relu, amax);  relu = amax = None
exp: "f32[4096, 128]" = torch.ops.aten.exp.default(sub);  sub = None
sum_1: "f32[4096, 1]" = torch.ops.aten.sum.dim_IntList(exp, [-1], True)
div: "f32[4096, 128]" = torch.ops.aten.div.Tensor(exp, sum_1);  exp = sum_1 = None
```

`_softmax` 不见了，换成 amax、sub、exp、sum、div 五个基础算子，前三行没变。拆开反而可能更快：整体的 softmax 对 Inductor 是黑盒，没法和别的运算合并；拆成小算子以后才能和前面的加 1、ReLU 融进一个 kernel。

**第三步，后端可以少拆。** 第一步那张 aten 图就是 y 取 `[1024, 4096]` 时 Inductor 收到的最终样子：`_softmax` 原样保留，没拆。原因是 torch_npu 在 [decomposition.py](../../inductor-meta-worktree/pytorch/torch_npu/_inductor/decomposition.py) 第 759 行给 `_softmax` 的分解规则加了一个行宽判断：沿 `dim` 的宽度超过 `softmax_aclnn_max_fuse_numel`（默认 256）就不拆，因为宽行做不成持久化规约，Triton 版比 aclnnSoftmax 慢 2.5～2.8 倍；窄行才拆开参与融合。保留的 `_softmax` 到生成代码时就是一个外部调用，前后能融的只有 add 和 ReLU：eager 634.50 μs，compiled 642.83 μs，最大差 0。

这就是“公共终点、各后端自己拿主意”。PyTorch 定了核心 ATen 算子集作为大家都认的终点，softmax 本身就在核心集里，因为很多芯片有现成的快实现；Inductor 默认拆它，是因为它自己生成代码，拆得越细合并机会越多；torch_npu 则按行宽决定拆不拆。拆不了、也不会生成的算子直接调用原 kernel，不参与融合，这叫 fallback。

### 5.3 函数化：原地修改怎么处理

把加 1 写成原地加，并把 ReLU 的结果也返回：

```python
h = x @ y
h.add_(1)
r = torch.relu(h)
return r, r.sum(dim=1)
```

```mermaid
flowchart LR
    h["h = x @ y"] --> r["r = relu(h)"]
    h --> add_["add_ = h.add_(1)"]
    add_ -. "返回值没人用" .-> drop["丢弃"]
    r --> sum["sum(dim=1)"]
    r --> out["返回"]
    sum --> out
```

只看箭头，r 直接连在 h 上，和 `add_` 之间没有任何关系；可 r 必须等 `add_` 做完才能算，否则读到的是还没加 1 的 h。而且两个张量可能共用一块显存（`h[0]` 是 h 的第一行），改了 h 别人也跟着变，每一步分析都得带着这层关系。

办法是不让图里出现原地修改：把 `h.add_(1)` 改写成 `h + 1` 得到新张量，后面用到 h 的地方都换成它，依赖就回到了箭头上。这叫函数化，发生在 AOTAutograd 追踪时。本例交给 Inductor 的图变成了这样（[fx_graph_readable.py](../../server-results/npu-compiler-notes/20261201_shengteng116/ch05_inplace_return_output_code/debug/torch_compile_debug/run_2026_12_01_17_14_41_217922-pid_1171270/torchinductor/model__0_inference_0.0/fx_graph_readable.py)）：

```python
mm: "f32[4096, 4096]" = torch.ops.aten.mm.default(arg0_1, arg1_1);  arg0_1 = arg1_1 = None
add: "f32[4096, 4096]" = torch.ops.aten.add.Tensor(mm, 1);  mm = None
relu: "f32[4096, 4096]" = torch.ops.aten.relu.default(add);  add = None
sum_1: "f32[4096]" = torch.ops.aten.sum.dim_IntList(relu, [1])
return (relu, sum_1)
```

r 现在用的是 `add` 的结果，箭头从 add 连到 relu，图里没有原地节点。编译结果和 eager 的最大差为 0。

函数化只是改图，并不意味着一定要真的多申请一块内存。图里 `h + 1` 和 relu 看起来各产生一个新张量，但它们最后占不占内存、占哪块，由 Inductor 在生成代码时决定。这个函数有两种结果可以对照。

**复用。** 这个函数要返回 r，r 必须留下来。看它编出来的 wrapper（[output_code.py](../../server-results/npu-compiler-notes/20261201_shengteng116/ch05_inplace_return_output_code/debug/torch_compile_debug/run_2026_12_01_17_14_41_217922-pid_1171270/torchinductor/model__0_inference_0.0/output_code.py) 第 145～156 行）：

```python
buf0 = empty_strided_npu((4096, 4096), (4096, 1), torch.float32)
extern_kernels.mm(arg0_1, arg1_1, out=buf0)
buf1 = buf0; del buf0  # reuse
buf2 = empty_strided_npu((4096, ), (1, ), torch.float32)
triton_unk_fused_add_relu_sum_0.run(buf1, buf2, 4096, 4096, stream=raw_stream0)
return (buf1, buf2, )
```

`buf1 = buf0; del buf0  # reuse`：r 没有另开 64 MiB，直接用矩阵乘的缓冲区。融合 kernel 的第一个参数因此叫 `in_out_ptr0`，从它读矩阵乘结果、加 1、ReLU 后写回同一个指针（同一文件第 111～121 行）：

```python
tmp0 = tl.load(in_out_ptr0 + (r0_1 + 4096*x0), r0_mask & x0mask, eviction_policy='evict_first', other=0.0)
tmp2 = tmp0 + tmp1
tmp4 = npu_triton_helpers.maximum(tmp3, tmp2)
...
tl.store(in_out_ptr0 + (r0_1 + 4096*x0), tmp4, r0_mask & x0mask)
...
tl.store(out_ptr0 + (x0), tmp6, x0mask)
```

这正是 `h.add_(1)` 在 eager 里想要的效果：不新开显存，直接在 h 上改。

改的是输入时同理。`def f(x): x.add_(1); return x.sum()` 的调用者要看到 x 变了，函数化改成 `t = x + 1; out = t.sum()` 后 x 不会被碰，所以 AOTAutograd 在图末补一步 `copy_(x, t)` 写回 x（`out=` 变体一样处理）。图内部因此一律是纯计算，“改动别人”的效果统一在图末回放；Inductor 的 reinplace 步骤条件允许时会让算子直接写进 x，把这次拷贝省掉。

**内联消除。** 如果函数不返回 r、只返回 sum：

```python
h = x @ y
h.add_(1)
return torch.relu(h).sum(dim=1)
```

r 没人要，Inductor 把 add、relu、sum 融成一个 kernel，它从矩阵乘的 buf0 读，直接算完写出 4096 个和（[output_code.py](../../server-results/npu-compiler-notes/20261201_shengteng116/ch05_inplace_output_code/debug/torch_compile_debug/run_2026_12_01_17_13_13_916348-pid_1168860/torchinductor/model__0_inference_0.0/output_code.py) 第 208～223 行）：

```python
buf0 = empty_strided_npu((4096, 4096), (4096, 1), torch.float32)
extern_kernels.mm(arg0_1, arg1_1, out=buf0)
buf1 = empty_strided_npu((4096, ), (1, ), torch.float32)
workspace_0 = empty_strided_npu((163840, ), (1, ), torch.float32)
triton_unk_fused_add_relu_sum_0.run(buf0, buf1, workspace_0, 4096, 4096, stream=raw_stream0)
triton_unk_fused_add_relu_sum_1.run(workspace_0, buf1, 4096, 40, stream=raw_stream0)
```

wrapper 里只有矩阵乘的 buf0、4096 个和的 buf1 和规约用的小工作区，h 加 1 之后、ReLU 之后的两个中间结果根本没有出现过。

### 5.4 本章结论

- ATen 统一了 Python 的多种入口，统一、函数化、查分解表都发生在 AOTAutograd 追踪的过程中，其中分解表是 Inductor 提供的；
- 分解把大算子换成基础算子，拆开后才能和邻居融合；核心 ATen 算子集是公共终点，每个后端按自己的情况多拆或少拆，拆不了也不会生成的走 fallback；
- 910B3 上宽行 softmax 不拆，整体交给 aclnnSoftmax，成为融合边界；窄行才拆开参与融合；
- 原地修改由函数化改成普通运算，让依赖回到箭头上；要不要真占一块新显存由 Inductor 在生成代码时决定：中间结果要么复用现有缓冲区，要么根本不落地；改的是输入时，图末用 `copy_` 把结果写回输入。

下一章进一步看：add 和 ReLU 没有自己的缓冲区以后，在 Inductor 内部究竟以什么形式存在？

---

## 第 6 章 Inductor IR：用函数描述每个输出元素

第 5 章结束时，交给 Inductor 的是一张 aten 图。到生成代码之前，这张图先过一遍 pass，再 lowering 成 Inductor IR，最后由调度器决定怎么合成 kernel。本章讲 lowering。

### 6.1 问题：从“对整块矩阵做一次 add”到“一个数怎样计算”

FX 图中的 add 描述的是整块矩阵运算：

```text
add(mm, 1)，输出 4096×4096
```

如果每个算子都自带完整循环，把三个循环首尾拼接仍需要中间结果。Inductor lowering 换一种描述：只说明**给定一个位置，这个位置的值怎样算**。

对 add 来说，可以近似理解为：

```python
def inner_fn(index):
    i, j = index
    return load(buf0, i * 4096 + j) + 1

ranges = [4096, 4096]
```

对 ReLU 来说，不需要先从显存读取 add 的结果，只需在 add 的表达式外再套一层 `max(value, 0)`。对求和来说，还要额外记录：输出有 4096 个位置，每个输出要规约一行中的 4096 个数。规约（reduction）就是把一组数合成一个数，求和、求最大值都是；它的一个输出要吃一整行输入，没法用"给一个位置、算一个值"描述，后面 lowering 一节会讲它怎么处理。

### 6.2 lowering 怎么做：查表，逐个节点翻译

lowering 只是把“对整块做运算”改写成“某个位置怎么算”的函数。改写之后，下一个算子可以直接调用这个函数，不必读显存，上一个节点就不需要单独存在，这是融合的来源。下面要翻译的就是这张图（[fx_graph_readable.py](../../server-results/npu-compiler-notes/20261201_shengteng116/ch01_02/debug/torch_compile_debug/run_2026_12_01_13_05_54_504183-pid_936252/torchinductor/model__0_inference_0.0/fx_graph_readable.py)）：

```python
def forward(self, arg0_1: "f32[4096, 1024][1024, 1]npu:0", arg1_1: "f32[1024, 4096][4096, 1]npu:0"):
    mm: "f32[4096, 4096][4096, 1]npu:0" = torch.ops.aten.mm.default(arg0_1, arg1_1);  arg0_1 = arg1_1 = None
    add: "f32[4096, 4096][4096, 1]npu:0" = torch.ops.aten.add.Tensor(mm, 1);  mm = None
    relu: "f32[4096, 4096][4096, 1]npu:0" = torch.ops.aten.relu.default(add);  add = None
    sum_1: "f32[4096][1]npu:0" = torch.ops.aten.sum.dim_IntList(relu, [1]);  relu = None
    return sum_1
```

lowering 做的事就是翻译：FX 图里每个 aten 节点，按一张登记表换成 IR 节点。登记表是 `torch/_inductor/lowering.py` 里的 `lowerings` 字典，键是 aten 算子，值是翻译函数。登记的方式有三种：逐元素算子用 `register_pointwise(aten.relu)` 一行登记，规约用 `make_reduction("sum")`，需要特殊逻辑的用 `@register_lowering` 自己写函数。

`GraphLowering` 继承自 `torch.fx.Interpreter`，像解释器一样按顺序走一遍图，每类节点一个处理方法：

| 节点 | 做什么 |
|---|---|
| `placeholder`（输入） | 包成 `InputBuffer`，带上形状、步幅 |
| `call_function`（算子） | 查表，调用翻译函数，参数是已经翻译好的 IR 节点 |
| `get_attr`（常量、权重） | 标量变成常量，大张量注册成常量缓冲区 |
| `output`（输出） | realize 所有输出，再 `finalize()` 给每个缓冲区定布局 |

逐元素算子的翻译函数都是 `make_pointwise` 造的。`add`、`relu` 在 `lowering.py` 里就是两行登记：

```python
add = register_pointwise(aten.add, ...)   # 第 7694 行
relu = register_pointwise(aten.relu)      # 第 7972 行
```

`register_pointwise` 做的事：把算子名包成 `fn = ops_wrapper(name)`，交给 `make_pointwise(fn)` 得到一个叫 `inner` 的函数，再用 `register_lowering` 登记到表里。`GraphLowering` 遇到 `aten.relu` 时调用的就是这个 `inner`。下面按 `relu(add(mm, 1))` 走一遍，代码都是源码节选。

**第一步，`aten.mm`。** 查到它的 lowering，走外部库，返回一个带缓冲区 `buf0` 的节点。

**第二步，`aten.add.Tensor`。** 调用 `inner(buf0, 1)`。`make_pointwise` 里的 `inner`（第 707 行起，略去类型提升等分支）：

```python
loaders = [x.make_loader() for x in inputs]     # inputs 是 [buf0, 1]
ranges = inputs[0].get_size()                   # [4096, 4096]
def inner_fn(index):
    inputs_loaded = [load(index) for load in loaders]
    return fn(*inputs_loaded)                   # fn 是 ops.add
return Pointwise.create(device, dtype, inner_fn, ranges)
```

buf0 是一个 `Buffer`，`Buffer.make_loader()` 返回的函数是 `ops.load(buf0, index)`，所以这里的 `inner_fn` 就是“从 buf0 读、加 1”。返回的 `Pointwise` 节点没有缓冲区。

**第三步，`aten.relu.default`。** 又是同一个 `inner`，这次 `inputs = [add]`。关键在 `add.make_loader()`：`Pointwise.make_loader` 只有一行 `return self.inner_fn`，所以 relu 的 `loaders` 里装的直接就是 add 的 `inner_fn`。relu 的 `inner_fn` 展开后是：

```python
def inner_fn(index):
    tmp = ops.load('buf0', index)        # buf0 的 loader
    return ops.relu(ops.add(tmp, 1))     # add 的 inner_fn 被套进了 relu 的 fn
```

add 没有缓冲区，它的算法就这样被套进了 relu。换句话说，节点之间传递的不是算好的结果，而是算结果的闭包：add 通过 `make_loader()` 把自己的 `inner_fn` 交给 relu，relu 把它放进 `loaders`，自己 `inner_fn` 里那句 `load(index)` 调用的就是 add 的 `inner_fn`。走到图的输出时 relu 才被 realize，这时才分配 buf1。

**第四步，`aten.sum.dim_IntList`。** 它的 lowering 是 `make_reduction("sum")` 返回的 `inner`，源码节选：

```python
kwargs = _make_reduction_inner(x, axis=axis, keepdims=keepdims, ...)   # 解析保留维度、规约维度，构造 inner_fn
result = Reduction.create(reduction_type="sum", input_node=x, **kwargs)
result.realize()
```

`_make_reduction_inner` 构造的 inner_fn 收两个位置：`index` 是输出在第几行，`rindex` 是行内第几个；它同样通过 `x.make_loader()` 拿到 relu 的 `inner_fn`，用拼起来的位置 (i, j) 去调用。`Reduction` 节点再记下要合并的范围 `[4096]` 和方式 `'sum'`，并且创建后立刻 `realize()`，分配 buf1。

闭包套闭包是 lowering 时的样子，这时候什么都没算。生成循环体是在节点 realize 成 `ComputedBuffer` 之后：`loop_body.py` 的 `LoopBodyBlock` 把 `inner_fn` 用符号位置（`p0`、`p1`）执行一遍，执行时每个 `ops.load`、`ops.add`、`ops.relu` 调用都被录成 FX 图的一个节点，得到一张平铺的图；`ir_pre_fusion.txt` 里 op1 的 `op1_loop_body` 就是这张图的代码。到代码生成时（第 8 章），再把这张图用 Triton 的 ops 执行一遍，`ops.load` 变成 `tl.load`，外面套上遍历 `p0`、`p1` 的循环，就是一个 kernel。一个循环体对应一个 kernel，f 里只有 op1 有，op0 是外部库。

查表查不到的算子，顺序是分解优先、lowering 其次、fallback 最后：能拆成基础算子的在上一章追踪时就拆掉了；剩下没登记又不能拆的，直接调用原 kernel。

### 6.3 本次 IR：add 和 ReLU 已经内联进求和

[ir_pre_fusion.txt](../../server-results/npu-compiler-notes/20261201_shengteng116/ch01_02/debug/torch_compile_debug/run_2026_12_01_13_05_54_504183-pid_936252/torchinductor/model__0_inference_0.0/ir_pre_fusion.txt) 只剩两个主要节点：

| 节点 | 类型 | 输入 | 输出 |
|---|---|---|---|
| op0 | `ExternKernelSchedulerNode` | x、y | `buf0[4096,4096]`，64 MiB |
| op1 | `SchedulerNode(ComputedBuffer)` | buf0 | `buf1[4096]`，16 KiB |

op1 完整的循环体（同一文件第 31～44 行）：

```python
class op1_loop_body:
    var_ranges = {p0: 4096, p1: 4096}
    index0 = 4096*p0 + p1
    index1 = p0
    def body(self, ops):
        get_index = self.get_index('index0')
        load = ops.load('buf0', get_index)
        constant = ops.constant(1.0, torch.float32)
        add = ops.add(load, constant)
        relu = ops.relu(add)
        reduction = ops.reduction(torch.float32, torch.float32, 'sum', relu)
        get_index_1 = self.get_index('index1')
        store_reduction = ops.store_reduction('buf1', get_index_1, reduction)
        return None
```

`var_ranges` 是两层循环的范围：`p0` 走 4096 行，`p1` 走一行里的 4096 个数；`index0 = 4096*p0 + p1` 是读 buf0 的位置，`index1 = p0` 是写 buf1 的位置。`body` 里从上到下就是 6.2 四步套出来的结果：读 buf0、加 1、ReLU、按 sum 合并、写 buf1，add 和 ReLU 没有自己的节点。这解释了第 1 章的显存结果：add 和 ReLU 不是先被“删除”，而是失去了独立的缓冲区，变成了求和 inner_fn 中的表达式。`workspace_0` 不在这里，它是 NPU 后面为了 40 核规约额外分配的部分和工作区，不是 add 或 ReLU 又实体化了一份。

### 6.4 哪些结果必须保留缓冲区？

本次可以看到三类：

1. **外部库输出**：`extern_kernels.mm` 必须把完整结果写到 buf0，后续才能读取；
2. **规约结果**：最终 sum 必须写 buf1 并返回；而且规约节点一创建就 realize（6.2），就算不返回也会有缓冲区；
3. **后端规约的工作区**：NPU 把每行的求和拆给 40 个核各算一部分，40 份部分和先写进一块工作区，第二个 kernel 再从工作区把它们加起来，两个 kernel 之间传数据只能靠显存，所以这块工作区也必须落地。

普通 add/ReLU 只有一个下游使用者，而且逐元素计算很便宜，所以内联比写回再读取更合理。

### 6.5 图优化：几类经典做法

前面介绍了从 aten 图、Inductor IR 节点到展开后的循环体这几级表示，在各级表示的基础上，可以做编译器里常见的一些图优化手段：

- **死代码消除（DCE）**：算出来没人用的节点删掉。从图的输出往回走，走得到的保留，走不到的删。分解、pattern 替换常常留下没人用的中间节点，所以要清。Inductor 在 post-grad pass 里调 `gm.graph.eliminate_dead_code()`，调度器融合前后也各做一次 `dead_node_elimination`。
- **常量折叠**：输入全是编译期已知的节点，直接在编译时算出结果，用常量替换掉节点。推理时 BatchNorm 的 running mean、量化参数都是固定值，没理由每次运行都算。Inductor 的 `ConstantFolder` 按拓扑序逐个节点试算，fold 完再做一次 DCE。
- **代数化简**：用恒等式把运算换成更简单的形式。`x + 0`、`x * 1`、`clone(x)`、`alias(x)`、形状没变的 `view` 直接换成 `x`，两次 `view` 合成一次。这些规则登记在 `noop_registry`，在 joint-graph 和 post-grad 阶段跑。
- **公共子表达式消除（CSE）**：同样的表达式算了两遍，第二遍直接用第一遍的结果。Inductor 有两层：FX 图上由 pattern matcher 做子图级去重；生成 kernel 时按表达式字符串做指令级去重，同一个循环体里重复的 `ops.load` 只生成一次。

上面四类优化分别在哪个阶段跑。前三个是 `fx_passes/` 目录下正式命名的 pass 阶段，后面几个不是独立的 pass，是调度和代码生成这两个步骤内部的动作，只有函数名、类名（`Scheduler._init` 里其余的 `compute_dependencies`、`compute_ancestors` 之类是分析，不是优化）：

| 阶段 | 源码位置 | 做什么 |
|---|---|---|
| pre-grad pass | `fx_passes/pre_grad.py` | nn.Module 级的融合，比如 Conv + BN、linear + permute |
| joint-graph pass | `fx_passes/joint_graph.py` | 训练时的联合图上做常量折叠、代数化简 |
| post-grad pass | `fx_passes/post_grad.py` | aten 级的 pattern 匹配替换、DCE、reinplace |
| 调度，融合前 | `scheduler.py` 的 `Scheduler._init` 前半 | `get_donated_buffers`（输入显存让给输出复用）、`create_foreach_nodes`（一组逐元素小算子合成 foreach kernel）、`dead_node_elimination` |
| 调度，融合后 | `Scheduler._init` 后半 | `dead_node_elimination`、`merge_loops`（合并循环维度）、combo kernel（`config.combo_kernels` 开时把几个小 kernel 拼成一个）、`reorder_for_peak_memory`（按峰值显存重排） |
| 代码生成 | `GraphLowering.codegen` → `codegen/common.py` 的 `CSE` | 指令级 CSE |

**pattern matcher 是什么。** Inductor 里做“子图替换”的工具：

- **匹配什么**：用 pattern 描述子图的形状，比如 `cumsum(full(shape, fill_value), dim)`。跑的时候按算子建索引、逆拓扑序扫图，发现匹配的子图就整体替换，支持多输出的 DAG。
- **换成什么**：两种写法。手工用 FX 接口拼节点、改连线，`remove_noop_ops` 处理 `x + 0` 就是这么做的；或者写一个普通的 Python 函数，让 `replace_by_example` 用匹配到的真实参数跑一遍，把执行过程录成子图换进去，上面那条 cumsum 的替换函数写的就是 `arange(1..n) * fill_value` 再 view、expand。
- **在哪用**：pre-grad、joint-graph、post-grad 三个阶段里的融合规则大多用它登记，比如 Conv + BN、linear + permute 融合，源码里就是 `pass_patterns`、`early_patterns`、B2B GEMM 这些 pattern 列表。

### 6.6 本章结论

lowering 的核心不是简单改名，而是把“整块算子”改写成“某个位置的计算表达式 + 范围”。内联消除了 add/ReLU 的独立缓冲区；外部输出、函数返回值和后端工作区仍需实体化。

下一步自然出现另一个问题：如果两个节点各自都有缓冲区，调度器为什么还能把它们放进同一个 kernel？这就要看依赖和融合规则。

---

## 第 7 章 调度器与融合：先弄清数据依赖，再决定谁进同一个 kernel

本章的输入是第 6 章 lowering 得到的节点列表，输出是一组一组的节点，每一组生成一个 kernel。本章用的函数：

```python
def f(x, y):
    h = x @ y
    return h.abs().sum(dim=1) / (h * h).sum(dim=1)
```

lowering 之后是 4 个节点：op0 矩阵乘（外部库，写 buf0，4096×4096）；op1 规约，按行求 `|h|` 的和（读 buf0，写 buf1）；op2 规约，按行求 `h*h` 的和（读 buf0，写 buf2）；op3 逐元素除法（读 buf1、buf2，写 buf3）。abs 和乘法都是便宜运算，已经内联进了两个规约。

### 7.1 问题：lowering 之后，谁来决定有几个 kernel

lowering 是一个节点一个节点翻译的，看不到全局。最简单的做法是一个节点一个 kernel。把融合关掉（让 `Scheduler.can_fuse` 永远返回 False），[生成的 wrapper](../../server-results/npu-compiler-notes/20261201_shengteng116/ch07_fusion_redesign_nofuse/debug/torch_compile_debug/run_2026_12_01_19_07_04_835625-pid_1175432/torchinductor/model__0_inference_0.0/output_code.py) 第 338～363 行是这样的（节选）：

```python
buf0 = empty_strided_npu((4096, 4096), ...)
extern_kernels.mm(arg0_1, arg1_1, out=buf0)
buf1 = empty_strided_npu((4096, ), ...)
workspace_0 = empty_strided_npu((163840, ), ...)
triton_unk_fused_abs_sum_0.run(buf0, buf1, workspace_0, 4096, 4096, ...)   # 读 buf0
triton_unk_fused_abs_sum_1.run(workspace_0, buf1, 4096, 40, ...)
buf2 = empty_strided_npu((4096, ), ...)
workspace_1 = workspace_0; del workspace_0  # reuse
triton_unk_fused_mul_sum_2.run(buf0, buf2, workspace_1, 4096, 4096, ...)   # 再读一遍 buf0
triton_unk_fused_abs_sum_1.run(workspace_1, buf2, 4096, 40, ...)
buf3 = buf1; del buf1  # reuse
triton_unk_fused_div_3.run(buf3, buf2, 4096, ...)
```

64 MiB 的 buf0 被读了两遍，buf1、buf2 各写一遍读一遍，还有两块 640 KiB 的工作区和五次 kernel 启动。

做分组的是**调度器（scheduler）**：输入 lowering 得到的节点列表，输出一组一组的节点，组和组之间排好先后顺序。它要解决两件事：哪些节点放进同一个 kernel，kernel 内部怎么遍历。后者是第 8 章的块配置，本章只说前者。

为什么要融合：ML 负载的瓶颈多半在内存带宽而不是算力，中间结果少写一次、少读一次，比少算一次更值钱。融合有两种基本形式：

- **纵向融合**：后一个节点读前一个节点的结果，放进同一个 kernel 后前一个的结果留在寄存器里直接给后一个用，不写显存。
- **横向融合**：两个节点互不依赖但读同一块数据，放进同一个 kernel 只读一遍。

此外还有两种特殊融合，7.7 单独说。

不是什么都能融合，调度器拒绝合并的常见原因：跨 stream、跨设备；外部库节点，没有 inner_fn 没法内联；合并会成环；没有共享数据；超过 `max_fusion_size`，寄存器会溢出；会抬高峰值显存。NPU 还多一条 `max_fused_reads`，见 7.8。

### 7.2 依赖：把 inner_fn 跑一遍，只记录读写

先回到 Python 代码，标上每一行对应的节点和缓冲区：

```python
def f(x, y):
    h = x @ y                    # op0：外部库，写 buf0（4096×4096）
    a = h.abs().sum(dim=1)       # op1：读 buf0 整块，每行算一个和，写 buf1（4096 个）
    b = (h * h).sum(dim=1)       # op2：读 buf0 整块，每行算一个和，写 buf2（4096 个）
    return a / b                 # op3：读 buf1、buf2，写 buf3（4096 个）
```

要判断 op1 和 op3 能不能合并，得知道 op1 写到哪里、op3 读到哪里，位置是否对得上。这些信息在每个节点的 inner_fn 里，调度器的做法是把 inner_fn 用符号位置跑一遍、不真算：遇到 `ops.load` 记一条读，`ops.store` 记一条写，写下缓冲区名和位置的式子。比如 op1 的 inner_fn 里，读 buf0 的位置是 `4096*d0 + d1`（d0 是行、d1 是列），写 buf1 的位置是 `d0`；op3 读 buf1、buf2 的位置都是 `d0`。主例子的 [ir_pre_fusion.txt](../../server-results/npu-compiler-notes/20261201_shengteng116/ch07_fusion_redesign_fused/debug/torch_compile_debug/run_2026_12_01_19_06_27_907203-pid_1173746/torchinductor/model__0_inference_0.0/ir_pre_fusion.txt) 里三个节点记下来的就是这几行（第 19～20、49～50、81～82 行）：

```text
op1.writes = [MemoryDep('buf1', d0, {d0: 4096})]
op1.unmet_dependencies = [MemoryDep('buf0', 4096*d0 + d1, {d0: 4096, d1: 4096})]

op2.writes = [MemoryDep('buf2', d0, {d0: 4096})]
op2.unmet_dependencies = [MemoryDep('buf0', 4096*d0 + d1, {d0: 4096, d1: 4096})]

op3.writes = [MemoryDep('buf3', d0, {d0: 4096})]
op3.unmet_dependencies = [MemoryDep('buf1', d0, {d0: 4096}), MemoryDep('buf2', d0, {d0: 4096})]
```

一条记录三样东西：缓冲区名、位置的式子（`d0`、`d1` 是循环变量，花括号里是它们的范围）。`unmet_dependencies` 是这个节点要读、但还没算出来的东西。把四个节点的记录画成图：

```mermaid
flowchart LR
    op0["op0 矩阵乘<br/>写 buf0"] --> op1["op1 Σ|h|<br/>读 buf0 → 写 buf1"]
    op0 --> op2["op2 Σh²<br/>读 buf0 → 写 buf2"]
    op0 --> op3["op3 相除<br/>读 buf1、buf2 → 写 buf3"]
    op1 --> op3
    op2 --> op3
```

op1 和 op2 之间没有箭头，谁也不读谁。

### 7.3 纵向融合：三个前提

后一个节点读前一个节点写的缓冲区，两个节点才有纵向融合的可能，而且要同时满足三条。下面以 op1 和 op3 为例：

| 前提 | 含义 | 不满足时调度器的日志 |
|---|---|---|
| 中间不夹别的节点 | op1 和 op3 之间如果还有别的节点也要读 buf1，buf1 就必须先写进显存给那个节点 | `cannot fuse op1 with op3: intermediate nodes between node1 & node2` |
| 读写位置对得上 | op1 在 buf1 的第 d0 个位置写，op3 就要在第 d0 个位置读 | `cannot fuse op1 with op2: no shared data` |
| 循环范围对得上 | 两个节点的循环能对应到同一套 | 范围对不上也写不进同一个循环 |

第二条的反例：把 f 改成 `(h[:4095] - m[1:]).sum(dim=1)`，`m = h.amax(dim=1, keepdim=True)`。求最大值的节点在第 d0 行写，减法节点读的却是第 d0+1 行，位置对不上，调度器判定两者没有共享数据（[日志](../../server-results/npu-compiler-notes/20261201_shengteng116/logs/ch07_fusion_redesign_shift.log)）。不能合的原因是 kernel 会同时启动很多份、每份处理几行，这一份要读第 d0+1 行时，负责那一行的另一份可能还没算出来。第一条的反例：`relu(x @ y) @ w + h`，ReLU 的结果既要给后面的矩阵乘读，又要给最后的加法读，ReLU 和加法之间夹着那个矩阵乘，合不成一个 kernel（[日志](../../server-results/npu-compiler-notes/20261201_shengteng116/logs/ch07_fusion_redesign_between.log)）。

主例子里 op1、op2 各自和 op3 之间三个前提都满足。

### 7.4 横向融合：互不相连，但读同一块数据

op1 和 op2 没有依赖，但读的是 buf0 的同一个位置 `4096*d0 + d1`。各自一个 kernel，buf0 要读两遍；合成一个 kernel，读一遍数据，`|h|` 的和与 `h*h` 的和一起算。这一对省下的是整整 64 MiB 的读。

### 7.5 打分，逐轮合并

主例子里有三对候选：op1+op2 横向，op1+op3 和 op2+op3 纵向。每一轮调度器给所有合法的候选打一个分（`torch/_inductor/choices.py` 的 `score_fusion`），按分从高到低合并分最高的一对；合并完重新收集候选、重新打分，直到找不到为止，最多 10 轮。这是贪心算法，不保证全局最优，但每轮只是线性扫一遍节点。

分数是五元组 `FusionScore`，比较顺序是：

1. **template_score**：两个节点里有模板（矩阵乘模板之类）的分数最低。模板融合走另一条路，在代码生成阶段把逐元素运算接到模板的收尾部分，不在这里合。
2. **字节数差距过大时直接比字节数**：两个候选的 memory_score 相差超过 16 倍，字节数大的直接赢，后面的项不再看。
3. 否则按字典序依次比：**node_type_score**、**memory_score**、**buffer_overlap_score**、**proximity_score**。

每一项怎么算、为什么这么排：

| 项 | 怎么算 | 为什么 |
|---|---|---|
| node_type_score | 两个都是规约、或都不是规约，记 1；一个规约一个逐元素记 0 | 同类的循环写法一样，合起来还是同一套循环，两个累加器并行算就行；规约和逐元素混合，要在一个 kernel 里先扫一遍做规约、再扫一遍做逐元素，代码复杂、寄存器压力也大。所以省的字节数差不多时，先合同类的 |
| memory_score | 纵向：前一个节点写、后一个节点读、位置式子相同的那部分，按字节大小加起来；横向：两个节点共同读的缓冲区，按字节大小加起来 | 这一项就是“合并后少读写多少显存”。带宽是瓶颈，所以它是主项 |
| buffer_overlap_score | memory_score 为 0 时的补充：两个节点读同一块缓冲区但位置式子不同，按重叠比例给分 | 同一块数据、不同索引，合并后至少可能命中缓存 |
| proximity_score | 两个节点在原图里相隔的距离，取负，越近分越高 | 字节数相同时先合相邻的，保持图的原有顺序 |

主例子的三对候选：

| 候选 | node_type_score | memory_score | 结果 |
|---|---:|---:|---|
| op1+op2 | 1，都是规约 | 64 MiB，共读 buf0 | 第一轮先合 |
| op1+op3 | 0，规约 + 逐元素 | 16 KiB，共享 buf1 | 第二轮合进来 |
| op2+op3 | 0 | 16 KiB，共享 buf2 | 第二轮合进来 |

op1+op2 两项都高，第一轮先合；它和另外两对的字节数也相差远超 16 倍，就算同类不优先也是它先。torch_npu 没有改这套打分，只在 `can_fuse` 里加了门槛（7.8）。[日志](../../server-results/npu-compiler-notes/20261201_shengteng116/logs/ch07_fusion_redesign_fused.log) 原文：

```text
===== attempting fusion (1/10): 4 nodes =====
found 3 possible fusions
fusing op1 with op2
fusing op1_op2 with op3
completed fusion round (1/10): fused 4 nodes into 2 nodes
===== attempting fusion (2/10): 2 nodes =====
found 0 possible fusions
===== fusion complete (2 iterations) =====
```

第一轮先合 op1 和 op2，同类且共读 64 MiB；再把 op3 合进来。op0 是外部库，单独一组。第二轮找不到候选，结束。4 个节点变成 2 组、2 个 kernel。

### 7.6 结果：一个 kernel，buf0 只读一遍

融合后的 [wrapper](../../server-results/npu-compiler-notes/20261201_shengteng116/ch07_fusion_redesign_fused/debug/torch_compile_debug/run_2026_12_01_19_06_27_907203-pid_1173746/torchinductor/model__0_inference_0.0/output_code.py) 第 153～165 行：

```python
buf0 = empty_strided_npu((4096, 4096), ...)
extern_kernels.mm(arg0_1, arg1_1, out=buf0)
buf1 = empty_strided_npu((4096, ), ...)
buf3 = buf1; del buf1  # reuse
triton_unk_fused_abs_div_mul_sum_0.run(buf3, buf0, 4096, 4096, ...)
```

和 7.1 对比：buf1、buf2 两块中间缓冲区没了，工作区没了，buf0 只读一遍，五次启动变一次。

| 设置 | Triton kernel | buf0 读取 | 中间缓冲区 | 稳态时间 | 峰值显存增量 |
|---|---:|---:|---|---:|---:|
| [融合](../../server-results/npu-compiler-notes/20261201_shengteng116/ch07_fusion_redesign_fused/result.json) | 1 | 1 遍 | 无 | 577.13 μs | 64.02 MiB |
| [禁止融合](../../server-results/npu-compiler-notes/20261201_shengteng116/ch07_fusion_redesign_nofuse/result.json) | 4 | 2 遍 | buf1、buf2，两块 640 KiB 工作区 | 760.94 μs | 64.66 MiB |
| eager | 原生 kernel | — | — | 666.86 μs | 128.03 MiB |

融合比禁止融合少用 24% 的时间，比 eager 少用 13.5%，输出最大差为 0。自动调优记录里还有一个 NPU 上的细节：融合后的单 kernel 选了 `XBLOCK=4, R0_BLOCK=4096` 的单阶段规约，42.2 μs；禁止融合后两个规约各自选了 `32×64` 并走两阶段 rsplit，131 μs 加 2.7 μs，再加 131 μs 加 2.7 μs，除法 1.2 μs。两个规约合进同一个 kernel，不仅省了一遍读，还让后端选出了更合适的块配置，第 8 章讲块配置。

### 7.7 两种特殊融合：模板融合与 foreach

前面说的纵向、横向融合都是把节点塞进同一套循环。还有两种融合走的是别的路。

**模板融合：把逐元素运算接到矩阵乘模板的收尾部分。** 矩阵乘是外部库节点，本来永远单独一组。模板融合换了做法：不用外部库，而是用一个手写优化的 Triton 矩阵乘模板（分块、流水线都调好的那类），再把紧跟着的逐元素运算写进模板的收尾部分（epilogue）。最典型的例子是 `matmul + bias_add + relu`：普通做法是矩阵乘一个 kernel、add + relu 融合成第二个 kernel；模板融合后矩阵乘结果不写显存，直接在模板里加偏置、过 ReLU，一个 kernel 完。源码里分三步：`select_algorithm.py` 的 `TritonTemplate` 定义模板（比如 `mm_template`，带 Jinja2 源码和 grid 函数）；`scheduler.py` 的 `FusedExternTritonKernelSchedulerNode.epilogue_fuse()` 把模板节点和后面的逐元素节点合并；`triton.py` 的 `TritonTemplateKernel` 生成带收尾部分的 kernel。它只在 max-autotune 模式下参与选择，和外部库竞争，赢不赢看实测（第 10 章）；本次 NPU 环境没有进入矩阵乘模板搜索，所以主例子的 op0 仍是外部库。

**foreach：把一串互不依赖的小逐元素运算打包进一次启动。** 典型来源是优化器。AdamW 这类优化器用 `_foreach_*` 算子一次对几十上百个参数张量做同样的逐元素更新，比如 `torch._foreach_mul_(params, 0.9)` 把每个参数乘 0.9。每个张量都很小，一个张量启动一个 kernel 的话，启动开销比计算本身还贵。Inductor 分三步处理：

1. lowering 时，`_foreach_mul_` 被展开成每个张量一个小节点，这些节点的名字登记到一个列表里（`V.graph.register_operation_list`）。
2. 调度器在融合之前，把每个列表里的节点收进一个 `ForeachKernelSchedulerNode`，表示“这组节点互不依赖、可以一起执行”。
3. 代码生成时按一次启动来安排：CUDA 上靠 combo kernel 把这些小 kernel 拼进同一个 grid，每个程序按自己的编号决定跑哪一个，几十次启动变一次。

主例子里没有 `_foreach_*` 算子，所以没有触发。

### 7.8 昇腾NPU与GPU有什么区别

调度器和融合规则复用上游，torch_npu 加了一道门：`config.max_fused_reads`，默认 24，一个融合 kernel 里累计的 load 超过它就拒绝合并（[config.py](../../inductor-meta-worktree/pytorch/torch_npu/_inductor/triton_experimental/config.py) 第 364 行，检查在 `codegen/triton.py` 第 6684 行）。原因是 bishengir 编译超大融合 kernel 极慢，[源码注释](../../inductor-meta-worktree/pytorch/torch_npu/_inductor/triton_experimental/__init__.py) 第 109～114 行举的例子：T5 反向把很多层的 softmax 反向合成一个带 70 多个输入指针、约 290 次 load 的 kernel，编译约 12 分钟；按 load 数拆成几个不超过 15 次 load 的 kernel，约 45 秒，结果逐位相同。UB 容量是第二道约束，第 10 章。`overrides.py` 关掉了上游几个 NPU 不适用的 pass，`fx_passes.py` 加了 NPU 自己的；vLLM 层面的融合 pass（rms_norm + quant、qk_norm + rope 等）通过 `post_grad_custom_post_pass` 钩子挂进来，第 13 章。

### 7.9 本章结论

- lowering 只看眼前一个节点；调度器看着全部节点决定分组和顺序。
- 依赖来自把 inner_fn 跑一遍只记录读写，一条记录是缓冲区名、位置式子、范围。
- 纵向融合三个前提：中间不夹节点、读写位置对得上、循环范围对得上；横向融合：没有依赖但读同一块数据。
- 打分：模板优先、同类优先、再比省下的读写量；逐轮贪心，最多 10 轮。
- 主例子 4 个节点合成 2 组，buf0 少读一遍，比禁止融合少用 24% 的时间，比 eager 少用 13.5%；外部库节点单独一组，这是融合的第二条边界，第 10 章用模板把它打开。

下一章展开合并好的那一组节点：inner_fn 怎样变成 Triton 语句，XBLOCK、R0_BLOCK 又怎样影响 40 个 AI Core 的工作分配。

---

## 第 8 章 Triton 与代码生成：从 IR 到 NPU 程序

上一章合并好的一组节点，手上有的是 inner_fn。代码生成把 inner_fn 再跑一遍，每个运算写一行 Triton 代码；外层的 4096 行变成 40 份并行程序各自循环；一行里的数按块一次读取；最后由 wrapper 分配显存、按顺序调用 kernel。本章用第 1 章的 f，关闭 rsplit 后它只有一个 Triton kernel（[源码](../../server-results/npu-compiler-notes/20261201_shengteng116/ch08_codegen_default/kernels/triton_unk_fused_add_relu_sum_0.py)），结构最简单。

### 8.1 问题：代码里没有遍历 4096 行的循环，1600 万个数怎么处理完

先看原始代码：

```python
def f(x, y):
    return torch.relu(x @ y + 1).sum(dim=1)      # x: [4096, 1024], y: [1024, 4096]
```

`x @ y` 得到一个 4096 行 × 4096 列的矩阵，共 1600 万个数；加 1、ReLU 之后按行求和（`sum(dim=1)`），每行 4096 个数加成一个，输出 4096 个数。矩阵乘由外部库算，加 1、ReLU、求和由下面这个 Inductor 生成的 kernel 算，节选掉掩码和分发用的几行：

```python
def triton_unk_fused_add_relu_sum_0(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK: tl.constexpr, R0_BLOCK: tl.constexpr):
    total_thread = 40
    group_id = tl.program_id(0)
    x0_blocks = (x0numel + real_block_x0 - 1) // real_block_x0       # 一共多少块
    group_size = x0_blocks // total_thread                             # 每份程序分到几块
    ...
    for i in range(group_size):                                       # 这一份程序处理自己分到的每一块
        x0index = x0offset + tl.arange(0, real_block_x0)[:, None]     # 这一块覆盖哪几行
        _tmp6 = tl.full([real_block_x0, R0_BLOCK], 0, tl.float32)     # 累加器
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):             # 沿着一行读
            tmp0 = tl.load(in_ptr0 + (r0_1 + 4096*x0), ...)
            tmp2 = tmp0 + tmp1                                        # 加 1
            tmp4 = npu_triton_helpers.maximum(tmp3, tmp2)             # ReLU
            _tmp6 = tl.where(r0_mask, _tmp6 + tmp4, _tmp6)            # 累加
        tmp6 = tl.sum(_tmp6, 1)[:, None]
        tl.store(out_ptr0 + (x0), tmp6, x0mask)                       # 写出这一行的和
```

上一章调度器把 f 的四个节点分成了两组：矩阵乘一组，后面三个节点合并成一组。这一组节点手上有的是三个 inner_fn，每个说的是输出的一个数从哪里读、怎么计算。可 GPU 不认识 inner_fn，它要的是一段能运行的程序。分四段：① 4096 行怎么分给 GPU 上那么多计算单元 ② 一行里的 4096 个数是一个一个计算的吗 ③ 循环里面的计算是谁写出来的 ④ 有了 kernel，谁来调用它。

### 8.2 外层循环去哪了：并行，一份程序占一个核

最直接的写法是两层循环：外层遍历每一行、内层遍历这一行的数。结果是对的，但只用一个核，其余 39 个闲着。每一行只用到自己这一行的数，行与行互不影响，所以外层循环不用排队：同一段程序同时启动很多份，每一份处理一部分行。GPU 和 NPU 都这么做，但“启动多少份、一份干多少活”不一样：

| | GPU | NPU（910B3） |
|---|---|---|
| 启动多少份 | 等于块数，这次 4096 块就启动 4096 份 | 固定等于 AI Core 数，40 份 |
| 一份程序干什么 | 靠 `tl.program_id(0)` 读到自己的编号，领走一块，算完就退出 | 靠 `tl.program_id(0)` 读到编号，领走一段连续的块，用 `for i in range(group_size)` 一块一块算完才退出 |
| 谁把活分给核 | 硬件调度器：块比核多得多，哪个核空了就塞一块过去 | 没有这种动态分配：一份程序占住一个核，分到多少块在 kernel 里就算好了 |

为什么 NPU 不像 GPU 那样启动几千份小程序：Ascend 上同时运行的程序数就是核数，启动再多也是排队轮流上，每一份的启动都有开销；所以 torch_npu 后端选了“一个核一份程序、每份循环处理自己的那一段”这种写法（`launcher_codegen.py` 按 `num_cores` 生成 `grid_0`，kernel 里的 `total_thread = 40` 就是这个数），GPU 那种“块数 = 启动份数”的分发在这里不用。

再往下一层，这是两种硬件的组织方式决定的。GPU 是“海量轻量线程加硬件调度器”：上百个 SM 各同时驻留几十个线程块，哪个 SM 空了硬件就塞一块过去，切换几乎零成本，所以适合把几万个极小的独立任务扔给硬件摊平。910B3 的 AI Core 是“少量核、每个核一根宽向量单元、一块 192 KiB 的本地缓存”：只有 40 个 Vector 核，一个核一次只跑一个程序、跑完才换下一个，数据要先搬进本地缓存再做向量运算，更像带向量单元的多核 CPU，适合“一个核拿一大段数据循环算完”。编译器各自顺着硬件写，就有了上面的区别；这也解释了本章后面看到的两个现象，块大小受 UB 容量约束（XBLOCK 上限 16），以及规约要拆成两阶段让 40 个核都有活干（第 1 章）。

![NVIDIA Ampere 架构的一个 SM：4 个处理块各带一个 warp 调度器，每块几十个 32 线程一组的 CUDA 核心，四个块共享 192 KB 的 L1 / 共享内存（来源：[NVIDIA Ampere Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)）](assets/npu-ch08-gpu-sm-ampere.png)

![达芬奇架构 AI Core 的内部组成：数据经总线接口单元和存储转换单元搬进本地缓冲，再交给矩阵 / 向量 / 标量三种计算单元（来源：[博客园《昇腾 AI 核心单元》](https://www.cnblogs.com/ZOMI/articles/18558531)）](assets/npu-ch08-ascend-aicore.png)

两张图对照着看。第一张里一个 SM 就有 4 个 warp 调度器、上百个很小的 CUDA 核心，核心本身只做单个线程的标量运算，算力靠数量和调度器堆出来，每个 SM 最多同时驻留 64 个 warp（2048 个线程），一个线程块算完立刻换下一个。第二张里没有“几百个小核心”，只有一根向量计算单元、一个矩阵计算单元和一个标量单元，数据要先由存储转换单元从 L2 / HBM 搬进本地缓冲区，再由向量单元一条指令处理一整段；核少而重，所以要让每个核拿一大段数据循环算完，而不是启动几千份小程序排队。910B 把矩阵单元和向量单元拆成了独立的 Cube 核和 Vector 核，这张 910 系列的示意图里三者还画在一个核内，“先搬进本地缓冲、再做向量运算”的组织方式是一样的。

把图里的 SM、warp、线程和编程对应起来。GPU 编程模型是三层：一个 kernel 启动一个 grid，grid 由很多线程块组成，线程块由很多线程组成。

| 层级 | 是什么 | 编程时对应什么 |
|---|---|---|
| 线程 | 执行 kernel 函数的最小单位，有自己的编号，跑在一个 CUDA 核心上 | 每个线程算一个或几个元素，位置由 `blockIdx`、`threadIdx` 算出来 |
| warp | 32 个线程捆在一起，同一时刻执行同一条指令；一个 warp 调度器每个周期挑一个就绪的 warp 发射，靠来回切换掩盖访存等待 | 程序员不直接写 warp；Triton 用 `num_warps` 指定一份程序用几个 warp（默认 4，即 128 个线程） |
| 线程块 | 几个 warp 组成，整个块驻留在同一个 SM 上，块内线程可用共享内存通信、用 `__syncthreads()` 同步 | CUDA 里 `kernel<<<grid, block>>>` 的 block；Triton 里的一份程序，`tl.program_id(0)` 就是 `blockIdx.x` |
| SM | 执行线程块的硬件，Ampere 一个 SM 有 4 个处理块、4 个 warp 调度器、上百个核心，最多同时驻留 64 个 warp | 程序员不指定块去哪个 SM，硬件调度器分配，哪个 SM 有空位就塞一块进去 |

用 CUDA 手写本章的“一行求和”，对应关系最直白：4096 行启动 4096 个线程块，每块 128 个线程，块内线程轮流取这一行的列，最后把 128 份部分和合成 1 个：

```cuda
__global__ void row_sum(const float* in, float* out, int cols) {
    int row = blockIdx.x;                                   // 一个线程块负责一行
    float acc = 0;
    for (int j = threadIdx.x; j < cols; j += blockDim.x)    // 块内 128 个线程轮流取这一行的列
        acc += relu(in[row * cols + j] + 1);
    // 128 个线程各自的 acc 用 warp 内 shuffle 和共享内存合成 1 个，写到 out[row]
}
row_sum<<<4096, 128>>>(in, out, 4096);                      // 4096 个块，每块 128 个线程
```

Triton 把这些细节藏起来了。同样一行写成一个 program 处理 1×4096 的块：`tl.arange(0, R0_BLOCK)` 生成的 4096 个列号由编译器分给 128 个线程（每线程 32 个数），`tl.load` 变成每个线程读自己那一段，`tl.sum` 先在每个线程内把自己的 32 个加成 1 个，再用 warp 内 shuffle 和共享内存把 128 份合成 1 个。写 Triton 只需要说“一份程序、一块数据”，线程怎么分、怎么归并都不用管。NPU 上没有线程这一层：一份程序占一个 AI Core，`tl.arange` 直接变成向量指令，一条指令处理一整段。

这两种组织方式就是处理器里常说的 SIMT 和 SIMD。GPU 的线程模型叫 **SIMT（Single Instruction, Multiple Threads）**：程序员按单个线程写标量代码，硬件把 32 个线程捆成一个 warp 同步执行同一条指令，每个线程有自己的寄存器、可以各自走不同分支（分歧时两支串行、用掩码屏蔽），算力来自同时驻留的大量 warp 和调度器的来回切换。昇腾 Vector 核的模型叫 **SIMD（Single Instruction, Multiple Data）**：没有线程，一条指令直接对本地缓冲里的一整段数据做同样的运算，用掩码决定哪些元素生效，程序员按向量写代码（Ascend C 的经典写法就是这样；CANN 9.x 也加了 SIMT 编程模型，底层还是同一个向量单元）。两者在电路层都是“一条指令、多个数据通路”，区别在编程模型：SIMT 把数据通路藏在线程后面，SIMD 直接暴露成向量。Triton 是按向量写的，所以同一份代码编到 GPU 上会拆成 128 个线程的标量代码再加归并，编到 NPU 上直接变成向量指令，8.2 开头那张表里“启动份数、一份干什么”都不一样，根源就在这里。

这次的配置是 XBLOCK=2，一块 2 行，一共 2048 块；`group_size = 2048 // 40 = 51`，余 8 块，所以前 8 份各领 52 块、其余 32 份各领 51 块：

| 程序编号 | 分到的块 | 覆盖的行 |
|---|---|---|
| 0～7 | 各 52 块 | 各 104 行 |
| 8～39 | 各 51 块 | 各 102 行 |

所以遍历 4096 行的循环没有消失，它变成了 40 份并行程序，每份一个 51 次的循环。同一段程序同时启动很多份、每一份靠编号领走自己那部分数据，这叫**并行（parallel）**。

### 8.3 一行里的 4096 个数：块

先换个 6 行 × 8 列的小矩阵看清结构。要算的是每行的和，最自然的写法是两层循环：

```python
for 行 in 0..5:            # 外层：6 行
    和 = 0
    for 列 in 0..7:        # 内层：每行 8 个数
        和 += relu(h[行][列] + 1)
```

外层循环按块分给各个核，这就是 8.2 讲的并行：6 行、每块 2 行，一共 3 块。一个核拿到一块（2 行）以后，内层循环决定这 2 行里的数一次读几个。XBLOCK=2、R0_BLOCK=4 时，一次处理的是“2 行 × 4 列”共 8 个数：

```text
          列 0  1  2  3 | 4  5  6  7
行 0      [ A  A  A  A | A  A  A  A ]
行 1      [ A  A  A  A | A  A  A  A ]      ← 外层第 1 轮，内层 2 次，每次一块 A = 2×4 = 8 个数
          -------------+-------------
行 2      [ B  B  B  B | B  B  B  B ]
行 3      [ B  B  B  B | B  B  B  B ]      ← 外层第 2 轮
          -------------+-------------
行 4      [ C  C  C  C | C  C  C  C ]
行 5      [ C  C  C  C | C  C  C  C ]      ← 外层第 3 轮
```

**块（block）就是内层循环一次处理的那一片：XBLOCK 行 × R0_BLOCK 列。** 代码里 `tl.arange(0, R0_BLOCK)` 生成 `[0,1,2,3]` 这 4 个列号，这是一个向量；`tl.load` 一次把这 8 个数读进来；下面几行代码对这 8 个数一起做加 1、ReLU、累加。

GPU 上 XBLOCK=1，一份程序只管一行，4096 行启动 4096 份（8.2 的表）；一块是 1 行 × R0_BLOCK 列，Inductor 给同一个 f 选的 R0_BLOCK 是 4096，一块就是 4096 个数、16 KB，并不小。上面一块只有 8 个数，是因为这个矩阵只有 8 列、R0_BLOCK 最大取 4。NPU 上 XBLOCK=2 只是让一次循环多算一行，实测和 XBLOCK=1 几乎没差（8.4 的表），真正决定一块有多大、有多快的是 R0_BLOCK。

内层一次读几个数，有两种取法：

- **一次一个数（R0_BLOCK=1）**：上面的例子循环 8 次，每次读一个 float、加 1、和 0 取大、累加，四条都是标量指令，一条只动一个数。可 AI Core 里算数的是一根向量单元，一条指令能对一整段连续数据做同样的运算；按这种写法，向量单元每次只用上一格，其余全闲着，每次循环还要付读取、判断、跳转的开销。8.4 里 1×1 要 94 ms 就是这个原因。
- **一次一块（R0_BLOCK 取大）**：每行代码对整块做，Triton 编译器翻成向量指令，几条指令就把一块算完。块要装得进核内的本地缓存（910B3 每核 192 KiB），所以不能无限大，这是 XBLOCK 有上限的原因。

回到真实的 kernel：矩阵是 4096 行 × 4096 列。外层，4096 行 ÷ XBLOCK=2 = 2048 块，分给 40 个核，每份约 51 块。内层，每行有 4096 个数，R0_BLOCK=4096，一次读完一行，所以内层循环 `for r0_offset in tl.range(0, r0_numel, R0_BLOCK)` 只走 1 次。这里的 `r0_numel` 是**每行的列数** 4096，来自 `y` 有 4096 列；它和“4096 行”只是数值碰巧相同，是两个不同的东西：行数由外层按程序编号分掉，列数由这一份程序自己在内层读完。

### 8.4 块大小有多重要

用后端的 `pin_xr` 固定块配置，只改这两个数，[默认](../../server-results/npu-compiler-notes/20261201_shengteng116/ch08_codegen_default/result.json)一组加三组[固定](../../server-results/npu-compiler-notes/20261201_shengteng116/ch08_codegen_pin_1_1/result.json)：

| XBLOCK × R0_BLOCK | 每份程序的循环 | 尾部稳态时间 | 相对默认 |
|---|---|---:|---:|
| 2 × 4096，自动调优选中 | 51 块 × 1 次 | 104.13 μs | 1.00× |
| 1 × 4096 | 103 块 × 1 次 | 106.03 μs | 1.02× |
| 16 × 4，请求的是 4096 × 4，后端把 XBLOCK 限到了 16 | 7 块 × 1024 次 | 6,685.04 μs | 64× |
| 1 × 1 | 103 块 × 4096 次 | 94,200.76 μs | 905× |

R0_BLOCK=1 一次只读一个数，一行要循环 4096 次，每次读取和累加都是一小步，慢 900 倍；R0_BLOCK=4 读的块太小，循环 1024 次，慢 64 倍。后端把 XBLOCK 的上限限制在 16，所以得不到“一份程序独揽全部 4096 行”的真实 kernel，这一行不能拿来说明“块太大”的代价。

默认那组是自动调优选出来的：12 个候选各编一个 kernel 实测，`2×4096` 36.3 μs 最快，`64×128` 45.9 μs，`32×16` 245.9 μs。怎么选是第 10 章的内容。

### 8.5 循环的顺序和循环体是怎么写出来的：代码生成

先说循环的顺序。它在代码生成里定，autotune 不碰：autotune 只选 XBLOCK、R0_BLOCK，改的是每个循环走几次（XBLOCK=2 → 2048 块 → 每份 51 次；R0_BLOCK=4096 → 内层 1 次），嵌套顺序是写死的。本章 kernel 的三层循环各来自一处：

```python
for i in range(group_size):                                      # ③ NPU 加的最外层
    x0offset = (group_base + i) % x0_blocks * real_block_x0
    x0index = x0offset + tl.arange(0, real_block_x0)[:, None]   # ① x 维：块内向量轴，不是循环
    _tmp6 = tl.full([real_block_x0, R0_BLOCK], 0, tl.float32)   # ① NPU 禁用 persistent reduction，一定有累加器
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):           # ② r 维：显式循环，套在 x 里面
        r0_index = r0_offset + r0_base
        ...                                                      #    load / add / relu / 累加
    tmp6 = tl.sum(_tmp6, 1)[:, None]                             #    规约结果在循环之后写出
    tl.store(out_ptr0 + (x0), tmp6, x0mask)
```

① 哪些维度是循环、哪些是块内的向量轴：`SimdKernel.construct_range_trees`（`torch/_inductor/codegen/simd.py` 第 648～701 行）把维度按 `[z, y, x] + [r0, r1]` 排，输出维在前、规约维在后；`is_loop = is_reduction and not persistent_reduction`，只有"规约维 + 一块装不下整条规约轴"才是显式循环，其余都是 `tl.arange` 的向量轴、靠 program_id 分发。NPU 上 `should_use_persistent_reduction` 固定返回 False（torch_npu `triton_experimental/codegen/triton.py` 第 2608～2611 行），所以规约永远走循环、一定先 `tl.full` 一个累加器，R0_BLOCK=4096 等于 r0_numel 时内层只走 1 次也是这个原因；GPU 上这种情况没有内层循环，直接对整行 `tl.sum`。

② 循环怎么套：`TritKernel.codegen_body`（`torch/_inductor/codegen/triton.py` 第 5879～5905 行）取 `loop_trees = [tree for tree in self.range_trees if tree.is_loop]`，按这个顺序逐层缩进写 `for {prefix}offset in tl.range(0, {prefix}numel, {PREFIX}BLOCK):`，排前面的在外层，所以 x 系在外、r 系在内，r0 在 r1 外；最内层放 load / compute / store，规约结果在所有循环之后写出。方向都是 0 → numel 按 BLOCK 递增，块内 `tl.arange` 也递增。

③ NPU 多出来的最外层：`NPUTritonKernel._codegen_npu_dispatch_prologue`（torch_npu 同一文件第 4951～5044 行）先写 `group_size = x0_blocks // total_thread`、`group_tail`、`group_base`，再套上 `for i in range(group_size)`，块编号是 `group_base + i`，每个核按编号顺序连续走完自己那一段。GPU 上没有这一层，x 维直接映射到 `tl.program_id`。

再说循环体里的每一行。手上有的还是 inner_fn，第 6 章看过它：`ops.load('buf0')`、`ops.add`、`ops.relu`、`ops.reduction('sum')`、`ops.store_reduction('buf1')`。kernel 循环体里的几行和它一一对应：

| inner_fn | kernel 循环体 |
|---|---|
| `load = ops.load('buf0', get_index)` | `tmp0 = tl.load(in_ptr0 + (r0_1 + 4096*x0), ...)` |
| `add = ops.add(load, constant)` | `tmp2 = tmp0 + tmp1` |
| `relu = ops.relu(add)` | `tmp4 = npu_triton_helpers.maximum(tmp3, tmp2)` |
| `reduction = ops.reduction(..., 'sum', relu)` | `_tmp6 = tl.where(r0_mask, _tmp6 + tmp4, _tmp6)` |
| `store_reduction = ops.store_reduction('buf1', ...)` | `tl.store(out_ptr0 + (x0), tmp6, x0mask)` |

怎么从左边得到右边，还是老办法：把 inner_fn 运行一遍。第 2 章 Dynamo 把 f 运行一遍只记录，得到图；调度器把 inner_fn 运行一遍只记录读写，得到依赖；这一次每遇到一个运算就写下一行 Triton 代码，`ops.load` 变 `tl.load`，算术变算术。这一步叫**代码生成（codegen）**。生成出来的是一段 Triton 源码，再由 Triton 的编译器编译成 NPU 能运行的机器码（8.7）。

### 8.6 有了 kernel，谁来调用它：包装函数

Inductor 还生成了一个 Python 函数 `call`（[output_code.py](../../server-results/npu-compiler-notes/20261201_shengteng116/ch08_codegen_default/debug/torch_compile_debug/run_2026_12_01_19_35_53_189184-pid_1186010/torchinductor/model__0_inference_0.0/output_code.py) 第 143～154 行，节选）：

```python
buf0 = empty_strided_npu((4096, 4096), (4096, 1), torch.float32)   # 分配 64 MiB
extern_kernels.mm(arg0_1, arg1_1, out=buf0)                       # 调现成的矩阵乘
buf1 = empty_strided_npu((4096, ), (1, ), torch.float32)          # 分配 16 KiB
triton_unk_fused_add_relu_sum_0.run(buf0, buf1, 4096, 4096, stream=raw_stream0)
return (buf1, )
```

对照 kernel 的定义：前两个参数是数据的位置，后两个是行数和每行个数。`run` 里算出要启动 40 份，通知 NPU 开始。XBLOCK 和 R0_BLOCK 不在参数里，编译 kernel 时已经定成常数。这个 `call` 负责分配显存、按顺序调用每个 kernel、返回结果，叫**包装函数（wrapper）**。之后每次调用编译好的函数，guard 通过后运行的就是它。

### 8.7 昇腾NPU与GPU有什么区别

- **并行单位**：GPU 按块数启动程序、一块一份；NPU 固定启动 AI Core 数那么多份，块在 kernel 里按 `group_size` 再分给各核。
- **规约默认拆两阶段**：本章为了结构简单关掉了 rsplit；默认开着的版本把每行拆给 40 个核算部分和，再用第二个 kernel 归并，中间多一块工作区（第 1 章）。那个版本在动态形状下有正确性问题，见 [torch_npu_rsplit动态形状错误](torch_npu_rsplit动态形状错误.md)。
- **规约不持久化**：GPU 上规约轴装得进一个块时，Inductor 直接对整块 `tl.sum`，没有内层循环；torch_npu 把 `should_use_persistent_reduction` 固定为 False，规约永远走循环路径、先 `tl.full` 一个累加器（8.5）。
- **代码生成**：`NPUTritonKernel` 替换上游 `TritonKernel`，生成的仍是 Triton 源码，但用昇腾扩展，比如上面的 `npu_triton_helpers.maximum`；启动代码由 `launcher_codegen.py` 生成，不依赖 CUDA driver。
- **编译链**：没有 `.ttgir`、`.ptx`、`.cubin`。Triton Ascend 把源码编成 `.ttir`，转成 `.ttadapter`，再由 bishengir-compile 编成 `.npubin`。第 1 章 f 的缓存里有 19 个 `.npubin`、34 组 `.ttir`/`.ttadapter`/`.bcmlir`/`.mlirbc`，对应多个候选各编一份。

### 8.8 本章结论

- 4096 行变成 40 份并行程序，一份占一个 AI Core，每份靠编号领走一段块再循环，这是并行。
- 一行里的 4096 个数是一个块，一次读取、一次计算，内层循环只执行一次；块太小慢几十到几百倍，XBLOCK 还受后端上限约束。
- 循环里的每一行代码，是把 inner_fn 运行一遍写出来的，`ops.load` 变 `tl.load`。
- 包装函数负责分配显存、调矩阵乘、启动 kernel、返回结果。

接下来还有一个工程问题：12 个候选每个都要编一遍，第一次调用很慢，第二次调用和重启进程后还要重新编吗？这是编译缓存，第 9 章；候选是怎么选的，是 autotune，第 10 章。

---

## 第 9 章 编译缓存：第一次为什么慢，之后为什么快

第一次调用几乎全花在编译上，其中 Triton 编译占三分之二；同一进程靠 guard 复用内存里的结果；重启后靠 FX 图缓存从磁盘读取，查找用缓存键，把所有影响生成代码的东西算成一个哈希。本章仍用第 1 章的 f，四个独立进程共用一个缓存目录（[脚本](../../server-scripts/benchmark-diagnosis/20261201_npu_compiler_notes/ch09_cache_v2.py)）。

### 9.1 第一次调用的 35.6 s 花在哪

编译以后连着调用两次：[第一次 35.6 s，第二次 1.0 ms](../../server-results/npu-compiler-notes/20261201_shengteng116/ch09_cache_v2_cold/result.json)，差了三万多倍。第一次的时间是这样分的（`compile_times()` 的各阶段计时，见 [compile_times.txt](../../server-results/npu-compiler-notes/20261201_shengteng116/ch09_cache_v2_cold/compile_times.txt)）：

| 阶段 | 时间 | 怎么量的 |
|---|---:|---|
| 导入 torch、torch_npu | 5.2 s | 进程启动，编译开始之前 |
| 版本指纹 | 0.46 s | Triton 编译器库哈希 0.22 s 加 torch 源码哈希 0.24 s |
| Dynamo 抓图 | 0.04 s | `bytecode_tracing` |
| AOTAutograd | 0.64 s | `create_aot_dispatcher_function` 减 `compile_fx_inner` |
| Inductor 翻译、调度、代码生成 | 10.8 s | `compile_fx_inner` 减 Triton 编译 |
| Triton 编译 | 22.8 s | `async_compile.precompile`，19 个 `.npubin` |
| 候选实测 | 约 8 ms | 12 个候选各跑一遍 |
| 首次执行、写缓存、其他 | 约 1.3 s | 余数 |

真正的计算只有稳态的 0.64 ms。两点说明：这次为了把 Triton 编译单独量出来，把 `compile_threads` 设成 1，候选串行编译；默认多线程时第一次调用约 11 s（第 1 章）。和 GPU 对照，GPU 上 Triton 编译 0.95 s、版本指纹 0.95 s；NPU 上 Triton 编译慢了二十多倍，因为每个候选都要走 triton-ascend 到 bishengir 这条长链，版本指纹反而便宜，因为要哈希的库小得多。

### 9.2 第二次调用为什么只要 1 ms

第二次调用时 f 的代码没变、输入形状也没变，再编译一遍得到的代码和第一次完全相同，所以不再编译。第一次编译完的结果和第 3 章的 guard 一起挂在 f 上，guard 记的是这份结果在什么条件下能用。第二次调用先查 guard，[日志](../../server-results/npu-compiler-notes/20261201_shengteng116/logs/ch09_cache_v2_warm.log)里 `Guard eval latency = 43.88 us`；通过就直接运行第 8 章的 wrapper，不再抓图、翻译、编译。约 1 ms 里 0.64 ms 是 NPU 在算，剩下是启动 kernel 和 Python 调用。把编译结果保存起来、条件相同时直接拿来用，这叫**编译缓存（caching）**；guard 就是这份缓存能不能用的条件。

### 9.3 重新启动 Python：编译结果还在吗

内存里的东西 Python 一退出就没了。新进程再调用同一个 f，[第一次 0.94 s](../../server-results/npu-compiler-notes/20261201_shengteng116/ch09_cache_v2_warm/result.json)，不是 35.6 s。日志里多了一行 `LocalFxGraphCache: {hit: 1, miss: 0, put: 0}`：Dynamo 照样抓图 0.04 s、版本指纹照样算 0.46 s，然后按抓出的图到磁盘上找到编译结果、读进来 0.4 s 左右，AOTAutograd、Inductor、Triton 编译全部跳过。把编译结果按图写入磁盘、重启后直接读取，这叫 **FX 图缓存**。它按图保存、按图查找，所以 Dynamo 抓图这一步省不掉：要先抓出图，才知道去找哪个文件。

第一次编译完以后，缓存目录里多了这些东西（[cache_inductor](../../server-results/npu-compiler-notes/20261201_shengteng116/ch09_cache_v2_shared/cache_inductor)）：

```text
cache_inductor/
├── cz/<hash>.py                 # 第 8 章那个文件：kernel 源码 + wrapper
├── cz/<hash>.debug/             # fx_graph_readable.py、ir_pre_fusion.txt、output_code.py 等
├── fxgraph/jy/<hash>/           # FX 图缓存：整个编译结果打包，连机器码也在里面
├── aotautograd/<hash>/<hash>    # AOTAutograd 前后向切分的结果
├── 2w/<hash>.best_config        # 自动调优选中的块配置
cache_triton/<hash>/             # 每个候选一份：.ttir .ttadapter .bcmlir .mlirbc .npubin
```

### 9.4 磁盘上的结果怎么知道还能不能用：缓存键

磁盘上的文件是上一次留下的，这期间可能改了 f、升级了 torch。按函数名保存不行：把加 1 改成加 2，函数名还是 f，读到的却是加 1 的代码。所以查找用的名字要包含所有影响生成代码的东西，把它们拼在一起算一个**哈希**，这串字符叫**缓存键（cache key）**，也就是 `fxgraph/jy/` 后面那串。

torch 2.13 的 `FxGraphHashDetails` 里放进缓存键的有：FX 图本身；输入的形状、步幅、dtype、设备；编译参数（配置补丁、shape env 等）；torch 源码哈希；系统信息，设备型号加 Triton 版本哈希；Inductor 的全部配置项，这次是 583 项，后端选择 `npu_backend` 就在其中；用户自定义的 Triton kernel 源码。

实验验证：新进程把加 1 改成加 2，ATen 图只变一行（add 的常数），[第一次调用 25.1 s](../../server-results/npu-compiler-notes/20261201_shengteng116/ch09_cache_v2_add2/result.json)，日志 `LocalFxGraphCache: {hit: 0, miss: 1, put: 1}`，fxgraph 下多出第二个目录 `xd/…`；再开一个进程改回加 1，[0.94 s](../../server-results/npu-compiler-notes/20261201_shengteng116/ch09_cache_v2_back/result.json)，再次命中 `jy/…`。现在磁盘上两份并存，各用各的键。25.1 s 比 35.6 s 短，是因为第二个阶段的 combine kernel 和加 1 版本完全相同，`LocalAutotuneCache: {hit: 1, miss: 1}`，它的编译和实测省掉了。

```mermaid
flowchart TD
    A["调用 f"] --> B{"进程内已有匹配的编译结果？<br/>（guard 通过）"}
    B -- "是" --> C["直接运行 wrapper"]
    B -- "否" --> D["Dynamo 抓图（省不掉）"]
    D --> E["按图算缓存键<br/>FX 图 + 输入元信息 + 编译参数 + 配置项 + 设备 + 版本指纹"]
    E --> F{"磁盘上有这个键？"}
    F -- "是" --> G["读取 fxgraph 缓存<br/>日志：LocalFxGraphCache hit=1"]
    F -- "否" --> H["AOTAutograd → Inductor → Triton 编译 → 候选实测"]
    H --> I["结果写回内存（挂在 f 上 + guard）<br/>并写入磁盘缓存<br/>日志：miss=1, put=1"]
    G --> C
    I --> C
```

### 9.5 昇腾NPU与GPU有什么区别

缓存结构相同：FX 图缓存、Triton 缓存、autotune 结果都落盘，查找逻辑是上游的。差别在两处。一是键：`npu_backend` 作为 Inductor 配置项进入缓存键，换后端不会误用旧缓存。二是产物和时间：Triton 缓存里是 `.ttir`、`.ttadapter`、`.npubin`，没有 `.ptx`、`.cubin`；自动调优结果写在 `.best_config`，由 torch_npu 自己的 `npu_triton_heuristics.py` 读写。因为 NPU 上 Triton 编译要 22.8 s，磁盘缓存省下的时间比 GPU 上多得多，重启后从 35.6 s 降到 0.94 s。

### 9.6 本章结论

- 第一次调用 35.6 s 几乎全在编译：Triton 编译 22.8 s、Inductor 10.8 s、导入 5.2 s、AOT 0.64 s、版本指纹 0.46 s、Dynamo 0.04 s；真正的计算 0.64 ms。
- 之后靠内存里的缓存：guard 通过直接运行 wrapper，检查只要 44 μs。
- 重启靠 FX 图缓存：Dynamo 照样抓图、指纹照样算，Inductor 和 Triton 的结果从磁盘读，0.94 s。
- 缓存键把 FX 图、输入、配置项、设备、版本指纹算成一个哈希，键相同才用磁盘上的文件；改一个常数键就变。

下一章看编译时间的另一个来源：max-autotune 主动增加候选，它到底带来了什么？

---

## 第 10 章 矩阵乘模板与 autotune：max-autotune 编译那么久，在做什么

矩阵乘占 f 四分之三以上的时间却一直交给现成库；编译器可以用模板自己生成矩阵乘，块大小等参数算不准就全部编译、实测挑最快（autotune）；模板还能把后面的逐元素运算接在末尾（尾部融合）。本章用 `relu(x @ y + 1)`，矩阵乘后面紧跟一个能接上尾部的逐元素运算。

### 10.1 问题：多等了 4 秒，为什么没变快

第 1 章的 wrapper 里矩阵乘只是一句 `extern_kernels.mm`，前面九章的编译器只管了后面那一小段。torch.compile 有个模式叫 max-autotune，打开它编译器会尝试自己生成矩阵乘。实测（[默认](../../server-results/npu-compiler-notes/20261201_shengteng116/ch10_v2_relu_default_fp32/result.json)、[max](../../server-results/npu-compiler-notes/20261201_shengteng116/ch10_v2_relu_max_fp32/result.json)）：

| 模式 | 第一次调用 | 之后每次调用 |
|---|---:|---:|
| 默认 | 4.21 s | 578.42 μs |
| max-autotune | 7.85 s | 585.03 μs |

多等了近 4 s，一点没有变快；再看生成的代码，矩阵乘还是 `extern_kernels.mm`，后面还是单独的 `triton_unk_fused_add_relu_0`。这一章回答：多出来的时间在做什么，做完了为什么还是用现成的库。

### 10.2 矩阵乘能不能直接生成：模板

第 6 章讲过 Inductor 描述一个运算就是写出输出的每个数怎么计算。矩阵乘输出第 i 行第 j 列是 x 的第 i 行和 y 的第 j 列对应相乘再求和，这是一个规约，按前几章的办法编译器就能生成它的 kernel。可是这样每个输出都要单独读 x 的一行、y 的一列。相邻的输出用的是同一批数：同一行的输出都读 x 的这一行，同一列的输出都读 y 的这一列。那就把输出分块，一次计算一整块，比如 128 行 × 128 列，只用到 x 的 128 行和 y 的 128 列，把这些数分批读到片上反复使用。

这种分块写法结构是固定的：一份程序算一块，一层循环每次读 x、y 的一小块相乘累加。Inductor 不去从公式里推导它，而是直接用一份人提前写好的代码，花括号和参数留出要填的地方：矩阵的形状、读取和写入的位置、每一块多大、用几个 warp、预取几批，编译时再填。提前写好、留出要填的地方、编译时再填进去的代码叫**模板（template）**。下面是 Inductor 真正生成的矩阵乘 kernel（[源码](../../server-results/npu-compiler-notes/20261201_shengteng116/ch10_bypass_relu_fp32/cache_inductor/34/c34okxt2uu5dzsl2vsc5bjy2xpamepgk2muxckishn3b4ineo6ma.py) 节选），填进去的是 128×128 的块、每次读 32 列：

```python
def triton_mm(arg_A, arg_B, out_ptr0):
    BLOCK_M : tl.constexpr = 128
    BLOCK_N : tl.constexpr = 128
    GROUP_M : tl.constexpr = 8
    pid = tl.program_id(0)                        # 整个输出分成 32×32 = 1024 块，每份一块
    ...
    pid_m = ...                                   # 从编号算出这块在第几行、第几列
    pid_n = ...
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=ACC_TYPE)
    for k_idx in range(0, tl.cdiv(K, BLOCK_K)):   # K=1024，每次 32 列，循环 32 次
        a = tl.load(A + ...)                      # 读 x 的 128 行 × 32 列
        b = tl.load(B + ...)                      # 读 y 的 32 行 × 128 列
        acc += tl.dot(a, b, ...)                  # 相乘、累加
    tl.store(out_ptr0 + ..., acc, mask)           # 写入这一块
    # ---- 模板在这里留了接入尾部运算的位置 ----
```

### 10.3 这台 NPU 上模板默认不参与：一道按核数设的门

打开 max-autotune 以后，日志里出现（[日志](../../server-results/npu-compiler-notes/20261201_shengteng116/logs/ch10_v2_relu_max_fp32.log) 第 74 行）：

```text
Not enough SMs to use max_autotune_gemm mode
```

追到源码，链条是这样的。Inductor 给 `aten.mm` 的 lowering 是 `tuned_mm`，它先问 `_use_template_for_gpu`：要不要加 Triton 模板候选。这个判断最后一项是 `is_big_gpu`，上游写的是 `multi_processor_count >= 68`（按 NVIDIA 的 SM 数定的），910B3 只有 40 个 AI Core，直接判为“不够大”，模板候选一个都不加，候选里只剩 aclnn 的现成实现。torch_npu 其实准备了自己的一套矩阵乘候选，CATLASS、CK、C++、Triton 持久化和常驻 B 几种模板都在 `torch_npu/_inductor/kernel/mm.py` 的 `tuned_mm` 里，可它只在老的 `triton` 后端加载器里注册（[torch_npu/_inductor/__init__.py](../../inductor-meta-worktree/pytorch/torch_npu/_inductor/__init__.py) 第 297 行），本环境用的 `triton_experimental` 加载器（第 357 行起）没有调它，所以 `aten.mm` 落到上游那条路上。诊断脚本的输出证实了这一点：编译前后 `lowerings[aten.mm]` 的模块都是 `torch._inductor.kernel.mm`（[日志](../../server-results/npu-compiler-notes/20261201_shengteng116/logs/ch10_template_diag.log)）。

所以默认配置下，max-autotune 在这台 NPU 上扩大的是逐元素和规约的候选，不是矩阵乘：

| 用例 | 默认候选数 | max 候选数 | 默认第一次调用 | max 第一次调用 | 稳态时间 |
|---|---:|---:|---:|---:|---|
| `relu(x@y+1)`，fp32 | 3 | 17 | 4.21 s | 7.85 s | 578 → 585 μs |
| `relu(x@y+1)`，bf16 | 0 | 17 | 3.73 s | 7.93 s | 185 → 178 μs |
| `relu(x@y+1).sum(1)`，fp32 | 12 + 7 | 29 + 12 | 11.54 s | 26.87 s | 644 → 631 μs |

多出来的编译时间都花在这些候选上（[sum 的结果](../../server-results/npu-compiler-notes/20261201_shengteng116/ch10_v2_sum_max_fp32/result.json)），矩阵乘没有动。

### 10.4 绕过这道门：7 个候选全部实测，库赢两百倍

为了看模板候选在这台 NPU 上到底表现如何，用实验手段把 `is_big_gpu` 补丁成恒为 True（[脚本](../../server-scripts/benchmark-diagnosis/20261201_npu_compiler_notes/ch10_template_bypass.py)），其余不变。这次 7 个候选都进了实测：6 种 Triton 模板填法加 aclnn 的库（[日志](../../server-results/npu-compiler-notes/20261201_shengteng116/logs/ch10_bypass_relu_fp32.log) 第 95～105 行）：

| 候选 | fp32 实测 | bf16 实测 |
|---|---:|---:|
| aclnn 现成库 | **约 0.48 ms**（第 1 章 profile） | **不到 0.17 ms**（eager 整函数 170 μs） |
| 模板 128×128，每次 32 列 | 102.76 ms | 84.40 ms |
| 模板 128×64，每次 32 列 | 102.96 ms | 84.89 ms |
| 模板 64×64，每次 64 列 | 202.02 ms | 166.56 ms |
| 模板 64×128，每次 32 列 | 202.48 ms | 166.33 ms |
| 模板 64×64，每次 32 列 | 203.00 ms | 167.46 ms |
| 模板 32×32，每次 32 列 | 406.71 ms | 337.41 ms |

块越大越快，最快的模板仍比库慢两百倍（fp32）和五百倍（bf16），所以两次都选了库，[fp32 结果](../../server-results/npu-compiler-notes/20261201_shengteng116/ch10_bypass_relu_fp32/result.json)、[bf16 结果](../../server-results/npu-compiler-notes/20261201_shengteng116/ch10_bypass_relu_bf16/result.json)。代价：每个模板编 3.7～4.1 s，6 个加实测 8.9 s，第一次调用从 7.85 s 涨到 26.3 s。原笔记在 GPU 上模板最快的只比库慢 3%，换 bf16 模板还赢了；这台 NPU 上模板的效率只有库的几百分之一，相当于“按公式直接生成”那一档，原因本次没有进一步定位。

把每个候选都编译出来、实际运行计时、挑最快的，这叫 **autotune（自动调优）**。第 8 章块大小的 12 个候选是 autotune，max-autotune 就是把候选加多；实测结果写进第 9 章的缓存（`.best_config`），重启后不用再测。

```mermaid
flowchart LR
    A["模板 + 形状"] --> B["列出候选填法<br/>块大小 × 线程数 × 预取批次"]
    B --> C["每种填法编译成机器码"]
    C --> D["加上现成的库"]
    D --> E["用真实形状运行、计时"]
    E --> F["挑最快的 → 写入缓存（best_config）"]
    F --> G{"后面的逐元素运算能接在模板末尾？"}
    G -- "能，且模板赢了：接上后缀再实测一次" --> H["尾部融合"]
    G -- "库赢了 / 接不上" --> I["库 + 单独 kernel"]
```



### 10.5 尾部融合：为什么没发生

模板循环结束时这一块的结果在 `acc` 里还在片上，写入显存之前留了一个位置，像加 1、ReLU 这样一个数一个数算的运算可以放在这里算完再写，矩阵乘的结果就不用先写显存再读回来，这叫**尾部融合（epilogue fusion）**。它只在模板赢了的时候发生：库的 kernel 没有留这个位置，后面接不上。本例库赢了，所以 wrapper 里是 `extern_kernels.mm` 加一个单独的 `triton_unk_fused_add_relu_0`，和默认模式一样。torch_npu 自己的模板也支持这种融合（源码里叫 CV fusion，把 add、ReLU 填进模板的 `store_output`），同样因为 10.3 的原因没有参与。

### 10.6 昇腾NPU与GPU有什么区别

方法论一样，候选全部编译、实测挑最快，但四件事不同。① 一道按 NVIDIA SM 数定的门把模板挡在外面（10.3），torch_npu 自己的候选又只在另一个后端加载器里注册。② 候选空间：`npu_triton_heuristics.py` 重写了逐元素、规约、模板几类候选的生成，先按 UB 容量估算过滤（`_filter_by_ub_estimate`），再按块数和核数是否均衡过滤（`_filter_balanced_xblock_configs`）。③ 计时：默认用 MSPTI 取设备侧耗时（`enable_mspti_autotune`，预加载 libmspti.so），拿不到时退回事件计时。④ vLLM 层面：vLLM 给单尺寸 range 默认注入 max-autotune，vllm-ascend 的平台层默认把它关掉（`VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE` 默认 0）。

### 10.7 本章结论

- 矩阵乘模板是一份人写好的分块代码，填进形状和块大小就是 Inductor 自己生成的矩阵乘；这台 NPU 上它比 aclnn 的库慢两百倍以上，fp32 和 bf16 都一样。
- 默认配置下模板根本不参与：上游 `is_big_gpu` 要求 68 个计算单元，910B3 只有 40 个；torch_npu 自己的候选没在 `triton_experimental` 加载器里注册。
- autotune 靠实测：候选全部编译、运行、计时，谁快用谁，结果写进缓存；max-autotune 多出的编译时间在本机上都花在逐元素和规约候选上。
- 尾部融合只在模板赢了时发生，库的 kernel 接不上。

下一章转向另一类开销：即使每个 kernel 都很快，CPU 一个一个提交 kernel 仍可能让 NPU 等待。NPU Graph 要解决的是这段提交开销。

---

## 第 11 章 NPU Graph：启动 kernel 的时间能不能省掉

kernel 很小、层数很多时，NPU 在等 CPU 发下一个 kernel（启动开销）；NPU Graph 把一整串 kernel 的启动记录下来，以后 CPU 只发一条命令整串重放；代价是地址、形状都固定，输入要复制进来，形状一变就重新记录。

### 11.1 问题：NPU 在等 CPU

第 10 章的 f 每次调用 CPU 这边只花零点几毫秒，可 NPU 算一次要 0.6 ms，CPU 的时间藏在 NPU 时间后面看不出来。换一个例子：把 f 的计算重复 32 层，每一层都是矩阵乘、加 1、ReLU、softmax，每次调用只输入 16 行，这很像小批量推理：层数多、数据少。隐藏维取两种：4096，每层 kernel 较大；256，每层 kernel 很小。

先量启动一个 kernel 的开销：对一个 16 个数的张量反复 `add_(1.0)`，CPU 提交每个约 15 μs，设备时间也约 15 μs，说明这点计算本身几乎不花时间，设备时间全是在等下一个 kernel（[微基准](../../server-results/npu-compiler-notes/20261201_shengteng116/ch11_v2_h4096_eager/result.json)）。

再看 32 层模型一次调用里 CPU 和 NPU 各在做什么。第 8 章讲过 wrapper 按顺序一行一行启动 kernel，隐藏维 4096 时每层 3 个 kernel（矩阵乘的库、add + ReLU、softmax），一次调用 96 个。每启动一个 kernel，CPU 都要运行 wrapper 里的这一行、准备参数、把命令发给 NPU。两种隐藏维下三种方式的实测（[脚本](../../server-scripts/benchmark-diagnosis/20261201_npu_compiler_notes/ch11_graph_v2.py)）：

| 隐藏维 | 方式 | kernel 数/调用 | CPU 提交/调用 | NPU 时间/调用 | 墙钟/调用 |
|---|---|---:|---:|---:|---:|
| 4096 | eager | 128 | 2,783 μs | 2,859 μs | 2,881 μs |
| 4096 | 普通 Inductor | 96 | 1,679 μs | 2,564 μs | 2,565 μs |
| 4096 | NPU Graph | 96 | 478 μs | 2,610 μs | 2,610 μs |
| 256 | eager | 128 | 2,573 μs | 2,571 μs | 2,574 μs |
| 256 | 普通 Inductor | 64 | 933 μs | 937 μs | 934 μs |
| 256 | NPU Graph | 64 | 445 μs | 452 μs | 448 μs |

隐藏维 4096 时，96 个 kernel 的 CPU 提交一共 1.68 ms，平均 17.5 μs 一个；NPU 每个 kernel 平均要算 26.7 μs，CPU 发完一个时 NPU 还在算上一个，CPU 的时间藏在 NPU 时间后面，这次调用多久由 NPU 决定。隐藏维 256 时每层只有 2 个 kernel（行宽 256 不超过第 5 章的阈值，softmax 被拆开并和 add、ReLU 融成了一个 Triton kernel），64 个 kernel 的 CPU 提交 933 μs、平均 14.6 μs 一个；NPU 每个 kernel 平均 14.6 μs，和 CPU 持平，CPU 发出一个、NPU 算完就停下来等下一个，这次调用多久由 CPU 决定。

CPU 为每个 kernel 花的这段准备和发送时间叫**kernel 启动开销（launch overhead）**。前面讲的合并也在减少启动开销：eager 128 个 kernel，编译后 96 个或 64 个。可矩阵乘调用的是现成的库，不能再合并，减不下去了。能不能让 CPU 不再一个一个地启动？

### 11.2 记录一次，以后整串重放

这些 kernel 每次调用的都是同样的 kernel、顺序一样、形状一样、读写的显存位置也一样，变化的只有输入里的数。既然每次都一样，CPU 为什么要每次都重新发一遍？想法是：把这一串启动命令记录下来，以后每次调用 CPU 只发一条命令，把记录下来的整串从头运行一遍。torch.compile 里打开它的开关是 `mode="reduce-overhead"`；NPU 上的实现是 torch_npu 的 `torch.npu.NPUGraph`，日志分类名显示 `cudagraphs`，实际记录的是 npugraph tree。

```mermaid
flowchart LR
    subgraph R["记录（启动期，一次）"]
        A1["程序照常走一遍<br/>kernel 并不真的运行"] --> A2["连同参数记下所有启动命令<br/>组成一张图"]
    end
    subgraph P["重放（每次调用）"]
        B1["CPU：把新的 x 复制进记录时的那块显存"] --> B2["CPU：发一条命令「重放」"] --> B3["NPU：kernel 一个接一个运行<br/>中间几乎没有空隙"]
    end
    R -.-> P
```

实测第一次调用在编译，第二次调用在记录（隐藏维 4096 时 21 ms，256 时 19 ms），从第三次开始才是重放。隐藏维 256 的模型重放时每次调用从 934 μs 降到 448 μs，快 2.1 倍，CPU 这边从 933 μs 降到 445 μs，NPU 的 kernel 紧挨着运行。隐藏维 4096 的模型呢？2,565 μs 变成 2,610 μs，没有变快，因为时间本来就花在 NPU 上，CPU 的省下来也看不出。NPU Graph 只在 NPU 等 CPU 的时候有用：kernel 越多、越小，省下的越多。

### 11.3 三个约束：地址固定、输出被覆盖、形状固定

记录下来的命令里写死了每个 kernel 读写的显存地址。重放时这些地址不会变，第一个 kernel 读取的永远是记录时 x 所在的那块显存。

| 约束 | 原因 | 处理 |
|---|---|---|
| **地址固定** | 记录的参数里写的都是地址 | 输入先复制进记录时的那块显存；权重这类地址固定的输入叫**静态输入（static input）**，32 层权重上 GB，每次复制太慢，torch.compile 认为模型参数的地址不会变就不复制 |
| **输出被覆盖** | 输出写在记录时分配好的那块显存里 | 上游实现里，先调用得到 a、再换输入得到 b，a 里的数已经变成了 b 的，要保留就得在下一次调用前自己 `clone`。本次 torch_npu 上实测 a 没有被覆盖（保存 a 后换输入再调用，a 和原来的拷贝仍然相等），这是实现差异，不要依赖它 |
| **形状固定** | 形状写进了记录 | 输入从 16 行换成 32 行，要重新编译再重新记录：隐藏维 4096 时 5.39 s，256 时 10.55 s；换回 16 行时日志 `Recording npugraph tree for symint key 32`、`for symint key 16`，两种形状各有一份记录，直接重放 |

### 11.4 昇腾NPU与GPU有什么区别

昇腾没有 CUDA Graph，对应物是 ACL Graph：torch_npu 提供 `torch.npu.NPUGraph`，同样是记录 / 重放语义。vllm-ascend 用 `ACLGraphWrapper` 替代 vLLM 的 `CUDAGraphWrapper`，每个捕获尺寸对应一个 `NPUGraph` 实例，运行时按 num_tokens 选实例重放。三条约束相同：地址固定、输出可能被覆盖、形状固定要重新捕获。本次的差别是输出没有被覆盖，这一点以实现为准。

### 11.5 本章结论

- kernel 很小、层数很多时，NPU 在等 CPU：每启动一个 kernel 约 15 μs 的启动开销，这次调用多久由 CPU 决定。
- NPU Graph 把整串启动记录下来，以后一条命令重放；隐藏维 256 的 32 层模型每次调用从 934 μs 降到 448 μs，隐藏维 4096 时没有区别。
- 重放时地址和形状都是固定的：输入先复制进来，权重作为静态输入不复制，形状一变就要重新记录。

还有一个问题：推理服务每一步收到的请求数都不一样，输入形状一直在变，可 Graph 要求形状固定，vLLM 这样的推理框架专门为这件事想了办法，第 13 章讲。下一章先把这些名字整理一遍：Triton、AscendC、Catlass、aclnn 到底是什么。

---

## 第 12 章 kernel 语言与库全景：NPU 上的对应关系

Triton、AscendC、Catlass、aclnn、CANN、Inductor 后端这些名字常被放在一起比较，但它们不是同一种东西：有的是写 kernel 的语言（一套写法加一个编译器），有的是用某种语言写好的 kernel 库（区别在于什么时候编译成机器码），还有的指的是 torch.compile 里选择 kernel 的几个接入位置。这一章内容多，适合当成一份整理，需要的时候回来查阅。

### 12.1 三个基本概念：kernel 语言、kernel 库、接入位置

kernel 是 NPU 上运行的一段程序，总得有人写出来。写 kernel 用的语言叫 **kernel 语言**，比如 Triton：你用它写出一段程序，编译器把它翻译成 NPU 能运行的机器码。一门 kernel 语言就是“一套写法，加上一个编译器”。用某种 kernel 语言写好、给别人直接调用的一组 kernel 叫 **kernel 库**，比如 aclnn：CANN 里预先写好、编译好的几千个算子。一个 kernel 库一定是用某种语言写的，aclnn 用的是华为自己的 C++ 扩展（AscendC 一类）。

再看 torch.compile：Inductor 要为图里每一部分决定用哪个 kernel，可以自己生成，也可以调用库里写好的。决定最后用哪个 kernel 的位置有好几个，这一章叫**接入位置**。平时说的“Inductor 的后端”“torch.compile 的后端”多数时候指其中某一个位置。同一个名字可以和好几样东西连在一起：Triton 是一种 kernel 语言，也是 Inductor 自动生成 kernel 时用的语言，“Triton 后端”指的是 Inductor 里生成 Triton 代码的那个位置，不是 Triton 这门语言本身；Catlass 是一个 kernel 库，Inductor 选矩阵乘实现时候选里也有用它写的模板。听到一个名字，先分清它是一种 kernel 语言还是一个 kernel 库，再看 torch.compile 在哪个位置用到它。

### 12.2 一个 kernel 在 NPU 上怎么运行

第 8 章讲过：一个 kernel 启动份数等于 AI Core 数，910B3 是 40 个 Vector 核，一份程序占一个核，块在 kernel 里再分给各核。补上硬件结构：一颗 910B3 有 20 个 Cube 核、40 个 Vector 核。Cube 核专门做矩阵乘小块，输入是 fp16、bf16、int8 这类低精度类型；Vector 核做逐元素和规约，第 1～8 章生成的 kernel 都在 Vector 核上跑。内存分三层：容量最大、速度最慢的是 HBM 显存，64 GB；每个核里有一块本地缓存 UB，192 KiB，数据要先搬进来再做向量运算；最快的是寄存器。核和核之间不共享片上存储，一个核算完的部分和要给另一个核用，得先写回 HBM 再读，第 1 章的两阶段规约就是这么交接的。

写一个快的 kernel，要决定的就是这些事：每个核负责哪些数据、数据什么时候搬进 UB、用 Cube 还是 Vector 算、多个核之间怎么交接。下面每一门 kernel 语言都用同一个问题去看：这些事，哪些要写 kernel 的人自己写，哪些交给编译器决定。

### 12.3 kernel 语言：AscendC、Catlass、Triton

**AscendC**：最底层的写法，相当于 NPU 上的 CUDA C++。在 C++ 里加一组 Ascend 扩展：显式地申请 UB、用 `DataCopy` 搬数据、用向量指令一次处理 UB 里的一整段、用 `Cube` 指令做矩阵乘，核内怎么分工、UB 怎么分配、什么时候同步全部手写；编译器（bisheng）只负责把它翻译成机器码，不替你做这些决定。CANN 的算子库和 torch_npu 的很多 `npu_*` 融合算子就是用它写的，写一个能用满 Cube 算力的矩阵乘工作量和 CUDA C++ 相当。

**Catlass**：Ascend 版的 CUTLASS。一个 C++ 模板库，把矩阵乘拆成一层层零件，块的大小、Cube 和 Vector 核怎么分工、数据怎么搬进 UB 都写成模板参数，填好参数组合出一个完整的矩阵乘 kernel。torch_npu 自己的矩阵乘候选里就有用它写的模板（`CATLASS1xGemmTemplate`，第 10 章的 `tuned_mm`）。

**Triton**：再往上一层，OpenAI 开源的 kernel 语言，triton-ascend 把它移植到了 NPU。RMSNorm 一个 program 负责一块，`tl.load` 读一整块，平方、求和、乘系数，`tl.store` 写回，十几行。代码里没有核、没有 UB、没有向量指令，`tl.load` 读的是一整块数据，`tl.sum` 求的是整块数据的和。每个核读哪几个数、数据怎么搬进 UB、向量化读取一次读多少，都是 triton-ascend 的编译器决定的；写矩阵乘时 `tl.dot` 怎么落到 Cube 指令上、循环怎么做流水线也是编译器决定。写 kernel 的人只决定一个 program 负责多大的块，以及 `num_warps`、`num_stages` 这几个参数，一般交给 autotune 挨个实测。好处是容易写，这也是 Inductor 选择 Triton 作为生成目标的原因：Inductor 只需要生成“每块怎么计算”，最难的部分交给 Triton 的编译器。代价是编译器没想到的写法你也写不出来，而且编译器做得不一定好：第 10 章看到 Inductor 自带的 Triton 矩阵乘模板在 910B3 上比 aclnn 的库慢两百倍。

编译链和 GPU 不同：GPU 上 Triton 源码经 `.ttir`、`.ttgir`、`.llir`、`.ptx` 到 `.cubin`；NPU 上 triton-ascend 把源码编成 `.ttir`，转成 Ascend 适配层表示 `.ttadapter`（这一层做分块和循环的自动变换，torch_npu 注释里提到的 `--enable-auto-blockify-loop` 就在这里），再由 bishengir-compile 编成 `.npubin`。GPU 上线程布局在 `.ttgir` 这一层由编译器加上去，NPU 上对应的是 `.ttadapter` 这一层。

### 12.4 kernel 库：aclnn 和 Inductor 生成的 kernel

看一个 kernel 库问两个问题就够了：它是用什么 kernel 语言写的？它的 kernel 什么时候编译成机器码？

| 库 | 用什么写的 | 什么时候编译 | 特点 |
|---|---|---|---|
| **aclnn**（CANN 算子包） | 华为闭源，AscendC 一类 | 安装 CANN 时就编译好 | PyTorch 在 NPU 上的默认实现：torch_npu 把 ATen 算子分发到 aclnn；调用时按形状挑一个合适的 kernel；矩阵乘、softmax、ReduceSum 这些原生实现都来自它 |
| **Inductor 生成的 Triton kernel** | Inductor 自动生成的 Triton 源码 | 第一次调用时编译，走第 9 章的磁盘缓存 | 逐元素、规约和它们融合的结果；能按模型的具体形状和融合结果生成代码，代价是第一次调用要等编译 |
| **torch_npu 的融合算子** | 华为用 AscendC 写的 `npu_*` 算子 | 安装时编译好 | 比如 vLLM 图里出现的 `npu_add_rms_norm_bias`、`npu_swiglu`，把几个算子合成一个 aclnn 调用 |

和 GPU 上的 cuBLAS 对应的是 aclnn：都是安装时编译好的闭源库，都是矩阵乘的默认实现。GPU 上 Inductor 的 Triton 模板只比 cuBLAS 慢 3%，NPU 上差两百倍（第 10 章），所以在这台 NPU 上矩阵乘交给 aclnn 是合理选择。

### 12.5 torch.compile 的四个接入位置

“后端”这个词在 torch.compile 里至少指四个不同的位置，从外往里看：

| 位置 | CUDA / 上游 | 昇腾本次对应 |
|---|---|---|
| ① Dynamo 后端，`torch.compile(backend=…)` | 拿到整张图、负责变成可运行代码的程序：inductor / cudagraphs / openxla | `backend="inductor"`；vLLM 走自己的 compiler 接口，`backend="inductor"` 时由 InductorAdaptor 调 `compile_fx` |
| ② Inductor 生成代码用哪种语言 | 逐元素、规约及融合结果 → triton（默认）、halide、pallas | `TORCHINDUCTOR_NPU_BACKEND=triton_experimental`：torch_npu 的加载器替换代码生成和启发式，`NPUTritonKernel` 替换上游 `TritonKernel`；另有 `mlir`、`dvm` 两个 NPU 后端 |
| ③ 矩阵乘 / 注意力在几种现成实现里实测 | cuBLAS 对 Triton 模板，max-autotune 再加 CUTLASS 等 | aclnn 的外部 kernel 对 Triton 模板；torch_npu 还准备了 CATLASS、CK 等模板（第 10 章：默认被 `is_big_gpu` 挡住） |
| ④ ATen 算子的实现 | 分发器按设备选 CUDA 实现 | torch_npu 注册的 `npu.*` 算子经分发器被选中，比如 `npu_add_rms_norm_bias`；vLLM 的 `custom_ops` 决定哪些算子整体保留（第 13 章） |

**第一个位置在最外面**：Dynamo 把 PyTorch 运算记成一张图交给后端，这里的后端就是“拿到整张图、负责把它变成可运行代码的那个程序”。平时说的各种“后端”几乎都不在这个位置。

**第二个位置：Inductor 自己生成代码时生成哪种语言。** 逐元素和规约 lowering 后变成“每个输出怎么计算”的描述，调度器分组融合，由代码生成写出 kernel。这个位置负责所有普通节点，数量最多；只有这个位置是从计算的描述自动生成代码，能这样自动生成的实际上只有 Triton，所以 Inductor 生成 kernel 的上限受 Triton 能表达什么限制。它还影响融合：调度器决定哪些节点融合时会问代码生成后端“这样融合以后能不能生成代码”，第 7 章的 `max_fused_reads` 门槛就是 NPU 后端在这里拒绝合并的例子。torch_npu 在这个位置替换得最多：代码生成、块配置启发式、启动代码生成、规约拆分都是它自己的。

**第三个位置：矩阵乘和注意力在几种现成实现里实测。** 打开 max-autotune 时 Inductor 才做这种实测：aclnn 的外部 kernel 对 Triton 模板。第 10 章看到这台 NPU 上默认只有 aclnn 一个候选，绕过门槛后模板参与但慢两百倍。注意力也有类似的位置：`torch_npu/_inductor/kernel/flex_attention.py` 给 flex_attention 登记了 NPU 的 Triton 模板。这个位置的特点：只对矩阵乘、注意力这几种算子起作用，而且库的 kernel 不能和前后的运算融合，Triton 模板能把后面的逐元素运算接在末尾。

**第四个位置已经不在编译器里**：PyTorch 每个算子最后落到一个 ATen 算子上，再由分发器按设备选一个实现；在 NPU 上选中的是 torch_npu 注册的实现，矩阵乘落到 aclnn，`rms_norm` 可以落到 `npu_add_rms_norm_bias` 这样的融合算子。第 13 章 vLLM 的 FX 图里，`torch.ops._C_ascend.npu_add_rms_norm_bias` 就是一个被整体保留、不拆分的节点，Inductor 看到它只是一个调用。

### 12.6 本次实验：三种写 kernel 的方式

**Inductor 自动生成**。以 RMSNorm 为例，`x * rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)` 被自动写成 `triton_unk_fused_add_mean_mul_pow_rsqrt_0`，eager 119.72 μs，compiled 116.23 μs，输出差为 0。不需要用户手写规约和逐元素融合，编译器从普通 PyTorch 表达式得到 Triton kernel。

**用户直接写 Triton**。一个简短的向量加法：

```python
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    x_value = tl.load(x_ptr + offsets, mask=mask)
    y_value = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x_value + y_value, mask=mask)
```

直接启动的结果正确，冷编译 3.13 s，稳态 93.66 μs，说明 triton-ascend 本身能把这个用户 kernel 编译到 910B3。

**用户 Triton 经 Inductor 接入**。把同一函数交给 `torch.compile`：Dynamo 能把它表示成 `triton_kernel_wrapper_functional`，Inductor 在子进程预编译时失败，报 `ImportError: libtorch_npu.so: cannot open shared object file`（[结果与堆栈](../../server-results/npu-compiler-notes/20261201_shengteng116/ch12_backend_layers_v2/result.json)）。因此要区分三件事：直接写 Triton 可用；用户 Triton 经 Inductor 的接入路径在本环境有导入问题；Inductor 自动生成的 Triton 大量成功（前面各章）。这是当前环境的工程问题，不说明 Triton 后端不可用，也不说明用户 Triton 一定接不进来。

### 12.7 本章结论

遇到一个新名字问三个问题：第一，它是一种 kernel 语言还是一个 kernel 库？第二，如果是库，它用什么语言写、kernel 什么时候编译？第三，torch.compile 在哪个接入位置用到它？三个问题回答完，它在这张图上的位置就清楚了。落到昇腾：AscendC、Catlass、Triton 是 kernel 语言；aclnn、torch_npu 的融合算子、Inductor 生成的 kernel 是库；Inductor 的 triton_experimental 是代码生成后端，矩阵乘在 aclnn 和 Triton 模板之间选，`npu_*` 算子通过分发器被选中。本次实测里，Inductor 自动生成的 Triton 能用，直接写的 Triton 能用，用户 Triton 经 Inductor 接入在本环境失败。

---

## 第 13 章 vLLM：请求数一直在变，ACL Graph 还怎么用

> 一句话：按一张尺寸表每种大小提前录一张图，运行时把请求数向上补齐到最近的大小；注意力每步长度都在变，就留在图外、注意力之间的各段分别记录（piecewise），或者把长度放在固定地址、整一步录成一张图（full）；13 个请求各生成 32 个 token，整轮时间从 1.83 s 降到 0.39 s。

### 13.1 问题：形状偏偏一直在变

第 11 章把 f 重复 32 层、输入固定 16 行，NPU Graph 把一次调用里的 kernel 记下来、以后整串重放。可记录下来的形状是固定的：输入从 16 行换成 32 行，要重新编译再重新记录，实测这一下来 5.39 s。推理服务里形状偏偏一直在变：服务每一步把所有正在生成的请求放在一起处理，每个请求生成一个新的 token，一个请求就是输入里的一行；有的请求生成完了离开，又有新的请求进来，所以每一步的行数都不一样。

本次用 vLLM 跑 Qwen3-0.6B（28 层，bfloat16），13 个请求一起提交，每个请求固定生成 32 个 token，`max_num_seqs=16`。脚本在 [advanced_experiments.py](../../server-scripts/benchmark-diagnosis/20261201_npu_compiler_notes/advanced_experiments.py) 第 166 行起：

```python
llm = LLM(model="/mnt/weight/Qwen3-0.6B", dtype="bfloat16",
          compilation_config={"backend": "inductor", "cudagraph_mode": "PIECEWISE",
                              "cudagraph_capture_sizes": [1, 2, 4, 8, 16]},
          max_model_len=1024, max_num_seqs=16, enable_prefix_caching=False)
prompts = [f"请用中文详细介绍第 {i + 1} 种可再生能源，包括原理、优缺点和应用。" for i in range(13)]
sampling = SamplingParams(max_tokens=32, min_tokens=32, ignore_eos=True, temperature=0.0)
outputs = llm.generate(prompts, sampling)
```

第一步把 13 段提示词一起算完（prefill），之后 31 步每步 13 行（decode）。13 不在尺寸表里，下面先解决这件事。

### 13.2 补齐：借用 16 行的那份记录

第一个想法：遇到新的行数当场记录一次。第 11 章已经看到代价，重新编译加记录要好几秒，服务的延迟会时不时地变长。

那就在启动的时候把每一种行数都提前记录好。记录哪些大小？vLLM 有一张固定的尺寸表，不指定时按下面的规则生成（[vllm/config/vllm.py](../../inductor-meta-worktree/.upstream-vllm-0.33.0/vllm/config/vllm.py) 第 2410 行）：

```python
# 1, 2, 4, then multiples of 8 up to 256 and then multiples of 16
# up to max_graph_size
cudagraph_capture_sizes = [1, 2, 4] + list(range(8, 256, 8)) + list(
    range(256, max_graph_size + 1, 16))
```

`max_graph_size = min(max_num_seqs × 2, 512)`，默认 `max_num_seqs=256` 时表里有 51 种大小。行数多了间隔才变大：100 个请求补齐到 104，多算的只占 4%；行数少的时候每个 kernel 都很小，NPU 等的是 CPU，多算几行几乎不花时间。本次把表缩到 `[1, 2, 4, 8, 16]`，13 行补齐到 16，多算的 3 行算完直接丢掉。把行数向上凑到一个记录过的大小、多出来的部分算完丢掉，这叫**补齐（padding）**。

补齐在 vLLM 的分发器里做（[vllm/v1/cudagraph_dispatcher.py](../../inductor-meta-worktree/.upstream-vllm-0.33.0/vllm/v1/cudagraph_dispatcher.py) 第 71、233 行）：

```python
def _compute_bs_to_padded_graph_size(self) -> None:
    """Pre-compute the mapping from batch size to padded graph size."""
    max_size = self.compilation_config.max_cudagraph_capture_size
    capture_sizes = self.compilation_config.cudagraph_capture_sizes      # [1, 2, 4, 8, 16]
    self._bs_to_padded_graph_size: list[int] = [0] * (max_size + 1)
    for end, start in zip(capture_sizes + [max_size + 1], [0] + capture_sizes):
        for bs in range(start, end):
            if bs == start:
                self._bs_to_padded_graph_size[bs] = start
            else:
                self._bs_to_padded_graph_size[bs] = end                 # 13、14、15 → 16

def dispatch(self, num_tokens: int, uniform_decode: bool = False, ...):
    if (
        not self.keys_initialized
        or self.cudagraph_mode == CUDAGraphMode.NONE
        or max_size is None
        or num_tokens > max_size                                      # 超过表里最大的大小
        or allowed_modes <= {CUDAGraphMode.NONE}
    ):
        return CUDAGraphMode.NONE, BatchDescriptor(num_tokens)        # 不用图，直接运行编译好的代码
```

编译不用做这么多次。vLLM 在模型上标明 token 的个数这一维是会变的，这就是第 3 章讲的动态形状：交给 Inductor 的 FX 图里，token 维是一个符号 `s72`（[分段模式的日志](../../server-results/npu-compiler-notes/20261201_shengteng116/logs/ch13_vllm_piecewise.log)第 73 行起，第 0 段）：

```python
def forward(self, arg0_1: "i32[s72][1]npu:0", arg1_1: "Sym(s72)", arg2_1: "bf16[151936, 1024][1024, 1]npu:0", ...):
    convert_element_type: "i64[s72][1]npu:0" = torch.ops.prims.convert_element_type.default(arg0_1, torch.int64)
    embedding: "bf16[s72, 1024][1024, 1]npu:0" = torch.ops.aten.embedding.default(arg2_1, convert_element_type)
    ...
```

日志里 `Compiling a graph for compile range (1, 8192) takes 161.34 s`：Inductor 按 1～8192 个 token 编译一次，一份代码通用所有行数；记录按尺寸表做 5 次。

### 13.3 注意力能不能也录进去：分段记录

可是 Qwen3 每一层还有注意力。一个请求生成新的 token 时要读取这个请求前面所有 token 留下的数据，这些数据存在显存里叫 KV cache；每个请求前面的 token 数都不一样，每生成一步又各多 1 个，所以每一步开始前 CPU 都要把这一步每个请求的长度整理出来交给注意力。

把注意力也录进去行不行，先要弄清图能录什么。图录下的是一串固定的 kernel 启动：哪个 kernel、启动几份、每个参数当时的值（指针也好、整数也好）；重放就是把这一串原样再发一遍，只有显存里的内容可以变。录制时在 Python 里做的事——读列表、按整数切片、if/else 选 kernel、算工作区大小——重放时一件都不会再做。vllm-ascend 的注意力后端在源码里把这一点写得很直白（[attention_v1.py](../../inductor-meta-worktree/vllm-ascend/vllm_ascend/attention/attention_v1.py) 第 200～208 行）：

```python
# Graph-capturing backends must source cu_seqlens/seqused from
# these instead of the CPU lists above -- ACL-graph replay re-executes
# only device work, so Python-side refreshes of hand-managed buffers
# never run again after capture.
query_start_loc_gpu: torch.Tensor = None
seq_lens_gpu: torch.Tensor = None
```

而注意力每一步都有一堆这样的 Python 工作。以 vllm-ascend 默认的 `AscendAttentionBackend`（同一个文件；日志没有打印后端名，其他后端细节不同，但每步在 CPU 上重建元数据这一点一样）为例，每步做三件事：

1. **重建元数据**（`AscendAttentionMetadataBuilder.build`，第 327 行起）：`seq_lens_list = seq_lens.tolist()`（第 399 行）把每个请求的长度从显存拷回 CPU 变成 Python 列表，`actual_seq_lengths_q = query_start_loc_cpu[1:].tolist()`（第 367 行）算出每个请求的 query 长度，再按这一步的 batch 判定 `attn_state` 是 PrefillNoCache、PrefillCacheHit、DecodeOnly 还是 ChunkedPrefill。
2. **按长度切输入**（`forward_fused_infer_attention`，第 958 行起）：`num_tokens = actual_seq_lengths_q[-1]`，`query = query[:num_tokens]`，用这个每步都变的 Python 整数决定 kernel 的输入形状。
3. **按状态选 kernel、传长度**（`_get_fia_params`，第 915 行起）：按 `attn_state` 分四支算 `actual_seq_lengths_kv`，其中 PrefillNoCache 一支是 `torch.cumsum(seq_lens).tolist()`，又是一个新的 Python 列表；再按有没有 mask、是不是 prefill 和 decode 混合，决定调 `npu_fused_infer_attention_score` 的哪一种，把 `actual_seq_lengths`、`actual_seq_lengths_kv` 两个 Python 列表当参数传进去。

这三件事没有一件是图能录的：Python 列表传给 kernel 时被拷进参数区，图把参数区录了下来，重放再用就是录制那一刻的长度；`query[:num_tokens]` 让 kernel 的输入形状跟着一个每步都变的整数走，图里的形状只能是录制时那一个；走哪个分支是 Python 里的 if/else，图不会重新判断。所以 piecewise 把注意力留在图外，让这些代码每步照常跑，只录注意力之间的部分——那里面只有形状由补齐后的 token 数决定的张量运算，没有每步要重新决定的 Python 逻辑。

整图记录（13.4）是把这些 Python 工作从录制路径上拿掉：录制时改走 `full_graph_fia`（第 703 行），长度从两块固定的显存缓冲 `seq_lens_gpu`、`query_start_loc_gpu` 读，模型运行器每步在重放前把新的长度原地写进去；每次重放只允许重新绑定长度和 block table（`FIAParamProvider`，第 515 行），mask、启动份数、工作区在录制时定死且要对任何长度都成立，所以只录 decode 步这一种情形。细节放下一节。

最直接的办法：注意力不记录，每一步照常运行，只记录注意力之间的部分。Qwen3-0.6B 有 28 层、28 个注意力，把模型切成 29 段，每一步：重放第 1 段、运行第 1 个注意力、重放第 2 段、运行第 2 个注意力……到最后一段。vLLM 是在 Dynamo 抓到的图上切的：`compilation_config.splitting_ops` 列出要切开的算子，图里每遇到一个就在它前后各切一刀，切出来的各段交给 Inductor 编译，注意力本身留在图外。默认的切分列表是 vLLM 的注意力算子（[vllm/config/compilation.py](../../inductor-meta-worktree/.upstream-vllm-0.33.0/vllm/config/compilation.py) 第 768 行 `_attention_ops`），vllm-ascend 再补上自己的几个（[platform.py](../../inductor-meta-worktree/vllm-ascend/vllm_ascend/platform.py) 第 104 行 `NPU_INDUCTOR_EXTRA_SPLITTING_OPS`），本次最终配置（[日志](../../server-results/npu-compiler-notes/20261201_shengteng116/logs/ch13_vllm_piecewise.log)第 37 行）：

```text
'splitting_ops': ['vllm::unified_attention_with_output', 'vllm::unified_mla_attention_with_output',
                  'vllm::mamba_mixer2', ..., 'vllm::unified_kv_cache_update',
                  'vllm::mla_forward', 'vllm::dsa_forward', ...]
```

日志里 `TRACED GRAPH` 出现 29 次、Inductor 的 debug 产物有 29 份（`model__0` … `model__28`），和 28 层对得上；注意力算子 `unified_attention_with_output` 在这 29 张图里一次都没出现。看中间的一段（第 233 行起，`Forward graph 1`）长什么样：输入是上一个注意力的输出 `arg0_1: "bf16[s72, 16, 128]"`，然后是本层剩下的部分（行末注释为本书所加）：

```python
def forward(self, arg0_1: "bf16[s72, 16, 128][2048, 128, 1]npu:0", arg1_1: "Sym(s72)",
            arg2_1: "bf16[1024, 2048][2048, 1]npu:0", ...):
    view: "bf16[s72, 2048][2048, 1]npu:0" = torch.ops.aten.view.default(arg0_1, [-1, 2048])
    unquantized_gemm: "bf16[s72, 1024][1024, 1]npu:0" = torch.ops.vllm.unquantized_gemm.default(view, arg2_1)          # o_proj
    npu_add_rms_norm_bias = torch.ops._C_ascend.npu_add_rms_norm_bias.default(unquantized_gemm, arg3_1, arg4_1)
    ...
    unquantized_gemm_1: "bf16[s72, 6144][6144, 1]npu:0" = torch.ops.vllm.unquantized_gemm.default(getitem, arg5_1)   # gate_up_proj
    npu_swiglu: "bf16[s72, 3072][3072, 1]npu:0" = torch.ops.npu.npu_swiglu.default(unquantized_gemm_1)
    unquantized_gemm_2: "bf16[s72, 1024][1024, 1]npu:0" = torch.ops.vllm.unquantized_gemm.default(npu_swiglu, arg6_1)  # down_proj
    npu_add_rms_norm_bias_1 = torch.ops._C_ascend.npu_add_rms_norm_bias.default(unquantized_gemm_2, getitem_2, arg7_1)
    ...
    unquantized_gemm_3: "bf16[s72, 4096][4096, 1]npu:0" = torch.ops.vllm.unquantized_gemm.default(getitem_3, arg8_1)   # qkv_proj
    split_with_sizes = torch.ops.aten.split_with_sizes.default(unquantized_gemm_3, [2048, 1024, 1024], -1)
    ...                                                                                                              # q、k 的 RMSNorm
    npu_rotary_embedding = torch.ops.vllm.npu_rotary_embedding.default(arg11_1, view_2, view_4, arg13_1, 128, 128, True)
    ...
    return (view_5, view_7, view_8, view_6, getitem_5)      # q、k、v、输出的空位、residual，交给图外的注意力
```

`unquantized_gemm`、`npu_add_rms_norm_bias`、`npu_swiglu`、`npu_rotary_embedding` 是 vLLM / vllm-ascend 注册的自定义算子，Inductor 不拆它们（第 12 章的 custom_ops 机制），直接当外部 kernel 调用；夹在中间的 RMSNorm 等被拆开、由 Inductor 生成 Triton kernel。最后一段只剩 13 个外部 kernel，所以 Inductor 日志写 `found 0 possible fusions`。

```mermaid
flowchart LR
    subgraph PW["分段记录 piecewise（注意力留在图外）"]
        direction LR
        R1["重放 第 1 段"] --> A1["运行 注意力 1"] --> R2["重放 第 2 段"] --> A2["运行 注意力 2"] --> dots["…"] --> A28["运行 注意力 28"] --> R29["重放 第 29 段"]
    end
```

然后每一段都按尺寸表的 5 种大小各记录一次：日志里 `Capturing CUDA graphs (PIECEWISE): 5/5`，`Graph capturing finished in 6 secs, took 0.15 GiB`。注意力留在图外照常运行、注意力之间的每一段分别记录，这叫**分段记录（piecewise）**。实测 13 个请求整轮（13 × 32 = 416 个 token）从 1.4072 s 降到 0.7268 s。

### 13.4 整一步只重放一次：整图记录

分段以后 CPU 每一步还要运行 28 次注意力、重放 29 段，能不能整一步只重放一次？上一节列的三个障碍，整图记录各用一个办法拿掉：

- **长度不再经过 Python 列表**：录制时注意力改走 `full_graph_fia`，长度从两块固定的显存缓冲读——`seq_lens_gpu`（每个请求的 KV 长度）和 `query_start_loc_gpu`（每个请求的 query 起点），模型运行器每步在重放前把新值原地写进去。这和第 11 章"记录下来的地址是固定的，新的输入就复制进那块显存"是同一个办法，只是用在长度上。
- **形状不再由 Python 整数决定**：补齐（13.2）已经把 token 数凑成固定值，kernel 的输入就是补齐后的那块张量，多出来的行在重放之后丢掉，图里不再做 `query[:num_tokens]`。
- **分支不再每步判断**：只录 decode 步。录制时用"每个请求 1 个 query token"的假 batch，`attn_state` 固定是 DecodeOnly；mask、`sparse_mode`、工作区都按"对任何长度都成立"的取法定死，源码注释写明重放时 `FIAParamProvider` 只更新长度和 block table、mask 不能重绑（[attention_v1.py](../../inductor-meta-worktree/vllm-ascend/vllm_ascend/attention/attention_v1.py) 第 687～695 行），工作区按最大值申请。prefill 和混合步的 `attn_state` 不是 DecodeOnly，录不进这张图，就不走图。

vLLM 里把 `cudagraph_mode` 设成 `FULL_DECODE_ONLY`，vllm-ascend 的处理是把切分列表清空（[platform.py](../../inductor-meta-worktree/vllm-ascend/vllm_ascend/platform.py) 第 2011～2013 行）：

```python
elif compilation_config.cudagraph_mode.has_full_cudagraphs():
    # Don't split the FX graph for static kernel; it would compile multiple times.
    compilation_config.splitting_ops = []
```

于是 Dynamo 抓到的整张图不再切分：日志里 `TRACED GRAPH` 只出现 1 次，注意力算子出现在图里（[整图模式的日志](../../server-results/npu-compiler-notes/20261201_shengteng116/logs/ch13_vllm_full.log)）：

```python
auto_functionalized = torch.ops.higher_order.auto_functionalized(
    torch.ops.vllm.unified_attention_with_output.default,
    query = view_4, key = view_6, value = view_7, output = view_5,
    layer_name = arg10_1, output_scale = None, output_block_scale = None, kv_cache_dummy_dep = None)
```

整张图里有 28 个 `unified_attention_with_output`、28 个 `npu_rotary_embedding`、112 个 `unquantized_gemm`（28 层 × 4）、112 个 `npu_add_rms_norm_bias`、28 个 `npu_swiglu`。注意力的 query/key/value 来自图里的 `view`，KV cache 按 `layer_name` 找，长度没有出现在这个调用的参数里，由注意力后端每步写进设备上一块固定的缓冲区。本次 32 步里每步长度都在变，四种方式的输出 SHA-256 仍然完全一致，说明重放时读到的是最新的长度，而不是记录那一刻的。

`FULL_DECODE_ONLY` 里的 decode only 是说只有每个请求只算 1 个 token 的步（decode）才整图重放；第一步 prefill 的行数是 13 段提示词的 token 总数、各请求长短不一，不走图，直接运行编译好的代码。本次日志 `Capturing CUDA graphs (FULL): 5/5`，`Graph capturing finished in 6 secs, took 0.30 GiB`。实测整轮 0.3882 s。

### 13.5 四种方式放在一起看

四种方式都先预热一轮，再测三轮；每轮 13 个请求、共生成 416 个 token。"每 token 时间"是整轮墙钟除以 416，包含 prefill 分摊，不是纯 decode kernel 时间。

| 方式 | 启动时间 | 三轮墙钟中位数 | 每 token 墙钟 | 相对 eager |
|---|---:|---:|---:|---:|
| [eager](../../server-results/npu-compiler-notes/20261201_shengteng116/ch13_vllm_eager/result.json) | 133.14 s | 1.8295 s | 4.398 ms | 1.00× |
| [Inductor，Graph NONE](../../server-results/npu-compiler-notes/20261201_shengteng116/ch13_vllm_inductor_none/result.json) | 332.42 s | 1.4072 s | 3.383 ms | 快 23.1% |
| [PIECEWISE](../../server-results/npu-compiler-notes/20261201_shengteng116/ch13_vllm_piecewise/result.json) | 321.00 s | 0.7268 s | 1.747 ms | 快 60.3% |
| [FULL_DECODE_ONLY](../../server-results/npu-compiler-notes/20261201_shengteng116/ch13_vllm_full/result.json) | 332.88 s | 0.3882 s | 0.933 ms | 快 78.8% |

四种方式的输出 SHA-256 完全相同（`08ad04c4…`），每种方式的三轮输出也一致，加速没有改变生成内容。

三种编译方式的启动时间比 eager 多 188～200 s，花在哪里日志里都有：

| 阶段 | eager | Inductor NONE | PIECEWISE | FULL_DECODE_ONLY |
|---|---:|---:|---:|---:|
| Dynamo 抓图（bytecode transform） | — | 7.24 s | 7.13 s | 7.23 s |
| Inductor 编译（compile range 1～8192） | — | 163.87 s，29 段 | 161.34 s，29 段 | 115.11 s，1 段 |
| 编译 + 预热合计 | — | 199.59 s | 197.02 s | 131.55 s |
| 记录 Graph | — | — | 6 s，0.15 GiB | 6 s，0.30 GiB |
| 引擎初始化合计 | 68.49 s | 263.82 s | 266.26 s | 200.75 s |

编译是大头，记录本身只要 6 秒、不到 0.3 GiB。整图比分段少编译 28 段，引擎初始化（编译 + 预热 + 记录）从 266.26 s 降到 200.75 s；表里的总启动时间还包含进程拉起、导入和加载权重，三种编译方式都落在 321～333 s。这些方式适合长期服务；只跑一个很短的离线任务，稳态省下的时间抵不过冷启动。

第 11 章手写的 32 层模型开 Graph 没有收益，这里为什么这么大？第 11 章隐藏维 4096、float32，每个 kernel 都很重，设备时间是主要部分；vLLM 里 bfloat16、每步最多 16 行，28 层里每个 kernel 都很小，CPU 提交占了每步的大半。分段记录把 29 段各自的提交压成一次重放，整图再把 28 次注意力以外的提交全部压成一次，收益就是 1.41 → 0.73 → 0.39 s。

### 13.6 昇腾NPU与GPU有什么区别

- **入口与配置**：vLLM 官方的编译后端开关 `compilation_config.backend="inductor"`。vllm-ascend 的 [platform.py](../../inductor-meta-worktree/vllm-ascend/vllm_ascend/platform.py) 据此设置环境变量（`TORCHINDUCTOR_NPU_BACKEND=triton_experimental`、强制 `VLLM_USE_STANDALONE_COMPILE=0`），`custom_ops` 未显式设置时补 `all`（第 563 行），关掉 NPU 没适配的 12 个 vLLM 融合 pass 开关（第 114 行 `_INDUCTOR_TRACK_PASS_FLAGS_OFF`）和 `combo_kernels`（第 573 行，最终配置日志里确认是 `False`）。
- **图捕获**：`ACLGraphWrapper`（[vllm_ascend/compilation/acl_graph.py](../../inductor-meta-worktree/vllm-ascend/vllm_ascend/compilation/acl_graph.py) 第 71 行）替代 CUDA Graph，是第 11 章的 NPU Graph 包装在 vLLM 里的样子；日志里的进度条仍叫 `Capturing CUDA graphs`（上游的打印），运行后出现 `ACL graph replay is active`。尺寸表、补齐、分段 / 整图的逻辑与设备无关，昇腾直接复用 vLLM 上游。
- **切分规则**：PIECEWISE 用上游的注意力算子列表，再加 vllm-ascend 自己的 `NPU_INDUCTOR_EXTRA_SPLITTING_OPS`；FULL / FULL_DECODE_ONLY 直接 `splitting_ops=[]`。`FULL_AND_PIECEWISE` 在昇腾上走 PIECEWISE 分支、外面再套一层整图的 `ACLGraphWrapper`（platform.py 第 528～540 行的注释），本次没有测。
- **图里的算子**：矩阵乘是 `torch.ops.vllm.unquantized_gemm`，加残差的 RMSNorm、SwiGLU、旋转位置编码是 vllm-ascend 的 `npu_add_rms_norm_bias`、`npu_swiglu`、`npu_rotary_embedding`，都不拆、不参与融合；Inductor 真正生成的只有 q/k 的 RMSNorm 这类小算子。

### 13.7 小结

- 请求数一直在变：按尺寸表每种大小提前录一张，运行时把请求数向上补齐到最近的大小，多算的丢掉；编译只做一次（动态形状，token 维是 `s72`），记录按表做。
- 注意力每步长度都在变，不能直接记录：留在图外、注意力之间的各段分别记录（piecewise，Qwen3-0.6B 是 29 段）；长度放固定地址、启动参数不随长度变时整一步录成一张图（full）。
- 13 个请求各生成 32 个 token：1.83 → 1.41 → 0.73 → 0.39 s；代价是启动多 190～200 s，记录只要 6 s。

**术语**：补齐（padding）、尺寸表、KV cache、prefill / decode、分段记录（piecewise）、整图记录（full）、FULL_DECODE_ONLY。

---

## 全文结论：这次 NPU 复现究竟说明了什么

### 1. 编译器的结构优化是真实的，但性能结论必须逐例验证

add/ReLU 被内联、两个规约加一个逐元素运算合成一个 kernel、前向保存 bool 掩码、Triton 多候选编译，这些都能从产物中直接看到。它们不是日志上的空宣传。

但第 1 章默认 rsplit 融合路径变慢、第 7 章另一种融合变快、第 10 章更多候选无稳定收益，说明“图优化成功”与“端到端更快”之间还隔着具体 kernel 和硬件实现。第 1 章的后续复测进一步定位到触发条件和调用开销：关闭 `rsplit_outer` 改用单阶段融合后，完整函数从 eager 的 669.51 μs 降到 623.76 μs，说明应当修正具体实现，而不是接受性能退化。

### 2. NPU 不能简单沿用 GPU 的 kernel 图景

本次 910B3 的规约采用 40 核部分和和第二阶段归并，产物是 TTIR、TTAdapter、MLIR 和 `.npubin`。这个额外阶段在动态形状下的正确性问题见同目录的 [torch_npu_rsplit动态形状错误](torch_npu_rsplit动态形状错误.md)，它说明后端新增实现必须逐层检查，不能只检查 Dynamo 图。

### 3. 原生 ACLNN 与生成 Triton 是协同关系，不是替代关系

矩阵乘和 softmax 保留原生调用是合理路径。原生 Add/ReLU/ReduceSum 在基础用例中甚至更快；第 7 章把两个规约和一个逐元素运算合成一个 kernel 后，又比 eager 快 13.5%。后端真正要做的是按图和形状选择合适实现，而不是把所有节点都强制生成 Triton。

### 4. 正确性优先于“编译次数少”和“日志显示成功”

第 3 章的动态形状实验编译次数完全正常，输出检查却发现默认 rsplit 路径结果错误（见同目录的 [torch_npu_rsplit动态形状错误](torch_npu_rsplit动态形状错误.md)）。用户 Triton 能被 Dynamo 识别，也不代表子进程编译一定成功。每项实验都应保留输出检查、生成代码和失败堆栈。

### 5. 真实收益要同时看稳态、冷启动和使用场景

- 基础编译可带来数秒到数十秒的冷启动；
- max-autotune 会增加候选和编译时间；
- Graph 记录需要额外时间和显存；
- vLLM 上分段 / 整图记录把 13 个请求的一轮从 1.41 s 压到 0.73 / 0.39 s，代价是启动多 190～200 s；长期服务能把这些成本摊薄，短任务则未必划算。

---

## 附录 A 产物与术语对照

| 名称 | 本次含义 | 在哪里看 |
|---|---|---|
| FX Graph | Dynamo/AOT 记录的计算图 | `fx_graph_readable.py` |
| Guard | 判断旧编译结果是否适用的条件 | `TORCH_LOGS=guards` 日志 |
| Inductor IR | inner_fn、范围、缓冲区和依赖 | `ir_pre_fusion.txt`、`ir_post_fusion.txt` |
| wrapper | 分配缓冲区并按顺序调用 kernel 的 Python 函数 | `output_code.py` |
| `triton_experimental` | torch_npu 内的 Inductor Triton 代码生成后端 | 环境变量 `TORCHINDUCTOR_NPU_BACKEND` |
| ACLNN | CANN 原生算子实现 | profiler 中的 Add、Relu、ReduceSum 等 |
| TTIR (`.ttir`) | Triton 中间表示 | `cache_triton/` |
| TTAdapter (`.ttadapter`) | Ascend 适配层 IR | `cache_triton/` |
| `.bcmlir` / `.mlirbc` | MLIR 文本或字节码产物 | `cache_triton/` |
| `.npubin` | NPU 可执行二进制 | `cache_triton/` |
| `workspace_0` | 40 核部分和的交接区，不是 add/ReLU 逻辑输出 | wrapper 与两阶段 kernel |
| `pin_xr` | 请求固定 XBLOCK/R0_BLOCK 的实验开关 | 块大小结果与实际 launcher |
| NPU Graph | torch_npu 的图记录与重放机制 | `TORCH_LOGS=npugraph` |
| 尺寸表 | 启动时按这些行数各录一张图 | `cudagraph_capture_sizes`、`Capturing CUDA graphs` 进度条 |
| 补齐（padding） | 运行时把请求数向上凑到表里的大小 | `vllm/v1/cudagraph_dispatcher.py` |
| PIECEWISE | 注意力留在图外，注意力之间的各段分别记录 | vLLM 编译配置与日志 |
| FULL_DECODE_ONLY | 仅 decode 使用整步 Graph | vLLM 编译配置与日志 |
| `LocalFxGraphCache` | 跨进程复用 Inductor 编译结果的磁盘缓存 | `TORCH_LOGS=cache` |

结果目录中，结构化计时主要保存在 `result.json`，FX/IR/wrapper 在 `debug/`，底层产物在 `cache_triton/`，实际启动时抓取的 Triton 源码和候选配置在 `kernels/`。

## 附录 B 本次实测数据速查

| 实验 | NPU 结果 | 应当怎样理解 |
|---|---|---|
| 完整 `sum` 函数 | 584.97 μs → 653.19 μs | 默认 rsplit 融合路径慢 11.7% |
| 尾部 `add+ReLU+sum` | 105.15 μs → 170.66 μs | 默认 rsplit 路径比原生三个 kernel 慢 |
| 关闭 `rsplit_outer` 的复测 | 104.85 μs eager → 106.77 μs compiled | 单融合 kernel 已接近 eager，问题在默认规约策略 |
| 完整函数 `no_rsplit` | 669.51 μs eager → 623.76 μs compiled | 不回退的普通编译路径已超过 eager |
| 推理峰值显存 | 128.00 MiB → 64.64 MiB | 中间矩阵确实减少 |
| Guard 检查 | 约 35.64～44.37 μs | 进程内复用的前置检查 |
| 11 种形状 | `False` 8 版后 eager；`None`/`True` 2 版；`True`+关 duck sizing 1 版 | 复用版本的输出与 eager 一致 |
| 图中断 | 2 图、1 中断；723.66 μs → 2,530.38 μs | 数据分支切断融合并引入同步 |
| 前向保存量 | 64 MiB → 16 MiB → 重算约 0 | bool 掩码与重算取舍 |
| 前向+反向 | 1,802.35 → 1,638.02 → 2,264.82 μs | 默认加速，重算变慢 |
| softmax | 保留 `aten._softmax`；634.50 → 642.83 μs | 没有按原笔记分解融合 |
| 调度融合，Σ\|h\|、Σh²、相除 | 760.94 μs 禁止融合 → 577.13 μs 融合；eager 666.86 μs | 4 节点→2 组，buf0 少读一遍 |
| 块配置，单阶段规约尾部 | 2×4096 104 μs；1×4096 106 μs；16×4 6,685 μs；1×1 94,201 μs | 块太小慢 64～905 倍，XBLOCK 上限 16 |
| 编译缓存 | 冷 35.6 s（Triton 编译 22.8 s）；重启命中 0.94 s；改常数后 25.1 s；再次改回 0.94 s | 磁盘缓存有效且按图区分 |
| max-autotune | 逐元素候选 3→17；矩阵乘模板被 `is_big_gpu` 门挡住；绕过后模板 102.8 ms 对库 0.48 ms | 库赢两百倍，多编译无收益 |
| 32 层 NPU Graph | 隐藏维 256：934 → 448 μs；隐藏维 4096：2,565 → 2,610 μs | 只在 NPU 等 CPU 时有用；启动开销约 15 μs/kernel |
| 直接 Triton 向量加法 | 93.66 μs | 直接可用；Inductor 子进程路径失败 |
| Qwen3-0.6B，13 请求 | 1.8295 → 1.4072 → 0.7268 → 0.3882 s | eager → Inductor → piecewise → full |

## 附录 C 复现开关与阅读顺序

### 常用开关

```bash
# 每次执行 Python 前
source env.sh

# FX、Guard、重编译、AOT、融合与调度
TORCH_LOGS="graph,guards,recompiles,graph_breaks,aot,fusion,schedule"

# 当前 torch 2.13 的自动调优日志名，不是 autotune
TORCH_LOGS="autotuning"

# NPU Graph 记录；实际日志行可能归属 __cudagraphs
TORCH_LOGS="npugraph"

# 磁盘缓存命中与未命中
TORCH_LOGS="cache"

# 保存 FX、IR、output_code 等 debug trace
TORCH_COMPILE_DEBUG=1
```

每项缓存路径应指向新的实验目录，避免把旧缓存误认为冷编译；只有验证缓存命中时才共享目录。

### 建议的产物阅读顺序

1. 先看 `result.json`，确认测量对象、时间和正确性；
2. 再看 `fx_graph_readable.py`，确认编译器接收到的运算；
3. 看 `ir_pre_fusion.txt`，理解 inner_fn、缓冲区和依赖；
4. 看融合日志，确认调度器如何分组；
5. 看 `output_code.py`，确认 wrapper 的真实调用顺序和参数；
6. 看 `kernels/` 与 `cache_triton/`，确认实际 Triton 源码、首选块配置和底层二进制；
7. 最后看 profiler 或 NPU Graph 日志，把静态产物与真实执行对应起来。

### 相关文档

- [torch_npu_rsplit动态形状错误](torch_npu_rsplit动态形状错误.md)：第 3 章动态形状实验中发现的 torch_npu 代码生成问题，含定位过程、源码位置和绕开方法。
