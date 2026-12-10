# 附录 C Inductor lowering 路径速查（torch 2.7.1）

这个附录面向 Inductor 开发者，回答的问题是：某个 `aten.*` 算子在 Inductor 里会被编译成什么样的 kernel。表中的数字和归类都以 torch 2.7.1 为准。

Inductor 的核心数据结构是 `torch/_inductor/lowering.py` 里定义的 `lowerings: Dict[OpOverload, Callable]`。这个字典把每个 `aten.*` overload 映射到一个返回 IR 节点的 Python 函数。调度器（scheduler）拿到 IR 节点之后，再把它们组合成 Triton kernel。

`lowerings` 里的注册项按生成代码的方式可以分成四类：pointwise、reduction、template 和 fallback。遇到一个不认识的算子，先判断它走这四条路径中的哪一条，问题就解决了一半。`make_pointwise`、`make_reduction`、`make_fallback` 三个工厂函数和 `register_lowering`、`register_pointwise` 的实现见 [07-Lowering-从FX图到Inductor-IR](../01-Inductor编译器/07-Lowering-从FX图到Inductor-IR.md)，pointwise 的融合决策见 [09-融合策略与调度](../01-Inductor编译器/09-融合策略与调度.md)。

## 四类注册方式总览

| 类别 | 注册机制（lowering.py 内） | 生成的 IR / 核 | 数量级（torch 2.7.1） | 融合性 |
|---|---|---|---|---|
| pointwise | `register_pointwise`，或者直接 `register_lowering` 加 `make_pointwise` | `ir.Pointwise` 节点，再融合成 Triton 的 elementwise 核 | 约 67 处 `register_pointwise`，含别名合计约 76 处 | 很强：多个 pointwise 算子融合进同一个核 |
| reduction | `make_reduction(...)` 加 `register_lowering` | `ir.Reduction`（含 scan） | 9 处 `make_reduction` 调用，另有若干直接注册 | 受限：reduction 是融合的汇点（sink） |
| template | `kernel/mm.py`、`kernel/bmm.py` 里的 `@L.register_lowering`，配合 `autotune_select_algorithm` 和 `TritonTemplate` | `ir.Choice`，再选定一个 Triton 的 mm、bmm 模板 | mm、bmm、addmm、baddbmm、scaled_mm、convolution、flex_attention | 弱：模板核自成一体，几乎不参与融合 |
| fallback | `make_fallback(op)` | `ir.FallbackKernel`，运行时退回 eager 的 `aten`（NPU 上是 ACLNN） | 112 行调用，92 个不同的算子 | 无：fallback 是融合的边界 |

表中的数字来自对 `lowering.py` 的统计：`grep -c "make_fallback(" lowering.py` 得到 112，`grep -oE "make_fallback\([a-z_.]+" | sort -u | wc -l` 得到 92，`grep -c register_pointwise` 得到 67，`grep -c "make_reduction("` 得到 9。

这张表和下文 template 一节的清单，是按 `lowering.py` 和 `kernel/` 目录下的注册统计的。[第 15 章](15-归一化.md)和[第 16 章](16-填充-上采样与采样.md)把归一化算子和上采样算子归为 template 或 fallback，这里的清单没有列出它们。

## pointwise：逐元素算子融合成 elementwise 核

pointwise 算子的每个输出元素只依赖输入中同一位置的元素，没有跨位置的数据依赖。Inductor 把一串 pointwise 算子整体融合进一个 Triton kernel（fused pointwise），这是 Inductor 性能的最大来源。

注册的方式是 `register_pointwise(op, type_promotion_kind=...)`，它把算子注册成 `make_pointwise(...)` 返回的 handler，handler 输出 `ir.Pointwise` 节点。调度器的 fusion pass 再把若干连续的 `ir.Pointwise` 合成一个 kernel。

torch 2.7.1 中的典型算子如下表。

| 子族 | 算子 |
|---|---|
| 算术 | `add`、`sub`、`mul`、`div`、`neg`、`rsqrt`、`sqrt`、`pow`、`fmod`、`remainder` |
| 逐元素数学 | `exp`、`log`、`log1p`、`exp2`、`sin`、`cos`、`tanh`、`sigmoid`、`erf`、`erfinv`、`reciprocal`、`abs`、`clamp` |
| 选择与极值 | `where`、`maximum`、`minimum`、`clamp_min`、`clamp_max` |
| 比较 | `eq`、`ne`、`lt`、`le`、`gt`、`ge` |
| logical 与 bitwise | `logical_and`、`logical_or`、`logical_not`、`bitwise_and`、`bitwise_or`、`bitwise_not`、`__lshift__`、`__rshift__` |
| 类型与取整 | `to`、`floor`、`ceil`、`round`、`trunc`、`frac`、`copysign` |

pointwise 是可以融合的原子单位。Inductor 的融合启发式只对 pointwise 做自由组合，reduction、template 和 fallback 都会切断融合链。

## reduction：沿维聚合，生成 `ir.Reduction` 核

reduction 算子沿一个或若干个维做聚合，输出的形状比输入小。它包括规约（sum、mean、max）和扫描（cumsum、cumprod）两类。

注册的方式分两种。规约的写法是先 `fn = make_reduction("sum", override_return_dtype=...)`，再 `register_lowering(aten.sum)(fn)`，handler 输出 `ir.Reduction`。扫描的写法是在 `register_lowering(aten.cumsum)` 内部根据 dtype 和输入布局，决定走 Triton 的 scan 核还是 `fallback_handler`，见 lowering.py 第 6181 到 6254 行。

torch 2.7.1 中的典型算子如下表。

| 算子 | 注册位置（lowering.py） | 备注 |
|---|---|---|
| `sum` | `make_reduction("sum")`（6177 行） | 与 `prims.sum` 共享 |
| `prod` | `make_reduction("prod")`（6305 行） | override dtype |
| `mean` | `register_lowering(aten.mean)`（5788 行） | |
| `amax`、`amin` | `make_reduction("max")`、`make_reduction("min")`（6338 到 6339 行） | |
| `argmax`、`argmin` | `make_reduction("argmax"/"argmin", override_return_dtype=int64)`（6340 到 6344 行） | |
| `any` | `make_reduction("any")`（6312 行） | bool 规约 |
| `xor_sum` | `make_reduction("xor_sum")`（6337 行） | |
| `var_mean` | `register_lowering(aten.var_mean)`（5917 行） | |
| `cumsum`、`cumprod`、`logcumsumexp` | `register_lowering` 加 `fallback_handler`（6181 到 6254 行） | scan；非连续输入或特殊 dtype 走 fallback |

reduction 是融合的汇点（sink）：pointwise 算子可以把结果送给 reduction，也可以接在 reduction 后面，但两个 reduction 一般不融合。把它单独归为一类，是因为 Triton 的 reduction 核在分块上与 elementwise 核完全不同。

## template：矩阵乘和卷积，选模板加 autotune

GEMM 和卷积这类算子的算法空间很大，Inductor 不走通用的 pointwise 或 reduction 路径，而是枚举一组 Triton 模板（choice），用 `select_algorithm.autotune_select_algorithm` 实测之后挑选最优的配置。

这些算子的注册不在 `lowering.py` 的主体里，而在 `torch/_inductor/kernel/mm.py` 和 `kernel/bmm.py` 中：

- `@L.register_lowering(aten.mm)` 对应 `mm()` handler。它枚举 `mm_template`（一个 `TritonTemplate`），以及可选的 CUTLASS、CPP-gemm、CK-gemm 候选，然后调用 `autotune_select_algorithm("mm", choices, ...)`，返回 `ir.Choice`，最终选定一个 `ExternKernel` 或 Triton 模板。
- `@L.register_lowering(aten.bmm)`（bmm.py 第 132 行）的结构相同；`addmm` 和 `baddbmm` 复用 mm 的 `mm_plus_mm` 和 `baddbmm` 路径。
- `convolution` 走 `kernel/mm.py` 里的卷积模板分支，在 CPU 上常常退回 oneDNN 的 extern kernel。
- `scaled_mm` 在 `kernel/mm_scaled.py` 里，`flex_attention` 和 `flex_decoding` 在各自的模块里。

典型的算子有 `mm`、`bmm`、`addmm`、`baddbmm`、`scaled_mm`（fp8 和 int8 量化）、`convolution`、`flex_attention`、`flex_decoding`。

在 `lowering.py` 里，这些算子出现在 `add_needs_realized_inputs([... bmm, convolution, mm ...])` 中（第 227 到 232 行）。意思是它们的输入必须先 realize，物化成实际的 buffer，因为模板核需要确定的 stride 和 layout。

GEMM 的性能由 tile、流水线和分块逐层决定，pointwise 融合帮不上忙。把这一类从通用路径里拆出来，才能集中做 autotuning。

## fallback：Inductor 没有原生实现，退回 eager

一个算子走 fallback，意思是 Inductor 既没有为它写 Triton 核，也没有合适的模板。`make_fallback(op)` 把它包成 `FallbackKernel` IR 节点，运行时直接调用 eager 的 `aten` 实现：CPU 上是 ATen，NPU 上是 ACLNN。

注册的写法有三种：

```python
make_fallback(aten.sort)                  # 默认 warn=True，会在日志里告警
make_fallback(aten._addmm_activation, warn=False)   # 静默
make_fallback(aten.convolution_backward, constrain_to_fx_strides)  # 带布局约束
```

torch 2.7.1 中走 fallback 的算子共 92 个，112 行调用（含 overload 变体），按族归类如下表。

| 族 | 算子 |
|---|---|
| 排序与 top-k | `sort`、`sort.stable`、`topk`、`mode` |
| 直方图 | `histc`、`bucketize`、`bincount` |
| embedding | `embedding`、`embedding_bag`（多个 overload） |
| 距离 | `_cdist_forward`、`_cdist_backward` |
| 卷积的反向 | `convolution_backward`、`_slow_conv*d` 系列、`miopen_*` |
| 融合了激活的矩阵乘 | `_addmm_activation`（`warn=False`） |
| 线性代数 | `linalg_qr`、`linalg_lu`、`linalg_cholesky_ex`、`linalg_solve_triangular`、`linalg_householder_product`、`linalg_inv_ex`、`linalg_pinv`、`linalg_matrix_exp` 等（约 15 个） |
| 稀疏与其他 | `*_embedding_dense_backward`、`_embedding_bag.*`、部分 scatter 和 gather 的特化 |

这些算子走 fallback 有三个原因。一是算法复杂度超出 Triton 的表达能力，例如 QR 分解和 LU。二是数值或排序的语义难以分块，例如 `sort`、`topk`、`histc`。三是 eager 已经有高度优化的实现，重写的收益低，例如一部分 linalg 算子。

fallback 是融合的边界：一个 fallback 调用会把前后两段原本可以融合的 pointwise 切断成两个 kernel。生产环境中 `make_fallback(..., warn=True)` 会在 Inductor 的日志里打印 `Found a fallback path: aten.xxx`。看到这条日志通常意味着失去了优化机会，应当调查这个算子能否分解成 pointwise 或 reduction，分解的方法见[附录 B](附录B-复合算子到基础算子的分解.md)。

## NPU 后端（`_inductor_new`）的覆写

NPU 后端的策略是复用 GPU 的 `lowerings` 字典，约 99% 的算子行为相同，只在少数几处覆写。覆写集中在 `torch_npu/_inductor_new/__init__.py`，由 `register_backend()` 在环境变量 `TORCHINDUCTOR_NPU_BACKEND=new` 时调用。

### 覆写一览

| 覆写类型 | 函数 | 目标算子 | 原因 | 处理方式 |
|---|---|---|---|---|
| decomposition 替换 | `_register_npu_decompositions` | `gelu` | core 的 erf 分解 `0.5x(1+erf(x/√2))` 在 float32 下与 CANN 原生 gelu 的偏差约 4.7e-4，超过默认容差 | 改为注册 tanh 近似 `0.5x(1+tanh(0.7978(x+0.0447x³)))`，与 NPU 原生 gelu 的差异在 1 个 ULP 之内 |
| decomposition 新增 | 同上 | `erfc` | Triton-Ascend 没有原生的 erfc | 注册为 `1 - erf(x)` |
| 静默 fallback | `_register_npu_fallbacks` | `special_bessel_j0/j1/y0/y1` | Triton-Ascend 不支持 | `make_fallback(op, warn=False)`，走 ACLNN |
| 静默 fallback | 同上 | `isinf` | CANN 的 `IsFinite` TBE 核在输入为 ±inf 时崩溃 | 走 ACLNN |
| 静默 fallback | 同上 | `any`（bool 规约） | bishengir-compile 在 bool 经过 `persistent_reduction` 时生成非法的 CCU 指令（vector core 异常 507035） | 走 ACLNN |
| 静默 fallback | 同上 | `cumprod` | `split_scan` 生成跨位宽的指针 bitcast（从 `*u8` 到 `*u64`），被 `BitcastCanonicalizer` 拒绝 | 走 ACLNN |
| 静默 fallback | 同上 | `matmul_backward` | NPU 的 PrivateUse1 dispatch 让 `aten.matmul` 优先于 CIA 分解（matmul 到 mm），autograd 走 `MatmulBackward0`；core 里没有 `matmul_backward` 的分解 | 走 ACLNN。前向的 `matmul` 本身仍然可以被 CIA 分解成 mm，走 template |
| 静默 fallback | 同上 | `npu::l1_loss_backward` | `CustomFunctions.cpp` 把 autograd 接到 `npu::l1_loss_backward` 上，没有分解；前向的 `l1_loss` 属于 CIA，make_fx 时已经分解成 `sub`、`abs`、`mean`，可以正常编译 | 走 ACLNN，只影响反向 |
| lowering 补丁 | `_patch_sort_lowering` | `sort`、`sort.stable` | NPU 的 `aten.sort` 对非连续的输入也返回连续的输出，但 core 的 `meta_sort` 用 `empty_like(self)`，保留了输入的 stride，导致 `assert_size_stride` 失败 | 包装原来的 lowering：非连续的输入先 `clone`，再 realize 并 freeze_layout，然后调用原 handler |

表中 `matmul_backward` 和 `npu::l1_loss_backward` 两行提到的 CIA，指在 make_fx 追踪时生效的那组分解：前向的 `l1_loss` 在 make_fx 时就已经分解成 `sub`、`abs`、`mean`。

### 三类覆写的入口

`register_backend()` 依次调用三个函数：

```python
# torch_npu/_inductor_new/__init__.py:register_backend()
_register_npu_decompositions()   # gelu → tanh, erfc → 1-erf
_register_npu_fallbacks()         # 7 个静默 fallback（warn=False）
_patch_sort_lowering()            # sort 非连续输入预 clone
```

`_register_npu_decompositions()` 把 `gelu` 改成 tanh 近似，把 `erfc` 注册成 `1 - erf`。`_register_npu_fallbacks()` 注册 7 个静默 fallback，都带 `warn=False`。`_patch_sort_lowering()` 让 `sort` 在输入非连续时先 clone。

### NPU 与 GPU 共享 `lowerings`

- NPU 与 GPU 共享同一份 `lowerings`：pointwise、reduction、template 三类路径完全复用，不重写。
- 上面注册的静默 fallback 不是 GPU 的 `lowerings` 里已有的 fallback，而是 NPU 额外增加的。原因是这些算子在 GPU 上能被 Triton 或 CUTLASS 处理，在 Triton-Ascend 和 CANN 上不行。
- `warn=False` 是有意设置的。这些都是已知的、短期内无法修复的底层限制，告警只会让日志变得杂乱。新增这类 fallback 时，应当在代码注释里写清复现它的测试用例名，例如 `test_any_npu`、`test_split_cumprod_npu`、`test_dropout3_npu`、`test_inductor_sequence_nr`，便于将来重新评估是否还需要它。

## 复核方法

表中的数字在下列版本上验证过：torch 2.7.1、torch-npu 2.7.1.post4、Triton 3.2.0、aarch64 Ascend NPU。fallback 的归类会随版本变化，可以用下面的命令复核当前的数字：

```bash
f=<venv>/lib/python3.11/site-packages/torch/_inductor/lowering.py

# fallback：调用行数 / 不同算子数
grep -c "make_fallback(" "$f"
grep -oE "make_fallback\([a-z_.]+" "$f" | sort -u | wc -l

# pointwise / reduction 注册数
grep -c "register_pointwise" "$f"
grep -c "make_reduction(" "$f"

# 列出所有 fallback 算子（含行号，便于审计）
grep -nE "make_fallback\(" "$f"

# 确认 mm/bmm 走 template（不在 lowering.py 主体）
grep -rnE "register_lowering\(aten\.(mm|bmm|addmm)\)" \
    <venv>/lib/python3.11/site-packages/torch/_inductor/kernel/
```

前两条命令统计 fallback 的调用行数和不同算子的个数，中间两条统计 pointwise 和 reduction 的注册数。`grep -n` 列出所有 fallback 算子及行号，便于审计。最后一条命令确认 `mm`、`bmm`、`addmm` 的注册在 `kernel/` 目录下，不在 `lowering.py` 的主体里。

复核 NPU 覆写：

```bash
f=<pytorch>/torch_npu/_inductor_new/__init__.py
grep -nE "make_fallback|register_decomposition|_register_npu_|_patch_sort" "$f"
```

