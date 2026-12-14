# Triton 逐位复刻 CANN 的 RMSNorm：一致性、接入 Inductor 的方式和性能

> 环境：a5-25 容器 `inductor_cann930b1_z00896543_20261128_1110`（镜像 `quay.io/ascend/cann:9.3.0-beta.1-950-ubuntu22.04-py3.12-devel`），一张 Ascend950DT（`torch.npu.get_device_name` 返回 `Ascend950DT_9582`，64 个向量核，L2 128 MB，UB 216 KB），torch 2.13.0+cpu，torch_npu 2.13.0.post1+gitd48bd73，triton 3.6.0。文中 torch_npu 的行号取自分支 `hanya/fix/torch-npu-2.13.0-post1`，triton-ascend 取自 `5aff558a0`，vllm-ascend 取自 `6077362b4`。CANN 源码取自 GitCode 仓库 `cann/ops-nn` 的 `9.3.0-beta.1` 分支，下文路径省略了前缀 `norm/`。
>
> 状态（2026-12-08）：第 2 至 6 章是探测结果。探测脚本在 torch_npu 之外，它对分解表和 lowering 的改动只存在于脚本自己的进程里，没有修改产品代码。第 7 章的改动是 torch_npu TE 后端里的试验改动，代码在 fork 的分支 `hanya/feature/rmsnorm-cann-replica-1208`（提交 `596b2fb2c2`）；容器里的试验改动已回退，当前开发分支 `hanya/fix/torch-npu-2.13.0-post1` 的工作区也不包含这些改动。5.7 节是普通算子重写分解的探测。端到端只验证了两个模型在单卡、推理下的精度，没有测端到端的时延和吞吐、多卡、训练的反向路径。性能数字只有 6.3 节是两轮重复测量，7.5 节的启动时间各是一次，其余都是单轮。
>
> 相关记录：[20261203_RMSNorm精度问题全景总结](20261203_RMSNorm精度问题全景总结.md) 划分了 RMSNorm 的几类调用位置，对纯 Qwen3 的 Q/K norm 建议用数值对齐的 kernel。本文是这条建议的探测结果。

## 1. 结论

**Triton 能逐位复刻 CANN 的 RMSNorm，复刻 kernel 已在两个 vLLM 模型上通过端到端精度验证。但用普通算子重写分解做不到逐位一致，因此不能依靠分解同时获得 Inductor 的自动融合和与 eager 完全相同的数值。**

文中“复刻”指按 CANN 的算法另写一个 Triton kernel，让它的结果与 CANN 逐位相同；“自动融合”指 Inductor 把相邻的小算子合成一个 kernel。

### 1.1 三种做法怎么选

| 做法 | 与 eager 逐位一致 | 能否参与 Inductor 自动融合 | 适用判断 |
|---|---|---|---|
| 现有分解，由 Inductor 生成 kernel | 否。Inductor 生成的归约和 rstd 与 CANN 不同（2.2 节），真实输入的 `rstd` 和输出都有差异 | 能 | 不能接受这些差异时不能使用 |
| 复刻 kernel，经 lowering 启动（5.4 节、第 7 章） | 是，已完成微基准和两个模型的端到端验证 | 不能和相邻逐元素算子合并；Q/K norm 仍直接读 qkv 切片 | 需要数值对齐的 Triton kernel，或以后要把 RMSNorm 和其他计算写进同一个 kernel 时考虑 |
| 不分解，直接调用 aclnn（fallback） | 是。本次端到端中由 aclnn 覆盖的形状都与 eager 相同 | 同样不能 | 只追求精度一致时最简单，代码最少 |

**只要求与 eager 一致时，优先 fallback。复刻 kernel 是否值得保留，要看端到端时延，以及后续是否需要在 Triton 里把 RMSNorm 和其他计算合并；目前没有端到端性能收益的证据。**

### 1.2 精度证据

- 复刻 kernel 在 bf16、fp16 各 21 种列数和 fp32 19 种列数上，几百万行的 `rstd` 和输出与原生 `npu_rms_norm` 没有一个元素不同；两组真实输入 `[327, 5120]`、`[1, 5120]` 也全部相同。现有分解在这两组真实输入上分别有 135/327 行和 1/1 行的 `rstd` 不同。
- vLLM 单卡，8 组固定输入各 1024 个 token，eager 对 Inductor：未改动时 Qwen3-0.6B-W8A8 和 Qwen3-14B-BF16 都是 0/8 组 token 相同；装上复刻 lowering 后都是 8/8 相同，Top-20 logprob 差值全是 0。两条路径各自两轮重跑都稳定。
- 普通算子重写分解这条路走不通（5.7 节）：按 CANN 求和分组写出的公式，与现有分解公式在不编译时就逐位相同；照 CANN 写牛顿迭代、但把乘加拆成普通乘和加，也没有得到相同结果。不是计算图把分组优化掉了，而是分解层控制不了后端的归约和融合乘加指令。

### 1.3 融合到底影响什么

- **Q/K norm**：未改动时 Inductor 确实把“读 qkv 切片”和 norm 合成了一个 kernel。复刻 kernel 和 aclnn 也都直接接收这个跨步视图，没有新增切片、拷贝或额外启动；aclnn 内部是否连续化没有查证。
- **最后一层 norm**：原本就没有和其他计算融合，改成 aclnn 没有拆开别的算子。
- **每层输入 norm、注意力后的 norm**：用的是原生融合算子 `npu_add_rms_norm_bias`，不是 Inductor 自动融合，本次改动不影响它。
- **真正会损失的情况**：如果原来是 `norm + add` 这类合并，复刻 kernel 和 aclnn 都会把它拆开。归档的 Qwen3.5 生成代码有这种合并；本次实测的两个 Qwen3 模型没有，Qwen3.5 没有重新测量（7.3 节）。

### 1.4 性能证据和没有覆盖的部分

- Q/K norm 两个 norm 合计、经 `torch.compile`：16384 个 token 时复刻 267.6 µs、现有分解 438.4 µs，复刻快 1.64 倍；1 到 2048 个 token 时复刻 77～85 µs、现有分解 48～58 µs，复刻多 26～32 µs，多出的部分在主机侧（两轮，6.3 节）。
- 大 batch 下复刻仍慢于 eager 的 aclnn：16384 个 token、单个 norm，16 头时复刻 113 µs、aclnn 89 µs，8 头时 73 µs、48 µs（单轮，6.4 节）。因此“比现有分解快”不等于“比 fallback 快”。
- Inductor 编译一段图的时间从 112 s、170 s 降到 20 s、21 s（各一次），原因是少合成了 5 种 RMSNorm kernel；这不是端到端推理性能。
- 宽行形状没有够快的复刻 kernel：5120 列 × 65536 行时通用 kernel 15 ms，原生 0.4 ms。头数不是 2 的幂的 Q/K norm 也走 aclnn。
- 没有测端到端时延和吞吐、多卡、训练反向；列数超过 16384、fp32 超过 8192 列的循环写法也没有覆盖。TE 编译子进程的补法在试验分支上，用户自定义 kernel 的启动开销还没有量清。

## 2. 现状和目标

### 2.1 现有分解展开成什么

Inductor 编译模型时，AOTAutograd 先把模型追踪成一张算子图。追踪中每遇到一个算子，它都查一张表：表里有这个算子，就用表里的 Python 函数代替它，函数体里是普通的 aten 算子。这张表是 `torch/_inductor/decomposition.py` 里的 `decompositions`，下文叫分解表。

torch_npu 的 TE 后端（`torch_npu/_inductor/triton_experimental/`）加载时执行 `_register_triton_experimental_decompositions()`，它在 `torch_npu/_inductor/decomposition.py` 1361 行调用 `_override_rms_norm_decomp()`。这个函数在 978 至 1005 行把 `npu_rms_norm` 的分解写进分解表：

```python
def npu_rms_norm(x, weight, epsilon=1e-6):
    dtype = x.dtype
    x = x.float()
    rsqrt = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + epsilon)
    output = (x * rsqrt * weight).to(dtype)
    return output, rsqrt
```

所以 Inductor 拿到的图里没有 `npu_rms_norm`，只有类型转换、乘方、求平均、加法和 `rsqrt`，这些算子再和相邻的算子合成 Triton kernel。

### 2.2 生成的 kernel 和 CANN 差在哪

**怎么做。** 把 `torch.ops.npu.npu_rms_norm.default(x, weight, 1e-6)` 单独用 `torch.compile` 编译，后端指定为 `triton_experimental`，输入是 `[1, 5120]`，导出 Inductor 生成的代码。kernel 名是 `triton_unk_fused_npu_rms_norm_0`，核心部分如下（省略了与数值无关的掩码和下标计算）：

```python
_tmp4 = tl.full([R0_BLOCK, 1], 0, tl.float32)
for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
    tmp0 = tl.load(in_ptr0 + r0_0, ...).to(tl.float32)
    tmp2 = tmp0 * tmp0
    _tmp4 = _tmp4 + tl.broadcast_to(tmp2, [R0_BLOCK, 1])
tmp4 = tl.sum(_tmp4, 0)[None, :]
tmp7 = (tmp4 / 5120.0)
tmp9 = tmp7 + 1e-06
tmp10 = tl.rsqrt(tmp9)
...
tmp13 = tmp11 * tmp10
tmp16 = tmp13 * tmp15
```

它和 CANN 的差别有三处，第 3 章逐条给出 CANN 的做法：

| 这一步 | Inductor 生成的 kernel | CANN |
|---|---|---|
| 平方和 | 从 0 开始逐段累加，最后做一次 `tl.sum`，相加的顺序由 Triton 编译器决定 | 按 64 列分块，每块单独相加，再把块的和相加；列数不是 2 的幂时先折叠尾部 |
| 求平均 | 除以列数 | 乘以 `1.0f / 列数` |
| rstd | `tl.rsqrt` | 除法、开方，再加两步牛顿迭代 |

在这组输入上，现有分解和原生算子相比，`rstd` 有 1/1 行不同，输出有 1/5120 个元素不同。

### 2.3 目标

复刻要同时满足三条：

1. `rstd` 和输出与原生 `npu_rms_norm` 逐位相同。
2. Inductor 生成的代码直接读跨步的视图。Qwen3 的 q、k 是 qkv 投影输出的两个切片，形状 `[token 数, 头数, 128]`，步长是 `(4096, 128, 1)`。
3. 性能不比现有分解差。

## 3. CANN 在 A5 上的算法

### 3.1 选中哪个 kernel

CANN 在主机上根据输入的形状决定用哪个 kernel、传什么参数，这一步叫 tiling。`rms_norm/op_host/rms_norm_tiling.cpp` 357 至 360 行：芯片是 RegBase 架构时调用 `TilingArch354RmsNorm`。本文没有打开 tiling 的日志；A5 走这个分支的依据是，按这条分支的算法写的 kernel 与原生算子逐位相同（4.4 节）。

`rms_norm/op_host/rms_norm_tiling_arch35.cpp` 里的几个量，复刻时要照着算：

| 量 | 代码位置 | 怎么算 |
|---|---|---|
| 对齐后的列数 | 44 至 45 行 | 把列数按 32 字节对齐后再换算成元素数。bf16 是 16 的倍数，fp32 是 8 的倍数 |
| 折叠点 | 47 至 48 行、60 行 | 小于对齐后列数的最大的 2 的幂 |
| `avg_factor` | 59 行 | `1.0f / 列数`，fp32 的除法 |
| 用哪个 kernel | 57 至 58 行、63 行 | 对齐后的列数不超过 16384 时用 tiling key 5000，否则用 2001 |

`rms_norm/op_kernel/rms_norm_apt.cpp` 34 至 43 行：key 5000 对应 `KernelRmsNormRegBasePerf`，2001 对应 `KernelRmsNormRegBaseSplitD`。本文只复刻前一个。

上限 16384 来自 57 行：`vectorLength × vectorLength × 2 × 2`。`vectorLength` 是一个向量寄存器能装的 fp32 个数（`norm_common/op_kernel/reduce_common_regbase.h` 31 至 37 行、69 至 70 行）。对 A5 它是 64：按每 64 个元素一块来写，结果与原生逐位相同（4.4 节）。`VECTOR_REG_WIDTH` 的定义本文没有查。

### 3.2 平方和怎么加

`ReduceSum` 是 A5 的一条向量指令（汇编名 `vcadd`），把一个向量寄存器里有效的元素相加，得到一个数。CANN 的求和写在 `rms_norm/op_kernel/arch35/rms_norm_regbase_perf.h` 123 至 126 行调用的 `CalculateSquareReduceSum` 里，位于 `norm_common/op_kernel/reduce_common_regbase_part2.h` 166 至 182 行。它按对齐后的列数选四种写法之一：

| 对齐后的列数 | 代码位置 | 做法 |
|---|---|---|
| 不超过 64 | 42 至 58 行 | 整行是一块，做一次 `ReduceSum` |
| 65 至 128 | 61 至 87 行 | 前 64 列的平方加上后 64 列的平方（82 行），做一次 `ReduceSum`（83 行） |
| 129 至 8192 | 90 至 162 行，`LAST_LOOP_NUMS == 1` | 块数为 `折叠点 / 64`。设尾部长度为列数减折叠点（96 行）。前 `ceil(尾部长度 / 64)` 块计算 `x[64j+i]² + x[折叠点+64j+i]²`（121 行），其余的块只算 `x[64j+i]²`（129 行）。每块做一次 `ReduceSum`，块的和再做一次 `ReduceSum`（139 行，只有前 `块数` 个元素有效） |
| 8193 至 16384 | 同一段代码，`LAST_LOOP_NUMS == 2` | 块的和先两两相加，第 i 块加第 i+64 块（155 行），再做一次 `ReduceSum`（156 行） |

第三行的折叠点，对 Qwen3-14B 的 5120 列是 4096，对 Qwen3-0.6B 的 1024 列是 512。

### 3.3 rstd 怎么算

`rms_norm_regbase_perf.h` 127 至 128 行调用 `ComputeRstdNewtonRaphson<false, true>`，它在 `norm_common/op_kernel/reduce_common_regbase_part1.h` 287 至 308 行：先用 `Muls` 把平方和乘上 `avg_factor`（302 行），再进入 `ComputeRstdNewtonRaphsonReg`（165 至 216 行）。把这个函数里的向量运算写成算式：

| 步骤 | 代码位置 | 运算 |
|---|---|---|
| 加 epsilon | 195 行 | `var = var + eps` |
| 初值 | 199 至 200 行 | `r = 1 / var`，`y = sqrt(r)` |
| 第一步牛顿迭代 | 201 至 204 行 | `rstd = y × (1.5 − 0.5 × var × y²)` |
| 第二步牛顿迭代 | 205 至 211 行 | `rstd = rstd × (1 + 0.5 × (1 − var × rstd²))` |
| 特殊值 | 212 至 215 行 | `var` 等于 FLT_MAX 时 rstd 取 0，等于 0 时取 FLT_MAX |

`Mula(dst, a, b)` 的意思是 `dst = dst + a × b`，乘和加合在一起只舍入一次。205 至 209 行先把 1 − var × rstd² 拆成 `(1 − var × r) + var × (r − rstd²)` 来算，其中 r 是 199 行的除法结果，这样除法的误差也被扣掉了。

### 3.4 输出怎么算

`rms_norm_regbase_perf.h` 159 至 199 行的 `ComputeY`：先算 `x × rstd`（186 行），再乘 gamma（193 行），都在 fp32 里进行，最后由 `StoreRegForDtype`（`reduce_common_regbase_part2.h` 30 至 39 行）舍入到输入的类型，舍入方式是 `CAST_RINT`，即舍入到最近的偶数。

## 4. 复刻 kernel 和它的一致性

### 4.1 kernel 的代码

通用的 kernel 按 3.2 节的层次来写：把输入看成 `[行数, 列数]`，一个 program 处理其中的若干行；每一列块单独求和，块的和拼成一个向量后再求和一次。下面是节选，省略了 `tl.constexpr` 标注和探测用的参数。

rstd 的部分和 3.3 节逐行对应。`tl.math.fma(a, b, c)` 计算 a × b + c，只舍入一次，对应 CANN 的 `Mula`：

```python
@triton.jit
def _cann_rstd(var, avg_factor, eps):
    var = var * avg_factor
    var = var + eps
    r = 1.0 / var
    y = tl.sqrt_rn(r)
    t = (var * -0.5) * y
    t1 = tl.math.fma(t, y, 1.5)
    rstd = y * t1
    s = tl.math.fma(-var, r, 1.0)
    r = tl.math.fma(-rstd, rstd, r)
    s = tl.math.fma(var, r, s)
    s = s * rstd
    rstd = tl.math.fma(s, 0.5, rstd)
    max_f32 = tl.full((), 3.40282366920938e38, tl.float32)
    zero = tl.full((), 0.0, tl.float32)
    rstd = tl.where(var == max_f32, zero, rstd)
    rstd = tl.where(var == zero, max_f32, rstd)
    return rstd
```

一块的求和。`j` 是块的编号，`lane` 是块内的下标（0 到 63）。有折叠的尾部时，尾部对应位置的平方在这里加上去；编号超过尾部的块读不到数据，相当于加 0：

```python
@triton.jit
def _chunk_sum(x_row, row_mask, lane, j, sx2, N, FOLD_LOOPS):
    col = j * 64 + lane
    main = tl.load(x_row + col * sx2, mask=row_mask, other=0.0).to(tl.float32)
    sq = main * main
    if FOLD_LOOPS * 64 < N:
        tail_col = FOLD_LOOPS * 64 + col
        tail = tl.load(x_row + tail_col * sx2, mask=row_mask & (tail_col < N), other=0.0).to(tl.float32)
        sq = sq + tail * tail
    return tl.sum(sq, axis=1)
```

主体。`FOLD_LOOPS` 是折叠点除以 64，`N_PARTIALS` 是 `min(FOLD_LOOPS, 64)`。`j % N_PARTIALS` 让编号 64 以后的块加到前 64 个块的和上，对应 3.2 节表格的最后一行：

```python
@triton.jit
def _rms_norm_cann_kernel(x_ptr, gamma_ptr, y_ptr, rstd_ptr, total_rows,
                          sx0, sx1, sx2, sy0, sy1, sy2, avg_factor, eps,
                          HEADS, ROWS, N, FOLD_LOOPS, N_PARTIALS, OUT_BLOCK):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_mask = row < total_rows
    x_row = (x_ptr + (row // HEADS) * sx0 + (row % HEADS) * sx1)[:, None]
    y_row = (y_ptr + (row // HEADS) * sy0 + (row % HEADS) * sy1)[:, None]
    lane = tl.arange(0, 64)[None, :]
    slot = tl.arange(0, N_PARTIALS)[None, :]
    partials = tl.zeros([ROWS, N_PARTIALS], tl.float32)
    for j in range(FOLD_LOOPS):
        chunk_sum = _chunk_sum(x_row, row_mask[:, None], lane, j, sx2, N, FOLD_LOOPS)
        partials = partials + tl.where(slot == j % N_PARTIALS, chunk_sum[:, None], 0.0)
    sum_sq = tl.sum(partials, axis=1)
    rstd = _cann_rstd(sum_sq, avg_factor, eps)
    tl.store(rstd_ptr + row, rstd, mask=row_mask)

    col = tl.arange(0, OUT_BLOCK)[None, :]
    x = tl.load(x_row + col * sx2, mask=row_mask[:, None] & (col < N), other=0.0).to(tl.float32)
    gamma = tl.load(gamma_ptr + col, mask=col < N, other=0.0).to(tl.float32)
    y = (x * rstd[:, None]) * gamma
    tl.store(y_row + col * sy2, y.to(y_ptr.dtype.element_ty), mask=row_mask[:, None] & (col < N))
```

`HEADS` 是头数，也就是倒数第二维的长度。输入是三维 `[token 数, 头数, 128]` 时，第 r 行是原来张量的 `(r // 头数, r % 头数, :)`，所以行地址由 `sx0`、`sx1` 两个步长算出来。列数不超过 64 时第一块要带掩码，代码里另有分支，这里省略。

对齐后的列数、折叠点、`avg_factor` 都在主机上按 3.1 节的表算。`avg_factor` 用 `numpy.float32(1.0) / numpy.float32(列数)`，epsilon 先转成 fp32，保证送进 kernel 的常量和 CANN 的 fp32 值相同。

Triton 的 `tl.sum` 为什么能对应 CANN 的 `ReduceSum`：实测的依据是 4.4 节，按每 64 个元素一块来写 `tl.sum`，结果和原生算子逐位相同。代码上的依据是 triton-ascend 的归约库，`AscendNPU-IR/bishengir/lib/Template/lib/RegBase/Vector/include/Vector/Reduction/ReductionUtils.h` 740 至 748 行、803 至 810 行的说明写着 fp32 的 `reduce_sum` 用 `vcadd` 指令来完成，174 至 186 行是发指令前的准备，884 至 885 行、931 至 932 行是 fp32 `reduce_sum` 的声明。长度超过 64 时 triton-ascend 先把数据对折再发 `vcadd`，对折的顺序和 CANN 不同；它对不超过 64 的长度怎样分步，本文没有读。

### 4.2 每一块的求和要单独写

**为什么做。** 最直接的写法是把一行所有块的平方放进一个 `[块数, 64]` 的二维张量，沿第二维求和得到块的和，再沿第一维求和。这样写只有两行，但要确认 Triton 编译器是否保持了“先各块相加、再合计”的顺序。

**怎么做。** 同一组 bf16 随机输入，每种列数 4,194,304 个元素，行数随列数变化（512 列 8192 行，5120 列 4096 行）。两种写法都用 4.1 节的 rstd 计算，只比平方和的写法。和原生 `npu_rms_norm` 比较每一位。

| 列数 | 行数 | 二维写法：`rstd` 不同的行数 | 二维写法：输出不同的元素 | 逐块写法：`rstd` 不同的行数 | 逐块写法：输出不同的元素 |
|---|---|---|---|---|---|
| 16 至 256（7 种） | — | 0 | 0 | 0 | 0 |
| 512 | 8192 | 834 | 8 | 0 | 0 |
| 1000 | 4194 | 850 | 7 | 0 | 0 |
| 1024 | 4096 | 870 | 9 | 0 | 0 |
| 1536 | 4096 | 1299 | 32 | 0 | 0 |
| 2048 | 4096 | 1201 | 40 | 0 | 0 |
| 2080 | 4096 | 1582 | 52 | 0 | 0 |
| 3072 | 4096 | 1631 | 97 | 0 | 0 |
| 4096 | 4096 | 1664 | 105 | 0 | 0 |
| 5120 | 4096 | 2148 | 208 | 0 | 0 |
| 6000 | 4096 | 2165 | 275 | 0 | 0 |
| 7168 | 4096 | 2169 | 331 | 0 | 0 |
| 8192 | 4096 | 2079 | 289 | 0 | 0 |
| 12288 | 4096 | 2661 | 619 | 0 | 0 |
| 16384 | 4096 | 2490 | 793 | 0 | 0 |

逐块写法的数字来自 `align_smoke.log`。二维写法的数字来自当次运行的输出，日志没有留存，见第 10 节。

**结果说明什么。** 块数不超过 2 时两种写法结果相同；块数到 4 以后，二维写法有 10% 到 60% 的行与 CANN 不同，`rstd` 最多差 6 个 ULP（ULP 是相邻两个浮点数之间的距离）。逐块写法在所有列数上都相同。所以每一块必须是单独的一次 `tl.sum`，块的和之间不能让编译器有机会重新安排相加的顺序。

### 4.3 分块用循环，不用展开

**为什么做。** 4.1 节的 `for j in range(FOLD_LOOPS)` 可以换成 `tl.static_range`，让编译器把每一块展开。展开的版本编译时间和列数有关，要量一下差多少。

**怎么做。** bf16 和 fp32，每种列数给 512 行输入，从 Triton 的缓存为空开始，记录第一次调用的时间（包括编译）。每个编译最多等 60 秒。`compile_final.log`。

| 列数 | 块数 | 展开，bf16 | 展开，fp32 | 循环，bf16 | 循环，fp32 |
|---|---|---|---|---|---|
| 128 | 1 | 7.26 s（含 Triton 初始化） | 1.25 s | 0.56 s | 0.54 s |
| 1024 | 8 | 1.37 s | 1.29 s | 0.75 s | 0.74 s |
| 2048 | 16 | 2.52 s | 2.38 s | 0.74 s | 0.73 s |
| 4096 | 32 | 6.12 s | 5.73 s | 0.67 s | 0.53 s |
| 5120 | 64 | 17.71 s | 17.66 s | 0.54 s | 0.52 s |
| 8192 | 64 | 19.52 s | 16.33 s | 0.55 s | 0.52 s |
| 12288 | 128 | 超过 60 s | 超过 60 s | 0.54 s | 编译失败 |
| 16384 | 128 | 超过 60 s | 超过 60 s | 0.55 s | 没有测 |

另一组数据方向一致：每种形状的第一次调用时间，展开写法在 bf16 上是 0.51 到 66.45 秒（`align_final_bf16_fp16.log`），循环写法是 0.51 到 7.15 秒，其中 7.15 秒是进程里的第一次编译（`align_dynamic_loop_bf16.log`）。

**结果说明什么。** 展开的编译时间随块数增长得很快，循环的编译时间和列数无关，都在 1 秒以内。fp32、12288 列和 16384 列的展开版本在 60 秒内都没有编完；一次没有设时限的运行里，`bishengir-compile` 进程运行了 24 分钟以上仍没有结束（`align.log` 停在 fp32 8192 列的结果之后）。fp32、12288 列的循环版本是另一回事：`bishengir-compile` 以非零退出码结束了编译（`compile_final.log` 第 53 行的 `CalledProcessError`），原因没有查。

### 4.4 与原生算子的逐位对比

**怎么做。** 输入是随机数：先按行乘上一个对数正态分布的尺度（标准差 2），让各行的数量级拉开，再转成目标类型。`rstd` 和输出都按整数位比较。通用 kernel 的两种写法分别跑了一遍：

| 输入类型 | 列数 | 形状数 | 行数合计 | `rstd` 元素数 | 输出元素数 | 不同的元素 | 分块写法 | 日志 |
|---|---|---|---|---|---|---|---|---|
| bf16 | 16 至 16384，21 种 | 21 | 2,246,237 | 2,246,237 | 477,556,408 | 0 | 展开 | `align_final_bf16_fp16.log` |
| fp16 | 同上 | 21 | 2,246,237 | 2,246,237 | 477,556,408 | 0 | 展开 | 同上 |
| bf16 | 同上 | 21 | 2,246,237 | 2,246,237 | 477,556,408 | 0 | 循环 | `align_dynamic_loop_bf16.log` |
| fp32 | 16 至 8192，19 种 | 19 | 2,238,045 | 2,238,045 | 360,115,896 | 0 | 展开 | `align_final_fp32.log` |

21 种列数是 16、48、64、96、128、192、256、512、1000、1024、1536、2048、2080、3072、4096、5120、6000、7168、8192、12288、16384，包含了不是 2 的幂、不是 64 倍数的列数，用来覆盖 3.2 节的四个分支和尾部不满一块的情况。每种形状的元素数是 16,777,216，所以行数随列数变化。汇总数字来自 `_extract_report_numbers.txt`。

另一次规模更大的运行（每种形状 67,108,864 个元素，展开写法，每个 program 处理一行）方向相同：bf16 和 fp16 各 21 种形状、8,938,056 行、1,409,269,232 个输出元素，fp32 19 种形状、8,928,499 行、1,275,055,600 个输出元素，不同的元素都是 0（`align.log`）。

N=128 单独加大了规模，因为 Qwen3 的 Q/K norm 用的是这个列数。每个 program 的行数取 1、8、32、128 四种，输入分布取普通和带离群值（1% 的元素乘 50）两种，一共 8 组：

| 输入类型 | 行数合计 | `rstd` 不同的元素 | 输出不同的元素 | 日志 |
|---|---|---|---|---|
| bf16 | 16,777,216 | 0 | 0 | `align_final_bf16_fp16.log`、`align_dynamic_loop_bf16.log` |
| fp16 | 16,777,216 | 0 | 0 | `align_final_bf16_fp16.log` |
| fp32 | 16,777,216 | 0 | 0 | `align_final_fp32.log` |

其他几种输入也相同：fp32 的 gamma 配 bf16 的输入（262,144 行）；epsilon 取 1e-5；只有 3 行的输入（1000、2080、6000、7168 列）；步长为 `(4096, 128, 1)` 的跨步视图（37 和 4096 个 token，8 和 16 个头）。原生算子在跨步视图上和在它的连续副本上结果也相同。

**结果说明什么。** 在测过的形状、类型和数据分布上，复刻 kernel 的每一位都和原生算子相同。现有分解在真实输入上的差异见 5.5 节。

### 4.5 rstd 的两个初值

**为什么做。** 3.3 节的第 199、200 行是除法和开方，Triton 对这两步有几种写法。要确认写法不同是否会影响最终的 `rstd`。

**怎么做。** N=128，bf16，4,194,304 行。除法写成 `1.0 / var` 或 `tl.div_rn(1.0, var)`，开方写成 `tl.sqrt_rn(r)` 或 `tl.sqrt(r)`，四种组合都比一遍。再把两个初值各自乘上 `1 + 2⁻²³` 或 `1 − 2⁻²³`（移动 1 个 ULP），单独移动一个或同时移动两个，共 6 种，另加 1 组不改动的对照。日志 `seed_final.log`。

| 写法 | 行数 | `rstd` 不同的元素 | 输出不同的元素 |
|---|---|---|---|
| `1.0 / var` 和 `tl.sqrt_rn` | 4,194,304 | 0 | 0 |
| `tl.div_rn` 和 `tl.sqrt_rn` | 4,194,304 | 0 | 0 |
| `1.0 / var` 和 `tl.sqrt` | 4,194,304 | 0 | 0 |
| `tl.div_rn` 和 `tl.sqrt` | 4,194,304 | 0 | 0 |
| 两个初值移动 1 个 ULP，6 种 | 每种 4,194,304 | 0 | 0 |

Triton 的这几种写法之间以及和 eager 算子之间并不相同（`seed.log`、`seed_final.log`，两次的数字一致）：在 4,194,304 个取值上，`1.0 / v` 和 `tl.div_rn(1.0, v)` 结果相同，它们和 eager 的 `torch.ones_like(v) / v` 有 373,880 个（8.9%）差 1 个 ULP；`tl.sqrt` 和 `tl.sqrt_rn` 结果相同，和 eager 的 `torch.sqrt` 有 756,716 个（18.0%）相差最多 2 个 ULP。后一个比较的开方输入用的是 eager 的除法结果，所以同时包含了除法的差别。

**结果说明什么。** 初值的最后一位不影响最终的 `rstd`。这和 3.3 节的算式一致：第一步迭代让误差变成平方量级，第二步再平方一次。所以不需要让 Triton 的除法、开方与 CANN 的指令逐位相同。这个结论的范围是 419 万行；从算式推，只有当精确结果离 fp32 的舍入边界极近时才会不同，这种情况在 419 万行里没有出现。

## 5. 接入 Inductor 的三种方式

### 5.1 分解表和 lowering

2.1 节说了分解表：AOTAutograd 追踪时用它把算子换成普通的 aten 算子，发生在图交给 Inductor 之前。

lowering 是 Inductor 自己的对应物。Inductor 拿到图以后，逐个节点把它变成自己的中间表示（`torch/_inductor/ir.py` 里的类），每个算子由登记在 `torch/_inductor/lowering.py` 的 `lowerings` 里的一个函数负责。TE 后端的 `torch_npu/_inductor/triton_experimental/lowering.py` 里已经用这个接口给一批 npu 算子注册了 lowering。

用户用 `@triton.jit` 写的 kernel 可以包成自定义算子：`torch.library.triton_op`（`torch/_library/triton.py` 297 行）配合 `wrap_triton`（531 行）。`torch.compile` 能看见包在里面的 kernel，Inductor 用 `ir.UserDefinedTritonKernel`（`torch/_inductor/ir.py` 7966 行）表示它，对应的 lowering 在 `torch/_inductor/lowering.py` 8575 至 8593 行。TE 后端加载时会执行 `_register_npu_inductor_fallbacks`（`triton_experimental/lowering.py` 87 行起），把上游 `lowerings` 里的大多数算子改成回退到 aclnn 调用。它只遍历上游表里已有的算子（122 行），用户 kernel 的这个 lowering 被保留下来。

### 5.2 方式一：分解函数调用 triton_op 自定义算子

**怎么做。** 把 kernel 包成 `triton_op`，函数体是分配输出、调用 `wrap_triton(kernel)[grid](...)`。把分解表里 `npu_rms_norm` 的条目换成一个函数，它只做一件事：调用这个自定义算子。

**结果。** 数值全部正确：两组真实输入、Q/K norm 的写法（token 数 1、5、37、1024）都与原生相同（`inductor_triton_op.log`）。但 Inductor 生成的代码里没有这个 kernel，只有对自定义算子的调用：

```python
buf0 = torch.ops.rmsnormprobe.rms_norm_cann.default(reinterpret_tensor(arg1_1, (s30, 16, 128), (4096, 128, 1), 0), arg3_1, 1e-06)
buf1 = buf0[0]
```

跨步视图由 `reinterpret_tensor` 原样传入，没有拷贝。

**原因。** 从 torch 的代码看，分解函数是在追踪过程中被调用的（`torch/fx/experimental/proxy_tensor.py` 3116 至 3137 行）。函数里遇到的算子如果在分解表里没有条目，就被当成图上的一个节点记下来（`proxy_call`，1153 行起，1277 行建节点），自定义算子正是这种情况。对照实验可以印证：同一个 `triton_op` 不经过分解函数，而是直接写在被编译的函数里，Inductor 就把 kernel 接管了，生成的代码里有 `_rms_norm_cann_kernel` 的定义和启动，结果与原生相同（`inductor_triton_op.log` 的 `inductor_direct_call`）。

**代价。** 主机开销很大。1 到 256 个 token 时，两个 norm 合计，经 `torch.compile` 后每次调用 240.1 到 246.1 µs，现有分解是 48.7 到 50.6 µs（单轮，`perf_triton_op.log`、`perf_none.log`）。

### 5.3 方式二：分解函数自己分配输出并启动 kernel

**怎么做。** 分解函数不调用自定义算子，而是直接执行 5.2 节那个函数体：`torch.empty` 分配输出，`wrap_triton(kernel)[grid](...)` 启动，返回分配出来的两个张量。

**结果。** 返回的是没有初始化的内存。`[327, 5120]` 的输入，`rstd` 327/327 行不同，输出 1,674,240/1,674,240 个元素不同；Q/K norm 在 1024 个 token 时，q 有 2,096,160/2,097,152 个元素不同，k 有 1,048,084/1,048,576 个不同（`inductor_decomp_body.log`）。生成的代码里只有两行分配，没有任何 kernel 的启动：

```python
buf0 = empty_strided_npu((1, 16, 128), (2048, 128, 1), torch.bfloat16)
buf1 = empty_strided_npu((1, 8, 128), (1024, 128, 1), torch.bfloat16)
return (buf0, buf1, )
```

**原因。** 我的判断，没有逐行验证：分解函数返回的是 `torch.empty` 出来的张量，启动 kernel 的那个节点在图里没有被使用，被消掉了。

### 5.4 方式三：给 npu_rms_norm 注册 lowering

**怎么做。** 让 `npu_rms_norm` 留在图里；给它注册一个 lowering，直接构造 `ir.UserDefinedTritonKernel`。

让算子留在图里，不能靠从分解表里删掉它，原因是 vLLM 上有两处会把它登记回去，或者不再执行删除它的代码：

- vllm-ascend 在配置阶段调用 torch_npu 的 `_register_triton_experimental_decompositions()`（`vllm_ascend/compilation/ascend_post_grad_pass_manager.py` 199 行），目的是让它自己的融合 pass 和编译时的图看到同一种分解后的形式。RMSNorm 的分解在这一步被重新登记。
- vLLM 0.33 编译时把追踪好的图直接交给 `compile_fx`（`vllm/compilation/compiler_interface.py` 509 行导入，654 行调用），不经过 `torch.compile` 的包装层，TE 后端的激活函数不会再执行一遍。

torch 2.13 在追踪时查分解表只有一个入口：`torch/fx/experimental/proxy_tensor.py` 的 `maybe_handle_decomp`（3116 行），它查的是 AOTAutograd 建立追踪模式时传进来的那张表（`proxy_mode.decomposition_table`）。试验改动在这个入口加了一层判断：NPU 上的 `npu_rms_norm` 返回 `NotImplemented`，追踪器就把它当作没有分解的算子留在图里。这样不论分解表之后被谁登记过，节点都会到达 lowering。写法如下（节选，在 `torch_npu/_inductor/triton_experimental/rms_norm.py`）：

```python
target = torch.ops.npu.npu_rms_norm.default

def npu_rms_norm(x, gamma, epsilon=1e-6):       # 注册给 target 的 lowering
    out = allocate(list(x.get_size()), dtype=x.get_dtype(), device=x.get_device())
    rstd = allocate(list(x.get_size()[:-1]) + [1], dtype=torch.float32, device=x.get_device())
    node = ir.UserDefinedTritonKernel(
        kernel_idx=kernel_side_table.add_kernel(kernel),
        grid=[[min(token数, 64), 1, 1]],
        tma_descriptor_metadata={},
        kernel_args=dict(x_ptr=x, gamma_ptr=gamma, y_ptr=out, rstd_ptr=rstd, ...))
    return out, rstd

handle_decomp = proxy_tensor.maybe_handle_decomp

def maybe_handle_decomp(proxy_mode, op, args, kwargs):
    first = next((a for a in args if isinstance(a, torch.Tensor)), None)
    if op == target and first is not None and first.device.type == "npu":
        return NotImplemented                    # 没有分解，节点留在图里
    return handle_decomp(proxy_mode, op, args, kwargs)

register_lowering(target)(npu_rms_norm)
proxy_tensor.maybe_handle_decomp = maybe_handle_decomp
```

只在 `torch.compile` 的路径上验证时，在激活函数里从分解表里删掉算子也能通过，上面两处在这种用法下不会执行。7.4 节表里“未改动”的两行取自用这种写法的运行：两个模型里 lowering 都没有用上，生成代码仍然是 Inductor 自己合成的 kernel。

torch 2.13 上要注意的四处：

- 输出用 `lowerings[torch.ops.aten.empty.memory_format]` 分配。TE 把 `aten.empty_strided` 的 lowering 换成了回退调用，直接调用它时 `stride` 传不了空值。
- 网格要给满三维，例如 `[行数, 1, 1]`，启动器固定接收三个网格参数。
- 要在 lowering 里调用 `add_kernel`。导入时登记的 kernel 到编译的时候已经不在 `kernel_side_table` 里，lowering 里报 `Kernel index 0 not found in id_to_kernel`。
- token 数是符号量时，分给每个 program 的数量要用 `torch.utils._sympy.functions.FloorDiv` 和 `sympy.Mod` 表示，Inductor 才能生成对应的 Python 表达式。

**结果。** 数值全部正确，生成的代码里是 Inductor 接管后的 kernel。Q/K norm 的写法（token 数是符号量 `s30`）生成的启动部分：

```python
buf0 = empty_strided_npu((s30, 16, 128), (2048, 128, 1), torch.bfloat16)
buf1 = empty_strided_npu((s30, 16, 1), (16, 1, 1), torch.float32)
_rms_norm_token_kernel_0.run(reinterpret_tensor(arg1_1, (s30, 16, 128), (4096, 128, 1), 0), arg3_1, buf0, buf1,
                             s30 % min(64, s30), s30 // min(64, s30), 4096, 128, 1, 2048, 128, 1,
                             0.0078125, 9.999999974752427e-07, min(64, s30), 1, 1, stream=raw_stream0)
```

这里用的是 6.2 节的逐 token 循环 kernel，网格是 `min(64, s30)`。`buf1` 是 `rstd`，推理里没有人用它，分配以后启动完就释放。两组真实输入走的是 4.1 节的通用 kernel，启动语句是 `_rms_norm_cann_kernel_0.run(...)`。

### 5.5 汇总

下表是同一组测试在三种方式下的结果。每个格子是“与原生不同的元素数 / 总元素数”；Q/K norm 的几行写成“q 的 / k 的”。

| 测试 | 现有分解 | 方式一（自定义算子） | 方式二（分解函数里启动） | 方式三（lowering） |
|---|---|---|---|---|
| 真实输入 `[327, 5120]`：`rstd` | 135/327 | 0/327 | 327/327 | 0/327 |
| 真实输入 `[327, 5120]`：输出 | 9/1,674,240 | 0/1,674,240 | 1,674,240/1,674,240 | 0/1,674,240 |
| 真实输入 `[1, 5120]`：`rstd` | 1/1 | 0/1 | 1/1 | 0/1 |
| 真实输入 `[1, 5120]`：输出 | 1/5120 | 0/5120 | 5120/5120 | 0/5120 |
| Q/K norm，1 个 token | 0/0 | 0/0 | 2048/1024 | 0/0 |
| Q/K norm，5 个 token | 0/0 | 0/0 | 10239/5115 | 0/0 |
| Q/K norm，37 个 token | 0/1 | 0/0 | 75746/37878 | 0/0 |
| Q/K norm，1024 个 token | 14/5 | 0/0 | 2096160/1048084 | 0/0 |
| 生成代码里有什么 | Inductor 自己合成的 kernel | 对自定义算子的调用 | 只有输出缓冲的分配 | 复刻 kernel 的定义和启动 |

Q/K norm 的输出元素数是 2048 × token 数（q）和 1024 × token 数（k）。日志是 `inductor_none.log`、`inductor_triton_op.log`、`inductor_decomp_body.log`、`inductor_lowering_v3.log` 和 `inductor_lowering_final.log`。方式三在两次运行里都全部相同。

现有分解在 Q/K norm 上的差异数量和 [20261203_RMSNorm精度问题全景总结](20261203_RMSNorm精度问题全景总结.md) 的判断一致：第一层的 norm（5120 列）差异大，Q/K norm（128 列）每步的差异元素不多，但调用点多。

### 5.6 编译子进程

Inductor 默认用多个子进程并行编译 Triton kernel。方式三在默认设置下，第一组输入编译成功，第二组失败，报错的调用栈是：

```text
torch/_inductor/compile_worker/subproc_pool.py:475  do_job
torch/_inductor/runtime/compile_tasks.py:204        _worker_compile_triton
torch/_inductor/runtime/triton_heuristics.py:648    precompile
triton/compiler/compiler.py:326                     compile
triton/backends/ascend/compiler.py:787               linalg_to_bin_enable_npu_compile_910_95
triton/backends/ascend/driver.py:180                 has_device_limit
triton/backends/ascend/driver.py:174                 torch.npu.current_device()
AttributeError: module 'torch' has no attribute 'npu'
```

子进程里没有 torch_npu，所以 `torch.npu` 不存在。把 `torch._inductor.config.compile_threads` 设为 1（在主进程里编译）之后全部通过，5.4 和 5.5 节的方式三结果都是这样得到的。第一组为什么能通过没有查。这段调用栈来自当次服务器上的日志，日志没有留存，见第 10 节。

从生成的代码看，Inductor 自己合成的 kernel 不会遇到这个问题：kernel 的源码字符串开头有 `from torch_npu._inductor.triton_experimental import npu_triton_heuristics`，而这个模块在 38 行执行了 `import torch_npu`，子进程加载它时就带进了 torch_npu。用户自定义 kernel 的源码字符串只导入 `torch._inductor.runtime.triton_heuristics`。

试验改动（`server-results/benchmark/rmsnorm_cann_replica/20261208_e2e_02/te_rms_norm_lowering.patch`）补了这个缺口，以及它后面的一个：

- `codegen/wrapper.py` 的 `NPUWrapperCodeGen.define_user_defined_triton_kernel` 在调用上游实现期间，给取源码用的 `user_defined_triton_kernel_transitive_closure_source_code` 加一层包装，在返回的源码末尾加一行 `import torch_npu`，调用结束后恢复。加在末尾是因为上游把 kernel 的装饰器紧接着拼在源码第一行之前，加在开头就成了装饰器后面跟一条 import。
- 编译结果从子进程传回主进程时，上游 `TritonCompileResult.__setstate__` 把 `packed_metadata` 从字典还原成具名元组，triton-ascend 的启动器按字段名从字典里取（`triton/backends/ascend/driver.py` 242 行），第一次启动时报 `KeyError: "packedMetadata missing 'kernel_name'"`。Inductor 自己合成的 kernel 不受影响，它们用的是 TE 的子类 `NPUTritonCompileResult`，那里已经把它换回字典。`npu_triton_heuristics.py` 里新增的 `patch_triton_compile_result_packed_metadata()` 对上游的类做同样的事，TE 后端激活时调用。

补上以后，默认的 32 个编译子进程下，7.2 节的冒烟测试全部通过。

### 5.7 只用普通算子重写分解，能不能逐位一致

**为什么做。** 方式三需要自定义 Triton kernel，Inductor 不能把它和相邻的逐元素算子合成一个 kernel。分解写成普通算子没有这个限制，所以要知道能否只靠分解达到与 CANN 相同的结果。

**怎么做。** 写两个分解变体：

- `cann_group_rsqrt`：按 3.2 节的分组求平方和，rstd 仍用 `rsqrt`。
- `cann_group_newton`：同样分组求平方和，按 3.3 节写两步牛顿迭代，但乘加拆成普通的乘和加。

把它们和现有分解一起，在 Q/K norm 的形状（16 头、8 头，token 数动态和静态）上经 `torch.compile` 与原生算子逐位比较；另外在不编译时直接比较这些公式。脚本是 `decomp_group_probe.py` 和 `compare_decomp_formulas.py`。

**结果。** 编译后，`cann_group_rsqrt` 与现有分解在全部已测 Q/K norm 形状上的差异元素数逐项相同。16 头、动态编译的一组例子（每格是“输出不同元素数 / rstd 不同元素数”）：

| token 数 | 现有分解 | `cann_group_rsqrt` |
|---|---|---|
| 37 | 1 / 183 | 1 / 183 |
| 1 | 0 / 5 | 0 / 5 |
| 5 | 0 / 23 | 0 / 23 |
| 1024 | 12 / 5264 | 12 / 5264 |
| 4096 | 39 / 21152 | 39 / 21152 |

8 头和静态大输入也是逐项相同；静态 131072 个 token 时两者都是 1335 / 678721。`cann_group_newton` 编译后没有改善，16 头、1024 个 token 时是 41 / 15921。

不编译、直接用普通 torch 算子执行这些公式，现有公式和分组公式本身就是逐位相同的：

| 形状 | 现有公式 vs 分组公式 | 现有公式 vs 原生 | 分组公式 vs 原生 | 牛顿迭代公式 vs 原生 |
|---|---|---|---|---|
| 16 头，37 token | 0 / 0 | 1 / 188 | 1 / 188 | 1 / 120 |
| 16 头，1024 token | 0 / 0 | 9 / 5154 | 9 / 5154 | 9 / 3645 |
| 8 头，37 token | 0 / 0 | 0 / 83 | 0 / 83 | 0 / 59 |

**为什么分解做不到。** 分解函数能决定的只是“用哪些 aten 算子、这些算子之间的数据依赖”，不能决定它们最后翻成哪条硬件指令。CANN 的复刻恰好要求两类指令级细节：

1. **归约的执行方式。** CANN 要求每 64 列一块、每块做一次 `ReduceSum`，块的和再归约（3.2 节）。分解里的 `sum`、`mean` 只表达“对这些数求和”，不表达用哪条指令、每块多大、块内按什么顺序加。Inductor 会按自己的分块和调度生成 Triton kernel，eager 也由后端算子自己实现。上面的实验把 `slice → add → sum` 明确写进图里以后，公式在 eager 下仍然和原公式逐位相同，说明写出分组并没有获得对实际归约实现的控制。
2. **融合乘加。** CANN 算 rstd 时用的 `Mula` 是乘和加合成一条指令、只舍入一次（3.3 节）。普通 `a * b + c` 是两次运算，分解函数没有“这里必须只舍入一次”的 aten 语义可以调用。torch 2.13 的 Inductor IR 虽然有 `fma`（`torch/_inductor/ops_handler.py` 589 行），但上游 Triton 代码生成写的是 CUDA 内联汇编（`torch/_inductor/codegen/triton.py` 1917 行），NPU 上要 TE 另外实现；分解函数本身不能指定使用它。

所以问题不是公式写得不够复杂，而是**分解这一层没有“指定归约实现”和“指定融合乘加”的控制项**。要逐位一致，就得在 Triton kernel 里直接写 `tl.sum`、`tl.math.fma`，或者调用已经实现了这些语义的 aclnn。

**结果说明什么。** 不是计算图把分组节点优化掉了：分组写法的 FX 图里仍有 `slice → add → sum`，生成的 kernel 也先读前后两半、相加，再做 `tl.sum`。但在这个后端上，两种公式被执行成了同一个结果；分解层不能控制 `sum`、`mean` 最后的归约实现。牛顿迭代的那版也只是改变了差异数量，没有变成 0；普通乘和加不等效于 CANN 的融合乘加指令。

所以，对 Q/K norm，只用普通算子重写分解不能做到逐位一致。要保留 Inductor 的自动融合，就要接受现有分解与 eager 的差异；要逐位一致，使用复刻 kernel 或直接调用 aclnn。宽行形状没有测，见第 8 章。

## 6. 性能

### 6.1 总览

所有时间都是一次调用的墙钟时间，用 NPU 事件计时，5 轮取中位数。调用由 Python 发起，所以小输入的时间主要是主机侧的开销。“现有分解 ÷ 复刻”是两边耗时的中位数相除，大于 1 表示复刻更快。

| 场景 | 现有分解 ÷ 复刻 | 轮数 | 小节 |
|---|---|---|---|
| Q/K norm，q、k 两个 norm 经 `torch.compile`，1 至 2048 个 token | 0.61～0.69 | 2 | 6.3 |
| 同上，16384 个 token | 1.64 | 2 | 6.3 |
| 单个 norm，q（16 个头），16384 个 token | 0.58 和 2.01（现有分解的 kernel 在两次运行里相差很大，6.4 节） | 1 | 6.4 |
| 单个 norm，k（8 个头），16384 个 token | 2.95 | 1 | 6.4 |
| 宽行形状，1024 至 5120 列，65536 行 | 0.045～0.109 | 1 | 6.5 |

单个 norm 在 1 到 2048 个 token 上的数字没有列进来，因为那一组里复刻 kernel 和现有分解走的主机路径不同，原因写在 6.4 节。

### 6.2 Q/K norm：kernel 的结构

**为什么做。** 4.1 节的通用 kernel 一个 program 处理几行，每行只有 128 个元素时，要为这个形状找一种每个 program 做更多有效工作的结构。

**怎么做。** 输入是 `[token 数, 16, 128]` 的跨步视图（q），只算一个 norm，直接用 Triton 启动 kernel。试了三种结构，另外记下原生算子和现有分解的 kernel 的时间作参照。`variants_none.log`、`tiles_v2.log`、`tokenloop_none.log`，单轮。

| kernel 结构 | 2048 个 token | 16384 个 token |
|---|---|---|
| 4.1 节的通用 kernel，每个 program 16 至 128 行 | 112.0～121.7 µs | 983.82～1003.87 µs |
| 只针对 128 列的写法，输入读一次 | 157.78～164.44 µs | 1421.83～1437.87 µs |
| 只针对 128 列的写法，输入读两次 | 185.72～194.05 µs | 1589.76～1636.83 µs |
| 逐 token 循环（下文） | 37.16 µs | 113.03 µs |
| 现有分解的 Inductor kernel | 45.16 µs | 65.53 µs |
| 原生算子，连续的输入 | 19.15 µs | 42.04 µs |
| 原生算子，跨步视图 | 49.14 µs | 94.48 µs |

这一表里复刻的各种写法是 Triton 直接启动的，现有分解是经 `torch.compile` 的函数调用，主机路径不同。16384 个 token 的一列时间远大于主机开销，可以比较；2048 个 token 的一列主要是主机开销。

现有分解的 kernel 在 16384 个 token 上的时间，这张表里是 65.53 µs，6.4 节那次测量是 227.39 µs，两次相差很大；逐 token 循环 kernel 的 113.03 µs 只测了一次。

通用 kernel 里每个 program 处理多少行，对时间的影响不大（`tiles_v2.log`，16384 个 token）：

| 每个 program 的行数 | 1 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|
| 时间（µs） | 3251.38 | 1356.56 | 1050.55 | 1001.45 | 968.54 | 998.96 | 1003.07 |

**结果说明什么。** 按行分块的三种写法在大 batch 下都很慢，行数从 16 加到 128 时间几乎不变，说明慢的原因不在每个 program 的固定开销上。原因没有定位。

逐 token 循环的写法快一个数量级。它照着 vllm-ascend 手写的 `split_qkv_rmsnorm_mrope_kernel` 的结构来写（`vllm-ascend/vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py` 27 行、62 至 70 行、79 行，启动部分 298 至 328 行）：网格等于向量核数，每个 program 用一个循环处理分给自己的 token，每次迭代处理一个 token 的所有头，地址用标量下标计算。代码如下（节选）：

```python
@triton.jit(do_not_specialize=["front_core_num", "per_core"])
def _rms_norm_token_kernel(x_ptr, gamma_ptr, y_ptr, rstd_ptr, front_core_num, per_core,
                           sx0, sx1, sx2, sy0, sy1, sy2, avg_factor, eps, HEADS):
    pid = tl.program_id(0)
    loop_num = per_core
    if pid < front_core_num:
        loop_num = per_core + 1
    block_offset = pid * per_core + tl.minimum(pid, front_core_num)
    lane = tl.arange(0, 64)[None, :]
    head = tl.arange(0, HEADS)[:, None]
    ga = tl.load(gamma_ptr + lane).to(tl.float32)
    gb = tl.load(gamma_ptr + 64 + lane).to(tl.float32)
    for index in range(loop_num):
        token = block_offset + index
        x_in = x_ptr + token * sx0 + head * sx1
        a = tl.load(x_in + lane * sx2).to(tl.float32)
        b = tl.load(x_in + (lane + 64) * sx2).to(tl.float32)
        rstd = _cann_rstd(tl.sum(a * a + b * b, axis=1), avg_factor, eps)
        scaled = rstd[:, None]
        y_out = y_ptr + token * sy0 + head * sy1
        tl.store(y_out + lane * sy2, (a * scaled) * ga)
        tl.store(y_out + (lane + 64) * sy2, (b * scaled) * gb)
        tl.store(rstd_ptr + token * HEADS + tl.arange(0, HEADS), rstd)
```

主机一侧，网格大小是 `min(token 数, 64)`；前 `token 数 % 网格大小` 个 program 各处理 `token 数 // 网格大小 + 1` 个 token，其余处理 `token 数 // 网格大小` 个。`a * a + b * b` 对应 3.2 节表格第二行的写法。它只适用于列数是 128、头数是 2 的幂的三维输入；头数 8 和 16 测过，逐位对比在 4.4 节（每个 2,097,152 行，`rstd` 和 268,435,456 个输出元素都相同）。

### 6.3 Q/K norm：两个 norm 经 torch.compile

**怎么做。** 被编译的函数是 Qwen3 的 Q/K norm：把 `[token 数, 4096]` 的 qkv 输出按 2048、1024、1024 列切开，对前两块分别做 `npu_rms_norm`，token 数按动态形状编译。现有分解和方式三（`[token 数, 头数, 128]` 走逐 token 循环 kernel）各跑两轮，每轮是独立的一次运行。参照是 eager 下直接调用两次原生算子。

| token 数 | 复刻，两轮（µs） | 现有分解，两轮（µs） | 现有分解 ÷ 复刻 | 原生算子 eager，4 轮中位数（范围）（µs） | 与原生不同的元素，复刻两轮（q, k） | 与原生不同的元素，现有分解两轮（q, k） |
|---|---|---|---|---|---|---|
| 1 | 76.9 / 79.1 | 49.0 / 47.8 | 0.62（0.60～0.64） | 58.8（48.2～64.0） | (0, 0) / (0, 0) | (0, 0) / (0, 0) |
| 4 | 79.5 / 83.7 | 50.9 / 50.5 | 0.62（0.60～0.64） | 131.4（126.5～132.4） | (0, 0) / (0, 0) | (0, 0) / (0, 0) |
| 32 | 80.4 / 83.8 | 51.1 / 49.7 | 0.61（0.59～0.64） | 132.5（125.9～133.4） | (0, 0) / (0, 0) | (0, 0) / (0, 0) |
| 256 | 80.3 / 85.0 | 50.9 / 49.6 | 0.61（0.58～0.63） | 131.1（127.0～132.4） | (0, 0) / (0, 0) | (1, 1) / (3, 1) |
| 2048 | 82.2 / 84.9 | 57.5 / 57.6 | 0.69（0.68～0.70） | 133.1（127.1～133.4） | (0, 0) / (0, 0) | (17, 7) / (20, 9) |
| 16384 | 267.7 / 267.5 | 438.6 / 438.3 | 1.64 | 144.3（143.3～146.8） | (0, 0) / (0, 0) | (143, 79) / (158, 69) |

“现有分解 ÷ 复刻”一栏括号里是两轮两两相除的范围。日志是 `perf_lowering_v3_6067.log`、`perf_lowering_v3_706.log`、`perf_none_v3_14837.log`、`perf_none_v3_15871.log`，比值在 `_derived_report_numbers.txt`。

**结果说明什么。**

- 大 batch 下复刻更快，两轮的比值都是 1.64。
- 1 到 2048 个 token 时复刻更慢。按中位数算，两个 norm 合计每次调用多 26 到 32 µs，平均到每次启动多 13 到 16 µs。这些输入下时间几乎不随 token 数变化，是主机侧的开销在主导，见 6.6 节。
- 原生算子在 eager 下的时间比两种编译结果都长（1 个 token 的那次除外），两次 aclnn 调用的主机开销比 Inductor 生成代码的启动大。
- 现有分解与原生不同的元素数随 token 数增加；复刻两轮都是 0。

### 6.4 Q/K norm：单个 norm 的拆分

**怎么做。** 和 6.2 节相同的输入，分别对 q（16 个头）和 k（8 个头）计时，列出原生算子、逐 token 循环 kernel、现有分解的 kernel。`tokenloop_none.log`，单轮。逐 token 循环 kernel 这一列是 Triton 直接启动的，现有分解那一列是经 `torch.compile` 的函数调用。

| 头数 | token 数 | 原生，跨步视图（µs） | 原生，连续的输入（µs） | 逐 token 循环 kernel（µs） | 现有分解的 kernel（µs） |
|---|---|---|---|---|---|
| 16 | 1 | 18.1 | 18.0 | 36.42 | 40.35 |
| 16 | 4 | 48.77 | 29.21 | 36.18 | 42.94 |
| 16 | 32 | 48.94 | 29.67 | 36.16 | 42.98 |
| 16 | 256 | 48.12 | 30.04 | 36.22 | 42.87 |
| 16 | 2048 | 50.47 | 37.85 | 37.16 | 44.37 |
| 16 | 16384 | 88.93 | 87.18 | 113.03 | 227.39 |
| 8 | 1 | 18.22 | 18.11 | 36.50 | 40.02 |
| 8 | 4 | 48.75 | 30.27 | 36.59 | 42.93 |
| 8 | 32 | 49.26 | 30.65 | 36.68 | 43.11 |
| 8 | 256 | 48.87 | 30.55 | 36.70 | 43.43 |
| 8 | 2048 | 49.16 | 38.0 | 37.27 | 45.52 |
| 8 | 16384 | 48.48 | 35.85 | 72.98 | 215.11 |

**结果说明什么。**

- 16384 个 token 时，逐 token 循环 kernel 的时间是现有分解 kernel 的二分之一到三分之一（16 个头：227.39 ÷ 113.03 = 2.01；8 个头：215.11 ÷ 72.98 = 2.95），是原生算子的 1.27 倍（16 个头，跨步视图）和 1.51 倍（8 个头）。
- 1 到 2048 个 token 时各列的时间基本不随 token 数变化，都在 18 到 51 µs，是主机侧的开销在主导。这一段里 kernel 在 device 上用多少时间没有测。逐 token 循环 kernel 的 36 到 37 µs 是 Triton 直接启动的开销，经 Inductor 启动时的开销要看 6.3 节，两者不能混用。
- 现有分解的 kernel 在 16384 个 token 上的两次测量相差很大：这一节是 227.39 µs（16 个头），6.2 节是 65.53 µs。原因是推测：这个 kernel 要经过 Inductor 的自动调优来选配置，两次运行选到的配置可能不同。逐 token 循环 kernel 没有自动调优，结构是固定的。
- 原生算子的数字在不同运行之间也有变化：连续输入、16384 个 token、16 个头，这一节是 87.18 µs，6.2 节是 42.04 µs。原生的数字只看量级。
- 原生算子在跨步视图上，从 4 个 token 开始比连续的输入多 11 到 20 µs，1 个 token 时两者相同。原因没有查证，一个可能是 aclnn 在内部先把视图复制成了连续的张量。

### 6.5 宽行形状

**为什么做。** 第一层 input norm、final norm 是 `[token 数, hidden size]` 的形状。要知道 4.1 节的通用 kernel 在这类形状上能不能用。

**怎么做。** bf16，连续的输入，列数 1024、2048、5120，行数 4096 和 65536。比原生算子、通用 kernel 的两种写法、现有分解的 kernel。`tiles_general.log`，单轮。

| 列数 | 行数 | 原生（µs） | 通用 kernel，循环（µs） | 通用 kernel，展开（µs） | 现有分解的 kernel（µs） | 现有分解 ÷ 循环写法 | 循环写法 ÷ 原生 |
|---|---|---|---|---|---|---|---|
| 1024 | 4096 | 18.5 | 78.16 | 73.98 | 41.58 | 0.532 | 4.2 |
| 1024 | 65536 | 87.98 | 1262.37 | 1199.41 | 137.21 | 0.109 | 14.3 |
| 2048 | 4096 | 23.69 | 202.19 | 198.6 | 41.06 | 0.203 | 8.5 |
| 2048 | 65536 | 168.71 | 3235.25 | 3216.14 | 281.57 | 0.087 | 19.2 |
| 5120 | 4096 | 24.1 | 801.82 | 922.13 | 42.04 | 0.052 | 33.3 |
| 5120 | 65536 | 411.95 | 15827.3 | 15259.78 | 707.5 | 0.045 | 38.4 |

**结果说明什么。** 通用 kernel 的结果和原生逐位相同（不同的元素都是 0），但时间是原生的 4 到 38 倍、现有分解的 2 到 22 倍。行数越多差得越多。这类形状目前没有够快的写法，应当继续调用原生算子。

### 6.6 主机侧的启动开销

Inductor 为复刻 kernel 生成的启动代码用的是上游的 `triton_heuristics.user_autotune`，它每次调用都要经过上游 `CachingAutotuner` 的 `run` 方法。Inductor 自己合成的 kernel 用的是 TE 的 `npu_triton_heuristics` 和它配套的启动器。从 6.3 节算，两次启动合计多 26 到 32 µs。

**没有验证的部分。** 这个开销有多少来自 `CachingAutotuner`、有多少来自为 `rstd` 多分配和释放的一块缓冲，没有分开测。走 ACL 图捕获时主机侧的开销不会被重复执行，但复刻 kernel 在图捕获下的行为没有测。

## 7. 在 vLLM 上的验证

本章的改动（7.1 节）是 torch_npu TE 后端里的试验改动，代码在 fork 的分支 `hanya/feature/rmsnorm-cann-replica-1208`（提交 `596b2fb2c2`）；容器里的试验改动已回退。vLLM 0.33.0，vllm-ascend 取自 `6077362b4`，单卡，张量并行度 1。

### 7.1 改动和作用范围

| 文件（都在 `torch_npu/_inductor/triton_experimental/` 下） | 改动 |
|---|---|
| `rms_norm.py`（新文件） | `rms_norm_kernel` 是 6.2 节的逐 token 循环 kernel，rstd 按 3.3 节的算法写；`register_rms_norm_lowering()` 注册 lowering，并在追踪器查分解表的入口做判断（5.4 节） |
| `__init__.py` | 激活时调用 `patch_triton_compile_result_packed_metadata()` 和 `register_rms_norm_lowering()`，后者在 `_register_npu_inductor_fallbacks()` 之后 |
| `codegen/wrapper.py` | 用户自定义 kernel 的源码末尾加 `import torch_npu`（5.6 节） |
| `npu_triton_heuristics.py` | 新增 `patch_triton_compile_result_packed_metadata()`（5.6 节） |

作用范围：

- 只在 A5 上生效。其他芯片上分解和 lowering 都不变。
- NPU 上的 `npu_rms_norm` 不再分解，交给 lowering。输入是 `[token 数, 头数, 128]` 且头数是 2 的幂时启动复刻 kernel；其他形状调用 aclnn 的 `npu_rms_norm`，与 eager 执行的是同一个算子。
- 反向的分解（`npu_rms_norm_backward`）不变。

复刻 kernel 里头的下标用 `tl.arange` 生成，长度必须是 2 的幂，所以头数不是 2 的幂的形状不在复刻范围内。

容器里用 `te_apply.sh` 和 `te_revert.sh` 安装和回退，两个脚本同时改 pytorch 源码树和已安装的 torch_npu。被覆盖的原文件备份在容器的 `backup_20261208_rmsnorm_lowering/` 下；当前容器已回退到原版，新增的 `rms_norm.py` 也移到了这个备份目录。代码在 fork 的分支 `hanya/feature/rmsnorm-cann-replica-1208`（提交 `596b2fb2c2`），补丁是 `server-results/benchmark/rmsnorm_cann_replica/20261208_e2e_02/te_rms_norm_lowering.patch`。

### 7.2 冒烟测试

`e2e_smoke.py` 在一张卡上编译几个只含 RMSNorm 的小函数（bf16），与 eager 的结果逐位比较，并检查生成的代码里 RMSNorm 是怎么调用的。编译用默认的 32 个子进程。

| 检查的形状 | 怎么编译 | 生成代码里 RMSNorm 的调用 | 与 eager 不同的元素数（两个输出） |
|---|---|---|---|
| Q/K norm，1、5、37、1024、4096 个 token（token 数是符号量） | `torch.compile` | `rms_norm_kernel_0.run(...)`、`rms_norm_kernel_1.run(...)`，输入是 `reinterpret_tensor(...)` 给出的跨步视图 | 0 / 0 |
| 12 头 × 128 列 | `torch.compile` | `torch.ops.npu.npu_rms_norm.default(...)` | 0 / 0 |
| 真实输入 `[327, 5120]` | `torch.compile` | `torch.ops.npu.npu_rms_norm.default(...)` | 0 / 0 |
| Q/K norm，4 个 token，ACL 图捕获后换输入回放 | `torch.compile` | 同第一行 | 0 / 0 |
| Q/K norm，37 个 token | 先重新登记分解表，再把 `make_fx` 追踪出的图交给 `compile_fx` | 同第一行 | 0 / 0 |
| `[37, 1024]`，最后一层 norm 的形状 | 同上一行 | `torch.ops.npu.npu_rms_norm.default(...)` | 0 / 0 |

前四行走 `torch.compile`。后两行按 vLLM 0.33 的顺序（5.4 节）：先调用 `_register_triton_experimental_decompositions()` 重新登记分解表，再把追踪好的图直接交给 `compile_fx`，编译选项取 vLLM 的三项（`enable_auto_functionalized_v2=False`、`combo_kernels=True`、`benchmark_combo_kernel=True`）。只在 `torch.compile` 的路径上验证时，5.4 节说的两处不会执行，查不出分解被重新登记的问题。

### 7.3 vLLM 的图里 RMSNorm 在哪里

两个模型在 vLLM 里各有三种 RMSNorm 调用：

- 每层的输入 norm 和注意力之后的 norm 用 vllm-ascend 自己的算子 `npu_add_rms_norm_bias`（`vllm_ascend/ops/layernorm.py` 90 行）。eager 和 Inductor 两条路径调用的是同一个算子，与本文的改动无关。
- Q norm、K norm（同文件 101 行）和最后一层 norm 用 `npu_rms_norm`。

下表是 Inductor 路径生成的代码里 `npu_rms_norm` 的调用变成了什么。生成模块的文本相同的只算一次，调试信息目录里保存的副本不计。“kernel 的名字”是模块里定义的 Triton kernel 按名字去重后的数量，复刻 kernel 和 Inductor 自己合成的 kernel 都算在内。

| 模型 | torch_npu | 复刻 kernel 的启动语句 | Inductor 合成的 RMSNorm kernel 的启动语句 | aclnn `npu_rms_norm` 的调用 | kernel 的名字，RMSNorm 相关 / 全部 |
|---|---|---|---|---|---|
| Qwen3-0.6B-W8A8 | 未改动 | 0 | 5 | 0 | 5/6 |
| Qwen3-0.6B-W8A8 | 回退改动后 | 0 | 5 | 0 | 5/6 |
| Qwen3-0.6B-W8A8 | 装上改动 | 4 | 0 | 1 | 1/2 |
| Qwen3-14B-BF16 | 未改动 | 0 | 5 | 0 | 5/6 |
| Qwen3-14B-BF16 | 装上改动 | 2 | 0 | 3 | 1/2 |

各种调用在两种状态下的形式（Qwen3-0.6B-W8A8 的生成代码；Qwen3-14B-BF16 只有 Q norm 不同，单独列了一行）：

| 调用 | 未改动 | 装上改动 |
|---|---|---|
| Q norm，16 头 | `triton_unk_fused_npu_rms_norm_split_with_sizes_view_N.run(buf, gamma, out, ...)` | `rms_norm_kernel_0.run(reinterpret_tensor(buf9, (s72, 16, 128), (4096, 128, 1), 0), arg10_1, buf10, buf11, ...)` |
| K norm，8 头 | 同上 | `rms_norm_kernel_1.run(reinterpret_tensor(buf9, (s72, 8, 128), (4096, 128, 1), 2048), arg11_1, buf14, buf15, ...)` |
| Q norm，40 头（Qwen3-14B-BF16） | 同上 | `torch.ops.npu.npu_rms_norm.default(reinterpret_tensor(buf7, (s72, 40, 128), (7168, 128, 1), 0), arg5_1, 1e-06)` |
| 最后一层 norm | `triton_unk_fused_npu_rms_norm_1.run(buf2, arg3_1, buf4, s72, ...)` | `buf3 = torch.ops.npu.npu_rms_norm.default(buf2, arg3_1, 1e-06)` |

未改动时 Q norm 和 K norm 的 kernel 名字里带着 `split_with_sizes_view`：norm 和读 qkv 输出切片的节点合成一个 kernel，直接读切片。装上改动后复刻 kernel 通过 `reinterpret_tensor` 拿到同一个跨步视图，直接读切片这一项保留。两种状态下 RMSNorm 都没有和相邻的逐元素算子合并：最后一层 norm 的 kernel 只含 norm 自己，Q/K norm 的 kernel 只多出取切片的节点。

这里说的“保留融合”，只是指**没有因为改用复刻 kernel 或 aclnn 而多出切片、拷贝或额外的 kernel 启动**，不是说它们还能参与 Inductor 的所有融合。三种调用位置要分开看：

| 位置 | 未改动的 Inductor 路径 | 复刻 kernel 或 aclnn | 启动次数是否增加 |
|---|---|---|---|
| Q/K norm | `split / view` 和 RMSNorm 的分解合成一个 Triton kernel | 复刻 kernel 或 aclnn 直接接收 qkv 的跨步视图 | 不增加，仍是一处 norm 一次启动 |
| 最后一层 norm | 单独一个 RMSNorm kernel，没有和其他计算合并 | 一次 aclnn 调用 | 不增加 |
| 每层输入 norm、注意力后的 norm | vllm-ascend 的原生融合算子 `npu_add_rms_norm_bias` | 同一个算子，不受本文改动影响 | 不变 |

**Q/K norm 保留了什么。** q 和 k 都是 qkv 投影输出的一部分，不是独立、连续的新张量。未改动时，Inductor 把读切片和 norm 的分解合成一个 kernel，直接从 qkv 输出读取。复刻 kernel 的 `reinterpret_tensor(buf9, (s72, 16, 128), (4096, 128, 1), 0)` 也只是在描述同一块内存的形状、步长和偏移：q 从 0 开始，k 从 2048 开始。因此两种写法都是直接读 qkv，没有先实体化一个 q/k 切片。aclnn 在 Inductor 生成的代码里也是直接接收这个视图；它内部是否再连续化，本文没有查证。

所以，原来那个由 Inductor 合成的 kernel 虽然被换掉了，但“直接读 qkv 切片、一次启动完成 norm”这一点没有丢。

**最后一层 norm 之前就没有别的融合。** kernel 名字里的 `fused` 只表示 Inductor 把 RMSNorm 自己分解出的计算合成了 kernel，不表示它和 `add`、RoPE 等其他算子融合了。因此改成一次 aclnn 调用，并没有拆开原来存在的其他计算。

**每层的两个 norm 不是 Inductor 在融合。** `npu_add_rms_norm_bias` 是 vllm-ascend / CANN 提供的原生融合算子，eager 和 Inductor 都调用它。它和“Inductor 把多个小算子合成 Triton kernel”是两种不同的融合，本文的改动不影响它。

**什么时候会真的损失融合。** 如果图上原本是“RMSNorm 的分解 → add → 其他逐元素计算”，Inductor 可以把它们合成一个 kernel；改成复刻 kernel 或 aclnn 后，RMSNorm 对 Inductor 是一个整体，`add` 只能另外启动。归档的 Qwen3.5 生成代码里有这种 `norm + add` 合并，每步会因此多一次 kernel 启动。这次实测的两个 Qwen3 模型没有这种情况；Qwen3.5 的损失没有重新测量。

### 7.4 端到端精度

**怎么测。** 用 `run_correctness.sh`（与仓库 `doc/InfraDocs/TorchNPU_Inductor/tests/benchmark/` 里的版本相同）。eager 和 Inductor 两条路径各启动一个 vLLM 引擎，8 组固定输入各生成 1024 个 token，记录每个位置的前 20 个候选 token 及其 logprob；每条路径重复两轮。PR 判据是 `correctness.py` 的 `pr_rule_failure`：prefill 和 decode 两段各有 logprob 绝对差的上限，“logprob 在容差内”表示 8 组都不超过。Qwen3-0.6B-W8A8 关闭了 NormQuant 融合（`fuse_norm_quant=false`），因为静态 W8A8 的这条融合在 Inductor 路径上用的是 `aclnnAddRmsNormQuant`，与 eager 的两个算子有另一处数值差异，与 RMSNorm 无关。Qwen3-14B-BF16 没有量化，不带额外开关。

| 模型 | torch_npu | token 相同 | 文本相同 | logprob 在容差内 | 平均绝对 logprob 差 | 最大绝对 logprob 差 | Top-20 重合率 | PR 判据不通过的题数 | 两条路径各自两轮 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B-W8A8 | 未改动 | 0/8 | 0/8 | 否 | 0.2978 | 1.8497 | 0.8974 | 8 | 稳定 |
| Qwen3-0.6B-W8A8 | 回退改动后 | 0/8 | 0/8 | 否 | 0.2978 | 1.8497 | 0.8974 | 8 | 稳定 |
| Qwen3-0.6B-W8A8 | 装上改动 | 8/8 | 8/8 | 是 | 0.0000 | 0.0000 | 1.0000 | 0 | 稳定 |
| Qwen3-14B-BF16 | 未改动 | 0/8 | 0/8 | 否 | 0.0721 | 6.0000 | 0.9905 | 8 | 稳定 |
| Qwen3-14B-BF16 | 装上改动 | 8/8 | 8/8 | 是 | 0.0000 | 0.0000 | 1.0000 | 0 | 稳定 |

8 组输入里第一次出现不同 token 的位置（从 0 数，按输入的顺序）：

| 模型 | torch_npu | 位置 |
|---|---|---|
| Qwen3-0.6B-W8A8 | 未改动 | 1、1、20、18、5、0、9、7 |
| Qwen3-0.6B-W8A8 | 回退改动后 | 1、1、20、18、5、0、9、7 |
| Qwen3-14B-BF16 | 未改动 | 18、81、10、10、513、45、255、53 |

装上改动后，两个模型的 8 组输入都是整条相同，logprob 的差值都是 0。

**结果说明什么。**

- 未改动时，两个模型的 Inductor 路径在 8 组输入上都没有一组与 eager 相同。Qwen3-0.6B-W8A8 有 7 组在前 20 个 token 之内（位置 0 到 19）就出现不同，其中 1 组第一个 token 就不同。
- 装上改动后差异消失。生成代码里 `npu_rms_norm` 只剩复刻 kernel 和 aclnn 两种调用（7.3 节）：前者与 aclnn 逐位相同（第 4 章），后者就是 eager 执行的算子。其余算子在两条路径上本来相同，所以整条输出相同。
- Qwen3-14B-BF16 的 Q norm 是 40 头，没有用复刻 kernel，直接调用 aclnn，同样没有差异。

**三列状态的来源。** “未改动”的两行取自这样的运行：让算子留在图里的办法只是在激活时从分解表里删掉它，在 vLLM 上被 5.4 节说的两处抵消，lowering 没有用上，生成代码里只有 Inductor 自己合成的 kernel。“回退改动后”是把改动从容器里回退以后跑的 Qwen3-0.6B-W8A8，各列与“未改动”一行相同，生成代码也相同。Qwen3-14B-BF16 没有回退后重跑。

### 7.5 启动时间

vLLM 启动引擎时记录了初始化的总时间（profile、建 KV cache、预热），其中编译占的部分单独列出。下表是 Inductor 路径的数字，每个只有一次运行；Inductor 缓存每次都是冷的，Triton 的缓存目录在各次运行之间共用。eager 路径的初始化总时间是 31 s 左右（五次运行：31.47、31.30、31.53、30.95、31.31 s）。

| 模型 | torch_npu | 编译时间 | 引擎初始化总时间 |
|---|---|---|---|
| Qwen3-0.6B-W8A8 | 未改动 | 112.14 s | 148.76 s |
| Qwen3-0.6B-W8A8 | 回退改动后 | 111.27 s | 144.69 s |
| Qwen3-0.6B-W8A8 | 装上改动 | 20.32 s | 53.61 s |
| Qwen3-14B-BF16 | 未改动 | 170.31 s | 205.82 s |
| Qwen3-14B-BF16 | 装上改动 | 21.36 s | 60.73 s |

编译时间的变化与 7.3 节的表对应：未改动时 RMSNorm 的分解让 Inductor 多合成 5 种 kernel，装上改动以后模型里只剩复刻 kernel 和一个 `triton_unk_fused__to_copy_0`。

### 7.6 这一章没有覆盖的

- 端到端只有两个模型、单卡、推理，8 组输入各 1024 个 token。Qwen3-0.6B-W8A8 是在关闭 NormQuant 融合的配置下测的，默认配置下还有 7.4 节说的另一处差异，没有测。
- 没有测端到端的时延和吞吐。6.3 节的微基准显示小 batch 时复刻的启动比现有分解多 26～32 µs（两个 norm 合计），它对端到端的影响要另外测。
- 头数不是 2 的幂的形状（Qwen3-14B-BF16 的 Q norm 是 40 头）没有用复刻 kernel。
- 多卡、训练的反向路径、其他模型没有测。
- 5.4 节在追踪器入口做的判断用的是 torch 2.13 的私有函数，换 torch 版本时它的名字和参数可能变。

## 8. 局限和没有做的事

- 芯片和版本：只在一种芯片（Ascend950DT）、一个 CANN 版本（9.3.0-beta.1）上测，CANN 9.2.0 上没有测。两个版本在这条路径上的源码相同：第 3 章引用的 7 个文件里 5 个逐字相同，另外两个的差别是 9201、9202 架构专用的分支和 workspace 大小的算法，不涉及这里的路径。[20261203_RMSNorm精度问题全景总结](20261203_RMSNorm精度问题全景总结.md) 提到的原型 `align_rmsnorm.py` 在 CANN 9.3.0-beta.1 上的结果（每种列数 16 行，512、1024、5120 列全部相同，`old_proto.log`）与那份文档记录的 CANN 9.2 上的结果一致。
- tiling 的日志没有打开，A5 走哪个 tiling key 是从结果反推的（3.1 节）。
- 列数超过 16384 时 CANN 用 `KernelRmsNormRegBaseSplitD`，没有复刻，也没有对比。
- fp32 超过 8192 列：循环写法编译失败，展开写法编译时间过长。fp32、16384 列的循环写法没有测。
- 循环写法的逐位对比只在 bf16 上做了（4.4 节）。fp16 和 fp32 对比的是展开写法。
- 逐 token 循环 kernel 只支持列数 128、头数是 2 的幂的三维输入，头数 8 和 16 测过。
- 完整模型上只验证了第 7 章的两个模型在单卡、推理下的精度，没有测端到端的时延和吞吐、多卡、训练的反向路径。ACL 图捕获只在冒烟测试里测了一个 Q/K norm 函数（7.2 节）。反向的分解（`decomposition.py` 992 至 1002 行，1005 行注册）要用前向的 `rstd`，复刻 kernel 会输出 `rstd`，但这条路径没有跑过。
- 宽行形状上没有够快的 kernel（6.5 节）。5.7 节的分解重写只测了 Q/K norm；宽行部分因同一个函数反复重编译达到 Dynamo 的上限而没有跑到，不能据此判断宽行。
- TE 的两个缺口：编译子进程的补法在试验改动里（5.6 节、7.1 节），代码在分支 `hanya/feature/rmsnorm-cann-replica-1208` 上，没有合入当前开发分支；启动路径的开销（6.6 节）没有量清。
- 性能数字里只有 6.3 节是两轮，7.5 节的启动时间各是一次，其余是单轮。原生的数字在不同运行之间变化很大，只看量级。
- 两处数字来自当次运行的输出，日志没有留存：4.2 节二维写法的列，5.6 节的调用栈。

## 9. 待定

1. 范围。`[token 数, 头数, 128]` 的形状用复刻 kernel，其他形状继续调用原生算子，是否就按这个范围做。第 7 章是按这个范围做的。这和 [20261203_RMSNorm精度问题全景总结](20261203_RMSNorm精度问题全景总结.md) 里“第一层 input norm 和 final norm 走原生”的建议一致。
2. 改动的位置。可行的做法是在 torch_npu TE 后端里注册 lowering（5.4 节、7.1 节），不是改分解表里的函数，也不是图 pass。让算子留在图里靠的是在追踪器查分解表的入口做判断，这个入口是 torch 2.13 的私有函数，torch_npu 要支持的每个 torch 版本都得确认它的名字和参数。只用普通算子重写分解不能替代这条路线（5.7 节）。
3. 采用哪种修复。只要求与 eager 一致时，直接调用 aclnn 的改动最小，精度已经由第 7 章中 aclnn 覆盖的形状间接验证；复刻 kernel 是否保留，要看端到端时延和吞吐，以及以后是否需要把 RMSNorm 和其他计算写进同一个 Triton kernel。
4. 产品化之前要做的：决定是否把分支 `hanya/feature/rmsnorm-cann-replica-1208` 合入开发分支；量清楚 6.6 节的启动开销，测端到端的时延和吞吐；决定头数不是 2 的幂的形状要不要支持。

## 10. 数据来源

探测脚本在 `server-scripts/benchmark-diagnosis/20261208_rmsnorm_cann_replica/`，结果在 `server-results/benchmark/rmsnorm_cann_replica/20261208_01/`，都不在 git 里。容器里分别在 `/home/z00896543/validation/cann930b1_20261128_1110/scripts/rmsnorm_replica_20261208/` 和 `results/rmsnorm_cann_replica/20261208_01/`。

`rmsnorm_cann_replica.py` 是探测脚本，`run_probe.sh` 用 `npu_run.sh` 包住它，`summarize.py` 把日志排成表，`extract_report_numbers.py` 从日志里取出本文的数字。结果目录下 `server_results/` 是日志，`output_code_final/` 是导出的生成代码，`script_snapshot/` 是脚本在最后一次运行时的版本。

| 日志 | 内容 | 用在 |
|---|---|---|
| `align.log` | 通用 kernel，展开，每个 program 一行，每种形状 67,108,864 个元素；在 fp32 12288 列的编译中超时结束，没有 `stage_done` | 4.3、4.4 |
| `align_smoke.log` | 通用 kernel，展开，逐块写法，bf16 | 4.2 |
| `align_final_bf16_fp16.log`、`align_final_fp32.log` | 最终的通用 kernel（展开）和逐 token 循环 kernel，bf16、fp16、fp32 | 4.3、4.4 |
| `align_dynamic_loop_bf16.log` | 通用 kernel（循环），bf16 | 4.3、4.4 |
| `compile_final.log` | 两种写法的编译时间 | 4.3 |
| `seed.log`、`seed_final.log` | rstd 初值的写法和扰动 | 4.5 |
| `inductor_none.log` | 现有分解，经 `torch.compile` | 2.2、5.5 |
| `inductor_triton_op.log`、`inductor_decomp_body.log`、`inductor_lowering_v3.log`、`inductor_lowering_final.log` | 三种接入方式，经 `torch.compile` | 5.2 至 5.5 |
| `perf_lowering_v3_6067.log`、`perf_lowering_v3_706.log`、`perf_none_v3_14837.log`、`perf_none_v3_15871.log` | Q/K norm 两个 norm 经 `torch.compile`，各两轮 | 6.3 |
| `perf_triton_op.log`、`perf_none.log` | 方式一的主机开销 | 5.2 |
| `tokenloop_none.log` | 单个 norm 的拆分 | 6.2、6.4 |
| `variants_none.log`、`tiles_v2.log` | Q/K norm 上三种 kernel 结构 | 6.2 |
| `tiles_general.log` | 宽行形状 | 6.5 |
| `old_proto.log` | 12-01 的原型在 CANN 9.3.0-beta.1 上的结果 | 8 |
| `_extract_report_numbers.txt`、`_derived_report_numbers.txt` | 从上面的日志算出的汇总数和比值 | 各表的合计与比值 |

复现一次运行（容器内）：

```bash
cd /home/z00896543/validation/cann930b1_20261128_1110 && \
benchmark/npu_run.sh run -n 1 -d 6,7 -s 15 -w 300 -t 1700 -- \
    bash scripts/rmsnorm_replica_20261208/run_probe.sh <阶段> [选项]
```

阶段是 `align`、`seed`、`compile`、`tiles`、`variants`、`tokenloop`、`inductor`、`perf` 之一。`run_probe.sh` 每次先执行 `source env.sh clean`，同一个工作区里不能并行跑两个。两组真实输入 `rms_norm.pt`、`rms_norm_decode.pt` 取自 `pytorch/test/_inductor/triton_experimental/fixtures/numerical_parity/`，这个容器里没有，是单独传到脚本目录的 `fixtures/` 下的。

没有留存的两个日志：4.2 节二维写法的那次运行和 5.6 节调用栈所在的那次运行。探测脚本用名字区分日志文件，这两次运行分别用了 `align_smoke` 和 `inductor_lowering` 这两个名字，归档里这两个名字的文件属于同名的另一次运行，前一次的输出被覆盖了。这两处需要留档的话要各再跑一次，都是一分钟以内的单卡任务。

第 7 章用的脚本也在 `server-scripts/benchmark-diagnosis/20261208_rmsnorm_cann_replica/` 下：`e2e_smoke.py` 是冒烟测试；`run_e2e_smoke.sh` 和 `e2e_launch/launch_*.sh` 经 `npu_run.sh` 启动各个运行；`run_e2e_correctness.sh` 调用 `run_correctness.sh`；`e2e_summarize.py` 读出一个运行的比较结果和生成代码里 RMSNorm 的调用；`inspect_e2e_kernels.sh` 数生成代码里的 kernel；`e2e_table.py` 从这些输出排成本章的表，带 `--doc` 时逐格对照本文。结果在 `server-results/benchmark/rmsnorm_cann_replica/` 的 `20261208_e2e_01/`（未改动、回退改动后的运行）和 `20261208_e2e_02/`（装上改动的运行、冒烟测试、补丁）下。容器里是 `results/rmsnorm_cann_replica/` 下的同名目录，每个运行的生成代码在它的 `cache/inductor/` 下。

5.7 节用 `decomp_group_probe.py` 编译并比较三个分解公式，`compare_decomp_formulas.py` 在不编译时直接比较公式，`inspect_decomp_graph.sh` 导出追踪图和 kernel 的归约部分。结果在 `server-results/benchmark/rmsnorm_cann_replica/20261208_decomp_group_01/`：`probe.ssh.log` 是编译比较（Q/K norm 完整，宽行在 Dynamo 重编译上限处停止），`formula_compare.log` 是不编译的公式比较。生成代码在同目录的 `inductor_cache/` 下。

| 文件 | 内容 | 用在 |
|---|---|---|
| `20261208_e2e_02/smoke_02b.ssh.log` | 冒烟测试的输出 | 7.2 |
| `20261208_e2e_01/_summary/*.json`、`20261208_e2e_02/_summary/*.json` | 五个端到端运行的汇总，`e2e_summarize.py` 的输出 | 7.3、7.4 |
| `20261208_e2e_02/_kernel_counts.txt` | 五个运行生成的模块和 kernel 计数，`inspect_e2e_kernels.sh` 的输出 | 7.3、7.5 |
| `20261208_e2e_01/*.ssh.log`、`20261208_e2e_02/*.ssh.log` | 五个端到端运行和冒烟测试的完整输出，内容与容器里结果目录下的 `<运行名>.driver.log` 相同，多 `E2E_START`、`E2E_END` 两行 | 7.5 |
| `20261208_e2e_02/te_rms_norm_lowering.patch` | 试验改动的补丁；代码在分支 `hanya/feature/rmsnorm-cann-replica-1208`（提交 `596b2fb2c2`） | 7.1 |
| `20261208_decomp_group_01/probe.ssh.log` | 普通算子重写分解后的编译比较，Q/K norm 完整 | 5.7 |
| `20261208_decomp_group_01/formula_compare.log` | 不编译时直接比较现有公式、分组公式和牛顿迭代公式 | 5.7 |
