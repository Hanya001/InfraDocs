# torch_npu rsplit 两阶段规约在动态形状下的错误

> 环境：shengteng116，Ascend 910B3，CANN 9.3.0-beta.1，torch 2.13.0，torch_npu 2.13.0.post1（提交 `ddd0c9fb`），Triton 3.6.0，Inductor 后端 `triton_experimental`。
>
> 发现经过：做《图解PyTorch编译器-NPU复现实验》第 3 章的动态形状实验时，`torch.compile` 默认设置下 11 种行数只编译 2 次，编译次数完全正常，但除了编译时的示例行数，其余行数的输出全部错误。本文记录定位过程、根因、影响范围和绕开方法；Dynamo 动态策略本身的知识仍在那份笔记的第 3 章。

## 1. 结论

torch_npu 生成 rsplit 两阶段规约的第二阶段（combine kernel）时，把编译那一刻的示例行数当作常数写进了 kernel。静态编译时这个常数恰好等于真实行数，所以没问题；动态形状下行数一变，第二阶段仍按旧行数读写工作区，结果全错。

这是一个代码生成错误，位置在 `_npu_emit_rsplit_combine`，与 Dynamo 的 Guard、动态策略无关。当前环境的绕开方法是 `rsplit_outer=False`，让规约退回单阶段融合 kernel。

## 2. 现象

函数仍是第 1 章的 `relu(x @ y + 1).sum(dim=1)`，x 为 `[行数, 1024]`、y 为 `[1024, 4096]`，依次输入 4096、2048、1024、512、256、128、64、32、16、8、8192 行，每次与 eager 结果比较。

默认设置（`dynamic=None`，rsplit 开启）的结果：

| 行数 | 耗时 | 累计编译图数 | 最大绝对误差 | 错误元素数 |
|---:|---:|---:|---:|---:|
| 4096 | 28.68 s | 1 | 0.0078 | 0 |
| 2048 | 9.23 s | 2 | 0.0078 | 0 |
| 1024 | 0.73 ms | 2 | 4561.57 | 1024 / 1024 |
| 512 | 0.54 ms | 2 | 6983.06 | 512 / 512 |
| 256 | 0.42 ms | 2 | 6511.41 | 256 / 256 |
| 128 | 0.40 ms | 2 | 59930.38 | 128 / 128 |
| 64 | 0.39 ms | 2 | 69379.87 | 64 / 64 |
| 32 | 0.39 ms | 2 | 58337.57 | 32 / 32 |
| 16 | 0.39 ms | 2 | 55852.16 | 16 / 16 |
| 8 | 0.39 ms | 2 | 4379.82 | 8 / 8 |
| 8192 | 12.02 ms | 2 | 48661.79 | 8191 / 8192 |

错误元素数等于全部元素，误差几千到九万，不是浮点精度问题。结果文件：[auto_rsplit_on](../../server-results/npu-compiler-notes/20261201_shengteng116/ch03_dyn_recheck_auto_rsplit_on/result.json)。

表中 4096 行正确，只是因为它在动态版本出现之前被调用。补一组 4096 → 2048 → 4096 → 1024 → 4096 的调用（[结果](../../server-results/npu-compiler-notes/20261201_shengteng116/ch03_dyn_recheck_revisit/result.json)）：第二次输入 4096 的最大绝对误差 7514.95，第三次 61747.43，编译图数始终是 2，没有重编译。也就是说，动态版本一旦生成，除了它的示例行数 2048，其余任何行数都错，连第一次编译过的 4096 也包括在内。

## 3. 生成代码对比

看动态版本的 [output_code.py](../../server-results/npu-compiler-notes/20261201_shengteng116/ch03_dyn_recheck_auto_rsplit_on/debug/torch_compile_debug/run_2026_12_01_15_18_14_396654-pid_1101511/torchinductor/model__1_inference_1.1/output_code.py)。wrapper 里行数 `s77` 正确地传进了缓冲区分配和第一阶段，第二阶段传的却是常数 2048：

```python
buf1 = empty_strided_npu((s77, ), (1, ), torch.float32)
workspace_0 = empty_strided_npu((40*s77, ), (1, ), torch.float32)
triton_unk_fused_add_relu_sum_0.run(buf0, buf1, workspace_0, s77, triton_unk_fused_add_relu_sum_0_x0numel, 4096, stream=raw_stream0)
triton_unk_fused_add_relu_sum_1.run(workspace_0, buf1, 2048, 40, stream=raw_stream0)
```

第二阶段 kernel 内部也把 2048 写成了常数（同一文件第 158、159、178 行）：

```python
xnumel = 2048                       # 覆盖了传进来的运行时参数
x0numel : tl.constexpr = 2048
tmp0 = tl.load(in_ptr0 + (x0 + 2048*r0_index), ...)   # 读工作区的步长
```

第一阶段的 store 则用的是运行时的行数（第 117 行）：

```python
tl.store(ws_ptr + (rsplit_id * (x0numel)) + (x0), tmp6, x0mask)
```

写死的数就是编译时的示例行数：`dynamic=True` 加关闭 duck sizing 的那组只在 4096 行时编译过，[同样三处](../../server-results/npu-compiler-notes/20261201_shengteng116/ch03_dyn_recheck_explicit_rsplit_on/debug/torch_compile_debug/run_2026_12_01_15_23_37_541139-pid_1139244/torchinductor/model__0_inference_0.0/output_code.py)（第 157、158、177 行）就变成了 4096。

## 4. 为什么一定错

两阶段规约的工作区布局是“第 c 个核的部分和放在 `ws[c × 行数 + x]`”。第一阶段按真实行数 `s77` 写，第二阶段按写死的行数读：

```text
行数 1024（示例 2048）
  工作区总长 40 × 1024 = 40960，每核占 1024 个
  第二阶段读偏移 x0 + 2048 × r，x0 取 0～2047，r 取 0～39
    r = 1 时读的是核 2、核 3 两行的数据，而不是核 1 的一行
    r = 39 时最大偏移 81919，超出工作区末尾 40960
  第二阶段写 2048 个输出，而 buf1 只有 1024 个

行数 8192（示例 2048）
  第二阶段只处理 x0 = 0～2047，输出第 2048～8191 个元素没有任何 kernel 写过
```

8192 行的探针证实了最后一点：调用前先释放 64 个填了 12345.0 的同尺寸缓冲区，让输出缓冲区有机会落在其中；调用后 `out[2048:]` 100% 仍是 12345.0。`dynamic=True` 加关闭 duck sizing 那组写死的是 4096，探针结果是 `out[2048:]` 里 66.67% 是 12345.0，正好等于 4096/6144。

越界读和越界写是从生成代码推出来的；本次没有崩溃，推测是分配器有对齐余量，这一点没有单独验证。

## 5. 对照实验：错在动态策略还是代码生成

把 rsplit 关掉（`torch_npu._inductor.triton_experimental.config.rsplit_outer = False`），其余不变，规约变成单个融合 kernel：

| `dynamic` | rsplit_outer | 编译次数 | 正确的形状 | 错误的形状 |
|---|---|---:|---|---|
| `None` | 开 | 2 | 4096、2048（仅动态版本生成前） | 其余 |
| `None` | 关 | 2 | 全部 11 种，最大差 0 | — |
| `True` | 开 | 2 | 4096、2048（仅动态版本生成前） | 其余 |
| `True` | 关 | 2 | 全部 11 种 | — |
| `True` + 关闭 duck sizing | 开 | 1 | 仅 4096 | 其余 10 种，含 2048 |
| `True` + 关闭 duck sizing | 关 | 1 | 全部 11 种 | — |
| `False` | 开 | 8 → eager | 全部 11 种 | — |
| `False` | 关 | 8 → eager | 全部 11 种 | — |

同样采用 `None` 或 `True`，关掉 rsplit 后 11 种形状全部正确，说明 Dynamo 选取和复用编译版本的逻辑没有问题；`True` + 关闭 duck sizing 更是 Dynamo 做到了理想状态（1 次编译覆盖 11 种形状）而 kernel 仍然错。错误只在 rsplit 开启且行数不等于示例值时出现。静态路径不受影响，因为静态编译时提示值恰好等于真实值。

关闭 rsplit 后生成的单阶段 kernel 把 `s77` 作为运行时参数传入（[output_code.py](../../server-results/npu-compiler-notes/20261201_shengteng116/ch03_dyn_recheck_auto_rsplit_off/debug/torch_compile_debug/run_2026_12_01_15_19_23_313951-pid_1106642/torchinductor/model__1_inference_1.1/output_code.py) 第 152 行）：

```python
triton_unk_fused_add_relu_sum_0.run(buf0, buf1, s77, triton_unk_fused_add_relu_sum_0_x0numel, 4096, stream=raw_stream0)
```

结果文件：[`None` 关](../../server-results/npu-compiler-notes/20261201_shengteng116/ch03_dyn_recheck_auto_rsplit_off/result.json)、[`True` 关](../../server-results/npu-compiler-notes/20261201_shengteng116/ch03_dyn_recheck_true_rsplit_off/result.json)、[`True` + 关 duck sizing 开](../../server-results/npu-compiler-notes/20261201_shengteng116/ch03_dyn_recheck_explicit_rsplit_on/result.json)、[`True` + 关 duck sizing 关](../../server-results/npu-compiler-notes/20261201_shengteng116/ch03_dyn_recheck_explicit_rsplit_off/result.json)、[`False` 开](../../server-results/npu-compiler-notes/20261201_shengteng116/ch03_dyn_recheck_false_rsplit_on/result.json)、[`False` 关](../../server-results/npu-compiler-notes/20261201_shengteng116/ch03_dyn_recheck_false_rsplit_off/result.json)。

## 6. 源码位置

torch_npu 2.13.0.post1（提交 `ddd0c9fb`）的 [codegen/triton.py](../../inductor-meta-worktree/pytorch/torch_npu/_inductor/triton_experimental/codegen/triton.py)：

| 行号 | 代码 | 问题 |
|---:|---|---|
| 6850 | `x_total_hint = V.graph.sizevars.optimization_hint(x_numel_expr)` | 把符号表达式 `s77` 换成整数提示值，即编译时的示例行数 |
| 6955 | `xnumel = {int(x_total_hint)}` | 写进 kernel 开头，覆盖运行时传入的 `xnumel` |
| 6956 | `x0numel : tl.constexpr = {int(x_total_hint)}` | 循环上界变成编译期常数 |
| 6969 | `tl.load(in_ptr0 + (x0 + {int(x_total_hint)}*r0_index), ...)` | 读工作区的步长变成常数 |
| 7027 | `combine_info["x_total_hint"],` | wrapper 调用传的也是这个常数 |

第 6844 行的注释写的是 "x_total as an int when static (the common case); else symbolic name"，但代码里没有“否则取符号名”的分支。决定何时启用两阶段的 `_npu_rsplit_outer_applicable`（第 6305 行起）也没有要求 x 方向必须是静态，所以动态形状同样会进入这条路径。工作区分配（第 5065～5086 行）和第一阶段用的是符号表达式，是正确的。

容器内安装的 torch_npu 与本地 worktree 是同一提交，以上行号两边一致。

## 7. 影响范围与绕开方法

- 触发条件：Inductor 后端为 `triton_experimental`，`rsplit_outer` 保持默认的 `True`，被规约的输出行数是符号（动态形状），且实际行数不等于编译时的示例行数。
- 静态编译（`dynamic=False`，或 `dynamic=None` 的第一次编译）不受影响。
- 后果：输出全错；行数小于示例值时还有越界读写（从生成代码推出）。
- 绕开：`rsplit_outer = False`。第 1 章的性能复测也说明，对本例 4096 行的形状，单阶段融合本来就比两阶段快。
- 修复方向（本次未验证）：一是让 combine kernel 使用运行时的 `xnumel` 参数，并在第 7027 行传入符号表达式而不是提示值；二是在 `_npu_rsplit_outer_applicable` 中加一条“x 方向为符号时返回 False”，让动态形状退回单阶段。

## 8. 结果与脚本

| 内容 | 位置 |
|---|---|
| 实验脚本 | [ch03_dynamic_recheck.py](../../server-scripts/benchmark-diagnosis/20261201_npu_compiler_notes/ch03_dynamic_recheck.py)、[ch03_dynamic_recheck_revisit.py](../../server-scripts/benchmark-diagnosis/20261201_npu_compiler_notes/ch03_dynamic_recheck_revisit.py) |
| 批处理 | [run_ch03_dyn_recheck.sh](../../server-scripts/benchmark-diagnosis/20261201_npu_compiler_notes/run_ch03_dyn_recheck.sh)（前 5 组），`false:off`、`explicit:off` 两组的批处理快照为结果目录 `scripts/run_ch03_dyn_recheck_off.sh` |
| 结果目录 | `server-results/npu-compiler-notes/20261201_shengteng116/ch03_dyn_recheck_*`，每个组合一个目录，含 `result.json`、`debug/`（生成代码）、缓存快照；`ch03_dyn_recheck_revisit` 为回头再输入 4096 的那组 |
| 运行状态 | `server-results/npu-compiler-notes/20261201_shengteng116/ch03_dyn_recheck_status.txt`，两批的组合名和起止时间 |
| 日志 | `server-results/npu-compiler-notes/20261201_shengteng116/logs/ch03_dyn_recheck_*.log`，重编译原因看其中的 `Recompiling function` 行 |
