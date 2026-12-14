# NormQuant 融合算子：来源、开关与数值差异

> 环境：a5-25 容器 `inductor_214build_z00896543_20261120_1546`，Ascend A5，torch 2.13.0，torch_npu 2.13.0.post1+git6efa6d0，vLLM 0.33.0，vllm-ascend 工作区在提交 `0e82ba342`（2026-11-23）。
>
> 状态（2026-12-07）：本文只做分析，没有修改任何产品代码。文中用到的单测 `test_numerical_parity.py` 和它的测试输入文件还没有加入 git。
>
> 相关记录：[20261125_14模型精度最小修改验证](20261125_14模型精度最小修改验证.md) 3.3 节和第 4 节记录了 NormQuant 在 14 个模型上的消融结果；[20261203_RMSNorm精度问题全景总结](20261203_RMSNorm精度问题全景总结.md) 记录了不带残差的 `npu_rms_norm` 分解带来的差异。本文的结论与前一份文档 3.3 节、第 4 节一致，补充的是融合算子在两条路径上的来源、开关的作用范围和数值差异的成因。

## 1. 结论

| 问题 | 结论 |
|---|---|
| 融合算子从哪里来 | vllm-ascend 的 `AddRMSNormQuantFusionPass` 在图里找到“归一化后面紧跟量化”的位置，把这两个节点换成 CANN 里现成的一个融合算子 |
| 哪些路径有这个融合 | default 和 Inductor 都有，用的是同一个 pass、同一个融合算子，只是入口不同；eager 没有 |
| 怎么关 | `--additional-config '{"ascend_compilation_config": {"fuse_norm_quant": false}}'`，默认是开的 |
| 关掉之后 | 归一化和量化保持为两个独立的 CANN 算子调用，和 eager 相同；没有别的 pass 会再把这两步合起来 |
| 和 eager 的差异 | 融合算子对没有舍入到 bf16 的 fp32 数值直接量化，静态量化还用除法代替乘倒数，所以有少量元素和 eager 差 1 个 INT8 步 |
| 舍入能不能用开关控制 | 不能。融合算子的参数表里没有“先舍入到 bf16 再量化”这一项 |

## 2. 这一步是什么

### 2.1 在模型里的位置

W8A8 量化模型里，每个线性层用 INT8 做矩阵乘法。线性层的输入是 bf16 的激活值，进矩阵乘法之前必须先变成 INT8。紧挨在线性层前面的是这一层的归一化，所以模型代码里每个线性层的入口处连着两个操作。

**第一步，归一化。** 输入是这一层的输入 x 和残差 r。先算 s = x + r（s 作为新的残差往下传），再算 y = s ÷ sqrt(mean(s²) + ε) × weight。y 是 bf16 张量。

**第二步，量化。** 输入是 y，输出是 INT8 张量 q。

- 静态量化：q = round(y × (1/scale) + offset)。scale 和 offset 是每个通道事先存好的常数。
- 动态量化：先对每一行算 scale = max|y| ÷ 127，再算 q = round(y ÷ scale)。

### 2.2 eager 怎么执行

eager 指的是 `enforce_eager=True`，模型代码原样执行，不编译。两步是两个独立的 CANN 算子，第一个算子把 y 以 bf16 写进显存，第二个算子读 y 做量化。

归一化用哪个算子由归一化的类型决定，见 `vllm_ascend/ops/layernorm.py`：

| 类型 | 代码位置 | 算子 |
|---|---|---|
| 普通 RMSNorm，自定义算子开启 | 90 行 | `_C_ascend.npu_add_rms_norm_bias` |
| 普通 RMSNorm，自定义算子关闭 | 96 行 | `torch_npu.npu_add_rms_norm` |
| Gemma 写法的 RMSNorm | 117 行 | `torch_npu.npu_add_rms_norm` |

量化算子在两个量化方法里：

- 动态：`torch_npu.npu_dynamic_quant(x, dst_type=self.act_quant_type)`，`vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py` 117 行。
- 静态：`torch.ops.vllm.quantize(x, scale, scale_reciprocal, offset)`，`vllm_ascend/quantization/methods/w8a8/w8a8_static.py` 115 行。这个算子的实现在 `vllm_ascend/ops/register_custom_ops.py` 214 至 217 行，就是一行 `torch_npu.npu_quantize(in_tensor, input_scale_reciprocal, input_offset, torch.qint8, -1, False)`。

## 3. 融合算子从哪里来

### 3.1 融合 pass 做了什么

融合 pass 是 `vllm_ascend/compilation/passes/norm_quant_fusion_pass.py` 里的 `AddRMSNormQuantFusionPass`（598 行）。它为几种不同的图模式各注册一条匹配规则，匹配成功就把两个节点换成一个融合算子：

| 模式类 | 代码位置 | 换成的算子 | 换入的调用在 |
|---|---|---|---|
| `AddRMSNormQuantPattern` | 48 行 | `npu_add_rms_norm_quant` | 98 行 |
| `AddRMSNormQuantPatternWithBias` | 108 行 | `npu_add_rms_norm_quant` | 161 行 |
| `AddRMSNormDynamicQuantPattern` | 171 行 | `npu_add_rms_norm_dynamic_quant` | 207 行 |
| 不带偏置的动态模式 | 219 行 | `npu_add_rms_norm_dynamic_quant` | 257 行 |
| 带偏置的动态模式 | 274 行 | `npu_add_rms_norm_dynamic_quant` | 323 行 |
| 中间夹了 view 的动态模式 | 370 行 | `npu_add_rms_norm_dynamic_quant` | 414 行 |
| MX 的两种模式 | 490、537 行 | `npu_add_rms_norm_dynamic_mx_quant`、`npu_rms_norm_dynamic_mx_quant` | — |

以 161 行的静态模式为例，替换后的调用是：

```python
output = torch.ops.npu.npu_add_rms_norm_quant(
    rms_norm_input, residual, rms_norm_weight, scale, offset, epsilon=self.eps, beta=bias
)
```

它没有传 `div_mode`，所以融合算子用默认的除法模式。这一点和 5.1 节的差异直接相关。

### 3.2 default 和 Inductor 是怎么跑到这个 pass 的

两条路径注册的是同一个类，传的参数也相同。不同的是调用它的入口。

| | default | Inductor |
|---|---|---|
| 编译入口 | vllm-ascend 自己的 `AscendCompiler` | PyTorch Inductor |
| 注册这个 pass 的管理器 | `GraphFusionPassManager` | `AscendPostGradPassManager` |
| 管理器里的注册位置 | `compilation/graph_fusion_pass_manager.py` 59 至 67 行 | `compilation/ascend_post_grad_pass_manager.py` 208 至 212 行 |
| 挂在编译配置的哪个键下 | `graph_fusion_manager` | `post_grad_custom_post_pass` |

**default 路径的调用链：**

1. vLLM 调用平台指定的编译后端：`self.compiler.compile(...)`，在 `vllm/compilation/backends.py` 372 行。
2. vllm-ascend 的平台把这个后端指定为 `AscendCompiler`，见 `vllm_ascend/platform.py` 266 至 272 行。那里的注释写明，换掉默认后端的目的就是为了能运行图融合。
3. `AscendCompiler` 用 `fusion_pass_compile` 编译（`compilation/compiler_interface.py` 50 行）。它在内部编译函数里取出融合 pass 管理器并执行，见 58 至 59 行：

   ```python
   current_pass_manager = compiler_config[COMPILATION_PASS_KEY]
   graph = current_pass_manager(graph)
   ```

4. 这里的管理器是 `GraphFusionPassManager`（`compilation/graph_fusion_pass_manager.py` 28 行）。它的 `configure` 在 `fuse_norm_quant` 为真并且硬件支持时，把 `AddRMSNormQuantFusionPass` 加进来（59 至 67 行）。

**Inductor 路径的调用链：** 平台给 Inductor 路径返回的键是 `post_grad_custom_post_pass`（`platform.py` 167 行），管理器换成 `AscendPostGradPassManager`（`ascend_post_grad_pass_manager.py` 145 行）。它在 208 至 212 行按 `fuse_norm_quant` 加入同一个 pass。167 行的注释说明这个管理器的条件和管理顺序是照着 default 那边写的。

两条路径上的 pass 管理器都由 vLLM 在 `configure_post_pass` 里放进编译配置（`backends.py` 962 至 999 行）。

### 3.3 证据

**日志。** default 运行的日志里有一行 `[compiler_interface.py:286] AscendCompiler hash factors: {...}`，说明它用的是 `AscendCompiler`；Inductor 和 eager 的日志里没有这一行。default 的日志里还有 vllm-ascend 融合 pass 在配置阶段留下的输出，例如 `qknorm_rope_fusion_pass.py:362` 那一条（内容是 q/k 归一化加 RoPE 的融合因硬件没有对应核函数而未启用），说明 default 运行确实经过了这套融合 pass。

**输出对比。** 模型是 Qwen3.8-27B-W8A8（动态 int8 量化），8 条提示词，每条生成 128 个 token，逐个比较输出 token 的编号：

| 对比 | 结果 |
|---|---|
| default 对 Inductor（开关开） | 8 条全部相同 |
| eager 对 Inductor（开关关） | 8 条全部相同 |
| default 对 eager | 8 条都不同。分歧位置（从 0 开始编号）分别是 3、51、47、21、1、29、2、69 |

两次 Inductor 运行都带着“sigmoid 中间舍入”和“原生 RMSNorm”两项设置，所以它们和 eager 之间只剩 NormQuant 这一处差异（这两项的作用见 [20261125_14模型精度最小修改验证](20261125_14模型精度最小修改验证.md) 第 4 节）。default 和开着开关的 Inductor 完全一致，说明 default 执行的是同样的融合算子。

## 4. 开关

### 4.1 怎么设置

开关是 vllm-ascend 的编译配置项 `fuse_norm_quant`，定义在 `vllm_ascend/ascend_config.py` 142 行，默认 `True`。它不是环境变量，设置方法是：

```
--additional-config '{"ascend_compilation_config": {"fuse_norm_quant": false}}'
```

管理器读的是校验后的配置对象（`graph_fusion_pass_manager.py` 52 至 59 行），所以 JSON 里的 `false` 会被当成布尔值处理。

作用范围是整个 NormQuant 融合：静态 int8、动态 int8、MX 三类模式一起关，没有按量化类型分开的开关。

两条路径都读这个开关。Inductor 路径关掉后的效果有生成代码为证（4.2 节）。default 路径的效果只有代码依据：`GraphFusionPassManager.configure` 在开关为假时不注册这个 pass。没有实际用关掉的开关跑过 default。

### 4.2 关掉之后生成代码变成什么样

**为什么做这个对比。** 确认开关在 Inductor 路径上确实去掉了融合算子，并且去掉以后归一化和量化回到了两个独立的调用。

**怎么做。** 取 Qwen3.8-27B-W8A8 的两次 Inductor 运行，除这个开关外其他设置相同。用 Python 统计生成的 Python 代码里各算子的调用次数：去掉注释行，内容相同的文件只算一次。

| 算子 | 开关开 | 开关关 |
|---|---:|---:|
| `npu_add_rms_norm_dynamic_quant`（融合） | 30 | 0 |
| `npu_add_rms_norm`（不融合的归一化） | 163 | 187 |
| `npu_dynamic_quant`（不融合的量化） | 424 | 448 |

其他模型的融合算子数量：

| 模型 | 量化类型 | 开关开 | 开关关 |
|---|---|---:|---:|
| Qwen3-0.6B-W8A8 | 静态 int8 | 21 | 0 |
| Qwen3-8B-W8A8 | 静态 int8 | 27 | 0 |
| Qwen3-30B-A3B-W8A8 | 静态 int8 | 470 | 0 |
| Qwen3.6-35B-A3B-W8A8 | 动态 int8 | 50 | 0 |

**结果说明什么。** 开关关掉后融合算子为 0，归一化和量化各自成为独立的调用。

**局限。** 数量不是一一对应：27B-W8A8 有 30 处融合，关掉后不融合的调用各只多 24 处。说明这个开关还改变了别的编译结果，原因没有查。静态模型的“开”取自 11 月 22 日性能矩阵的运行（`matrix_20261122_01`），“关”取自 12 月 2 日的另一组运行（`static_w8a8_retest_20261202`），两组运行的其他设置不完全相同。

### 4.3 关掉之后剩下的融合

**为什么做这个检查。** 确认没有别的 pass 接着把归一化和量化合起来。

**怎么做。** 在开关关掉的 27B-W8A8 生成代码里，列出名字含 norm 或 quant 的全部算子和 Triton 核函数；同时读 Inductor 路径的 pass 管理器，列出它注册的全部 pass。

Inductor 路径上一共注册四个 pass（`ascend_post_grad_pass_manager.py` 208 至 246 行）：

| pass | 融合的是什么 | 涉及量化吗 |
|---|---|---|
| `AddRMSNormQuantFusionPass` | 归一化 + 量化 | 是，由 `fuse_norm_quant` 控制 |
| `QKNormRopeFusionPass` | q/k 归一化 + RoPE + v 的归一化 | 否，由 `fuse_qknorm_rope` 控制 |
| `MulsAddFusionPass` | 乘法 + 加法 | 否 |
| torch_npu 的类型转换消除 pass | 去掉多余的数据类型转换 | 否 |

开关关掉后，27B-W8A8 生成代码里名字含 norm 或 quant 的核函数有这些：

| 核函数 | 数量 | 内容 |
|---|---:|---|
| `vllm.triton_split_qkv_rmsnorm_mrope` | 24 | 拆分 q、k、v，q/k 归一化，RoPE。这是模型代码直接调用的一个 Triton 融合算子，定义在 `vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py`，由 `vllm_ascend/patch/worker/patch_qwen3_5.py` 140 行调用。它不是融合 pass 产生的，也不含量化 |
| `triton_unk_fused_add_npu_add_rms_norm_1` | 6 | 一个加法和后面的归一化调用放在同一组 |
| `triton_unk_fused_add_npu_rms_norm_0` | 2 | 同上 |
| `triton_unk_fused_mul_npu_dynamic_quant_sigmoid_view_0` | 3 | sigmoid、乘法、view 这几个点算子和后面的量化调用放在同一组 |

后三类是 Inductor 的普通点算子分组：它把相邻的小算子和外部算子调用编进同一个包装函数，但归一化和量化本身仍是两个算子，中间照样有 bf16 结果。

vllm-ascend 其余的 pass 文件里，和量化有关的只有 `mm_reduce_scatter_fusion_pass.py`，其中出现的只是 `vllm.unquantized_gemm` 这个算子名（29、130、196、247 行），和归一化无关。torch_npu 的 Inductor 后端（`pytorch/torch_npu/_inductor/`）里没有归一化加量化的融合：在整个目录下按 `rmsnorm.*quant`、`rms_norm.*quant`、`normquant` 等写法不区分大小写搜索，没有命中任何文件。

### 4.4 为什么 Inductor 自己不会把这两步合起来

Inductor 只能为它自己能生成代码的算子写核函数，也就是有分解或者有 Triton 实现的算子。对没有分解的算子，它只能原样调用 CANN 的实现。两个只能原样调用的算子，Inductor 没有办法合成一个。

`npu_add_rms_norm`、`npu_dynamic_quant`、`npu_quantize` 在 torch_npu 的 Inductor 后端里都没有分解：在整个 `pytorch/torch_npu/_inductor/` 目录下按算子名搜索，没有任何文件提到它们。分解表 `decomposition.py` 里和归一化有关的只有 `npu_rms_norm` 及其反向（1004 至 1005 行）。所以开关关掉后，生成代码里是这样两行各自独立的调用：

```python
buf7 = torch.ops.npu.npu_add_rms_norm.default(buf5, arg6_1, buf6, epsilon=1e-06)
buf1 = torch.ops.npu.npu_dynamic_quant.default(buf0, smooth_scales=None, group_index=None, dst_type=1, quant_mode='pertoken', dst_type_max=0.0)
```

有一个对比能说明“只分解一半”也不行：不带残差的 `npu_rms_norm` 是有分解的（同文件 981 至 990 行），Inductor 会把它生成 Triton 核函数，并和周围的 split、view 融合，生成代码里能看到 `triton_unk_fused_npu_rms_norm_split_with_sizes_view_*` 这样的核函数。但它后面的量化仍然是独立的一行调用，因为量化那一侧同样没有分解。

如果把归一化和量化两边都分解，Inductor 确实能把它们合进一个 Triton 核函数。但那等于用 Triton 重新实现量化，数值不保证和 CANN 一致。`npu_rms_norm` 的分解就是例子，它和 CANN 原生算子有少量元素差 1 位，见 [20261203_RMSNorm精度问题全景总结](20261203_RMSNorm精度问题全景总结.md)。

vllm-ascend 的融合 pass 走的是另一条路：它不让 Inductor 去融合，而是直接把两个节点换成 CANN 里现成的第三个算子。对 Inductor 来说，这只是从一个原样调用的算子变成另一个。

### 4.5 子开关 `fuse_norm_quant_dynamic`

`ascend_config.py` 153 行还有 `fuse_norm_quant_dynamic`，默认 `False`。它不是动态融合的总开关，只控制一种模式：归一化和量化之间夹了一个 view 的动态量化（`AddRMSNormDynamicQuantPatternWithNoneBiasView`，`norm_quant_fusion_pass.py` 370 行，注册在 654 至 655 行）。普通的动态融合（171、219、274 行的三种模式）不受它控制，默认就注册。

这个子开关旁边的注释（145 至 152 行）写的原因是：融合后的核函数和 eager 的两步不是逐 token 相同的。

### 4.6 启动日志里有两个同名的开关

判断一次运行的开关状态时要注意，日志里有两处 `fuse_norm_quant`：

| 出现位置 | 属于谁 | Inductor 路径上的值 |
|---|---|---|
| `core.py:139` 那行引擎配置 | vLLM 上游 `pass_config` 的同名字段 | vllm-ascend 把它固定成 `False`，见 `platform.py` 114 行起的 `_INDUCTOR_TRACK_PASS_FLAGS_OFF` |
| `non-default args` 行里的 `additional_config` | vllm-ascend 的 `ascend_compilation_config` | 默认 `True`，只有显式传了才会出现在这一行 |

要看的是第二处。

## 5. 融合算子和两步的数值差异

### 5.1 来源一：除法和乘倒数（只在静态量化）

eager 算的是 y × (1/scale)，其中 1/scale 在 Qwen3-0.6B-W8A8 的测试输入里以 bf16 存储，只有 8 位有效数字，和真正的倒数相差最多约 0.4%。融合算子默认算的是 y ÷ scale，没有这个误差。两种算法相差约 0.4%，会让一批落在量化格点中点附近的数值落到相邻格点。

这个差别在代码里有记录：`vllm_ascend/ops/register_custom_ops.py` 208 至 213 行的注释写明，`npu_quantize` 用的是乘倒数模式，`npu_add_rms_norm_quant` 用的是除法模式。

融合算子有一个参数 `div_mode`，设成 `False` 就按乘倒数计算。实测把它设成 `False` 并把倒数作为 scale 传入后，静态 prefill 测试输入上和两步的差异从 70 个元素降到 42 个元素。要用它需要改融合 pass 的替换函数，因为现在没有传这个参数（3.1 节）。

### 5.2 来源二：量化之前少一次舍入（两种量化都有）

eager 在量化之前有一次“把归一化结果舍入到 bf16”，融合算子没有这一步，直接拿 fp32 的归一化结果量化。量化是把数值吸附到最近的格点上，离格点中点很近的数值会因为这点差别落到相邻格点。

**为什么做这个检查。** 确认融合算子内部量化的是哪个数值。

**怎么做。** 用归一化算子返回的 `rstd` 手算出没有舍入的 fp32 归一化结果 v = (x+r)·rstd·weight，分别对 v 和对 bf16 结果做量化，再和融合算子的输出比较。

- 静态量化用 Qwen3-0.6B-W8A8 第 0 层的测试输入（hidden 1024）。融合算子设成 `div_mode=False` 并把倒数作为 scale 传入，以排除 5.1 节的差别。量化直接用 `npu_quantize` 做。
- 动态量化用 Qwen3.8-27B-W8A8 的测试输入（hidden 5120）。量化按 q = round(v ÷ scale) 用 torch 的 round 和 clamp 计算，scale 用融合算子自己返回的 scale。

| 比较 | 静态 prefill [5,1024] | 静态 decode [1,1024] | 动态 prefill [5,5120] | 动态 decode [1,5120] |
|---|---:|---:|---:|---:|
| v 舍入到 bf16，和归一化算子的输出比 | 0/5120 | 0/1024 | 未测 | 未测 |
| 融合算子的 INT8，和对 v 量化比 | 0/5120 | 0/1024 | 0/25600 | 0/5120 |
| 融合算子的 INT8，和对 bf16 结果量化比 | 42/5120 | 7/1024 | 44/25600 | 4/5120 |

表中数字是“不同的元素数 / 总元素数”。

动态量化的 scale 每一行一个，比较结果：

| 比较 | prefill（5 行） | decode（1 行） |
|---|---:|---:|
| 两步的 scale，对 bf16 结果每行最大值 ÷ 127 | 0/5 | 0/1 |
| 融合算子的 scale，对 v 每行最大值 ÷ 127 | 3/5，最大差 1.2e-7 | 0/1 |
| 融合算子的 scale，对 bf16 结果每行最大值 ÷ 127 | 5/5，最大差 6.87e-4 | 1/1 |
| 融合算子的 scale，对两步的 scale | 5/5，最大差 6.87e-4 | 1/1，最大差 1.80e-3 |

第一行说明两步的 scale 就是 bf16 结果每行的最大值 ÷ 127。第二行里融合算子的 scale 和“v 每行最大值 ÷ 127”有 3 行差 1 个 fp32 位，推测来自乘法顺序。第三行和第一行对照，说明融合算子的 scale 不是从 bf16 结果算出来的。

**结果说明什么。** 融合算子的输出和“对未舍入的 fp32 结果直接量化”逐位相同，和“先舍入到 bf16 再量化”差少量元素。两步的 scale 取自 bf16 结果，融合算子的 scale 取自 fp32 结果。

### 5.3 默认模式下的差异数量

单测 `inductor-meta-worktree/pytorch/test/_inductor/triton_experimental/test_numerical_parity.py` 用真实模型运行时抓到的输入，直接比较两步和融合算子。阈值是 atol=rtol=1e-3。

| 量化类型 | 输入 | INT8 不同的元素 | 最大差 | scale 的差 | 反量化最大差 | residual |
|---|---|---:|---:|---:|---:|---|
| 静态 | prefill [5,1024] | 70/5120 | 1 步 | — | 0.0598 | 相同 |
| 静态 | decode [1,1024] | 8/1024 | 1 步 | — | 0.0598 | 相同 |
| 动态 | prefill [5,5120] | 68/25600 | 1 步 | 5/5 不同，最大 6.87e-4 | 0.83 | 相同 |
| 动态 | decode [1,5120] | 4/5120 | 1 步 | 1.80e-3 | 0.71 | 相同 |

静态的反量化最大差 0.0598 正好是最大的那个通道的 scale，也就是一个量化步长。

### 5.4 舍入没有开关可以控制

两个融合算子的完整参数表：

| 算子 | 参数 |
|---|---|
| `npu_add_rms_norm_quant` | scale、zero_point、beta、第二个 scale 和 zero_point、axis、epsilon、`div_mode`、dst_type |
| `npu_add_rms_norm_dynamic_quant` | smooth_scale（两个）、beta、epsilon、output_mask、y_dtype |

两边都没有“先把归一化结果舍入到 bf16 再量化”这一项。vllm-ascend 的 `envs.py` 里也没有相关的环境变量。CANN 内部有没有影响这个核函数行为的环境变量，没有查到，需要问 aclnn 的文档或 CANN 团队。

## 6. 和 eager 的区别，以及和 `emulate_precision_casts` 的关系

三种路径下这一步的执行方式：

| 路径 | 归一化 + 量化 | 和 eager 比 |
|---|---|---|
| eager | 两个独立算子，中间有 bf16 结果 | — |
| default | 融合算子 | 有 NormQuant 差异 |
| Inductor，开关开 | 融合算子 | 有 NormQuant 差异 |
| Inductor 或 default，开关关 | 两个独立算子 | 这一步相同 |

这里的差异不是“eager 对 CANN”。eager 在 NPU 上执行的也是 CANN 算子。准确的说法是：CANN 的两个独立算子对 CANN 的一个融合算子，两者不是逐位等价的。差异出在融合算子的实现里（CANN 侧），而用融合算子替换两步这个决定是 vllm-ascend 的融合 pass 做出的，PyTorch Inductor 只是调用它。

NormQuant 不受 Inductor 的 `emulate_precision_casts` 开关影响。那个开关只改变 Inductor 自己生成的 Triton 核函数；NormQuant 的两个单测不经过 `torch.compile`，融合算子也是 Inductor 原样调用的算子。三个精度问题里只有 sigmoid 受那个开关影响。

## 7. 修复分别归谁

| 差异的来源 | 能在哪里修 | 办法 |
|---|---|---|
| 除法对乘倒数（静态） | vllm-ascend | 融合 pass 的替换函数里传 `div_mode=False`，并把倒数作为 scale 传入。一处参数改动，融合保留，差异从 70 个元素降到 42 个 |
| 量化前少一次舍入（两种都有） | CANN | 融合算子要和它替换的两个算子逐位一致，就得在量化前把归一化结果舍入到 bf16。算子没有参数能做到这一点，vllm-ascend 侧改不了。5.3 节的两个单测可以直接作为最小复现 |

在 CANN 修改核函数之前，这个融合和 eager 之间始终有 1 个 INT8 步的差异。vllm-ascend 能选的是用不用它；不用就是关掉 `fuse_norm_quant`，代价是每个位置多一次核函数启动。

## 8. 核对时容易看错的地方

**default 的编译缓存里那份图不是融合之后的。** `computation_graph.py` 是 vLLM 作为缓存产物保存的图（`backends.py` 1292 行），在调用编译后端之前导出。融合 pass 是在编译后端内部才运行的（`compiler_interface.py` 58 至 59 行）。所以这个文件里只有不融合的 `npu_add_rms_norm` 和量化调用，不能用它判断 default 有没有融合。default 的 AOT 缓存目录是空的，没有留存融合之后的图。判断 default 是否融合，要看 3.3 节的日志和输出对比。

**日志里有两个同名的开关。** 见 4.6 节。

**数生成代码里的算子调用的方法。** 同一个算子在生成代码里有 `torch.ops.npu.xxx.default(...)` 和 `extern_kernels.xxx(...)` 两种写法，用带括号的关键词去搜会漏掉前一种。注释行里也有算子名。同一个模块会存成 `output_code.py` 和一个哈希文件名的文件各一份，内容相同。本文的数字都是用 Python 统计的：去掉注释行，按文件内容去重。

**算子语义。** `npu_add_rms_norm(x, r)` 是先把 x 和 r 相加，再对和做归一化。返回三个值：归一化结果、`rstd`、新的残差。`rstd = 1/sqrt(mean((x+r)²) + ε)`。输入不会被原地修改。动态量化的 scale 是每一行的最大值除以 127。

## 9. 数据来源

| 内容 | 位置 |
|---|---|
| 四个单测和测试输入 | `inductor-meta-worktree/pytorch/test/_inductor/triton_experimental/test_numerical_parity.py`，输入在同目录 `fixtures/numerical_parity/` |
| 算子层面的探测脚本和日志 | `server-results/inductor-pr-precision/normquant_static_ut_20261203/`，本地副本；服务器在 `results/normquant_static_ut_20261203/` |
| 27B-W8A8 的输出对比（3.3 节） | 服务器 `results/minfix_20261125_01/qwen38_w8a8_128/`，各运行目录下的 `acc_track.jsonl` |
| 开关前后的生成代码（4.2 节） | 同上，`sigmoid_native_rms_gpu90/cache/inductor` 和 `sigmoid_native_rms_no_norm_quant_gpu90/cache/inductor` |
| 静态模型关掉开关后的生成代码 | 服务器 `results/static_w8a8_retest_20261202/` |
| 静态模型开关开着的生成代码 | 服务器 `results/matrix_20261122_01/` |
| 35B-A3B-W8A8 开关前后的生成代码 | 服务器 `results/minfix_20261125_01/` 下的消融运行目录 |
