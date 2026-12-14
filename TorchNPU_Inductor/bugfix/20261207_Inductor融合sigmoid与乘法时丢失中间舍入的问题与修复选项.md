# sigmoid 中间舍入：Inductor 融合丢掉的那次舍入，以及修复选项

> 环境：a5-25 容器 `inductor_214build_z00896543_20261120_1546`，Ascend A5，torch 2.13.0+cpu，triton 3.6.0，torch_npu 2.13.0.post1+gitddd0c9f，vLLM 0.33.0，vllm-ascend 工作区在提交 `0e82ba342`（2026-11-23）。
>
> 状态（2026-12-07）：本文只做分析，没有修改任何产品代码。文中用到的单测 `test_numerical_parity.py` 和它的测试输入文件还没有加入 git。两个修复选项只在单个算子层面验证过，没有在完整模型上验证，也没有测过性能。
>
> 相关记录：[20261125_14模型精度最小修改验证](20261125_14模型精度最小修改验证.md) 3.1 节记录了诊断用的舍入补丁，第 4 节和 5.3 节记录了它在模型上的消融结果。[20261203_RMSNorm精度问题全景总结](20261203_RMSNorm精度问题全景总结.md) 和 [20261207_NormQuant融合算子的来源、开关与数值差异](20261207_NormQuant融合算子的来源、开关与数值差异.md) 是另外两个精度问题的记录。本文和它们的结论一致，补充的是差异在代码里的成因、受影响的模型范围，以及几种修复选项各自验证到哪一步。

## 1. 结论

| 问题 | 结论 |
|---|---|
| 差异是什么 | Inductor 把 sigmoid 和后面的乘法合成一个 Triton 核函数，中间结果一直是 fp32，少了 sigmoid 的结果写回 bf16 的那次舍入 |
| 出现在哪 | 门控线性注意力（GDN）的输出门控 `attn_output * torch.sigmoid(gate)`，`vllm/model_executor/models/qwen3_next.py` 467 行 |
| 哪些模型有 | 生成代码里有这个核函数的 8 个模型：Qwen3.5-0.8B、Qwen3.8-27B 的三个版本、Qwen3.6-35B-A3B 的四个版本。另外 6 个模型的生成代码里没有 sigmoid |
| 差多少 | 单个位置上约 26% 的元素和 eager 差 1 个 bf16 位。prefill 输入最大差 0.5，decode 输入最大差 0.125 |
| 对模型输出的影响 | 不处理时，Qwen3.8-27B-W8A8 的 default 和 Inductor 生成的 8 条结果全部不同；处理之后 8 条完全相同，logprob 差值为 0 |
| 有没有现成的开关 | 有，Inductor 的 `emulate_precision_casts`。它对所有 bf16/fp16 的点算子生效，单测上逐位一致 |
| 能不能只对 sigmoid 生效 | 能。用自定义图 pass 只给 sigmoid 节点打标记，单测上逐位一致 |
| 用不了的写法 | 在模型代码里写显式的类型转换，Inductor 会把它优化掉，结果不变 |
| 还没验证的 | 两个选项在完整模型上的效果、对性能的影响；让 torch_npu 后端直接调原生 sigmoid 的做法 |

## 2. 这一步是什么

### 2.1 在模型里的位置

Qwen3.5、Qwen3.6、Qwen3.8 这一系列模型混用两种注意力层，其中线性注意力那一层在算完之后有一个输出门控。代码在 `vllm/model_executor/models/qwen3_next.py` 的 `Qwen3NextAttention` 类（280 行起）的 `forward` 里，465 至 469 行：

```python
attn_output = self.attn(q, k, v)
if gate is not None:
    attn_output = attn_output * torch.sigmoid(gate)
output, _ = self.o_proj(attn_output)
return output
```

Qwen3.5 的解码层直接继承这个实现，见 `vllm/model_executor/models/qwen3_5.py` 125 行的 `Qwen3_5DecoderLayer(Qwen3NextDecoderLayer)`。

这一步的输入是两个 bf16 张量：`attn_output`（线性注意力的输出）和 `gate`（门控）。输出是它们的逐元素组合 `attn_output * sigmoid(gate)`，类型仍是 bf16，接着送进 `o_proj`。

以 Qwen3.8-27B-W8A8 为例，这两个张量的宽度是 6144，等于 48 个 value 头乘以每头 128 维（模型配置里的 `linear_num_value_heads` 和 `linear_value_head_dim`）。它不是 hidden size，后者是 5120。

### 2.2 三种路径怎么执行

| 路径 | 这一步怎么执行 | 中间有没有 bf16 结果 |
|---|---|---|
| eager（`enforce_eager=True`） | 模型代码原样执行。sigmoid 是一个算子，乘法是另一个算子 | 有。sigmoid 把结果以 bf16 写进显存，乘法再读出来 |
| default | 不经过 Inductor 的点算子融合。依据是 4.3 节的输出对比 | 有 |
| Inductor | sigmoid 和乘法合成一个 Triton 核函数 | 没有。sigmoid 的结果只存在于核函数内部的 fp32 寄存器里 |

default 那一行只有输出对比作为依据，没有逐个核对 default 路径注册的全部 pass。

## 3. Inductor 是怎么把两步合成一步的

### 3.1 图上的节点

**怎么做。** 把 2.1 节的算式单独用 `torch.compile` 编译，后端指定为 torch_npu 的 `triton_experimental`，在 Inductor 的 post-grad 图上打印全部节点。

```text
arg0_1: 输入占位符，bf16
arg1_1: 输入占位符，bf16
sigmoid: aten.sigmoid.default，输出 bf16
mul: aten.mul.Tensor，输出 bf16
output: 输出
```

图上 sigmoid 和乘法是两个独立的节点，类型都是 bf16。到这里为止和 eager 是一样的。

### 3.2 生成的核函数

Inductor 在生成代码时把相邻的点算子节点合成一个核函数。下面是 Qwen3.8-27B 一次 Inductor 运行的生成代码里，这个核函数循环体的部分（省略了下标计算）：

```python
tmp0 = tl.load(in_ptr0 + (x0), x0mask).to(tl.float32)
tmp1 = tl.load(in_ptr1 + (x0), x0mask).to(tl.float32)
tmp2 = tl.sigmoid(tmp1)
tmp3 = tmp0 * tmp2
tl.store(out_ptr0 + (x0), tmp3, x0mask)
```

核函数名是 `triton_unk_fused_mul_sigmoid_view_0`，名字里的 `fused_mul_sigmoid_view` 表示它合并了乘法、sigmoid 和一个 view。四个步骤是：

1. 把两个 bf16 输入读进来，转成 fp32；
2. 在 fp32 里算 sigmoid；
3. 在 fp32 里做乘法；
4. 把结果写回 bf16。

全程只在做第 4 步时舍入一次。eager 的做法是 sigmoid 算完先写回 bf16（第一次舍入），乘法再读出来算，再写回 bf16（第二次舍入）。Inductor 少的是第一次。

### 3.3 舍入在 Inductor 的代码里由什么决定

Inductor 自己有一个开关 `emulate_precision_casts`，定义在 `torch/_inductor/config.py` 2996 行。它上方的注释（2988 至 2995 行）写明了这项行为：

> PyTorch eager computes bf16/fp16 by upcasting inputs to fp32 and downcasting after. When two low precision operators are fused together, Inductor will elide the downcast-upcast pairs (effectively a precision truncation) that would occur between these two operators.

也就是：eager 对 bf16/fp16 的做法是先转 fp32 计算、算完再转回去；两个低精度算子被融合时，Inductor 会去掉它们之间的“转回去再转过来”。这是 Inductor 的默认行为，和 NPU 后端无关。

这个开关在代码里分两处起作用。

**第一处，追踪时给节点打标记。** `torch/fx/experimental/proxy_tensor.py` 1078 至 1107 行的 `_maybe_record_pointwise_barrier`：

```python
if proxy_mode.decomp_layers or not proxy_mode.emulate_precision_casts:
    return
...
last_node.meta["low_precision_pointwise_barrier"] = True
```

开关打开时，输入或输出是 fp16/bf16 的算子节点都会被写上 `low_precision_pointwise_barrier` 这个标记。开关关闭时这个函数直接返回，所有节点都没有标记。

**第二处，生成点算子代码时检查标记。** `torch/_inductor/lowering.py` 764 至 798 行：

```python
emulate_precision_casts = (
    current_node is not None
    and current_node.meta is not None
    and current_node.meta.get("low_precision_pointwise_barrier", False)   # 767 行
)
...
if emulate_output_cast:                                                   # 794 行
    downcast = ops.to_dtype(out, dtype, use_compute_types=False)
    return ops.to_dtype(downcast, dtype)                                  # 798 行
return out
```

节点带标记时，代码里会多出“舍入到 bf16，再转回 fp32”这一对操作，对应的就是 eager 的第一次舍入。节点没有标记时，直接返回 fp32 的结果，由后面的算子接着用。

所以成因可以归结为一句话：默认情况下节点没有标记，融合后的核函数里没有这次舍入。除点算子之外，这个开关还顺带改了三处：关掉 Triton 代码里的浮点指令合并（`torch/_inductor/codegen/triton.py` 6179 行）、不再合并相邻的类型转换（`torch/_inductor/fx_passes/joint_graph.py` 805 行）、改变类型转换算子的生成方式（`lowering.py` 1011 行）。

## 4. 差异数据

### 4.1 单个位置上的差异

**为什么做。** 固定一组真实输入，直接比较 eager 的结果和 Inductor 编译后的结果，得到不受模型其他部分影响的差异数量。

**怎么做。** 单测 `inductor-meta-worktree/pytorch/test/_inductor/triton_experimental/test_numerical_parity.py` 里的 `test_sigmoid_mul_preserves_intermediate_bf16_rounding`。输入取自 Qwen3.8-27B-W8A8 的一次 eager 运行，是 2.1 节这个位置上实际流过的 `attn_output` 和 `gate`：prefill 的形状是 [317, 6144]，decode 的形状是 [1, 6144]，都是 bf16。算式 `value * torch.sigmoid(gate)` 一遍直接执行，一遍用 Inductor 编译后执行，逐元素比较。

| 输入 | 不同的元素 | 占比 | 最大绝对差 | 平均绝对差 | 最大相对差 |
|---|---:|---:|---:|---:|---:|
| prefill [317, 6144] | 511709 / 1947648 | 26.3% | 0.5 | 2.87e-4 | 0.78% |
| decode [1, 6144] | 1619 / 6144 | 26.4% | 0.125 | 7.54e-4 | 0.78% |

**结果说明什么。** 最大相对差是 0.78%，也就是 1/128，正好是 bf16 相邻两个数之间的间距。所以差异全部是“差 1 个 bf16 位”。绝对差的大小随数值本身变化：prefill 里有较大的值，所以最大差 0.5；decode 的输入数值较小，最大差 0.125。

要让这个比较通过，容差至少要放到 0.74%（prefill）和 0.62%（decode）。单测现在用的是 1e-3。

**局限。** 只测了这一个位置、两组输入。

### 4.2 哪些模型的生成代码里有这个核函数

**为什么做。** 确认差异出现在哪些模型上，并和 14 个模型的消融结果对照。

**怎么做。** 取各模型 Inductor 路径的生成代码（都没有加 sigmoid 舍入处理），去掉注释行，按文件内容去重，统计名字含 sigmoid 的 Triton 核函数。

| 模型 | 含 sigmoid 的核函数 | 核函数名 |
|---|---:|---|
| Qwen3.5-0.8B | 4 | `triton_unk_fused_mul_sigmoid_view` |
| Qwen3.8-27B | 4 | `triton_unk_fused_mul_sigmoid_view` |
| Qwen3.8-27B-W8A8 | 2 | `triton_unk_fused_mul_npu_dynamic_quant_sigmoid_view` |
| Qwen3.8-27B-W8A8-MXFP8 | 4 | `triton_unk_fused_mul_npu_dynamic_mx_quant_sigmoid_view` |
| Qwen3.6-35B-A3B | 20 | `triton_unk_fused_mul_sigmoid_view` |
| Qwen3.6-35B-A3B-W8A8 | 10 | `triton_unk_fused_mul_sigmoid_view` |
| Qwen3.6-35B-A3B-W4A8-MXFP | 20 | `triton_unk_fused_mul_sigmoid_view` |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | 20 | `triton_unk_fused_mul_sigmoid_view` |
| Qwen3-0.6B、Qwen3-0.6B-W8A8、Qwen3-8B-W8A8、Qwen3-30B-A3B-W8A8、Qwen2.5-VL-7B-Instruct、DeepSeek-V2-Lite | 0 | — |

**结果说明什么。** 有这个核函数的 8 个模型，正好是 14 模型消融里需要 sigmoid 中间舍入的 8 个；没有的 6 个，正好是不需要的 6 个。所有含 sigmoid 的核函数都是“乘法、sigmoid、view”这个结构，没有别的 sigmoid 用法。Qwen3.8-27B-W8A8 和它的 MXFP8 版本这两个核函数的名字里还带着后面的量化算子名，那是 Inductor 把这个核函数和后面的量化调用放在了同一个包装函数里。27B-W8A8 的这个核函数核对过，量化是包装函数里一次单独的调用，不在核函数里。

**局限。** 核函数的数量随运行配置变化，同系列模型之间也会不同（例如同为 27B，有的 4 个、有的 2 个），只适合用来区分有没有。各模型的生成代码来自不同的运行，见第 9 节。

### 4.3 模型层面：不处理和处理之后的输出对比

这一节的数字都出自 [20261125_14模型精度最小修改验证](20261125_14模型精度最小修改验证.md)。对比的是同样 8 条提示词下两条路径生成的 token 是否相同，以及 logprob 的差值。

**Qwen3.8-27B-W8A8 上，sigmoid 舍入对 default 和 Inductor 一致性的作用**（该文档第 4 节，128-token 筛选）：

| 变体 | default 对 Inductor：token 一致 | default 的 logprob |
|---|---:|---|
| 不做任何处理 | 0/8 | 未通过 |
| 只做 sigmoid 中间舍入 | 5/8 | 未通过 |
| 只保留原生 RMSNorm | 0/8 | 未通过 |
| sigmoid 中间舍入 + 原生 RMSNorm | **8/8** | **通过，差值 0** |

**6 个只需要“原生 RMSNorm + sigmoid 中间舍入”的模型，去掉 sigmoid 舍入之后**（该文档 5.3 节，128-token 筛选）：

| 模型 | 只保留原生 RMSNorm 时 token 一致 | 两项都做（完整 1024-token） |
|---|---:|---|
| Qwen3.5-0.8B | 6/8 | 8/8，logprob 差值 0 |
| Qwen3.8-27B | 5/8 | 8/8，logprob 差值 0 |
| Qwen3.8-27B-W8A8-MXFP8 | 1/8 | 8/8，logprob 差值 0 |
| Qwen3.6-35B-A3B | 3/8 | 8/8，logprob 差值 0 |
| Qwen3.6-35B-A3B-W4A8-MXFP | 0/8 | 8/8，logprob 差值 0 |
| Qwen3.6-35B-A3B-W8A8-MXFP8 | 0/8 | 8/8，logprob 差值 0 |

**结果说明什么。** 单个位置上 26% 的元素只差 1 位，但每层都有这一步（Qwen3.8-27B-W8A8 有 48 层线性注意力），累积起来会改变模型最后选出的 token。default 和 Inductor 在这一步上的差异，只靠 sigmoid 中间舍入这一项就能消除。

这些实验里的“sigmoid 中间舍入”是 5.5 节的诊断做法。

## 5. 修复选项

四种做法都在 4.1 节的单测上验证过，结果如下，后面逐个说明。

| 做法 | prefill [317, 6144] | decode [1, 6144] | 改哪里 | 状态 |
|---|---:|---:|---|---|
| 不处理 | 511709 个不同 | 1619 个不同 | — | — |
| Inductor 全局开关 `emulate_precision_casts` | 0 | 0 | 只需配置 | 单测通过 |
| 自定义图 pass，只给 sigmoid 节点打标记 | 0 | 0 | vllm-ascend 或 torch_npu | 单测通过 |
| 模型代码里写显式类型转换 | 511709 个不同 | 1619 个不同 | 模型代码 | 不可行 |
| torch_npu 后端把 sigmoid 换成原生算子调用 | 511709 个不同 | 1619 个不同 | torch_npu | 不改代码没法验证 |

### 5.1 Inductor 全局开关

**怎么做。** 编译时传 `options={"npu_backend": "triton_experimental", "emulate_precision_casts": True}`。全局开关打开后，3.3 节里的标记会打到所有输入或输出是 bf16/fp16 的算子节点上，不只是 sigmoid。

**结果。** prefill 和 decode 都是 0 个元素不同。

**代价和范围。**

- 它影响所有 bf16/fp16 点算子的融合结果，不只是 sigmoid 这一处。
- 它同时关掉了浮点指令合并、改变了类型转换的生成方式（3.3 节末尾），这些同样影响数值和性能。
- 在 vLLM 里从哪里传这个选项，没有核实。

### 5.2 只对 sigmoid 生效：自定义图 pass

**怎么做。** 3.3 节说过，生成代码时只看节点上有没有标记。所以可以不动全局开关，只给需要的节点打标记。Inductor 提供了自定义图 pass 的接口 `torch._inductor.config.post_grad_custom_post_pass`，vllm-ascend 的 NormQuant 融合 pass 就是通过它注册的。实验里用的 pass 是：

```python
from torch._inductor.custom_graph_pass import CustomGraphPass

LOW_PRECISION = (torch.bfloat16, torch.float16)

class MarkSigmoidRounding(CustomGraphPass):
    def __call__(self, graph):
        for node in graph.nodes:
            if node.op == "call_function" and node.target == torch.ops.aten.sigmoid.default:
                value = node.meta.get("val")
                if isinstance(value, torch.Tensor) and value.dtype in LOW_PRECISION:
                    node.meta["low_precision_pointwise_barrier"] = True

    def uuid(self):
        return None
```

**结果。** 全局开关保持关闭，prefill 和 decode 都是 0 个元素不同。

**说明什么。** 起作用的只是 sigmoid 这一个节点上的标记，别的融合点算子不受影响。作用范围可以准确描述为“所有输出是 bf16/fp16 的 sigmoid”。

**代价和局限。**

- 它用的是 Inductor 内部的一个标记名。这个标记是 Inductor 自己的开关用的同一个，但属于内部实现，torch 升级后需要复查。
- 以后如果发现别的算子也需要保留中间舍入，在这个 pass 里按算子名加条件即可。
- 没有在完整模型上验证，也没有测过性能。

### 5.3 在模型代码里写显式类型转换：不可行

**想法。** 不碰 Inductor，把 2.1 节的算式改写成先算 fp32 的 sigmoid、再显式转回 bf16：

```python
attn_output = attn_output * torch.sigmoid(gate.float()).to(attn_output.dtype)
```

**怎么做。** 把这个写法分别直接执行和用 Inductor 编译，与原写法的直接执行结果比较；同时打印 post-grad 图和生成的核函数名。

**结果。**

| 比较 | prefill | decode |
|---|---:|---:|
| 新写法直接执行，对原写法直接执行 | 0 | 0 |
| 新写法经 Inductor 编译，对原写法直接执行 | 511709 个不同 | 1619 个不同 |

post-grad 图上有四个节点：`_to_copy`（bf16 转 fp32）、`sigmoid`、`to`（fp32 转 bf16）、`mul`。生成的代码里这四个节点在同一个核函数 `triton_unk_fused__to_copy_mul_sigmoid_0` 里。

**说明什么。** 显式写的转换节点确实在图里，但 Inductor 把它和前后的算子合进了同一个核函数，并且在核函数内部没有真的做这次舍入。原因是核函数内部默认用 fp32 保存中间值，类型转换只记录类型的变化；只有 3.3 节里的标记才会让它插入真正的舍入。所以要保留这次舍入，必须经过那个标记，绕不开。

### 5.4 让 torch_npu 后端把 sigmoid 换成原生算子调用：没有验证成

**想法。** 不让 Inductor 生成 sigmoid 的 Triton 实现，而是直接调用 CANN 的 sigmoid。这样和 eager 用的是同一个算子，输出自然是 bf16。做法和 [20261203_RMSNorm精度问题全景总结](20261203_RMSNorm精度问题全景总结.md) 里对 RMSNorm 的建议是同一个思路。

**依据。** torch_npu 的 Inductor 后端有现成的机制：`torch_npu/_inductor/lowering_fallback_list.py` 是一份名单，名单上的算子不生成 Triton 实现、直接调 aclnn 算子。原地版本的 `aten.sigmoid_` 就在名单上（261 至 262 行）。

**怎么做。** 用三种不改代码的办法试图让 `aten.sigmoid` 走这条路，再看生成的核函数和结果：环境变量 `NPU_INDUCTOR_FALLBACK_LIST` 分别填 `aten.sigmoid.default` 和 `aten.sigmoid`；在进程里重新注册 sigmoid 的 lowering。

**结果。** 三种办法下生成的核函数都还是 `triton_unk_fused_mul_sigmoid_0`，差异也还是 511709 和 1619 个。

**代码里和这件事有关的四处。**

- `aten.sigmoid` 在 torch_npu 后端的覆盖名单里：`torch_npu/_inductor/triton_experimental/lowering_override_list.py` 40 行。后端导入时给这份名单里的算子安装自己的 lowering 分发，`torch_npu/_inductor/__init__.py` 310 行。
- 后端给 sigmoid 注册了自己的 Triton 点算子实现：`torch_npu/_inductor/lowering_fx.py` 2542 行。
- 降级名单生效的条件是“算子在名单里，并且没有分解”：`torch_npu/_inductor/lowering.py` 410 行。
- 环境变量填进来的算子，要从覆盖名单里去掉才会被当作降级处理，而且要和名单里的写法完全一致：同文件 367 至 375 行。

**没有查清的部分。** 这四处谁先起作用、最后是哪一步把 sigmoid 重新定成 Triton 实现，没有逐步追过。能确定的只有实验结果：三种办法都没有改变生成的核函数。

**要让这条路走通需要的改动。** 把 `aten.sigmoid` 从覆盖名单里删掉，同时加进降级名单。这需要改两处 torch_npu 的代码，本文没有做，所以这条路的单测结果、生成代码和性能都是未知的。代价上可以确定的一点是：sigmoid 不再和乘法融合，每个位置多一次核函数启动。

### 5.5 诊断实验里用的代码生成注入

[20261125_14模型精度最小修改验证](20261125_14模型精度最小修改验证.md) 的实验结果用的是另一种做法：在 torch_npu 的代码生成入口，对 bf16/fp16 的 sigmoid 在生成代码里补一对转换。它对生成代码的影响是：

```python
tmp2 = tl.sigmoid(tmp1).to(tl.bfloat16).to(tl.float32)
```

对比 3.2 节的核函数，只是 `tmp2` 这一行多了 `.to(tl.bfloat16).to(tl.float32)`。

**怎么做（核对它确实生效）。** 取 Qwen3.8-27B-W8A8 和 Qwen3.6-35B-A3B-W8A8 各两次运行，一次没有 sigmoid 舍入，一次有。统计生成代码里含 sigmoid 的核函数个数，以及其中 `sigmoid` 后面紧跟这对转换的个数。

| 运行 | 含 sigmoid 的核函数 | 其中带这对转换的 |
|---|---:|---:|
| 27B-W8A8，不做处理 | 2 | 0 |
| 27B-W8A8，sigmoid 中间舍入 + 原生 RMSNorm | 2 | 2 |
| 35B-A3B-W8A8，原生 RMSNorm + 关闭 NormQuant | 10 | 0 |
| 35B-A3B-W8A8，原生 RMSNorm + sigmoid 中间舍入 | 10 | 10 |

**说明什么。** 没有这项处理的运行里一处也没有，有这项处理的运行里每一个含 sigmoid 的核函数都带上了这对转换。4.3 节的模型级结果说明这个做法有效。它和 5.2 节的区别只在实现方式：这里是直接改生成的代码，5.2 节是通过 Inductor 自己的标记让 Inductor 生成带舍入的代码，后者不依赖 torch_npu 代码生成入口的位置。

## 6. 修复可以放在哪里

| 选项 | 放在哪里 | 说明 |
|---|---|---|
| 全局开关 | 配置 | 不用改代码。作用范围是全部 bf16/fp16 点算子 |
| 只对 sigmoid 的图 pass | vllm-ascend 的 pass 管理器，或 torch_npu 的后端注册 | 和 NormQuant 融合 pass 用同一个接口。作用范围只有 sigmoid |
| 原生 sigmoid | torch_npu 的两份名单 | 不依赖 Inductor 内部实现，但要多改一处，并且失去融合 |

这三个选项里，前两个依赖 Inductor（上游 torch）的行为，改动或配置落在 vllm-ascend 或 torch_npu；第三个只涉及 torch_npu。选哪一个还没有定。

## 7. 局限和没有做的事

- 5.1 和 5.2 两个选项只在 4.1 节的单测上验证过，是逐位一致。没有在完整模型上跑过，所以“单测一致”到“模型输出一致”之间还差一步验证。可以参照的旁证是 4.3 节：诊断做法（5.5 节）在模型上验证过有效，它和 5.2 节在生成的核函数里是同一对转换。
- 没有测过任何选项对性能的影响。5.2 节的 pass 只在核函数里多一对转换指令；5.4 节的原生做法每个位置多一次核函数启动。
- 单测只覆盖了一个位置、两组输入，都来自 Qwen3.8-27B-W8A8。其他 7 个受影响的模型没有单独做算子层面的比较，依据是 4.2 节里它们的生成代码含有同一个核函数。
- 5.2 节依赖 Inductor 内部的标记名 `low_precision_pointwise_barrier`。
- Inductor 生成的 sigmoid 在 fp32 里和 CANN 的 sigmoid 是否完全相同，没有单独验证。单测上 0 差异说明舍入之后两者一致，但不等于舍入之前逐位相同。
- default 路径在这一步上的执行方式只有输出对比作为依据（2.2 节）。

## 8. 核对时容易看错的地方

**sigmoid 的位置不是 `RMSNormGated`。** vLLM 里有一个带门控的归一化类 `RMSNormGated`（`vllm/model_executor/layers/layernorm.py` 297 行），它先转成 fp32 再算 sigmoid，中间没有 bf16 舍入。Qwen3.5 系列不走这个类，走的是 2.1 节 `qwen3_next.py` 467 行的写法，两个操作数都是 bf16。

**输入的宽度是 6144，不是 hidden size。** Qwen3.8-27B-W8A8 的 hidden size 是 5120。6144 是线性注意力输出的宽度（48 个头乘以 128 维）。

**用 pytest 跑这个单测会漏掉一半结果。** 文件里的测试用了 `subTest`，pytest 在第一个失败的子用例处就中断，decode 那组不会执行。要用 unittest 的运行器：在该目录下执行 `python test_numerical_parity.py -v`。

**在进程里改 Inductor 的配置，默认不会作用到编译上。** Inductor 默认在子进程里编译，主进程里做的修改（比如重新注册一个算子的 lowering）在子进程里不存在。做这类实验要先把 `torch._inductor.config.compile_threads` 设为 1。

**图上有转换节点，不代表核函数里有舍入。** 见 5.3 节。判断有没有生效要看数值结果，或者看生成的核函数里有没有 `.to(tl.bfloat16)`。

**`NPU_INDUCTOR_FALLBACK_LIST` 不是对所有算子都有效。** 见 5.4 节。

**核函数名里带 quant，不代表量化在这个核函数里。** Inductor 会把一个点算子核函数和它后面的外部算子调用放进同一个包装函数，核函数名里会带上那个算子的名字。量化是不是在核函数里，要看核函数的代码。

**统计生成代码里的核函数。** 同一个模块会存成 `output_code.py` 和一个哈希文件名的文件各一份，内容相同；注释行里也有算子名和核函数名。本文的数量都是去掉注释行、按文件内容去重之后统计的。

## 9. 数据来源

| 内容 | 位置 |
|---|---|
| 单测和测试输入 | `inductor-meta-worktree/pytorch/test/_inductor/triton_experimental/test_numerical_parity.py`，输入在同目录 `fixtures/numerical_parity/`（`sigmoid.pt`、`sigmoid_decode.pt`） |
| 测试输入的来源 | 服务器 `results/model_input_capture_20261201/eager_all8_all_ops/sigmoid/` 下的 `0142.pt` 和 `0095.pt`，Qwen3.8-27B-W8A8 的 eager 运行 |
| 单测结果、全局开关、显式转换、降级名单的实验（4.1、5.1、5.3、5.4 节） | 本地 `server-results/inductor-pr-precision/normquant_static_ut_20261203/`；服务器 `results/normquant_static_ut_20261203/`。文件依次是 `unittest_all4_torch_npu.log`、`fix_options_probe.log`、`sigmoid_nopass_probe.log` 和 `sigmoid_codegen_probe2.log`、`sigmoid_fallback_list_probe.log` 和 `sigmoid_fallback_list_probe_packet.log` |
| 只给 sigmoid 打标记的实验（5.2 节） | 同上，`local_fix_probe.log` |
| 通过所需的容差（4.1 节） | 同上，`tolerance_probe.log` |
| 生成代码里的核函数（3.2、4.2 节） | 服务器 `results/matrix_20261122_01/<模型>/cache/inductor`，除 Qwen3.8-27B-W8A8 和 Qwen3.6-35B-A3B-W8A8 以外 |
| Qwen3.8-27B-W8A8 的生成代码 | 服务器 `results/minfix_20261125_01/qwen38_w8a8_128/` 下的 `base_gpu90` 和 `sigmoid_native_rms_gpu90` |
| Qwen3.6-35B-A3B-W8A8 的生成代码 | 服务器 `results/minfix_20261125_01/ablate128/` 下的 `Qwen3.6-35B-A3B-W8A8_native_no_nq_gpu80` 和 `Qwen3.6-35B-A3B-W8A8_native_sigmoid_gpu80` |
| 模型层面的输出对比（4.3 节） | [20261125_14模型精度最小修改验证](20261125_14模型精度最小修改验证.md) 第 4 节和 5.3 节 |
| 3.1 节的图节点 | 服务器 `results/normquant_static_ut_20261203/sigmoid_codegen_probe2.log` 里标着 `post-grad node` 的行 |
