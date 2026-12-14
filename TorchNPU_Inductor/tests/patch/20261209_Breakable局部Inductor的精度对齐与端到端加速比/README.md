# 补丁：Breakable 局部 compile 优化与精度对齐

这里是对应 [20261209_Breakable局部Inductor的精度对齐与端到端加速比.md](../../20261209_Breakable局部Inductor的精度对齐与端到端加速比.md) 第 2 章的代码改动，和报告里的测量用的是同一份代码。

补丁的来源有两处，代码现在都在 fork 的两个分支上，见下一节：

- `breakable_local_compile_` 开头的三个补丁，是 2026-12-10 从 `a5-28-alt` 容器 `inductor_master1120_z00896543_20261203` 的 vllm-ascend 工作区生成的，和分支上的两个提交逐字节一致。
- `precision_alignment_torch_npu_pointwise.patch`，是另一个分支上四个提交合起来的差分。

## 补丁和提交的对应关系

### torch_npu：精度对齐

分支 [`hanya/feature/inductor_pointwise_parity_1210`](https://gitcode.com/AllenGuanC/pytorch/tree/hanya/feature/inductor_pointwise_parity_1210)，从 `hanya/fix/torch-npu-2.13.0-post1`（`6f34428052`）分出，四个提交依次是：

| 提交 | 对齐的是什么 | 这个提交下的单测 |
|---|---|---|
| [`e6bf9363`](https://gitcode.com/AllenGuanC/pytorch/commit/e6bf93634a00aea0c6cdb94f443374714e98845f) `fix(inductor): generate tanh with the aclnn algorithm on A5` | tanh：Inductor 生成的 tanh 按 aclnn 的算法来写，和 eager 逐位相同 | 3 个，通过 |
| [`af534c2a`](https://gitcode.com/AllenGuanC/pytorch/commit/af534c2a87f91d07ae3fd51d53af0b06369e85ae) `fix(inductor): round sigmoid to float32 before the result is used on A5` | sigmoid：结果先舍入到 float32，再被同一个 kernel 里的后续计算使用 | 4 个，通过 |
| [`b18ddf7c`](https://gitcode.com/AllenGuanC/pytorch/commit/b18ddf7ce3ad1bf2223b7b8b21a5acb43bda9ed1) `fix(inductor): divide by a scalar with the aclnn rounding on A5` | 除以标量：按 aclnn 的舍入方式；整数张量做分子时保持 Inductor 原来的结果 | 6 个，通过 |
| [`846da88f`](https://gitcode.com/AllenGuanC/pytorch/commit/846da88f2e84b721f1d956d5b5ed468d9ea36a51) `test(inductor): check the three pointwise overrides and the Kimi-K3 activation` | 组合测试：三个覆盖各自生成什么代码，以及 Kimi-K3 激活函数整体和 eager 逐位相同 | 8 个，通过 |

- 四个提交合起来等于 `precision_alignment_torch_npu_pointwise.patch`。
- 前三个提交各自只管一个算子，单独拿出来也成立；每个提交自带那个算子的单测。
- “这个提交下的单测”是 2026-12-10 在一张 Ascend 950DT 上、把文件换成该提交的内容后运行测试文件得到的。

### vllm-ascend：Breakable 局部 compile 优化

分支 [`hanya/feature/inductor_breakable_1210`](https://github.com/Allen-C-Guan/vllm-ascend/tree/hanya/feature/inductor_breakable_1210)，从 `hanya/feature/inductor_backend-1208`（`6077362b4`）分出，三个提交：

| 提交 | 类别 | 内容 |
|---|---|---|
| [`0dfaa54b`](https://github.com/Allen-C-Guan/vllm-ascend/commit/0dfaa54b3c3c185a7a5d0b031333815b6434eb28) `feat(compilation): torch_compile decorator, used for Kimi-K3's SituGLU` | 接入 compile | `torch_compile` 装饰器加 Kimi-K3 的两处激活函数 |
| [`77e82a1`](https://github.com/Allen-C-Guan/vllm-ascend/commit/77e82a1251dedabef7775f4a4cfc298b4e80d485) `feat(step5): compile add, RMSNorm and cast under Breakable graphs` | 接入 compile | Step-5 把“加残差、RMSNorm、转回 bf16”整段交给 Inductor 编译。这个提交下 RMSNorm 由 Inductor 生成，输出和 eager 不逐位一致 |
| [`c41fb3c`](https://github.com/Allen-C-Guan/vllm-ascend/commit/c41fb3c29faadae4ed9fe340b36a26941ca20970) `fix(step5): keep RMSNorm on the native op so the compiled layer matches eager` | 精度对齐 | Step-5 的 RMSNorm 回到原生算子，只编译加残差这一步。输出和 eager 逐 token 相同 |

| 补丁 | 对应的提交 |
|---|---|
| `breakable_local_compile_decorator_vllm_ascend.patch` 加 `breakable_local_compile_kimi_k3_vllm_ascend.patch` | `0dfaa54b` |
| `breakable_local_compile_step5_vllm_ascend.patch` | `77e82a1` 加 `c41fb3c`，也就是两个提交之后的状态 |

- 两个分支一起用，Kimi-K3 编译后的激活函数和 eager 逐位相同（报告 3.2 节）。只用 vllm-ascend 这个分支时，Kimi-K3 的激活函数编译前后的 logprob 不完全相同，原因见它的提交说明。Step-5 不依赖 torch_npu 的分支。
- Step-5 的精度对齐不是把 Inductor 生成的 RMSNorm 修得和原生算子一致，而是不让 Inductor 算 RMSNorm。对齐之后，Step-5 和原始模型的差别只有“类型转换和加法合成一个 kernel”这一处，端到端吞吐加速比是 0.991x ~ 1.015x，不能算可确认的收益（报告 4.5 节）。

## 补丁名字的前缀

| 前缀 | 用途 |
|---|---|
| `breakable_local_compile_` | Breakable 图下的局部 compile 优化：把模型里的一小段计算单独交给 Inductor 编译，代替原来的一串 kernel |
| `precision_alignment_` | 精度对齐：让 Inductor 生成的 tanh、sigmoid、除以标量和 eager 逐位相同 |

## 四个补丁

| 补丁 | 仓库 | 基线 | 内容 |
|---|---|---|---|
| `breakable_local_compile_decorator_vllm_ascend.patch` | vllm-ascend | `6077362b4`，fork 分支 `hanya/feature/inductor_backend-1208` | `torch_compile` 装饰器、它的单测、`platform.py` 的一行警告文字。两个模型共用，先打它 |
| `breakable_local_compile_kimi_k3_vllm_ascend.patch` | vllm-ascend | 同上 | Kimi-K3 两处专家激活函数交给 Inductor 编译 |
| `breakable_local_compile_step5_vllm_ascend.patch` | vllm-ascend | 同上 | Step-5 每层两处的“转成 float32 后加残差”交给 Inductor 编译，RMSNorm 用原生算子 |
| `precision_alignment_torch_npu_pointwise.patch` | Ascend/pytorch（torch_npu） | `6f34428052`，分支 `hanya/fix/torch-npu-2.13.0-post1` | Inductor 生成的 tanh、sigmoid、除以标量按 aclnn 的算法来写；整数张量除以标量保持原来的结果；单测 |

vllm-ascend 的三个补丁以 fork 上 `hanya/feature/inductor_backend-1208` 的头（`6077362b4`）为基线。这个提交是 Kimi 的权重加载修复，补丁里不包含它；没有它 Kimi 加载权重时会报 `Following weights were not initialized from checkpoint`。

## 应用

精度对齐的补丁独立。Kimi 的激活函数用到它；Step-5 的融合 kernel 只有类型转换和加法，不依赖它。

vllm-ascend 的三个补丁先打装饰器，再按需要打某个模型的：

```bash
git -C <vllm-ascend 仓> switch hanya/feature/inductor_backend-1208
git -C <vllm-ascend 仓> apply breakable_local_compile_decorator_vllm_ascend.patch
git -C <vllm-ascend 仓> apply breakable_local_compile_kimi_k3_vllm_ascend.patch   # Kimi-K3
git -C <vllm-ascend 仓> apply breakable_local_compile_step5_vllm_ascend.patch     # Step-5

git -C <torch_npu 仓> apply precision_alignment_torch_npu_pointwise.patch
```

生效条件：服务在 Breakable 图模式下启动，并带 `--compilation-config '{"backend":"inductor"}'`。不带这个参数时两个模型的行为和打补丁之前相同。

torch_npu 是以安装包形式使用时，site-packages 里 `torch_npu/_inductor/triton_experimental/` 下的三个同名文件也要是打过补丁的版本。

## 文件

| 补丁 | 文件 | 增加的行 | 删掉的行 | 打完后文件的 md5 |
|---|---|---:|---:|---|
| `precision_alignment_torch_npu_pointwise.patch` | `torch_npu/_inductor/triton_experimental/npu_triton_helpers.py` | 78 | 0 | `92d7e5f1` |
| | `torch_npu/_inductor/triton_experimental/codegen/triton.py` | 53 | 0 | `38bdd858` |
| | `torch_npu/_inductor/triton_experimental/lowering.py` | 48 | 0 | `fb2bce43` |
| | `test/_inductor/triton_experimental/test_aclnn_parity_pointwise.py`（新文件） | 276 | 0 | `71b2c15a` |
| `breakable_local_compile_decorator_vllm_ascend.patch` | `vllm_ascend/compilation/torch_compile.py`（新文件） | 96 | 0 | `f6e18ad4` |
| | `tests/ut/compilation/test_torch_compile.py`（新文件） | 168 | 0 | `8284d216` |
| | `vllm_ascend/platform.py` | 2 | 1 | `52d9fce5` |
| `breakable_local_compile_kimi_k3_vllm_ascend.patch` | `vllm_ascend/models/kimi_k3/kimi_k3.py` | 18 | 0 | `5d2bbc5b` |
| | `vllm_ascend/ops/fused_moe/moe_mlp.py` | 2 | 0 | `126d085f` |
| `breakable_local_compile_step5_vllm_ascend.patch` | `vllm_ascend/models/step5/model.py` | 25 | 2 | `633b8351` |

容器里的 `codegen/triton.py` 和补丁打完后的结果有一处差别：`_npu_kernel_is_degenerate` 里右括号的缩进，容器里是顶格的（md5 `f17c3ad9`），补丁和提交里保持上游原来的 4 个空格（md5 `38bdd858`）。只有这两行的空白不同，不影响功能。

## 核对结果

- torch_npu 的四个提交合起来，四个文件里除 `codegen/triton.py` 的那两行外，和容器里的工作区逐字节相同。
- 四个提交的文件状态各在一张 Ascend 950DT 上运行过测试文件，单测数依次是 3、4、6、8，全部通过。
- vllm-ascend 的三个补丁打到 `6077362b4` 上之后，六个文件和容器里的工作区逐字节相同；三个合起来等于容器工作区里除了权重加载修复之外的全部改动。
