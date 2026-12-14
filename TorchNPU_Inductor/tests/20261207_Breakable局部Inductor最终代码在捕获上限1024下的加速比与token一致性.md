# Breakable 模型局部 Inductor：最终代码在图捕获上限 1024 下的加速比与 token 一致性

> **日期**：2026-12-07
> **环境**：`a5-28-alt` 容器 `inductor_master1120_z00896543_20261203`（Ascend950DT 96 GB，CANN 9.3.0-beta.1、torch 2.13.0、torch_npu 2.13.0.post1+gitd48bd73、vLLM 0.33.0、vllm-ascend `0e82ba342` 加本文第 2 章的改动）
> **对象**：Kimi-K3-100B（BF16，TP=4）和 Step-5-Preview 92 层（BF16，TP=2，关闭 `sparse_config`）
> **相关报告**：选点、kernel 级归因和捕获上限 64/128 下的性能见 [20261204_Breakable模型局部Inductor探索与性能验证.md](20261204_Breakable模型局部Inductor探索与性能验证.md)；数值差异的来源见 [20261206_Breakable局部Inductor精度校验与误差来源.md](20261206_Breakable局部Inductor精度校验与误差来源.md)

---

## 1. 结论

1. **最终代码只在上游的启动入口指定了编译后端时才编译**：启动时带 `--compilation-config '{"backend": "inductor"}'`，Kimi 的两处 SituGLU 和 Step-5 的 Norm 链用 Inductor 融合；不带这个参数时这几处按原代码执行。被编译的只有这几个函数，Inductor 缓存里没有别的 kernel（2.3 节）。
2. **token 一致性（图捕获上限 1024，逐条发送，8 条输入各 64 个 token）**：Kimi 有 4 条输入的 token 与基线完全相同，Step-5 有 2 条。按 vllm-ascend 官方 PR 的 logprob 判据只看前 3 个 token，Kimi 通过 4/8，Step-5 通过 0/8。这和捕获上限 64/128 时的结论一致（第 4 章）。
3. **图捕获上限不改变输出**：捕获上限 1024 的基线输出与捕获上限 64/128 的基线（12 月 6 日的数据）逐位相同；最终代码带后端时的输出与实验阶段的融合结果逐位相同（4.3 节）。
4. **捕获上限 1024 下的加速比**：Kimi 吞吐 +1.4%~+8.0%、TPOT 快 2.5%~10.4%（5 个未受干扰的格子）；Step-5 吞吐 +1.6%~+3.0%、TPOT 快 1.5%~2.8%（只有第 2 轮可用）。同一天在捕获上限 64 下，Kimi 的吞吐加速比是 1.071x~1.244x（一轮）；性能报告里 64/128 下 Kimi 是 +10%~+11.5%，Step-5 是 +2.5%~+5.5%（第 6 章）。
5. **捕获上限开到 1024 后基线变慢，原因是图捕获的尺寸数变多，不是最大尺寸本身**：vLLM 为 1024 捕获 83 种分段图尺寸（64 时 11 种）。捕获的尺寸一多，每次 all-reduce 的主机调用要多等几毫秒（11 种时几乎不等，51 种时约 1.3 毫秒，83 种时约 7~8 毫秒），下发线程被占满（第 7 章）；图通过什么途径造成这个等待还没有定位（7.7 节）。同一天的对照里，Kimi 基线在 1024 下的吞吐比 64 下低 31%~50%，qps8 的首 token 延迟从 1.5 秒变成 12.7~14.1 秒；宿主机的负载高峰并没有让 64 下的吞吐下降（6.4 节）。Step-5 可用的一轮里，基线吞吐比 128 时低 10%~26%（跨天对比）。图捕获从 21~24 秒增加到 139~311 秒，图占用显存从 0.6 GiB 增加到 1.4~2.5 GiB，KV 缓存大小不变（第 5 章）。
6. **最大尺寸保持 1024、显式只捕获 11 种尺寸时没有这个代价**：`{"max_cudagraph_capture_size":1024,"cudagraph_capture_sizes":[1,2,4,8,16,32,64,128,256,512,1024]}`，Kimi 的 4000 token 单条请求 1.042~1.047 秒（默认 83 种时 3.0~3.4 秒，上限 64 时 1.04 秒），各长度和并发下与上限 64 相同或更好，启动 188 秒（7.6 节）。本文的加速比和 token 一致性没有在这个配置下测量。
7. **这次性能测量的波动大**：Step-5 第 1 轮整轮和 Kimi 的 `inf_c32` 第 1 轮不可用；同时段宿主机上有不属于本容器的 vLLM 进程在运行（6.3 节）。

---

## 2. 被测代码

### 2.1 开关

上游 vLLM 给小函数加编译的写法是 `@torch.compile(dynamic=True, backend=current_platform.simple_compile_backend, ...)`，后端是一个写死在平台类上的常量。这里的做法是把 `backend` 换成引擎的启动配置 `compilation_config.backend`，也就是上游的启动入口 `--compilation-config '{"backend": "..."}'`。

新增文件 `vllm_ascend/compilation/torch_compile.py`，两个函数：

```python
def _compile_backend(vllm_config: VllmConfig) -> str | None:
    """The torch.compile backend such functions get under this engine; None runs them as written."""
    compilation_config = vllm_config.compilation_config
    if compilation_config.mode != CompilationMode.NONE:
        return None  # the whole-model compilation is on and covers them
    backend = compilation_config.backend
    if backend in ("", "eager", current_platform.get_compile_backend()):
        return None  # not requested: eager, or the platform default that vLLM fills in
    return backend


def torch_compile_requested() -> bool:
    vllm_config = get_current_vllm_config_or_none()
    return vllm_config is not None and _compile_backend(vllm_config) is not None


def torch_compile(*, dynamic: bool = True, fullgraph: bool = True):
    def decorator(fn):
        compiled = {}   # torch.compile 的包装，每种后端一个
        call = fn       # 包装实际调用的：原函数，或编译后的
        engine = None   # 这个选择是针对哪个引擎做的

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            nonlocal call, engine
            vllm_config = get_current_vllm_config_or_none()
            if vllm_config is not None and vllm_config is not engine:
                engine = vllm_config
                backend = _compile_backend(vllm_config)
                call = fn
                if backend is not None:
                    if backend not in compiled:
                        compiled[backend] = torch.compile(fn, backend=backend, dynamic=dynamic, fullgraph=fullgraph)
                    call = compiled[backend]
            return call(*args, **kwargs)

        return wrapper

    return decorator
```

（上面省略了文档字符串和类型标注，全文见补丁。）

| 启动方式 | `backend` / `mode` | 挂了 `@torch_compile()` 的函数 |
|---|---|---|
| 不带 `--compilation-config` | 平台默认值 / `NONE` | 按原代码执行 |
| Breakable + `--compilation-config '{"backend": "inductor"}'` | `"inductor"` / `NONE` | Inductor 编译 |
| 整图编译开启（例如 `VLLM_USE_BREAKABLE_CUDAGRAPH=0`） | 任意 / 非 `NONE` | 不单独编译，由整图编译处理 |

三点说明：

- **判断为什么要推迟到函数被调用时**：`compilation_config.backend` 是引擎启动后才有的，模块导入时还不存在，所以不能像上游那样写在装饰器参数里。`wrapper` 在第一次看得到引擎配置的调用里做选择，并记住；之后的正常前向不在引擎配置的可见范围内，沿用这个选择。
- **为什么要排除 `current_platform.get_compile_backend()`**：启动时不带后端参数，vLLM 会把留空的 `backend` 填成平台的默认值（`vllm/config/compilation.py:1075-1076`）。NPU 平台返回的是 `'vllm_ascend.compilation.compiler_interface.AscendCompiler'`（`vllm_ascend/platform.py:266-272`），那是 vllm-ascend 自己的整图编译器，`torch.compile` 不认识这个名字，所以它表示“没有要求编译”。只在 CPU 上核对过 torch 的已注册后端列表：这个安装里是 `cudagraphs`、`fxrt`、`inductor`、`npu`、`npugraph_ex`、`npugraphs`、`openxla`、`tvm` 共 8 个。
- **没有带上游的 `maybe_disable_graph_partition()`**：它在后端是 inductor 时加上 `graph_partition: False`。带上之后 Norm 链里 `add_rmsnorm_cast` 生成的代码会变，1024×4096 输入的输出有 8 个数与不带时不同（`leaf_option_check.py`）；本文所有数值都是不带它测的。

每次调用读一次引擎配置的开销：vLLM 0.33.0 里 `get_current_vllm_config_or_none()` 就是读一个模块级变量，CPU 上实测每次调用多约 0.06 微秒（Step-5 每个解码步 184 次调用，合计约 0.015 毫秒）。

### 2.2 三个文件里的改动

**`vllm_ascend/models/kimi_k3/kimi_k3.py`，新增 18 行**：shared expert 和第 0 层 dense MLP 的激活是 `SituAndMul` 的实例，把实例上的 `forward_native` 换成编译后的版本。

```python
def _maybe_compile_kimi_situ(act_fn) -> None:
    if isinstance(act_fn, SituAndMul) and torch_compile_requested():
        act_fn.forward_native = torch_compile()(act_fn.forward_native)

# AscendKimiMLP.__init__ 末尾
_maybe_compile_kimi_situ(self.act_fn)
# AscendKimiMoE.__init__ 末尾
if self.shared_experts is not None:
    _maybe_compile_kimi_situ(self.shared_experts.act_fn)
```

这样替换就够用的原因：`act_fn(x)` 的调用顺序是 `CustomOp.forward` → `self._forward_method`（NPU 上绑定的是 `forward_oot`）→ `self.forward_native(x)`（`vllm/model_executor/custom_op.py:133`、`:167-170`），最后一步是调用时才在实例上找 `forward_native`。93 个实例共用同一次编译：CPU 上 12 个实例各自做 `torch.compile`，Dynamo 只编译了 1 次。

**`vllm_ascend/ops/fused_moe/moe_mlp.py`，新增 2 行**：路由专家的激活 `_apply_situ` 是公共 MoE 前向里的普通函数调用，没有构造时可以做决定的位置，所以直接在原函数上加装饰器，函数本身不改。

```python
@torch_compile()
def _apply_situ(hidden_states, *, beta, linear_beta):
    ...   # 原函数，含 `if linear_beta is not None` 分支
```

带分支的函数在 `fullgraph=True` 下可以直接编译：CPU 上 `linear_beta` 有值和为 `None` 各编译一次，之后复用，结果与不编译相同。

**`vllm_ascend/models/step5/model.py`，新增 76 行**：原来“相加、归一化、转 bf16”是 forward 里散开的三行调用，要融成一个 kernel 必须收进一个函数。

```python
@torch_compile()
def _step5_add_rmsnorm_cast(x, residual, weight, eps):
    res = x.float() + residual.float()
    var = res.pow(2).mean(dim=-1, keepdim=True)
    normed = res * torch.rsqrt(var + eps) * (weight + 1.0)
    return normed.to(torch.bfloat16), res

@torch_compile()
def _step5_rmsnorm_cast(x, weight, eps):     # 第 0 层没有残差可加
    ...
```

解码层构造时决定走不走这两个函数：`self._compile_norm_cast = torch_compile_requested() and self.fp32_residual_connection`；forward 里两处 norm 按它选择，走融合时跳过 FFN 输出末尾的 `.to(float32)`（融合函数里会做）。

**`vllm_ascend/platform.py`，改 1 行**：Breakable 加 inductor 的警告里补一句，说明此时只有挂了 `torch_compile` 的函数被编译。

**单元测试 `tests/ut/compilation/test_torch_compile.py`**：8 个用例加 1 个真机用例，覆盖不编译的四种情况（引擎外、`eager`、平台默认值、整图编译开启）、要求编译时传给 `torch.compile` 的参数、后端变化后的重新选择、整图追踪经过包装不断图。有 NPU 的机器上 45 个全过（含 `test_compile_backend_track.py`）；模拟没有 NPU 的环境 44 个过、1 个真机用例按预期跳过。`ruff check` 通过。

### 2.3 实际被编译的范围

**为什么做**：确认带上后端参数后，被 Inductor 编译的只有这几个函数。

**怎么做**：列出候选的 Inductor 缓存里所有生成模块中的 kernel 定义（每个 `output_code.py`），基线缓存作对照。

**结果**（性能测试的候选缓存，两个模型各两轮，数字相同）：

| 模型 | 基线缓存 | 候选缓存里生成的 kernel |
|---|---|---|
| Kimi | 0 个文件 | 12 个模块：`triton_unk_fused__to_copy_mul_sigmoid_slice_tanh_0` 8 个（`SituAndMul.forward_native`，用切片），`triton_unk_fused__to_copy_mul_sigmoid_split_tanh_0` 4 个（`_apply_situ`，用 `chunk`） |
| Step-5 | 0 个文件 | 12 个模块：`triton_unk_fused__to_copy_add_mean_mul_pow_rsqrt_0`，6 个带残差相加、6 个不带 |

**结果说明什么**：词表掩码、采样的 logprob 计算等上游函数不在其中，模型其他部分也没有 kernel 被编译。

---

## 3. 测法

### 3.1 token 一致性

- **为什么做**：回答“打开编译后，同一条输入生成的 token 和基线是不是一样”。
- **怎么做**：每个模型起两次服务，一次不带后端参数（基线），一次带 `--compilation-config '{"max_cudagraph_capture_size":1024,"backend":"inductor"}'`（候选）；基线只带 `{"max_cudagraph_capture_size":1024}`。两边的图捕获上限都是 1024。每个模型单独一个缓存目录，两边都是冷缓存启动。
- 输入是 `tests/benchmark/correctness.py` 的 8 条：前 4 条与 vllm-ascend 官方 PR 检查用的短输入一字相同，后 4 条是 300 多 token 的长文。采样 `temperature=0`、`top_p=1`、`top_k=0`，每条返回 top-20 logprob，`ignore_eos`，每条生成 64 个 token。
- **逐条发送**：一次只发一条，等它结束再发下一条。原因见精度报告 4.1 节：这台 NPU 上矩阵乘的结果随矩阵的行数变化，一条请求的结果取决于同一步还有哪些请求，只有逐条发送时两次启动的结果才能直接比。
- 比较三样：token 序列是否完全相同（相同时再比每个位置 top-20 的 logprob 是否逐位相等）；相同前缀的长度；官方判据的首个不通过位置和原因。

启动参数与性能测试相同：Kimi `--tensor-parallel-size 4 --max-model-len 4096 --max-num-seqs 64 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.90 --tokenizer-mode kimi_k3 --trust-remote-code --language-model-only`；Step-5 `--tensor-parallel-size 2 --max-model-len 8192 --max-num-seqs 64 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.88 --trust-remote-code --language-model-only --hf-overrides '{"text_config":{"sparse_config":{"enabled":false}}}'`；两边都有 `--no-enable-prefix-caching`。

### 3.2 性能

- **为什么做**：量出图捕获上限 1024 下的加速比。
- **怎么做**：每个模型两轮，每轮“基线 → 候选”各起一次服务，共 4 次启动；候选第一轮用冷缓存，第二轮复用。负载用 `vllm bench serve`，随机数据集，`--seed 0`、`--temperature 0`、`--ignore-eos`，预热 8 条：

| 负载名 | 发送方式 | 输入 / 输出 token | 请求数 |
|---|---|---|---|
| `qps8_512_256` | 每秒 8 条 | 512 / 256 | 64 |
| `qps16_512_256` | 每秒 16 条 | 512 / 256 | 96 |
| `inf_c32_1024_256` | 不限速率一次发出，同时处理的不超过 32 条 | 1024 / 256 | 96 |

- 启动参数同 3.1，外加两边都带 `max_cudagraph_capture_size: 1024`。Kimi 的环境变量和性能报告里的实验相同（`HCCL_BUFFSIZE=800`、`OMP_PROC_BIND=false`、`OMP_NUM_THREADS=4`）。
- 指标：吞吐（输出 token/s）、TPOT（每个输出 token 的平均时间）、TTFT（首 token 时间）、端到端延迟，均值和 p95。加速比 = 基线 ÷ 候选，大于 1 表示候选更快。
- **同一天的对照**：Kimi 另外在捕获上限 64 下测了一轮（基线、候选各一次），除 `max_cudagraph_capture_size` 外配置相同；运行期间在宿主机上每 30 秒记录一次负载均值和 vLLM 进程数（`host_sampler.sh`）。

### 3.3 结果文件

服务器 `work_local_inductor/results/final_cap1024/`，本地归档 `server-results/breakable-local-inductor/20261207_final_cap1024/`（`final_cap1024_small.tgz`，不含缓存）：

- 一致性：`consistency/<模型>/{off,on}/acc_track.jsonl`（逐条结果）、`compare_off_vs_on.json`（官方判据）。
- 性能：`perf_<模型>/r<轮>_{baseline,local_inductor}/` 下每个负载的 JSON（`vllm bench serve` 的原始输出）和 `summary.json`，汇总在 `abab_summary.json`。
- 全部日志：`console.log`；表格由 `final_report_tables.py`、`pr_perf_metrics.py` 从这些文件直接生成（`report_tables.txt`）。
- 同一天的对照（Kimi，捕获上限 64）：服务器 `results/final_cap64_kimi/`；本地同一目录下 `console_cap64_kimi.log`、`final_cap64_kimi_small.tgz`、`report_tables_cap64_kimi.txt`，宿主机负载记录 `hostload_cap64_kimi.log`（也在压缩包里）。

---

## 4. token 一致性

汇总：

| 模型 | token 完全相同 | 官方判据只看前 3 个 token | 官方判据看全部 64 个位置 |
|---|---|---|---|
| Kimi | 4/8 | 4/8 | 0/8 |
| Step-5 | 2/8 | 0/8 | 0/8 |

### 4.1 Kimi

| 输入 | 组 | 输入 token 数 | token 完全相同 | 相同的前缀长度 | logprob 最大差¹ | 官方判据首个不通过位置 | 原因 |
|---|---|---:|---|---:|---:|---:|---|
| Hello, my name is | 官方 | 5 | 否 | 0 | — | 0 | 第 1 个 token 就不同 |
| The president of the United States is | 官方 | 7 | 是 | 64 | 2.745 | 6 | decode 的 logprob 超差 |
| The capital of France is | 官方 | 5 | 是 | 64 | 1.602 | 3 | decode 的 logprob 超差 |
| The future of AI is | 官方 | 5 | 是 | 64 | 2.492 | 0 | prefill 的 logprob 超差 |
| 疫苗（长文） | 新增 | 308 | 否 | 3 | 0.430 | 0 | prefill 的 logprob 超差 |
| 个人信息（长文） | 新增 | 308 | 否 | 3 | 0.631 | 0 | prefill 的 logprob 超差 |
| 气候（长文） | 新增 | 318 | 否 | 28 | 1.992 | 7 | decode 的 logprob 超差 |
| 印刷术（长文） | 新增 | 318 | 是 | 64 | 1.935 | 37 | decode 的 logprob 超差 |

¹ 在首个不同 token 之前的各个位置上，两边 top-20 里相同 token 的 logprob 差的最大值（`correctness.py` 的 `max_abs_logprob_diff`）。前缀为 0 时没有可比较的位置。

**结果说明什么**：4 条输入的 token 全程相同，但其中 3 条在很靠前的位置就超出官方阈值（位置 0、3、6）；另外 4 条的 token 从第 1~28 个位置起开始不同。前 16 个位置的结论与精度报告 3.2 节（捕获上限 64）相同。

### 4.2 Step-5

| 输入 | 组 | 输入 token 数 | token 完全相同 | 相同的前缀长度 | logprob 最大差¹ | 官方判据首个不通过位置 | 原因 |
|---|---|---:|---|---:|---:|---:|---|
| Hello, my name is | 官方 | 6 | 否 | 0 | — | 0 | 第 1 个 token 就不同 |
| The president of the United States is | 官方 | 8 | 否 | 30 | 1.918 | 0 | prefill 的 logprob 超差 |
| The capital of France is | 官方 | 6 | 否 | 0 | — | 0 | 第 1 个 token 就不同 |
| The future of AI is | 官方 | 6 | 是 | 64 | 1.671 | 0 | prefill 的 logprob 超差 |
| 疫苗（长文） | 新增 | 321 | 否 | 2 | 0.842 | 0 | prefill 的 logprob 超差 |
| 个人信息（长文） | 新增 | 318 | 否 | 0 | — | 0 | 第 1 个 token 就不同 |
| 气候（长文） | 新增 | 317 | 否 | 0 | — | 0 | 第 1 个 token 就不同 |
| 印刷术（长文） | 新增 | 316 | 是 | 64 | 2.250 | 0 | prefill 的 logprob 超差 |

¹ 定义同 4.1 节。

**结果说明什么**：4 条输入的第 1 个 token 就变了，另外 4 条虽然第 1 个 token 相同，但它这一位置的 logprob 超出阈值。这与精度报告 4.2 节（捕获上限 128）逐项相同，原因在那里已经定位到 MoE 路由的 top-8 专家选择被翻转（4.3 节）。

### 4.3 两个对照

| 对比 | Kimi | Step-5 |
|---|---|---|
| 捕获上限 1024 的基线 vs 捕获上限 64/128 的基线 | 8 条输入前 16 个位置逐位相同 | 8 条输入 64 个位置逐位相同 |
| 最终代码带后端 vs 实验阶段的融合结果 | 前 16 个位置逐位相同 | 64 个位置逐位相同 |

（Kimi 在捕获上限 64 下的逐条结果只生成了 16 个 token，所以只比前 16 个位置。）

**结果说明什么**：图捕获上限不影响输出；最终代码直接编译上游的 `SituAndMul.forward_native` 和带分支的原 `_apply_situ`，得到的输出与实验阶段照抄公式、拆成两个函数时完全相同，精度报告里关于数值差异的分析对最终代码都适用。

---

## 5. 图捕获上限 1024 的开销

**为什么做**：这次把上限从 64/128 提到 1024，先看它让启动多了什么。

**怎么做**：从每次启动的服务日志读捕获的尺寸数、捕获耗时、图占用显存、KV 缓存大小。

| | 捕获上限 64（Kimi）/ 128（Step-5） | 捕获上限 1024 |
|---|---|---|
| 分段图捕获的尺寸数 | 11 / 19 | 83 |
| 整图捕获的尺寸数（解码批量 1~64） | 11 / 11 | 11 / 11 |
| 图捕获耗时，Kimi | 21 秒 | 230~311 秒 |
| 图捕获耗时，Step-5 | 24 秒 | 139~207 秒 |
| 图占用显存，Kimi / Step-5 | 0.66 / 0.61 GiB | 1.5~2.5 / 1.4~1.6 GiB |
| KV 缓存，Kimi / Step-5 | 24.32 / 41.82 GiB | 24.32~24.63 / 41.58~41.85 GiB |

1024 时多出来的 72 个尺寸是 72~1024 个 token 的分段图（vLLM 的取法：8 的倍数到 248，然后 16 的倍数到 1024）。也就是说，token 数不超过 1024 的前向都走捕获好的图，而捕获上限 64/128 时只有小批量走图。

启动时间（就绪为止）：

| 启动 | 基线 | 候选 | 差值 |
|---|---:|---:|---:|
| Kimi 一致性（两边冷缓存） | 392.1 秒 | 460.1 秒 | +68.0 秒 |
| Kimi 性能第 1 轮（冷）/ 第 2 轮（热） | 438.1 / 442.2 秒 | 402.1 / 362.2 秒 | −36.1 / −80.0 秒 |
| Step-5 一致性（两边冷缓存） | 284.1 秒 | 378.1 秒 | +94.0 秒 |
| Step-5 性能第 1 轮（冷）/ 第 2 轮（热） | 282.1 / 258.1 秒 | 406.2 / 254.1 秒 | +124.1 / −4.0 秒 |

候选冷启动多出的时间是编译这几个函数：Kimi 约 68 秒（捕获上限 64 时约 16 秒），Step-5 约 94~124 秒（捕获上限 128 时约 64 秒）。Kimi 性能测试里候选反而启动更快，是因为它的图捕获只要 230 秒、占 1.5 GiB，基线是 271~311 秒、2.5 GiB：融合后图里的 kernel 更少。

最大尺寸保持 1024、显式指定 11 种尺寸时（7.6 节的配置），分段图只捕获 11 种尺寸，启动 186~188 秒，与捕获上限 64 相同。

**结果说明什么**：1024 主要增加的是启动时间（图捕获多 2~5 分钟）和 1~2 GiB 显存，KV 缓存没有变小。捕获的尺寸数变多对服务性能的影响见 6.4 节和第 7 章。

---

## 6. 加速比（图捕获上限 1024）

每格是“第 1 轮 / 第 2 轮”，每轮里是“基线 → 候选”。加速比 = 基线 ÷ 候选。

### 6.1 Kimi

| 负载 | 吞吐 token/s | 吞吐加速比 | TPOT 均值 ms | TPOT 加速比 | TTFT 均值 s | TTFT 加速比 |
|---|---|---|---|---|---|---|
| qps8 | 338.7→365.8 / 353.0→365.0 | 1.080x / 1.034x | 115.4→104.5 / 113.2→106.3 | 1.104x / 1.065x | 14.1→13.4 / 12.7→13.0 | 1.058x / 0.980x |
| qps16 | 295.5→311.4 / 323.6→340.6 | 1.054x / 1.052x | 137.7→133.9 / 128.2→120.2 | 1.028x / 1.066x | 30.8→26.0 / 26.2→25.7 | 1.185x / 1.021x |
| inf_c32 | 176.9→127.2 / 177.8→180.2 | 0.719x / **1.014x** | 133.0→170.1 / 131.2→128.1 | 0.781x / **1.025x** | 12.4→21.0 / 12.6→12.7 | 0.589x / **0.985x** |

p95（第 1 轮 / 第 2 轮的加速比）：

| 负载 | TPOT p95 | TTFT p95 | 端到端延迟均值 |
|---|---|---|---|
| qps8 | 1.085x / 1.037x | 1.071x / 0.975x | 1.089x / 1.037x |
| qps16 | 1.116x / 1.053x | 1.046x / 1.036x | 1.096x / 1.046x |
| inf_c32 | 0.770x / 1.022x | 0.579x / 0.973x | 0.719x / 1.013x |

3 条贪心 sanity 输入里，基线和候选有 2 条逐字相同。

**结果说明什么**：5 个未受干扰的格子里吞吐快 1.4%~8.0%，TPOT 快 2.5%~10.4%；TTFT 在 −2.0%~+18.5% 之间，三组负载下请求都在排队，TTFT 主要跟着吞吐走。`inf_c32` 第 1 轮的候选是离群值（吞吐低 28%、TTFT 21 秒），见 6.3 节。

### 6.2 Step-5

| 负载 | 吞吐 token/s | 吞吐加速比 | TPOT 均值 ms | TPOT 加速比 | TTFT 均值 s | TTFT 加速比 |
|---|---|---|---|---|---|---|
| qps8 | 494.5→417.9 / 696.1→717.0 | **0.845x** / 1.030x | 80.0→91.7 / 65.0→63.3 | **0.873x** / 1.026x | 8.0→11.1 / 2.1→1.7 | **0.721x** / 1.282x |
| qps16 | 404.4→351.5 / 591.6→601.1 | **0.869x** / 1.016x | 109.6→122.5 / 77.1→75.9 | **0.894x** / 1.015x | 18.9→24.1 / 9.3→9.2 | **0.784x** / 1.007x |
| inf_c32 | 157.1→202.7 / 411.3→421.5 | **1.290x** / 1.025x | 149.9→113.3 / 62.5→60.8 | **1.323x** / 1.028x | 13.8→11.5 / 3.9→3.9 | **1.207x** / 1.012x |

p95（第 1 轮 / 第 2 轮）：

| 负载 | TPOT p95 | TTFT p95 | 端到端延迟均值 |
|---|---|---|---|
| qps8 | 0.840x / 1.057x | 0.683x / 0.964x | 0.824x / 1.050x |
| qps16 | 0.815x / 1.005x | 0.830x / 1.011x | 0.846x / 1.013x |
| inf_c32 | 1.501x / 0.987x | 0.864x / 1.000x | 1.290x / 1.025x |

3 条贪心 sanity 输入里，基线和候选 0 条相同（剪裁权重，输出本身是重复文本）。

**结果说明什么**：第 1 轮整轮不可用（加粗的格子，见 6.3 节）。只有第 2 轮可用：吞吐快 1.6%~3.0%，TPOT 快 1.5%~2.8%，TTFT 基本持平（qps8 的 1.28x 来自基线 2.1 秒对候选 1.7 秒，绝对值小）。

### 6.3 受干扰的测量

| 测量 | 现象 | 判断 |
|---|---|---|
| Step-5 第 1 轮（基线和候选） | 基线自己比第 2 轮慢很多：qps8 494.5 对 696.1 token/s，inf_c32 157.1 对 411.3；TTFT 8.0 秒对 2.1 秒 | 同一配置前后差 30%~60%，这一轮两边的加速比都不能用 |
| Kimi `inf_c32` 第 1 轮（候选） | 候选吞吐 127.2，第 2 轮 180.2；基线两轮都是 177 | 离群值，不用 |

测试期间宿主机上有不属于本容器的 vLLM worker 进程（别的容器的任务）：09:10 在宿主机上看到 3 个 `VLLM::Worker_TP` 进程，按运行时长倒推启动于约 08:42、08:54、09:02，CPU 占用 44%~135%；前两个的启动时间落在 Step-5 第 1 轮里。它们与变慢是否有关没有验证。NPU 这边没有外来进程：选卡脚本记录到的两个“外来进程”查过，一个是本容器一次失败启动留下的未回收 worker，另一个出现在 Kimi 候选启动的那几秒，随后已不存在。

### 6.4 同一天的对照：Kimi 在捕获上限 64 下

**为什么做**：6.1 节两轮的绝对吞吐比性能报告里捕获上限 64 时低得多，需要分清这是捕获上限造成的，还是当天宿主机状态造成的。

**怎么做**：同一天 09:23~09:37 UTC，让 Kimi 在捕获上限 64 下再测一轮，基线和候选各起一次；负载、启动参数、环境变量与 1024 那次完全相同，只把 `max_cudagraph_capture_size` 换成 64。选卡脚本记录为全程独占。同时在宿主机上每 30 秒记录一次负载均值。

| 负载 | 吞吐 token/s（64） | 吞吐加速比（64） | 吞吐 token/s（1024，第 1 轮 / 第 2 轮） | 吞吐加速比（1024） |
|---|---|---|---|---|
| qps8 | 509.4 → 634.0 | 1.244x | 338.7→365.8 / 353.0→365.0 | 1.080x / 1.034x |
| qps16 | 521.5 → 627.3 | 1.203x | 295.5→311.4 / 323.6→340.6 | 1.054x / 1.052x |
| inf_c32 | 354.7 → 379.8 | 1.071x | 176.9→127.2 / 177.8→180.2 | 0.719x / 1.014x |

| 负载 | TPOT 均值 ms（64） | TPOT 加速比（64） | TPOT 加速比（1024） | TTFT 均值 s（64） | TTFT 加速比（64） | TTFT 均值 s（1024，基线） |
|---|---|---|---|---|---|---|
| qps8 | 99.8 → 77.0 | 1.296x | 1.104x / 1.065x | 1.5 → 1.0 | 1.438x | 12.7~14.1 |
| qps16 | 89.9 → 72.4 | 1.242x | 1.028x / 1.066x | 10.4 → 8.2 | 1.263x | 26.2~30.8 |
| inf_c32 | 72.7 → 69.1 | 1.052x | 0.781x / 1.025x | 4.5 → 3.9 | 1.155x | 12.4~12.6 |

p95 的加速比（64，qps8 / qps16 / inf_c32）：TPOT 1.271x / 1.261x / 1.066x，TTFT 2.333x / 1.290x / 1.070x。启动时间：基线 186.1 秒、候选 204.1 秒；图捕获 20 秒、0.66 GiB（基线），28 秒、0.44 GiB（候选）。

宿主机负载与各组负载的时间对照（1 分钟负载均值，宿主机 192 核）：

| 时段（UTC） | 正在跑的负载 | 负载均值 |
|---|---|---|
| 09:22~09:28 | 基线启动、qps8、qps16 的前半 | 24~35 |
| 09:28~09:31 | 基线 qps16 的后半、inf_c32 | 104 → 206 → 82 |
| 09:31~09:36 | 候选启动、qps8、qps16 | 62 → 39 |
| 09:36~09:38 | 候选 inf_c32 | 59 → 208 → 216 |

宿主机上属于其他容器的 `VLLM::Worker_TP` 进程在这段时间里始终有 1194~1198 个，CPU 合计 850%~1300%，高峰不是它们的 CPU 造成的；高峰的来源没有查。

**结果说明什么**：

1. **同一天里，1024 的基线比 64 的基线慢得多。** qps8 吞吐 509.4 对 338.7~353.0（低 31%~34%），qps16 521.5 对 295.5~323.6（低 38%~43%），inf_c32 354.7 对 176.9~177.8（低 50%）；qps8 的首 token 延迟 1.5 秒对 12.7~14.1 秒。
2. **这个差别不是宿主机负载造成的。** 64 下的基线 inf_c32 整组都落在负载高峰里（负载均值 104~206），吞吐 354.7，与 12 月 4~5 日的 358.5 相同；1024 下的 inf_c32 只有 177。
3. **融合的收益在 64 下明显更大。** 吞吐 1.071x~1.244x、TPOT 1.052x~1.296x；1024 下只有 1.014x~1.080x 和 1.025x~1.104x。
4. **64 下的基线今天比 12 月 4~5 日低，候选相同。** qps8 基线 509.4 对 572.0~616.7，qps16 基线 521.5 对 565.0~562.7（低 11%~18%）；候选 634.0 对 633.9~676.2、627.3 对 628.6~629.0；inf_c32 两边都与当时相同（基线 354.7 对 358.5，候选 379.8 对 395.6~396.3）。所以今天 64 下的加速比（qps8、qps16 为 1.20x~1.24x）比性能报告里的 1.10x~1.11x 大，差别来自基线。64 下只有这一轮。

### 6.5 与性能报告里 64/128 数据的并排对照

Step-5 没有同一天的对照，只能和 12 月 4~5 日的数据并排看；配置相同，只是捕获上限不同（Kimi 64、Step-5 128）。

| | 基线吞吐 token/s（64/128） | 基线吞吐 token/s（1024） | 变化 | 吞吐加速比（64/128） | 吞吐加速比（1024，未受干扰的格子） |
|---|---|---|---|---|---|
| Kimi qps8 | 572.0 / 616.7 | 338.7 / 353.0 | −41%~−43% | 1.102x / 1.115x | 1.080x / 1.034x |
| Kimi qps16 | 565.0 / 562.7 | 295.5 / 323.6 | −43%~−48% | 1.102x / 1.105x | 1.054x / 1.052x |
| Kimi inf_c32 | 358.5 / 358.2 | 176.9 / 177.8 | −50% | 1.105x / 1.106x | 1.014x |
| Step-5 qps8 | 777.7 / 775.9 | 494.5 / 696.1 | −10%（取第 2 轮） | 1.037x / 1.041x | 1.030x |
| Step-5 qps16 | 793.4 / 795.3 | 404.4 / 591.6 | −25%（取第 2 轮） | 1.031x / 1.025x | 1.016x |
| Step-5 inf_c32 | 556.2 / 551.9 | 157.1 / 411.3 | −26%（取第 2 轮） | 1.049x / 1.055x | 1.025x |

Step-5 基线的首 token 延迟：qps8 从 0.5 秒变成 2.1 秒（第 2 轮）。

**结果说明什么**：Step-5 在 1024 下可用的一轮里，基线吞吐比 128 时低 10%~26%，首 token 延迟变大，融合的收益也变小，方向与 Kimi 相同；但这是跨天的对比，Step-5 只有一轮可用。

---

## 7. 捕获上限 1024 下基线变慢的原因

本章的测量都用基线配置（不带编译后端）和 Kimi（TP=4），被测对象是单条 4000 token 的请求（`max_tokens=1`，prompt 用 token id 给出）：每次请求是一步不使用捕获图的前向（4000 超过捕获上限），它的 280 次 all-reduce 都是现算的。这样的请求在捕获上限 64 下用 1.04 秒，在捕获上限 1024（默认配置）下用 3.0~3.4 秒（不带 profiler 的 7 次测量；另有两次恰逢抓线程快照，4.1 秒和 4.6 秒，不计）。

### 7.1 排除显存分配器

**为什么做**：上限 1024 时图占用的显存从 0.6 GiB 涨到 1.5~2.5 GiB，先看变慢是不是显存分配造成的。

**怎么做**：4000 token 单条请求，两个捕获上限各用两种显存分配器设置各测一遍（`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`，以及不设置这个变量）。每遍预热一轮后测两轮。

| 4000 token 单条请求 | `expandable_segments:True` | 分配器默认设置 |
|---|---|---|
| 捕获上限 64 | 1.044 / 1.043 秒 | 1.041 / 1.040 秒 |
| 捕获上限 1024 | 3.46 / 3.55 秒 | 5.66 / 3.37 秒 |

**结果说明什么**：变慢只跟捕获上限有关，和显存分配器无关。

### 7.2 排除设备计算和通信的数据量

**为什么做**：确认多出来的约 2 秒是不是花在设备上。

**怎么做**：用服务自带的 profiler 抓 4000 token 的请求，对比捕获上限 64 和 1024（各取一个 rank 的同一步：64 取 rank 0，1024 取 rank 3）。这一步的原始 trace 没有保留，下表来自保留下来的文字分析结果（第 9 章）。

| 4000 token 的一步 | 捕获上限 64 | 捕获上限 1024 |
|---|---|---|
| 整步时间 | 1044.0 毫秒 | 4242.7 毫秒 |
| 设备上有任务在执行的时间 | 1036.6 毫秒（99%） | 1042.9 毫秒（25%） |
| 计算流上的时间（profiler 的分类统计） | 881.2 毫秒 | 881.3 毫秒 |
| 设备任务数 | 33507 | 33507 |
| all-reduce 次数 | 280 | 280 |
| 每次 all-reduce 的两类主要设备任务：数量 × 单个时长 | 41 × 0.32 毫秒，2 × 2.40 毫秒 | 41 × 0.27 毫秒，2 × 1.46 毫秒 |

每次 all-reduce 的数据量（57 MB 或 28.7 MB）和所用算子在两种配置下相同。

**结果说明什么**：设备上的计算量和通信的数据量都没有变，上限 1024 时设备有约 3.2 秒没有任务可做。多出来的时间是在等。

### 7.3 时间落在 all-reduce 的主机调用上

**为什么做**：设备在等，就要看主机是不是发得慢。一步里有 280 次 all-reduce，先看每一次的主机调用花了多久。

**怎么做**：上限 1024（默认配置）下抓一条 4000 token 的请求，把 4 个 rank 的 trace 各导出一份，按 all-reduce 逐次对齐（4 个 rank 的时间戳来自同一台主机的时钟，可以直接比较）。对每次 all-reduce 记录：主机调用开始的时刻、这张卡的设备可以开始这次 all-reduce 的时刻（通信流上等待任务的开始）、这次 all-reduce 结束的时刻（4 个 rank 上相差不超过 0.009 毫秒）、主机调用返回的时刻。

| rank | 最后到的次数 | 平均比最早的 rank 晚到 | 设备上的等待 | 主机调用平均 / 最短时长 | 发出调用相对最早的 rank 就绪 |
|---|---|---:|---:|---:|---:|
| 0 | 0 / 279 | 0.00 毫秒 | 8.09 毫秒 | 6.29 / 4.97 毫秒 | 早 664 毫秒 |
| 1 | 0 / 279 | 0.06 毫秒 | 8.03 毫秒 | 5.47 / 4.34 毫秒 | 早 666 毫秒 |
| 2 | 1 / 279 | 0.08 毫秒 | 8.01 毫秒 | 6.83 / 5.17 毫秒 | 早 613 毫秒 |
| 3 | 278 / 279 | 7.49 毫秒 | 0.60 毫秒 | 10.89 / 7.12 毫秒 | 晚 4.58 毫秒 |

相邻两次 all-reduce 结束时刻的平均间隔是 11.23 毫秒，其中 10.65 毫秒是在等最后到的 rank，0.59 毫秒是 all-reduce 本身。

主机调用的内部：先做约 0.07 毫秒的事（在计算流上登记通知、启动 HCCL 的 AICPU 内核、在通信流上等这个通知），之后直到返回没有任何 CANN 接口调用。连续 4 次调用的时长，rank 1 是 5.19、5.20、5.16、5.36 毫秒，rank 0 是 5.44、5.38、5.28、5.50 毫秒。

rank 3 上，279 次调用全部在 all-reduce 结束之后才返回，平均晚 7.38 毫秒（中位数 7.37，p90 10.71）；从 all-reduce 结束到调用返回，这张卡上执行的任务数是 0；没有一次调用是在某个设备任务结束后 2 毫秒内返回的（57 次在 2~5 毫秒内，222 次超过 5 毫秒）。

**结果说明什么**：

1. **时间是在等 rank 3。** 其余 3 个 rank 的设备每次都先就绪，平均等 8 毫秒；all-reduce 本身只要 0.6 毫秒。
2. **等的不是通信，也不是本卡的设备。** rank 0~2 的调用在本卡设备就绪之前 0.6 秒就返回了；rank 3 的调用在本卡的 all-reduce 结束、设备上已经没有任务之后，还要再停 7 毫秒。
3. **每次主机调用有 5 毫秒左右的固定等待**（4 个 rank 的最短时长是 4.3~7.1 毫秒），这是多出来的时间的来源。

### 7.4 主机线程在等什么

**为什么做**：7.3 节的等待在 profiler 里看不到内部（调用里没有接口调用），改从线程本身看。

**怎么做**：不开 profiler，让服务连续处理 4000 token 的请求，期间用 py-spy 抓模型线程（执行 `execute_model` 的线程）的原生调用栈，同时读取 torch_npu 下发线程和模型线程所在的系统调用并记录两个线程的处理器时间。共两次（14:52~15:01 UTC、15:20~15:29 UTC）。

涉及的代码（torch_npu 2.13.0.post1+gitd48bd73，`csrc/core/npu/`）：

- `TASK_QUEUE_ENABLE` 默认是 1（`register/OptionsManager.cpp:647`）。开启时，调用算子的线程不直接调 CANN 接口，而是把任务放进所在设备的任务队列（`NPUQueue.cpp:557` 的 `Enqueue`），由一个名为 `acl_thread` 的线程逐个取出执行（`NPUQueue.cpp:426` 的 `ReadQueue`、`:853` 的 `StartConsume`，线程名在 `NPUAffinityController.cpp:45`）。队列容量是 4096 个任务（`NPUQueue.cpp:156`），满了以后放任务的线程在 `eventfd_read` 上等（`NPUQueue.cpp:673`）。
- all-reduce 也走这个队列：`distributed/ProcessGroupHCCL.cpp:5685` 用 `OpCommand::RunOpApiV3("HcclAllreduce", …)` 把 `hcclAllReduce` 放进队列。所以 7.3 节的主机调用，就是 `acl_thread` 上 `HcclAllReduce` 的时长。

结果：

1. 模型线程落在前向里的调用栈快照共 12 张（rank 2 三张、rank 3 九张），全部停在同一处：`read ← eventfd_read ← c10_npu::Repository::Enqueue`，即在等任务队列腾出位置。其中 7 张来自普通算子的下发（`OpCommand::RunOpApiV2`，如 `copy_`、`_foreach_add`），3 张来自 all-reduce 之后记录事件（`Future::markCompleted → NPUGuardImpl::record`），2 张来自 all-reduce 的工作对象析构时销毁事件。
2. 12 秒窗口内各线程的处理器时间和系统调用如下（rank 3 正在被抓快照，不计）：

| | rank 0 | rank 1 | rank 2 |
|---|---|---|---|
| `acl_thread` 的处理器时间 | 10.06 秒 | 10.09 秒 | 10.35 秒 |
| 其中睡眠（`clock_nanosleep`） | 50.0% | 50.0% | 49.9% |
| 其中队列空、等新任务（读 eventfd） | 7.6% | 7.5% | 6.6% |
| 其余（在用户态运行等） | 42.4% | 42.5% | 43.4% |
| 模型线程的处理器时间 | 2.48 秒 | 2.45 秒 | 2.59 秒 |
| 模型线程等下一条请求（`ppoll`） | 58.2% | 58.2% | 50.8% |
| 模型线程等任务队列（`read`） | 18.2% | 18.5% | 24.9% |
| 其余（在用户态运行等） | 23.5% | 23.2% | 23.8% |

每个 worker 进程有两个 `acl_thread`，第二个的处理器时间是 0。

**结果说明什么**：`acl_thread` 被占满（一整个核），一半时间在睡眠，其余时间在运行或等新任务。结合 7.3 节：它每处理一次 all-reduce，`HcclAllReduce` 让它等待 5 毫秒以上，这段时间它不能下发排在后面的算子；任务队列（4096 个）被填满，模型线程只能在 `Enqueue` 里等。一步 280 次 all-reduce，光这个等待就超过 1.4 秒，所以整步从 1.04 秒变成 3 秒以上。

### 7.5 等待时间和图捕获尺寸数的关系

**为什么做**：7.4 节说明了变慢的形式，没有说明为什么上限开到 1024 才出现。上限 1024 和 64 有两个差别：最大尺寸，以及捕获的尺寸数（83 对 11）。把这两个分开。

**怎么做**：下表后三种配置各起一次服务，预热两次后测 5 次 4000 token 单条请求。

| 配置 | 分段图捕获的尺寸数 | 启动（就绪为止） | 4000 token 单条请求 | 比上限 64 多出的时间 ÷ 280 次 all-reduce |
|---|---|---:|---|---:|
| 上限 64 | 11 | 188 秒 | 1.040~1.042 秒 | — |
| 上限 1024，显式指定 11 种尺寸 | 11 | 188 秒 | 1.042~1.047 秒 | ≈ 0 |
| 上限 512，默认尺寸 | 51 | 290 秒 | 1.365~1.430 秒 | ≈ 1.3 毫秒 |
| 上限 1024，默认尺寸 | 83 | 458 秒 | 3.0~3.4 秒 | ≈ 7~8 毫秒 |

最后一列是推断：把多出的时间全部算到 280 次 all-reduce 的主机等待上，与 7.3 节实测的调用时长（最短 4.3~7.1 毫秒）相符。上限 64 那一行的延迟取自 7.1 节分配器默认设置的两轮；上限 1024 默认配置那一行取自本章开头说的 7 次测量。

**结果说明什么**：最大尺寸是 1024 时，只要显式把捕获的尺寸数限制在 11 种，就没有变慢；变慢的程度随捕获的尺寸数增加。决定变慢的是捕获的尺寸数，不是最大尺寸。

### 7.6 可用的配置：最大 1024、11 种尺寸

**为什么做**：把上限开到 1024 的目的是让 1024 token 以内的前向都走捕获好的图、减少主机下发。上一节说明这个目的和“不变慢”可以同时满足，这里确认它在各种请求长度和并发下都正常。

**怎么做**：`--compilation-config '{"max_cudagraph_capture_size":1024,"cudagraph_capture_sizes":[1,2,4,8,16,32,64,128,256,512,1024]}'`，显存分配器用 `expandable_segments:True`。测法：单条请求取若干 prompt 长度，以及 4、8、16、32 条 512 token 同时到达和 8 条 1024 token 同时到达，都记到首 token 为止的时间；预热一轮后取两轮。对照两列是同样的测法在另外两种配置下的结果（分配器默认设置）。

| 请求（毫秒，两轮） | 上限 1024、11 种尺寸 | 上限 64 | 上限 1024、默认尺寸 |
|---|---|---|---|
| 16 token 单条 | 108 / 110 | 103 / 117 | 636 / 563 |
| 512 token 单条 | 172 / 171 | 203 / 199 | 765 / 721 |
| 1024 token 单条 | 291 / 289 | 288 / 288 | 964 / 895 |
| 1040 token 单条 | 308 / 305 | 306 / 305 | 5635 / 3033 |
| 4000 token 单条 | 1042 / 1040 | 1041 / 1040 | 5666 / 3367 |
| 4 条 × 512 token | 579 / 616 | 620 / 673 | 4201 / 3807 |
| 8 条 × 512 token | 1039 / 1040 | 1066 / 1063 | 3841 / 5063 |
| 16 条 × 512 token | 2005 / 2001 | 2030 / 2027 | 8771 / 7393 |
| 32 条 × 512 token | 3922 / 3923 | 3951 / 3951 | 14381 / 14434 |
| 8 条 × 1024 token | 2024 / 2025 | 2052 / 2029 | 7762 / 9575 |

启动（就绪为止）186.1 秒；上限 64 是 188.1 秒，上限 1024 默认配置是 454~458 秒。

**结果说明什么**：这个配置下各长度和并发的延迟与上限 64 相同或更好（512 token 的单条请求快 15%，并发组快 1%~7%），启动时间与上限 64 相同。本文第 6 章的加速比和第 4 章的 token 一致性没有在这个配置下测量。

### 7.7 尚未解释的现象

1. **HCCL 在等什么、捕获好的图通过什么途径影响图外的 all-reduce**：没有定位。已经确定的是：等待发生在 `acl_thread` 上的 `HcclAllReduce` 里、算子已经下发之后（7.3、7.4 节）；等待的形式是睡眠（`clock_nanosleep`）；等待的时长随图捕获的尺寸数增加（7.5 节）；而被测的那一步不回放任何图，这些图只是存在。HCCL 是闭源库，等待处的调用栈没有取到。一个没有验证的推测：每种尺寸的图里有 280 次 all-reduce，捕获时 HCCL 要为它们保留资源（通知号之类），并且只要图还在就一直占用；捕获的尺寸多了以后，不在图里的 all-reduce 要等这些资源释放。
2. **为什么 1024 下收益变小**：基线变慢的部分（7.3~7.5 节）不在被融合的函数里；整步时间变成约 3 倍以后，融合省下的时间占整步的比例相应变小。这是推断，没有单独验证；在 11 种尺寸的配置下测加速比可以直接检验（7.6 节）。
3. **Step-5 候选在只有一个请求时解码很慢**：一致性测试里 8 条输入逐条发送，基线生成用了 32.9 秒，候选 68.5 秒；服务日志里每 10 秒一条的生成吞吐，基线是 13.8、26.6 token/s，候选是 3.6、2.6、9.0、12.4 token/s。生成期间没有重新编译或自动调优的日志，图捕获也正常（83 个分段尺寸、11 个整图尺寸都成功）。捕获上限 128 时（12 月 7 日 04:30 UTC 的验证运行）候选和基线的生成时间相同（26.4 秒对 25.6 秒）。Kimi 没有这个现象（35.4 秒对 36.9 秒）。原因没有查；这次性能测试的最小并发是 8，测不出单请求的情况。
4. **捕获上限 64 下今天的基线比 12 月 4~5 日低 11%~18%，候选相同**（6.4 节）。原因没有查。一个没有验证的可能：当天宿主机上其他容器的 vLLM 进程约 1200 个，基线每步下发的 kernel 更多，受宿主机繁忙的影响更大。

---

## 8. 局限

- **性能数据受干扰**：Step-5 第 1 轮和 Kimi `inf_c32` 第 1 轮不可用，Step-5 实际只有一轮可用数据，不满足“每格至少两遍”。
- **Step-5 没有同一天的对照**：Step-5 在 1024 与 128 之间的对比是跨天的。Kimi 的 64 对照也只有一轮，其中基线与 12 月 4~5 日相差 11%~18%。
- **变慢的原因只在 Kimi（TP=4）上定位**：Step-5 没有做第 7 章的测量，也没有测 11 种尺寸的配置。
- **图影响 all-reduce 的途径没有定位**（7.7 节）：“等待时长随捕获的尺寸数增加”只有 11、51、83 种三个点，没有在 256 等中间值或更多尺寸数上测，HCCL 等待处的调用栈没有取到。
- **线程快照的样本少**：落在前向里的模型线程调用栈快照共 12 张，rank 0、rank 1 在前向里没有快照。
- **11 种尺寸的配置只测了延迟**：没有测加速比和 token 一致性。
- **单请求解码没有测**：只有 7.2 节的现象。
- **只测了 `inductor` 这一个后端**。
- **任务集精度没有做**：token 一致性只说明输出分布的变化，模型能力是否退化需要 GSM8K / MMLU 这类分数。
- **Step-5 是剪裁权重加关闭 `sparse_config` 的配置**，不是原生模型。

---

## 9. 产物

- **代码**（容器与本地 `inductor-meta-worktree/vllm-ascend` 一致，均未提交）：`vllm_ascend/compilation/torch_compile.py`（新增）、`vllm_ascend/models/kimi_k3/kimi_k3.py`（+18）、`vllm_ascend/ops/fused_moe/moe_mlp.py`（+2）、`vllm_ascend/models/step5/model.py`（+76）、`vllm_ascend/platform.py`（1 行）、`tests/ut/compilation/test_torch_compile.py`（新增）。
- **脚本**（`server-scripts/20261204_breakable_local_inductor/`）：`final_cap1024.sh`（整个批次）、`final_cap64_kimi.sh`（同一天的 64 对照）、`host_sampler.sh`（宿主机负载采样，在宿主机上运行）、`precision_logprobs.py`（一致性采集与比较，`--leaf-switch backend`）、`run_breakable_bench.py`（ABAB，`--candidate-backend`）、`bitwise_compare.py`、`final_report_tables.py`、`pr_perf_metrics.py`、`pr_perf_timeline.py`、`pr_hist_summary.py`、`pr_sites_check.py`（CPU 上检查两处改动）、`pr_compile_forward_native*.py`（CPU 上验证共用编译和分支编译）。
- **变慢原因的测量（第 7 章）**：抓取脚本 `pr_prefill_latency.py`（`run_pr_prefill_latency.sh`，各种长度的单条请求和并发组）、`pr_profile_one.py`（`run_pr_profile_one.sh`，一条请求的 trace 并导出 4 个 rank）、`pr_capture_sizes.py`（`run_pr_capture_sizes.sh`、启动器 `run_pr_capture_sizes_1.sh`，几种图捕获配置）、`pr_ladder_s11_job.sh`（11 种尺寸配置下的延迟阶梯）、`pr_probe_server.py` 加 `pr_host_probe.py`（`run_pr_host_probe.sh`，不开 profiler 时抓线程调用栈和系统调用）；分析脚本 `db_rank_align.py`（`pr_rank_align.sh`，各 rank 的 all-reduce 逐次对齐）、`db_ar_full.py`（`pr_ar_full.sh`，一次 all-reduce的主机与设备时间线）、`db_threads.py`、`pr_probe_analyze.py`、`pr_probe_stacks.py`、`dump_threads_summary.py`。py-spy 0.4.4 解包在服务器的 `work_local_inductor/pyspy/`，没有装进环境。
- **变慢原因的数据**：服务器 `results/pr_prefill_latency/run2/`、`run3_alloc/`、`run4_cap1024_s11/`，`results/pr_profile_one/cap1024_20261207a/`（一条请求的 trace 和 4 个 rank 的导出库，593 MB），`results/pr_host_probe/cap1024_20261207a/`、`cap1024_20261207b/`（线程调用栈快照和系统调用统计），`results/pr_capture_sizes/run1/`；本地 `server-results/breakable-local-inductor/20261207_final_cap1024/` 下的 `console_*.log`、`trace_one_*.txt`、`host_probe*_stacks.txt`、`dump_rank2_005.txt`。7.2 节那一次 profiler 抓取（上限 64 和 1024 各 4 种请求）的原始数据没有保留，只有文字分析结果（`trace_step_timeline_cap1024_rank3_cap64_rank0.txt`、`trace_analysis_cap1024.txt` 等）。
- **原始数据**：服务器 `work_local_inductor/results/final_cap1024/`；本地 `server-results/breakable-local-inductor/20261207_final_cap1024/`（`console.log`、`final_cap1024_small.tgz`、`report_tables.txt`）。
- **对比用的旧数据**：服务器 `results/abab_kimi_k3_tp4_v2/`（Kimi，捕获上限 64）、`results/ablation_step5_norm_only/`（Step-5 Norm 链，捕获上限 128）、`results/precision_{kimi,step5}_perprompt/`（一致性对照）。
