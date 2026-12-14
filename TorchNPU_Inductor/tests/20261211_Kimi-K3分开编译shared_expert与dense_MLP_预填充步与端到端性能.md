# Kimi-K3 的 shared expert 与 dense MLP 分开编译：预填充步与端到端性能

测试日期：2026-12-11。机器 a5-28-alt，容器 `inductor_master1120_z00896543_20261203`，模型 `Kimi-K3-expert16-top8-100B-CountBenchQA`，TP=4。

## 结论

1. **变慢的原因**。Breakable 图下用 Inductor 编译 SituGLU 时，dense MLP 和 shared expert 的计算图相同，dense MLP 先编译，shared expert 编译时命中 Inductor 的 FX 图缓存，拿到的是按 dense MLP 的形状选出来的 kernel。所以 token 多的步里 shared expert 的融合 kernel 比 eager 还慢。
2. **分开编译后的 kernel 时间**。让两者各自编译后，预填充步（4003 个 token）里 shared expert 的融合 kernel 从每次约 259 µs 降到约 52.6 µs，dense MLP 不变（254 µs）。微基准里单独编译的结果是 55.2 µs，两者一致。
3. **步内的变化**。4003 个 token 的预填充步，计算时间 838.66 → 819.95 ms（−18.7 ms，−2.2%），步长 1001.46 → 989.39 ms（−12.1 ms）。3264 个 token 的预填充步，这个 kernel 从 19,356.1 → 4,432.8 µs。解码步变慢：批量 64 时这个 kernel 每次调用多 0.8 µs（每步 760 → 825 µs），批量 8～32 时多 1.4～1.6 µs；单卡微基准独立测到了同样的结果。
4. **端到端**。三组负载的输入长度是 512 或 1024 个 token，解码占了 90% 以上的运行时间，分开编译只省预填充步的 2%。预填充省下的时间和解码步多出的时间都是 0.1% 量级，净效果分辨不出来。实测两种配置的加速比相同：不分开是 1.080x / 1.097x～1.098x / 1.096x，分开是 1.080x / 1.093x～1.102x / 1.091x～1.096x（见第 4 节）。
5. **精度**。不编译对分开编译，8 条输入全部 token 相同，官方前 3 个 token 判据 8/8 通过。

端到端吞吐加速比（基线是不编译 SituGLU 的 Breakable 图）：

| 负载 | 不分开（分支上的做法） | 分开 |
|---|---:|---:|
| `qps8_512_256` | 1.080x | 1.080x（两轮相同） |
| `qps16_512_256` | 1.097x ～ 1.098x | 1.093x ～ 1.102x |
| `inf_c32_1024_256` | 1.096x | 1.091x ～ 1.096x |

每轮是一次基线、一次候选的启动：分开有两轮，不分开有一轮（另一轮里有两次启动偏慢，原因没有查清，那一轮不在表里）。逐轮的数见第 4 节。

## 1. 问题与原因

### 1.1 两处调用

Kimi-K3 的第 0 层是 dense MLP，其余 92 层是 MoE，每层的 MoE 带一个 shared expert。dense MLP 和 shared expert 的激活函数都是 `SituAndMul`（`vllm/model_executor/layers/activation.py`），形状如下（TP=4，每个 rank 上）：

| 位置 | 每层的调用次数 | 输入形状 | 输出形状 |
|---|---:|---|---|
| dense MLP | 第 0 层，每步 1 次 | `[token 数, 16896]` | `[token 数, 8448]` |
| shared expert | 92 层，每步 92 次 | `[token 数, 3072]` | `[token 数, 1536]` |

分支 `hanya/feature/inductor_breakable_1210` 上，`vllm_ascend/models/kimi_k3/kimi_k3.py` 的 `_maybe_compile_kimi_situ` 对两者的 `act_fn` 做同一件事：

```python
if isinstance(act_fn, SituAndMul) and torch_compile_requested():
    act_fn.forward_native = torch_compile()(act_fn.forward_native)
```

`torch_compile()` 是 `vllm_ascend/compilation/torch_compile.py` 里的装饰器，最终调用的是 `torch.compile(fn, backend="inductor", dynamic=True, fullgraph=True)`。

### 1.2 原因：FX 图缓存

两者的计算图相同（同样的 Slice、Cast、Divs、Tanh、Muls、Mul、Sigmoid）。dense MLP 在第 0 层，先被编译；shared expert 编译时，Inductor 的 FX 图缓存按计算图的内容查找，找到 dense MLP 的产物并直接使用，不再按自己的形状重新编译。产物里的分块是按 dense MLP 的形状选的，用在 shared expert 的形状上效率很低。

把两个调用点换成两个函数（函数体相同）并不能让它们分开：计算图还是相同的，缓存照样命中。实测这样改之后，缓存里 8 份融合 kernel 产物的来源全是 dense MLP 的函数，shared expert 的函数一份也没有，性能与不分开时完全相同。

让两者真正分开需要两个条件同时满足：两个调用点经过不同的函数，并且关闭 FX 图缓存（`torch._inductor.config.fx_graph_cache = False`）。

### 1.3 微基准

单卡，`bench_split_1211.py`。两个函数体相同的函数分别代表两个调用点，按表中的顺序各自调用一次完成编译，然后计时。`cache_on` 和 `shared_first` 的缓存开着，`cache_off` 关闭。每个用例是一个独立的进程和一个空的 Inductor 缓存目录。

| 用例 | shared expert `[4003, 3072]` | dense MLP `[4003, 16896]` | shared 的首次调用 |
|---|---:|---:|---:|
| 缓存开，dense MLP 先 | 240.2 µs | 257.7 µs | 0.1 秒（没有编译，直接用了 dense MLP 的产物） |
| 缓存关，dense MLP 先 | **55.2 µs** | 256.1 µs | 2.8 秒 |
| 缓存开，shared expert 先 | 57.6 µs | 320.5 µs | dense MLP 0.1 秒 |
| eager（`forward_native`，不编译） | 151.0 µs | 1,110 µs | |

- 三个用例的编译结果都与 eager 逐位相同。
- 缓存开着时，后编译的一方总是拿到先编译的一方的产物：dense MLP 先编译，shared expert 是 240 µs；shared expert 先编译，dense MLP 从 258 µs 变成 321 µs。
- 合适的顺序是 dense MLP 先编译、shared expert 单独编译：dense MLP 每步只调用 1 次，shared expert 调用 92 次。

### 1.4 解码形状的微基准

同一张卡、同一个进程里，让 shared expert 的输入 `[行数, 3072]` 分别走两种 kernel：一种是 FX 图缓存开着时编译的函数（它拿到 dense MLP 的 kernel，即服务里 `merged` 的做法），另一种是关掉缓存后编译的另一个函数（自己的 kernel，即 `split`）。时间是 NPUGraph 回放的时间，每次回放 100 次调用取平均，表中是 6 次回放的中位数，两种 kernel 交替测量。采集时卡上没有别的进程。

| 行数 | 用 dense MLP 的 kernel（`merged`） | 自己的 kernel（`split`） | 差 | eager |
|---:|---:|---:|---:|---:|
| 1 | 1.23 µs | 1.23 µs | 0 | 12.44 µs |
| 8 | 4.60 µs | 6.22 µs | +1.62 µs（+35%） | 17.63 µs |
| 16 | 4.80 µs | 6.23 µs | +1.44 µs（+30%） | 18.91 µs |
| 32 | 5.18 µs | 6.62 µs | +1.44 µs（+28%） | 23.52 µs |
| 64 | 5.97 µs | 6.77 µs | +0.80 µs（+13%） | 28.51 µs |
| 128 | 9.68 µs | 6.93 µs | −2.75 µs（−28%） | 30.90 µs |

- 两种 kernel 的输出都与 eager 逐位相同。
- 每个中位数对应的范围很窄（行数 64：5.94～5.97 µs 对 6.74～6.77 µs），每次回放里的第一次偶尔偏高，已被中位数排除。
- 行数 64 时多 0.80 µs，与 5.1 节服务里的数（每次 8.2 → 8.9 µs）一致。
- 行数少的时候自己那份 kernel 更慢，行数多时反过来；与 1.3 节 4003 行时 240 → 55 µs 的方向一致。

## 2. 测法

### 2.1 代码

| 仓库 | 版本 | 内容 |
|---|---|---|
| vllm-ascend | fork 分支 `hanya/feature/inductor_breakable_1210`，`c41fb3c29` | Breakable 图下的局部 compile（Kimi 的两处 SituGLU、Step-5） |
| torch_npu | fork 分支 `hanya/feature/inductor_pointwise_parity_1210`，`846da88f2e`，安装版本 `2.13.0.post1+git846da88` | tanh、sigmoid、除以标量的精度对齐 |

安装目录里 torch_npu 的三个文件（`npu_triton_helpers.py`、`codegen/triton.py`、`lowering.py`）的 md5 与分支源码树逐个相同（`92d7e5f1` / `38bdd858` / `fb2bce43`）。

分开编译用一个临时改动实现，只改 `kimi_k3.py`，由环境变量 `VLLM_ASCEND_LOCAL_INDUCTOR=split` 打开：

```python
_SITU_SPLIT = os.environ.get("VLLM_ASCEND_LOCAL_INDUCTOR") == "split"
if _SITU_SPLIT:
    import torch._inductor.config as _inductor_config

    _inductor_config.fx_graph_cache = False


def _situ_dense(self, x):
    return SituAndMul.forward_native(self, x)


def _situ_shared(self, x):
    return SituAndMul.forward_native(self, x)


def _maybe_compile_kimi_situ(act_fn, dense: bool = False) -> None:
    if isinstance(act_fn, SituAndMul) and torch_compile_requested():
        if _SITU_SPLIT:
            fn = _situ_dense if dense else _situ_shared
            act_fn.forward_native = types.MethodType(torch_compile()(fn), act_fn)
            return
        act_fn.forward_native = torch_compile()(act_fn.forward_native)
```

dense MLP 的调用点传 `dense=True`。变量不设时，代码与分支相同。

### 2.2 配置

| 配置 | 含义 |
|---|---|
| `off` | Breakable 图，SituGLU 不编译（端到端的基线，也是精度对比的参照） |
| `merged` | 两处 SituGLU 都编译，dense MLP 和 shared expert 共用一份产物（分支上的做法） |
| `split` | 两处 SituGLU 都编译，dense MLP 和 shared expert 各自编译 |

候选服务是否真的分开了，看两样：`split` 的候选编出的 shared expert 与 dense MLP 位置的 kernel 源码是 48 份，`merged` 是 24 份；路由专家位置的 kernel 源码两者都是 12 份。

### 2.3 端到端

`run_breakable_bench.py`，每轮一次基线、一次候选，模型参数与 2026-12-09、12-10 相同：`--max-model-len 4096 --max-num-seqs 64 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.90 --capture-size 64`。负载三组：

| 负载 | QPS | 输入 token | 输出 token |
|---|---:|---:|---:|
| `qps8_512_256` | 8 | 512 | 256 |
| `qps16_512_256` | 16 | 512 | 256 |
| `inf_c32_1024_256` | 不限，并发 32 | 1024 | 256 |

配置通过 `--tags` 传给候选服务（`split` 或 `merged`），基线服务不设这个变量。

### 2.4 精度

`precision_logprobs.py`，逐条发送 8 条输入（4 条官方的短输入、4 条长输入），每条生成 64 个 token，带 top-20 logprob。比较 `off` 与 `split`。

### 2.5 逐步 profile

`profile_sites_1211.py`，每个配置启动一次服务，发固定的一串请求后导出 msprof 数据：

- 第一段：1 条 4003 个 token 的请求，只生成 1 个 token，是一个预填充步（下文称预填充步 A）。
- 停 0.5 秒后第二段：64 条各 51 个 token 的请求同时发出，各生成 7 个 token。

实际窗口是 10 个前向步，与前一份报告（《Breakable 局部 Inductor 的精度对齐与端到端加速比》3.5 节）相同：第 0 步是预填充步 A；第二段里最先到的 1 条请求在第 1 步预填充、第 2 步解码；其余 63 条在第 3 步和它一起处理（预填充步，3264 个 token，下文称预填充步 B）；第 4～9 步是批量 64 的解码步。每步以采样算子 `_categorical_sample_kernel` 为界切分。

采集期间不导出，采完释放卡，导出只用 CPU。`off` 和 `merged` 的数据各采了一次，`split` 的数据另采了一次。

## 3. 精度

`off` 对 `split`：

| 项目 | 结果 |
|---|---|
| token 相同的输入数 | 8 / 8 |
| 文本相同的输入数 | 8 / 8 |
| 官方前 3 个 token 判据 | 8 / 8 通过（短输入 4 / 4，长输入 4 / 4） |
| 首次出现不同 token 的位置 | 无 |
| 全长 64 个位置的 logprob 差 | 在容差内；首个不同 token 之前的最大差为 0.0 |

微基准的三个用例里，编译结果与 eager 逐位相同。

## 4. 端到端

吞吐，单位 tok/s，括号里是加速比（候选 / 基线）。轮次 1 和轮次 2 各在不同的时间跑。

| 配置 | 轮次 | `qps8_512_256` | `qps16_512_256` | `inf_c32_1024_256` |
|---|---|---|---|---|
| `merged` | 1 | 580.89 → **519.45**（不可用） | 565.32 → 620.50（1.098x） | **340.04** → 390.82（不可用） |
| `merged` | 2 | 584.42 → 630.98（1.080x） | 566.06 → 620.76（1.097x） | 357.05 → 391.16（1.096x） |
| `split` | 1 | 580.69 → 627.14（1.080x） | 566.57 → 619.12（1.093x） | 357.40 → 391.60（1.096x） |
| `split` | 2 | 583.17 → 629.99（1.080x） | 566.34 → 624.13（1.102x） | 358.63 → 391.30（1.091x） |

- 加粗的两次启动偏慢，原因没有查清：`merged` 第 1 轮 `qps8` 的候选 519.45 比另外三次正常的 `qps8` 候选（627.14、629.99、630.98）低 17%～18%；`inf_c32` 的基线 340.04 比另外四次正常的 `inf_c32` 基线（357.05～358.63）低约 5%。它们所在的格子不进结论。
- 基线在各轮之间稳定：`qps8` 580.69～584.42，`qps16` 565.32～566.57，`inf_c32` 357.05～358.63（最大值与最小值相差不到 0.7%）。
- 同一种配置的两轮加速比：`split` 是 1.080x / 1.080x、1.093x / 1.102x、1.096x / 1.091x。
- 两种配置的候选吞吐相差 −0.6%～+0.6%：

| 负载 | `merged` 的候选 | `split` 的候选 | `split` 相对 `merged` |
|---|---|---|---|
| `qps8_512_256` | 630.98 | 627.14、629.99 | −0.6%、−0.2% |
| `qps16_512_256` | 620.50、620.76 | 619.12、624.13 | −0.2%～−0.3%、+0.5%～+0.6% |
| `inf_c32_1024_256` | 390.82、391.16 | 391.60、391.30 | +0.2%、+0.0% |

TPOT 均值（ms）：

| 配置 | 轮次 | `qps8` | `qps16` | `inf_c32` |
|---|---|---|---|---|
| `merged` | 1 | 85.35 → 97.49 | 80.22 → 73.16 | 77.65 → 67.82 |
| `merged` | 2 | 84.80 → 77.34 | 80.12 → 73.11 | 75.03 → 67.76 |
| `split` | 1 | 85.51 → 78.07 | 80.03 → 73.57 | 74.48 → 67.54 |
| `split` | 2 | 85.15 → 77.62 | 80.10 → 72.75 | 74.58 → 66.04 |

TTFT 均值（ms）：

| 配置 | 轮次 | `qps8` | `qps16` | `inf_c32` |
|---|---|---|---|---|
| `merged` | 1 | 1203.82 → 1481.56 | 9261.25 → 8346.82 | 4130.97 → 3608.08 |
| `merged` | 2 | 1177.31 → 1065.55 | 9238.56 → 8348.35 | 3744.48 → 3606.74 |
| `split` | 1 | 1179.07 → 1054.74 | 9234.78 → 8317.94 | 3865.95 → 3640.86 |
| `split` | 2 | 1139.73 → 1061.48 | 9236.22 → 8208.34 | 3759.27 → 4038.59 |

`merged` 第 1 轮的 TPOT、TTFT 取自偏慢的那两次启动所在的轮，不进结论。

## 5. 逐步 profile

### 5.1 shared expert 与 dense MLP 的融合 kernel

这个 kernel 是 `triton_unk_fused__to_copy_mul_sigmoid_slice_tanh_0`，每步调用 93 次（shared expert 92 次，dense MLP 1 次）。时间来自 msprof 数据库，是设备时间。

| 前向步 | token 数 | `merged`：合计 / 每次 | `split`：合计 / 每次 |
|---|---:|---|---|
| 预填充步 A（第 0 步） | 4003 | 24,074.8 µs / 258.9 µs | 5,090.3 µs / 54.7 µs |
| 预填充步 B（第 3 步） | 3264 | 19,356.1 µs / 208.1 µs | 4,432.8 µs / 47.7 µs |
| 第 1 步（1 条请求的预填充） | 约 51 | 734.1 µs / 7.9 µs | 824.6 µs / 8.9 µs |
| 第 2 步（解码，1 条序列） | 1 | 351.5 µs / 3.8 µs | 281.0 µs / 3.0 µs |
| 解码步（第 4～9 步，各步平均） | 64 | 760.2 µs / 8.2 µs | 824.8 µs / 8.9 µs |

- 预填充步 A 里，`merged` 的 93 次调用都是 250～265 µs；`split` 里 shared expert 的 92 次是 50～55 µs，dense MLP 的 1 次是 254.5 µs（`merged` 里是 253.6 µs）。
- token 多的步里 `merged` 每一行的用时与列数无关（1536 列的 shared expert 和 8448 列的 dense MLP 每次都是约 255 µs），与“shared expert 用的是按 8448 列选的 kernel”相符。
- 解码步里 `split` 每次调用多 0.7 µs，每步多 65 µs。1.4 节的微基准在行数 64 时测到 +0.80 µs，两种方法一致；行数 8～32 时微基准里多 1.4～1.6 µs。
- 解码步里其余 kernel 在两次采集之间有 ±15～55 µs 的波动（`MoeInitRoutingV3` +55.0、`MatMulV3` −37.0、`ForeachAddListV2` −34.1 µs），整步的计算时间是 49.30 → 49.27 ms。这个 kernel 的 +64.7 µs 只比那个波动水平高一点，单看 profile 不足以排除它是两次采集之间的差别，所以用 1.4 节的微基准做了独立的测量。

同一步里路由专家的融合 kernel（`…_split_tanh_0`，每步 92 次，输入 `[token 数 × 8, 1536]`）不受影响：预填充步 A 17,711.6 → 17,698.7 µs，解码步 892.9 → 893.5 µs。

### 5.2 整步的时间

预填充步 A（4003 个 token）：

| 配置 | 步长 | 计算时间 | 通信时间 | 空闲 | 计算 kernel 数 |
|---|---:|---:|---:|---:|---:|
| `off` | 1056.20 ms | 884.65 ms | 151.02 ms | 20.53 ms | 6278 |
| `merged` | 1001.46 ms | 838.66 ms | 150.53 ms | 12.27 ms | 3873 |
| `split` | 989.39 ms | 819.95 ms | 150.96 ms | 18.48 ms | 3873 |

解码步（批量 64，6 步平均）：

| 配置 | 步长 | 计算时间 | 通信时间 | 空闲 | 计算 kernel 数 |
|---|---:|---:|---:|---:|---:|
| `off` | 66.34 ms | 57.26 ms | 8.25 ms | 0.83 ms | 5284 |
| `merged` | 58.25 ms | 49.30 ms | 8.23 ms | 0.72 ms | 2879 |
| `split` | 58.37 ms | 49.27 ms | 8.37 ms | 0.73 ms | 2879 |

预填充步 A 里，`off` 到 `merged` 去掉的算子主要是 `Mul` 20,302.2 µs、`Tanh` 14,874.9 µs、`Muls` 14,270.5 µs；`off` 到 `split` 计算时间少 64.7 ms，步长短 66.8 ms。

## 6. 分析

### 6.1 kernel 的时间是否符合预期

| | 微基准（单独编译） | 服务里 `split` | 服务里 `merged` | eager |
|---|---:|---:|---:|---:|
| shared expert，`[4003, 3072]`，每次 | 55.2 µs | 52～55 µs | 约 259 µs | 151.0 µs |
| dense MLP，`[4003, 16896]`，每次 | 256.1 µs | 254.5 µs | 253.6 µs | 1,110 µs |

服务里的数与微基准一致，dense MLP 没有受影响。shared expert 相对 eager 是 2.8 倍。

53 µs 是单独编译得到的结果，是不是这个 kernel 能达到的最好水平没有测。同一步里路由专家的融合 kernel 处理 `[4003 × 8, 1536]` 用 192.5 µs，每个元素 3.9 ns；shared expert 是每个元素 8.6 ns。行数少 8 倍会影响效率，其中多少来自形状、多少来自分块的选择，这里没有分开。

### 6.2 与步内计算时间的关系

预填充步 A，`merged` → `split`：

| | 变化 |
|---|---:|
| shared expert 的融合 kernel（92 次） | −18.98 ms |
| 这一步的计算时间 | −18.71 ms |

两者相差 0.3 ms，步内计算时间的变化都来自这个 kernel。步长少了 12.07 ms，与计算时间的差来自空闲时间（12.27 → 18.48 ms）。

### 6.3 折算到端到端

按两个预填充步的数，每个预填充 token 省约 4.6 µs（预填充步 A 每次调用少 206 µs，92 次共 18.98 ms，合每个 token 4.7 µs；预填充步 B 每次调用少 162 µs，92 次共 14.9 ms，合每个 token 4.6 µs）。解码步每步多 65 µs，TPOT 约 80 ms 时每秒约 12.5 步，每秒多 0.8 ms。

| 负载 | 预填充省下的时间（估） | 解码多出的时间（估） |
|---|---:|---:|
| `qps8_512_256` | 约 1.8 ms/秒 | 约 0.8 ms/秒 |
| `qps16_512_256` | 约 1.8 ms/秒 | 约 0.8 ms/秒 |
| `inf_c32_1024_256` | 约 1.4 ms/秒 | 约 0.8 ms/秒（至多约 1.8 ms/秒） |

预填充 token 的速率按下面的办法估：总吞吐乘以输入 token 在全部 token 里的占比（512 / (512 + 256) 或 1024 / 1280），并假设 `vllm bench` 的总吞吐包含输入 token。解码步数按 1 / TPOT 估。

这两个数都是粗估：

- 省下的时间是从 3264、4003 个 token 的两个预填充步外推到 512、1024 个 token 的请求，后一种形状下这个 kernel 每次调用省多少没有测。
- 多出的时间随批量变化（1.4 节）：批量 64 时每次调用多 0.8 µs，每步 65 µs；批量 8～32 时多 1.4～1.6 µs，每步约 130～150 µs；批量 1 时没有差别。这三组负载运行时的批量没有记录，表里按批量 64 算，并发低的时候多出的时间会更多，最多是表里的两倍多。

省下的时间实际会比表里小（外推自长序列），多出的时间在批量 8～32 时是表里的两倍多。两项是同一量级（约 0.1%～0.2% 对 0.08%～0.2%），净效果的符号不能由这些估算确定。

端到端的实测是：`split` 与 `merged` 的候选吞吐相差 −0.6%～+0.6%（第 4 节），两个方向都有，小于同一配置两次启动之间的差别（`qps16` 上 `split` 两轮的候选是 619.12 和 624.13）。所以在这三组负载上，分开编译的净效果分辨不出来：不能说有收益，也不能说有损失。

### 6.4 为什么预填充步有收益而端到端看不出来

收益被两个比例相乘稀释了。

**第一，这三组负载下解码占了绝大部分运行时间。** 输入 512 或 1024 个 token，输出 256 个 token，每个输出 token 都要走一次解码步（批量 64 时约 58 ms）。预填充只在每条请求到达时做一次。按预填充步 A 的数估，4003 个 token 的预填充步约 1 秒，合每个 token 0.25 ms；总吞吐里输入 token 占 2/3（`qps8`、`qps16`）或 4/5（`inf_c32`）。两者相乘，每秒里预填充的时间是：

| 负载 | 总吞吐 | 其中输入 token | 预填充时间 / 每秒 | 占比 |
|---|---:|---:|---:|---:|
| `qps8_512_256` | 约 628 tok/s | 约 419 tok/s | 约 105 ms | 约 10% |
| `qps16_512_256` | 约 622 tok/s | 约 415 tok/s | 约 104 ms | 约 10% |
| `inf_c32_1024_256` | 约 391 tok/s | 约 313 tok/s | 约 78 ms | 约 8% |

这是上限的估法：0.25 ms 取自一条 4003 个 token 的长序列，而这三组负载的每条请求只有 512 或 1024 个 token，每个 token 的预填充耗时更低，所以实际占比只会更小。其余 90% 以上的时间是解码步。

**第二，分开编译只省了预填充步的 2%。** 预填充步 A 的计算时间从 838.66 ms 降到 819.95 ms，少 2.2%；步长少 1.2%。解码步不受益，这个 kernel 每步还多 65 µs。

预填充省下的时间按 6.3 节的估法是运行时间的 0.1%～0.2%（约 10% × 约 2%）。解码步多出的时间是另一项：这个 kernel 在批量 64 时每步多 65 µs（占解码步的 0.11%），在批量 8～32 时每步多约 140 µs；乘上解码的占比是 0.08%～0.2%。两项相抵，净效果在测量能分辨的范围之内看不出来（6.3 节），所以端到端的加速比与不分开时相同。

这个改动的收益与预填充的 token 数成正比。要判断它值不值得做成正式修法，应当在输入长的负载上测（例如 8192、32768 个 token 的那两组）。

## 7. 局限

| 局限 | 影响 |
|---|---|
| 端到端 `split` 有两轮，`merged` 只有一轮可用（另一轮里有两次启动偏慢） | 只能说两者加速比相同，差值给不到 0.5% 以内 |
| profile 每个配置只采了一次 | 步长和空闲时间在采集之间会波动，kernel 的设备时间比较稳定 |
| `merged` 第 2 轮的第一次尝试因 2、3 号卡上来了别的进程而启动失败，重试后跑完 | 重试后的那一轮运行期间没有记录到别的进程 |
| `merged` 采集期间（10:15～10:17）1 号卡上有别的容器的进程 | `merged` 的步长和空闲可能受影响；`off` 和 `split` 的采集期间没有记录到别的进程 |
| 关闭 FX 图缓存是进程级的开关 | 路由专家那处的编译也不再使用缓存。作为测量手段不影响结论，作为正式修法需要更窄的办法 |
| 没有测输入长度 8K、32K 的负载 | 分开编译在哪类负载上能测出收益，没有数据 |
| 没有比较 shared expert 单独编译时不同分块的用时 | 53 µs 离这个 kernel 的最好水平还有多远，不清楚 |
| 512、1024 个 token 的请求在预填充步里省多少没有测，6.3 节里是从长序列的步外推的 | 净效果的符号不能由估算确定，只能说实测分辨不出来 |
| 服务里只有批量 64 的解码步和 1 条序列的解码步的 profile，批量 8～32 的数只来自微基准；三组负载运行时的批量没有记录 | 低并发下解码步的损失有多大，在服务里没有直接测到 |

## 附：文件位置

- 脚本：`server-scripts/20261211_breakable_split_compile/`。`kimi_split_switch_1211.sh`（临时改动的安装与回退）、`bench_split_1211.py`（预填充形状的微基准）、`bench_decode_1213.py`（解码形状的微基准）、`e2e_kimi_split_1211.sh`（端到端链路）、`profile_sites_1211.py`（逐步 profile 的采集与导出）、`slice_kernel_steps_1211.py`（每个前向步里这个 kernel 的用时）。
- 结果：`server-results/breakable-split-compile/20261211/`。`round1/` 是 `merged` 第 1 轮的端到端和 `off`、`merged` 的 profile；`round2/` 是 `split` 的精度、端到端第 1 轮和 profile；`round3/` 是 `split` 和 `merged` 的端到端第 2 轮；各次运行的完整输出是同目录下的 `run*.console.log`、`bench_split_1211c.console.log` 和 `bench_decode_1213.console.log`。
- 服务器：`/data/z00896543/inductor_workspace_1/work_local_inductor/results/tanh_decomp_1208/` 下的 `e2e_kimi_split_1211_1211_090223`、`e2e_kimi_split2_1211_1211_104222`、`e2e_kimi_split3_1211_1211_112706`、`bench_split_1211`、`bench_decode_1213`。
