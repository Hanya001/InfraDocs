# 17 Autotuning

JIT 编译系统解决的问题是 kernel 怎样编译、怎样避免重复编译（见 [16-JIT编译系统与缓存](16-JIT编译系统与缓存.md)）。编译之后还有另一个问题：同一个 kernel 可以用不同的编译参数生成多个版本，应当选哪一套参数，它才跑得最快。自动调优（autotuning）系统就做这件事。传统的 C/C++ 编译器（如 GCC、Clang）在优化级别确定之后，几乎不会在运行时改变代码生成的决策；Triton 则在目标 GPU 上实际运行并测量多种编译配置，选出性能最优的那一个。

在整条流水线上，Autotuner 位于用户调用和 `JITFunction.run()` 之间。它的输入是一个被 `@triton.jit` 修饰的 kernel 函数和一组候选编译参数（`Config` 对象的列表），输出是其中实测最快的那一个配置。选定之后，Autotuner 把这个配置的参数合并进调用参数，再交给 `JITFunction`。Triton 的 Autotuner 和 PyTorch Inductor 的 `CachingAutotuner` 有明确分工：Triton 提供通用的 autotuning 基础设施，Inductor 在它之上构建针对具体算子的调优策略。

## 模型驱动优化与经验优化

在编译器理论里，代码优化通常分为两类。

第一类是静态的、模型驱动的优化（model-driven optimization）。编译器按照预先定义的代价模型（cost model）做决策。例如 GCC 的 `-O2` 选项根据启发式规则决定是否内联某个函数、是否展开某个循环；这些规则由编译器开发者根据对目标架构的理解手工编写。

第二类是经验优化（empirical optimization），也就是 autotuning。编译器生成多个等价、但实现细节不同的代码变体，在目标硬件上实际运行并测量性能，然后选择最优的那个。这种方法不依赖对目标硬件的精确建模，而是让硬件直接"回答"哪个方案最好。

*Engineering a Compiler* 讲代码优化的几章（第 8 到 11 章）几乎都假定编译器拥有一个足够精确的代价模型来指导决策。这个假定在 GPU 编译器领域不成立，原因在下一节。

## GPU kernel 为什么需要自动调优

GPU 的硬件行为比 CPU 复杂，而且很多细节不公开。下面五个因素让静态代价模型在 GPU 上很难准确。

1. 未知的缓存容量与策略。NVIDIA GPU 的 L1 缓存和共享内存（shared memory）的大小是已知的（A100 上合计 192KB，可以配置成不同的 L1 与共享内存比例），但 L2 缓存的替换策略、cache line 大小、bank conflict 的具体行为，对用户都不透明。
2. 可变的指令延迟。同一条指令在不同 GPU 架构（Volta、Ampere、Hopper）上的延迟差异极大。Tensor Core 的吞吐量随输入形状和数据类型剧烈变化，而 NVIDIA 文档往往只给出上限，不给精确数字。
3. 复杂的寄存器分配与溢出。Triton 编译器把寄存器分配交给 NVPTX 后端（LLVM 生成 PTX，再由 ptxas 汇编），而 ptxas 是一个黑盒编译器。用户无法预测某种代码结构用多少寄存器，也无法预测有多少寄存器会溢出（spilling）到 local memory。local memory 是位于 global memory 中的线程私有区域，溢出会大幅降低性能。
4. 占用率的非线性影响。GPU 靠 warp 调度来隐藏内存延迟。一个 SM 上能同时驻留多少个 warp（即占用率，occupancy），取决于每个 thread block 的寄存器用量和共享内存用量。但占用率和性能之间不是简单的正相关：有时较低的占用率反而更好，因为每个 warp 拥有更多寄存器，减少了溢出。
5. 块大小的多维搜索空间。Triton 以块（tile）为基本编程单元，块的形状（例如 GEMM 中 M、N、K 三个维度的块大小）同时影响 global memory 的合并访问、共享内存用量、Tensor Core 利用率和占用率，形成高维的、非凸的搜索空间。

由于这些原因，即使经验丰富的 GPU 程序员，也往往要反复试验才能找到最优的 kernel 启动参数。Triton 的 Autotuning 系统把这一过程自动化，使它成为编译流水线的一部分。

## 设计空间探索与搜索策略

Autotuning 本质上是一个设计空间探索（design space exploration，DSE）问题。在编译器的语境下，它形式化为三个要素：

- 设计空间（design space）：所有合法编译参数的笛卡尔积。例如 `BLOCK_M` 可取 {16, 32, 64, 128}，`num_warps` 可取 {4, 8, 16}，`num_stages` 可取 {1, 2, 3, 4}，设计空间的大小就是 4 × 3 × 4 = 48。
- 代价函数（cost function）：对每个设计点，在目标硬件上运行并测量执行时间。代价函数没有闭合形式，只能通过实际运行来评估，是一个黑盒函数。
- 目标：在有限的时间预算内，找到使代价函数最小的设计点。

Triton 的 Autotuner 采用的搜索策略介于穷举搜索（exhaustive search）和启发式搜索（heuristic search）之间，包括三种做法。

第一种是网格搜索（grid search）：评价所有 config，选最优。Triton 的默认行为就是遍历用户提供的所有 `Config` 对象。

第二种是剪枝（pruning）：在实际测量性能之前，先用下面三种手段之一排除明显无效的 config。

- 提前剪枝（early config prune）：用户提供的 `early_config_prune` 回调函数，在运行时根据实际参数（如矩阵大小）剔除不合适的 config。
- 性能模型剪枝（performance model pruning）：用户提供的 `perf_model` 回调函数，预测每个 config 的运行时间，只保留前 k 个。
- 隐式剪枝：某个 config 编译失败（`OutOfResources`、`PTXASError`）或运行时出错时，Autotuner 自动把它排除。

第三种是坐标下降（coordinate descent）：PyTorch Inductor 的 `CachingAutotuner` 额外实现了坐标下降调优（`CoordescTuner`），从一个好的初始 config 出发，逐维搜索局部最优。

## 代价模型的三种做法

Triton 本身没有为 GPU 建立一个全局的精确代价模型，但用户可以通过 `prune_configs_by` 参数里的 `perf_model` 提供一个预测函数。这个设计涉及一组权衡：

| 做法 | 例子 | 优点 | 缺点 |
|---|---|---|---|
| 纯静态代价模型 | TVM 的基于机器学习的代价模型 | 不需要实际运行，速度快 | 不精确，容易选中次优解 |
| 纯经验搜索 | 穷举式的网格搜索 | 精确 | 慢，需要 O(n) 次 kernel 启动 |

Triton 采用两者的混合：允许用户提供轻量级的 `perf_model` 来缩小候选集（剪枝），然后对剩余的候选做精确测量（benchmarking）。

## 带剪枝的穷举搜索

Autotuning 可以看成一个黑盒优化（black-box optimization）问题。Triton 的核心算法本质上是一个带剪枝的穷举搜索：

```
1. 接收候选配置集合 S = {c_1, c_2, ..., c_n}
2. (可选) Early Prune: S' = early_config_prune(S, named_args, **kwargs)
3. (可选) Perf Model Pruning: 对 S' 中每个 c 计算 perf_model(c)，仅保留 top-k
4. 对 S'' 中每个 c:
     编译 kernel
     若编译成功:
       实际运行并测量时间 t(c)
     否则:
       t(c) = float("inf")
5. 返回 argmin_c t(c)
```

时间复杂度的瓶颈在第 4 步：每个 config 需要一次 JIT 编译和一次或多次实际执行。因此有两个优化方向：减少需要实际测量的 config 数量（剪枝），以及加快单个 config 的编译（缓存，见 [16-JIT编译系统与缓存](16-JIT编译系统与缓存.md)）。

## Config：调优空间的基本单元

`Config` 是调优空间的基本单元，定义在 `triton/python/triton/runtime/autotuner.py:318-395`（下文只写文件名 `autotuner.py`）。它封装一套完整的 kernel 编译参数：

```python
class Config:
    def __init__(self, kwargs, num_warps=4, num_stages=3, num_ctas=1,
                 maxnreg=None, pre_hook=None, ir_override=None):
        self.kwargs = kwargs      # {BLOCK_M: 64, BLOCK_N: 128, BLOCK_K: 32, ...}
        self.num_warps = num_warps
        self.num_ctas = num_ctas
        self.num_stages = num_stages
        self.maxnreg = maxnreg
        self.pre_hook = pre_hook
        self.ir_override = ir_override
```

各字段的含义如下：

| 字段 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `kwargs` | `Dict[str, Any]` | `{}` | 传给 kernel 的 `constexpr` 参数，如 `BLOCK_M`、`BLOCK_N`、`BLOCK_K` 等块大小 |
| `num_warps` | `int` | `4` | 每个 CTA（thread block）中的 warp 数量。一个 warp 有 32 个线程（NVIDIA），所以 `num_warps * 32` 是 block 中的总线程数 |
| `num_stages` | `int` | `3` | 软件流水线（software pipelining）的级数，主要用于矩阵乘法中从 global 到 shared 的数据预取的流水线深度 |
| `num_ctas` | `int` | `1` | thread block cluster 中的 CTA 数量，只有 SM90 及以上的架构（Hopper）支持，用于 warp specialization |
| `maxnreg` | `Optional[int]` | `None` | 每个线程允许使用的最大寄存器数量，对应 PTX 的 `.maxnreg` 指令。限制之后可以提高占用率，但可能增加溢出 |
| `pre_hook` | `Callable` | `None` | 在 kernel 调用前执行的钩子函数 |
| `ir_override` | `str` | `None` | 用户自定义的 IR 文件路径（`.ttgir`、`.llir`、`.ptx`），允许绕过编译，直接用给定的 IR 运行 kernel |

`all_kwargs()` 方法（源码第 359-370 行）把所有非 None 的配置项合并成一个字典，用来传给 kernel 的 `run()` 方法：

```python
def all_kwargs(self):
    return {
        **self.kwargs, **{
            k: v for (k, v) in (
                ("num_warps", self.num_warps),
                ("num_ctas", self.num_ctas),
                ("num_stages", self.num_stages),
                ("maxnreg", self.maxnreg),
                ("ir_override", self.ir_override),
            ) if v is not None
        }
    }
```

`Config` 实现了 `__hash__` 和 `__eq__`，可以作字典的键；也实现了 `__setstate__`，支持 pickle。因此它可以在多个上下文之间传递，例如作为缓存键，或作为进程间通信的数据载体。

## 可调参数及其对性能的影响

| 参数 | 作用域 | 性能影响 |
|---|---|---|
| `BLOCK_M`、`BLOCK_N`、`BLOCK_K` | 块形状 | 影响 global memory 合并访问的效率、共享内存用量和 Tensor Core 利用率。块太小，kernel 启动开销的占比过大；块太大，寄存器压力上升，占用率下降 |
| `num_warps` | CTA 内的并发 | 影响占用率：更多的 warp 让 SM 在等待内存时可以切换到其他 warp，但寄存器压力和共享内存竞争增加。通常取 4、8 或 16 |
| `num_stages` | 软件流水线 | 影响共享内存使用量和延迟隐藏能力。更多的级允许更早地预取下一轮数据（提前 `num_stages - 1` 次迭代开始加载），但占用更多共享内存 |
| `num_ctas` | thread block cluster | SM90 及以上（Hopper）支持多个 CTA 组成 cluster，共享 distributed shared memory。`num_ctas` 控制 cluster 内的 CTA 数量 |
| `maxnreg` | 寄存器限制 | 限制单个线程的寄存器数量。降低这个值可以提高占用率，但可能导致更多溢出 |
| `preload` 策略 | 数据预取 | 控制是否在 kernel 开头预加载块的首批数据 |
| `eviction` 策略 | 缓存淘汰提示 | 通过 PTX 的 eviction priority hint 指导 L1 缓存的替换策略 |

## Autotuner：调优引擎

`Autotuner` 类（`autotuner.py:19-276`）实现完整的调优逻辑。它继承自 `KernelInterface`，与 `JITFunction`（`@triton.jit` 返回的对象）共享相同的接口。它的状态变化如下：

```mermaid
stateDiagram-v2
    [*] --> CheckCache: run(*args, **kwargs)
    CheckCache --> CacheHit: key in self.cache
    CheckCache --> Prune: key NOT in self.cache
    Prune --> Benchmark: pruned_configs ready
    Benchmark --> CompileAndBench: for each config
    CompileAndBench --> Success: kernel compiles & runs
    CompileAndBench --> InfTime: OutOfResources / PTXASError / CompileTimeAssertionFailure
    Success --> SelectBest: all configs timed
    InfTime --> SelectBest: all configs timed (some with inf)
    SelectBest --> CacheBest: min(timings, key=timings.get)
    CacheBest --> Launch: self.cache[key] = best_config
    CacheHit --> Launch: config = self.cache[key]
    Launch --> [*]: self.fn.run(*args, **config.all_kwargs())
```

三个核心方法分别负责测量、剪枝和入口。

`_bench(*args, config, **meta)`（源码第 133-173 行）为单个 config 编译 kernel 并测量执行时间。它调用 `self.do_bench(kernel_call, quantiles=(0.5, 0.2, 0.8))`，得到中位数、20% 分位和 80% 分位的运行时间。如果编译失败，它返回 `[float("inf"), float("inf"), float("inf")]`，把这个 config 从候选中排除。它捕获的异常列表是 `(OutOfResources, CompileTimeAssertionFailure, PTXASError)`（源码第 170 行）。

`prune_configs(kwargs)`（源码第 278-303 行）先调用 `early_config_prune`（如果用户提供了），做语义层面的剪枝；再调用 `perf_model`（如果用户提供了），预测运行时间并保留前 k 个。提前剪枝必须至少返回一个 config，否则抛出 `AutotunerError`。

`run(*args, **kwargs)`（源码第 217-276 行）是 Autotuner 的主入口。它根据用户指定的 `keys` 列表，从参数里提取关键值（如 `x_size` 或 `[M, N, K]`），连同参数的 dtype，构成一个 tuple 作为缓存键。缓存未命中时，它依次执行 `prune_configs` 和 benchmark（遍历所有 config 并计时），取时间最小的那个作为 `best_config`；缓存命中时，直接使用 `self.cache[key]`。最后它把 `best_config` 的参数合并到 kernel 调用里。

编译失败时的处理方式决定了调优能否继续：一个 config 编译失败时，`_bench` 返回三个 `float("inf")`，而不是抛出异常，所以 Autotuner 可以接着尝试其他 config。只有当所有 config 都编译失败时，后面的 kernel 启动才会触发真正的错误。

## `@triton.autotune` 装饰器

```python
def autotune(configs, key, prune_configs_by=None, reset_to_zero=None,
             restore_value=None, pre_hook=None, post_hook=None,
             warmup=None, rep=None, use_cuda_graph=False,
             do_bench=None, cache_results=False):
    def decorator(fn):
        return Autotuner(fn, fn.arg_names, configs, key, reset_to_zero,
                         restore_value, pre_hook=pre_hook, post_hook=post_hook,
                         prune_configs_by=prune_configs_by, warmup=warmup, rep=rep,
                         use_cuda_graph=use_cuda_graph, do_bench=do_bench,
                         cache_results=cache_results)
    return decorator
```

装饰器的函数签名见源码第 398-399 行，`Autotuner.__init__` 的参数与源码第 21-22 行（函数签名头部）一致。使用模式如下：

```python
@triton.autotune(
    configs=[...],
    key=['M', 'N', 'K'],
    prune_configs_by={'perf_model': my_perf_model, 'top_k': 10},
    reset_to_zero=['output_ptr'],
    cache_results=True,
)
@triton.jit
def my_kernel(...):
    ...
```

装饰器栈的顺序是 `@triton.autotune` 在上、`@triton.jit` 在下，这个顺序对应两者的包装关系：`triton.autotune` 返回一个 `Autotuner` 对象，它包装了 `triton.jit` 返回的 `JITFunction`。用户调用 `my_kernel[...](...)` 时，实际的调用链是：

```
Autotuner.run() -> 选择 config -> JITFunction.run(*args, **config.all_kwargs())
```

## `@triton.heuristics`：不测量的替代方案

`Heuristics` 类（源码第 467-501 行）是 autotuning 的轻量级替代。当用户确切知道某个参数应当怎样选择（例如 `BLOCK_SIZE` 应当取不小于 `x_size` 的最小 2 的幂），或者 autotuning 的成本太高时，可以直接用启发式函数计算参数值，不需要实际运行测量。

```python
class Heuristics(KernelInterface):
    def __init__(self, fn, arg_names, values):
        self.fn = fn
        self.values = values
        self.arg_names = arg_names

    def run(self, *args, **kwargs):
        for v, heur in self.values.items():
            kwargs[v] = heur({**dict(zip(self.arg_names, args)), **kwargs})
        return self.fn.run(*args, **kwargs)
```

`run` 方法的实现见源码第 474-477 行。使用示例如下：

```python
@triton.heuristics(values={
    'BLOCK_SIZE': lambda args: triton.next_power_of_2(args['n_elements']),
    'num_warps': lambda args: 4 if args['n_elements'] < 4096 else 8,
})
@triton.jit
def my_kernel(x_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    ...
```

`Heuristics` 与 `Autotuner` 的区别在于它不做任何测量：它只计算参数值，然后直接传给内部的 kernel。它适用于参数选择有明确规则、不需要通过实验来确定的场景。

## 编译器、Autotuner 与 Heuristics 的分工

编译器和 Autotuner 之间有一条职责划分。编译器的职责是，给定一套参数（`num_warps`、`num_stages`、`BLOCK_SIZE` 等），生成在数学上与原始程序等价的高效 GPU 代码，它保证正确性。Autotuner 的职责是在编译器生成的多种等价实现里，选出实际运行最快的那个，它不改变程序的语义。两者因此可以独立演进：编译器的优化 pass（TTIR 和 TTGIR 的 lowering、pipelining、coalescing 等）只需要接受参数并生成正确的代码，参数的选取留给 Autotuner。

Autotuner 的默认行为是遍历所有 config，也就是穷举搜索；剪枝优化留给用户通过 `prune_configs_by` 参数显式提供。如果用户不提供任何剪枝手段，Autotuner 就编译并运行所有配置，即使这很慢。这样设计的出发点是：GPU 的性能行为过于复杂，无法用静态代价模型精确预测，与其建立一个不准确的模型，不如直接在硬件上测量。

Triton 也不要求所有情况都走 autotuning。`@triton.heuristics` 由开发者在参数规则已知、或者 autotuning 成本太高的场景下选用，两种方式由开发者按场景决定。

## 两个装饰器组合使用

`@triton.autotune` 和 `@triton.heuristics` 可以组合使用：

```python
@triton.autotune(
    configs=[...],
    key=['n_elements'],
)
@triton.heuristics(values={
    # 使用启发式规则计算 num_warps，而不把它作为 autotune 的搜索维度
    'num_warps': lambda args: 4 if args['n_elements'] < 1024 else 8,
})
@triton.jit
def my_kernel(x_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    ...
```

组合之后，autotuning 的搜索空间变小：`num_warps` 由启发式规则确定，不需要通过实验来搜索，调优过程因此加快。

## 编译失败的处理：OutOfResources 与隐式剪枝

`OutOfResources` 异常（定义在 `triton/python/triton/runtime/errors.py:14-27`）是 Autotuner 实现"隐式剪枝"的核心机制：

```python
class OutOfResources(TritonError):
    def __init__(self, required, limit, name):
        self.required = required
        self.limit = limit
        self.name = name

    def __str__(self) -> str:
        return (f"out of resource: {self.name}, "
                f"Required: {self.required}, Hardware limit: {self.limit}. "
                f"Reducing block sizes or `num_stages` may help.")
```

构造函数的参数见源码第 16 行，错误消息的格式见源码第 22 行。

`OutOfResources` 在编译流水线的两个地方被抛出（`triton/python/triton/compiler/compiler.py:466-481`）：

1. 共享内存溢出：编译产物的 `metadata.shared` 超过当前 GPU 的最大共享内存容量。
2. 线程数超限：`metadata.num_warps * warp_size` 超过 GPU 允许的每个 CTA 的最大线程数。

此外还有两个相关的异常。`PTXASError` 是 ptxas 汇编器报错，例如寄存器溢出导致的某些内部错误。`CompileTimeAssertionFailure` 是 Triton 编译器内部的断言失败，来自 `triton/python/triton/compiler/errors.py`。这三种异常在 `Autotuner._bench()` 里被统一捕获，返回 `float("inf")` 的时间值，对应的 config 就从有效候选中被排除。

## 性能测量：do_bench

Triton 用 `do_bench` 函数（位于 `triton/python/triton/testing.py:242-305`）测量 kernel 的执行时间，默认参数是 `warmup=25, rep=100`（源码第 242 行）：

```python
def do_bench(fn, warmup=25, rep=100, grad_to_none=None,
             quantiles=None, return_mode="mean"):
```

测量流程如下（源码第 264-305 行）：

```mermaid
flowchart TD
    A["调用 fn() 一次"] --> B["device.synchronize()"]
    B --> C["估计单次运行时间: 跑 5 次"]
    C --> D["计算 n_warmup = max(1, warmup / estimate_ms)"]
    D --> E["计算 n_repeat = max(1, rep / estimate_ms)"]
    E --> F["创建 start_event[i] / end_event[i] 数组"]
    G["Warmup: 执行 n_warmup 次"]
    H["Benchmark: 执行 n_repeat 次"]
    I["每次迭代前 clear L2 cache"]
    J["每次迭代记录 start_event / end_event"]
    K["synchronize() 等待所有完成"]
    L["计算 times[i] = elapsed_time(start_event[i], end_event[i])"]
    M["返回统计量: _summarize_statistics(times, quantiles, return_mode)"]
    F --> G --> H --> I --> J --> K --> L --> M
```

这个流程有四个技术要点。

第一，用 CUDA 事件计时。`device.Event(enable_timing=True)` 创建带时间戳的 GPU 事件。CUDA 事件在 GPU stream 里记录时间戳，比 CPU 端的 `time.time()` 精确得多，因为它测量的是 GPU 上的实际执行时间，不包含 CPU 与 GPU 之间的同步开销。

第二，预热迭代。GPU kernel 第一次执行时会触发一些延迟初始化，例如 context 初始化和指令缓存填充，所以要先执行若干次预热，让 GPU 进入稳态。

第三，清空 L2 缓存。每次测量之前调用 `driver.active.clear_cache(cache)` 清空 L2 缓存，保证不同 config 之间的测量彼此独立，避免前面的 kernel 留在缓存里的数据影响后面的测量结果。

第四，自适应的迭代次数。根据估计出的单次运行时间 `estimate_ms`，计算达到 `warmup` 毫秒和 `rep` 毫秒总测量时间所需的迭代次数，这样不同规模的 kernel 的测量精度保持一致。

函数最后返回 `_summarize_statistics(times, quantiles, return_mode)`（源码第 305 行）。Autotuner 的 `_bench` 调用 `do_bench` 时传的参数是 `quantiles=(0.5, 0.2, 0.8)`，所以返回值是一个三元组 `(median, 20th, 80th)`。Autotuner 以中位数作为比较依据（`builtins.min(timings, key=timings.get)` 使用元组的第一个元素，即 median）。

## 基于 key 的增量式重新调优

Autotuner 不会在每次 kernel 调用时都重新搜索。它用一个 `key` 机制判断是否需要重新调优：用户指定一个 `key` 参数列表（如 `["x_size"]` 或 `["M", "N", "K"]`），只有 key 参数的值发生变化时，Autotuner 才重新遍历 config。编译和调优都是惰性的，只在必要时触发，这一点与 JIT 的编译缓存一致。

## 例子：GEMM kernel 的自动调优

下面的例子把上述概念放在一起使用：先用 `get_configs()` 定义调优空间，再定义可选的提前剪枝函数 `early_prune`，然后写 GEMM kernel，最后运行并与 PyTorch 的结果比较。

```python
import torch
import triton
import triton.language as tl

# ---------------------------------------------------------------
# Step 1: 定义调优空间
# ---------------------------------------------------------------
# 搜索 2*3*3*3 = 54 种 configs（在 pruning 之前）
def get_configs():
    configs = []
    for BLOCK_SIZE_M in [64, 128]:
        for BLOCK_SIZE_N in [64, 128, 256]:
            for BLOCK_SIZE_K in [32, 64, 128]:
                for num_warps in [4, 8, 16]:
                    configs.append(triton.Config(
                        kwargs={
                            'BLOCK_SIZE_M': BLOCK_SIZE_M,
                            'BLOCK_SIZE_N': BLOCK_SIZE_N,
                            'BLOCK_SIZE_K': BLOCK_SIZE_K,
                        },
                        num_warps=num_warps,
                        num_stages=3,
                    ))
    return configs

# ---------------------------------------------------------------
# Step 2: 定义 Early Prune 和 Performance Model（可选）
# ---------------------------------------------------------------
def early_prune(configs, named_args, **kwargs):
    """
    运行时剪枝：根据 M、N、K 的实际大小剔除不合理的 configs。
    例如，如果 M < BLOCK_SIZE_M，这个 config 会导致空 tile，可以直接排除。
    """
    M, N, K = named_args['M'], named_args['N'], named_args['K']
    pruned = []
    for cfg in configs:
        if cfg.kwargs['BLOCK_SIZE_M'] <= M and \
           cfg.kwargs['BLOCK_SIZE_N'] <= N and \
           cfg.kwargs['BLOCK_SIZE_K'] <= K:
            # shared memory 用量估算:
            #   A tile: BLOCK_M * BLOCK_K * sizeof(float16)
            #   B tile: BLOCK_N * BLOCK_K * sizeof(float16)
            # 每个 element 为 float16 时占用 2 字节
            smem_usage = (cfg.kwargs['BLOCK_SIZE_M'] + cfg.kwargs['BLOCK_SIZE_N']) \
                         * cfg.kwargs['BLOCK_SIZE_K'] * 2
            # A100 每个 SM 最多约 164KB shared memory（需留一些给其他用途）
            if smem_usage <= 160 * 1024:
                pruned.append(cfg)
    return pruned

# ---------------------------------------------------------------
# Step 3: 编写 GEMM kernel
# ---------------------------------------------------------------
@triton.autotune(
    configs=get_configs(),
    key=['M', 'N', 'K'],          # 当 M、N、K 变化时重新调优
    prune_configs_by={
        'early_config_prune': early_prune,
    },
    reset_to_zero=['C_ptr'],       # 每次测量前将输出归零
)
@triton.jit
def matmul_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak,          # A 的 stride（用于处理非连续内存）
    stride_bk, stride_bn,          # B 的 stride
    stride_cm, stride_cn,          # C 的 stride
    BLOCK_SIZE_M: tl.constexpr,    # constexpr：编译时常量
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    # 计算当前 block 在全局 grid 中的位置
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    # 计算 A 和 B 的 offset
    rm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    rn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    rk = tl.arange(0, BLOCK_SIZE_K)

    A_offs = rm[:, None] * stride_am + rk[None, :] * stride_ak
    B_offs = rk[:, None] * stride_bk + rn[None, :] * stride_bn

    # 累加器，初始化为 0
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    # 沿 K 维度循环
    for k in range(0, K, BLOCK_SIZE_K):
        mask_a = (rm[:, None] < M) & (rk[None, :] + k < K)
        a = tl.load(A_ptr + A_offs, mask=mask_a, other=0.0)
        mask_b = (rk[:, None] + k < K) & (rn[None, :] < N)
        b = tl.load(B_ptr + B_offs, mask=mask_b, other=0.0)
        acc += tl.dot(a, b)
        # 前进到下一个 tile
        A_offs += BLOCK_SIZE_K * stride_ak
        B_offs += BLOCK_SIZE_K * stride_bk

    # 写回结果
    mask_c = (rm[:, None] < M) & (rn[None, :] < N)
    C_offs = rm[:, None] * stride_cm + rn[None, :] * stride_cn
    tl.store(C_ptr + C_offs, acc, mask=mask_c)


# ---------------------------------------------------------------
# Step 4: 运行与验证
# ---------------------------------------------------------------
def matmul(A, B):
    """调用 autotuned matmul，返回结果矩阵"""
    M, K_a = A.shape
    K_b, N = B.shape
    assert K_a == K_b, "Inner dimensions must match"

    C = torch.empty((M, N), device=A.device, dtype=A.dtype)

    # 计算 grid 大小（注意：真正的 grid 大小与最佳 config 相关，
    # 但这里我们给一个上界，kernel 内部用 mask 处理边界情况）
    grid = (
        triton.cdiv(M, 256),   # 先用一个安全的保守值，实际大小会随 best config 调整
        triton.cdiv(N, 256),
    )

    # autotuner 在第一次调用时运行 autotuning，后续调用使用缓存的 best config
    matmul_kernel[grid](
        A, B, C,
        M, N, K_a,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        C.stride(0), C.stride(1),
    )
    return C


if __name__ == "__main__":
    # 使用 TRITON_PRINT_AUTOTUNING=1 查看 autotuning 日志
    # $ TRITON_PRINT_AUTOTUNING=1 python matmul_example.py

    A = torch.randn((1024, 512), device='cuda', dtype=torch.float16)
    B = torch.randn((512, 2048), device='cuda', dtype=torch.float16)

    C = matmul(A, B)
    expected = A @ B
    print("Max error:", (C - expected).abs().max().item())
```

示例里有两处对不上。`matmul` 函数把 grid 固定为 `triton.cdiv(M, 256)`，而 kernel 用 `pid_m * BLOCK_SIZE_M` 计算起始行，候选配置里 `BLOCK_SIZE_M` 只有 64 和 128 两种取值。按代码推算，M=1024 时只能算出 C 的一部分。

例子里的几个要点：

- `get_configs()` 在剪枝之前搜索 2 × 3 × 3 × 3 = 54 种 config。
- `early_prune` 根据 M、N、K 的实际大小剔除不合理的 config。如果 `M < BLOCK_SIZE_M`，这个 config 会产生空块，可以直接排除。它还估算共享内存用量：A 块是 `BLOCK_M * BLOCK_K * sizeof(float16)`，B 块是 `BLOCK_N * BLOCK_K * sizeof(float16)`，float16 每个元素占 2 字节；A100 每个 SM 最多约 164KB 共享内存，要留一些给其他用途，所以阈值取 160KB。
- `key=['M', 'N', 'K']` 表示当 M、N、K 变化时重新调优。
- `reset_to_zero=['C_ptr']` 表示每次测量前把输出归零。
- 运行时设置环境变量 `TRITON_PRINT_AUTOTUNING=1` 可以查看 autotuning 的日志。

## 调优结果的磁盘缓存

设置 `cache_results=True` 之后，Triton Autotuner 把 autotuning 的结果缓存到磁盘，格式是 JSON：

```json
{
    "key": ["1024", "512", "2048"],
    "configs_timings": [
        [{"kwargs": {"BLOCK_SIZE_M": 128, ...}, "num_warps": 8, ...}, [0.123, 0.115, 0.135]],
        ...
    ]
}
```

缓存键的构成是（`autotuner.py:188-195`）：

```
hash(triton_key() + backend_hash + fn.cache_key + env_vars + tuning_key + str(configs))
```

所以任何相关元素发生变化都会让缓存失效，包括 Triton 版本、后端版本、kernel 代码、环境变量、调优 key 和 config 列表。缓存文件的内容、检查流程以及它与主编译缓存的关系，见 [16-JIT编译系统与缓存](16-JIT编译系统与缓存.md) 中"Autotuner 缓存"一节。

## Triton Autotuner 与 Inductor 调优的分工

从代码结构看，Autotuning 位于两层。Triton 层是 `triton/python/triton/runtime/autotuner.py`，包含 `Autotuner` 类和 `Config` 类，通过 `@triton.autotune` 装饰器暴露给用户；这一层负责 config 空间管理、剪枝、benchmark（通过 `do_bench`，或者后端提供的 benchmarker），以及基于 `key` 的缓存。Inductor 层是 `torch/_inductor/runtime/triton_heuristics.py` 里的 `CachingAutotuner` 类，它对 Triton 的 `Autotuner` 做了扩展，增加了磁盘缓存（对 AOT 友好，支持跨进程）、坐标下降调优（`CoordescTuner`）、寄存器溢出阈值检测、动态 RBLOCK 缩放（`_dynamic_scale_rblock`），以及更丰富的 config 生成启发式规则。

在 PyTorch 的编译栈里，autotuning 是 Triton 与 Inductor 之间的关键接口：

```
Inductor (Python)                                 Triton (Python + C++)
┌─────────────┐     生成 kernel 代码             ┌──────────────────┐
│  codegen/   │ ──────────────────────────────> │  @triton.jit      │
│  triton.py  │                                  │  (JITFunction)    │
│             │     选择 config 参数             │                   │
│  triton_    │ <────────────────────────────── │  @triton.autotune │
│  heuristics │     (cached_autotune)            │  (Autotuner)      │
│  .py        │                                  │                   │
└─────────────┘                                  └──────────────────┘
```

Inductor 侧（`torch/_inductor/runtime/triton_heuristics.py`）负责生成候选 config 集合。它根据算子类型（逐元素、规约、persistent reduction、模板等），用不同的启发式函数（`triton_config`、`triton_config_reduction` 等）生成一组初始 config。Triton 侧（`autotuner.py`）负责在运行时评估这些 config，选出最优的那个。

Inductor 侧的 `CachingAutotuner` 继承自 `KernelInterface`，不继承 Triton 的 `Autotuner`，但逻辑相似。四项扩展功能的实现如下：

1. 磁盘缓存（`AutotuneCache`）：把 autotuning 结果持久化到磁盘，相同的 kernel 下次运行时可以直接加载最佳 config，不需要重新调优。这一功能通过 `cached_autotune` 函数实现（`triton_heuristics.py:1408-1504`，函数签名在 1408-1416 行）：先尝试从 `AutotuneCache` 读取已有的最佳 config，只有未命中时才做实际调优。
2. 寄存器溢出检测（`CachingAutotuner.bench` 方法，源码第 572-616 行）：如果一个 config 的编译产物有明显的寄存器溢出（`launcher.n_spills > spill_threshold`，源码第 579 行），就跳过这个 config。
3. 动态 RBLOCK 缩放（`_dynamic_scale_rblock` 方法，源码第 306-416 行）：在规约 kernel 中，如果最佳 config 用了过多的寄存器，导致占用率过低，就自动把最大的规约块减半并重新编译，以期改善占用率。
4. 坐标下降调优（`CoordinateDescentTuner`，即前文的 `CoordescTuner`，源码第 820-886 行）：从初始的最佳 config 出发，对每个参数维度做局部搜索。它介于完整网格搜索和单次启发式之间，比完整网格快，比纯启发式精确。

另外，`triton_heuristics.py` 中的 `CooperativeReductionGrid` 类使用的参数是 `RSPLIT`，不是标准的 `XBLOCK`（源码第 2349-2351 行）。

Inductor 生成 Triton kernel 代码和启动参数的完整过程，见 [14-Kernel代码生成](../01-Inductor编译器/14-Kernel代码生成.md) 和 [16-代码生成代码走读与调试](../01-Inductor编译器/16-代码生成代码走读与调试.md)。

## 与 TVM、Halide 的对比

| 维度 | TVM / Halide | Triton |
|---|---|---|
| 调优范围 | 通常调优 tensor 计算的 schedule（如分块、重排序、向量化） | 调优"编译器编译出的代码"的参数（`num_warps` 等是 GPU 启动参数，块形状是 `constexpr`） |
| 代价模型 | 提供基于机器学习的代价模型（XGBoost、神经网络），用来在巨大的搜索空间里快速剪枝 | 不内置代价模型，用户可以选择提供 `perf_model`。默认行为是遍历所有 config |
| 搜索算法 | 支持遗传算法、模拟退火、贝叶斯优化等高级搜索策略 | 默认是网格搜索，Inductor 额外支持坐标下降 |
| 粒度 | schedule 级别的搜索，通常候选更多，单次编译更轻量 | kernel 级别的搜索，候选较少，但每次编译较重，因为涉及完整的 LLVM 和 PTX 编译 |

Triton 的设计假定用户提供的、有意义的 config 数量通常不大（十几个到几十个），所以穷举搜索的代价可以接受。TVM 面对的搜索空间通常很大（数百到数千个 schedule），这是两种不同的取舍。

## 小结

- Autotuning 是 Triton 对 GPU 性能不确定性的做法：编译器无法精确预测 GPU 上的实际性能，所以生成多个变体，直接在硬件上运行并测量。
- `Config` 封装一套完整的编译参数，包括块形状（`kwargs`）、CTA 中的 warp 数（`num_warps`）、软件流水线的级数（`num_stages`）、CTA cluster 的大小（`num_ctas`）等。
- Autotuner 的核心流程是：接收 config，剪枝（提前剪枝加性能模型取前 k 个），对每个 config 编译并测量，取中位数时间最小的，缓存结果。`OutOfResources` 和 `PTXASError` 等异常被处理成无限长的时间，实现了自动剪枝。
- 性能测量用 CUDA 事件计时，预热迭代消除冷启动的影响，清空 L2 缓存保证测量的独立性，自适应的迭代次数让不同大小的 kernel 的测量精度一致。
- Inductor 的 `CachingAutotuner` 在 Triton Autotuner 的基础上增加了磁盘缓存、寄存器溢出检测、动态 RBLOCK 缩放和坐标下降调优。

## 延伸阅读

- Triton Autotuner 源码：`triton/python/triton/runtime/autotuner.py`。
- Inductor Autotuning 源码：`torch/_inductor/runtime/triton_heuristics.py`，Inductor 侧的 config 生成和调优策略。
- 性能测量：`triton/python/triton/testing.py` 中的 `do_bench`。
- Triton 论文：Philippe Tillet 等，"Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations"（MAPS@PLDI，2019），第 4.3 节讨论 autotuning 的设计动机。
- TVM Autotuning：Chen 等，"Learning to Optimize Tensor Programs"（NeurIPS 2018），基于机器学习的代价模型。
- *Engineering a Compiler* 第 8 到 11 章：代码优化的理论基础。
