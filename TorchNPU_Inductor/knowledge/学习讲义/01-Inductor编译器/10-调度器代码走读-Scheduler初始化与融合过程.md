# 10 调度器代码走读：Scheduler 初始化与融合过程

lowering 结束时，`GraphLowering` 持有两组数据。`graph.operations` 是一个 `ir.Operation` 列表，每个 operation 包含 `inner_fn`（闭包）、`ranges`（符号形状）和读写信息。`graph.buffers` 是一个 `ir.Buffer` 列表，每个 buffer 有名称、布局（layout）和 dtype。这份 IR 是一份平坦的、没有优化过的计算描述，有三个问题。节点之间没有显式的依赖边，执行顺序的约束隐含在 buffer 的读写关系里。冗余的节点没有消除，可以合并的 kernel 没有合并。它不考虑峰值内存和 buffer 的生命周期。

调度器的初始化函数 `Scheduler._init()`（`torch/_inductor/scheduler.py:3088-3323`）把这份节点列表变成一张调度图：图上的节点是 `BaseSchedulerNode` 及其子类的实例，节点之间有依赖边，图经过了依赖分析、死代码消除、拓扑排序、算子融合和内存优化，然后交给代码生成阶段。本章按代码和执行过程来写。先看从 lowering 结束到调度器启动的调用链，再逐个看 `_init()` 的各个阶段读了什么、写了什么，然后看融合涉及的几个函数的代码，最后是一个示例在 `_init()` 里的执行模拟、调试路线，以及 IR 图在调度过程中的形态变化。依赖分析的算法和融合的策略分别在 [08-依赖分析](08-依赖分析.md) 和 [09-融合策略与调度](09-融合策略与调度.md) 里讲过，本章用到时只引用。

本章的两份原始材料是骨架分析（`skeleton_tutorial/phase4_scheduling_fusion.md`）和 `Scheduler._init` 调试指南（`key_code_tutorial/scheduler_init_debug_guide.md`），两份都没有写出所依据的 PyTorch 版本号。骨架分析注明它的行号取自 `main` 分支，最近变更的 commit 是 `d63aab0`（2026-04-07）。行号会随代码演进偏移，请以实际源码为准。

## 调度与融合要解决的问题，以及它与 inlining 的分工

### 每个 IR 节点各生成一个 kernel 的代价

lowering 把 FX 图翻译成一组独立的 IR 节点（`Pointwise`、`Reduction`、`ExternKernel` 等）。如果每个 IR 节点各生成一个 kernel，性能会很差，原因有三点。

1. 内存带宽瓶颈。每个 kernel 的输出必须写回全局内存，下一个 kernel 再从全局内存读出来。连续两个逐元素操作（例如 `relu(x) + y`）各生成一个 kernel 时，中间结果 `relu(x)` 要经历一次 store 和一次 load，多出两次本可以避免的全局内存访问。
2. kernel launch 开销。GPU 上每次 kernel launch 约 5-10μs，这是固定开销。100 个小操作变成 100 个 kernel 时，launch 开销可能超过计算本身。
3. 内存浪费。每个中间结果分配独立的 buffer，峰值内存随之膨胀。

调度与融合要做的，是把多个 IR 节点组合成少量高效的 kernel，消除不必要的内存流量和 launch 开销。

### inlining 与 fusion 的分工

把 kernel 组合起来这件事，在 Inductor 里发生在两个阶段。PyTorch 2 论文（ASPLOS 2024）Section 6.4 是这样描述的：

> The biggest speedups in TorchInductor come from combining pointwise, reduction, and scatter kernels together into a smaller number of fused kernels. In TorchInductor, these kernel combinations happen in two places: 1) **Inlining** happens during lowering, and duplicates the body of pointwise kernels into all their consumers when thresholds are met. 2) **Fusion** happens during scheduling, and combines remaining kernels together, and also does **horizontal consumer/consumer fusions**.

两个阶段的区别如下：

```
Lowering 阶段：Inlining
├── 把 pointwise 的循环体复制到消费者的闭包里
├── 消除中间结果的物化（realize）
├── 只处理 producer-consumer 的纵向组合
└── 结果：一部分 IR 节点因 inlining 消失，剩下的节点仍然是独立的

Scheduling 阶段：Fusion
├── 把剩下的独立节点组合成 FusedSchedulerNode
├── 支持纵向融合（producer-consumer）和横向融合（consumer-consumer）
├── 包含依赖分析、内存规划、执行排序
└── 结果：IR 节点被分成 kernel 组，准备代码生成
```

论文 Table 4 给出了消融实验的数据（HuggingFace 模型，float16，A100 GPU）：

| 优化 | 推理加速 | 训练加速 | 移除后的损失 |
|---|---|---|---|
| 全部优化 | 1.91x | 1.45x | — |
| 去 fusion | 1.68x | 1.27x | -0.23 / -0.18 |
| 去 inlining | 1.58x | 1.31x | -0.33 / -0.14 |
| 去 fusion 和 inlining | 0.80x | 0.59x | -1.11 / -0.86（比 eager 模式慢） |

去掉 fusion 和 inlining 之后，Inductor 反而比 eager 模式慢。原因是分解（decomposition）把大算子拆成了很多小算子，要靠 inlining 和 fusion 重新组合才能把性能找回来。两者合起来的效果（推理损失 1.11）远大于各自效果之和（0.23 加 0.33 等于 0.56）。inlining 的机制见 [07-Lowering-从FX图到Inductor-IR](07-Lowering-从FX图到Inductor-IR.md)，本章讲的是调度阶段的 fusion。

### 调度器的三个组成部分和两个辅助系统

| 部分 | 核心文件 | 职责 |
|---|---|---|
| Scheduler | `torch/_inductor/scheduler.py` | 把 IR 节点转换成 SchedulerNode，执行融合、排序，触发代码生成 |
| Dependencies | `torch/_inductor/dependencies.py` | 分析 IR 节点之间的内存读写依赖，为融合决策提供基础 |
| Memory | `torch/_inductor/memory.py` | 分析 buffer 的生命周期，规划内存复用，优化峰值内存 |
| 后端注册 | `torch/_inductor/codegen/common.py` | 后端注册机制，让不同的后端（Triton、C++、CUTLASS）实现各自的融合和代码生成策略 |
| Graph Bridge | `torch/_inductor/graph.py` | 从 lowering 到 scheduling 的桥梁，触发 Scheduler 的创建和代码生成 |

## 从 lowering 结束到调度器启动的调用链

下面的调用树从 `torch/_inductor/compile_fx.py` 创建 `GraphLowering` 开始，到生成 `CompiledFxGraph` 为止。`Scheduler` 在 `graph.codegen()` 里被创建，`_init()` 的各步在创建时执行完毕。

```
compile_fx.py:1473  GraphLowering(gm, example_inputs, ...)
    │
    ▼ compile_fx.py:1508
    graph.run(*example_inputs)
    │  ← Lowering 阶段，产出 IR 图
    │
    ▼ compile_fx.py:1538 / 1552
    graph.codegen() 或 graph.codegen_with_cpp_wrapper()
    │
    ├── graph.py:2546  GraphLowering.codegen()
    │       ├── graph.py:2535  _update_scheduler()
    │       │       └── scheduler.py:3084  Scheduler(self.operations)
    │       │           │  ← 核心入口：从 IR 操作创建 Scheduler
    │       │           │
    │       │           └── scheduler.py:3088  Scheduler._init(nodes)
    │       │               ├── [Step 1] 创建 SchedulerNode (L3103)
    │       │               │   └── create_scheduler_node(n)
    │       │               │       ├── ir.ComputedBuffer/TemplateBuffer → SchedulerNode
    │       │               │       ├── ir.ExternKernel → ExternKernelSchedulerNode
    │       │               │       └── No-op → NopKernelSchedulerNode
    │       │               │
    │       │               ├── [Step 2] 计算依赖 (L3155)
    │       │               │   └── compute_dependencies()
    │       │               │
    │       │               ├── [Step 3] 拓扑排序 (L3156)
    │       │               │   └── topological_sort_schedule()
    │       │               │
    │       │               ├── [Step 4] 死代码消除 (L3157)
    │       │               │   └── dead_node_elimination()
    │       │               │
    │       │               ├── [Step 5] 计算 ancestors (L3159)
    │       │               ├── [Step 6] 计算 input distances (L3160)
    │       │               ├── [Step 7] 创建 Foreach 节点 (L3168)
    │       │               ├── [Step 8] 分配 CUDA streams (L3182)
    │       │               │
    │       │               ├── [Step 9] 融合 (L3189)
    │       │               │   └── fuse_nodes()
    │       │               │       └── [最多 10 轮迭代]
    │       │               │           └── fuse_nodes_once()
    │       │               │               ├── get_possible_fusions()
    │       │               │               │   └── can_fuse() → 合法性检查
    │       │               │               ├── _try_fusion_pairs()
    │       │               │               │   ├── score_fusion_key() → 评分排序
    │       │               │               │   ├── speedup_by_fusion() → 收益评估
    │       │               │               │   └── fuse_two_nodes() → 执行融合
    │       │               │               └── _finish_pending_fusions()
    │       │               │
    │       │               ├── [Step 10] 合并循环 (L3202)
    │       │               ├── [Step 11] 创建 Combo Kernel (L3209)
    │       │               │
    │       │               └── [Step 12] 内存优化排序 (L3219)
    │       │                   └── reorder_for_peak_memory()
    │       │                       ├── 尝试 LPMF/BFS/DFS 三种排序
    │       │                       └── 选择峰值内存最小的方案
    │       │
    │       ├── graph.py:2554  scheduler.codegen()
    │       │   └── scheduler.py:7325  Scheduler.codegen()
    │       │       └── [遍历所有 SchedulerNode]
    │       │           ├── Template → backend.codegen_template()
    │       │           ├── Extern → codegen_extern_call()
    │       │           ├── Foreach → backend.codegen_combo_kernel()
    │       │           └── Fused/Scheduler → backend.codegen_node()
    │       │               └── [后端生成 Triton/C++ kernel 代码]
    │       │
    │       └── graph.py:2561  wrapper_code.generate()
    │           └── 生成 Python/C++ wrapper 代码
    │
    ▼ 编译产物：CompiledFxGraph (可执行的 Python Callable)
```

读写依赖的提取（`extract_read_writes()`，`torch/_inductor/dependencies.py:659`）不在 Step 2 里做，而是在 Step 1 创建 `SchedulerNode` 时由它的初始化函数完成，见本章后面的"依赖提取：RecordLoadStore 与 extract_read_writes()"一节。那时 `RecordLoadStore` 被安装为 `V.ops` 的 handler，它拦截 `ops.load`，把这次访问记成一个 `MemoryDep` 放进 reads；它拦截 `ops.store`，把这次访问记成一个 `MemoryDep` 放进 writes。Step 2 的 `compute_dependencies()` 以各节点的这份读写集合为输入，建立节点之间的依赖边。

### graph.py：创建 Scheduler 的位置

`GraphLowering._update_scheduler()`（`graph.py:2535-2544`）创建 `Scheduler`：

```python
def _update_scheduler(self):
    from .scheduler import Scheduler
    # 创建 Scheduler 时不生成 CUBIN（避免影响融合决策）
    with config.patch("triton.store_cubin", False):
        self.scheduler = Scheduler(self.operations)
```

创建期间 `triton.store_cubin` 被临时关掉，也就是创建 `Scheduler` 时不生成 CUBIN。源码注释给出的理由是，这样不会影响融合决策。

`GraphLowering.codegen()`（`graph.py:2546-2563`）按下面的顺序调用：

```python
def codegen(self):
    with dynamo_timed("GraphLowering.codegen"):
        self.init_wrapper_code()        # 初始化 wrapper 代码生成器
        self._update_scheduler()        # 创建/更新 Scheduler
        self.wrapper_code.push_codegened_graph(self)
        self.scheduler.codegen()        # 触发调度 + 代码生成
        result = self.wrapper_code.generate(...)  # 生成 wrapper
        return result
```

它先初始化 wrapper 代码生成器，然后创建 `Scheduler`，此时 `_init()` 已经做完了调度和融合。接着把图交给 wrapper，调用 `scheduler.codegen()` 让后端生成 kernel 代码，最后由 `wrapper_code.generate()` 生成 Python 或 C++ 的 wrapper 代码。

### 调度阶段的关键调用

| 调用 | 位置 | 作用 |
|---|---|---|
| `Scheduler(operations)` | `scheduler.py:3084` | 把 IR 操作列表转换成调度图 |
| `create_scheduler_node()` | `scheduler.py:3427-3438`（调用在 L3103） | IR Operation 到 SchedulerNode 的映射 |
| `extract_read_writes()` | `dependencies.py:659` | 通过 V.ops handler 分析内存依赖 |
| `compute_dependencies()` | `scheduler.py:3476`（调用在 L3155） | 构建 SchedulerNode 之间的依赖边 |
| `fuse_nodes()` | `scheduler.py:4023` | 最多 10 轮贪心融合 |
| `can_fuse()` | `scheduler.py:5785` | 融合合法性检查，分多个阶段 |
| `score_fusion_key()` | `scheduler.py:6536` | 融合优先级评分 |
| `reorder_for_peak_memory()` | `torch/_inductor/memory.py:913` | 内存优化排序 |
| `Scheduler.codegen()` | `scheduler.py:7325` | 触发后端代码生成 |

### Scheduler.codegen() 对节点类型的分派

调度和融合完成之后，`Scheduler.codegen()`（`scheduler.py:7325-7330`）遍历最终的节点列表：

```python
def codegen(self):
    if config.graph_partition:
        return self._codegen_partitions()
    else:
        return self._codegen(self.nodes)
```

`_codegen()` 对每个节点按类型分派（`scheduler.py:7587-7621`）：

| 节点类型 | 分派到的方法 | 说明 |
|---|---|---|
| Template | `backend.codegen_template()` | 带 prologue 和 epilogue 的模板代码 |
| Extern | `codegen_extern_call()` | 外部库调用 |
| Foreach | `backend.codegen_combo_kernel()` | 并行操作的合并 |
| MixOrder | `backend.codegen_mix_order_reduction()` | 混序规约 |
| Fused/Scheduler | `backend.codegen_node()` | 标准 kernel 代码生成 |

这些节点类型都来自 `_init()`。Template 节点带着融合进来的 prologue 和 epilogue，Foreach 节点由 `create_foreach_nodes()` 创建，MixOrder 节点是 `FusedMixOrderReductions`。各方法的内部过程见 [16-代码生成代码走读与调试](16-代码生成代码走读与调试.md)。

### codegen/common.py：后端注册

调度器通过 `self.backends` 按设备取后端，也就是 `BaseScheduling` 的子类，继承关系见第 09 章。后端的注册在 `torch/_inductor/codegen/common.py`，注册的结果是每个设备一个 `DeviceCodegen`（`codegen/common.py:304-314`）：

```python
@dataclasses.dataclass
class DeviceCodegen:
    scheduling: SchedulingConstructor    # 调度策略（融合、代码生成分派）
    wrapper_codegen: WrapperConstructor  # Wrapper 代码生成
    cpp_wrapper_codegen: ...             # C++ Wrapper（可选）
    fx_wrapper_codegen: ...              # FX IR Wrapper（可选）
```

一个 `DeviceCodegen` 把一个设备的四项内容放在一起：调度策略、Python wrapper 代码生成器，以及两个可选的 wrapper 生成器（C++ wrapper 和 FX wrapper）。注册函数是 `register_backend_for_device()`（`codegen/common.py:400-424`）：

```python
def register_backend_for_device(
    device: str,
    device_scheduling: SchedulingConstructor,    # 如 TritonScheduling
    device_wrapper_codegen: WrapperConstructor,  # 如 PythonWrapperCodegen
    ...
):
    device_codegens[device] = DeviceCodegen(
        scheduling=device_scheduling,
        wrapper_codegen=device_wrapper_codegen,
        ...
    )
```

`init_backend_registration()`（`codegen/common.py:491-612`）注册所有后端，其中 CPU 和 CUDA 两个是这样注册的：

```python
# CPU 后端
register_backend_for_device("cpu",
    lambda scheduling: cpu_backends[config.cpu_backend](scheduling),
    PythonWrapperCodegen, ...)

# CUDA 后端
register_backend_for_device("cuda",
    CUDACombinedScheduling,   # 组合 Triton + CUTLASS 调度
    PythonWrapperCodegen, ...)
```

CPU 的调度器由 `config.cpu_backend` 决定，注册进去的是一个 lambda，调用时按配置从 `cpu_backends` 表里取出调度器的构造函数。CUDA 注册的是 `CUDACombinedScheduling`，它组合了 Triton 和 CUTLASS 两种调度。有了这张表，`Scheduler.get_backend(device)` 第一次遇到某个设备时就能为它创建后端；`create_scheduler_node()` 计算 `group` 时用到的 `group_fn` 也取自这里。

不同后端对融合的约束不一样。Triton（GPU）支持 reduction-broadcast-reduction 融合，C++（CPU）不支持这种融合。每个后端通过 `can_fuse_vertical()` 和 `can_fuse_horizontal()` 实现自己的策略。

## `Scheduler._init()` 的输入、输出与阶段划分

`Scheduler._init()` 的输入是 `list[ir.Operation]`，输出是一个调度节点的列表。列表里的节点之间有依赖边，死节点已经删除，可以融合的节点已经合并成 `FusedSchedulerNode`，节点的顺序同时满足依赖的约束、融合的需要和峰值内存的要求。它所处的位置相当于传统编译器后端的指令调度器：接收 SSA 形式的中间表示，做完调度决策后交给代码生成阶段。`_init()` 里的各个调用与传统编译器概念的对应关系如下：

| `_init()` 中的调用 | 传统编译器里的对应 |
|---|---|
| `Scheduler._init` | 指令调度（instruction scheduling）加循环优化（loop optimization） |
| `compute_dependencies` | 依赖图构建（dependency graph construction），也就是构建 DAG |
| `topological_sort_schedule` | 拓扑排序，保证执行顺序合法 |
| `dead_node_elimination` | 死代码消除（dead code elimination，DCE） |
| `fuse_nodes` | 指令融合（instruction fusion），在这里是 kernel fusion |
| `reorder_for_peak_memory` | 考虑寄存器或内存压力的调度（register pressure aware scheduling） |
| `compute_last_usage` | 活跃变量分析（liveness analysis），确定变量最后使用的位置 |

从整体上看，输入的 IR 经过三段处理再经过一段后处理，得到最终的节点列表：

```
输入（来自 lowering）：GraphLowering.operations（ir.Operation 列表）和 GraphLowering.buffers（ir.Buffer 列表）
    │
    ├── [Step 1-2] IR 节点变成调度节点
    │       得到 SchedulerNode、ExternKernelSchedulerNode、NopKernelSchedulerNode
    ├── [Step 3-8] 依赖分析与排序
    │       建立依赖边、拓扑排序、死代码消除、foreach 分组
    └── [Step 9] 贪心融合
            纵向与横向融合、template 的 prologue/epilogue 融合、benchmark 评估
    │
    ▼
[Step 10-12] 后处理：循环合并、combo kernel、内存排序
    │
    ▼
输出：优化后的 SchedulerNode 列表，每个节点对应一个 kernel 或一个 kernel 组，交给代码生成阶段
```

调度器与它依赖的几个模块之间的关系如下。`_init()` 依次调用列出的七个函数，其中 `compute_dependencies()` 用到 `dependencies.py`，`reorder_for_peak_memory()` 用到 `memory.py`；`codegen()` 按节点类型调用后端的方法，后端在 `codegen/` 目录下，由 `register_backend_for_device()` 注册。

```
GraphLowering (graph.py)
  operations: [ir.Operation]，buffers: [ir.Buffer]
  codegen() 调用 _update_scheduler()，后者创建 Scheduler(operations)
        │
        ▼
Scheduler (scheduler.py)
  _init():    create_scheduler_node()、compute_dependencies()、topological_sort_schedule()、
              dead_node_elimination()、compute_ancestors()、fuse_nodes()、reorder_for_peak_memory()
  codegen():  backend.codegen_node()、backend.codegen_template()、codegen_extern_call()
        │                         │                         │
        ▼                         ▼                         ▼
  dependencies (deps)         memory                  Backend (codegen/)
    MemoryDep                  reorder_for_peak_memory()   TritonScheduling：can_fuse_vertical()、codegen_node()
    StarDep                    compute_memory_timeline()   C++ Scheduling：can_fuse_vertical()、codegen_node()
    WeakDep                    BufferInfo                  CUTLASS Scheduling：codegen_template()
    extract_read_writes()
                                                        后端由 register_backend_for_device() 注册（common.py:400）
```

整个函数分成七个阶段，下表给出每个阶段的行范围、执行的调用和作用。

| 阶段 | 行范围 | 调用 | 作用 |
|---|---|---|---|
| 0a Bootstrap | 3088-3106 | 初始化核心字段，`create_scheduler_node()` | 建立调度器的基本字段，把 IR 节点包装成调度节点 |
| 0b 零维 tensor 与依赖修剪 | 3106-3111 | `update_zero_dim_cpu_tensor()`，`node.prune_deps()` | 标记 CPU 上的零维 tensor，清掉已经满足的依赖 |
| 1 索引构建 | 3112-3146 | 建立 `name_to_node`、`name_to_buf`、`name_to_fused_node`、`name_to_donated_buffer` | 为后面的所有 pass 建立按名称查找的表 |
| 2a 通信排序 | 3147-3153 | `comms.decide_global_ordering_of_comms()` | 让各个 rank 上通信操作的全局顺序一致 |
| 2b 依赖分析 | 3155 | `compute_dependencies()` | 建立节点之间的依赖图 |
| 2c 拓扑排序 | 3156 | `topological_sort_schedule()` | 得到合法的执行顺序 |
| 2d 死代码消除 | 3157 | `dead_node_elimination()` | 移除没有使用者的节点 |
| 2e 祖先与距离 | 3159-3160 | `compute_ancestors()`，`compute_input_distances()` | 计算依赖的传递闭包和节点到输入的距离 |
| 3a foreach 节点 | 3168 | `create_foreach_nodes()` | 把批量操作合并成 `ForeachKernelSchedulerNode` |
| 3b 融合前的自定义 pass | 3171-3172 | `config._pre_fusion_custom_pass` | 用户自定义的融合前变换 |
| 4a stream 分配 | 3180-3187 | `_populate_stream_assignments()` | 为多流并行分配 CUDA stream |
| 4b 融合 | 3189 | `fuse_nodes()` | 把可以融合的节点合并成一个 kernel |
| 4c 融合后的自定义 pass | 3190-3191 | `config._post_fusion_custom_pass` | 用户自定义的融合后变换 |
| 4d 融合后清理 | 3193-3203 | 再次做 DCE，`merge_loops()`，`finalize_multi_template_buffers()` | 清理融合留下的节点，合并循环，为多模板节点定下实现 |
| 5a combo kernel | 3209-3215 | `create_combo_kernel_nodes()` | 把多个小 kernel 合并成 combo kernel |
| 5b 峰值内存排序 | 3219-3228 | `reorder_for_peak_memory()` | 重排节点，降低峰值内存 |
| 5c 计算与通信重叠 | 3232-3279 | `reorder_compute_and_comm_for_overlap()` | 让计算和通信并行 |
| 5d CUDA graph 分区优化 | 3282-3291 | `maybe_reorder_for_minimizing_partition()` 等 | 减少 CUDA graph 的分区数 |
| 6 活跃变量分析 | 3293 | `compute_last_usage()` | 确定每个 buffer 的最后使用点 |
| 7 收尾 | 3295-3323 | 日志、调试图、度量，初始化代码生成用的字段 | 为代码生成阶段准备数据 |

每个阶段读了什么、写了什么，可以按下面的表来看。"写入"一列是这一步结束时新产生或者被更新的数据。

| 阶段 | 读取 | 写入 |
|---|---|---|
| Bootstrap，初始化核心字段 | `V.graph.graph_inputs`、`constants`、`torchbind_constants` 里的名称；输入的 `nodes: list[ir.Operation]` | `self.completed_operations`、`self.available_buffer_names`、`self.nodes` |
| Bootstrap，零维 tensor 标记与依赖修剪 | GPU 节点的 reads；每个节点的 `unmet_dependencies` | `V.graph.zero_dim_cpu_tensor_list`；修剪后的 `node.unmet_dependencies` |
| 索引构建 | `self.nodes` 及其输出 buffer；`V.graph.graph_inputs_original` | `self.name_to_node`、`self.name_to_buf`、`self.name_to_donated_buffer` |
| 通信排序与依赖分析 | `self.nodes`；各节点的 `read_writes` | 重排后的 `self.nodes`；`Buffer.users`；`self.mutation_renames`、`self.mutation_real_name`；`V.graph.mutated_inputs` |
| 排序、死代码消除、祖先、距离 | `unmet_dependencies`；`Buffer.users` | 拓扑有序的 `self.nodes`；`V.graph.removed_buffers`、`removed_operations`；`node.ancestors`；`node.min_input_distance`、`node.max_input_distance` |
| foreach 节点与融合前的自定义 pass | `V.graph.lists`；`config._pre_fusion_custom_pass` | 含 foreach 节点的 `self.nodes` |
| stream 分配与融合 | FX 节点的 metadata；节点对 | `self.node_to_stream`、`self.buff_to_stream`；`FusedSchedulerNode`；更新后的 `self.name_to_fused_node` |
| 融合后清理 | 融合后的 `self.nodes` | 再次做 DCE 的结果；合并后的循环体；`MultiTemplateBuffer` 选定的后端 |
| combo kernel、峰值内存、通信重叠 | `config.combo_kernels`；`config.reorder_for_peak_memory`；`config.reorder_for_compute_comm_overlap` | 重排后的 `self.nodes` |
| 分区优化与活跃变量分析 | 逆序的 `self.nodes` | `node.last_usage` |
| 日志、调试图、度量 | `self.nodes` | `log_ir_post_fusion` 写出的融合后 IR；调试图（PNG）；度量表；代码生成阶段使用的 `self.buffer_names_to_free`、`self.origin_to_index` |

### `_init()` 用到的节点类型和 buffer 类型

`create_scheduler_node()` 把 IR 节点包装成下面这些调度节点类型。各类节点的职责在第 09 章讲过，这里列出源码位置和它们包装的 IR 类型。

```
BaseSchedulerNode (scheduler.py:539)
├── SchedulerNode (scheduler.py:1550)
│     包装 ir.ComputedBuffer（Pointwise/Reduction/Scatter/Scan/Sort）
│     和 ir.TemplateBuffer（mm/conv 等模板 kernel），持有 LoopBody，参与融合和循环合并
├── ExternKernelSchedulerNode (scheduler.py:1506)
│     包装 ir.ExternKernel（cuBLAS/cuDNN/用户自定义 kernel），通常是不可融合的外部调用
├── NopKernelSchedulerNode (scheduler.py:1543)
│     空操作，只用来维护执行顺序
├── FusedSchedulerNode (scheduler.py:1938)
│     snodes: list[BaseSchedulerNode]，代表融合后的节点组，
│     取所有子节点的依赖和输出的并集
│     ├── ForeachKernelSchedulerNode (scheduler.py:2331)
│     │     把并行操作合并成批量执行，支持 combo kernel 模式
│     └── FusedMixOrderReductions (scheduler.py:2176)
│           融合循环顺序不同的 Reduction
├── GroupedSchedulerNode (scheduler.py:2715)
│     分组的节点（例如 combo kernel 的分组），临时分组，带 temp_grouping 标记，阻止外部的融合
└── FusedExternTritonKernelSchedulerNode
      用户自定义 Triton kernel 加 epilogue 融合
```

buffer 在调度层由 `SchedulerBuffer` 表示，它有三个字段。`.node` 是 `ir.Buffer`，即底层的 IR buffer。`.users` 是 `list[NodeUser]`，记录谁在使用这个 buffer，相当于节点的出度。`.defining_op` 是 `BaseSchedulerNode`，记录谁生产了这个 buffer，相当于入度。`SchedulerDonatedBuffer` 是其中特殊的一种：它是可以被原地修改的外部输入 buffer，`defining_op` 为 `None`，表示它不是由图内的节点产出的。捐赠（donate）的含义见本章"索引构建"一节。`NodeUser` 的三个字段和 `SchedulerBuffer` 的方法见第 08 章。其中 `is_weak` 字段来自原地修改的场景：读者只需要等待写者完成，并不意味着读者的 buffer 要存活到写者之后。

## `Scheduler._init()` 各阶段的代码

下面按执行顺序逐段看 `_init()` 的代码。每段先给源码，再说明它读什么、写什么。

### Bootstrap（3088-3111）

```python
# torch/_inductor/scheduler.py:3088-3106

def _init(self, nodes: list[ir.Operation]) -> None:
    super().__init__()
    V.graph.scheduler = self
```

`super().__init__()` 调用的是 `object.__init__`。`V.graph.scheduler = self` 把调度器实例挂到全局上下文 `V.graph` 上，此后任何代码路径都可以通过 `V.graph.scheduler` 访问当前的调度器。`V`（Virtualized）提供的是线程局部存储的效果，它的机制见 [04-基础设施-Virtualized与Handler协议](04-基础设施-Virtualized与Handler协议.md)。

```python
    self.backends: dict[torch.device, BaseScheduling] = {}
    self.post_grad_graph_id = next(_post_grad_graph_counter)
    self._graph_partition_counter = itertools.count()
```

`backends` 是设备到后端调度器的映射，延迟初始化。`post_grad_graph_id` 是全局递增的图 ID，用来区分不同的编译图。`_graph_partition_counter` 是分区计数器，用于 CUDA graph 的分区。

```python
    self.completed_operations: OrderedSet[str] = OrderedSet()
    self.available_buffer_names = OrderedSet(
        [
            *V.graph.graph_inputs.keys(),
            *V.graph.constants.keys(),
            *V.graph.torchbind_constants.keys(),
        ]
    )
```

`completed_operations` 是已完成的操作名集合，调度执行期用它追踪进度。`available_buffer_names` 是当前可用的 buffer 名称集合，初始内容来自三处：

```
V.graph.graph_inputs.keys()         图输入张量的名称（如 "arg0_1", "arg1_1"）
V.graph.constants.keys()            常量的名称（如 "primals_1"）
V.graph.torchbind_constants.keys()  torchbind 常量的名称
```

这些 buffer 在调度开始时就已经可用，不需要等任何节点去计算。调度执行期当一个节点执行完毕时，靠这个集合判断它输出的 buffer 能否被后续节点使用，所以它是一个不断增长的可用资源集合。后面的 `prune_deps()` 也用它判断一个依赖是否已经满足，`compute_dependencies()` 用它判断一个依赖是否需要变成对其他节点的等待。

```python
    self.nodes = [self.create_scheduler_node(n) for n in nodes]
    self.previous_node: BaseSchedulerNode | None = None
    self.current_node: BaseSchedulerNode | None = None
```

这一行把每个 IR 节点包装成调度节点，包装规则见本章后面的 `create_scheduler_node()` 一节。这里用工厂方法产生不同的类型，是因为不同 IR 节点的调度语义不同。`SchedulerNode` 可以通过 Triton 后端融合，有 `LoopBody`，参与循环优化。`ExternKernelSchedulerNode` 通常是 cuBLAS 或 cuDNN 的调用，不能与 Triton kernel 融合。`NopKernelSchedulerNode` 是空操作，可以直接跳过。包装完成时，调度节点已经带有初始化好的 `read_writes`、`group`、`outputs` 等属性。

```python
    self.update_zero_dim_cpu_tensor()

    # some new constants could have been created above
    self.available_buffer_names.update(V.graph.constants.keys())

    for node in self.nodes:
        node.prune_deps()
```

`update_zero_dim_cpu_tensor()`（3106-3111）处理一种边界情况：GPU kernel 读取 CPU 上的零维 tensor 时需要特殊标记，因为零维 tensor 的数据指针处理方式不同。它扫描 GPU 节点的 reads，找出其中的 CPU 零维 buffer，记入 `V.graph.zero_dim_cpu_tensor_list`。这一步可能创建新的常量 buffer，所以紧接着用 `V.graph.constants.keys()` 刷新 `available_buffer_names`。

`prune_deps()` 对每个节点修剪依赖。`unmet_dependencies` 里的依赖，如果它访问的 buffer 在 `available_buffer_names` 里，也就是图输入或常量，就从 `unmet_dependencies` 里去掉。图输入和常量在调度开始时就已经可用，对应的依赖已经满足；不修剪的话，后面的拓扑排序会认为这些节点还有未满足的前驱。代码见第 08 章的 `prune_deps()`。

### 索引构建（3112-3146）

这一段建立后面所有 pass 都要用的查找表。

```python
# torch/_inductor/scheduler.py:3112-3146

# See [Note: Graph Partition Device Contexts]
self.default_device_context: torch.device | None = None

self.name_to_donated_buffer: dict[str, SchedulerDonatedBuffer] = (
    self.get_donated_buffers()
)

self.name_to_node: dict[str, BaseSchedulerNode] = {
    n.get_name(): n for n in self.nodes
}
self.name_to_buf: dict[str, SchedulerBuffer] = {
    buf.get_name(): buf for node in self.nodes for buf in node.get_outputs()
}
self.name_to_fused_node: dict[str, BaseSchedulerNode] = self.name_to_node.copy()
self.mutation_real_name: dict[str, str] = {}
self.mutation_renames: dict[str, str] = {}
self.seen_template_fusions: OrderedSet[
    tuple[BaseSchedulerNode, BaseSchedulerNode]
] = OrderedSet()
```

`get_donated_buffers()` 遍历 `V.graph.graph_inputs_original`（原始输入的有序字典），对每个输入判断它是不是 `ir.DonatedBuffer`。是，就创建 `SchedulerDonatedBuffer(self, value, defining_op=None)`；不是，就跳过。

捐赠 buffer（donated buffer）是在 JAX/XLA 中引入的概念。用户用 `torch.compile` 编译一个函数时，如果某个输入张量在函数执行之后不再被外部使用，也就是没有其他的引用，Inductor 可以把它标记为 donated。这块内存就可以被原地修改，复用为输出的 buffer。这样省掉一次额外的内存分配，是降低峰值内存的手段之一。`SchedulerDonatedBuffer` 的 `defining_op=None` 表示它不是由图内的节点产出的，而是从外部捐赠进来的。

`name_to_node` 把节点列表变成 `{name: node}` 的字典，查找从 O(n) 的遍历变成 O(1)。后面的所有 pass 都要频繁地按名称查找节点，线性扫描的开销不能接受。

`name_to_buf` 用两层循环建立，外层遍历节点，内层遍历每个节点的输出 buffer。`node.get_outputs()` 返回 `list[SchedulerBuffer]`，每个 `SchedulerBuffer` 持有一个 `ir.Buffer`。`buf.get_name()` 就是底层 IR buffer 的名称，例如 `"buf0"`。有了 `name_to_node` 还需要 `name_to_buf`，是因为一个节点可以产出多个 buffer，例如多输出的节点。按节点名只能查到节点，按任意一个 buffer 名都能查到对应的 `SchedulerBuffer`。

`name_to_fused_node` 是 `name_to_node` 的可变副本，初始化时两者相同。它的键覆盖节点产出的所有 buffer 名，也就是 `node.get_buffer_names()` 返回的名字。融合发生时，被融合的子节点的名称会改为指向新的 `FusedSchedulerNode`，所以这个字典在整个生命周期里不断更新，始终反映当前每个名称属于哪个融合节点。

骨架分析给出的 `_init()` 清单里，这一段还有一步处理原地修改带来的重命名：它遍历每个节点的 `get_mutated_names()`。重命名的映射表本身要到依赖分析阶段才由 `compute_dependencies()` 填入，见第 08 章。

`mutation_renames` 和 `mutation_real_name` 现在初始化为空，到依赖分析阶段由 `compute_dependencies()` 填充，过程见第 08 章。原地修改是 Inductor 里比较难处理的问题之一：一个 kernel 原地修改了某个 buffer 之后，后面所有对这个 buffer 的引用都要知道这个名字已经被重命名。`mutation_renames` 记录哪个名字被改成了哪个名字。例如 `buf1` 在产出 `buf0` 的 kernel 内部被修改，就有 `mutation_renames = {"buf1": "buf0"}`。它处理链式的原地修改（A 修改 B，C 又修改 B），查找时沿映射递归到最终的真实名字。`mutation_real_name` 记录新名字对应的原始名字，代码生成时靠它追溯到用户可见的原始名称。

`seen_template_fusions` 是一个去重集合，记录已经尝试过的 template 融合配对，元素是 `(node1, node2)` 元组，用来避免重复计算。

### 通信排序（3147-3153）

```python
# torch/_inductor/scheduler.py:3147-3153

# Must run first to correctly set dependencies, before all other passes that rely on
# reading from .read_writes.reads or .unmet_dependencies
self.nodes = comms.decide_global_ordering_of_comms(
    self.nodes,
    self.name_to_buf,
    self.name_to_fused_node,
)
```

在分布式训练中，各个 rank 上的通信操作（AllReduce、AllGather 等）必须按相同的全局顺序执行。源码注释说明了它必须最先运行的理由：`compute_dependencies()` 和后面的所有 pass 都依赖 `.read_writes.reads` 和 `.unmet_dependencies`。如果各个 rank 上通信操作的顺序不一致，依赖图就不一致，不同的 rank 会生成不同的 kernel。`decide_global_ordering_of_comms` 在所有 rank 之间统一通信操作的执行顺序，做法通常是基于节点名的确定性排序。

### 依赖分析（3155）

```python
# torch/_inductor/scheduler.py:3155
self.compute_dependencies()
```

它的输入有三项：每个节点的 `read_writes`（`.reads` 和 `.writes`）、`V.graph.graph_inputs`，以及各节点输出 buffer 的别名和原地修改信息。处理过程是这样的。先让互为别名的 buffer 共享同一份使用者列表（`name_to_users`），登记 unbacked symbol 的定义和使用。然后对每个节点处理原地修改，产生 `StarDep` 和 `WeakDep`；处理普通的读取，调用 `add_user()`；更新 `mutation_renames` 链。最后把输出标记为不可消除，把 `name_to_users` 转移到 `Buffer.users`。它写出四项结果：每个 buffer 的 `.users` 列表，每个节点完整的 `.unmet_dependencies`，填好的 `mutation_renames` 和 `mutation_real_name`，以及 `V.graph.mutated_inputs`（被修改的输入）。按编译器的概念，它做的是依赖图构建，加上一部分活跃变量分析，后者就是每个 buffer 的使用者列表。逐行的讲解见 [08-依赖分析](08-依赖分析.md)。

### 拓扑排序、死代码消除、祖先和输入距离（3156-3160）

```python
# torch/_inductor/scheduler.py:3156-3160
self.nodes = self.topological_sort_schedule(self.nodes)
if config.use_dce:
    self.dead_node_elimination()
self.name_to_fused_node = {n.get_name(): n for n in self.nodes}
self.compute_ancestors()
self.compute_input_distances()
```

`topological_sort_schedule()` 用 DFS 后序遍历实现拓扑排序。对每个节点调用 `visit(n)`，节点没访问过就标记为已访问，对它的 `unmet_dependencies` 按名称排序后递归访问，最后把节点追加到结果里。两个实现选择各有理由。用 DFS 而不用 BFS 或 Kahn 算法，是因为 DFS 得到的拓扑序让依赖链上的节点尽量相邻，而算子融合倾向于融合相邻的节点，融合的启发式见第 09 章。对依赖按名称排序，是为了确定性：相同的图总是产生相同的调度。两种排序算法的比较见第 08 章。

死代码消除按拓扑序的逆序遍历节点，先访问使用者，再访问生产者。对每个节点做四件事。检查它的每个输出 buffer 的使用者。如果一个 buffer 的使用者都是弱使用者，或者都已经被移除，这个 buffer 可以消除；弱使用者只保证排序，不保证 buffer 存活。如果节点没有任何活跃的 buffer，也没有副作用，整个节点可以消除。最后从 `name_to_buf` 中清理被移除节点的内容。被移除的节点和 buffer 记入 `V.graph.removed_operations` 和 `V.graph.removed_buffers`。

逆序遍历的理由是，拓扑序保证消费者先于生产者被访问。消费者被移除之后，生产者可能也成了死代码，逆序遍历让这种逐级蔓延的消除自然发生。这个算法等价于积极的死代码消除（aggressive dead code elimination，ADCE），它不只消除不可达的代码，也消除结果没有被使用的计算。从效果上看，它相当于从输出节点开始反向标记可达的节点，没有被标记到的节点就是死代码，移除它们并释放它们的 buffer。是否执行这一步由配置项 `config.use_dce` 控制。

死代码消除改变了节点的列表，所以之后 `name_to_fused_node` 按当前的节点列表重建一次。

`compute_ancestors()` 按拓扑序对每个节点计算祖先集合：

```
对拓扑序中的每个 node：
  ancestors = ∅
  对每个 unmet_dependency：
    dep_node_name = name_to_buf[dep.name].defining_op_name()
    ancestors.add(dep_node_name)
    ancestors |= name_to_ancestors[dep_node_name]   ← 传递闭包
  node.ancestors = ancestors
```

每个节点的祖先集合等于它的直接前驱加上这些前驱的祖先集合。融合的启发式用它判断两个节点有没有共同的祖先，有共同祖先的节点可能共享数据，融合的价值更大。它也用来防止融合造成环，见第 09 章。

`compute_input_distances()` 计算每个节点到图输入的最短路径长度和最长路径长度，用的是动态规划：

```
对拓扑序中的每个 node：
  如果没有 unmet_dependencies → 距离为 0（直接依赖图输入）
  否则 → 取所有前驱的距离加 1 之后的最小值和最大值
```

结果记在 `node.min_input_distance` 和 `node.max_input_distance` 上，是给后面的融合器和调度器用的距离标签。两个距离的含义可以这样理解。当多个节点同时处于就绪状态，也就是入度都是 0 时，调度器要先执行其中一个。`max_input_distance` 大的节点处在关键路径上，如果它不先执行，下游的一串节点都要等它，计算延迟就暴露出来。体系结构里把优先执行这类节点叫作延迟隐藏（latency hiding）。`min_input_distance` 相近的两个节点处在图的同一层，调度器倾向于把同一层里互不依赖的节点融合在一起，以提高指令级并行，同时减少寄存器溢出。在融合评分里这两个距离的具体用法见第 09 章。

### foreach 节点与融合前的自定义 pass（3163-3172）

```python
# torch/_inductor/scheduler.py:3163-3172
metrics.ir_nodes_pre_fusion += len(self.nodes)
from torch._inductor.debug import log_ir_post_fusion, log_ir_pre_fusion

log_ir_pre_fusion(self.nodes)
self.num_orig_nodes = len(self.nodes)
self.create_foreach_nodes()

self.nodes = self.topological_sort_schedule(self.nodes)
self.logged_slow_fusion = OrderedSet[tuple[str, str]]()
if config._pre_fusion_custom_pass is not None:
    self.nodes = config._pre_fusion_custom_pass(self.nodes)
```

开头几行记录融合前的节点数（`metrics.ir_nodes_pre_fusion` 和 `self.num_orig_nodes`），用于度量和调试。`log_ir_pre_fusion()` 写出融合前的 IR。

`create_foreach_nodes()`（3168）把 `torch.foreach_*` 系列的操作合并成一个 `ForeachKernelSchedulerNode`，例如 `torch.stack` 和 `torch.cat` 的列表版本：

```
对 V.graph.lists 中的每个名称列表（代表一组 foreach 操作）：
  过滤掉已经被消除的节点和 Nop 节点
  创建 ForeachKernelSchedulerNode(self, snodes)
  在 name_to_fused_node 中把这些名称指向新的 foreach 节点
把 foreach 节点追加到 self.nodes 的末尾
```

foreach 操作在语义上就是对一组 tensor 做相同的操作。`create_foreach_nodes()` 用新的 foreach 节点替换原来各自的节点。合并成一个 kernel 可以减少 kernel launch 的开销，也允许更积极的内存优化。新节点追加在列表的末尾，可能打乱拓扑序，所以紧接着重新做一次拓扑排序。

`logged_slow_fusion` 初始化为空集合，元素是节点名的二元组。`config._pre_fusion_custom_pass` 是用户自定义的融合前 pass，设置之后在这里对节点列表做一次变换。

### stream 分配（3180-3187）

```python
# torch/_inductor/scheduler.py:3180-3187

# Stream assignments must be populated BEFORE fusion
# to prevent fusing nodes across stream boundaries
self.node_to_stream: dict[BaseSchedulerNode, int] = {}
self.buff_to_stream: dict[str, int] = {}
self._multi_stream_nodes: bool = False
self.stream_idx_to_user_obj_idx: dict[int, int] = {}
self._populate_stream_assignments()
```

CUDA stream 是 GPU 上的任务队列，不同 stream 上的操作可以并行执行。用户用 `with torch.cuda.stream(s):` 指定操作在哪个 stream 上执行。源码注释说明了它必须在融合之前运行的理由：不同 stream 上的节点不能被融合，因为融合后的 kernel 只能在一个 stream 上执行。如果先融合再分配 stream，就可能跨越 stream 的边界。

`_populate_stream_assignments()` 从 FX 节点的 metadata 里读取 `custom.stream` 信息，映射成内部的 stream 编号。结果记在两张表里：`node_to_stream` 是节点到 stream 的映射，`buff_to_stream` 是 buffer 到 stream 的映射。

### 融合与融合后的自定义 pass（3189-3191）

```python
# torch/_inductor/scheduler.py:3189
self.nodes = self.fuse_nodes(self.nodes)
```

`fuse_nodes()` 把多个独立的 kernel 合并成一个，消除中间结果的全局内存读写，让中间结果留在 GPU 的缓存或寄存器里。它考虑的条件包括设备相同、迭代空间相同、不跨 stream 的边界、没有循环携带的依赖等。算法的框架是反复检查可以融合的节点对，发现可以融合的一对，就创建包含两者的 `FusedSchedulerNode` 并更新 `name_to_fused_node`，直到无法继续融合。`fuse_nodes()` 及其调用的各个函数在后面"融合相关函数的代码"一节逐个讲。融合的原理和各类融合的判定条件见第 09 章。

紧接着，如果设置了 `config._post_fusion_custom_pass`（3190-3191），就用它对融合后的节点列表再做一次变换。这是用户自定义的融合后 pass。

### 融合后清理（3193-3203）

```python
# torch/_inductor/scheduler.py:3193-3203
if any(
    isinstance(node, FusedExternTritonKernelSchedulerNode)
    for node in self.nodes
):
    self.dead_node_elimination()

self.merge_loops()
self.finalize_multi_template_buffers()
```

这三个调用各有来历。

用户自定义的 Triton kernel 做了 epilogue 融合之后，它原来的输出 buffer 对应的节点可能变成了 `NopKernel`，因为融合后的 kernel 直接写入目标 buffer。所以图里有 `FusedExternTritonKernelSchedulerNode` 时，要再运行一次死代码消除，清掉这些不再有实际作用的节点。

`merge_loops()` 在融合后的 `FusedSchedulerNode` 内部合并循环嵌套，也就是循环融合：

```python
# 融合前：
for i in range(N): A[i] = B[i] + C[i]
for i in range(N): D[i] = A[i] * E[i]

# 融合后：
for i in range(N):
    A[i] = B[i] + C[i]
    D[i] = A[i] * E[i]
```

合并之后，`A[i]` 不需要先写进全局内存再读回来，可以直接在寄存器里传给下一个计算。

`finalize_multi_template_buffers()` 处理 `MultiTemplateBuffer`。这是一种特殊的 IR 节点，它在编译期保留多个候选实现，例如 Triton template 和 cuBLAS，通过 benchmark 选择最优的一个。这一步保证所有没有被融合的 `MultiTemplateBuffer` 都做出了最终的选择。

### combo kernel、峰值内存排序与计算通信重叠（3209-3279）

```python
# torch/_inductor/scheduler.py:3209-3215
if config.combo_kernels:
    with dynamo_timed(
        "Scheduler.create_combo_kernel_nodes",
        log_pt2_compile_event=True,
        log_waitcounter=True,
    ):
        self.create_combo_kernel_nodes(num_ck_nodes=None)

# torch/_inductor/scheduler.py:3219-3228
if config.reorder_for_peak_memory:
    from .memory import reorder_for_peak_memory

    self.nodes = reorder_for_peak_memory(
        self.nodes,
        self.name_to_buf,
        self.name_to_fused_node,
        OrderedSet(V.graph.graph_inputs.keys()),
        OrderedSet(V.graph.get_output_names()),
    )

# torch/_inductor/scheduler.py:3232-3279
if not config.deterministic and config.reorder_for_compute_comm_overlap:
    ...
    self.nodes = comms.reorder_compute_and_comm_for_overlap(self.nodes)

self.process_grouped_nodes()
```

combo kernel 把多个形状不同的 kernel 合并成一个大 kernel。它和普通的融合不同。融合要求迭代空间相同，combo kernel 则是在同一个 kernel 里顺序执行多个各自独立的操作，目的是减少 kernel launch 的开销，适用于大量小 kernel 的场景。`config.combo_kernels` 打开时，由 `create_combo_kernel_nodes()` 创建。

`reorder_for_peak_memory()` 对应指令调度里考虑寄存器压力的调度。指令调度器可以重排指令来减少同时存活的寄存器数量；放到 GPU 上，就是减少同时存活的 buffer 数量，降低峰值显存。它的做法是模拟 buffer 的分配和释放的时间线，找出使峰值内存最小的执行顺序。算法在后面"`memory.py` 的峰值内存优化"一节讲。源码注释说明了它必须最后运行的理由："Peak memory pass and overlap pass must run last, otherwise other reordering passes could undo their effects." 其他的重排 pass 不考虑内存压力，可能破坏内存最优的排序。

计算与通信重叠用在分布式训练里。通信操作（如 AllReduce）在 GPU 和网络之间传输数据，如果计算和通信能并行执行，通信的延迟就被隐藏起来。`reorder_compute_and_comm_for_overlap()` 把计算节点移到通信节点附近，让通信进行的时候 GPU 不空闲。它和峰值内存排序一样要放在其他重排 pass 之后。要求确定性编译时（`config.deterministic` 为真）不做这一步。`process_grouped_nodes()` 做分组节点的后处理。

### CUDA graph 分区优化（3282-3291）

```python
# torch/_inductor/scheduler.py:3282-3291
if (
    config.graph_partition
    and config.triton.cudagraphs
    and config.triton.reorder_for_reducing_graph_partitions
):
    self.nodes = self.maybe_reorder_for_minimizing_partition(self.nodes)
    self.nodes = self.reorder_for_partition_with_simple_dependency(self.nodes)
```

CUDA graph 把多个 GPU 操作录制成一个图，减少 CPU 和 GPU 之间的同步开销。它要求所有操作在同一个 CUDA stream 上，并且没有动态控制流，stream 切换时必须把图切开。这一步通过重排节点来减少切分的次数，目标是减少 CUDA graph 的分区数。三个配置项同时打开时才执行。

### 活跃变量分析（3293）

```python
# torch/_inductor/scheduler.py:3293
self.compute_last_usage()
```

活跃变量分析确定每个变量最后一次被使用的位置，在这之后它占用的内存可以释放。`compute_last_usage()` 的做法是：

```
future_used_buffers = 所有输出 buffer 的名称（它们必须存活到最后）

逆序遍历 self.nodes：
  node.set_last_usage(future_used_buffers, mutation_real_name)
  # set_last_usage 做的事：
  #   对于 node 读取的每个 buffer：
  #     如果该 buffer 不在 future_used_buffers 中
  #     → 它的最后使用就是当前 node → 加入 node.last_usage
  #   将 node 的所有输出 buffer 加入 future_used_buffers
  future_used_buffers.update(node.last_usage)
```

逆序遍历的道理和死代码消除一样：从消费者向生产者遍历，自然就能确定谁最后一次使用了某个 buffer。这一步把全局的 `future_used_buffers` 集合变成每个节点局部的 `node.last_usage`。后者是这个节点负责释放的 buffer 清单，代码生成阶段据此写出释放代码。

### 收尾（3295-3323）

```python
# torch/_inductor/scheduler.py:3295-3301
if torch._inductor.config.test_configs.track_memory_lifecycle:
    self.insert_memory_check_nodes()

log_ir_post_fusion(self.nodes)
V.debug.graph_diagram(self.nodes)
self.debug_draw_graph()

# torch/_inductor/scheduler.py:3303-3323

# used during codegen:
self.buffer_names_to_free: OrderedSet[str] = OrderedSet()

# fx graph node to the position it appears in the graph
# for debug attribution
self.origin_to_index: dict[torch.fx.Node, int] = {}

# The only source of which stream context we are currently in during the codegen phase.
self._current_stream_ctx: EnterCudaStreamContextLine | None = None

get_metric_table("graph_stats").add_row(
    lambda: {
        "graph_id": self.post_grad_graph_id,
        "num_nodes_before_fusion": self.num_orig_nodes,
        "num_nodes_after_fusion": len(self.nodes),
    }
)

self.removed_ops: OrderedSet[str] = OrderedSet()
```

这一段做三件事。测试配置 `test_configs.track_memory_lifecycle` 打开时，`insert_memory_check_nodes()` 插入内存检查节点。`log_ir_post_fusion()` 写出融合后的 IR，`V.debug.graph_diagram()` 和 `debug_draw_graph()` 画出调试图。最后初始化代码生成阶段要用的字段：

| 字段 | 用途 |
|---|---|
| `self.buffer_names_to_free` | 代码生成期间待释放的 buffer 名称集合 |
| `self.origin_to_index` | FX 节点在图中位置的映射，用于调试时追溯 |
| `self._current_stream_ctx` | 代码生成期间当前所在的 CUDA stream 上下文。源码注释说明，它是这个信息的唯一来源 |
| `self.removed_ops` | 被移除的操作，它们的 buffer 仍然需要通过其他方式生成 |

度量表 `graph_stats` 为每个图记下 `graph_id`、融合前的节点数 `num_nodes_before_fusion` 和融合后的节点数 `num_nodes_after_fusion`。

### `_init()` 里各个数据结构的创建和更新

按数据结构来汇总，`_init()` 执行过程中各字段的变化如下。

| 阶段 | 对数据结构的操作 |
|---|---|
| Bootstrap | 创建 `self.nodes`（`list[BaseSchedulerNode]`）、`self.available_buffer_names`、`self.completed_operations` |
| 索引构建 | 创建 `self.name_to_node`、`self.name_to_buf`、`self.name_to_fused_node`、`self.name_to_donated_buffer`；`self.mutation_renames` 和 `self.mutation_real_name` 创建为空 |
| 依赖分析 | 填充临时的 `name_to_users`（`defaultdict`，计算完即销毁）；从它填充 `Buffer.users`（`list[NodeUser]`）；填充 `node.unmet_dependencies`（`OrderedSet[Dep]`）；填充 `self.mutation_renames`、`self.mutation_real_name`；填充 `V.graph.mutated_inputs`、`V.graph.mutated_input_idxs` |
| 拓扑排序与死代码消除 | 重排 `self.nodes`（拓扑序）；缩减 `self.nodes`（移除死节点）；填充 `node.ancestors`（`OrderedSet[str]`）和 `node.min_input_distance`、`node.max_input_distance`；更新 `self.name_to_fused_node`（foreach 节点）；填充 `self.node_to_stream`、`self.buff_to_stream` |
| 融合 | 缩减 `self.nodes`；更新 `self.name_to_fused_node`，使它指向 `FusedSchedulerNode`；修改节点的循环体（循环合并） |
| 内存与排序 | combo kernel 可能缩减 `self.nodes`；峰值内存优化和通信重叠重排 `self.nodes`；填充 `node.last_usage`（`OrderedSet[str]`） |
| 收尾 | 创建 `self.buffer_names_to_free`、`self.origin_to_index`、`self._current_stream_ctx`（初值为 None）、`self.removed_ops`，它们都在代码生成期使用 |

`_init()` 结束后存活的数据结构如下，它们是代码生成阶段的输入：

```
self.nodes                  优化后的调度节点列表（主产物）
self.name_to_buf            buffer 名称 → SchedulerBuffer
self.name_to_fused_node     buffer 名称 → 所属的融合节点
self.mutation_renames       原地修改的重命名映射
self.mutation_real_name     原地修改的原始名映射
self.node_to_stream         节点 → CUDA stream
node.last_usage             每个节点负责释放的 buffer
node.unmet_dependencies     每个节点的未满足依赖
Buffer.users                每个 buffer 的使用者列表
```

## 融合相关函数的代码

### create_scheduler_node() 与 SchedulerNode 的初始化

`create_scheduler_node()`（`scheduler.py:3427-3438`）是把 IR 节点包装成调度节点的工厂方法，在 `_init()` 的 L3103 被调用：

```python
def create_scheduler_node(self, node: ir.Operation) -> BaseSchedulerNode:
    assert node.get_origins() is not None
    if node.is_no_op():
        return NopKernelSchedulerNode(self, node)
    elif isinstance(node, (ir.ComputedBuffer, ir.TemplateBuffer)):
        return SchedulerNode(self, node)
    elif isinstance(node, ir.ExternKernel):
        return ExternKernelSchedulerNode(self, node)
    else:
        raise NotImplementedError(node)
```

| IR 类型 | 调度节点类型 | 用途 |
|---|---|---|
| `ir.ComputedBuffer` | `SchedulerNode` | 标准 kernel，Inductor 会为它生成循环体代码 |
| `ir.TemplateBuffer` | `SchedulerNode`，带 template 标记 | 模板 kernel（mm、conv 等），使用 CUTLASS 或 Triton 模板 |
| `ir.ExternKernel` | `ExternKernelSchedulerNode` | 外部库调用（cuBLAS、cuDNN） |
| no-op 操作 | `NopKernelSchedulerNode` | 空操作，只用于维护依赖顺序 |

`SchedulerNode.__init__`（`scheduler.py:1559-1600`）先调用 `_init_from_node(node)`，初始化 `node`、`ancestors`、距离、`outputs`、`read_writes` 等属性；再调用 `_compute_attrs()` 提取循环结构并计算 group：

```python
class SchedulerNode(BaseSchedulerNode):
    def __init__(self, scheduler, node):
        super().__init__(scheduler)
        self._init_from_node(node)  # 设置 node, ancestors, distances 等
        self._compute_attrs()       # 提取 sizes, body, 计算依赖, 设置 group

    def _compute_attrs(self):
        # 1. 从 IR 节点提取循环大小和循环体
        self._sizes, body = self.node.simplify_and_reorder(...)
        self._body = body

        # 2. 根据后端的 group_fn 设置分组
        device = self.node.get_device_or_error()
        group_fn = self.scheduler.get_backend(device).group_fn
        self.group = (device, group_fn(self._sizes))

        # 3. 提取内存读写依赖
        self.set_read_writes(
            dependencies.extract_read_writes(
                self._body, *self._sizes, normalize=should_normalize
            )
        )
```

`_compute_attrs()` 分三步。`simplify_and_reorder()` 从 IR 节点得到循环大小 `_sizes` 和循环体 `_body`。用设备对应后端的 `group_fn` 把循环大小变成分组键，得到 `group = (device, group_fn(sizes))`。用 `extract_read_writes()` 提取读写依赖，结果放在 `read_writes` 里。

`group` 是 `(device, sizes_tuple)`，用来给节点分组。group 相同的节点有相同的设备和迭代空间，`config.aggressive_fusion` 打开时，它们会被放在一起考虑能否融合。

### 依赖提取：RecordLoadStore 与 extract_read_writes()

`extract_read_writes()`（`dependencies.py:659-698`）在 `V.set_ops_handler(rw)` 的上下文里执行循环体：

```python
# dependencies.py:659-698
def extract_read_writes(fn, *argsizes, normalize=False, prefix="d", hidden_args=()):
    args, var_ranges = index_vars_squeeze(*argsizes, prefix=prefix)

    # 创建 RecordLoadStore handler
    rw = RecordLoadStore(var_ranges, normalize=normalize)

    # 将其安装为 V.ops handler，执行循环体函数
    with V.set_ops_handler(rw):
        fn(*args, *hidden_args)

    # 收集结果
    inner = rw.parent_handler
    return ReadWrites(
        OrderedSet(inner._reads),    # 读依赖集合
        OrderedSet(inner._writes),   # 写依赖集合
        inner._index_exprs,
        range_vars,
        var_ranges,
    )
```

`RecordLoadStore`（`dependencies.py:615-620`）继承自 `V.KernelFormatterHandler`：

```python
class RecordLoadStore(V.KernelFormatterHandler):
    def __init__(self, var_ranges, normalize):
        parent_handler = _RecordLoadStoreInner(var_ranges, normalize)
        super().__init__(parent_handler=parent_handler)
```

真正做记录的是它内部的 handler `_RecordLoadStoreInner`（类定义在 `dependencies.py:509`，`load` 在 581 行，`store` 在 588 行）。它继承 `V.MockHandler`：

```python
class _RecordLoadStoreInner(V.MockHandler):
    def load(self, name, index):
        self._reads.add(MemoryDep(name, *self.canonicalize(index)))

    def store(self, name, index, value, mode=None):
        self._writes.add(MemoryDep(name, *self.canonicalize(index), mode=mode))
```

它的工作过程分六步。创建 `RecordLoadStore` 实例。用 `V.set_ops_handler(rw)` 把它安装为当前的 ops handler。执行循环体函数 `fn(*args)`。函数内部的 `ops.load()` 被拦截，一个 `MemoryDep` 记入 `_reads`。`ops.store()` 被拦截，一个 `MemoryDep` 记入 `_writes`。执行完毕后取出结果，构成 `ReadWrites(reads, writes, ...)`。

这样设计的依据是 define-by-run IR 的一个特点：循环体是一个普通的 Python 函数，它自己并不知道自己的依赖。把 `V.ops` 换成不同的 handler，同一个函数就可以做代码生成、依赖分析、类型传播等不同的事。`canonicalize()` 把索引表达式连同循环变量的范围整理成 `MemoryDep` 需要的形式。快慢两条路径和 `ReadWrites` 各字段的含义见第 08 章。

### fuse_nodes()：最多 10 轮迭代

融合的主循环是 `fuse_nodes()`（`scheduler.py:4023-4056`）：

```python
def fuse_nodes(self, nodes):
    for i in range(10):  # 最多 10 轮
        old_len = len(nodes)
        nodes = self.fuse_nodes_once(nodes, is_reorder_round=False)
        new_len = len(nodes)
        if new_len == old_len or new_len == 1:
            break  # 无法再融合或只剩一个节点

    # 可选的重排序轮
    if config.loop_ordering_after_fusion or config.loop_index_inversion_in_fusion:
        nodes = self.fuse_nodes_once(nodes, is_reorder_round=True)
    return nodes
```

每一轮调用一次 `fuse_nodes_once()`。这一轮没有减少节点数，或者只剩一个节点，就提前结束。循环的上限 10 轮写在 `scheduler.py:4025`。10 轮之后，如果 `config.loop_ordering_after_fusion` 或 `config.loop_index_inversion_in_fusion` 打开，再做一个重排序轮，这时 `is_reorder_round=True`。它尝试通过循环重排序来发现更多的融合机会。

`fuse_nodes_once()`（`scheduler.py:4957-5024`）的一轮分四步：

```
1. prune_redundant_deps()       清理冗余依赖
2. get_possible_fusions()       找到所有合法的融合机会
   └── can_fuse(node1, node2)   多阶段合法性检查
3. _try_fusion_pairs()          贪心选择并执行融合
   ├── score_fusion_key()       评分排序
   ├── speedup_by_fusion()      收益评估（可能包含 benchmark）
   └── fuse_two_nodes()         执行融合
4. _finish_pending_fusions()    完成等待异步 benchmark 结果的融合
```

需要多轮，是因为一次融合会改变节点的依赖和分组，可能打开新的融合机会。两个节点融合成一个 `FusedSchedulerNode` 之后，这个新节点与第三个节点之间可能又满足了融合条件。

`get_possible_fusions()`（`scheduler.py:5078-5132`）负责发现融合机会。它按 `used_buffer_names()` 给节点分组，只遍历共享 buffer 的节点对。对每一对调用 `can_fuse()` 检查合法性。如果 `config.aggressive_fusion` 打开，还检查 group 相同的节点对。最后按分数降序排序返回。

`fuse_two_nodes()`（`scheduler.py:4721-4743`）执行一次融合：

```python
def fuse_two_nodes(self, node1, node2, fused_nodes):
    device = node1.get_device()
    node3 = self.get_backend(device).fuse(node1, node2)  # 后端创建 FusedSchedulerNode
    fused_nodes.remove(node1)
    fused_nodes.remove(node2)
    fused_nodes.add(node3)
    self.name_to_fused_node.update({n.get_name(): node3 for n in node3.get_nodes()})
    return node3
```

融合由后端完成，`get_backend(device).fuse(node1, node2)` 返回新的 `FusedSchedulerNode`。原来的两个节点从待融合的集合 `fused_nodes` 里去掉，新节点加进去。`name_to_fused_node` 里原来指向两个子节点的名称，全部改为指向新节点。

### can_fuse() 的七个检查阶段

`can_fuse()`（`scheduler.py:5785-6029`）是融合合法性的总入口，检查分成七个阶段：

```
can_fuse(node1, node2)
│
├── Stage 1: 基本检查
│   ├── 不能融合自身
│   ├── 不能跨 CUDA stream
│   └── 特殊节点类型检查（Grouped, Nop）
│
├── Stage 2: ExternKernel 特殊处理
│   ├── UserDefinedTritonKernel 只能做 epilogue 融合
│   └── 检查 can_fuse_epilogue()、布局兼容性
│
├── Stage 3: Template Prologue 融合
│   ├── node2 是 Template + node1 是 Pointwise
│   ├── 检查 config.prologue_fusion
│   ├── 检查无 aliasing/mutation
│   └── 检查 prologue 融合启发式
│
├── Stage 4: Template Epilogue 融合
│   ├── node1 是 Template + node2 是 Pointwise
│   ├── 检查 config.epilogue_fusion
│   └── 检查 consumer 是 functional pointwise
│
├── Stage 5: Buffer 级检查
│   ├── 检查 no_fuse_buffer_names 黑名单
│   └── 检查设备兼容性
│
├── Stage 6: 内存评分与变换尝试
│   ├── score_fusion_memory() → 评估共享内存
│   ├── 如果分数低于阈值，尝试循环重排序
│   ├── 尝试维度扩展（expand_dimension）
│   └── 尝试循环索引反转（loop_index_inversion）
│
└── Stage 7: 后端特定检查
    ├── V.choices.can_fuse() → 全局策略
    ├── 纵向融合：can_fuse_vertical() + backend.can_fuse_vertical()
    └── 横向融合：backend.can_fuse_horizontal()
```

阶段这么多，是因为融合的正确性涉及几个层面：数据依赖、内存布局、设备约束、后端能力。任何一层不满足，都会导致计算结果错误或者 kernel 崩溃。

前两个阶段处理的是不能走通用路径的节点。阶段 1 先排除自身融合、跨 CUDA stream 的融合，以及 `GroupedSchedulerNode` 和 `NopKernelSchedulerNode` 这两类特殊节点。阶段 2 处理外部 kernel：用户自定义的 Triton kernel（`UserDefinedTritonKernel`）只能做 epilogue 融合，要检查 `can_fuse_epilogue()` 和布局是否兼容。

阶段 3 和阶段 4 处理模板节点的 prologue 融合和 epilogue 融合，见本章"模板的 prologue 与 epilogue 融合"一节。prologue 融合要求 `node2` 是模板节点、`node1` 是逐元素节点，`config.prologue_fusion` 打开，没有别名和原地修改，并且满足 prologue 融合的启发式。epilogue 融合要求 `node1` 是模板节点、`node2` 是逐元素节点，`config.epilogue_fusion` 打开，并且消费者是 functional 的逐元素节点。

阶段 5 查 `no_fuse_buffer_names` 黑名单，以及两个节点的设备是否兼容。阶段 6 先用 `score_fusion_memory()` 估计两个节点共享的数据量，分数低于阈值时依次尝试三种变换，看变换之后能否融合：循环重排序、维度扩展（`expand_dimension`）、循环索引反转（`loop_index_inversion`）。阶段 7 交给后端：先用 `V.choices.can_fuse()` 做全局的策略判断，`V.choices` 的设置方法见第 09 章；纵向融合再经过调度器的 `can_fuse_vertical()` 和后端的 `backend.can_fuse_vertical()`；横向融合经过后端的 `backend.can_fuse_horizontal()`。

`can_fuse()` 的每一条拒绝路径都有 `WhyNoFuse` 记录，可以用 `TORCH_LOGS="fusion"` 查看，见第 09 章。

论文对 `can_fuse` 的描述是："returns True if two nodes can be fused together. This checks dependency edges, and also checks many other properties to ensure correctness of a fusion."

### can_fuse_vertical()：按索引表达式匹配读写依赖

`can_fuse_vertical()`（`scheduler.py:6031-6090`）判断生产者 `node1` 和消费者 `node2` 能否纵向融合。它的做法是把 `node2` 尚未满足的读依赖逐个与 `node1` 的写依赖配对：

```python
def can_fuse_vertical(self, node1, node2):
    # node1 = producer, node2 = consumer
    remaining_deps_by_name = defaultdict(list)

    # 收集 node2 的未满足依赖（需要从上游读取的 buffer）
    for dep in node2.unmet_dependencies:
        name = self.mutation_renames.get(dep.name, dep.name)
        if isinstance(dep, WeakDep) and self.fusable_weak_dep(dep, node1, node2):
            continue  # 弱依赖可特殊处理
        remaining_deps_by_name[name].append(dep)

    # 尝试将 node1 的写依赖与 node2 的读依赖配对
    for cd in node1.read_writes.writes:
        if not isinstance(cd, (MemoryDep, StarDep)):
            continue
        remaining = remaining_deps_by_name.get(
            self.mutation_renames.get(cd.name, cd.name)
        )
        if remaining:
            for rd in remaining:
                if self.fusable_read_and_write(rd, cd):
                    remaining.remove(rd)  # 匹配成功！
```

每个依赖的名字先经过 `mutation_renames` 换成真实的 buffer 名。`WeakDep` 是原地修改带来的排序约束，由 `fusable_weak_dep()` 单独判断。然后遍历 `node1` 写出的每个 `MemoryDep` 或 `StarDep`，在同一名字的未满足读依赖里找能配对的。配对的条件是 `fusable_read_and_write(rd, cd)`，配对成功就把这个读依赖从列表里去掉。读依赖全部被 `node1` 的写覆盖，融合才是合法的。

配对时不只比较 buffer 的名称，还要比较索引表达式。`fusable_read_and_write()`（`scheduler.py:6149`）检查的是读的索引等于写的索引。论文用下面的例子说明符号内存地址为什么重要：

> Symbolic memory addresses are important in determining which fusions are legal. For example, if one kernel writes buf0 in forwards order, but a consumer reads in reverse order (using ops.load('buf0', s0 - 1 - i0)), then those nodes cannot be fused.

论文说 `can_fuse` "checks dependency edges"，源码里 `can_fuse_vertical()` 的检查精确到了 `MemoryDep` 的索引，比论文的描述更细。

### score_fusion_memory()：估算节省的内存流量

`score_fusion_memory()`（`scheduler.py:6207-6305`）估计融合两个节点能节省多少内存流量：

```python
def score_fusion_memory(self, node1, node2):
    # 策略 1: 标准情况 —— 计算共享依赖的总字节数
    common_deps = (node1.reads | node1.writes) & (node2.reads | node2.writes)
    score = sum(dep_size for dep in common_deps)

    # 策略 2: 如果没有精确匹配，检查同 buffer 不同索引的重叠
    if score == 0:
        # 给予 buffer 重叠奖励（高重叠率意味着好的缓存局部性）
        common_buffer_size = ...
        total_read_size = ...
        overlap_ratio = common_buffer_size / total_read_size
        if overlap_ratio > 0.5:
            score = overlap_ratio * ...
```

策略 1 是标准情况。取两个节点读写依赖的交集，把共同依赖的字节数加起来，这个数就是融合省掉的内存流量。策略 2 处理没有精确匹配的情况：两个节点访问同一个 buffer 的不同索引时，计算共同部分占读取总量的比例 `overlap_ratio`。比例超过 0.5 时按比例给分，理由是重叠率高意味着好的缓存局部性。共享数据评分为 0 的节点对不会融合，因为没有共享数据的融合没有收益，见第 09 章。

论文给出的融合评分依据有三项：融合的类别，pointwise、reduction、template 的优先级不同；估计节省的内存流量字节数；两个节点在原始图中的距离，越短越好。`score_fusion_key()`（`scheduler.py:6536-6542`）本身只是传给 `list.sort` 的 key 函数，实际的评分逻辑在 `V.choices.score_fusion()` 里。最终的实现类，骨架分析记为 `LookupTableChoices`，第 09 章按 `torch/_inductor/choices.py:96-110` 的源码记为 `InductorChoices`，两处说法不一致，以源码为准。

### FusedSchedulerNode

`FusedSchedulerNode`（`scheduler.py:1938-2137`）是融合的产物。下面的代码是它合并两个节点属性时的简化写法：

```python
class FusedSchedulerNode(BaseSchedulerNode):
    snodes: list[BaseSchedulerNode]  # 包含的子节点

    @staticmethod
    def fuse(node1, node2):
        # 合并两个节点的属性
        fused = FusedSchedulerNode(node1.scheduler)
        fused.snodes = node1.get_nodes() + node2.get_nodes()
        # union 未满足的依赖
        fused.unmet_dependencies = node1.unmet_dependencies | node2.unmet_dependencies
        # 但减去内部已满足的依赖
        fused.unmet_dependencies -= satisfied_deps
        return fused
```

这个类的要点如下。`snodes` 是包含的所有子节点列表。`node1.get_nodes()` 和 `node2.get_nodes()` 把两个节点展开成一维的节点列表，`node1` 自己已经是 `FusedSchedulerNode` 时得到的也是一维的结果。`unmet_dependencies` 是两个节点未满足依赖的并集，再去掉组内已经被满足的依赖，也就是被生产者的写满足的读，所以剩下的都是还要上游节点提供的。`group` 取子节点中最大的 group，它决定 kernel 的参数。`min_order` 和 `max_order` 是子节点在原始序列中的位置范围。

`fuse()` 在源码里是接收 `node1`、`node2` 并返回 `FusedSchedulerNode` 的 classmethod。`FusedSchedulerNode` 的类定义和融合后的循环重排序见第 09 章，`ReadWrites.merge_list()` 怎样合并子节点的依赖见第 08 章。

## 贪心融合算法

PyTorch 2 论文 Section 4.4 这样描述调度器的融合算法：

> In a loop, until no additional fusions remain (since some fusions can open additional fusion opportunities), TorchInductor will perform the following greedy algorithm: 1) find all fusion opportunities; 2) score each of the fusion opportunities and sort by that score; 3) for each fusion opportunity, check if that fusion remains legal and if so apply it.

写成伪代码是：

```
function GREEDY_FUSION(nodes):
    for iteration in 1..10:
        # 1. 发现所有合法融合机会
        fusions = []
        for (node1, node2) in pairs_sharing_buffers(nodes):
            if can_fuse(node1, node2):
                fusions.append((node1, node2))

        # 2. 按分数降序排序
        fusions.sort(key=score_fusion, reverse=True)

        # 3. 贪心应用
        for (node1, node2) in fusions:
            if still_legal(node1, node2):  # 可能被之前的融合影响
                fused = FusedSchedulerNode(node1, node2)
                replace(node1, node2, fused)

        if len(nodes) unchanged:
            break
    return nodes
```

第 3 步要再检查一次合法性，是因为前面的融合已经改变了图。一个节点被融合进 `FusedSchedulerNode` 之后，它与其他节点的依赖关系变了，排序时合法的融合对到执行时可能不再合法。

最坏情况下的复杂度是 O(10 × N² × M)，N 是节点数，M 是每次 `can_fuse` 检查的开销。实际上 `get_possible_fusions()` 按 buffer 分组，配对搜索只在共享同一个 buffer 的节点之间进行，复杂度接近 O(N)，见第 09 章。

论文对评分函数的描述是："used to order different fusion possibilities. The fusion score orders fusions by: 1) the category of the fusion (e.g. pointwise/reduction/template); 2) estimated bytes of memory traffic saved by the fusion; and 3) shorter distance between nodes in the original graph."

## 循环融合的合法性及其与 Inductor 融合的对应

循环融合（loop fusion）把两个或多个独立的循环合并成一个循环，收益有三点。如果第一个循环写入数组 `T`，第二个循环读取 `T`，融合后 `T` 可以留在寄存器或缓存里，不必写回主存。融合后对同一份数据的多次操作在时间上更紧凑，缓存命中率提高。循环控制（迭代变量的更新、循环条件的判断）从两次变成一次。

```
融合前：                              融合后：

for i in 0..N:                        for i in 0..N:
    T[i] = f(A[i])        ──▶             tmp = f(A[i])     ← tmp 在寄存器中
for i in 0..N:                             B[i] = g(tmp)     ← 无需读主存
    B[i] = g(T[i])

中间数组 T 需要分配 N 个元素           中间值 tmp 只需 1 个寄存器
两次循环 = 2N 次迭代控制开销           一次循环 = N 次迭代控制开销
```

融合是否合法有明确的判断标准。第二个循环的数据依赖第一个循环的输出时，是生产者-消费者融合（producer-consumer fusion），融合后迭代的顺序不变，依赖自然满足，所以是安全的。两个循环没有依赖关系时，是独立循环融合（independent loop fusion），融合也是安全的，但两者的迭代空间必须相同。有三种情况会阻止融合：融合改变了依赖距离（dependence distance）；融合导致了非法的依赖，例如读后写的 WAR 变成了写后读的 RAW；融合导致寄存器压力过高。

ML 模型里的计算天然形成链式的数据流，例如 `Linear → ReLU → Dropout → Linear → ...`。在 Inductor IR 里，每个算子被 lowering 成独立的 IR 节点，每个节点对应一个隐式的循环。如果每个节点生成独立的 kernel，中间张量就必须在 GPU 的全局内存里来回搬运。对 GPU 来说，全局内存的带宽（HBM3 约 2 TB/s）远低于计算的吞吐（A100 的 FP16 约 312 TFLOPS），所以把数据留在寄存器或共享内存里是性能的关键。

`fuse_nodes()`（`scheduler.py:4023`）把多个 IR 节点分成一组 `FusedSchedulerNode`，概念上就是一个融合后的循环，最后生成一个 Triton kernel（GPU）或 C++ kernel（CPU），称为 SNF（Single Nested Forall）。编译器理论里的几条规则在 Inductor 里各有对应的实现：

| 循环融合的规则 | Inductor 里的实现 |
|---|---|
| 生产者-消费者融合 | 纵向融合（`can_fuse_vertical()`，`scheduler.py:6031`），把逐元素的生产者和逐元素的消费者合并 |
| 独立循环融合 | 横向融合（consumer-consumer），把共享输入、彼此没有依赖的节点合并 |
| 融合的阻止条件 | `can_fuse()`（`scheduler.py:5785`）里的依赖分析、索引表达式匹配和后端约束 |

论文 Table 4 的消融实验（见本章开头）说明了融合的作用：去掉 fusion 和 inlining 之后，性能从 1.91 倍加速变成 0.80 倍，比 eager 模式还慢。

## 符号依赖匹配

融合合法性要解决的问题是符号索引的匹配。例如生产者按正向索引写 `buf0`，消费者按反向索引读 `buf0`：

```python
# Producer 写 buf0 使用正向索引
ops.store("buf0", d0 * N + d1, value)

# Consumer 读 buf0 使用反向索引
ops.load("buf0", (M - 1 - d0) * N + d1)
```

两个 `MemoryDep` 的索引表达式不同，要先经过 `normalize_with_stride_order()` 标准化再比较。标准化之后仍然不匹配，这两个节点就不能融合，因为生成不出一个同时满足两种访问模式的统一循环。

这类判断在编译器理论里有对应的工具。对于嵌套循环里的依赖，依赖向量（dependence vector）用向量表示依赖在各个循环维度上的距离，例如 `(1, 0, -1)` 表示在第 1 维上是正向依赖，第 2 维没有依赖，在第 3 维上是反向依赖。依赖向量决定了哪些循环变换是合法的：变换如果改变了依赖向量的符号，或者引入了反向依赖，就不合法。独立性测试（independence testing）用 GCD 测试、Banerjee 不等式等方法，判断两个数组引用是否可能指向同一个内存位置，从而确定有没有依赖。Inductor 用符号索引的比较做同样的事，`can_fuse_vertical()` 里的 `fusable_read_and_write()` 对应的就是独立性测试。`MemoryDep.decide_loop_order_to_match()` 通过比较两个依赖的 stride 模式，判断能否通过调整循环顺序来消除冲突，见第 08 章。

依赖分析对调度和融合的作用有三处。融合必须合法，两个节点的依赖关系在融合之后仍然要能满足。执行顺序必须遵守依赖，拓扑排序在依赖的约束下进行。对 buffer 的原地修改引入了额外的排序约束，这部分由 `WeakDep` 跟踪。

## 横向融合

横向融合（horizontal fusion，也译作水平融合）把共享输入但没有依赖关系的节点合并：

```
原始：                          横向融合后：
buf0 ──▶ [relu] ──▶ buf1       buf0 ──▶ [relu + sigmoid] ──▶ buf1, buf2
buf0 ──▶ [sigmoid] ──▶ buf2    （只读一次 buf0，两个操作在同一个 kernel 里）
```

两个节点都读 `buf0`，彼此之间没有数据传递。这种融合省不掉中间 buffer，收益来自减少对共享 buffer 的读取次数和 GPU 缓存的局部性：`buf0` 只从全局内存读一次，同时算出两个输出。论文把这种融合叫作 horizontal consumer/consumer fusions。在源码里，横向融合的收益由 `score_fusion_memory()` 评估，主要看两个节点共享的 buffer；后端的 `can_fuse_horizontal()` 检查是其中的一步，不是每一对横向融合的节点都需要显式经过它。

三种融合方向可以用同一张图表示：

```
纵向融合（vertical fusion，Producer → Consumer）

  [SchedulerNode A] ──write──▶ buf0 ──read──▶ [SchedulerNode B]
                 └────────── 融合为 ──────────┘
                  [FusedSchedulerNode(A, B)]
  条件：B 的读依赖能被 A 的写完全满足（can_fuse_vertical, scheduler.py:6031）

横向融合（共享输入的独立消费者）

  [Node A] ──read──▶ buf0 ◄──read── [Node B]
        └─────────── 融合为 ───────────┘
        [FusedSchedulerNode(A, B)]
  条件：A 和 B 没有依赖关系，共享内存访问（score_fusion_memory 评估收益）

Template 融合（Epilogue / Prologue）

  Epilogue:  [Template mm] ──▶ [Pointwise relu]    relu 融入 mm kernel 的 epilogue
  Prologue:  [Pointwise exp] ──▶ [Template conv]   exp 融入 conv kernel 的 prologue
  条件：Template 启用对应的融合标志（config.epilogue_fusion / config.prologue_fusion）
```

各类融合的条件和收益汇总如下：

| 融合类型 | 条件 | 收益 |
|---|---|---|
| 纵向（Pointwise 到 Pointwise） | 依赖边精确匹配：`can_fuse_vertical()`，读索引等于写索引 | 消除中间 buffer；减少 kernel launch；中间值在寄存器里传递 |
| 纵向（Pointwise 到 Reduction） | Reduction 的输出被 Pointwise 消费；`can_fuse_vertical()` 支持这种 reduction 类型 | 消除 reduction 输出的全局内存写入；reduction 的输出仍然需要 store |
| 横向（Pointwise 与 Pointwise） | 没有依赖关系；共享输入 buffer；`score_fusion_memory` 大于 0 | 共享的输入只读一次；GPU 缓存局部性；减少总的内存流量 |
| Epilogue 融合 | `config.epilogue_fusion`；Template 允许；消费者是 functional 的 | relu、sigmoid 等融入 mm 或 conv kernel 的尾部；没有额外的 kernel launch |
| Prologue 融合 | `config.prologue_fusion`；生产者是 Pointwise；Template 允许 | exp、sigmoid 等融入 mm 或 conv kernel 的头部；没有额外的 kernel launch |

## 模板的 prologue 与 epilogue 融合

模板节点（`TemplateBuffer`，例如 mm 和 conv）不走通用的逐元素融合。它有自己的一类融合：把逐元素操作融合到模板 kernel 的开头（prologue）或者结尾（epilogue）。

```
Epilogue 融合：把 pointwise 操作融入模板 kernel 的尾部

原始：                                       融合后：
[A @ B = buf0] ──▶ [relu(buf0) = buf1]      [A @ B + relu] ──▶ buf1
    mm kernel          pointwise kernel        单个 mm kernel + epilogue

Prologue 融合：把 pointwise 操作融入模板 kernel 的头部

原始：                                       融合后：
[exp(x) = buf0] ──▶ [conv(buf0, w) = buf1]  [conv(exp(x), w)] ──▶ buf1
 pointwise kernel       conv kernel          单个 conv kernel + prologue
```

条件是模板启用了对应的融合标志：epilogue 融合看 `config.epilogue_fusion`，prologue 融合看 `config.prologue_fusion`。`can_fuse()` 的 Stage 3 和 Stage 4 分别处理这两种情况。模板节点与后面的逐元素节点怎样合并、合并之后代码怎样生成，见第 09 章。

## 指令调度理论在 `_init()` 中的体现

指令调度是编译器后端的核心优化之一，目标是确定操作的最优执行顺序，使总延迟最小，并最大限度地利用硬件资源。经典理论包括三部分。

列表调度（list scheduling）把操作按优先级排序，依次分配到最早可用的功能单元上。优先级通常基于关键路径长度（critical path length），也就是从该操作到图结束的最长路径。关键路径分析（critical path analysis）通过构建依赖的 DAG，计算每个节点的最早开始时间和最晚开始时间；关键路径上的任何延迟都会直接延长总的执行时间。寄存器压力敏感的调度（register-pressure-sensitive scheduling）在调度过程中同时考虑寄存器的需求。过度激进的并行化会让同时活跃的值过多，超出寄存器的容量，引起溢出（spill），性能反而下降。

```
经典列表调度的核心思想：

  原始操作序列          调度后（优先级 + 资源约束）
  ──────────           ───────────────────────────
  A ──▶ B ──▶ D       Time 0:  [A]  [C]    ← A、C 无依赖，并行
  A ──▶ C ──▶ D       Time 1:  [B]          ← B 等 A 完成
       B ──▶ D       Time 2:  [D]          ← D 等 B、C 完成
       C ──▶ D

  关键路径: A→B→D (长度 3)
  调度目标: 在不延长关键路径的前提下，尽可能重叠独立操作
```

Inductor 的调度器面对的不是单条指令，而是一组 IR 节点（`Pointwise`、`Reduction` 等）。这些节点之间同样有依赖关系和资源约束。调度器要把它们组织成高效的 kernel 执行组：哪些节点可以合并成同一个 kernel，哪些必须独立执行，执行的先后顺序怎样安排。这是指令调度理论在更高抽象层次上的应用。`Scheduler._init()`（`scheduler.py:3088`）的 Step 3（拓扑排序）和 Step 12（内存优化排序）直接体现了调度思想，具体是三处：

- 拓扑排序（`topological_sort_schedule()`）对应列表调度里的依赖约束，生产者必须先于消费者执行。
- `reorder_for_peak_memory()`（`memory.py:913`）对应寄存器压力敏感的调度。它通过重排执行顺序降低峰值内存，相当于减少同时活跃的 live range。
- kernel 边界的确定。融合后的每个 `FusedSchedulerNode` 就是一个调度单位，类似一个"指令包"，它的边界由融合算法和后端的约束共同决定。

节点顺序的优化和优先级的计算在 [13-指令调度](13-指令调度.md) 里有进一步的讨论。

## 分块在调度阶段的体现

分块（tiling）的数学原理在 [11-Tiling专题](11-Tiling专题.md)，分块候选的生成和评分在第 09 章。调度阶段有三处代码已经为分块做了准备。

`SchedulerNode` 的 `group` 属性 `(device, group_fn(sizes))` 定义了节点的迭代空间，后端据此决定 kernel 的分块策略。到代码生成阶段，Triton 后端的 `target_python_body_for_node()` 把循环体转换成分块的 Triton kernel，`tl.programs` 对应分块后的外层循环，每个 program 实例处理一个块。对规约节点，Inductor 把它拆成 partial reduction 和 final reduction 两个阶段，这也是一种分块处理。

分块之所以必要，与 GPU 的内存层次有关。骨架分析和第 09 章给出的延迟数字不同，下面把两处并列出来：

| 存储层次 | 骨架分析给出的容量和延迟 | 第 09 章给出的延迟 |
|---|---|---|
| 全局内存（HBM） | 容量 40-80 GB，约 200 cycles | 约 400 cycles |
| 共享内存 | 每个 SM 约 48-164 KB，约 20 cycles | 共享内存和 L1 约 30 cycles |
| 寄存器文件 | 每个 SM 约 256 KB，约 1 cycle | 约 1 cycle |

两处的数字不同，出处在表头里分别注明，讲义不判断哪一组更准。它们共同说明的是，各层之间的延迟相差一个数量级以上。生成的 Triton kernel 通过分块，让每个线程块只把自己那一块数据加载到共享内存或寄存器里，避免频繁访问全局内存。块的大小太小，循环的开销增大；太大，又超出快速存储的容量。最优的块大小取决于目标硬件的缓存层次参数，例如 L1 和 L2 的大小、缓存行的大小和关联度。

## 寄存器压力对融合的约束

寄存器压力（register pressure）指程序执行的某个点上，同时需要保存在寄存器里的值的数量。它超过硬件的寄存器数量时，编译器必须把一部分值溢出到内存，性能明显下降。下面的例子是活跃范围（live range）的概念：

```
操作序列：          活跃变量分析：
────────        ─────────────
t1 = a + b         live: {t1}              ← t1 从此处开始活跃
t2 = c * d         live: {t1, t2}          ← t2 开始活跃
t3 = t1 + t2       live: {t3}              ← t1, t2 被使用后结束活跃
t4 = e - f         live: {t3, t4}          ← t4 开始活跃
result = t3 * t4   live: {result}          ← t3, t4 被使用后结束活跃

最大同时活跃变量数 = 2 （寄存器压力的峰值）

如果硬件只有 1 个寄存器 → 必须 spill，性能下降
如果硬件有 2+ 个寄存器 → 无需 spill，最优执行
```

两个活跃范围的生存期重叠时，它们在干涉图（interference graph）里有一条边。图着色算法给相邻的节点分配不同的颜色，也就是不同的寄存器。需要的颜色数多于寄存器数时，就必须溢出。寄存器压力敏感的调度在指令调度阶段就考虑寄存器分配的影响，有时故意把一些操作串行化，降低同时活跃的值的数量，避免溢出。这是并行性和寄存器压力之间的取舍。

GPU kernel 的寄存器资源很有限：

| 硬件 | 寄存器文件大小 | 每个 SM/CU 的寄存器数 | 每个线程的最大寄存器数 |
|---|---|---|---|
| NVIDIA A100 | 256 KB/SM | 65536 个 32-bit 寄存器 | 255 |
| NVIDIA H100 | 256 KB/SM | 65536 个 32-bit 寄存器 | 255 |

每个线程用的寄存器越多，同一个 SM 上能同时驻留的线程块就越少，占用率（occupancy）随之降低。融合的节点太多时，单个 kernel 要同时保持过多的中间值，寄存器压力上升，性能可能反而下降。所以融合并非越多越好。下面是两种极端情况的对比：

| | 过少融合 | 过多融合 |
|---|---|---|
| kernel | Kernel 1 和 Kernel 2 两个 | 一个很大的融合 kernel |
| 每个线程的寄存器数 | 20 | 120 |
| 线程数 | 1024 | 256 |
| occupancy | — | 低 |
| spill | — | 可能 |
| 编译时间 | — | 长 |
| 代价 | 两次 launch，中间 buffer | 寄存器溢出和占用率下降 |

Inductor 要找的是两者之间的折中：融合到足够减少内存流量，但不到损害寄存器分配和 occupancy 的程度。它用下面几处机制在融合收益和资源约束之间取得平衡：

- `score_fusion_key()`（`scheduler.py:6536`）：评分按类别排序（pointwise、reduction、template）。评分除了考虑内存流量的节省，也包含了对 kernel 复杂度的考虑，避免把过于复杂的操作融合在一起。
- `speedup_by_fusion()`（`scheduler.py:6374`）：通过 benchmark（可选）实际测量融合后 kernel 的运行速度。融合导致 kernel 变慢，原因可能是寄存器压力过大，这时放弃融合。
- 后端的约束：Triton 后端的 `can_fuse_vertical()` 和 `can_fuse_horizontal()` 里有对 kernel 复杂度的限制，避免生成过大的 kernel。
- Triton 代码生成里的 `num_stages` 和 `num_warps`：更大的 `num_stages` 意味着更多的软件流水线阶段，需要更多的寄存器来缓冲数据。

把前面几节的理论放在一起看，它们之间的关系是这样的。依赖分析决定哪些操作可以安全地重排和合并。在这个基础上有三种优化：指令调度确定执行顺序、减少延迟；循环融合消除中间存储、改善数据局部性；循环分块适配缓存的层次。三者都要受寄存器压力和资源约束的限制。对融合来说，这个约束表现为一条边界：融合过少，受内存带宽的瓶颈限制；融合过多，寄存器溢出。

## `dependencies.py` 中的三类依赖

`torch/_inductor/dependencies.py` 定义依赖的类型，实现依赖的提取和 `ReadWrites` 的合并。三类依赖的含义、出现的场合，以及 `compute_dependencies()` 怎样使用它们，在第 08 章讲过。这里给出源码里的定义和几个方法的位置。

| 依赖类型 | 位置 | 字段 | 对应的编译器概念 |
|---|---|---|---|
| `MemoryDep` | `dependencies.py:76-317` | `name`（buffer 名）、`index`（符号索引，如 `768*d0 + d1`）、`var_names`（循环变量，如 `(d0, d1)`）、`size`（各维度的大小）、`mode`（存储模式，如 `"atomic_add"`、`"tma"`） | 数组层面的"标量依赖"：通过索引表达式的符号匹配，判断两个访问是否指向同一位置 |
| `StarDep` | `dependencies.py:320-369` | `name`、`mode` | 保守的依赖假设：依赖整个 buffer，不区分索引，不与 `MemoryDep` 精确匹配 |
| `WeakDep` | `dependencies.py:380-422` | `name`（被读取的 buffer）、`mutating_buf`（执行修改的 buffer）、`is_fake`（是否仅用于排序） | 反依赖（WAR）在原地操作场景下的变体 |

```python
@dataclasses.dataclass(frozen=True)
class MemoryDep(Dep):
    name: str                    # buffer 名称
    index: sympy.Expr            # 符号索引（如 768*d0 + d1）
    var_names: tuple             # 循环变量（如 (d0, d1)）
    size: tuple                  # 各维度大小
    mode: str | None = None      # 存储模式

@dataclasses.dataclass(frozen=True)
class StarDep(Dep):
    name: str
    mode: str | None = None

@dataclasses.dataclass(frozen=True)
class WeakDep(Dep):
    name: str              # 被读取的 buffer
    mutating_buf: str      # 执行修改的 buffer
    is_fake: bool = False  # 是否仅用于排序
```

`MemoryDep` 有三个方法与融合直接相关。`normalize()`（L167）合并循环、简化索引表达式。`normalize_with_stride_order()`（L179）按 stride 重新排列循环，使循环顺序不同的两个依赖可以比较。`decide_loop_order_to_match()`（L104）判断两个依赖的循环顺序能否通过重排来匹配。

`StarDep` 出现在三种场合：无法确定具体索引的操作，如 `bucketize`；对 unbacked 符号变量的依赖；输出的原地修改。`WeakDep` 跟踪原地修改带来的排序：A 读某个 buffer，B 修改这个 buffer，B 必须在 A 之后。`is_fake=True` 时它是纯排序依赖，不延长 buffer 的生命周期，例如 clone 出来的 buffer。`is_fake=False` 时它是真实的依赖，会延长生命周期，例如共享存储的 view。

编译器理论与 Inductor 实现的对应关系汇总如下：

| 编译器理论 | Inductor 实现 | 相关的数据结构 |
|---|---|---|
| 流依赖（RAW） | 读的 `MemoryDep` 与写的 `MemoryDep` 匹配 | `index: sympy.Expr` |
| 保守的依赖假设 | `StarDep`，对整个 buffer 的依赖 | `name: str` |
| 反依赖（WAR） | `WeakDep`，原地修改的排序 | `mutating_buf: str` |
| 引用分析（reference analysis） | `extract_read_writes()` | `RecordLoadStore` |
| 独立性测试 | `can_fuse_vertical()` | `fusable_read_and_write()` |

## `memory.py` 的峰值内存优化

`reorder_for_peak_memory()`（`memory.py:913-999`）在融合之后运行，尝试三种拓扑排序，选峰值内存最小的一种：

```python
def reorder_for_peak_memory(nodes, name_to_buf, name_to_fused_node,
                            graph_inputs, graph_outputs,
                            methods=[topological_sort_lpmf,
                                     topological_sort_bfs,
                                     topological_sort_dfs]):
    # 尝试每种排序方法，选择峰值内存最小的
    best = nodes
    best_peak = float("inf")
    for method in methods:
        reordered = method(nodes, ...)
        peak = compute_peak_memory(reordered, ...)
        if peak < best_peak:
            best, best_peak = reordered, peak
    return best
```

| 方法 | 名称 | 策略 |
|---|---|---|
| `topological_sort_lpmf` | LPMF（Least Peak Memory First） | 贪心地选择使当前内存最小的节点 |
| `topological_sort_bfs` | BFS | 广度优先，缩短 buffer 的存活时间 |
| `topological_sort_dfs` | DFS | 深度优先，优先处理大 buffer 的消费者 |

计算峰值内存，先要知道每个 buffer 的生命周期。这是 `BufferInfo`（`memory.py:337-344`）记录的内容：

```python
@dataclasses.dataclass
class BufferInfo:
    buffer: SchedulerBuffer | FreeableInputBuffer
    size_alloc: int   # 分配时的字节数
    size_free: int    # 释放时的字节数
    start_step: int   # 分配步（哪个节点创建它）
    end_step: int     # 释放步（最后一个消费者之后）
```

`compute_memory_timeline()`（`memory.py:346-432`）计算它：

```
1. 对每个节点按执行顺序编号 → node_to_step 映射
2. 对每个 buffer：
   ├── start_step = 定义该 buffer 的节点的 step
   └── end_step = 该 buffer 的所有后继节点中最大的 step
3. 返回 [BufferInfo] 列表
```

LPMF 的贪心选择在 `topological_sort_lpmf()`（`memory.py:540-680`）里：

```python
def topological_sort_lpmf(nodes, name_to_freeable_input_buf, ...):
    # 贪心算法：每步选择使当前内存最小的节点
    while nodes_to_schedule:
        selected_node = min(
            nodes_to_schedule,
            key=lambda node: (
                # 优先级 1: 新增内存减去释放内存
                node.mpi_node.size - node_info[node]["memory_to_free"],
                # 优先级 2: 原始索引
                node.mpi_node.index,
            ),
        )
        result.append(selected_node)
        # 更新可调度节点集合
        ...
    return result
```

每一步在当前可以调度的节点里，选"新增内存减去这次释放的内存"最小的那个，也就是执行之后内存净增长最少的节点。净增长相同时，按节点在原始序列里的编号 `mpi_node.index` 取，保证结果确定。`memory.py` 里另一个相关的数据结构是 `MemoryPlanningInfoForBuffer`（`memory.py:40`），它是 buffer 的内存规划信息。

重排的效果可以用一个例子说明。按原始的拓扑序执行，峰值是 3MB；按 LPMF 的顺序执行，峰值降到 2MB：

```
原始排序（拓扑序）：             LPMF 排序：
Step 1: [A] alloc=1MB          Step 1: [A] alloc=1MB
Step 2: [B] alloc=1MB          Step 2: [C] alloc=1MB
Step 3: [C] alloc=1MB          Step 3: [B] alloc=1MB
Step 4: [D] reads A,C          Step 4: [D] reads A,C
Peak: 3MB                      Peak: 2MB
（B 的 buffer 直到很晚才释放）   （C 先执行，它的 buffer 可以被 B 复用）
```

`MemoryPlanner` 的五个阶段、峰值内存的扫描线计算和两种排序算法的细节在 [12-内存管理](12-内存管理.md)。

## 内存规划的三个层次

降低内存占用分三层做。前两层在调度阶段完成，第三层在 wrapper 代码生成阶段完成。

| 层次 | 所在阶段 | 实现 | 做的事 |
|---|---|---|---|
| 调度层 | 调度 | `reorder_for_peak_memory()` | 重排节点的执行顺序，降低峰值内存 |
| 复用层 | 调度 | `AllocateLine.should_reuse_buffer()` | 判断已释放的 buffer 能否复用 |
| 池化层 | wrapper 代码生成 | `AllocationPool` | 多个 buffer 共享一块 `torch.empty()` 分配 |

复用层的判断条件是：设备、dtype、存储大小和对齐都匹配，并且复用不增加峰值内存。池化层由 `MemoryPlanner` 完成，见 [12-内存管理](12-内存管理.md)；wrapper 怎样使用分配的结果见 [15-Wrapper代码生成](15-Wrapper代码生成.md)。

## 示例：三个逐元素操作在 `_init()` 中的执行过程

```python
import torch

@torch.compile
def f(x, y):
    a = x + y         # element-wise add
    b = a * 2         # element-wise mul
    c = torch.relu(b) # element-wise relu
    return c
```

下面按阶段模拟 `_init()` 处理这个图的过程。模拟假定三个逐元素操作各自作为一个 IR 节点进入调度器。在实际的编译里，lowering 阶段的 inlining 在阈值满足时会把逐元素操作的循环体复制进消费者的闭包（见本章开头 inlining 与 fusion 的分工），所以调度器实际拿到的节点数通常比这里少。例如 `relu(x + y)` 到达调度器时只有 1 个节点，见本章调试路线第一步的预期结果。

**Bootstrap。** 输入是三个 `ComputedBuffer`：`buf0`（add）、`buf1`（mul）、`buf2`（relu）。`create_scheduler_node` 为每个产生一个 `SchedulerNode`，记作 SN0、SN1、SN2。三者的 group 都是 `(cuda:0, ((s0,),))`，因为形状相同。`available_buffer_names` 是 `{"arg0_1", "arg1_1"}`，即图输入 x、y 的名称。

**索引构建。** `name_to_node = {"buf0": SN0, "buf1": SN1, "buf2": SN2}`，`name_to_buf = {"buf0": SB0, "buf1": SB1, "buf2": SB2}`。`name_to_fused_node` 是 `name_to_node` 的副本。`name_to_donated_buffer` 是空的，因为没有捐赠的输入。

**依赖分析。** `name_to_users` 建成这样：

```
"arg0_1": [NodeUser(SN0, can_inplace=False)]
"arg1_1": [NodeUser(SN0, can_inplace=False)]
"buf0":   [NodeUser(SN1, can_inplace=True)]     ← buf0 只被 SN1 读
"buf1":   [NodeUser(SN2, can_inplace=True)]     ← buf1 只被 SN2 读
"buf2":   [NodeUser(OutputNode, is_weak=False)] ← buf2 是输出
```

各节点的 `unmet_dependencies` 如下。SN0 是 `{MemoryDep("arg0_1"), MemoryDep("arg1_1")}`，修剪之后是空集，因为两个输入已经可用。SN1 是 `{MemoryDep("buf0")}`。SN2 是 `{MemoryDep("buf1")}`。

**排序与死代码消除。** 拓扑排序的结果是 `[SN0, SN1, SN2]`，原本就有序。没有死节点，三个节点的结果最终都被输出使用。祖先集合是 SN0 为空、SN1 为 `{SN0}`、SN2 为 `{SN0, SN1}`。输入距离是 SN0 为 (0, 0)、SN1 为 (1, 1)、SN2 为 (2, 2)。

**融合。** `fuse_nodes` 先判断 SN0 和 SN1：设备相同、迭代空间相同、没有依赖上的冲突，可以融合，得到 `FusedSchedulerNode([SN0, SN1])`。再判断这个融合节点和 SN2，也可以融合，得到 `FusedSchedulerNode([SN0, SN1, SN2])`。于是 `self.nodes` 只剩这一个节点，`name_to_fused_node` 的三个名称都指向它：

```
融合前：                                融合后：
[SchedulerNode SN0]                    [FusedSchedulerNode]
  reads: {arg0_1, arg1_1}                snodes: [SN0, SN1, SN2]
  writes: {buf0}                         reads: {arg0_1, arg1_1}   ← 只保留外部依赖
                                         writes: {buf2}
[SchedulerNode SN1]
  reads: {buf0}                →        消除的中间 buffer：
  writes: {buf1}                         buf0（SN0 的输出，SN1 的输入）
                                         buf1（SN1 的输出，SN2 的输入）
[SchedulerNode SN2]
  reads: {buf1}
  writes: {buf2}
```

融合带来的变化有四项：省掉 `buf0`、`buf1` 各一次 store 和一次 load，节省内存带宽；kernel launch 从 3 次减到 1 次；中间结果在寄存器或共享内存里传递，GPU 缓存的局部性更好；少分配 2 个 buffer。这和第 08 章里 `exp(A + B)` 的两个节点经 `ReadWrites.merge()` 之后 `reads` 只剩外部输入的情形是一样的。

**内存优化。** 单链的图没有可重排的余地。

**活跃变量分析。** `future_used_buffers` 的初始内容是 `{"buf2"}`，因为它是输出。逆序遍历融合节点的子节点。SN2 读 `buf1`，`buf1` 不在 `future_used_buffers` 里，它的最后使用就是 SN2，所以 `SN2.last_usage = {"buf1"}`。SN1 读 `buf0`，同理 `SN1.last_usage = {"buf0"}`。SN0 读的是输入 `arg0_1` 和 `arg1_1`，输入不参与释放。于是 `FusedSN.last_usage = {"buf0", "buf1"}`，这个融合 kernel 执行完之后，两个中间 buffer 都可以释放。

最终的 `self.nodes` 是 `[FusedSchedulerNode([add, mul, relu])]`，对应一个融合 kernel。度量表里记下 `num_nodes_before_fusion = 3`、`num_nodes_after_fusion = 1`。

## IR 图在调度过程中的形态变化

把上面各个阶段连起来看，IR 图从 lowering 的产物到最终的调度方案，形态变化如下。

```
阶段 0: Lowering 产物
│  形态：
│  ├── graph.operations: [ir.Operation, ...]
│  │   ├── 每个 Operation 包含 inner_fn（闭包）和 ranges（符号形状）
│  │   ├── 类型：ComputedBuffer(data=Pointwise/Reduction/...)
│  │   │         TemplateBuffer（mm/conv 模板）
│  │   │         ExternKernel（外部库调用）
│  │   └── 一部分已被 Inlining 消除（多个 pointwise 合并为一个闭包）
│  │
│  ├── graph.buffers: [ir.Buffer, ...]
│  │   ├── 每个 Buffer 有名称、布局（Layout）、dtype
│  │   └── 一部分中间 buffer 已被 Inlining 消除
│  │
│  └── 延迟求值已全部 resolve（所有 TensorBox/StorageBox 已 realize）
│
▼ Step 1: IR → SchedulerNode 映射
SchedulerNode 图
│  变化：
│  ├── [类型转换] ir.ComputedBuffer → SchedulerNode
│  │             ir.ExternKernel → ExternKernelSchedulerNode
│  │             ir.TemplateBuffer → SchedulerNode（带 template 标记）
│  ├── [新增] group 属性：(device, group_fn(sizes))，用于融合分组
│  ├── [新增] read_writes 属性：通过 extract_read_writes() 提取
│  ├── [新增] unmet_dependencies：初始等于 reads（所有读依赖）
│  └── [新增] _body: LoopBody，从 IR 节点提取的循环体
│
▼ Step 2-3: 依赖分析与拓扑排序
带依赖边的 SchedulerNode DAG
│  变化：
│  ├── [新增] 依赖边：每个 SchedulerNode 的 read_writes 被分析
│  │   ├── reads: OrderedSet[MemoryDep/StarDep/WeakDep]
│  │   └── writes: OrderedSet[MemoryDep]
│  ├── [结构] 节点按拓扑序排列（生产者先于消费者）
│  └── [新增] ancestors 和 input_distance（用于融合评分）
│
▼ Step 4: 死代码消除
精简的 SchedulerNode DAG
│  变化：
│  ├── [删除] 没有用户且不是输出的节点
│  └── [释放] 对应的 buffer
│
▼ Step 9: 贪心融合（最多 10 轮）
FusedSchedulerNode 图
│  变化：
│  ├── [合并] 多个 SchedulerNode → FusedSchedulerNode
│  │   ├── 纵向融合：producer-consumer（依赖边满足）
│  │   ├── 横向融合：consumer-consumer（共享输入，无依赖）
│  │   └── Template 融合：prologue/epilogue 融入 mm/conv
│  ├── [依赖更新] FusedSchedulerNode 的 unmet_dependencies =
│  │              union(子节点 deps) - 内部已满足的 deps
│  ├── [group 更新] 取子节点中最大的 group
│  └── [评分] 每个融合机会按 memory saving + distance 评分
│
▼ Step 12: 内存优化排序
最终调度方案
│  变化：
│  ├── [重排序] 节点的执行顺序被优化，以减少峰值内存
│  │   ├── 尝试 LPMF/BFS/DFS 三种排序
│  │   └── 选择峰值内存最小的方案
│  └── [Buffer 生命周期] 每个活的 buffer 的 start/end step 已确定
│
▼ 最终产品：优化后的 SchedulerNode 列表
   特性：
   ├── 融合分组：多个 IR 操作被组合成少量 FusedSchedulerNode
   ├── 依赖完整：所有节点的读写依赖已分析完毕
   ├── 执行顺序：拓扑排序 + 内存优化排序
   ├── 内存规划：buffer 的生命周期已计算，复用方案已确定
   └── 准备送入代码生成阶段
```

其中第一个转变，也就是 IR 节点变成调度节点，是后面所有步骤的基础。一个 IR 节点和它对应的调度节点是这样的：

```
原始（ir.Operation）：                    翻译后（SchedulerNode）：
ir.ComputedBuffer(                       SchedulerNode(
  name="buf5",                             node=ir.ComputedBuffer(...),
  layout=FlexibleLayout(...),              _sizes=[s0, s1],
  data=Pointwise(                          _body=LoopBody(inner_fn),
    inner_fn=<closure>,                    group=("cuda", (s0, s1)),
    ranges=[s0, s1]                        read_writes=ReadWrites(
  )                                          reads={MemoryDep("arg0", ...)},
)                                            writes={MemoryDep("buf5", ...)}
                                           ),
                                           unmet_dependencies={MemoryDep("arg0", ...)}
                                         )
```

调度节点比 IR 节点多出四样信息：

| 新增的信息 | 用途 |
|---|---|
| `group` | 融合分组：同设备、同 size 的节点可以考虑融合 |
| `read_writes` | 精确的内存访问模式，用于依赖匹配 |
| `unmet_dependencies` | 等待上游满足的依赖，融合时逐个消除 |
| `_body` | 循环体在调度器里的形式，后端可以对它做变换 |

## 调试路线

下面七步各用一个模型和几个断点，观察 `_init()` 的一个环节。断点写成 `文件:行号`，停在这些位置时可以查看表里列出的变量。日志类别的用法和按编译阶段整理的断点总表见 [18-动手调试-日志-断点与观察点](18-动手调试-日志-断点与观察点.md)。

### 第一步：从 lowering 到调度器的过渡

```python
import torch

@torch.compile(mode="default")
def test_simple(x, y):
    return torch.relu(x + y)

x = torch.randn(4, 4, device="cuda")
y = torch.randn(4, 4, device="cuda")
result = test_simple(x, y)
```

| 断点 | 观察什么 |
|---|---|
| `graph.py:2544`，`self.scheduler = Scheduler(self.operations)` | `self.operations` 里有多少个 `ir.Operation`，类型是什么。应该只有 `Pointwise` |
| `scheduler.py:3103`，`self.nodes = [self.create_scheduler_node(n) for n in nodes]` | 每个 `n` 被转换成哪种 `SchedulerNode`。预期只有 1 个 `SchedulerNode`，因为 inlining 已经把 add 和 relu 合并成一个 |

这一步要回答两个问题：inlining 之后还剩几个 operation；每个 `SchedulerNode` 的 `read_writes` 里有哪些 buffer。

### 第二步：依赖分析时 V.ops 的拦截

| 断点 | 观察什么 |
|---|---|
| `dependencies.py:682`，`with V.set_ops_handler(rw):` | `rw` 是 `RecordLoadStore` 的实例；`fn` 是 `inner_fn` 闭包 |
| `dependencies.py:581`，`def load(self, name, index):` | `name` 是哪个 buffer；`index` 是什么 SymPy 表达式；`self._reads` 增加了什么 `MemoryDep` |
| `dependencies.py:588`，`def store(self, name, index, value, mode):` | 写入了哪个 buffer；`self._writes` 增加了什么 |

停在这些断点上可以看到，`ops.load` 调用被替换成了 `MemoryDep` 的记录，索引表达式里是 SymPy 的符号变量，如 `d0*4 + d1`。`reads` 和 `writes` 分别记录读和写。

### 第三步：can_fuse 的多阶段检查

```python
@torch.compile(mode="default")
def test_fusion(x, y):
    a = x + y              # Pointwise
    b = torch.relu(a)      # Pointwise（通常被 Inlining）
    c = b * 2.0            # Pointwise
    d = c.sum()            # Reduction
    return d
```

断点设在 `scheduler.py:5785`，即 `can_fuse()`。观察 `node1`、`node2` 分别是什么类型，走了前面讲的哪些 Stage，返回 `True` 还是 `False`。是纵向融合时，再跟进 `can_fuse_vertical()`（L6031）。这一步要回答三个问题：哪些节点对被考虑融合；`can_fuse_vertical()` 里依赖匹配的具体过程是怎样的；评分怎样计算。

### 第四步：融合的执行

| 断点 | 观察什么 |
|---|---|
| `scheduler.py:4721`，`fuse_two_nodes()` | `node1`、`node2` 是什么；`backend.fuse()` 返回什么；`node3`（`FusedSchedulerNode`）包含哪些子节点 |
| `scheduler.py:1948`，`FusedSchedulerNode.fuse()` | `snodes` 列表的内容；`unmet_dependencies` 的合并逻辑 |

这一步要回答三个问题：融合后的 `FusedSchedulerNode` 怎样维护子节点的关系；依赖怎样合并，也就是并集减去组内满足的依赖；`name_to_fused_node` 怎样更新。

### 第五步：三类依赖的使用场景

```python
@torch.compile(mode="default")
def test_deps(x):
    a = x * 2          # 产生 MemoryDep
    b = a.sum()        # 产生 MemoryDep (read) + MemoryDep (write)
    return b
```

| 断点 | 观察什么 |
|---|---|
| `dependencies.py:581` | `MemoryDep` 的创建（load） |
| `dependencies.py:588` | `MemoryDep` 的创建（store） |
| `dependencies.py:610` | `StarDep` 的创建（`bucketize` 等） |
| `memory.py:247` | `WeakDep` 的检查（`is_fake` 分支） |

观察 `MemoryDep` 的 index 表达式怎样反映访问模式，`StarDep` 什么时候出现，`WeakDep` 在原地修改的场景里起什么作用。

### 第六步：内存规划

```python
import torch._inductor.config as config

# 启用内存优化排序
with config.patch(reorder_for_peak_memory=True):
    @torch.compile
    def test_memory(x):
        a = x * 2
        b = a + 1
        c = b.sum()
        d = a * 3    # a 被再次使用，生命周期长
        return c, d

    x = torch.randn(32, 32)
    test_memory(x)
```

| 断点 | 观察什么 |
|---|---|
| `memory.py:913`，`reorder_for_peak_memory()` | 三种排序方法分别产生什么结果；最终选了哪一种 |
| `memory.py:540`，`topological_sort_lpmf()` | 每一步选了哪个节点；当前内存的使用量怎样变化 |

这个模型里 `a` 被用了两次，生命周期长。要看的是 `a` 的生命周期有多长，也就是 `start_step` 到 `end_step` 的范围；LPMF 怎样通过重排尽早释放 buffer；峰值内存减少了多少。

### 第七步：模板的 epilogue 融合

```python
@torch.compile(mode="default")
def test_epilogue(x, w):
    a = torch.mm(x, w)     # Template (mm kernel)
    b = torch.relu(a)      # Pointwise → epilogue fusion
    return b

x = torch.randn(32, 64, device="cuda")
w = torch.randn(64, 32, device="cuda")
result = test_epilogue(x, w)
```

| 断点 | 观察什么 |
|---|---|
| `scheduler.py:5848`，epilogue 融合检查 | `node1` 是不是 Template、`node2` 是不是 Pointwise；`config.epilogue_fusion` 是否启用；融合是否成功 |
| `scheduler.py:7587`，Template 的代码生成 | `prologue`、`template_node`、`epilogue` 分别是什么；`backend.codegen_template()` 怎样处理这三部分 |

这一步要回答三个问题：epilogue 融合的条件检查有哪些；Template 节点和 Pointwise 节点怎样交互；最终生成的 kernel 是否包含 relu 操作。

## 断点速查表

| 断点位置 | 阶段 | 观察重点 |
|---|---|---|
| `scheduler.py:3088`，`_init` 入口 | 0 | `nodes` 参数的内容和数量 |
| `scheduler.py:3103`，`create_scheduler_node` 循环 | 0a | 每个 IR 节点的类型，被包装成哪种 SchedulerNode |
| `scheduler.py:3119`，`name_to_node` 构建 | 1 | 索引是否完整 |
| `scheduler.py:3122`，`name_to_buf` 构建 | 1 | 是否有一个节点产出多个 buffer 的情况 |
| `scheduler.py:3149`，`decide_global_ordering_of_comms` | 2a | 通信节点的顺序变化（分布式场景） |
| `scheduler.py:3155`，`compute_dependencies` | 2b | `name_to_users` 的构建过程、mutation 的处理 |
| `scheduler.py:3476`，`compute_dependencies` 内部 | 2b | 别名合并、WAR 依赖的生成、unbacked symbol 的处理 |
| `scheduler.py:3728`，`Buffer.users` 赋值 | 2b | 依赖从临时的字典转移到 Buffer 对象 |
| `scheduler.py:3156`，`topological_sort_schedule` | 2c | 排序前后节点顺序的变化 |
| `scheduler.py:3157`，`dead_node_elimination` | 2d | 被移除的节点名和原因 |
| `scheduler.py:3159`，`compute_ancestors` | 2e | 传递闭包的计算结果 |
| `scheduler.py:3189`，`fuse_nodes` | 4b | 哪些节点被融合 |
| `scheduler.py:3202`，`merge_loops` | 4d | 循环合并前后的 LoopBody 结构 |
| `scheduler.py:3293`，`compute_last_usage` | 6 | 每个节点的 `last_usage` 集合 |

表中"阶段"一列的编号对应本章阶段划分表里的编号。`compute_dependencies()` 内部更细的断点在第 08 章。

### 三类问题的断点

调试依赖问题时，断点设在 `scheduler.py:3675`，即常规 reads 依赖注册的地方。观察的变量有四个：当前节点的名字 `node.get_name()`，被读取的 buffer 名 `read.name`，当前已知的所有 buffer `name_to_users.keys()`，以及不断增加的依赖集合 `node.unmet_dependencies`。

调试融合问题时，断点设在 `scheduler.py:4023`，即 `fuse_nodes` 的入口。观察节点的数量和类型；`self.node_to_stream`，从中看出哪些节点在不同的 stream 上，它们不能融合；以及融合前的归属关系 `name_to_fused_node`。

调试内存问题时，断点设在 `scheduler.py:6544`，即 `compute_last_usage` 的定义处。观察 `future_used_buffers`，从后往前追踪活跃集合；以及 `node.last_usage`，即每个节点负责释放的 buffer。

## 概念对照表

| 概念 | 代码中的体现 | 编译器术语 |
|---|---|---|
| 节点依赖图 | `node.unmet_dependencies`，`Buffer.users` | 数据依赖图（data dependence graph，DDG） |
| 拓扑排序 | `topological_sort_schedule()`，DFS 后序 | 拓扑排序 |
| 死代码消除 | `dead_node_elimination()`，逆序扫描没有使用者的节点 | 死代码消除 |
| 依赖的传递闭包 | `compute_ancestors()`，累加前驱的 ancestors | 传递闭包 |
| 算子融合 | `fuse_nodes()`，合并成 `FusedSchedulerNode` | kernel 融合（指令融合） |
| 循环合并 | `merge_loops()`，合并 `FusedSchedulerNode` 内的循环体 | 循环融合 |
| 活跃变量分析 | `compute_last_usage()`，逆序追踪 buffer 的使用 | 活跃变量分析 |
| 内存压力调度 | `reorder_for_peak_memory()`，按峰值内存重排 | 寄存器压力调度 |
| 别名分析 | `compute_dependencies()` 中的 `buf.get_aliases()` | 别名分析 |
| WAR 依赖 | `WeakDep(other_name)`，读后写的排序约束 | 反依赖 |
| WAW 依赖 | `StarDep(alt_name)`，写后写（mutation） | 输出依赖 |
| 原地操作 | `NodeUser.can_inplace`，`ir.DonatedBuffer` | 原地优化（in-place optimization） |
| 计算与通信重叠 | `reorder_compute_and_comm_for_overlap()` | 延迟隐藏（latency hiding） |
| CUDA graph 分区 | `maybe_reorder_for_minimizing_partition()` | 图划分（graph partitioning） |
| 原地修改的重命名 | `mutation_renames`，`mutation_real_name` | 针对原地修改的 SSA 重命名 |
| 到输入的距离 | `min_input_distance`、`max_input_distance`，依赖的跳数 | 依赖距离（dependence distance） |
| 去重列表 | `DedupList`，带去重的 append | 具有列表语义的有序集合 |
| 多流并行 | `node_to_stream`，`buff_to_stream` | 多流并发执行 |
| unbacked SymInt | `unbacked_symbol_to_origin_node`，动态形状的符号 | 符号执行，动态形状 |

## 源码位置索引

| 文件 | 行号 | 内容 |
|---|---|---|
| `scheduler.py` | L539 | `BaseSchedulerNode` 基类 |
| `scheduler.py` | L1550 | `SchedulerNode`，标准 kernel 节点 |
| `scheduler.py` | L1938 | `FusedSchedulerNode`，融合节点 |
| `scheduler.py` | L3084 | `Scheduler.__init__()` 入口 |
| `scheduler.py` | L3427 | `create_scheduler_node()`，IR 映射 |
| `scheduler.py` | L4023 | `fuse_nodes()`，融合主循环 |
| `scheduler.py` | L4721 | `fuse_two_nodes()`，执行融合 |
| `scheduler.py` | L4957 | `fuse_nodes_once()`，单轮融合 |
| `scheduler.py` | L5078 | `get_possible_fusions()`，发现融合机会 |
| `scheduler.py` | L5785 | `can_fuse()`，合法性检查 |
| `scheduler.py` | L6031 | `can_fuse_vertical()`，纵向融合检查 |
| `scheduler.py` | L6207 | `score_fusion_memory()`，内存评分 |
| `scheduler.py` | L6536 | `score_fusion_key()`，评分的 key 函数 |
| `scheduler.py` | L7325 | `Scheduler.codegen()`，代码生成入口 |
| `scheduler.py` | L7587 | 节点类型的分派（Template、Extern、Foreach、Fused） |
| `dependencies.py` | L76 | `MemoryDep`，精确的内存依赖 |
| `dependencies.py` | L320 | `StarDep`，整个 buffer 的依赖 |
| `dependencies.py` | L380 | `WeakDep`，排序依赖 |
| `dependencies.py` | L432 | `ReadWrites`，读写集合 |
| `dependencies.py` | L509 | `_RecordLoadStoreInner`，拦截 V.ops |
| `dependencies.py` | L615 | `RecordLoadStore`，依赖分析的 handler |
| `dependencies.py` | L659 | `extract_read_writes()`，依赖提取 |
| `memory.py` | L40 | `MemoryPlanningInfoForBuffer`，buffer 的内存信息 |
| `memory.py` | L337 | `BufferInfo`，buffer 的生命周期 |
| `memory.py` | L540 | `topological_sort_lpmf()`，最小峰值内存排序 |
| `memory.py` | L913 | `reorder_for_peak_memory()`，内存优化的入口 |
| `graph.py` | L2535 | `_update_scheduler()`，创建 Scheduler |
| `graph.py` | L2546 | `codegen()`，代码生成入口 |
| `codegen/common.py` | L304 | `DeviceCodegen`，后端的数据结构 |
| `codegen/common.py` | L400 | `register_backend_for_device()`，后端注册 |
| `codegen/common.py` | L491 | `init_backend_registration()`，初始化所有后端 |

## 小结

这一章的主要结论有下面几条。

- `Scheduler._init()` 是一条按固定顺序执行的流水线：建立索引、通信排序、依赖分析、拓扑排序、死代码消除、祖先和距离的计算、foreach 分组、stream 分配、融合、融合后清理、combo kernel 和内存排序、活跃变量分析、收尾。每个阶段为后面的阶段准备数据，顺序不能颠倒。其中有三处顺序是硬性约束。通信排序必须在依赖分析之前，因为后面的 pass 都读 `.read_writes.reads` 和 `.unmet_dependencies`。stream 分配必须在融合之前，否则会跨 stream 融合。峰值内存排序和通信重叠的重排必须放在其他重排之后，否则效果会被覆盖。
- 融合是分轮进行的贪心算法。每一轮先收集全部合法的融合对，按评分排序，再逐个检查它是否仍然合法并执行。`can_fuse()` 分七个阶段，合法性的最后一道检查在 `can_fuse_vertical()` 里：读写依赖按 buffer 名配对之后，还要按索引表达式配对。
- 融合的产物 `FusedSchedulerNode` 合并了子节点的依赖。未满足的依赖取并集，再去掉组内已经满足的部分，中间的 buffer 因此不再需要物化。
- 依赖的提取依靠替换 `V.ops` 的 handler。`RecordLoadStore` 让同一份循环体在调度阶段产出 `ReadWrites`，在代码生成阶段产出代码。
- 内存占用分三层降低。调度层重排节点的顺序，复用层判断已释放的 buffer 能否复用，池化层让多个 buffer 共享一块分配。前两层在调度阶段完成，第三层在 wrapper 代码生成阶段完成。

## 参考资料

- PyTorch 2 论文（ASPLOS 2024）：*PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*，Section 4.4（Scheduling）、Section 6.4（Sources of Speedups）、Table 4（Ablation Study）。[ACM DL](https://dl.acm.org/doi/10.1145/3620665.3640366)，[PDF](https://docs.pytorch.org/assets/pytorch2-2.pdf)。
- TorchInductor 设计帖：[dev-discuss #747](https://dev-discuss.pytorch.org/t/torchinductor-a-pytorch-native-compiler-with-define-by-run-ir-and-symbolic-shapes/747)。
- Inductor 文件结构讨论：[dev-discuss #1860](https://dev-discuss.pytorch.org/t/inductor-file-structure-explanation/1860)。
- PyTorch 源码：`torch/_inductor/` 目录，`main` 分支（2026-04）。
- *Engineering a Compiler*（Keith D. Cooper & Linda Torczon，第 3 版），第 9 章"Loop Optimizations"、第 11 章"Instruction Scheduling"、第 12 章"Register Allocation"。它各章与 Inductor 模块和本讲义章节的对应关系见 [21-附录B-EngineeringACompiler对照与阅读笔记](21-附录B-EngineeringACompiler对照与阅读笔记.md)。
