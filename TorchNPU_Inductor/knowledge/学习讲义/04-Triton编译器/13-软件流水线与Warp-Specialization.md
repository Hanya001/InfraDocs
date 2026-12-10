# 13 软件流水线与 Warp Specialization

指令选择（见 [12-指令选择](12-指令选择.md)）把 TTGIR 的各个操作逐一映射成 LLVM IR 指令，但只做逐条翻译，还不足以产生高性能的 GPU 代码。全局内存（HBM）的访问延迟高达数百个时钟周期，如果编译器按部就班地把每条指令逐个发射出去，计算单元在等待数据从 HBM 传输到寄存器的大部分时间里都处于空闲状态。本章讨论 Triton 在指令调度这一层用来隐藏内存延迟的两种技术。第一种是软件流水线（software pipelining）：它让一个循环体的多次迭代重叠执行，"加载第 i+1 次迭代的数据"与"计算第 i 次迭代"同时进行，全局内存的延迟因此被隐藏在计算之下。第二种是 warp specialization（warp 专门化）：它把同一个 CTA（cooperative thread array，即 CUDA 的 thread block）内的 warp 划分成不同的角色组，一部分 warp 专门搬运数据，另一部分专门做计算，由此得到更细粒度的并行。

这两种技术都来自编译器理论中的指令调度（instruction scheduling，*Engineering a Compiler* 第 11 章），Triton 把它们放到了 GPU 的上下文里。它们作用在 TTGIR 层：软件流水线的输入是一个含有 `tt.load` 的 `scf.for` 循环，输出是带 prologue、kernel loop、epilogue 三段结构的循环，其中的全局内存读取已经换成异步拷贝操作。流水线的 pass 在 `triton/lib/Dialect/TritonGPU/Transforms/Pipeliner/` 目录下实现，warp specialization 的实现在 `triton/lib/Dialect/TritonGPU/Transforms/WarpSpecialization/` 目录下，warp group 的分配在 `triton/lib/Conversion/TritonGPUToLLVM/AllocateWarpGroups.cpp`。

## 指令调度理论：列表调度、软件流水线与模调度

### GPU 为什么需要指令调度

现代处理器不管是 CPU 还是 GPU，都有指令级并行（instruction-level parallelism, ILP）的能力，多个功能单元可以同时执行不同的指令。但是按程序顺序排列的指令序列通常无法充分利用这些功能单元。指令调度的目标是在保持程序语义正确的前提下重新排列指令的执行顺序，让功能单元的利用率尽可能高。

GPU 比 CPU 更需要指令调度，原因有两个。第一，内存延迟极高：HBM 的访存延迟可达 400 到 800 个时钟周期，而一条计算指令只需要几个周期。第二，GPU 可以通过 warp 之间的切换来隐藏延迟，但在一个 warp 内部，仍然要尽量把执行流水线填满。GPU 内存层次（HBM、L2、shared memory、register）的整体结构在 [07-TTGIR设计](07-TTGIR设计.md) 中介绍，本章只用到 HBM 延迟这一个事实。

### 列表调度

列表调度（list scheduling）是编译器里最经典也最基本的指令调度算法，分三步。第一步构建依赖图（dependence graph），节点是指令，边是依赖关系，包括数据依赖和控制依赖。第二步维护就绪队列（ready list），队列里是操作数已经就绪、可以发射的指令。第三步按优先级贪心调度，每次从就绪队列里选出优先级最高的指令，分配到一个周期。

优先级函数通常考虑两个因素。一是关键路径长度（critical path length），即从该指令到结束的最长依赖链，关键路径越长的指令越应该优先发射。二是资源需求，需要同一个功能单元的指令应该错开周期。

循环的调度效果用启动间隔（initiation interval, II）衡量。对循环体来说，II 是一个新迭代可以开始之前要等的最小周期数，II 越小，吞吐率越高。

### 软件流水线的三段式结构

软件流水线是对循环体做调度的核心技术。它把一个循环体拆分成若干个阶段（stage），然后让不同迭代的阶段重叠执行。顺序执行时，下一个迭代要等上一个迭代的所有阶段做完才能开始，负责后面阶段的单元在大部分时间里空闲；流水线执行时，上一个迭代进入后面的阶段，下一个迭代就可以开始前面的阶段，各阶段同时都有工作在做。

编译器据此生成三种代码。

- Prologue（序言）把流水线逐步填满。第一段执行 stage 0 的第一次迭代，第二段执行 stage 0 的第二次迭代和 stage 1 的第一次迭代，依此类推。
- Kernel（稳态核）是流水线全速运行的循环。每次迭代依次执行处在不同迭代、不同 stage 的操作，例如下面伪代码里的 S0(i+2)、S1(i+1)、S2(i)。
- Epilogue（尾声）把流水线逐步排空。它与 prologue 对称，执行的 stage 数逐步减少。

假设循环体划分为 S0、S1、S2 三个 stage，三段式结构是：

```text
// Prologue (填入流水线)
S0(0)
S0(1) S1(0)

// Kernel (稳态)
for i = 0 to N-3:
    S0(i+2) S1(i+1) S2(i)

// Epilogue (排空流水线)
S1(N-1) S2(N-2)
S2(N-1)
```

`PipelineExpander.h` 中 `pipelineForLoop()` 函数的注释（第 88-95 行）描述的就是这个标准的三段式结构：

```cpp
///   S0(0)                        // Prologue
///   S0(1) S1(0)                  // Prologue
///   scf.for %I = %C0 to %N - 2 {
///     S0(I+2) S1(I+1) S2(I)       // Pipelined kernel
///   }
///   S1(N) S2(N-1)                // Epilogue
///   S2(N)                        // Epilogue
```

### 模调度

模调度（modulo scheduling）是生成软件流水线最主流的算法。它的核心是找到一个模调度表（modulo schedule），满足下面四个条件。

- 每个操作被分配到一个 stage 和一个 cycle。stage 表示它在第几个迭代周期，cycle 表示它在该周期内的时钟偏移。
- 所有依赖得到满足：如果操作 b 依赖操作 a，并且两者相隔 d 次迭代，那么 b 所在的 stage 必须不小于 a 的 stage 加 d。
- 没有资源冲突：每个 cycle 内同类资源的使用次数不超过硬件限制。
- 启动间隔 II 最小化。

II 受两个下界制约。资源下界 RecMII 是 `ceil(max(某类型操作总数 / 该类型功能单元数))`。循环下界 RecII 是 `max(loop_carried_dependence_latency / distance)`，也就是循环携带依赖的延迟除以它的跨迭代距离，再取最大值。实际的 II 等于两者中较大的一个：

```text
II = max(RecMII, RecII)
```

### Triton 的粗粒度调度

Triton 的软件流水线实现（`CoarseSchedule` 加 `PipelineExpander`）没有使用完整的模调度算法，原因有三个。

1. GPU 的指令没有精确的时钟级延迟模型。Triton 先编译到 PTX，再由 ptxas 汇编成 SASS，中间经历两次指令调度，编译器前端拿不到精确的指令延迟。
2. 主要目标是隐藏全局内存延迟。Triton 的流水线重点是把 `async_copy_global_to_local` 的延迟与计算重叠，而不是对所有指令做逐周期的优化。
3. Triton 的流水线在 MLIR 的 `scf::ForOp` 上操作。与传统汇编或低级 IR 上的模调度相比，Triton 在更抽象的层次上调度，操作被分配的是逻辑 stage，而不是物理 cycle。

因此 Triton 采用粗粒度调度（coarse schedule）：为每个操作分配一个 stage，表示它在流水线中的迭代偏移量；再分配一个 cluster，表示它在同一个 stage 内的执行顺序。分配完成之后，由 `PipelineExpander` 做机械的代码展开。

这样做的优势是实现简单而且鲁棒。`CoarseSchedule` 的 stage 和 cluster 模型与 Triton 以 tile 为基本单位的编程模型正好对应：一个 stage 大致对应一次从 global 到 shared 的批量拷贝，或者一次从 shared 到寄存器的计算，粒度比指令大得多。代价是无法做逐指令的资源均衡。Triton 把逐指令的调度委托给 ptxas（PTX 汇编器），它了解 GPU 微架构的精确延迟和资源约束，能做出更好的指令级调度决策。两者的分工是：Triton 负责大尺度的内存级流水线（100 个周期以上），ptxas 负责小尺度的指令级调度（1 到 10 个周期）。

## 流水线化的四个步骤

Triton 编译器自动把 `ttg.async_copy_global_to_local` 加 `ttg.async_wait` 的异步拷贝模式展开成标准的三段式软件流水线，并通过多缓冲（multi-buffering）让数据加载与计算重叠。整个过程都在 TTGIR 层进行，由 `triton/lib/Dialect/TritonGPU/Transforms/Pipeliner/` 下的 pass 实现，依次是四个步骤：

```text
AssignLatencies → ScheduleLoops → PipelineExpander (expandLoops) → updateWaits
```

1. **AssignLatencies** 根据 `num_stages` 参数和 load 的间接访问层级，为每个 `tt.load` 或 `ttg.async_copy_global_to_local` 操作分配延迟（latency attribute），用来指导后面的 stage 分配。
2. **ScheduleLoops（`lowerLoops`）** 把 `tt.load` 转换成 `ttg.async_copy_global_to_local` 加 `ttg.async_commit_group`，构建 `CoarseSchedule`，算出每个操作所属的 stage 和 cluster，再把调度结果序列化到属性里。
3. **PipelineExpander（`expandLoops`）** 从属性里反序列化出 `CoarseSchedule`，据此把 `scf::ForOp` 展开成 prologue、kernel loop、epilogue 三段式结构，并更新 wait 的 `num` 参数。
4. **updateWaits** 更新 `ttg.async_wait` 操作的 `num` 参数，使它反映实际的流水线深度。

```mermaid
flowchart TD
    A["scf::ForOp（含 tt.load）"] --> B["AssignLatencies：为 load 操作分配延迟属性"]
    B --> C["ScheduleLoops（lowerLoops）：tt.load 转为 async_copy、commit、wait；分配 stage 和 cluster；序列化到属性"]
    C --> D["PipelineExpander（expandLoops）：反序列化 CoarseSchedule；生成 prologue、kernel、epilogue；更新 wait 的 num 参数"]
    D --> E["updateWaits：按实际流水线深度修正 wait 参数"]
    E --> F["流水线化后的 scf::ForOp"]
```

在源码层面，这四个步骤依赖下列组件：

| 组件 | 位置 | 内容 |
|---|---|---|
| `CoarseSchedule` | `Schedule.h` 第 43-244 行 | 核心调度数据结构，用 `llvm::MapVector<Operation *, std::pair<int, Cluster>>` 存储 op 到 (stage, cluster) 的映射 |
| `LoopPipelinerInternal` | `PipelineExpander.cpp` 第 51-117 行 | 流水线展开引擎，实现 prologue 生成、kernel loop 创建、epilogue 生成以及跨 stage 值的多缓冲管理 |
| 多缓冲管理 | `PipeliningUtility.h` | `createAlloc()`、`createBarrierAlloc()`、`createSingleBufferView()` 等工具函数 |
| 异步操作的等价变换 | `PipeliningUtility.cpp` | `canBeAsyncLoad()`、`canBeConvertedToAsyncLoad()` 等检查函数 |

`PipeliningUtility.h` 里的另外两个函数 `getDefinitionAndDistance()` 和 `getDefiningOpAndDistance()` 负责依赖解析，见后文"依赖分析与 stage 分配"一节。

## 三个异步拷贝操作

在 TTGIR 层，全局内存到共享内存的数据搬运由三个操作协作完成：

```text
ttg.async_copy_global_to_local  // 发起异步拷贝
ttg.async_commit_group          // 关闭当前 batch，生成 token
ttg.async_wait                  // 等待至多 num 个 group 在飞行中
```

它们的 IR 定义在 `triton/include/triton/Dialect/TritonGPU/IR/TritonGPUOps.td`（第 47-112 行），在 NVIDIA GPU 上各对应一条 PTX 指令：

| 操作 | 定义位置 | 语义 | PTX 指令 |
|---|---|---|---|
| `TTG_AsyncCopyGlobalToLocalOp`（`async_copy_global_to_local`） | 第 90 行 | 把数据从 global memory 拷贝到 memory descriptor 指向的 local（shared）memory；支持 mask 和 other（mask 填补值） | `cp.async`（SM80+） |
| `TTG_AsyncCommitGroupOp`（`async_commit_group`） | 第 71 行 | 把当前批次所有 pending 的 async copy 关闭成一个 group，生成一个 async token | `cp.async.commit_group` |
| `TTG_AsyncWaitOp`（`async_wait`） | 第 47 行 | 等待，直到飞行中的 async copy group 至多还有 `num` 个；`num = 0` 表示等待所有 group 完成 | `cp.async.wait_group` |

这三条指令的精确语义见 NVIDIA PTX ISA 文档。异步拷贝、预取以及 barrier 和 membar 插入的一般讨论在 [11-内存优化](11-内存优化.md)，本章只关心它们在流水线里的用法。

## 依赖分析与 stage 分配

在流水线的上下文里，依赖分析关注的是循环内部的 use-def 链，把依赖分成两类。

- 循环无关依赖（loop-independent dependence）：操作 b 使用操作 a 产生的值，两者在同一个迭代里。这类依赖要求 a 先于 b 执行，由同一个 stage 内的 cluster 顺序保证。
- 循环携带依赖（loop-carried dependence）：操作 b 使用操作 a 在上一次迭代产生的值。这类依赖要求 a 在靠前的 stage、b 在靠后的 stage，两个 stage 之间必须有足够的偏移，由多缓冲保证。

这两类依赖的一般讨论见 [10-循环优化](10-循环优化.md)。`PipeliningUtility.h` 中的 `getDefinitionAndDistance()` 和 `getDefiningOpAndDistance()`（第 89-95 行）就是做这种依赖解析的：它们返回一个值的定义，如果这个值是循环携带依赖，同时返回到定义的距离。

```cpp
// Return the definition of the given value. If the value is a loop-carried
// dependency, return the definition and the distance to it.
std::pair<OpResult, int64_t> getDefinitionAndDistance(scf::ForOp forOp, Value value);
std::pair<Operation *, int64_t> getDefiningOpAndDistance(scf::ForOp forOp, Value value);
```

distance 等于 0 表示依赖在同一个迭代内，是循环无关依赖；distance 大于等于 1 表示依赖跨迭代，是循环携带依赖。

`ScheduleLoops.cpp` 中的 `scheduleDistanceOneDependencies()`（第 52-97 行）是 stage 分配的算法入口：

```text
算法：scheduleDistanceOneDependencies
输入：forOp, schedule
输出：更新后的 schedule

对于循环体中的每个已调度操作 op:
    stage, cluster = schedule[op]
    如果 stage == numStages - 1: 跳过（最后一阶段不能推迟）
    对于 op 的每个操作数:
        如果操作数是循环携带参数（BlockArgument with argNumber > 0）:
            找到 yieldOp 中该参数对应的定义操作 defOp
            如果 defOp 未被调度:
                如果 defOp 是 LoadOp:
                    // Load 距离为 1 的依赖：与当前 op 同 stage
                    schedule.insertIfAbsent(defOp, stage, cluster)
                否则:
                    // 其他依赖：推迟到下一 stage
                    schedule.insertIfAbsent(defOp, stage + 1, dist1Cluster)
```

这个算法对距离为 1 的依赖分两种情况处理。如果定义操作是 load，就把它和消费者放在同一个 stage，因为异步加载的延迟恰好需要一个迭代来隐藏。如果定义操作不是 load，就把它推迟到下一个 stage，这样自然形成了"加载、等待、使用"依次排开的流水线结构。

stage 和 cluster 分配好之后，还要把它们变成一个线性的执行顺序，这是 `CoarseSchedule::LinearizedIterator`（`Schedule.h` 第 185-240 行）的工作。它是一个循环的、感知 stage 的迭代器：

```text
迭代顺序：(stage, cluster, IR-order-within-cluster)
行为：从 initialOp 开始遍历，到达 clusters 末尾后 wrap around，
      当再次到达 initialOp 时，将 currStageLimit 递增 1，
      只有当 op 的 stage <= currStageLimit 时才 yield。
终止：再次到达 initialOp 且 currStageLimit >= numStages 时停止。
```

用它遍历得到的顺序是：先执行 stage 0 的所有 cluster 中的操作，再执行 stage 1 的，依此类推；在同一个 stage 内按 cluster 的拓扑顺序执行，在同一个 cluster 内按 IR 的原始顺序执行。

## `CoarseSchedule`

`CoarseSchedule` 是 Triton 软件流水线的核心调度数据结构，定义在 `Schedule.h` 第 43-244 行。

```mermaid
classDiagram
    class CoarseSchedule {
        -int numStages
        -ClusterList clusters
        -MapVector opToStageAndCluster
        +setNumStages(int)
        +getNumStages() int
        +insert(Operation*, int stage, Cluster)
        +insertIfAbsent(Operation*, int, Cluster) bool
        +insertMinimum(Operation*, int, Cluster) bool
        +insertDepsOfOp(Operation*, int, Cluster, bool, bool) bool
        +shrinkToFit()
        +getOpsInOrder(scf::ForOp) SmallVector
        +createFinalSchedule(scf::ForOp) vector
        +serialize(scf::ForOp)
        +deSerialize(scf::ForOp) LogicalResult
        +linearized(scf::ForOp, Operation*) LinearizedIterator
    }
    class ClusterList {
        -list~int~ orderClusters
        +newAtBack() iterator
        +newAtFront() iterator
        +newBefore(iterator) iterator
        +isBefore(iterator, iterator) bool
    }
    class LinearizedIterator {
        -scf::ForOp forOp
        -CoarseSchedule* schedule
        -ClusterList::const_iterator clusterIt
        -Block::iterator opIt
        -int currStageLimit
        -int maxStages
        -bool atEnd
        +operator++()
        +operator*() Operation*
        +isEnd() bool
    }
    CoarseSchedule *-- ClusterList
    CoarseSchedule *-- LinearizedIterator
```

它的几个成员和方法这样配合。

- **`opToStageAndCluster`** 是一个有序的 Map，把 MLIR 操作映射到 `(stage, cluster)` 对。这里用 `llvm::MapVector` 而不是 `DenseMap`，因为需要保留插入顺序。
- **`ClusterList`** 是一个链表，定义 cluster 的拓扑顺序。`newAtBack()`、`newAtFront()` 和 `newBefore()` 分别在末尾、开头和某个已有的 cluster 之前新建 cluster，`isBefore()` 判断两个 cluster 的先后。`newBefore()` 用来处理距离为 1 的依赖的推迟。
- **`insertMinimum()`** 在插入时做一次比较：如果 op 已经存在，而新给的 stage 更靠前，就更新为更靠前的 stage。一个 op 被多个消费者依赖时，必须满足其中最早的 stage 要求，这个方法保证这一点。
- **`shrinkToFit()`** 压缩 stage 编号，去掉没有操作的 stage，把最小的 stage 重新编号为 0。
- **`serialize()` 和 `deSerialize()`** 在 `ScheduleLoops` 和 `PipelineExpander` 之间传递调度结果：前者把它序列化到 `scf::ForOp` 的属性里，后者再从属性里读回来。

## `PipelineExpander` 与 `LoopPipelinerInternal`

`PipelineExpander.cpp` 中定义的 `LoopPipelinerInternal` 结构体（第 51-117 行）是流水线的展开引擎：

```cpp
struct LoopPipelinerInternal {
    struct LiverangeInfo {
        unsigned lastUseStage = 0;
        unsigned defStage = 0;
    };

    ForOp forOp;
    unsigned maxStage = 0;
    DenseMap<Operation *, unsigned> stages;
    std::vector<Operation *> opOrder;

    bool initializeLoopInfo(ForOp op, const PipeliningOption &options);
    LogicalResult emitPrologue(RewriterBase &rewriter);
    llvm::MapVector<Value, LiverangeInfo> analyzeCrossStageValues();
    scf::ForOp createKernelLoop(...);
    LogicalResult createKernel(...);
    LogicalResult emitEpilogue(...);
};
```

- `LiverangeInfo` 记录每个值的定义 stage（`defStage`）和最后使用 stage（`lastUseStage`）。一个值如果在 stage 0 定义、在 stage 2 使用，它需要的缓冲区大小至少为 2。
- `analyzeCrossStageValues()` 分析跨 stage 的值的活跃信息，返回值是一个从 `Value` 到 `LiverangeInfo` 的 `MapVector`。
- `createKernelLoop()` 创建新的 `scf::ForOp`，把循环上界调整为 `%N - (numStages - 1)`，并为跨 stage 的值创建循环携带参数。
- `emitPrologue()` 和 `emitEpilogue()` 生成序言和尾声代码。如果 `peelEpilogue=false`，尾声可以用谓词（predication）实现，而不是从循环里 peel 出来，是否这样做由 `PipelineOption::predicateFn` 决定。

多缓冲的管理由 `PipeliningUtility.h` 中的 `createAlloc()`、`createBarrierAlloc()`、`createSingleBufferView()` 等工具函数承担。异步操作的等价变换则靠 `PipeliningUtility.cpp` 中的 `canBeAsyncLoad()`、`canBeConvertedToAsyncLoad()` 等检查函数来判断。

## `num_stages` 与多缓冲：GEMM 的例子

先看没有流水线的 GEMM。下面是一个简化的 kernel，用来说明执行流程：

```python
@triton.jit
def gemm_no_pipeline(A, B, C, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # 累加器
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, K, BLOCK_K):
        # 加载 （Blocking call —— GPU 在此等待直到数据就绪）
        a = tl.load(A + ..., mask=...)
        b = tl.load(B + ..., mask=...)
        # 计算
        acc += tl.dot(a, b)

    tl.store(C + ..., acc, mask=...)
```

循环里的 `tl.load` 是阻塞调用（blocking call），GPU 在这里一直等到数据就绪才继续，时间线如下：

```text
[Load A0,B0  |......等待数百周期......| Dot A0,B0 | Load A1,B1 |......等待数百周期......| Dot A1,B1 | ...]
 计算单元                                                                 空闲！
```

`num_stages=2` 时得到的是 double buffering 的形式。下面的代码示意了经过编译器变换之后的执行方式：

```python
@triton.jit
def gemm_with_pipeline(A, B, C, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # ... 同上 ...

    # Prologue: 先加载第一次迭代
    a_prefetch = tl.load(A + ..., mask=...)
    b_prefetch = tl.load(B + ..., mask=...)

    for k in range(0, K, BLOCK_K):
        # 如果用 async_copy: 此处 commit + wait 上一个 batch, 发起新 batch
        a = a_prefetch
        b = b_prefetch
        # 在计算的同时，异步预取下一次的
        a_prefetch = tl.load(A + offsets_next, mask=...)
        b_prefetch = tl.load(B + offsets_next, mask=...)
        # 计算
        acc += tl.dot(a, b)

    tl.store(C + ..., acc, mask=...)
```

时间线变成：

```text
                       时间 -->
Stage 0 (Load):  [Load A0,B0]  [Load A1,B1]  [Load A2,B2] ...
Stage 1 (Dot):                [Dot A0,B0]  [Dot A1,B1]  [Dot A2,B2] ...

等于:  Load A(i+1) 和 Dot A(i) 同时进行！
```

第 i+1 次迭代的加载和第 i 次迭代的计算同时进行，全局内存的延迟完全被隐藏到计算之下。

用时空图（space-time diagram）可以比较不同 `num_stages` 下的流水线行为。图中 LD 表示 Load，CP 表示 Compute，`--` 表示等待。

```text
num_stages=1 (无流水线):
 Iteration: 0           1           2
 Stage 0:  [LD0][CP0]--[LD1][CP1]--[LD2][CP2]
                (LD=Load, CP=Compute, --=等待)

num_stages=2 (Double Buffering):
 Iteration: 0           1           2           3
 Stage 0:  [LD0]------[LD1]------[LD2]------[LD3]
 Stage 1:           [CP0]------[CP1]------[CP2]

num_stages=3 (Triple Buffering):
 Iteration: 0           1           2           3           4
 Stage 0:  [LD0]---[LD1]---[LD2]---[LD3]---[LD4]
 Stage 1:      [CP0]-------[CP1]-------[CP2]
 (LD 延迟在两个 stage 之间)
```

这三张图对应三种配置。

- `num_stages=1` 时没有流水线，加载和计算在同一个 stage 里依次进行，每次加载之后都有一段等待。
- `num_stages=2` 时需要两份 buffer，所以叫 double buffering。Load 使用 buffer 0，Compute 使用 buffer 1，下一次迭代两者交换。
- `num_stages=3` 时需要三份 buffer，即 triple buffering。多出来的一个 stage 提供了更多缓冲，在 Load 延迟极高时能保证 Compute 不会停顿（stall）。

增加 stage 的数量能提高隐藏延迟的能力，但 `num_stages` 增加会消耗更多的 shared memory 和寄存器，可能降低 occupancy。

## 流水线为什么由编译器生成

在 CUDA C++ 里，要做上面这样的 double buffering，程序员需要手写 shared memory buffer，手动管理 `__syncthreads()` 的同步点，还要自己设计 ping-pong 切换的逻辑。Triton 的做法是由编译器承担性能优化的工作，程序员只表达意图：不写 double buffering、barrier 和同步的代码，只声明"用 n 个 stage 来流水线化这个循环"，也就是 `num_stages = n`。

- 程序员只需给出 `num_stages`。它是 `@triton.autotune` 或 `@triton.jit` 的一个参数，程序员不需要自己写 double 或 triple buffering 的代码。
- 编译器通过依赖分析自动推导 stage 的划分：哪些 load 需要提升为异步 copy，哪些操作和 load 处在同一个 stage，stage 之间需要多少份 buffer。
- 编译器自动插入同步：`ttg.async_commit_group`、`ttg.async_wait`，以及 warp specialization 场景下的 barrier，都由编译器生成。

具体地说，编译器自动完成的是五件事：load 到 async_copy 的转换、stage 划分、prologue 和 epilogue 的生成、多缓冲分配、barrier 插入。程序员不需要深入理解 `cp.async` 的 PTX 指令规范，也能写出性能与手写 CUDA 相当的 GEMM kernel。

### 与 Halide 的对比

Halide 的 schedule 概念也允许把计算调度到不同的循环层级和存储层级，但 Halide 的调度由程序员通过 C++ API 显式指定，调用 `.split()`、`.reorder()`、`.compute_root()`、`.store_at()` 等函数。Triton 选择了由编译器自动调度，对程序员的性能工程要求因此降低。Halide 在 ML 编译器生态中的定位见 [04-编译器导论与Triton全景](04-编译器导论与Triton全景.md)。

### 在 `scf::ForOp` 上操作

Triton 的流水线在 `scf::ForOp`（MLIR 结构化控制流方言里的循环操作）上操作，而不是在 LLVM IR 或 PTX 上。这依靠 MLIR 的渐进 lowering 架构：循环、异步拷贝这类操作在高级 IR 层处理，比在低级 IR（例如 PTX 的 `cp.async` 指令）上处理方便得多。MLIR 的基本概念见 [06-MLIR基础设施与TTIR](06-MLIR基础设施与TTIR.md)。

## 流水线与 tile 编程模型的配合

Triton 以 tile 而不是线程为编程单元，这个模型与软件流水线相适应，表现在三个方面。

- tile 是现成的流水线单位。一次 `tl.load` 加载一个 tile（例如 128x128），对应的 `async_copy` 也是一次 bulk copy，一个 tile 的加载和处理因此成为流水线的自然单位。
- blocked layout 简化了 buffer 管理。在 blocked layout 中，每个线程持有 tile 的一个连续子块，多缓冲的切换只需要在 shared memory 中分配多份 buffer 并轮流使用。
- 与 autotuning 结合。`num_stages` 是 autotuning 的一个超参数，由 autotuner 自动搜索最优值，程序员标注 `@triton.autotune(configs=[...])` 即可，见 [17-Autotuning](17-Autotuning.md)。

## 不同硬件上的可移植性

Triton 的软件流水线在不同 GPU 架构之间是可移植的。

| 硬件 | 映射 |
|---|---|
| NVIDIA SM80 及以上 | `async_copy_global_to_local` 映射到 `cp.async`，可以用 `async_wait` 的 `num` 参数控制飞行中的 group 数量 |
| AMD GPU（ROCm） | `cp.async` 是 NVIDIA 的专有指令，但 Triton 的流水线在 MLIR 抽象层操作，AMD 后端可以把 `async_copy` 映射到合适的异步拷贝机制。这一映射的具体细节尚未经过验证 |
| Ascend NPU | triton-ascend 项目同样利用了 Triton 的 TTGIR 流水线基础设施，把它映射到 Ascend 的异步数据搬运指令 |

multibuffer 的 shared memory 编码（`gpu::SharedEncodingTrait`）在不同架构下可以有不同的物理实现，而编译器层面的流水线逻辑是统一的。多后端的整体情况见 [02-导论-编译器架构与多后端适配](02-导论-编译器架构与多后端适配.md)，layout 系统见 [07-TTGIR设计](07-TTGIR设计.md)。

## warp specialization：把 warp 划分为生产者和消费者

warp specialization 的核心抽象是 partition：把循环体中的操作划分到不同的 warp group，一部分 warp 专门做数据搬运（生产者），另一部分专门做计算（消费者）。在 CUDA 中实现 warp specialization 需要四件事：手动计算 warp ID 并分配角色；手动插入 `__syncwarp()` 和内存 fence；手写 shared memory 的生产者与消费者之间的 buffer；手动管理不同 warp group 的寄存器压力。Triton 把这些工作自动化，分成四部分：

- **Partition scheduling**：编译器通过数据流图分析，自动决定哪些操作归入哪个 partition。
- **依赖重写**：`rewritePartitionDependencies()`（`WarpSpecialization.h` 第 15 行）把 partition 之间的 SSA 依赖自动转换成经由 shared memory 传递，并加上多缓冲。
- **循环划分**：`partitionLoop()`（`WarpSpecialization.h` 第 20 行）把原来的单一循环复制成每个 partition 各自独立的循环，也就是 `ttg.warp_specialize` 的 partition regions。
- **warp group 分配**：`AllocateWarpGroups` pass 自动算出每个 partition 需要的 warp 数、起始 warp ID 和寄存器分配，其中的 `setmaxnreg` 用来向 ptxas 传递每个 partition 的寄存器上限。

下面依次说明涉及的数据结构：`Partition.h` 中的 `Partition` 和 `PartitionSet`，IR 层的 `WarpSpecializeOp`，`PartitionSchedulingUtility.h` 中的数据流图，最后是 `AllocateWarpGroups.cpp`。

## `Partition` 与 `PartitionSet`

`Partition` 表示一个 partition，定义在 `Partition.h` 第 27-72 行：

```cpp
class Partition {
    int idx;                     // partition 编号
    int stage;                   // partition 的阶段（决定 buffer 深度）
    SmallVector<Operation *> ops; // 分配给该 partition 的操作
};
```

`PartitionSet`（第 77-100 行）管理一个循环的所有 partition：

```mermaid
classDiagram
    class Partition {
        -int idx
        -int stage
        -SmallVector ops
        +getIndex() int
        +getStage() int
        +addOp(Operation*)
        +hasOp(Operation*) bool
        +iterateInputs(scf::ForOp, callback)
        +iterateOutputs(scf::ForOp, callback)
        +iterateDefs(scf::ForOp, callback)
        +iterateUses(scf::ForOp, callback)
    }
    class PartitionSet {
        -int tag
        -vector~Partition~ partitions
        +addPartition(unsigned stage) Partition*
        +getPartition(unsigned idx) Partition*
        +fromLoop(scf::ForOp) FailureOr
        +getNumPartitions() unsigned
    }
    PartitionSet *-- Partition
```

`Partition` 的 `stage` 决定这个 partition 的 buffer 深度。`iterateInputs()` 和 `iterateOutputs()` 是分析 partition 之间依赖的关键接口：它们遍历一个 partition 的输入值和输出值，区分哪些值来自其他 partition，哪些值来自同一个 partition 的上一次迭代。

## `WarpSpecializeOp` 的 IR 定义

`TritonGPUOps.td` 第 600-729 行定义了 warp specialization 的操作链，其中 `WarpSpecializeOp` 本身的定义在第 600-673 行。它的形式如下：

```mlir
%0 = ttg.warp_specialize(%a, %b)
default {
    %out = some_operation(%a)       // 默认 warp group 的代码
    ttg.warp_yield %out : i32
}
partition0(%arg0: i32, %arg1: i32) num_warps(8) {
    some_async_dispatch(%arg0, %arg1)   // partition 0 (例如：数据加载)
    ttg.warp_return
}
partition1(%arg0: i32, %arg1: i32) num_warps(1) {
    some_async_dispatch(%arg0, %arg1)   // partition 1 (例如：MMA 计算)
    ttg.warp_return
} : (i32, i32) -> i32
```

`WarpSpecializeOp` 的属性有四个：

| 属性 | 类型 | 含义 |
|---|---|---|
| `partitionNumWarps` | `DenseI32ArrayAttr` | 每个 partition 的 warp 数量，必须是 2 的幂 |
| `warpGroupStartIds` | `DenseI32ArrayAttr`（可选） | 每个 partition 的起始 warp ID，由 `AllocateWarpGroups` pass 设置 |
| `requestedRegisters` | `DenseI32ArrayAttr`（可选） | 每个 partition 请求的最大寄存器数 |
| `actualRegisters` | `DenseI32ArrayAttr`（可选） | 实际分配的寄存器数，由寄存器分配 pass 计算 |

语义上，`default` region 中的代码由当前执行的 warp group 执行，可以隐式捕获外部的值。partition regions 则是与上层隔离（IsolatedFromAbove）的：每个 partition 代表一个不同的 layout 域，因为 warp 数量不同，数据的布局也就不同。

## Partition 调度的数据流图

`PartitionSchedulingUtility.h`（第 9-458 行）定义了 partition scheduling 使用的底层数据流图：

```mermaid
classDiagram
    class Graph {
        -Node* root
        -SetVector~Partition~ partitions
        +addPartition() Partition*
        +erasePartition(Partition*)
        +walk(callback)
    }
    class Node {
        -Operation* op
        -Value value
        -size_t cost
        -SmallVector~Node~ nodes
        -SmallVector~InputPort~ inputs
        -SmallVector~List~OutputPort~~ outputs
        -SetVector~Partition~ partitions
        +addNode(Operation*, inputs, outputs) Node*
        +addEdge(OutputPort, InputPort)
        +isOp() bool
        +isValue() bool
        +setPartition(Partition*)
        +getPartition() Partition*
    }
    class Partition {
        -Graph* graph
        -Flags flags
        -size_t cost
        -SetVector~Node~ nodes
        +getStage() size_t
    }
    class Edge {
        -OutputPort from
        -InputPort to
        +crossesPartitions() bool
        +isDataValue() bool
    }
    Graph *-- Node
    Graph *-- Partition
    Node *-- Partition
    Node *-- Edge
```

这个图里的 `Partition` 类与前面 `Partition.h` 中的 `Partition` 类定义在不同的文件里，字段也不同：这里的 `Partition` 记录它所属的 `Graph`、操作类型的 `Flags`、代价 `cost` 和它包含的节点。

`PartitionScheduling.cpp` 第 14-38 行的注释描述了这个图的构建和使用过程，共六步。

1. **操作分类**：把操作分成 data ops 和 non-data ops。data ops 处理数据 tile，例如 load、store、MMA；non-data ops 是索引计算、控制流这类操作。
2. **图构建**：为每个操作、每个 split value、每个 block argument 创建一个 Node，为每个 MLIR value 创建一条 Edge。
3. **初始分区**：每个 data op 初始时各自占一个独立的 partition。
4. **启发式合并**：对每条跨越 partition 的边应用启发式规则，把两端的 partition 合并，直到不再变化；然后第二组启发式规则在 partition 对上运行，同样合并到不再变化。
5. **传播**：把 data ops 的 partition 分配传播给 non-data ops。
6. **序列化**：把 partition 分配结果写入 MLIR 属性。

Edge 的 `crossesPartitions()` 判断一条边是否跨越 partition，`isDataValue()` 判断它是否是数据值的边。Node 可以代表一个操作（`isOp()`）或者一个值（`isValue()`），并且带有代价 `cost`。

Partition 的 `Flags` 枚举（第 18-27 行）标记 partition 中操作的类型：

```cpp
enum Flags : uint8_t {
    NONE = 0, MANUAL = 1<<0, LOAD = 1<<1, STORE = 1<<2,
    MMA = 1<<3, TMEM = 1<<4, SFU = 1<<5, VIEW = 1<<6,
};
```

`Partition::getStage()` 在设置了 MMA 标志时返回 1，其他 partition 返回 0。MMA 的 partition 因此在 stage 1，其余 partition 在 stage 0，MMA 计算与数据加载之间的流水线偏移就直接形成了。

## `AllocateWarpGroups`：warp ID 与寄存器的分配

`AllocateWarpGroups.cpp`（`triton/lib/Conversion/TritonGPUToLLVM/AllocateWarpGroups.cpp`）是 warp specialization 的最后一步，负责三件事。指令选择一章（见 [12-指令选择](12-指令选择.md)）在讲 `TritonGPUToLLVM` 转换的几个阶段时，把其中"warp specialization 后处理"这一步称为 `WarpSpecializeUtility`，由它在 LLVM 层处理 warp group 的分配。

**第一步是补齐到完整的 warp group**（第 18-62 行）。先算出当前 `WarpSpecializeOp` 已经使用的 warp 总数，再向上取整到 warp group 的整数倍，也就是 4 的倍数，因为在 NVIDIA 上一个 warp group 等于 4 个 warp。不足的部分用填充的 partition 补全，填充 partition 里只有一个空的 `warp_return` 操作。

**第二步是分配起始 warp ID**（第 87-105 行）。额外的 partition 从 `baseNumWarps`（原始 kernel 的 warp 数）开始分配 warp ID，按 partition 的大小降序进行，大的 partition 得到较低的 warp ID。结果写进 `WarpSpecializeOp` 的 `warpGroupStartIds` 属性。

**第三步是寄存器分配**（第 135-214 行）。先把 partition 按 warp group 对齐（每 4 个 warp 一组），再计算每个 warp group 请求的最大寄存器数，然后计算寄存器的盈余：

```text
registerBudget = maxnreg * baseNumWarps * threadsPerWarp + sum((maxnreg - wg.maxRequestedRegs) * wg.numWarps * threadsPerWarp)
```

盈余分配给默认的 warp group。最后生成 `setmaxnreg` 属性，告诉 PTX 汇编器每个 partition 的最大寄存器数。

## MMAv5 的流水线需求

MMAv5 是 NVIDIA Blackwell 架构（SM100 以上）引入的新一代 Tensor Core 指令，使用 `tcgen05` 命名空间。`MMAv5PipelineUtility.h`（`triton/include/triton/Dialect/TritonGPU/Transforms/MMAv5PipelineUtility.h`，第 20-77 行）定义了它特有的流水线分析函数：

```cpp
// 检查 MMAv5 的累加器是否可以被 multibuffer
bool isAccMultibufferingPossible(MMAv5OpInterface mma, scf::ForOp forOp);

// 检查流水线化后是否需要 acc multi-buffering
bool requiresAccMultiBuffering(MMAv5OpInterface mma, scf::ForOp forOp);

// 检查 MMA 后是否还有 load from TMEM
bool hasLoadsAfterMMA(MMAv5OpInterface mma, scf::ForOp forOp);

// 检查累加器是否有 read-modify-write
bool hasAccReadModifyWrite(MMAv5OpInterface mma, scf::ForOp forOp);
```

与标准 MMA（SM80 到 SM90 上的 `mma.sync`）相比，MMAv5 引入了三处不同：

- TMEM（tensor memory）：Blackwell 引入的新的内存层次，位于 shared memory 和 register 之间。
- 异步 MMA 指令：`tcgen05` 的 MMA 指令本身是异步的，需要用 `wait` 来同步。
- 累加器复用：如果累加器在后续迭代中被复用（不是 read-modify-write），就不需要多缓冲；否则需要 multi-buffering 来避免 WAW（write-after-write）冲突。

因此 MMAv5 的流水线策略与不含 MMA 的循环不同，它需要：

1. 异步发射 MMA（`asyncLaunchDots`）。
2. 把 TMA 操作的 descriptor 也流水线化（`lowerTMADescriptors`）。
3. 视情况对累加器做 multi-buffering。

MMAv5 的具体硬件行为（TMEM 的详细规格、`tcgen05` 指令的延迟）没有公开资料，上面这些内容只是根据 Triton 源码中的接口做的功能描述。

## 小结

- 软件流水线通过 prologue、kernel、epilogue 三段式结构，把迭代之间没有依赖的阶段重叠执行，主要目的是隐藏全局内存延迟。
- Triton 用 `CoarseSchedule` 的 stage 和 cluster 做粗粒度调度，没有使用完整的模调度；逐指令的调度交给了 ptxas。
- `num_stages` 决定多缓冲的深度：1 是不流水线化，2 是 double buffering，3 是 triple buffering。stage 越多，隐藏延迟的能力越强，占用的 shared memory 和寄存器也越多。
- warp specialization 是由编译器管理的生产者与消费者模式：数据流图的分区算法自动把操作分到不同的 partition，partition 之间的数据传递和同步由编译器处理。
- MMAv5 的流水线为新一代 Tensor Core 引入了 TMEM、异步 MMA 指令和累加器的 multi-buffering。

调度安排得再好，所有操作最终都要在有限的硬件资源上执行。寄存器和共享内存怎样分配，见 [14-寄存器分配与内存管理](14-寄存器分配与内存管理.md)。

## 参考文献与源码位置

| 资料 | 内容 |
|---|---|
| *Engineering a Compiler* 第 11 章 | 指令调度的完整理论，包括模调度和列表调度的形式化描述 |
| *Programming Massively Parallel Processors*（Kirk & Hwu）第 5、6 章 | warp 调度、内存层次和内存合并访问 |
| NVIDIA PTX ISA 文档 | `cp.async`、`cp.async.commit_group`、`cp.async.wait_group` 指令的精确语义 |
| `triton/lib/Dialect/TritonGPU/Transforms/Pipeliner/` | 流水线化的全部实现 |
| `triton/lib/Dialect/TritonGPU/Transforms/WarpSpecialization/` | warp specialization 的全部实现 |
| `triton/lib/Conversion/TritonGPUToLLVM/AllocateWarpGroups.cpp` | warp group 分配 |
| MLIR 文档中 `scf.for` 结构化控制流和 DialectConversion 框架的部分 | 循环操作的语义和转换框架，概念见 [06-MLIR基础设施与TTIR](06-MLIR基础设施与TTIR.md) |
