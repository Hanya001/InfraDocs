# vLLM-Ascend 接入 torch_npu 的 triton_experimental 后端

本文面向 vLLM 0.33.0 和 PyTorch 2.13 的昇腾推理场景。设计目标是在保留 vLLM Ascend 默认编译方案的同时，增加一个可选的子图编译器，让 PyTorch Inductor 通过 torch_npu 的 `triton_experimental` 后端为 NPU 生成代码。

## 1　功能场景分析

### 1.1　vLLM 在昇腾上如何运行一个 PyTorch 模型

一个模型用 PyTorch 描述前向计算。把它部署为推理服务，还要解决请求如何组成批次、模型如何分布到多张卡、哪些计算可以提前编译、每步怎样调用设备等问题。理解本次接入，先要分清**推理引擎与平台插件**、**张量框架与设备扩展**这两组关系。

```mermaid
flowchart TB
    subgraph Engine["推理服务层"]
        V["vLLM<br/>请求调度、模型执行、编译组织"]
        VA["vLLM Ascend · vllm-ascend<br/>平台配置、NPU 算子、图运行器"]
        VA -.->|实现平台扩展接口| V
    end
    subgraph Framework["张量框架层"]
        P["PyTorch · torch<br/>张量、算子、自动追踪"]
        N["PyTorch NPU · torch_npu<br/>NPU 设备、算子与运行时接口"]
        N -.->|注册设备和算子| P
        I["TorchInductor · torch._inductor<br/>图优化、调度与代码生成框架"]
        T["torch_npu._inductor<br/>NPU 后端注册与设备实现"]
        P -->|选择 Inductor 时| I
        N --- T
        T -.->|提供 NPU 调度与代码生成| I
    end
    V -->|用 PyTorch 表达模型| P
    VA -->|调用 NPU 能力| N
    VA -->|选择 Inductor 时接入平台优化| I
    N --> H["昇腾运行时与 NPU"]
```

图中的虚线表示扩展或注册关系。vLLM 和 PyTorch 分别定义推理平台接口与张量设备接口，vLLM Ascend 和 torch_npu 分别实现对应的昇腾能力。这个分层也适用于没有开启 Inductor 的服务。例如模型调用矩阵乘法时，PyTorch 可以根据张量所在的 NPU 设备分派到相应实现，vLLM 仍负责决定本次调用处理哪些请求。

| 软件组件 | 在模型推理中的职责 | 与 Inductor 的关系 |
|---|---|---|
| vLLM | 调度请求、准备模型输入、管理注意力的历史键值缓存（KV Cache），组织模型编译和执行 | 提供 `InductorAdaptor`，负责把待编译的子图及配置交给 PyTorch |
| vLLM Ascend（`vllm-ascend`） | 向 vLLM 注册昇腾平台，提供模型适配、设备算子、平台编译器与 ACL 图运行器 | 默认提供 `AscendCompiler`。选择 Inductor 时提供适用于昇腾的配置和图优化规则 |
| PyTorch（`torch`） | 表达张量计算，通过 `torch.compile` 提供编译入口 | 包含 TorchInductor，负责分析计算依赖、组织融合和调度，并调用相应设备的代码生成实现 |
| PyTorch NPU（`torch_npu`） | 让 PyTorch 认识 NPU 张量、算子、设备流和内存等资源 | 在 `torch_npu._inductor` 中为 Inductor 注册 NPU 能力。本设计选用其中的 `triton_experimental` 实现 |

因此，通常所说的“vLLM 接入 Inductor”指推理引擎如何把计算交给编译器，“PyTorch NPU 支持 Inductor”指编译器如何为 NPU 生成和执行代码。**两者使用同一个 PyTorch Inductor，分别解决它的输入和设备输出问题。** 即使 torch_npu 已具备设备代码生成能力，vLLM 仍需选择合适的编译入口，并传递有效的子图、配置和运行约束。

### 1.2　现有方案如何编译和执行模型

以下以 vLLM 0.33.0、vllm-ascend `821578517` 为基线，假定模型允许 vLLM 接管编译，且没有强制即时执行或启用 Breakable。这里的“默认”指用户没有指定 `compilation_config.backend` 时的平台选择。具体执行还受设备能力和图模式影响。

vLLM 调用 `torch.compile` 后，PyTorch 的 TorchDynamo 在执行 Python 前向代码时提取张量操作及其依赖，形成 FX 计算图。图中的节点可以表示矩阵乘法、归一化、注意力等操作。`torch.compile` 允许调用方指定由谁处理这张图。在 `VLLM_COMPILE` 模式下，接收图的是 vLLM 的 `VllmBackend`。因此，仅看见模型调用了 `torch.compile`，还不能判断它用的是哪一种子图编译器。

拿到 FX 图后，vLLM 根据图模式和平台提供的算子列表确定拆分边界。例如分段模式可以让访问 KV Cache 的注意力单独执行，把前后的张量计算分别交给编译器。整图模式也可以不在这里拆分。vLLM 统一管理待编译区域、输入大小和缓存。

如果部署人员没有指定编译后端，vLLM 从 `NPUPlatform.get_compile_backend()` 取得 `AscendCompiler`。它接收 FX 子图、示例输入、配置和形状范围。在当前基线中，`AscendCompiler.compile()` 根据生效的 `enable_npugraph_ex` 决定走哪种处理方式。

| 现有处理方式 | 何时使用 | 如何处理子图 |
|---|---|---|
| 平台图融合 `fusion_pass_compile` | `enable_npugraph_ex=False` | 用 PyTorch 的 AOTAutograd 整理前向图，由 `GraphFusionPassManager` 按适用范围运行融合规则，更新 FX 模块的执行代码，返回可调用对象 |
| 扩展图编译 `npugraph_ex_compile` | `enable_npugraph_ex=True` 且平台允许 | 将图和示例输入交给 NPUGraphEx 的 NPU 编译接口。支持时可另行开启静态内核等优化。该分支在遇到导入异常时还提供 TorchAir 兼容处理 |

AOTAutograd 是 PyTorch 在调用前向编译器之前整理计算图的机制，在纯推理中也能使用。平台图融合会识别已知的操作组合。例如，若模型先做残差相加和归一化，再将结果量化，平台可以用已有的昇腾融合算子替换这段计算。图改写后，FX 模块按新顺序调用相应算子。这里的 `graph.recompile()` 更新的是 FX 模块的可执行代码，本身不意味着生成了新的 Triton 内核。

无论选择哪条编译分支，vLLM 运行器都会收到一个可调用对象。开启 ACL Graph 时，运行器可以记录适合重复执行的设备命令，以后在满足条件的批次上直接重放。图融合改变要执行的计算，图捕获减少主机反复提交这些计算的开销。NPUGraphEx 是编译器的一个可选分支，ACL Graph 是运行时的捕获和重放机制，二者可以分别判断。

| 最终图模式 | 未显式指定编译器时的典型行为 |
|---|---|
| `PIECEWISE` 或 `FULL_AND_PIECEWISE` | 两种模式都要求分段能力。平台设置拆分算子并关闭 NPUGraphEx、静态内核和 SuperKernel，模型编译走平台图融合分支 |
| `FULL` 或 `FULL_DECODE_ONLY` | 平台清空拆分列表。硬件支持且有效选项开启时可走 NPUGraphEx，否则走平台图融合 |
| `NONE` | 当前平台默认路径同时关闭模型编译。拟接入的 Inductor 保留“编译但不捕获”的选择，便于独立使用编译结果 |

`enable_npugraph_ex` 在平台配置中的初值为真，硬件能力检查和图模式都可能将它关闭。因此，判断一份基准数据采用哪种现有方案，需要同时记录实际编译器、最终图模式和有效开关。强制即时执行（eager）和 Breakable 下关闭模型编译的情况另行分析。

### 1.3　为什么还要接入 Inductor

现有方案已经能使用昇腾融合算子，也能用 ACL Graph 减少主机提交开销。新增 Inductor 的主要动机是**让没有对应平台融合规则、但可由通用编译器分析的张量计算，也有机会减少内核启动和中间数据读写**。

考虑一段出现在两个较大算子之间的计算。假设输入 x 和残差 r 都是低精度张量，s 是一个缩放系数，结果需要以 FP32 保存。以下片段用于说明优化机会，不代表某个模型的实测结果。

```python
a = x.float()
b = r.float()
y = a * s + b
```

如果这些操作独立执行，两个类型转换和乘法的中间值可能先写回设备内存，再由下一个操作读出。把这一串命令录入 ACL 图，可以减少主机提交次数，但录制本身不会消去这些中间张量。若平台已有适用的融合规则，直接使用成熟的设备算子也可以解决这个问题。

Inductor 提供另一种优化方式。它分析每个输出元素依赖哪些输入、哪些中间结果还被其他节点使用，以及形状和布局是否允许合并计算。条件满足时，设备后端可生成一个内核，在一次遍历中完成加载、转换、乘法、相加和写回。若中间值还有外部使用者，或融合会改变必要的舍入行为，编译器就需要保留相应结果或拆开执行。

| 设计诉求 | 现有能力与适用条件 | 接入 Inductor 后希望取得的能力 |
|---|---|---|
| 覆盖模型变体 | 平台规则可以精确识别已知结构。表达式或算子组合变化后，原规则可能不再匹配 | 对可分析的基础运算，按依赖和调度条件生成实现，降低逐个补充专用模式的需求 |
| 保留设备优势 | 原生注意力、量化和通信算子已有特定的数据布局和运行语义 | 在编译图内保留必要的原生调用，允许前后计算独立优化 |
| 复用上游编译能力 | 平台编译器负责自己的图处理流程 | 复用 vLLM 的 Inductor 适配器和 PyTorch 的编译优化，将设备差异集中在插件与 torch_npu |
| 适应不同批次 | vLLM 已负责形状范围、预热和图分派 | 沿用这些机制，允许 Inductor 在通用范围与特定大小下准备不同实现 |

收益取决于可优化计算占比。若耗时主要来自高度优化的矩阵乘、通信或注意力，额外融合的收益可能很小。首次编译、代码缓存和数值验证还会带来成本。因此保留现有方案作为默认选择和性能参照，先让用户按部署场景启用 Inductor。第 5.4 节讨论哪些优化需要保留设备语义，第 8 章说明如何验证接入效果。

### 1.4　两种方案在哪里分流，又在哪里汇合

下图从同一份模型前向代码出发。上半部分由 vLLM 和 PyTorch 共同完成，中间分支决定如何把一个子图变成可调用对象，下半部分由同一个 vLLM 运行器负责执行。

```mermaid
flowchart TB
    A["PyTorch 模型前向"] --> B["torch.compile 与 TorchDynamo"]
    B -->|FX 图| C["VllmBackend<br/>按边界拆图并准备形状范围"]
    C --> D{"make_compiler 选择子图编译器"}
    D -->|平台默认| E["AscendCompiler"]
    E --> F{"启用 NPUGraphEx"}
    F -->|否| G["平台融合规则<br/>GraphFusionPassManager"]
    F -->|是| H["NPUGraphEx<br/>NPU 图编译接口"]
    D -->|backend 为 inductor| I["InductorAdaptor"]
    I --> J["PyTorch Inductor<br/>图优化、调度与代码生成"]
    P["AscendPostGradPassManager"] -.->|平台融合规则| J
    J --> K["torch_npu 中的 triton_experimental<br/>Triton 内核与原生算子调用"]
    G --> L["可调用的子图"]
    H --> L
    K --> L
    L --> M["vLLM 运行器"]
    M -->|不捕获或批次不适用| N[直接执行]
    M -->|批次适用| O[ACL 图捕获与重放]
    classDef base fill:#e7effa,stroke:#356496,color:#153652
    classDef opt fill:#e4f5ef,stroke:#147762,color:#16493f
    class E,F,G,H base
    class I,J,K,P opt
```

蓝色是现有平台编译方案，绿色是本次接入。对同一份待编译子图，`AscendCompiler` 和 `InductorAdaptor` 是 `CompilerInterface` 的两个可选实现。选择 Inductor 后，vLLM 直接调用后者，不会先让 AscendCompiler 编译一遍再交给 Inductor。能复用的是适合当前图表示的融合规则、原生算子和执行机制。两种编译器的缓存文件与配置键各自管理。

可以从以下三个配置判断模型图由谁接收、子图由谁编译以及设备代码由谁生成。

| 名称 | 它回答的问题 | 本设计中的取值或含义 |
|---|---|---|
| `torch.compile(..., backend=...)` | 谁从 TorchDynamo 接收模型图？ | 在本文的 `VLLM_COMPILE` 模式中是 `VllmBackend` |
| `compilation_config.backend` | vLLM 把待编译子图交给谁？ | 省略时选择平台 `AscendCompiler`，显式 `inductor` 时按本方案选 `InductorAdaptor` |
| `TORCHINDUCTOR_NPU_BACKEND` | Inductor 处理 NPU 计算时加载哪个设备实现？ | 本方案使用 `triton_experimental`。torch_npu 自身的 `default` 表示另一种设备实现，与 vLLM 的平台默认编译器分属不同层级 |

在 vLLM 0.33.0 中，`make_compiler` 按 `compilation_config.backend` 分派。平台在准备执行环境时还会写入 `oot_compiler` 和 `use_inductor=False`，这两个字段不参与上述分派。因此，看到 `use_inductor=False` 不能据此判断 Inductor 已被关闭。判断实际执行路径还需确认模型编译模式和本次子图的编译或加载记录。

另一个常见误判来自函数名。平台图融合分支调用 `vllm_ascend.compilation.compiler_interface.compile_fx`，该函数用 AOTAutograd 调用平台的图处理函数。Inductor 适配器调用 `torch._inductor.compile_fx.compile_fx`，才进入 PyTorch Inductor 的编译流程。定位问题时应核对模块全名及实际执行记录。仅发现 `compile_fx` 字样、某个手写 Triton 算子或 ACL 图重放，均不足以确认接入生效。

### 1.5　从一次生成请求推导形状需求

用户提交一段提示词，服务先把文本切成词元（token）。假设分词后有 128 个词元，引擎先让模型处理这些输入，得到首个待生成词元的概率分布。这一步叫预填充（prefill）。接着模型每一步读取先前保存的注意力键和值（KV Cache），计算后续词元。这段反复执行的过程叫解码（decode）。

两个阶段运行同一批模型层，却有不同的工作量。在不使用推测解码、没有填充的例子里，单个请求的预填充步可能处理 128 个词元，下一步只处理 1 个。若调度器把 8 个这样的解码请求放在一起，模型一次就处理 8 个词元。**模型权重保持不变，每步参与计算的行数却在变。** 因此不能简单地为第一个输入生成一份固定大小的程序，再用于所有后续输入。

### 1.6　编译与执行涉及的两种图和三种缓存

| 对象 | 记录的内容 | 在上例中的用途 |
|---|---|---|
| FX 计算图 | PyTorch 用节点和边表示张量操作及依赖，可由程序改写 | 找到连续计算，例如先归一化再量化，判断能否合并 |
| ACL Graph 执行图 | 昇腾运行时记录的一组设备命令及关联内存 | 再次遇到适用批次时，减少主机逐条提交命令的开销 |
| 编译缓存 | 一段计算生成的代码及恢复它所需的信息 | 避免相同模型、配置和输入约束重复生成代码 |
| 捕获缓存 | 当前运行器持有的执行图、输入输出与工作区 | 重放时使用对应的设备地址。新进程要重新建立这些对象 |
| KV Cache | 某个请求的历史注意力状态 | 将第 128 个词元以前的上下文传给解码步。错误复用会直接改变模型答案 |

**编译**改变计算的实现方式，**捕获**记录一次设备执行，**重放**按记录再次提交。三者可以分开观察。即使仅开启编译，融合产生的设备内核也可以直接执行。这里的内核（kernel）指一次在设备上启动的计算程序。

### 1.7　谁触发编译，谁使用编译结果

把用例边界放在 **NPU Worker** 上。Worker 是加载模型分片并在 NPU 上执行计算的工作进程。部署人员在启动命令里指定编译方式，vLLM 引擎把配置传给 Worker。服务就绪后，vLLM 调度器决定每一步处理哪些请求、各处理多少个词元，执行器将调度结果交给 Worker。调度器无需知道具体用哪个编译器。

![部署人员触发启动与重启，vLLM 调度器触发预填充与解码](asset/inductor-design/model-usecases.svg)

M1、M2 发生在服务启动时，M3、M4 发生在模型运行时。连线表示谁触发这个任务。部署人员可以直接启动 M1，也可以在已有缓存的环境中重启服务，进入 M2。完成任一种启动后，Worker 都能处理 M3 和 M4。

| 用例 | 触发条件 | Worker 的可观察结果 | 本次接入要解决的问题 |
|---|---|---|---|
| M1 选择编译后端 | 部署人员指定 `backend=inductor` 并启动服务 | 完成有效配置检查、编译和预热 | 将已有的 vLLM 入口接到正确的 NPU 后端。未指定时保留平台默认选择 |
| M2 重启并复用产物 | 使用相同模型和配置启动新进程 | 加载适用代码，重新准备设备资源 | 让影响融合结果的配置参与缓存识别，补齐缓存命中时可能跳过的初始化 |
| M3 执行预填充 | 调度器安排一段 128 个词元的输入 | 执行模型，更新这一请求的 KV，返回本步输出 | 优化可编译子图，保留注意力对 KV 的写入和跨子图的残差 |
| M4 按批次执行解码 | 8 个请求同时解码，下步只剩 7 个 | 按实际填充后的形状分派，分别更新各请求的 KV | 复用既有调度和重放逻辑，保证编译后的子图也遵守输入、输出和地址约束 |

例如 M4 中，若 7 个请求仍被填充到 8 个位置，运行器可能沿用同一张执行图。它必须更新输入和请求对应的缓存位置，不能复用上一批的输出。是否复用图由运行器判断，编译器只负责让被调用的计算正确处理这些输入。

### 1.8　设计目标与非目标

建议将计算图优化交给 Inductor，将涉及请求状态的边界和执行方式留给 vLLM。允许用户通过 `--compilation-config '{"backend":"inductor"}'` 选择这一方案。默认启动仍由 Ascend 平台选择编译器。任何一次优化都应保持模型的输出结构、数据类型和可观察的写入行为。

设计需要同时满足三项约束。

- 模型编译和图捕获应能独立启用。先验证编译结果，再开启 ACL Graph，便于区分编译产生的数值偏差和重放时的错误。
- 预填充的词元数变化较大，解码时却经常遇到相同的批次大小。编译器应允许动态范围和常用大小的专用实现共存，让多个请求复用编译结果。
- 编译图应允许直接调用原生 NPU 算子。只有在计算语义、精度和内存依赖都能保持的情况下，才交给 Triton 生成内核。

本方案不修改上游模型调度协议，不重写 Triton-Ascend 编译器，也不要求每个算子都生成 Triton 内核。第 8 章给出正确性和性能的验收要求。

## 2　功能设计

### 2.1　为什么从 vLLM 的编译接口接入

第 1 章确定了两项需要同时满足的条件。vLLM 要保留模型分图和形状分派的控制权，Inductor 要能看到可优化的张量表达式。接入位置会影响这两项条件能否同时成立。

| 选择 | 能解决的问题 | 代价与决策 |
|---|---|---|
| 在模型外直接调用 `torch.compile` | 最容易验证单个模型能否编译 | 还要协调 vLLM 已有的图拆分、形状分派和缓存生命周期。仅用于缩小问题范围 |
| 在 AscendCompiler 内再次调用 Inductor | 可以保留现有平台图优化入口 | 两层编译逻辑都要理解子图和缓存。原有 Pass 的配置键也不能直接传给 Inductor |
| **复用 vLLM 的 InductorAdaptor** | 复用 CompilerManager、子图调度和编译缓存 | 平台需提供合法的 Pass 接口，处理设备后端的延迟激活。建议采用 |

选择第三种方案后，平台有两处需要适配。第一处是图进入 Inductor 前的优化规则，原来传给 AscendCompiler 的私有配置键无法直接复用。第二处是图进入设备代码生成时的后端选择，需要让 Worker 使用正确的 torch_npu 实现。分图和运行器仍由 vLLM 管理。

**为何复用融合规则还需要适配**

以残差相加、归一化和量化为例。平台原来的融合管理器可以直接在 FX 图中识别对应的算子。进入 Inductor 后，部分算子可能已经被拆成基础运算，原来的模式就未必能匹配。为此，插件需把可复用的规则注册到 Inductor 支持的优化阶段，并让规则和目标图使用一致的算子分解方式。第 5.4 节给出具体的输入、输出及不能替换的情况。

### 2.2　模块复用与开发范围

vLLM 已经能把子图交给 Inductor，torch_npu 也提供了目标设备后端。本次接入的重点是通过 vllm-ascend 衔接这两个接口，使昇腾的配置、算子描述和融合规则在这条编译路径上仍然成立。

以下以 vLLM 0.33.0 和 vllm-ascend 首个接入提交之前的 `6139ee46e` 为参照，结合 `821578517` 核对开发范围。**复用**表示沿用已有接口及执行逻辑，**改造**表示修改已有模块的行为，**新增**表示为本次接入提供原来没有的逻辑或对象。新增和改造描述相对基线的设计工作，不代表当前分支仍有这些工作未完成。torch_npu 的变更单独按设备依赖说明。

```mermaid
flowchart TB
    C["复用 · vLLM<br/>CompilationConfig 与 VllmBackend"] --> S["复用 · vLLM<br/>拆图、范围分派与缓存管理"]
    P["改造 · vllm-ascend<br/>NPUPlatform 配置与接口选择"] -.-> C
    E["新增 · vllm-ascend<br/>设备后端设置与参数校验"] -.-> P
    S --> A["复用 · vLLM<br/>InductorAdaptor"]
    A --> I["复用 · PyTorch<br/>Inductor 编译流程"]
    M["新增 · vllm-ascend<br/>AscendPostGradPassManager"] -.-> I
    F["改造 · vllm-ascend<br/>融合规则与缓存标识"] -.-> M
    I --> T["设备依赖 · torch_npu<br/>triton_experimental"]
    T --> W["改造 · vllm-ascend<br/>Worker 预热流程"]
    W -->|允许捕获时| G["复用 · vllm-ascend<br/>ACL 图捕获与重放"]
    classDef reuse fill:#e8f1fc,stroke:#366292,color:#163550
    classDef change fill:#fff3dc,stroke:#a06718,color:#674016
    classDef add fill:#def5ec,stroke:#18725e,color:#104e41
    classDef dependency fill:#f1edfa,stroke:#785cab,color:#45366c
    class C,S,A,I,G reuse
    class F,P,W change
    class E,M add
    class T dependency
```

图中实线表示主要处理环节，虚线表示配置或规则注入。图只展开选择 Inductor 后的职责。第 1.4 节比较两种编译方案，这里进一步定位需要开发的部分。

#### 2.2.1　直接复用的机制

| 来源 | 沿用的机制 | 接入方需要遵守的约定 |
|---|---|---|
| vLLM | `CompilationConfig.backend`、`VllmBackend`、`make_compiler` | 通过已有的 `backend=inductor` 选择适配器，沿用同一份引擎配置 |
| vLLM | `split_graph`、`PiecewiseCompileInterpreter`、`PiecewiseBackend` | 平台提供边界算子，vLLM 负责拆图、识别符号维和选择形状范围 |
| vLLM | `CompilerManager`、`InductorAdaptor` | 按现有协议传入图、示例输入及选项，接收可调用对象和可用的缓存信息 |
| vllm-ascend | `AscendCompiler` 及其两种原有编译分支 | 未选择 Inductor 时保留原入口。新适配器无需在 `AscendCompiler.compile` 内再调用一层编译器 |
| vllm-ascend | MLA、DSA 等分图边界及 `ACLGraphWrapper` | 沿用已有的边界列表和重放协议。将边界列表提取为常量不改变拆图算法 |
| PyTorch 与 torch_npu | Dynamo、FX、Inductor 调度框架及已注册的 NPU 代码生成接口 | 通过现有扩展点传递平台规则。设备实现的选择与激活条件见第 5.1.3 节 |

#### 2.2.2　从原有行为到开发任务

| 详细设计 | 直接套用原有机制会遇到什么问题 | 改造与新增的边界 | 用例 |
|---|---|---|---|
| 第 5.1 节　平台配置 | 关闭捕获会连带关闭编译，用户的算子选择可能被覆盖，Worker 也未必使用目标设备后端 | 改造 `NPUPlatform` 的配置钩子和模式判断，新增设备环境设置及编译选项校验 | M1 |
| 第 5.2 节　图优化入口 | 旧配置键与管理器的图对象约定不符合 Inductor 接口 | 改造 `pass_key` 和 `get_pass_manager_cls`，新增 `AscendPostGradPassManager` 及两个适配类 | M1、M3 |
| 第 5.3 节　算子接口 | 模拟执行可能错误复用输入存储，或无法识别原地写入操作 | 修正 RoPE 的 Fake 实现，为两个 LoRA shrink 算子新增 Meta 注册 | M3、M4 |
| 第 5.4 节　融合与缓存 | 模式和模型图结构不一致，视图阻断匹配，缓存标识缺少规则参数 | 调整分解表注册时机、依赖加载与规则标识，增加动态量化视图变体 | M2、M3 |
| 第 5.5 节　Worker 预热 | 暖启动可能跳过进程级初始化 | 在原预热流程末尾增加 `_inductor_track_warmup_tail`，复用 vLLM 的初始化与监测接口 | M1、M2、M4 |

例如，昇腾已有融合规则负责识别可以替换的计算。第 5.2 节解决规则由谁调用、何时调用，第 5.4 节解决规则本身需要如何改变。两者可以分别评审和验证。

#### 2.2.3　从配置到执行的职责分层

![从平台配置到设备执行的四层职责](asset/inductor-design/architecture.svg)

图中每行从左向右阅读。配置层输出的约束会同时作用于编译和运行时。运行时重放已经捕获的命令时，不再逐层调用编译器。

### 2.3　设计基线与源码索引

下表列出核对接口时使用的各仓库版本。

| 源码基线 | 重点入口 |
|---|---|
| vllm-ascend `821578517` 的默认编译方案 | `vllm_ascend/platform.py` 的 `get_compile_backend` 和 `_setup_compile_backend`、`vllm_ascend/ascend_config.py` 的 `AscendCompilationConfig`、`vllm_ascend/compilation/compiler_interface.py` 的 `AscendCompiler.compile` 与两种编译分支 |
| 平台配置与进程初始化 | `vllm_ascend/platform.py`、`vllm_ascend/ascend_config.py`、`vllm_ascend/envs.py` |
| 自定义算子 | `vllm_ascend/ops/register_custom_ops.py`、`vllm_ascend/meta_registration.py` |
| 融合规则 | `vllm_ascend/compilation/passes/` 下的 `base_pattern.py`、`norm_quant_fusion_pass.py`、`qknorm_rope_fusion_pass.py`、`muls_add_pass.py` |
| 同版本的图优化与执行 | `vllm_ascend/compilation/graph_fusion_pass_manager.py`、`vllm_ascend/compilation/ascend_post_grad_pass_manager.py`、`vllm_ascend/worker/worker.py` |
| vLLM 0.33.0 | `vllm/config/compilation.py` 的 `init_backend`、`vllm/compilation/backends.py` 的 `make_compiler`、`compiler_interface.py`、`piecewise_backend.py`。概念参考 [vLLM 编译设计](https://docs.vllm.ai/en/latest/design/torch_compile/) 和 [图捕获设计](https://docs.vllm.ai/en/latest/design/cuda_graphs/) |
| torch_npu `6f34428052` | `torch_npu/_compat/inductor.py` 的 `patch_cache_base_get_system_local`， `torch_npu/_inductor/` 下的 `__init__.py`、`decomposition.py`、`triton_experimental/device.py`、`triton_experimental/fx_passes.py` |

## 3　外部接口定义

部署人员通过 vLLM 的启动配置选择编译方案。模型服务仍接收原有推理请求并返回生成结果，客户端无需传入编译参数。插件与 vLLM、PyTorch 之间的接口决定这些设置能否传递到实际执行的 Worker。

### 3.1　启动配置与生效条件

以 M1 为例，部署人员准备先验证 Inductor 生成的代码，暂时关闭 ACL 图捕获，并要求 RMSNorm 使用通用实现。假定引擎允许模型编译，启动参数中的 `--compilation-config` 如下。

```json
{
  "backend": "inductor",
  "cudagraph_mode": "NONE",
  "custom_ops": ["-rms_norm"]
}
```

| 配置项 | 输入与默认行为 | 生效结果 |
|---|---|---|
| `compilation_config.backend` | 省略时沿用平台默认编译器，显式填入 `inductor` 时请求 Inductor | 模型编译开启时由 vLLM 将子图交给所选编译器 |
| `compilation_config.mode` | 由引擎结合启动选项确定，最终值为 `NONE` 时关闭模型编译 | 关闭后不生成模型主干的编译子图 |
| `compilation_config.cudagraph_mode` | 沿用平台图模式，`NONE` 表示关闭图捕获 | 关闭捕获后仍可直接执行已编译子图 |
| `compilation_config.custom_ops` | 传入算子选择列表，如 `["-rms_norm"]` | 在模型编译生效时保留用户对单个算子的排除设置 |
| `compilation_config.inductor_compile_config` | 传入 Inductor 选项字典 | 平台校验后将有效选项交给编译器，冲突处理见第 5.1.3 节 |
| `TORCHINDUCTOR_NPU_BACKEND` | 进程环境变量。请求 Inductor 且未指定设备后端时补为 `triton_experimental` | Worker 首次激活时选择 NPU 代码生成实现，显式指定其他实现时保留原值 |

这里有两个不同的配置命名空间。`compilation_config.backend` 选择子图编译器。`additional_config.ascend_compilation_config` 管理平台融合和 NPUGraphEx 等能力，不能在这里填写 `compile_backend`。平台配置按字段校验，未知字段直接拒绝。第 5.1.3 节中“告警后移除”的规则只适用于 `inductor_compile_config` 中的未知选项。

### 3.2　平台与编译器的调用约定

vLLM 通过平台接口取得配置键和管理器类。两者须来自同一个引擎配置，才能让编译器在正确的阶段调用管理器。

| 平台查询 | 原平台编译器 | 新的 Inductor 分支 |
|---|---|---|
| `pass_key` | `graph_fusion_manager` | `post_grad_custom_post_pass` |
| `get_pass_manager_cls()` | `GraphFusionPassManager` | `AscendPostGradPassManager` |
| 接收对象与完成方式 | 平台融合分支传入图模块，重编模块并返回 | Inductor 在指定阶段传入 FX 图，就地修改节点并返回 `None`，后续代码生成由 Inductor 完成 |

编译时，vLLM 的 `InductorAdaptor` 将子图、示例输入和编译配置交给 `compile_fx`，取得供运行器调用的可执行对象。优化管理器只修改图结构，模型的输出顺序、数据类型和原地写入行为仍由原算子接口约定。

## 4　功能模块交互设计

### 4.1　Worker 部署与资源归属

下面以张量并行度 TP=2 为例。张量并行把同一层的部分计算分给两个设备。rank 是进程在并行组内的编号。图中只画出与编译有关的资源，进程拓扑会随执行器变化。

```mermaid
flowchart TB
    E[引擎与调度器] -->|配置与批次计划| W0
    E -->|配置与批次计划| W1
    subgraph Node0["Worker 进程 · rank 0"]
        W0[模型分片 0] --> C0[编译器与范围表 0]
        W0 --> G0[执行图与缓冲区 0]
    end
    subgraph Node1["Worker 进程 · rank 1"]
        W1[模型分片 1] --> C1[编译器与范围表 1]
        W1 --> G1[执行图与缓冲区 1]
    end
    C0 --> F0[(rank 0 编译产物)]
    C1 --> F1[(rank 1 编译产物)]
    G0 --> D0[NPU 0 与本地 KV]
    G1 --> D1[NPU 1 与本地 KV]
    D0 <-->|集合通信| D1
```

每个 Worker 在自己的进程内激活 torch_npu。图捕获使用本进程的设备流和内存地址，因此 rank 0 的图对象不能直接交给 rank 1。允许磁盘缓存根目录位于同一文件系统，但要保留框架的配置和 rank 隔离。多卡部署时，某一 rank 的编译失败应带上其身份和子图信息，否则其他 rank 等待通信时会掩盖最初的错误。

### 4.2　从引擎启动到在线推理的调用顺序

以 M1 后接 M3、M4 为例，服务就绪前先用代表性输入建立可执行对象。用户的第一条提示词未必触发首次编译。下图同时给出启动阶段和在线阶段，第 5.1、5.2 节分别展开启动阶段的配置传递和图优化管理器接入。

```mermaid
sequenceDiagram
    actor Admin as 部署人员
    participant E as 引擎
    participant W as Worker
    participant C as 编译子系统
    participant A as ACL 图运行器
    Admin->>E: M1 启动并指定后端
    E->>W: 下发有效配置和模型分片
    W->>C: 用代表性输入准备子图
    C-->>W: 按形状组织的可调用对象
    opt 允许图捕获
        W->>A: 预热并捕获支持的批次
    end
    opt 模型级 Inductor 编译生效
        W->>W: 完成进程内初始化并尝试激活编译监测
    end
    W-->>E: 就绪
    E->>W: M3 调度 128 个词元的预填充步
    W-->>E: 模型输出并保留 KV
    loop M4 解码直到结束
        E->>W: 下发本步解码批次及请求信息
        alt 批次满足重放条件
            W->>A: 更新输入并重放
            A-->>W: 当前批次输出
        else 不能重放
            W->>W: 直接调用编译结果
        end
        W-->>E: 返回本步结果
    end
```

## 5　功能模块详细设计

本章依次展开第 2.2.2 节的五项开发任务。分图、形状分派、编译缓存及图重放沿用第 4 章所列机制，详细设计仅在它们与新增接口发生交互时展开。

### 5.1　平台配置与后端选择改造

以第 3.1 节的配置为例，只在启动参数中接受 `inductor` 还不够。沿用原来的昇腾配置流程，关闭捕获会同时关闭模型编译。在具有自动启用自定义算子能力的设备上，后续初始化还会把算子列表改回 `["all"]`。即使解决前两个问题，Worker 也可能加载另一个 NPU 后端。三处问题分别发生在默认值推导、平台配置收尾和子进程初始化，必须分别处理。

#### 5.1.1　改造默认值推导，保留用户的算子选择

`custom_ops` 决定哪些模型操作交给平台自定义实现。`all` 和 `none` 是基础模式，`+算子名` 或 `-算子名` 表示单项例外。接入前，`_setup_worker_and_scheduler` 在支持 `AUTO_ENABLE_CUSTOM_OPS` 的硬件上直接写入 `["all"]`。这符合默认编译方案希望尽量使用平台算子的要求。

选择 Inductor 后，vLLM 会按该后端的默认规则补齐基础模式。等这个过程结束后再处理，平台就无法仅凭一个 `none` 分辨用户主动关闭了自定义算子，还是上游替用户补了默认值。若再无条件写入 `all`，模型图中还会出现用户明确排除的算子，后续的融合判断随之改变。

为保留用户的选择，平台需要在 vLLM 推导默认值之前补齐缺失的基础模式，并在准备 Worker 配置时避免覆盖已经生效的选项。

| 调用时机 | 新增或改造的接口 | 读取与写入 |
|---|---|---|
| 上游填充预设前 | 在 `apply_config_platform_defaults` 调用新增的 `_apply_inductor_track_defaults` | 仅对 NPU 且 `backend=inductor` 生效。列表中没有基础模式才追加 `all`，保留逐项选择。`ir_enable_torch_wrap` 留给上游推导 |
| 上游确定编译和图模式后 | 在 `_setup_worker_and_scheduler` 调用 `_apply_auto_custom_ops` | 硬件无自动启用能力时不改写。在具备该能力的设备上，若选择 Inductor 且模型编译有效，保留推导结果。其余情况沿用原有自动启用行为 |

以支持自动启用能力的设备为例，下表描述有效模型编译下的预期语义。列表的排列顺序以 vLLM 处理结果为准。

| 原始输入 | 提前补齐后 | Worker 应看到的行为 |
|---|---|---|
| `[]` | `["all"]` | 采用平台自定义算子 |
| `["-rms_norm"]` | `["-rms_norm", "all"]` | 只排除 RMSNorm |
| `["none", "+rms_norm"]` | 保持原值 | 只启用 RMSNorm |
| `["all", "-rotary_embedding"]` | 保持原值 | 旋转位置编码不走自定义实现 |

例如分块 FP8 权重可能使上游先加入 `+quant_fp8`。此时列表已有内容，却仍缺少基础模式。只检查列表是否为空会漏掉这类模型。应保留增量项并补入 `all`，防止其他平台算子因缺少基础模式而意外关闭。

同时要区分两份配置。`compilation_config.pass_config` 控制 vLLM 通用图优化，`ascend_compilation_config` 控制昇腾规则。对尚不适用的通用融合项，例如 `fuse_norm_quant`、`fuse_act_quant` 和 `fuse_gemm_comms`，前一个钩子只关闭通用开关。昇腾同名开关仍由第 5.2 节的管理器读取。这可以避免两套规则竞争同一段图，也保留平台融合的独立控制能力。

#### 5.1.2　改造模式决策，分开控制模型编译与图捕获

未指定图模式时，由 vLLM 优化预设提供初值。在本文版本中，O1 选择 `PIECEWISE`，O2 和 O3 选择 `FULL_AND_PIECEWISE`。此后平台还会检查模型结构、并行方式和执行器能力。例如编码器与解码器分离的模型不支持整图模式，模型编译有效时改用分段捕获，否则关闭捕获。部署和测试都应读取最终值。

原有的 `_setup_compile_backend` 在 `cudagraph_mode=NONE` 时把 `mode` 设为 `CompilationMode.NONE`。两个字段虽然都有 NONE，前者控制设备图捕获，后者控制模型是否交给 vLLM 编译。原有分支把两项决定合并了。

接入 Inductor 后，平台仍保留 `_update_compilation_modes` 的有效性判断。仅当进入“关闭捕获”分支且后端为 Inductor 时，跳过原来关闭模型编译的赋值。不能在此强制写回 `VLLM_COMPILE`，否则会重新启用已经被 eager、Breakable 或全局禁用选项关闭的编译。

```mermaid
flowchart TD
    A[上游与平台已确定模型编译模式] --> B{捕获模式为 NONE}
    B -->|是| C{选择 Inductor}
    C -->|是| D[保留已有模型编译模式]
    C -->|否| E[按原规则关闭模型编译]
    D --> F[关闭依赖图捕获的平台选项]
    E --> F
    B -->|否| G{需要分段编译}
    G -->|是| H[沿用分图算子列表和平台补充边界]
    G -->|否| I[按原有整图或不支持模式规则处理]
```

分段时，MLA、DSA 等注意力算子仍使用已有拆分边界，集中到 `NPU_INDUCTOR_EXTRA_SPLITTING_OPS` 便于核查。仅支持整图的配置沿用清空拆分列表的逻辑。`FULL_AND_PIECEWISE` 需要分段能力，应优先走分段判断。若用户开启 `use_inductor_graph_partition`，平台告警并重置为 `False`，避免 vLLM 拆图后再引入另一套分区策略。

关闭捕获或需要分段编译时，平台还会关闭 `enable_npugraph_ex`、`enable_static_kernel` 和 `enable_super_kernel`。这解释了为什么默认组有时运行平台图融合，即使 NPUGraphEx 的配置初值为真。TP 大于 1 且启用序列并行或共享专家数据并行时，平台还需对齐捕获规格。判断某一批走了哪张图时，使用对齐后的规格和实际填充量。

还有一项影响默认行为的改动。原插件在导入时把未指定的 `VLLM_USE_BREAKABLE_CUDAGRAPH` 填为 0，阻止上游按模型架构自动选择。接入方案移除这一全局赋值，允许上游选择 Breakable。因此，**省略后端仍保留平台编译器入口，但部分模型的有效编译模式可能发生变化**。需要验证模型级 Inductor 时，应核对实际模式，对自动启用 Breakable 的模型显式指定 0。局部函数编译由[独立方案](02_Breakable_局部Inductor编译设计.md)处理。

#### 5.1.3　新增设备后端设置与编译参数校验

原来的 `AscendCompiler` 自行选择平台图融合或 NPUGraphEx，不经过 torch_npu 的 Inductor 设备选择。新路径使用 vLLM 的 `InductorAdaptor` 直接调用 `torch._inductor.compile_fx.compile_fx`。若把 `npu_backend` 塞进子图配置，负责解释这个选项的外层 `torch.compile` 包装逻辑不会再执行一次。另一方面，spawn 启动的 Worker 接收序列化的引擎配置，不会自动重跑父进程的平台初始化钩子。

为让 Worker 继承正确的设备设置，`check_and_update_config` 在完成 Ascend 配置检查后先执行 `_setup_inductor_track_envs`，再调用 `_update_compilation_modes`。父进程负责设置可继承的设备环境，配置对象负责携带每个引擎的选项。Worker 在引擎上下文中选择图优化管理器，见第 5.2 节。

```mermaid
sequenceDiagram
    participant E as 引擎配置
    participant P as NPUPlatform
    participant W as Worker
    participant N as torch_npu
    E->>P: check_and_update_config
    P->>P: 检查后端与冲突选项
    alt 配置无法安全执行
        P-->>E: 抛出包含冲突键的异常
    else 可以继续
        P->>P: 设置设备环境并整理子图配置
        P->>P: 计算有效编译和捕获模式
        P-->>E: 返回更新后的配置
        E->>W: 创建子进程并传递配置
        opt 首次进入 NPU Inductor 编译
            W->>N: 触发后端加载
            N->>N: 读取设备选择并激活对应实现
        end
    end
```

`_setup_inductor_track_envs` 只检查用户是否选择 Inductor。遇到 Breakable 或 `TORCH_COMPILE_DISABLE=1` 时提示模型编译失效，不能据此推断后续环境设置和校验都被跳过。`_normalize_inductor_config` 根据当前 PyTorch 的 `get_config_copy()` 获取合法键，并额外识别延迟注册的 `npu_backend`。按以下规则处理进入 `compile_fx` 的选项。

下表中的 AOT（Ahead of Time）指提前编译并保存可供后续加载的产物。Standalone 是 PyTorch 的另一种独立编译接口。两者控制不同层面，不能通过打开其中一个来推断另一个也可用。

| 输入或冲突 | 处理规则 | 原因 |
|---|---|---|
| 设备后端未设置 | 在 Worker 首次激活前设置 `TORCHINDUCTOR_NPU_BACKEND=triton_experimental` | 子图直接经 `compile_fx`，不应依赖外层 `torch.compile(options=...)` 完成选择 |
| 显式选择其他 NPU 后端 | 保留并提示。子图配置中的 `npu_backend` 也应提示其限制 | 使用其他设备后端的结果不能归为本方案 |
| `VLLM_USE_STANDALONE_COMPILE=1` 或 `VLLM_USE_MEGA_AOT_ARTIFACT=1` | 初始化时拒绝，指出冲突变量 | 前者需要另一套设备适配，后者依赖前者 |
| `VLLM_USE_AOT_COMPILE` | 默认关闭，显式启用则提示跨启动加载风险 | 首次生成成功不能保证后续进程可以恢复 |
| `split_reductions=True` | 拒绝启动 | 归约的拆分和累加次序会影响数值，需单独设计 |
| `shape_padding`、`layout_optimization`、`coordinate_descent_tuning`、`combo_kernels`、`benchmark_combo_kernel` | 平台归一化时置为关闭，冲突时提示 | 每次编译的配置可能覆盖设备全局默认值 |
| 未知 Inductor 键 | 默认告警并移除。`VLLM_ASCEND_STRICT_INDUCTOR_CONFIG=1` 时拒绝 | 避免到首个子图才发现拼写或版本错误 |

同一进程内的环境变量由所有引擎共享。两个引擎若需要不同设备后端，应隔离 Worker 进程。启动日志中要区分用户指定的 `backend`、最终 `mode` 和设备实现。设置 `debug_dump_path` 后，平台只在未显式设置 `TORCH_COMPILE_DEBUG` 时补 1。查找 Inductor 生成代码时，应进入当前 Worker 的 vLLM 编译缓存下的 `inductor_cache/`，具体子目录取决于运行版本。

对只处理一种大小的编译范围，例如 [8,8]，vLLM 的 `set_inductor_config` 会重新设置 `max_autotune` 和 `coordinate_descent_tuning`。前者决定是否扩大内核参数搜索，后者控制是否使用逐维搜索。取值分别来自 `VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE` 和 `VLLM_ENABLE_INDUCTOR_COORDINATE_DESCENT_TUNING`，本设计默认关闭，保留显式环境设置。因此，若用户主动打开后者，平台整理过的字典可能显示关闭，但单一大小的实际编译配置显示开启。专项日志要同时记录范围和最终传入值。

回到第 3.1 节的配置。若没有其他禁用条件，初始化结果应同时满足四项要求。模型编译仍开启，ACL 图捕获关闭，RMSNorm 例外得到保留，未被用户覆盖的设备后端选择为 `triton_experimental`。只有这四项同时成立，才能把后续结果解释为“仅开启 Inductor 编译”的结果。

### 5.2　图优化入口改造与 AscendPostGradPassManager 设计

第 5.1 节决定是否进入 Inductor。本节解决进入之后的第一个接口问题。vLLM 会把一个图优化管理器作为配置值传给编译器。单个图优化步骤称为 Pass，管理器负责组织这些步骤。**选择编译器时，必须同时选对配置键、管理器类型和它所接收的图对象。**

#### 5.2.1　改造平台的两个查询接口

接入前，`NPUPlatform.pass_key` 固定返回 `graph_fusion_manager`，`get_pass_manager_cls()` 固定返回 `GraphFusionPassManager` 的类路径。平台的 `fusion_pass_compile` 认识这个私有键，取出管理器后把前向图模块交给它。管理器依次调用匹配当前形状范围的规则，再调用 `recompile()` 更新模块的执行代码。

直接沿用这套接口会出现两层冲突。首先，`graph_fusion_manager` 不是 PyTorch Inductor 接受的配置键。其次，即使只改键名，Inductor 传给优化钩子的是 `torch.fx.Graph`，而原管理器依赖带有 `recompile()` 的图模块。图只描述节点和依赖，图模块才持有可执行的 Python 代码。因此，仅改键名仍不能满足调用约定。

两个接口都没有引擎配置入参。新增 `_inductor_track_active()`，在每次查询时调用 `get_current_vllm_config_or_none()`，从当前引擎配置读取 `compilation_config.backend`。没有配置上下文时返回原平台组合。避免使用模块全局布尔值，否则进程从引擎 A 切换到引擎 B 时，B 可能读到 A 的管理器。此处判断的是“如果构造编译后端应使用哪个接口”，不能代替第 5.1 节对模型是否实际编译的检查。

#### 5.2.2　新增管理器，复用上游调度顺序

`post_grad` 指图经过 AOTAutograd 等前置处理后，Inductor 继续做图优化的阶段。推理也会经过该阶段。选择继承 vLLM 的 `PostGradPassManager`，以保留上游对形状范围、图清理和中间表示转换的处理。平台仅补充需要在这一阶段执行的设备规则。

```mermaid
classDiagram
    VllmBackend ..> NPUPlatform : 查询键和类路径
    VllmBackend ..> GraphFusionPassManager : 平台默认
    VllmBackend ..> AscendPostGradPassManager : Inductor
    PostGradPassManager <|-- AscendPostGradPassManager
    AscendPostGradPassManager o-- VllmInductorPass : 选择并编排
    VllmInductorPass <|-- AscendNoopInductorPass
    VllmInductorPass <|-- AscendElideIntFloatIntPass
    class NPUPlatform {
        pass_key
        get_pass_manager_cls()
    }
    class AscendPostGradPassManager {
        configure(config)
        _inject_ascend_fusion_passes(config)
        __call__(graph)
    }
    class AscendElideIntFloatIntPass {
        __call__(graph)
        is_applicable_for_range(compile_range)
        uuid()
    }
```

图中两个管理器是不同编译入口的备选对象。新管理器继承上游类型，原管理器仍服务于平台默认编译器。组装发生在配置期，真正改写节点发生在编译期。

```mermaid
sequenceDiagram
    participant V as VllmBackend
    participant P as NPUPlatform
    participant M as AscendPostGradPassManager
    participant N as torch_npu
    participant I as Inductor
    V->>P: 查询管理器类型和配置键
    P-->>V: 返回与 Inductor 匹配的一对接口
    V->>M: configure
    M->>M: 调用父类配置并替换末尾修正步骤
    M->>N: 尝试预先注册设备分解规则
    M->>M: 追踪融合模式并追加适用规则
    V->>I: 经适配器提交子图与已配置的管理器
    opt 本次需要执行图优化
        I->>M: 调用 post_grad_custom_post_pass
        M->>M: 检查随机节点并执行父类调度
        M-->>I: 原图已就地更新
    end
```

vLLM 在配置编译后端时调用新管理器的 `configure(config)`，确定本次编译要启用哪些优化规则。管理器先调用父类实现，保留通用优化，再用 `AscendNoopInductorPass` 替换 `fix_functionalization`。最后，`_inject_ascend_fusion_passes` 读取昇腾平台配置，按第 5.4 节的条件追加规则。如果平台配置尚未初始化，管理器会发出告警，只保留已配置的通用流程。

vLLM 的 `configure_post_pass` 还会为编译配置安装 `pre_grad_custom_pass`，用于将 vLLM IR 中的原地操作功能化。这一步发生在后续优化之前。若子图配置中已有符合接口的用户 Pass，vLLM 将它追加到管理器，再把管理器写入选定的配置键。直接在配置中传入第二个 `PostGradPassManager` 会被拒绝。这个合并过程针对本次子图配置，不能据此假定设备端全局注册的每条规则都已继承。

当 Inductor 编译子图并进入 post-grad 优化阶段时，才会调用管理器的 `__call__(graph)` 改写 FX 图。新管理器先检查图中是否包含 Bernoulli 类随机操作，再将图交给父类。父类根据当前形状范围选择并执行规则，清理图中遗留的节点，然后将 vLLM 的中间操作转换为具体实现。消除多余的复制操作后，父类再次清理图，最后调用 `fix_functionalization`。插件沿用父类的调度顺序，只替换需要适配的步骤。

#### 5.2.3　为什么需要两个适配类

为便于编译，PyTorch 可以先把会修改输入的操作表示成显式产生新值的操作，这个过程称为功能化。上游管理器的最后一步会对这类表达做修正。现有 NPU 接入依据还不足以证明上游修正对所有设备算子的原地写入、视图和别名都成立。建议先用 `AscendNoopInductorPass` 占据该位置，保持调用接口但不改图。这个决定只影响最后一步，前面的功能化和清理仍然执行。保留风险是某些图可能确实需要这一步，扩大启用范围前应验证写入和别名行为，不能将空操作作为普遍正确的结论。

另一个适配类负责保留 torch_npu 的整数转换优化。torch_npu 可以在全局的 post-grad 配置槽安装整数转换消除函数，但 vLLM 会在每次编译时把自己的管理器写进同一槽位。若不处理，原全局函数就没有执行入口。新增 `AscendElideIntFloatIntPass`，在设备开关开启且函数可用时追加到管理器末尾。包装器适用于所有编译范围，复用 vLLM 的计时和记录接口，并把设备函数的来源纳入缓存标识。找不到目标函数时跳过该项并告警，不影响其他融合。其数值边界见第 5.4.4 节。

将已有平台融合规则接入 Inductor 时，最容易遗漏的是规则所依赖的图形态。第 5.3 节先保证编译器看到的算子输入输出正确，第 5.4 节再讨论如何匹配和替换它们。

### 5.3　自定义算子的编译期存储与写入语义

在真实 NPU 上执行时，算子会直接读写设备内存。编译时，PyTorch 常用只携带元数据的 FakeTensor 推导后续操作的形状、类型和步长。它还要知道输出是新张量、输入的视图，还是对某个参数的原地修改。两个张量指向同一块存储时存在别名关系。编译器据此决定能否复用内存、保留哪些写入以及如何解释下一次读取。

本节只改自定义算子的编译期描述。原有设备内核保持不变。两个改动分别处理“返回新结果”和“写入现有结果”两种接口。

#### 5.3.1　修正 RoPE 的 Fake 实现

旋转位置编码（RoPE）根据词元位置变换查询 Q 和键 K。`ops/register_custom_ops.py` 中的 `_rope_forward_oot_impl_fake` 在未指定输出类型时直接返回 `query, key`。这能给出正确的尺寸，却同时告诉编译器，输出与输入是同一个对象。实际设备路径会为结果准备独立存储。

这种错误的别名关系会影响下游如何读取数据。假设投影结果按行存放 Q、K、V，整行宽度为 12，Q 占前 4 列。取前两行后，Q 的形状是 `[2,4]`，但每行起点相隔 12 个元素。RoPE 处理后的紧凑输出只有 8 个元素，行起点相隔 4 个元素。若编译器沿用旧视图，第二行从偏移 12 开始读，已经超过新输出的存储范围。错误可能到后续缓存写入时才显现。

```mermaid
flowchart TB
    X["投影结果 QKV · 每行 12 个元素"] --> Q["输入 Q 视图 · 行起点 0 和 12"]
    Q -->|原模拟实现直接返回输入| A["推导结果仍引用 QKV"]
    Q -->|设备计算产生独立结果| B["实际输出 · 行起点 0 和 4"]
    A --> C["下游若按偏移 12 读取第二行会越界"]
    B --> C
    Q -->|新模拟实现创建独立结果| D["输出与输入解除别名关系"]
    D --> E["按输出自身的布局生成后续访问"]
```

因此，`_rope_forward_oot_impl_fake` 保留既有参数、返回顺序和输出类型检查，只修改未指定 `out_dtype` 时的返回对象。

| 输入条件 | 模拟返回值 |
|---|---|
| `out_dtype is None` | 分别创建 `torch.empty_like(query)` 与 `torch.empty_like(key)`，保留各自的形状、类型和设备 |
| 指定 `torch.float8_e4m3fn` | 沿用原有的显式输出类型分支，分别创建该类型的新张量 |
| 其他显式输出类型 | 沿用 `NotImplementedError`，避免编译阶段接受真实算子不支持的组合 |

`empty_like` 解决的是错误别名问题。它可能保留某些输入的内存格式，不能据此断言所有特殊布局都将变成连续存储。验证时应选择真实 QKV 切片并核对输出步长、存储关系和下一次视图访问。若模型还支持其他布局，需按真实内核行为分别确认。

#### 5.3.2　为 LoRA 的两个原地写入算子补充 Meta 实现

LoRA 通过低秩矩阵给已有权重增加轻量的适配计算。`meta_registration.py` 已为 `bgmv_expand` 和 `sgmv_expand` 提供 Meta 实现，模拟时返回一个与输出参数同形状的新张量。同组中的两个 shrink 操作缺少相应注册。

shrink 算子不能照搬 expand 的返回方式。调用者传入输出缓冲区 `y`，设备算子原地更新它，签名中的 `-> ()` 表示没有单独返回值。缺少实现时，FakeTensor 推导可能在此中断。若照搬 expand 的返回方式，就会向编译器声明一个真实执行中并不存在的结果。

对于具备 `BGMV_SGMV_META_REGISTRATION` 能力的硬件，平台通过现有的 `register_meta_if_necessary` 在 `_C_ascend` 命名空间注册以下两个 Meta 实现。

| 实现 | 参数顺序 | 返回及副作用约定 |
|---|---|---|
| `bgmv_shrink_meta` | `x, weight, indices, y, scale` | 无返回张量。算子签名描述对 `y` 的写入 |
| `sgmv_shrink_meta` | `x, weight, lora_indices, seq_len, y, scale` | 多接收分段长度，仍使用调用者的 `y` |

模拟实现不负责计算数值，也不分配结果。真实算子仍须执行写入。验收时先让模拟图经过这两个调用，再在设备上把 `y` 传给下一个操作，检查后续读取与 eager 一致。仅检查函数返回 `None`，无法发现写入被错误删除的问题。

#### 5.3.3　两种改造如何影响后续图优化

```mermaid
sequenceDiagram
    participant F as PyTorch 图追踪
    participant A as 昇腾 Fake 或 Meta 实现
    participant I as 编译器
    F->>A: 用模拟输入调用自定义算子
    alt RoPE
        A-->>F: 两个独立的输出张量
        F->>I: 以新输出作为下游输入
    else LoRA shrink
        A-->>F: 没有返回张量
        F->>I: 保留算子签名声明的写入与后续读取
    end
    I->>I: 按存储关系判断改写是否合法
```

这两项改造都发生在共享算子注册层。即使默认后端没有采用新的图优化管理器，只要它走相同的模拟执行路径，就会读取这些描述。兼容性回归应同时覆盖平台默认编译和 Inductor。

### 5.4　融合规则与缓存标识改造

平台已有的三类融合规则可以继续使用，但图进入 Inductor 后，规则被创建的时机、看到的节点及生成代码的缓存条件都变了。以归一化为例，先要解决“同一段计算在两张图中长得不一样”，再判断“匹配到的这段计算能否替换”，最后决定“本次结果下次能否复用”。

#### 5.4.1　调整分解表的注册时机

平台融合规则通常由一段示例函数描述。注册时追踪该函数得到待查找的节点结构，再到模型图中查找对应部分。把一个复合算子展开为若干基础运算的过程称为分解。

接入 Inductor 后，模式和模型图可能在不同的分解规则下生成。新管理器在 `configure` 阶段创建规则，torch_npu 的设备分解表通常到首次编译才安装。若模式追踪发生在先，Q/K 归一化模式里可能仍有一个 `npu_rms_norm` 节点，而实际模型经过 AOTAutograd 后已经只剩平方、归约、缩放等节点。结构匹配会失败。模型仍能执行，因而仅检查服务启动无法发现融合缺失。

```mermaid
flowchart TB
    subgraph Old["直接复用原注册顺序"]
        P[先追踪模式] --> N[保留复合节点]
        M[稍后安装分解表并处理模型] --> O[模型中为基础运算]
        N --> X[结构不同]
        O --> X
    end
    subgraph New["调整后的注册顺序"]
        D[准备设备分解表] --> T[再追踪融合模式]
        D --> A[按相同规则处理模型]
        T --> Q[比较节点结构与使用条件]
        A --> Q
    end
```

为使两张图使用相同的分解规则，`AscendPostGradPassManager._inject_ascend_fusion_passes` 取得平台配置后，要在构造第一条融合规则之前尝试调用 `torch_npu._inductor.decomposition._register_triton_experimental_decompositions`。设备加载器仍可在首次激活时调用同一入口，因此依赖重复注册安全。这里只准备分解表，完整设备接口仍由 torch_npu 激活。

若设备包缺少该私有入口或注册过程抛出异常，管理器记录调试信息，并用当前可用的分解表继续构造规则。此时可能出现“能编译、未融合”。定位时需同时检查模式图、实际子图与命中次数。预注册只解决两边的表示差异，不能保证特定模式一定出现。

规则注册还需要处理可选依赖。`BasePattern` 原先在导入 NPUGraphEx 失败时继续导入 TorchAir。两个包都不存在时，单独使用 Inductor 的进程也会在导入规则时失败。调整为先尝试两个既有入口，均不可用时记录告警，跳过设备图编译包的全局注册。当前 Inductor 匹配器仍正常注册。该处理不承诺默认 NPUGraphEx 编译分支在缺少依赖时仍能工作。

同一进程可能为不同子图创建多个匹配器。`BasePattern.register` 对每个 PyTorch 匹配器独立记录成功注册的模式，避免第一个子图注册后，其余子图的匹配器仍为空。NPUGraphEx 的注册表是进程级的，单独记录已注册模式。两者都只在注册成功后保存标识。

#### 5.4.2　保留原规则的适用条件，明确新管理器的选择

平台在父类通用规则之后依次追加下列规则。`fuse_norm_quant`、`fuse_qknorm_rope` 和 `fuse_muls_add` 在昇腾配置中默认均为真。310P 上的 Inductor 管理器跳过归一化量化和专家乘加两条规则。默认编译器的管理器按硬件能力项判断，不能从一方是否注册推断另一方的结果。配置开关决定是否创建，设备、模型和实际节点决定是否命中。后续规则应在前面规则已经改写过的图上工作。

| 顺序与对象 | 沿用的行为 | 接入时的改动或限制 |
|---|---|---|
| 1　`AddRMSNormQuantFusionPass` | 匹配残差相加、均方根归一化与量化 | 读取平台 `fuse_norm_quant`。仅 FP16、BF16，跳过不兼容的 W4A4 模型。新增视图变体另受第 5.4.3 节开关控制 |
| 2　`QKNormRopeFusionPass` | 识别 Q、K 的归一化和旋转位置编码组合 | 读取 `fuse_qknorm_rope`。先对齐分解规则，再依据注意力层的头维度和头数创建模式 |
| 3　`MulsAddFusionPass` | 识别路由专家输出缩放后与共享专家结果相加 | 读取 `fuse_muls_add`，使用模型的缩放系数。只替换已功能化的乘法，避免丢失原地写入 |
| 4　`AscendElideIntFloatIntPass` | 复用 torch_npu 的整数转换优化函数 | 设备开关生效且实现可用时，按第 5.2.3 节包装后追加 |

平台默认管理器还可能按并行配置和硬件能力启用矩阵乘与 ReduceScatter 通信融合。新管理器不自动复制这条规则。它涉及跨卡通信次序，不能根据单卡张量等价直接判断安全。上表是拟接入的规则集合，不能由默认路径某个开关开启推断两条路径拥有相同的融合覆盖。

#### 5.4.3　新增动态量化的视图匹配与替换

原有规则可以处理多种归一化后直接量化的结构。静态 W8A8 使用预设的量化尺度，规则通常保留量化结果和更新后的残差。动态量化在运行时还会产生尺度，因此下游需要三个结果。新增需求是处理它们之间出现 `view` 或 `reshape` 的情况。

例如输入为 `[2,4,4096]`，归一化仍按最后 4096 个特征计算。模型可能先把前两维合并成 8 行，再按行量化。已有的相邻节点模式无法跨过这个视图。无条件删除视图也不安全。若它把张量改成 `[16,2048]`，元素总数虽然相同，每个量化分组却发生了变化。

```mermaid
flowchart TB
    subgraph Before["替换前 · 保留三项输出"]
        N["残差相加与归一化"] -->|"结果 0"| V["view 或 reshape 成二维"]
        V --> D["npu_dynamic_quant"]
        D --> Q[量化张量]
        D --> S[动态尺度]
        N -->|"结果 2"| R[残差]
    end
    subgraph After["替换后 · 保持相同的对外顺序"]
        F["npu_add_rms_norm_dynamic_quant"] -->|"结果 0"| L["flatten 前导维度"]
        F -->|"结果 3"| U[动态尺度]
        F -->|"结果 2"| W[残差]
    end
    Q -.->|对应| L
    S -.->|对应| U
    R -.->|对应| W
```

为识别这类视图变换，建议在 `norm_quant_fusion_pass.py` 中定义 `AddRMSNormDynamicQuantPatternWithNoneBiasView`，限定无偏置分支。普通 `BasePattern.register` 依赖追踪示例函数，难以同时传入手写结构和附加形状判断，示例尺寸还可能被固定在模式中。因此为该变体单独实现 `register`，使用 `register_replacement` 的 `search_fn_pattern` 描述结构，`extra_check` 验证当前匹配的形状。

1. 匹配器为 `aten.view` 和 `aten.reshape` 分别构造多输出模式。默认 ε 在追踪后可能省略，非默认 ε 则需匹配相应位置参数。ε 是归一化分母中的稳定常数，替换前后必须一致。
2. 找到候选节点后，`_merged_leading_dims_view_check` 检查类型和形状。它要求量化目标明确为 int8，原张量至少二维，视图为二维，最后一维不变且前导维度乘积相等。缺失张量元数据或无法确定符号维相等时，放弃替换。
3. 检查通过后，替换函数为融合算子设置 `beta=None`、`epsilon=self.eps` 和 `output_mask=[True, False]`。返回 `(output[0].flatten(0, -2), output[3], output[2])`。只把量化张量恢复成二维，尺度和残差各取其对应输出。检查三项的形状、类型和数值，尤其要核对尺度的实际布局。
4. 为了独立控制这条规则，在 `AscendCompilationConfig` 中新增 `fuse_norm_quant_dynamic=False`。两个管理器都将它传给共享的融合规则。只有开启主融合、自定义算子可用且新增开关为真时才注册此变体。此模式只向相应的 PyTorch 匹配器注册，不向缺少手写模式参数的 NPUGraphEx 全局注册表提交。

默认关闭的原因是融合内核和分开执行的动态量化链可能产生数值差异。关闭这个开关只移除新增变体，不应连带关闭旧的动态量化模式。应分别在两个管理器下验证开启和关闭该选项时的行为。

#### 5.4.4　如何保留设备已有的整数转换优化

有些模型先把整数索引写入浮点矩阵，再取出同一列转回整数。torch_npu 已有规则可将最后的取列和转换改为直接读取原整数列。该规则要求读写窗口对应、源和目标整数类型相同，并假定索引能由中间浮点类型精确表示。模型无法满足值域假设时，应关闭 `elide_int_float_int`。

接入时由第 5.2.3 节的包装器把这条规则加入 vLLM 的优化管理器。管理器沿用设备开关和已有匹配逻辑，避免覆盖全局配置槽后丢失这项优化。

#### 5.4.5　改造 Pass 的缓存标识

同一段 Pass 源代码可以根据模型配置注册不同的匹配规则。若只沿用从源码得到的标识，两个形状相似、缩放系数不同的模型可能给出相同的 Pass 标识。即使 vLLM 已隔离部分配置，插件仍不能指望上层缓存替它识别这些内部差异。

因此，各条规则需要在 `uuid()` 中将父类提供的源码标识与影响规则集合的配置一起交给 `InductorPass.hash_dict`。标识只描述这个优化步骤，是完整编译缓存键的组成部分。

| 规则 | 应纳入标识的额外因素 | 需要区分的情况 |
|---|---|---|
| Norm+Quant | dtype、新视图开关、W4A4 跳过条件、设备类型、自定义算子可用性，按实际构造分支记录 | 同一模型切换动态量化变体时不沿用旧的规则集合 |
| Q/K 归一化与 RoPE | dtype、注意力头维度、查询头数、KV 头数 | 相同层名下，不同的头布局会生成不同模式 |
| 乘加融合 | dtype、`routed_scaling_factor` | 缩放常量改变后不能复用旧常量对应的模式 |
| 整数转换消除包装器 | 被包装函数的源码和模块名 | torch_npu 升级时，即使插件包装类不变，也能识别内部算法变化 |

验证缓存标识时，每次只改变一个构造因素，先比较规则注册结果和 `uuid()`，再检查相同条件重启时的缓存命中与输出。这样可以区分“规则身份没有变化”和“规则正确失效，但其他层仍能复用部分产物”。

#### 5.4.6　重启时如何判断编译产物能否复用

同一个模型可以在 vLLM 层重新进入编译器，却在 Inductor 内部复用已有产物。设计上需要分别回答三个问题。

1. **vLLM 要找哪一份子图？** `CompilerManager` 在当前缓存目录内按运行形状范围、子图编号和编译器名称查找条目。模型或 rank 改变后，应先确认进入了哪一个缓存目录。
2. **Inductor 能否直接复用生成代码？** 本方案使用的 `InductorAdaptor` 对子图开启本地 FX 图缓存并关闭远程 FX 图缓存。第 5.4.5 节的规则标识参与判断，不能替代设备和代码版本信息。
3. **当前进程是否与生成产物的环境兼容？** 在 PyTorch 2.13 配套的 torch_npu 中，`CacheBase.get_system` 在可读取 NPU 属性时纳入设备名、CANN 版本和 Triton 编译器标识。`triton_experimental` 还通过全局 `TeSourcePinPass` 提供后端源码摘要、torch_npu 和 Triton-Ascend 版本信息。vLLM 会在子图配置中写入自己的 post-grad 管理器，因此仅凭设备包中定义了该 Pass，无法保证每个子图的有效缓存键都含有这份摘要。

由此，本方案只对相同配置和软件环境的重启验收缓存复用。更换代码生成后端、工具链或设备包时使用独立缓存目录。即使已有执行代码，新的 Worker 仍要重新准备设备图和进程内资源。

### 5.5　Worker 预热与编译监测改造

#### 5.5.1　暖启动为什么还会有初始化开销

原有 `NPUWorker.compile_or_warm_up_model` 负责准备指定大小和未覆盖的形状范围、预热设备内核、按条件捕获 ACL 图，随后恢复随机种子并返回编译耗时。这些步骤仍可复用。新增问题发生在**磁盘已有代码，但 Worker 是新进程**的情况下。

冷启动时，如果 Inductor 真正执行图编译，它会顺带初始化一些进程内只需准备一次的对象，例如模式匹配器。暖启动时，预热所需的代码可能全部从缓存恢复，这些初始化便可能没有发生。服务虽然可以对已准备的形状执行推理，但如果某次请求因新输入约束确需进入编译流程，初始化成本也会落到这次请求上。

```mermaid
flowchart TD
    A[原有预热与可选的 ACL 图捕获] --> B[恢复模型随机种子]
    B --> C{选择 Inductor 且模型编译有效}
    C -->|否| R[返回原有 CompilationTimes]
    C -->|是| D[触发本进程的 Inductor 惰性初始化]
    D --> E[尝试启动 JIT 编译监测]
    E -->|可用| R
    E -->|组件不可用| F[记录告警和异常原因]
    F --> R
```

#### 5.5.2　新增预热结束钩子

在恢复随机种子之后、构造 `CompilationTimes` 之前增加 `_inductor_track_warmup_tail()`。选择这一位置，是为了让正常预热先完成它本来会触发的初始化，并让后续监测聚焦于服务运行期间发生的意外编译。

| 步骤 | 输入和条件 | 行为与失败处理 |
|---|---|---|
| 检查适用性 | `compilation_config.backend == "inductor"` 且 `mode != CompilationMode.NONE` | 在已完成引擎配置的 Worker 中判断。默认编译器、eager 和关闭模型编译的 Breakable 场景跳过补充流程 |
| 触发一次性初始化 | 当前 Worker 的 `self.device` | 复用 vLLM 的 `trigger_inductor_lazy_init`。此处不再模拟一轮请求，也不清理磁盘缓存。初始化异常应按原异常传播 |
| 激活即时编译监测 | `observability_config.jit_monitor_mode` 及 `jit_monitor_verbose` | 调用上游 `jit_monitor.activate`。监测依赖不可用时告警并继续，保留模型执行能力 |
| 返回调用方 | 原有耗时字段 | 不改变返回对象结构。启动总耗时应单独观测，不能仅从某个子图的编译时间推断 |

异常处理范围只覆盖启用监测的操作。如果连设备初始化异常也被捕获并忽略，服务可能在尚未准备完成时报告就绪。反过来，监测组件与当前 Triton 版本不兼容时，没有必要让已经完成预热的模型退出。

#### 5.5.3　如何判断改造生效

用 M2 的重启场景验证。第一次启动生成产物后退出 Worker，保留同一配置和缓存，再启动新进程。第二次要分别检查三件事。

1. 先确认哪一层缓存复用了编译产物。默认关闭上层 AOT 句柄恢复时，进入 `compile_fx` 仍可命中 PyTorch 图缓存。应按实际缓存层取证，不能要求函数调用次数为零。
2. 在首个真实请求到达前，逐个检查各 rank 的 Worker 是否已通过新增钩子完成初始化。
3. 确认监测组件是否成功启动，并记录启动失败的原因。如果监测未能启动，即使没有收到即时编译事件，也无法判断运行期间是否发生了重新编译。

钩子不会扩大模型支持的形状范围，也不保证运行期间绝不生成新代码。超出 ACL 图捕获规格时，原有运行器仍可直接执行适用的编译结果。若子图本身缺少可执行范围，则要检查模型配置和范围分派，不能靠关闭图捕获修复。

## 6　异常场景分析

### 6.1　配置冲突与图优化异常

启动检查需要在 Worker 编译首张子图前识别冲突。例如，`split_reductions=True` 会阻止启动。未知 Inductor 选项默认告警后移除，严格模式下则拒绝启动。配置通过后，图优化阶段还需要区分以下情况。

| 情况 | 设计处理 | 判断边界 |
|---|---|---|
| 用户关闭了融合依赖的自定义算子 | 提示相关模式可能失效，保留仍能匹配的纯张量规则 | 配置检查只能提示风险，最终以图中是否存在目标节点为准 |
| 发现 Bernoulli 类随机节点 | 在图优化入口告警，要求单独确认捕获后的随机语义 | 设备编译器的禁用标记未必传递给 ACL 图运行器。告警本身不会阻止重放重复使用已记录的随机状态 |
| 管理器和配置键不匹配 | 视为配置实现错误，在接口测试中阻止该组合进入发布 | 不能通过忽略错误键悄悄放弃整套平台优化 |

### 6.2　运行异常与恢复方式

| 现象 | 首先检查 | 设计上的应对 |
|---|---|---|
| 请求了 Inductor 却没有编译 | 有效 mode、Breakable、`TORCH_COMPILE_DISABLE`、缓存恢复 | 同时暴露配置来源和实际调用，区分禁用与命中 |
| 编译成功但融合没有发生 | 自定义算子基础模式、分解时机、目标图及使用者数量 | 保留等价原图，不强制替换 |
| 只有重放时出现偏差 | 输入缓冲区、图规格、跨子图写入顺序 | 先关闭捕获保留编译，缩小问题范围 |
| 只在更换版本后失败 | 设备私有入口、Pass 标识、编译缓存 | 按版本隔离缓存，重新核对接口 |
| 需要停用该能力 | 移除显式后端选择，重新启动干净 Worker | 恢复平台默认编译路径，避免复用进程级设备状态 |

优先稳定 `compile_fx` 和平台 Pass 接口。Standalone 编译、跨进程 AOT 产物、更多自动调优选项分别有不同的缓存和数值约束，建议独立评审。Breakable 模式下的函数级编译不应扩大本方案的模型捕获范围。

## 7　DFX 设计

### 7.1　关键日志与故障定位

当服务能正常生成文本却看不到预期的编译收益时，首先要确定 Worker 选择了哪个后端、目标子图是新编译还是从缓存加载，以及预热结束后是否仍在编译。

| 记录时机 | 复用的诊断信息 | 拟补充的信息与用途 |
|---|---|---|
| 引擎配置结束、Worker 首次激活 | 平台日志中的 `Inductor compile-backend track enabled` 表示已选择 Inductor | 各 Worker 首次激活时记录一次 rank、最终 `mode`、`cudagraph_mode` 和 `TORCHINDUCTOR_NPU_BACKEND`，便于识别父进程和子进程配置不一致 |
| 编译或加载子图 | 用 `[backbone] Compiling a graph for compile range` 定位主干编译范围 | 用 rank、子图编号、形状范围关联编译开始和结束。失败时保留异常栈及失败阶段，区分加载、图优化和代码生成错误 |
| 预热结束 | 沿用 `jit_monitor_mode` 与 `jit_monitor_verbose` 控制运行期即时编译监测。监测启动失败时输出 `JIT monitor unavailable` 并继续服务 | 在 Worker 就绪日志中区分监测已启用、配置关闭和启动失败。设备初始化失败则上抛异常，阻止该 Worker 就绪 |

### 7.2　编译耗时与缓存打点

拟在各 Worker 预热结束时通过结构化日志上报一次汇总。计时从提交子图到取得可执行对象，单位为毫秒，包含查找和加载缓存的时间。分别统计上层直接加载次数、进入 `compile_fx` 的次数和失败次数。只有下层明确报告图缓存命中时才计入该层命中数，无法取得时标记为未知。这样即使重启后再次进入 `compile_fx`，也能判断时间花在加载还是重新生成代码上。

在线阶段复用 JIT 监测定位预热后的编译事件。只在事件发生时补充 rank、时间和可获得的形状信息，避免每个解码步都打印日志。

### 7.3　调试产物与问题复现

排查某条融合规则未生效时，设置 `compilation_config.debug_dump_path`。平台在用户未设置 `TORCH_COMPILE_DEBUG` 时将其置为 `1`。确认实际开关后，到对应 Worker 的编译缓存 `inductor_cache/` 下查找本次生成的 `output_code.py` 等产物。若本轮直接复用了旧产物，应追溯原编译记录，不能仅依据没有新文件判定编译失败。

以专家乘加为例，先对照规则匹配次数和优化前后的 FX 图，再用生成代码中的内核名关联请求期间的设备时间线。若只有图重放出现异常，保持 Inductor 开启并关闭捕获，用同一批输入复查。日常日志只保留配置、形状和标识信息，详细图与代码仅在调试时导出。

## 8　测试设计

### 8.1　平台配置与图优化单元测试

- 切换默认后端与 Inductor，检查管理器和配置键是否成对切换。仅关闭图捕获时保留模型编译，强制 Eager 或启用 Breakable 时关闭模型编译。覆盖模型自动选择、用户算子排除项和 `split_reductions=True` 被拒绝的情况。
- 用专家乘加、Q/K 归一化与 RoPE、动态量化视图及整数索引转换构造小图，分别验证规则开启、关闭和不满足匹配条件时的图结构与输出。改变专家缩放系数后，旧规则的缓存标识应失效。
- 检查 RoPE 的输出拥有独立存储，LoRA 写入能从原缓冲区读取。分别模拟设备初始化失败和 JIT 监测不可用，验证前者阻止就绪，后者告警后继续。

### 8.2　模型编译与推理集成测试

分别用平台默认后端和 Inductor 启动服务，各提交 6 条请求并确认正常返回。默认组应沿用 `AscendCompiler`。编译组首次启动应有模型主干编译记录，在请求期间能从设备时间线找到主干生成的 Triton 内核。同配置重启后检查各 Worker 复用子图并完成设备初始化。

再将解码批次从 8 条减到 7 条，两步重放同一份 8 行设备图。第二步只返回剩余 7 条请求的结果，填充行不得更新有效请求的缓存。

### 8.3　端到端精度与性能

精度基准采用相同权重的 Eager 组，性能基准采用平台默认编译组。每个模型用相同的 8 条输入生成两轮，逐个比较 16 对输出的 token ID，记录首个分歧位置。两组输出长度须相同，首个 token 的 ID 须一致，对数概率绝对差不超过 0.0689。后续位置允许选出不同 token，但基准组选中的 token 必须在编译组前 20 个候选内，且两组对该 token 的对数概率绝对差不超过 0.1378。

分别完成 MMLU 全部 14,042 题和 GSM8K 全部 1,319 题。每项答对数至少为基准组的 95%，两项独立判定。

用 Qwen3-0.6B、Qwen3.5-0.8B、Qwen3-8B、Qwen3.8-27B 和 Qwen3.6-35B-A3B 的相应 BF16 或 W8A8 配置运行 ShareGPT 对话负载。另用 27B 和 35B-A3B 测试 8192 token 长输入，27B W8A8 分别比较单卡和双卡部署。

每档负载做三轮成对测量。以编译组除以性能基准组，要求吞吐量比值 ≥ 0.95，平均首 token 延迟（TTFT）比值 ≤ 1.10，平均每个后续 token 耗时（TPOT）比值 ≤ 1.05。至少两轮同时达标，且三个比值各自的中位数均达标。
