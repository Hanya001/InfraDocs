# 附录 B 图例

本篇各章的结构图用 Mermaid 绘制。图里的颜色表示一段代码或一个部件归谁所有，线型区分编译期的数据流和运行时的调用流，节点的形状区分模块、判断、存储和出入口。本附录说明这些约定，读图时对照使用。

## 颜色表示代码的归属

| 颜色 | class 名 | 含义 |
|---|---|---|
| 蓝 `#3B82F6` | `vllm` | vLLM 自身的代码 |
| 橙 `#F59E0B` | `torch` | torch、Inductor、Dynamo 这些上游代码 |
| 绿 `#10B981` | `artifact` | 编译产物、缓存、生成的代码 |
| 灰 `#6B7280` | `ext` | 外部系统：CUDA、NCCL、文件系统 |
| 红 `#EF4444` | `danger` | monkey-patch、危险点、陷阱 |

每个图的源码开头用 `classDef` 声明这五种样式，每行依次写出填充色、边框色和文字色；然后用 `:::类名` 或 `class 节点 类名` 把样式赋给节点：

```text
classDef vllm fill:#DBEAFE,stroke:#3B82F6,color:#1E3A8A
classDef torch fill:#FEF3C7,stroke:#F59E0B,color:#78350F
classDef artifact fill:#D1FAE5,stroke:#10B981,color:#064E3B
classDef ext fill:#E5E7EB,stroke:#6B7280,color:#374151
classDef danger fill:#FEE2E2,stroke:#EF4444,color:#7F1D1D
```

## 线型区分编译期与运行时

| 线型 | 语法 | 含义 |
|---|---|---|
| 实线 | `-->` | 编译期的数据流，即一个步骤的产物传给下一个步骤 |
| 虚线 | `-.->` | 运行时的调用流 |
| 粗线 | `==>` | 所在这一章主要讲解的路径 |

## 节点形状

| 形状 | 语法 | 含义 |
|---|---|---|
| 矩形 | `A[ ]` | 模块、类、函数 |
| 菱形 | `A{ }` | 判断或分支 |
| 圆柱 | `A[( )]` | 缓存或存储 |
| 体育场形（两端是半圆的长条） | `A([ ])` | 入口或出口 |

## 图的类型

| 图型 | 用来表达 |
|---|---|
| `flowchart` | 架构、分层、数据流。表示分层的图从上到下排（`TB`），表示流水线的图从左到右排（`LR`） |
| `sequenceDiagram` | 有明确参与方的控制流 |
| `classDiagram` | 核心类之间的关系 |
| `stateDiagram-v2` | 生命周期和状态迁移，例如从捕获到重放、缓存命中、区间匹配 |

## 读图示例

下面这张图取自[第 5 章](05-Dynamo前端与一次捕获.md)，比较原生 `torch.compile` 与 vLLM 对 guards 的处理，图里用到了上面的大部分约定。

```mermaid
flowchart LR
    classDef vllm fill:#DBEAFE,stroke:#3B82F6,color:#1E3A8A
    classDef torch fill:#FEF3C7,stroke:#F59E0B,color:#78350F
    classDef artifact fill:#D1FAE5,stroke:#10B981,color:#064E3B
    classDef ext fill:#E5E7EB,stroke:#6B7280,color:#374151
    classDef danger fill:#FEE2E2,stroke:#EF4444,color:#7F1D1D

    subgraph NAT[原生 torch.compile]
        A[每次调用] -.-> G{逐条评估 guards}
        G -.->|全部成立| C[复用编译产物]
        G -.->|任一失败| R[重新 trace 并重新编译]
        R -.-> D1[服务期出现秒级卡顿<br/>次数超过上限后退回 eager]
    end

    subgraph VLM[vLLM TorchCompileWithNoGuardsWrapper]
        V([首次调用时编译一次]) ==> S[skip_all_guards_unsafe<br/>guards 全部丢弃]
        S --> Z[(唯一的编译产物)]
        N2[后续每次调用] -.->|不评估 不判断| Z
        S -.-> H[替换字节码<br/>或 fail_on_recompile 断言]
    end

    class A,G,C,R,D1 torch
    class D1 danger
    class V,S,Z,N2,H vllm
    class Z artifact
```

图分左右两部分。左半部分是原生 `torch.compile` 的做法，节点是橙色，表示这是 torch 上游的代码。菱形节点“逐条评估 guards”是一个判断：每次调用都要把 guards 逐条求值，这是运行时每一步都发生的调用，所以连线用虚线。guards 全部成立就复用编译产物，任何一条失败就重新 trace 并重新编译。这样做的后果标在红色的节点上：服务期出现秒级的卡顿，重编译次数超过上限后退回 eager。

右半部分是 vLLM 的包装器 `TorchCompileWithNoGuardsWrapper`，节点是蓝色，表示这是 vLLM 自己的代码。这里的粗线是第 5 章的主要路径：首次调用时编译一次，然后用 `skip_all_guards_unsafe` 把 guards 全部丢弃。实线表示编译期的数据流，这次编译产出唯一的编译产物，它用绿色的圆柱表示。从“后续每次调用”指向编译产物的虚线表示运行时的使用关系：每次调用直接执行编译产物，不评估任何 guard。另一条虚线指向替换字节码和 `fail_on_recompile` 断言这两种手段，它们保证第二次 trace 不会发生。入口“首次调用时编译一次”用体育场形，判断“逐条评估 guards”用菱形，编译产物用圆柱。
