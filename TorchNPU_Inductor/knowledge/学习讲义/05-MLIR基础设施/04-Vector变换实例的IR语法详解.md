# 04 Vector 变换实例的 IR 语法详解

第 03 章以 matmul 的 `@dot` 为例，给出了向量化、展开、去掉单位维度、Hoisting、lowering 五步前后 matmul 的 IR，重点讲每一步变换做了什么、为什么要做。这一章读这五份 IR 本身：每个操作的语法是什么，操作数、属性和类型后缀各表示什么，每一行在做什么。各步变换的原理见 [03-Vector-Dialect与Patterns](03-Vector-Dialect与Patterns.md)，本章在每一部分开头只用几句话交代这一步的位置。

例子沿用第 03 章的 matmul。入口函数在 `mhlo.dot` 之后减去一个同形状的张量；分块之后要计算的是一个 4x4 的输出子块，它沿长度为 256 的规约维度循环累加，循环之后再做一次减法。这一章把被减去的张量称为 bias，把这次减法称为残差减法，IR 片段的注释也用这两个叫法。片段有两种写法：一种是取自 `iree-compile` 输出的 MLIR 行，较长的行折成了几行；另一种是逐段拆解时为了看清结构用的示意写法，它省略方言前缀、属性或类型后缀，有时用 `→` 代替操作数与结果类型之间的写法。每一步完整的 IR 在第 03 章对应的小节里；每经过一步，操作的编号都会变，各节里的编号以那一步的 IR 为准。

## 五步 lowering 的演进路线

以 `C = A @ B - bias` 为例，其中矩阵乘法作用在一个 4x4 的子块上，后面跟着残差减法。从 `linalg.matmul` 到硬件可执行的指令，IR 依次经过下面五步，右侧是本章对应的各节。

```text
linalg.matmul / linalg.generic        ← 第 03 章的起点
         │
         │ Step 1: Vectorization（向量化）
         ▼
vector<4x4xf32> 上的 vector.contract  ← 向量化之后的 IR
         │
         │ Step 2: Unrolling（展开）
         ▼
vector<1x1> × vector<1x4> 的 contract ← 展开之后的 IR
         │
         │ Step 3: Cast Away Unit Dims（清理单位维度）
         ▼
vector<4xf32> 一维向量上的操作        ← 去掉单位维度之后的 IR
         │
         │ Step 4: Hoisting（外提）
         ▼
循环携带变量从张量变为向量            ← Hoisting 之后的 IR
         │
         │ Step 5: Lowering
         ▼
extract + splat + fma 硬件指令级      ← lowering 之后的 IR
```

五步的每一步只处理一个问题：

| 步骤 | 这一步决定的事情 |
|---|---|
| 向量化 | 操作对象用哪种抽象表示：从张量换成向量 |
| 展开 | 向量多大：从高维向量换成低维向量 |
| 去掉单位维度 | 向量有几维：从多维换成一维 |
| Hoisting | 数据放在哪里：从内存换到寄存器 |
| lowering | 用什么指令：从抽象操作换成硬件指令 |

这样分步进行，依据的是三条设计原则。

渐进式 lowering（progressive lowering）：从 `linalg.matmul` 到硬件指令的转换不在一次变换里完成，而是分成几步，每一步只做一件事。这样每一步的变换都简单，正确性容易保证，也可以单独验证和重新组合。代价是 IR 在中间步骤不断膨胀；这些膨胀的 IR 只是中间产物，最后会被规范化（canonicalization）和死代码消除（dead code elimination）清理。

关注点分离（separation of concerns）：每一步解决一个层次的问题，也就是上表列出的五件事。

机械化变换（mechanical transforms）：每一步的 pattern 都是最小化的替换，把一个操作换成一个或少数几个操作，不需要复杂的分析，也不需要启发式算法，因此容易实现、测试和维护。

## 向量化之后的 IR

向量化是五步中的第一步，它把子块上的 `linalg`、`tensor`、`memref` 操作换成 `vector` 操作：用 `vector.transfer_read` 把张量子块读成向量，用 `vector`、`arith`、`math` 操作做计算，再用 `vector.transfer_write` 把结果写回张量。后面四步处理的都是 `vector` 类型的值，所以这一步必须最先做。向量化之前，IR 只描述张量之间的计算关系，不涉及数据放在哪里、用什么指令执行。张量是编程模型层的抽象：数量不受限制，允许动态维度，不指定布局；向量是寄存器和 SIMD 层的抽象：数量有限，维度是静态的，对应的硬件寄存器宽度固定、排布确定。

向量化 pattern 的来源见第 03 章「向量化 pattern 的来源」一节，这里只补充实现上的一个细节。linalg 的 named op 只是 `linalg.generic` 之上的语法糖，所以能用统一的 `LinalgVectorizationPattern` 处理（convolution 是特例，见第 03 章）。这个 pattern 分析 `linalg.generic` 的 region 内容，识别出计算模式，例如 region 里是 `mulf` 加 `addf` 就是乘加累加，然后生成对应的 `vector.contract`。`vector.transfer_read` 和 `vector.transfer_write` 负责在张量和向量之间搬运数据，有了这两个操作，向量化本身就成一个机械化的过程：读张量，做向量操作，写回张量。

### 整体结构

这一段 IR 做的事情用 Python 写出来是：

```python
# C[i,j] = A[i,:] @ B[:,j]   (4x4 结果块, A 是 4x256, B 是 256x4)
# C = C - bias
C_tile = zeros(4, 4)
for k in range(0, 256, 4):
    a_slice = A[0:4, k:k+4]       # 4x4 块
    b_slice = B[k:k+4, 0:4]       # 4x4 块
    C_tile += a_slice @ b_slice    # 矩阵乘累加
result = C_tile - bias_tile        # 残差减法
```

`A` 是 `4x256` 的子块，`B` 是 `256x4` 的子块。循环沿 `k` 每次前进 4，各取出 `A`、`B` 的一个 4x4 子块做矩阵乘法，累加到 `C_tile` 上；循环结束后减去 `bias_tile`。下面按数据流顺序讲这段 IR 里出现的每个操作。

### `tensor.extract_slice`：从张量中取出子张量

语法：

```mlir
%result = tensor.extract_slice %source[<offsets>] [<sizes>] [<strides>]
    : tensor<...> to tensor<...>
```

在这段 IR 里出现的位置：

```mlir
%14 = tensor.extract_slice ...                                    // bias 切片
%15 = tensor.extract_slice %arg5...                               // 输出切片
%17 = tensor.extract_slice ...                                    // A 矩阵切片
%18 = tensor.extract_slice ...                                    // B 矩阵切片
%25 = tensor.extract_slice %17[0, %arg6] [4, 4] [1, 1]           // 循环内 A 子块
       : tensor<4x256xf32> to tensor<4x4xf32>
%26 = tensor.extract_slice %18[%arg6, 0] [4, 4] [1, 1]           // 循环内 B 子块
       : tensor<256x4xf32> to tensor<4x4xf32>
```

`%14` 是 bias 的切片，`%15` 是输出的切片，`%17` 和 `%18` 是矩阵 `A`、`B` 的切片，这四个都在循环之前；`%25` 和 `%26` 是循环内从 `%17`、`%18` 中取出的两个子块。

| 参数 | 含义 |
|---|---|
| `%source` | 源张量 |
| `[offsets]` | 每个维度的起始偏移（支持动态值，如 `%arg6`） |
| `[sizes]` | 每个维度切出的尺寸 |
| `[strides]` | 每个维度的步幅（`[1,1]` = 连续访问） |
| `: tensor<...> to tensor<...>` | 源类型和结果类型 |

`tensor.extract_slice` 从源张量中提取一个子张量（sub-tensor）。它是纯函数式的：不修改源张量，而是返回一个新的 SSA 值。它不搬运数据，只描述一个视图，和 numpy 的 slice view 类似；分块之后得到各个子块，靠的就是这个操作。

以循环内的 `%25` 为例：

```mlir
%25 = tensor.extract_slice %17[0, %arg6] [4, 4] [1, 1]
    : tensor<4x256xf32> to tensor<4x4xf32>
```

源 `%17` 是 `4x256` 的张量。偏移 `[0, %arg6]` 表示第 0 维从 0 开始，第 1 维从 `%arg6` 开始；`%arg6` 是循环变量，可见偏移可以取动态值。尺寸 `[4, 4]` 表示切出一个 `4x4` 的块。步幅 `[1, 1]` 表示沿每个维度连续访问。结果是 `tensor<4x4xf32>`，相当于 Python 里的 `A[0:4, k:k+4]`。

`tensor.extract_slice` 定义在 `llvm-project/mlir/include/mlir/Dialect/Tensor/IR/TensorOps.td`（`Tensor_ExtractSliceOp`）。

### `vector.transfer_write`：把向量写入张量或 memref

语法：

```mlir
%result = vector.transfer_write %vector, %dest[%indices...]
    {in_bounds = [...]}
    : vector<...>, tensor<...>      // 或 memref<...>
```

出现的位置有三处：

```mlir
// 初始化输出为 0
%16 = vector.transfer_write %cst, %15[%c0, %c0]
    {in_bounds = [true, true]}
    : vector<4x4xf32>, tensor<4x4xf32>

// 循环内写回累加结果
%31 = vector.transfer_write %30, %arg7[%c0, %c0]
    {in_bounds = [true, true]}
    : vector<4x4xf32>, tensor<4x4xf32>

// 写回减法结果
%23 = vector.transfer_write %22, %19[%c0, %c0]
    {in_bounds = [true, true]}
    : vector<4x4xf32>, tensor<4x4xf32>
```

第一处把输出初始化为 0，第二处在循环内写回累加结果，第三处写回减法的结果。

| 参数 | 含义 |
|---|---|
| `%vector` | 要写入的向量值 |
| `%dest` | 目标张量/memref |
| `[%indices]` | 写入起始位置的索引 |
| `in_bounds` | 每个向量维度是否保证不越界 |
| `: vector<...>, tensor<...>` | 向量类型和目标类型 |

`vector.transfer_write` 把一个向量写入张量或 memref 中从 `indices` 开始的位置。目标是 `tensor` 时，它返回一个新的张量 SSA 值，是函数式语义；目标是 `memref` 时，它原地写入。`in_bounds = [true, true]` 告诉编译器这次写入一定不会越界，编译器据此可以生成更高效的代码，不需要生成检查越界的分支。

以 `%16` 为例：

```mlir
%16 = vector.transfer_write %cst, %15[%c0, %c0]
    {in_bounds = [true, true]}
    : vector<4x4xf32>, tensor<4x4xf32>
```

`%cst` 是 `vector<4x4xf32>` 的零向量，它被写入 `%15`（`tensor<4x4xf32>`）中从 `[0, 0]` 开始的位置。向量的大小（4x4）等于张量的大小（4x4），再加上 `in_bounds = true`，所以这是一次完整的覆盖写入，结果 `%16` 是一个全零的 `tensor<4x4xf32>`。这个操作相当于 memset 或 fill 的向量版本，这里用它把输出子块初始化为 0。

`vector.transfer_write` 定义在 `llvm-project/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td`（`Vector_TransferWriteOp`）。

### `scf.for` 与 `iter_args`：带循环携带变量的循环

语法：

```mlir
%result = scf.for %iv = %lb to %ub step %step
    iter_args(%iter_name = %init_val) -> (result_type) {
  ... 循环体 ...
  scf.yield %next_val : type
}
```

出现的位置：

```mlir
%19 = scf.for %arg6 = %c0 to %c256 step %c4
    iter_args(%arg7 = %16) -> (tensor<4x4xf32>) {
  ...
  scf.yield %31 : tensor<4x4xf32>
}
```

| 参数 | 含义 |
|---|---|
| `%arg6` | 循环变量（induction variable），从 `%c0` 到 `%c256`，步长 `%c4` |
| `%c0` | 下界（lower bound）= 0 |
| `%c256` | 上界（upper bound）= 256（不含） |
| `%c4` | 步长（step）= 4 |
| `iter_args(%arg7 = %16)` | 循环携带变量：名字 `%arg7`，初始值 `%16`（全零的 4×4 张量） |
| `-> (tensor<4x4xf32>)` | 循环结果类型 |

理解这段 IR 的关键是 `iter_args`。它是循环携带变量（loop-carried variable）机制，语义类似函数式编程里的 `fold`：

```text
%result = fold(%init, lambda(%iter, %prev): body(%iter, %prev))
```

循环变量 `%arg6` 从 0 开始，每次加 4，到 256 为止，共迭代 64 次（0, 4, 8, ..., 252）。每次迭代里，`%arg7` 是上一次迭代 `scf.yield` 出来的值，第一次是 `%16`。循环体执行完之后，`scf.yield` 把新值传给下一次迭代；循环结束时，`%19` 的值是最后一次 yield 的值。各次迭代中两个变量的取值如下：

```text
迭代 0:  %arg6 = 0,   %arg7 = %16 (初始值，全零)
迭代 1:  %arg6 = 4,   %arg7 = %31 (上一次 yield 的值)
迭代 2:  %arg6 = 8,   %arg7 = %31 (上一次 yield 的值)
...
迭代 63: %arg6 = 252, %arg7 = %31 (上一次 yield 的值)
最终:    %19 = %31 (最后一次 yield 的值)
```

在这段 IR 里，`%arg7` 跨迭代传递累加结果张量。每次迭代做一次 4x4 的矩阵乘法并累加到 `%arg7` 上，循环结束后 `%19` 就是完整的矩阵乘法结果。等价的 Python 写法是：

```python
result = zeros(4, 4)         # %16
for k in range(0, 256, 4):   # scf.for %arg6 = 0 to 256 step 4
    result = body(k, result)  # 每次迭代更新 result
# %19 = result (循环结束后的最终值)
```

`scf.for` 定义在 `llvm-project/mlir/include/mlir/Dialect/SCF/IR/SCFOps.td`（`ForOp`）。

### `vector.transfer_read`：从张量或 memref 中读取向量

语法：

```mlir
%vector = vector.transfer_read %source[%indices...], %padding
    {in_bounds = [...]}
    : tensor<...>, vector<...>      // 或 memref<...>, vector<...>
```

出现的位置：

```mlir
// 读取 A 子块到向量
%27 = vector.transfer_read %25[%c0, %c0], %cst_0
    {in_bounds = [true, true]}
    : tensor<4x4xf32>, vector<4x4xf32>

// 读取 B 子块到向量
%28 = vector.transfer_read %26[%c0, %c0], %cst_0
    {in_bounds = [true, true]}
    : tensor<4x4xf32>, vector<4x4xf32>

// 读取当前累加结果到向量
%29 = vector.transfer_read %arg7[%c0, %c0], %cst_0
    {in_bounds = [true, true]}
    : tensor<4x4xf32>, vector<4x4xf32>

// 循环后读取 bias 和结果
%20 = vector.transfer_read %14[%c0, %c0], %cst_0 {in_bounds = [true, true]}
    : tensor<4x4xf32>, vector<4x4xf32>
%21 = vector.transfer_read %19[%c0, %c0], %cst_0 {in_bounds = [true, true]}
    : tensor<4x4xf32>, vector<4x4xf32>
```

五处分别是：`%27` 从 `%25` 读入左矩阵的子块，`%28` 从 `%26` 读入右矩阵的子块，`%29` 从 `%arg7` 读入当前的累加结果，这三个在循环内；`%20` 和 `%21` 在循环之后，分别从 `%14`（bias）和 `%19`（矩阵乘法的结果）读入。

| 参数 | 含义 |
|---|---|
| `%source` | 源张量/memref |
| `[%indices]` | 读取起始位置的索引 |
| `%padding` | 越界时使用的填充值（这里是 `%cst_0`，即 0.0） |
| `in_bounds` | 每个向量维度是否保证不越界 |
| `: tensor<...>, vector<...>` | 源类型和结果向量类型 |

`vector.transfer_read` 从源张量或 memref 中由 `indices` 指定的位置开始，读取一个与结果向量同形状的块，放进向量。

以 `%27` 为例：

```mlir
%27 = vector.transfer_read %25[%c0, %c0], %cst_0
    {in_bounds = [true, true]}
    : tensor<4x4xf32>, vector<4x4xf32>
```

`%25` 是 `tensor<4x4xf32>`，即 `A` 的一个子块。从 `[0, 0]` 位置开始读取，结果是一个 `vector<4x4xf32>`，也就是把整个 4x4 张量读进 4x4 向量。`in_bounds = [true, true]` 保证不越界，所以不需要边界检查。`%cst_0` 是越界时使用的填充值 0.0；因为已经保证不越界，这个值实际上用不到。这个操作把张量数据加载到 SIMD 向量寄存器中，相当于把 `tensor<4x4xf32>` 的全部 16 个浮点数加载到一个 `vector<4x4xf32>` 里。

`vector.transfer_read` 定义在 `llvm-project/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td`（`Vector_TransferReadOp`）。

### `vector.contract`：向量层的矩阵乘法

语法：

```mlir
%result = vector.contract {
    indexing_maps = [ <lhs_map>, <rhs_map>, <acc_map> ],
    iterator_types = [ "parallel" | "reduction", ... ],
    kind = #vector.kind<add>
} %lhs, %rhs, %acc
    : vector<...>, vector<...> into vector<...>
```

出现的位置：

```mlir
%30 = vector.contract {
    indexing_maps = [
        affine_map<(d0, d1, d2) -> (d0, d2)>,     // lhs (A) map
        affine_map<(d0, d1, d2) -> (d2, d1)>,     // rhs (B) map
        affine_map<(d0, d1, d2) -> (d0, d1)>      // acc (C) map
    ],
    iterator_types = ["parallel", "parallel", "reduction"],
    kind = #vector.kind<add>
} %27, %28, %29 : vector<4x4xf32>, vector<4x4xf32> into vector<4x4xf32>
```

| 参数 | 含义 |
|---|---|
| `%lhs` (`%27`) | 左操作数向量 `vector<4x4xf32>` |
| `%rhs` (`%28`) | 右操作数向量 `vector<4x4xf32>` |
| `%acc` (`%29`) | 累加器向量 `vector<4x4xf32>` |
| `indexing_maps` | 三个仿射映射，和 `linalg.generic` 的含义完全一致 |
| `iterator_types` | 循环维度类型，和 `linalg.generic` 的含义完全一致 |
| `kind = #vector.kind<add>` | 规约操作的类型：加法 |

逐行看这个操作。花括号里是三个属性：`indexing_maps` 是三个 `affine_map`，依次给出左操作数、右操作数和累加器的访问模式；`iterator_types` 说明三个迭代维度各自的类型；`kind` 说明规约用的是加法。花括号后面是三个操作数 `%27`、`%28`、`%29`。类型后缀写出前两个操作数的类型，`into` 之后是结果类型；累加器 `%29` 的类型与结果类型相同。

`indexing_maps` 的读法和 `linalg.generic` 一样：

```text
迭代空间：(d0, d1, d2)

lhs (A) map: (d0, d1, d2) -> (d0, d2)
    → A 在维度 d0 和 d2 上变化

rhs (B) map: (d0, d1, d2) -> (d2, d1)
    → B 在维度 d2 和 d1 上变化

acc (C) map: (d0, d1, d2) -> (d0, d1)
    → C 在维度 d0 和 d1 上变化
```

再结合 `iterator_types = ["parallel", "parallel", "reduction"]`：`d0` 是 parallel 维度，对应输出的第 0 维，也就是矩阵的行；`d1` 是 parallel 维度，对应输出的第 1 维，也就是矩阵的列；`d2` 是 reduction 维度，在这个维度上做内积累加。所以这个操作计算的是：

```text
C[d0, d1] += Σ_{d2} A[d0, d2] * B[d2, d1]
```

这正是标准的矩阵乘法公式。

对 `vector<4x4xf32>` 的输入，这个操作执行一次 4x4 乘 4x4 的矩阵乘法，结果加上累加器 `%29`，返回 `vector<4x4xf32>`。等价的写法是：

```python
# %30 = %27 @ %28 + %29  (矩阵乘法 + 累加)
C = A @ B + acc
```

`vector.contract` 对应向量层级的 `linalg.generic`，两者的 `indexing_maps` 和 `iterator_types` 语义一致，只是操作对象从张量变成了向量。第 03 章已经指出，这里的三个 `indexing_maps` 和 `linalg.matmul` 的三个 indexing map 相同；MLIR 在不同的层级共用同一套结构化表示。

`vector.contract` 定义在 `llvm-project/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td`（`Vector_ContractionOp`）。

### `scf.yield`：循环体的返回值

语法：

```mlir
scf.yield %values... : types...
```

出现的位置：

```mlir
scf.yield %31 : tensor<4x4xf32>
```

`scf.yield` 是 `scf.for` 循环体的终止操作，它的含义取决于父操作。在 `scf.for` 中，yield 出来的值传给下一次迭代的 `iter_args`；如果当前是最后一次迭代，yield 的值就是 `scf.for` 的结果。在这里，`scf.yield %31` 把本次迭代算出的累加结果 `%31` 传给下一次迭代的 `%arg7`：

```text
iter_args(%arg7 = %16)     ← 初始值
  ↓
迭代 0: body → scf.yield %31  → %arg7 = %31 (迭代 1 的输入)
  ↓
迭代 1: body → scf.yield %31  → %arg7 = %31 (迭代 2 的输入)
  ↓
  ...
  ↓
迭代 63: body → scf.yield %31 → %19 = %31 (循环的最终结果)
```

`scf.yield` 定义在 `llvm-project/mlir/include/mlir/Dialect/SCF/IR/SCFOps.td`（`YieldOp`）。

### `arith.subf`：浮点减法

语法：

```mlir
%result = arith.subf %lhs, %rhs : type
```

出现的位置：

```mlir
%22 = arith.subf %21, %20 : vector<4x4xf32>
```

`arith.subf` 计算浮点减法 `%21 - %20`，结果类型与操作数类型相同。这里操作数的类型是 `vector<4x4xf32>`，所以是逐元素减法，向量中每一对对应的元素分别相减：

```text
# result = matmul_result - bias
%22 = %21 - %20   # 逐元素: result[i,j] = matmul_result[i,j] - bias[i,j]
```

`arith.subf` 定义在 `llvm-project/mlir/include/mlir/Dialect/Arith/IR/ArithOps.td`（`Arith_SubFOp`）。

### `tensor.insert_slice`：把子张量写回大张量

语法：

```mlir
%result = tensor.insert_slice %source into %dest[<offsets>] [<sizes>] [<strides>]
    : tensor<...> into tensor<...>
```

出现的位置：

```mlir
%24 = tensor.insert_slice %23 into %arg5...
```

`tensor.insert_slice` 是 `tensor.extract_slice` 的逆操作：把一个小张量写入大张量的指定位置，返回一个新的大张量。它也是函数式语义，不修改原来的张量：

```python
# 大张量 dest，把 source 填回去
dest_copy = dest.clone()
dest_copy[offset:offset+size] = source
return dest_copy
```

在这段 IR 里，它把计算完的 4x4 结果子块写回完整输出张量 `%arg5` 的对应位置。

`tensor.insert_slice` 定义在 `llvm-project/mlir/include/mlir/Dialect/Tensor/IR/TensorOps.td`（`Tensor_InsertSliceOp`）。

### `affine_map`：仿射映射属性

语法：

```mlir
affine_map<(dim_vars)[symbol_vars] -> (expressions)>
```

出现的位置：

```mlir
affine_map<(d0, d1, d2) -> (d0, d2)>    // lhs map
affine_map<(d0, d1, d2) -> (d2, d1)>    // rhs map
affine_map<(d0, d1, d2) -> (d0, d1)>    // acc map
```

`affine_map` 是一个从维度变量到仿射表达式的映射，语法里方括号中的部分是符号变量（symbol variable）。在 `vector.contract` 里，域 `(d0, d1, d2)` 是迭代空间的三个维度，映射的结果是访问对应操作数时用的索引。它和 `linalg.generic` 的 `indexing_maps` 语义一致，`vector.contract` 就是向量层级的 `linalg.generic`。

### 片段中的常量

片段里出现了几个常量。它们的定义在片段中被省略了，下面的含义是从用法推断出来的。

| 常量 | 含义 |
|---|---|
| `%c0` | 整数常量 0（索引用） |
| `%c4` | 整数常量 4（步长） |
| `%c256` | 整数常量 256（上界） |
| `%cst` | 浮点向量常量，类型 `vector<4x4xf32>`，值为全零 |
| `%cst_0` | 浮点标量常量 0.0（transfer_read 的 padding 值） |

### 完整的数据流

把这些操作按执行顺序串起来：

```text
%14 = extract_slice(bias)                    // 取出 bias tile
%15 = extract_slice(output)                  // 取出输出位置
%16 = transfer_write(零向量 → %15)           // 初始化为 0
%17 = extract_slice(A_full)                  // 取出 A 的完整 slice
%18 = extract_slice(B_full)                  // 取出 B 的完整 slice

%19 = scf.for %k = 0 to 256 step 4, iter_args(累加器 = %16):
  │
  ├── %25 = extract_slice(%17[0, k][4,4])   // A[0:4, k:k+4]
  ├── %26 = extract_slice(%18[k, 0][4,4])   // B[k:k+4, 0:4]
  ├── %27 = transfer_read(%25)              // 加载 A 子块到向量
  ├── %28 = transfer_read(%26)              // 加载 B 子块到向量
  ├── %29 = transfer_read(累加器)           // 加载当前累加值
  ├── %30 = contract(%27, %28, %29)         // C += A_tile @ B_tile
  ├── %31 = transfer_write(%30 → 累加器)    // 写回累加结果
  └── scf.yield %31                         // 传递给下一次迭代

%20 = transfer_read(%14)                     // 加载 bias
%21 = transfer_read(%19)                     // 加载矩阵乘结果
%22 = arith.subf(%21, %20)                   // 残差减法
%23 = transfer_write(%22 → %19)              // 写回
%24 = insert_slice(%23 into 输出张量)        // 放回大张量
```

这段 IR 里，每一行所在的层次和对应的操作如下表。

| 层次 | 操作 | 对应 op |
|---|---|---|
| 张量层级（tiling） | 切出子块 | `tensor.extract_slice` |
| 向量层级（vectorization） | 加载到向量寄存器 | `vector.transfer_read` |
| 向量层级（计算） | 矩阵乘累加 | `vector.contract` |
| 向量层级（写回） | 写回张量 | `vector.transfer_write` |
| 控制流 | k 维度循环 | `scf.for` + `iter_args` |
| 标量算术运算（`arith` 方言，对向量逐元素执行） | 减法 | `arith.subf` |
| 张量层级（写回） | 拼回大张量 | `tensor.insert_slice` |

## 展开之后的 IR

展开是第二步，它使用的 pattern 和控制方式见第 03 章「展开的 pattern 和控制方式」一节，这里说明展开后的 IR 为什么是这个样子。向量化得到的 `vector<4x4xf32>` 是一种虚拟向量，也就是与机器无关的抽象表示。硬件上没有 4x4 的二维向量寄存器，真实的向量寄存器是一维的，宽度固定，例如 x86 的 XMM 寄存器是 128 位，也就是 4 个 `f32`。不展开的话，`vector<4x4>` 上的 `vector.contract` 翻译不成任何硬件指令，后面的 lowering 就无法进行。

展开没有放在向量化阶段做，是因为向量化阶段并不知道目标硬件的向量宽度。向量化结果是与平台无关的中间表示，到展开时才通过 `UnrollVectorOptions` 的 `setNativeShapeFn()` 指定硬件原生尺寸（例如把 `vector.contract` 的 reduction 维度的展开尺寸设为 1，最后一个 parallel 维度设为 4），所以同一份向量化结果只要换一组展开参数就能适配不同的硬件，不需要重新向量化。

展开的做法是对每个 `vector` 操作按原生尺寸用 `vector.extract_strided_slice` 取出子向量，执行操作，再用 `vector.insert_strided_slice` 拼回原来的尺寸。这样，大的高维向量能存入小的低维寄存器，同时产生足够多的线性排列的向量指令来充分利用 SIMD/SIMT 流水线。展开之后，一个 `vector<4x4xf32>` 上的 `vector.contract` 变成 16 个 `vector<1x1xf32>` 乘 `vector<1x4xf32>` 的 `vector.contract`。这是把一个大问题分解成多个同构的小问题，每个小问题的规模与硬件原生向量的宽度相当，为后面映射到具体的硬件指令做准备。展开时产生的 `vector.extract_strided_slice` 和 `vector.insert_strided_slice` 是临时产物，后面的 canonicalization 会消除它们。

### 新出现的操作：`vector.extract_strided_slice`

语法：

```mlir
%result = vector.extract_strided_slice %source
    { offsets = [...], sizes = [...], strides = [...] }
    : vector<...> to vector<...>
```

`vector.extract_strided_slice` 定义在 `llvm-project/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td`（`Vector_ExtractStridedSliceOp`）。

| 参数 | 含义 |
|---|---|
| `%source` | 源向量 |
| `offsets` | 每个维度的起始偏移 |
| `sizes` | 每个维度切出的尺寸 |
| `strides` | 每个维度的步幅 |
| `: vector<...> to vector<...>` | 源向量类型和结果向量类型 |

`vector.extract_strided_slice` 从源向量中提取一个子向量切片，概念和 `tensor.extract_slice` 完全一致，只是操作对象从张量变成了向量。它是向量层级的切片，在 lowering 过程中的作用是把高维向量拆成低维向量，也就是展开。

这段 IR 里有两种用法。

第一种用法是从 `vector<4x4xf32>` 中切出 `vector<1x4xf32>`，即取一行：

```mlir
%16 = vector.extract_strided_slice %cst
    {offsets = [0, 0], sizes = [1, 4], strides = [1, 1]}
    : vector<4x4xf32> to vector<1x4xf32>
```

相当于 Python 的 `row0 = zero_matrix[0:1, 0:4]`，也就是从 4x4 的全零矩阵中切出第 0 行。

```mlir
%18 = vector.extract_strided_slice %cst
    {offsets = [1, 0], sizes = [1, 4], strides = [1, 1]}
    : vector<4x4xf32> to vector<1x4xf32>
```

相当于 `row1 = zero_matrix[1:2, 0:4]`，切出第 1 行。

第二种用法是从 `vector<1x4xf32>` 中切出 `vector<1x1xf32>`，即取一个元素：

```mlir
%58 = vector.extract_strided_slice %46
    {offsets = [0, 0], sizes = [1, 1], strides = [1, 1]}
    : vector<1x4xf32> to vector<1x1xf32>
```

相当于 `elem = row[0:1, 0:1]`，也就是从 1x4 向量中取出位置 `[0,0]` 的单个元素。

```mlir
%60 = vector.extract_strided_slice %46
    {offsets = [0, 1], sizes = [1, 1], strides = [1, 1]}
    : vector<1x4xf32> to vector<1x1xf32>
```

取出的是位置 `[0,1]` 的元素。

### 展开前后的对比

向量化之后的 IR 是这样的：

```text
一次 transfer_read 加载整个 4×4 tensor → vector<4x4xf32>
一次 vector.contract: vector<4x4xf32> × vector<4x4xf32> → vector<4x4xf32>
一次 transfer_write 写回整个 4×4 结果
```

展开之后变成：

```text
逐行 transfer_read 加载 tensor<4x4xf32> 的每一行 → vector<1x4xf32>（共 4 行）
逐个 extract_strided_slice 从 A 的行中取出单个元素 → vector<1x1xf32>
逐个 vector.contract: vector<1x1xf32> × vector<1x4xf32> → vector<1x4xf32>（共 16 次）
逐行 transfer_write 写回结果（共 4 行）
```

这就是向量展开（vector unrolling）：把 `vector<4x4xf32>` 上的操作拆成多个 `vector<1x4xf32>` 或 `vector<1x1xf32>` 上的操作，逐步靠近硬件能直接执行的粒度。

### 逐段拆解

#### 第 1 段：逐行把输出清零

```text
// 从 4×4 全零常量向量中，逐行切出 1×4 的行向量
%16 = extract_strided_slice %cst {offsets=[0,0], sizes=[1,4]} : vector<4x4xf32> → vector<1x4xf32>
%18 = extract_strided_slice %cst {offsets=[1,0], sizes=[1,4]} : vector<4x4xf32> → vector<1x4xf32>
%20 = extract_strided_slice %cst {offsets=[2,0], sizes=[1,4]} : vector<4x4xf32> → vector<1x4xf32>
%22 = extract_strided_slice %cst {offsets=[3,0], sizes=[1,4]} : vector<4x4xf32> → vector<1x4xf32>

// 逐行写入输出 tensor，用 iter_args 串联
%17 = transfer_write %16 → %15[%c0, %c0]    // 写第 0 行
%19 = transfer_write %18 → %17[%c1, %c0]    // 写第 1 行（基于 %17）
%21 = transfer_write %20 → %19[%c2, %c0]    // 写第 2 行（基于 %19）
%23 = transfer_write %22 → %21[%c3, %c0]    // 写第 3 行（基于 %21）
```

前四行从 4x4 的全零常量向量中逐行切出 1x4 的行向量，后四行逐行写入输出张量。每一次写入都以上一次写入的结果为基础，四次写入通过 SSA 值串在一起。等价的 Python 是 `output_tile = zeros(4, 4)`。向量化之后只用一次 `vector.transfer_write` 就写完了整个 `vector<4x4xf32>`，这里拆成了四次逐行写入。

#### 第 2 段：循环内的矩阵乘累加

循环结构没有变：`%arg6` 从 0 到 256，步长 4；`%arg7` 传递累加结果，初始值是 `%23`。

**2a：逐行读入 A、B 和累加器的当前行**

```text
// 从 A 的 4×4 tile 中逐行读取
%46 = transfer_read %44[%c0, %c0] → vector<1x4xf32>    // A 的第 0 行
%47 = transfer_read %44[%c1, %c0] → vector<1x4xf32>    // A 的第 1 行
%48 = transfer_read %44[%c2, %c0] → vector<1x4xf32>    // A 的第 2 行
%49 = transfer_read %44[%c3, %c0] → vector<1x4xf32>    // A 的第 3 行

// 从 B 的 4×4 tile 中逐行读取
%50 = transfer_read %45[%c0, %c0] → vector<1x4xf32>    // B 的第 0 行
%51 = transfer_read %45[%c1, %c0] → vector<1x4xf32>    // B 的第 1 行
%52 = transfer_read %45[%c2, %c0] → vector<1x4xf32>    // B 的第 2 行
%53 = transfer_read %45[%c3, %c0] → vector<1x4xf32>    // B 的第 3 行

// 从累加器中逐行读取
%54 = transfer_read %arg7[%c0, %c0] → vector<1x4xf32>  // C 的第 0 行
%55 = transfer_read %arg7[%c1, %c0] → vector<1x4xf32>  // C 的第 1 行
%56 = transfer_read %arg7[%c2, %c0] → vector<1x4xf32>  // C 的第 2 行
%57 = transfer_read %arg7[%c3, %c0] → vector<1x4xf32>  // C 的第 3 行
```

**2b：展开后的矩阵乘法，4 组 × 4 步 = 16 次 contract**

以输出的第 0 行（从 `%54` 到 `%65`）为例，追踪 4 步 contract：

```text
// 步骤 1: A[0,0] × B[0,:] + C[0,:]
%58 = extract_strided_slice %46 {offsets=[0,0], sizes=[1,1]}  // A[0,0] → vector<1x1xf32>
%59 = contract(%58, %50, %54)  // A[0,0] × B的整行0 + C的第0行

// 步骤 2: A[0,1] × B[1,:] + 上一步结果
%60 = extract_strided_slice %46 {offsets=[0,1], sizes=[1,1]}  // A[0,1]
%61 = contract(%60, %51, %59)  // A[0,1] × B的整行1 + 上一步结果

// 步骤 3: A[0,2] × B[2,:] + 上一步结果
%62 = extract_strided_slice %46 {offsets=[0,2], sizes=[1,1]}  // A[0,2]
%63 = contract(%62, %52, %61)  // A[0,2] × B的整行2 + 上一步结果

// 步骤 4: A[0,3] × B[3,:] + 上一步结果
%64 = extract_strided_slice %46 {offsets=[0,3], sizes=[1,1]}  // A[0,3]
%65 = contract(%64, %53, %63)  // A[0,3] × B的整行3 + 上一步结果
```

写成数学公式是：

```text
C[0,:] = C[0,:] + A[0,0]×B[0,:] + A[0,1]×B[1,:] + A[0,2]×B[2,:] + A[0,3]×B[3,:]
```

这也就是 `C[0,:] = C[0,:] + A[0,:] @ B`，即矩阵乘法第 0 行的完整计算。同样的模式再重复三遍：`%66` 到 `%73` 计算第 1 行，`%74` 到 `%81` 计算第 2 行，`%82` 到 `%89` 计算第 3 行。

每个 contract 的类型是这样写的：

```mlir
%59 = vector.contract {...} %58, %50, %54
    : vector<1x1xf32>, vector<1x4xf32> into vector<1x4xf32>
```

左操作数是 `vector<1x1xf32>`，即 `A` 的一个标量，标量在这里用 1x1 向量表示；右操作数是 `vector<1x4xf32>`，即 `B` 的一整行；累加器是 `vector<1x4xf32>`，即 `C` 的一整行；结果也是 `vector<1x4xf32>`，等于累加器加上标量乘以这一行。所以每个 contract 实际上是一次标量与向量的乘加（scalar-vector multiply-accumulate）。

**2c：逐行写回结果**

```text
%90 = transfer_write %65 → %arg7[%c0, %c0]    // 写第 0 行结果
%91 = transfer_write %73 → %90[%c1, %c0]      // 写第 1 行结果
%92 = transfer_write %81 → %91[%c2, %c0]      // 写第 2 行结果
%93 = transfer_write %89 → %92[%c3, %c0]      // 写第 3 行结果
scf.yield %93                                 // 传给下一次迭代
```

#### 第 3 段：循环后的残差减法

这一段同样按行展开：

```text
// 逐行读取 bias 和 matmul 结果
%27-%30 = transfer_read %14 的 4 行     // bias
%31-%34 = transfer_read %26 的 4 行     // matmul 结果

// 逐行做减法
%35 = arith.subf %31, %27 : vector<1x4xf32>    // result_row0 = matmul_row0 - bias_row0
%36 = arith.subf %32, %28 : vector<1x4xf32>    // result_row1 = matmul_row1 - bias_row1
%37 = arith.subf %33, %29 : vector<1x4xf32>
%38 = arith.subf %34, %30 : vector<1x4xf32>

// 逐行写回
%39-%42 = transfer_write 逐行写回
%43 = tensor.insert_slice 写回大张量
```

### 两版 IR 的对比

```text
上一版 (vectorization 后)                 这一版 (unrolling 后)
━━━━━━━━━━━━━━━━━━━━━                    ━━━━━━━━━━━━━━━━━━━━━
transfer_read 整个 4×4 tile              transfer_read 逐行 (1×4)
    → vector<4x4xf32>                       → vector<1x4xf32> × 4

一次 vector.contract                     extract_strided_slice 取标量
  vector<4x4> × vector<4x4>              → vector<1x1xf32>
  → vector<4x4>                          + 16 次 vector.contract
                                             vector<1x1> × vector<1x4>
                                             → vector<1x4>

transfer_write 整个 4×4                  transfer_write 逐行 (1×4)
```

一个 `vector<4x4xf32>` 上的 `vector.contract` 被展开成 16 个 `vector<1x1xf32>` 乘 `vector<1x4xf32>` 的 `vector.contract`。这是 vector 方言标准的渐进式 lowering 路径：高维的虚拟向量先拆成低维的操作，最后映射到硬件的 SIMD 指令。每经过一次 lowering，IR 的行数都会增加，但操作离硬件更近：硬件不会一次做完 4x4 的矩阵乘法，而是做标量乘向量的乘加。

## 去掉单位维度之后的 IR

去掉单位维度是第三步，所用的 pattern 见第 03 章「第三步：去掉高维向量中的单位维度」一节，这里说明这一步的 IR 为什么是这个样子。展开是按维度机械地切分的，它会保留原向量的维度结构：`vector<4x4xf32>` 沿第一维切成 4 份，得到 `vector<1x4xf32>`；沿第二维再切，得到 `vector<1x1xf32>`。这些 1 是切分的副产物，例如 `vector<1x4xf32>` 的第一维、`vector<1x1xf32>` 的两个维度。它们不携带维度信息，却会让后续的变换更复杂，留着它们有两个实际问题。第一，下一步 Hoisting 要把循环携带变量从张量变成向量，多维向量放在 `iter_args` 里传递，需要更多的拆开和装回的操作。第二，最终的 `vector.fma` 只能作用在一维向量上，`vector<1x4xf32>` 不能直接做 fma。这一步必须排在 Hoisting 之前：Hoisting 之后向量成为循环携带的值，循环就成了后续变换的边界，那时再去掉单位维度，就要写跨循环的 pattern。

这一步和展开分工明确：展开负责拆分，这一步负责去掉拆分留下的单位维度，让后续变换面对更简单的 IR，两步各自保持简单。实现上，`populateCastAwayVectorLeadingUnitDimPatterns()` 对每个 `vector` 操作的输入输出类型做模式匹配：如果某个维度静态为 1，就在操作前后插入 `vector.extract` 或 `vector.broadcast` 来剥离或者恢复这个维度。执行时下游的操作可能还没有更新，例如 `vector.contract` 仍然期望二维的输入，这时需要用 `vector.broadcast` 临时把 `vector<4xf32>` 变回 `vector<1x4xf32>`。和展开之后相比，这一版 IR 的变化就集中在这个新模式上。

### 新出现的操作：`vector.broadcast`

语法：

```mlir
%result = vector.broadcast %source : vector<...> to vector<...>
```

| 参数 | 含义 |
|---|---|
| `%source` | 源向量 |
| `: vector<...> to vector<...>` | 源类型和结果类型 |

`vector.broadcast` 把源向量的值广播（broadcast）到更高维的向量中，源里缺失的维度通过复制来填充。例如：

```mlir
%47 = vector.broadcast %46 : vector<4xf32> to vector<1x4xf32>
```

`%46` 是 `vector<4xf32>`，即含 4 个元素的一维向量，记作 `[b0, b1, b2, b3]`；结果是 `vector<1x4xf32>`，即 1x4 的二维向量。广播的做法是在前面加一个维度，得到 `[[b0, b1, b2, b3]]`。等价的 Python 是 `np.broadcast_to(row, (1, 4))` 或 `row[np.newaxis, :]`。

这一版 IR 里需要 broadcast，是因为读入右矩阵的方式变了。展开之后，右矩阵 `B` 的每一行被读成 `vector<1x4xf32>`：

```text
上一版: transfer_read → vector<1x4xf32>    // 直接得到二维向量
```

这一版的 `vector.transfer_read` 去掉了多余的单位维度，读成一维的 `vector<4xf32>`：

```text
这一版: transfer_read → vector<4xf32>       // 一维向量
```

但下游的 `vector.contract` 仍然要求右操作数的类型是 `vector<1x4xf32>`，因为 contract 的 indexing map 还没有更新，所以要用 `vector.broadcast` 把 `vector<4xf32>` 变回 `vector<1x4xf32>`。这是一种过渡状态：后面的 lowering 步骤会进一步去掉 `vector<1x4xf32>` 中的单位维度，最终所有向量都是一维的。

### 去掉单位维度前后的对比

展开之后的 IR 是：

```text
transfer_read  → vector<1x4xf32>         // 二维向量，第一维是 1
extract_strided_slice → vector<1x1xf32>  // 二维标量
contract: vector<1x1> × vector<1x4> → vector<1x4>
```

这一版变成：

```text
transfer_read  → vector<4xf32>                    // 一维！去掉了单位维度
broadcast      → vector<1x4xf32>                   // 暂时升回二维给 contract 用
extract_strided_slice → vector<1xf32>             // 一维标量
contract: vector<1> × vector<1x4> → vector<4>     // 混合维度
```

这就是第 03 章所说的清理高维向量：`populateCastAwayVectorLeadingUnitDimPatterns()` 去掉 `vector<1x4xf32>` 前面的单位维度，把它变成 `vector<4xf32>`。

### 逐段拆解

#### 第 1 段：清零，全部变成一维

```text
// 上一版: transfer_write %cst (vector<4x4xf32> 的切片)
// 这一版: 直接写入一维 vector<4xf32>
%16 = transfer_write %cst → %15[%c0, %c0]    : vector<4xf32>, tensor<4x4xf32>
%17 = transfer_write %cst → %16[%c1, %c0]    : vector<4xf32>, tensor<4x4xf32>
%18 = transfer_write %cst → %17[%c2, %c0]    : vector<4xf32>, tensor<4x4xf32>
%19 = transfer_write %cst → %18[%c3, %c0]    : vector<4xf32>, tensor<4x4xf32>
```

`%cst` 现在是 `vector<4xf32>` 的零向量，不再是 `vector<4x4xf32>` 的切片；`in_bounds` 也从 `[true, true]` 变成 `[true]`。

#### 第 2 段：循环内的计算

**2a：逐行读入，全部变成一维**

```text
// A 的 4 行：一维 vector<4xf32>
%42 = transfer_read %40[%c0, %c0] → vector<4xf32>
%43 = transfer_read %40[%c1, %c0] → vector<4xf32>
%44 = transfer_read %40[%c2, %c0] → vector<4xf32>
%45 = transfer_read %40[%c3, %c0] → vector<4xf32>

// B 的 4 行：一维 vector<4xf32>，但 broadcast 回二维 vector<1x4xf32>
%46 = transfer_read %41[%c0, %c0] → vector<4xf32>
%47 = broadcast %46 → vector<1x4xf32>    // ← 新！暂时升维
%48 = transfer_read %41[%c1, %c0] → vector<4xf32>
%49 = broadcast %48 → vector<1x4xf32>
...

// 累加器的 4 行：一维 vector<4xf32>
%54 = transfer_read %arg7[%c0, %c0] → vector<4xf32>
...
```

**2b：16 次 contract，维度变了**

以输出的第 0 行为例：

```text
// 从 A 的第 0 行中逐个取元素，现在是一维 extract
%58 = extract_strided_slice %42 {offsets=[0], sizes=[1]}
    : vector<4xf32> to vector<1xf32>     // 一维标量，不再是 vector<1x1xf32>

// contract 的参数类型变了
%59 = contract %58, %47, %54
    : vector<1xf32>, vector<1x4xf32> into vector<4xf32>
    //  ↑ lhs: 1-D标量  ↑ rhs: 2-D行     ↑ result: 1-D行
```

数学语义没有变，仍然是 `C[0,:] = C[0,:] + A[0,0] × B[0,:]`，变的只是向量的维度表示，从二维降到了一维。

**2c：逐行写回，一维**

```text
%90 = transfer_write %65 → %arg7[%c0, %c0]  : vector<4xf32>, tensor<4x4xf32>
%91 = transfer_write %73 → %90[%c1, %c0]
%92 = transfer_write %81 → %91[%c2, %c0]
%93 = transfer_write %89 → %92[%c3, %c0]
```

#### 第 3 段：残差减法，全部一维

```text
// 逐行读取（一维）
%23-%26 = transfer_read %14 的 4 行    // bias → vector<4xf32>
%27-%30 = transfer_read %22 的 4 行    // 结果 → vector<4xf32>

// 逐行减法（一维）
%31 = arith.subf %27, %23 : vector<4xf32>
...

// 逐行写回（一维）
%35-%38 = transfer_write 逐行
%39 = tensor.insert_slice 写回大张量
```

### 三版 IR 的对比

```text
第一版 (vectorization)        第二版 (unrolling)           第三版 (清理单位维度)
━━━━━━━━━━━━━━━━━━━          ━━━━━━━━━━━━━━━━━━━          ━━━━━━━━━━━━━━━━━━━━
vector<4x4xf32>               vector<1x4xf32>              vector<4xf32>
  一次 contract                 16 次 contract                16 次 contract
  vector<4x4>×<4x4>             vector<1x1>×<1x4>            vector<1>×<1x4>
  → vector<4x4>                 → vector<1x4>                → vector<4>

extract_strided_slice 不需要   从 vector<1x4> 切出           从 vector<4> 切出
                               vector<1x1>                   vector<1>

transfer_read/write            逐行 vector<1x4>              逐行 vector<4>
  整块 4×4                                                  + broadcast 临时升维

维度层级                       2-D (单位维度还在)            1-D (单位维度已清理)
                               [1,4], [1,1]                 [4], [1]
```

这一版的核心变化是所有向量从二维（`vector<1x4xf32>`、`vector<1x1xf32>`）变成一维（`vector<4xf32>`、`vector<1xf32>`）。`vector.broadcast` 是清理过程中的临时过渡：`vector.transfer_read` 已经产出一维向量，而 `vector.contract` 还期望二维输入，所以用 broadcast 在两者之间衔接。后续的 lowering 会去掉这些 broadcast，让 contract 也作用在纯一维的向量上。

## Hoisting 之后的 IR

Hoisting（外提）是第四步，它需要满足的条件和实现见第 03 章「第四步：Hoisting（外提）」一节，这里说明这一步的 IR 为什么是这个样子。前三步之后，循环体每次迭代的执行方式是：先用 `vector.transfer_read` 从张量读取向量，然后计算，最后用 `vector.transfer_write` 把向量写回张量。64 次迭代就是 64 次张量读取加 64 次张量写入。这些访存是多余的：累加器的值每次迭代都是上一次算出来的向量，可以直接在向量（寄存器）里传递，不需要写回张量再读出来。这个问题来自张量的 SSA 语义：张量是不可变的，要更新累加器，就必须经过写入、得到新张量、再读取这条路径。一次 transfer 对应一次实际的内存访问，cache miss 的延迟是数百个周期，而一次向量计算只需要 1 到 4 个周期，所以这一步是五步中对运行时性能影响最大的一步。它的作用相当于传统编译器中的标量替换（scalar replacement）。

Hoisting 的做法是分析循环体内的 `vector.transfer_read` 和 `vector.transfer_write` 的配对：如果一对读写使用的索引是同样的静态常量，就把读移到循环之前，把写移到循环之后，循环内部只传递向量值；`iter_args` 从一个张量变成多个向量，`scf.yield` 从返回一个张量变成返回多个向量。并不是所有的 transfer 都能外提：如果索引依赖循环变量，例如 `transfer_read %src[%i, 0]`，每次迭代访问的位置都不同，就不能外提。

### 新语法：有多个结果的 `scf.for`

Hoisting 之前，`scf.for` 只有一个 `iter_args`，返回一个值：

```mlir
%19 = scf.for ... iter_args(%arg7 = %19_init) -> (tensor<4x4xf32>) {
  ...
  scf.yield %93 : tensor<4x4xf32>
}
```

这一版有 4 个 `iter_args`，返回 4 个值：

```mlir
%22:4 = scf.for %arg6 = %c0 to %c256 step %c4
          iter_args(%arg7 = %cst, %arg8 = %cst, %arg9 = %cst, %arg10 = %cst)
        -> (vector<4xf32>, vector<4xf32>, vector<4xf32>, vector<4xf32>) {
  ...
  scf.yield %85, %77, %69, %61 : vector<4xf32>, vector<4xf32>, vector<4xf32>, vector<4xf32>
}
```

`%22:4` 表示 `%22` 是一个有 4 个结果的 SSA 值，后面用 `%22#0`、`%22#1`、`%22#2`、`%22#3` 分别访问第 0、1、2、3 个结果：

```mlir
%23 = vector.transfer_write %22#3, %20[%c0, %c0]    // 第 3 个结果 → 写到第 0 行
%24 = vector.transfer_write %22#2, %23[%c1, %c0]    // 第 2 个结果 → 写到第 1 行
%25 = vector.transfer_write %22#1, %24[%c2, %c0]    // 第 1 个结果 → 写到第 2 行
%26 = vector.transfer_write %22#0, %25[%c3, %c0]    // 第 0 个结果 → 写到第 3 行
```

这个片段省略了每个 `vector.transfer_write` 的 `{in_bounds = [true]}` 和类型后缀。结果编号和行号的对应是反的：`%22#3` 对应第 0 行，`%22#0` 对应第 3 行，原因在下面 `scf.yield` 的写法里。

`iter_args(%arg7 = %cst, %arg8 = %cst, %arg9 = %cst, %arg10 = %cst)` 定义了 4 个循环携带变量，初始值都是 `%cst`，也就是 `vector<4xf32>` 的零向量。按循环体里的用法，`%arg7` 是第 3 行的累加器，`%arg8` 是第 2 行的，`%arg9` 是第 1 行的，`%arg10` 是第 0 行的。

`scf.yield %85, %77, %69, %61` 返回 4 个向量，按位置传给下一次迭代的 `(%arg7, %arg8, %arg9, %arg10)`：

```text
迭代 N 的 yield: %85 → %arg7, %77 → %arg8, %69 → %arg9, %61 → %arg10
```

`%61` 是第 0 行 4 次 contract 的最后一个结果，`%85` 是第 3 行的最后一个结果。所以 `scf.for` 的 4 个结果里，编号 3（`%22#3`）是输出的第 0 行，编号 0（`%22#0`）是第 3 行。

### Hoisting 改变了什么

去掉单位维度之后，循环携带的还是一个张量：

```text
iter_args(%arg7 = tensor_init)   ← 一个 tensor<4x4xf32>

循环内:
  %54 = transfer_read %arg7[%c0, %c0] → vector<4xf32>    // 从张量读取向量
  %55 = transfer_read %arg7[%c1, %c0] → vector<4xf32>
  ...
  %90 = transfer_write %65 → %arg7[%c0, %c0]              // 向量写回张量
  ...
  scf.yield %93 : tensor<4x4xf32>                          // yield 整个张量
```

数据在每次迭代中经过的路径是：张量，经 `transfer_read` 读成向量，计算，经 `transfer_write` 写回张量。每次迭代都有额外的读写开销。

Hoisting 之后：

```text
iter_args(%arg7 = %cst, %arg8 = %cst, %arg9 = %cst, %arg10 = %cst)
          ↑ 4 个 vector<4xf32>，直接作为向量传递

循环内:
  // 不再需要 transfer_read 从 %arg7 读取向量！%arg7 本身就是向量
  %55 = contract %54, %47, %arg10    // 直接用向量作为累加器
  ...
  // 不再需要 transfer_write！直接 yield 向量
  scf.yield %85, %77, %69, %61       // 直接 yield 向量
```

数据路径变成向量、计算、向量，每次迭代里的 `transfer_read` 和 `transfer_write` 往返都没有了。

循环体内部的变化，以输出的第 0 行（`%arg10`）为例：

```text
// 上一版：先从张量中读取向量
%54 = transfer_read %arg7[%c0, %c0] → vector<4xf32>   // 从张量读
%59 = contract %58, %47, %54                           // 用读出的向量作为 acc

// 这一版：直接使用 iter_args 中的向量
%55 = contract %54, %47, %arg10                        // %arg10 直接就是向量！
```

循环体末尾的变化：

```text
// 上一版：写回张量再 yield
%90 = transfer_write %65 → %arg7[%c0, %c0]
%91 = transfer_write %73 → %90[%c1, %c0]
%92 = transfer_write %81 → %91[%c2, %c0]
%93 = transfer_write %89 → %92[%c3, %c0]
scf.yield %93 : tensor<4x4xf32>

// 这一版：直接 yield 向量
scf.yield %85, %77, %69, %61 : vector<4xf32> × 4
```

外提需要满足两个条件：

1. 有配对的 transfer 操作：循环开始处是 `vector.transfer_read`，循环结束处是 `vector.transfer_write`。
2. 索引是静态常量：`%c0, %c1, %c2, %c3` 都是常量。

满足这两个条件，就可以把 `vector.transfer_read` 移到循环之前，把 `vector.transfer_write` 移到循环之后，循环内部只传递向量值。

循环结束之后，4 个向量结果要写回张量：

```text
// 从多返回值中取出 4 个向量，逐行写回张量
%23 = transfer_write %22#3 → %20[%c0, %c0]    // 结果 row0 → 张量第 0 行
%24 = transfer_write %22#2 → %23[%c1, %c0]    // 结果 row1 → 张量第 1 行
%25 = transfer_write %22#1 → %24[%c2, %c0]    // 结果 row2 → 张量第 2 行
%26 = transfer_write %22#0 → %25[%c3, %c0]    // 结果 row3 → 张量第 3 行
```

残差减法部分：

```text
// 读取 bias 和 matmul 结果（现在是向量，不再是张量）
%27-%30 = transfer_read %15 的 4 行     // bias
// 直接用 %22#3 等作为 matmul 结果（向量），无需再从张量读取
%31 = arith.subf %22#3, %27             // 向量减法
%32 = arith.subf %22#2, %28
%33 = arith.subf %22#1, %29
%34 = arith.subf %22#0, %30
```

这里 `%22#3` 等结果直接作为向量参与减法，不需要先用 `vector.transfer_read` 从张量里读出来再减。

### 四版 IR 的对比

```text
第一版 (vectorization)     第二版 (unrolling)       第三版 (清理单位维度)      第四版 (hoisting)
━━━━━━━━━━━━━━━━━━━       ━━━━━━━━━━━━━━━━━━       ━━━━━━━━━━━━━━━━━━━━      ━━━━━━━━━━━━━━━━━━━━
iter_args:                 iter_args:               iter_args:                iter_args:
  tensor<4x4xf32> × 1       tensor<4x4xf32> × 1      tensor<4x4xf32> × 1      vector<4xf32> × 4

循环内累加器:               循环内累加器:             循环内累加器:              循环内累加器:
  transfer_read               transfer_read            transfer_read             直接 iter_args
  从张量→向量                  从张量→向量              从张量→向量               （已是向量）

循环内写回:                 循环内写回:               循环内写回:                循环内写回:
  transfer_write              transfer_write           transfer_write            scf.yield 向量
  向量→张量                   向量→张量                向量→张量                  （无需写回张量）

scf.yield:                 scf.yield:               scf.yield:                scf.yield:
  tensor<4x4>                 tensor<4x4>              tensor<4x4>               4 × vector<4>

每次迭代的额外开销:          额外开销:                 额外开销:                  额外开销:
  3次 read + 1次 write       12次 read + 4次 write    12次 read + 4次 write     0次 read + 0次 write
  (含初始化)                  (逐行展开)                (逐行，一维)               (全在寄存器中)
```

表中最后一行的读写次数，第四列说的是循环携带的累加值；A 和 B 的各行每次迭代仍然要用 `vector.transfer_read` 读入。Hoisting 把循环携带变量从张量换成了向量，每次迭代里张量到向量的读和向量到张量的写都不再需要，累加完全在向量（寄存器）中完成，只在循环结束之后才写回张量。

## Lowering 之后的 IR

Lowering 是第五步，它收集的 pattern 和控制 lowering 方向的方法见第 03 章「第五步：递降（Lowering）」一节，这里说明最终形态的 IR 为什么是这个样子。前四步之后，循环体内的计算核心仍然是 `vector.contract`，它编码的是乘法、规约、合并这个模式。硬件上没有 contract 指令：x86 有 `VFMADD`，ARM 有 `VFMA`，GPU 有 `FFMA`，这些都是融合乘加（fused multiply-add）指令。`vector.contract` 是虚拟向量层级的操作，没有直接对应的硬件指令，必须分解成硬件能理解的基本操作。

分解没有放在展开阶段做，有两个理由。一是展开解决的是向量多大，lowering 解决的是用什么指令，这是两个不同的问题。二是 `vector.contract` 有多种 lowering 策略，例如 outer product 序列、dot product 序列、直接映射到 Tensor Core，这些策略应当在 lowering 阶段根据目标硬件来选择，不应当在展开阶段就固定下来。

实现上，`populateVectorContractLoweringPatterns()` 负责选择 lowering 策略，例如 `ContractionOpToOuterProductOpLowering`。对于 `vector<1>` 乘 `vector<4>` 得到 `vector<4>` 的 contract，等价的写法是：取出 lhs 的标量元素，splat 成与 rhs 同形状的向量，然后做 fma。16 次 contract 被替换成 16 组 `vector.extract`、`vector.splat`、`vector.fma`。每一次替换都是简单的一对一操作替换，正确性由 `vector.fma` 的语义等价性保证，不需要复杂的分析。

### 新出现的三个操作

#### `vector.extract`：从向量中取出一个元素

语法：

```mlir
%result = vector.extract %source[<index>] : vector<...>
```

出现的位置：

```mlir
%42 = vector.extract %34[0] : vector<4xf32>
%45 = vector.extract %34[1] : vector<4xf32>
%48 = vector.extract %34[2] : vector<4xf32>
%51 = vector.extract %34[3] : vector<4xf32>
```

`vector.extract` 从源向量中取出指定位置的单个元素，结果类型是标量。这里是从 `vector<4xf32>` 中逐个取出 4 个浮点数，相当于 Python 的 `x = vec[0]`、`x = vec[1]`。它和 `vector.extract_strided_slice` 的区别是：`vector.extract` 取出的是标量值（`f32`），`vector.extract_strided_slice` 取出的是子向量（`vector<1xf32>`）。

`vector.extract` 定义在 `llvm-project/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td`（`Vector_ExtractOp`）。

#### `vector.splat`：把标量复制成向量

语法：

```mlir
%result = vector.splat %source : vector<...>
```

出现的位置：

```mlir
%43 = vector.splat %42 : vector<4xf32>
%46 = vector.splat %45 : vector<4xf32>
```

`vector.splat` 把一个标量值复制到向量的每个位置，生成一个所有元素都相同的向量：

```mlir
%42 = vector.extract %34[0] : vector<4xf32>   // 取出标量，比如 3.14
%43 = vector.splat %42 : vector<4xf32>         // → [3.14, 3.14, 3.14, 3.14]
```

等价的 Python 是 `np.full(4, scalar)` 或 `[scalar] * 4`。它和 `vector.broadcast` 的区别是：`vector.splat` 从标量生成向量，`vector.broadcast` 从低维向量生成高维向量。

`vector.splat` 定义在 `llvm-project/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td`（`Vector_SplatOp`）。

#### `vector.fma`：融合乘加

语法：

```mlir
%result = vector.fma %a, %b, %c : vector<...>
```

出现的位置：

```mlir
%44 = vector.fma %43, %38, %arg10 : vector<4xf32>
%47 = vector.fma %46, %39, %44 : vector<4xf32>
```

`vector.fma` 计算融合乘加 `result = a * b + c`。三个操作数的类型相同，结果类型也相同，对向量的每个元素逐个执行：

```mlir
%44 = vector.fma %43, %38, %arg10 : vector<4xf32>
// 语义: result[i] = %43[i] * %38[i] + %arg10[i]
```

等价的 Python 是 `result = a * b + c`（逐元素）。`vector.fma` 是 `vector.contract` 最终 lowering 的产物，`vector.contract` 被展开成多次 `extract + splat + fma`。`vector.fma` 是最基础的向量计算指令，直接映射到硬件的 FMA 指令，如 x86 的 `VFMADD`、ARM 的 `VFMA`、GPU 的 `FFMA`。

`vector.fma` 定义在 `llvm-project/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td`（`Vector_FMAOp`）。

### contract 到 extract、splat、fma

Hoisting 之后，矩阵乘法的核心是 `vector.contract`：

```text
// 上一版
%54 = extract_strided_slice %42 {offsets=[0], sizes=[1]} : vector<4xf32> → vector<1xf32>
%55 = contract %54, %47, %arg10 : vector<1xf32>, vector<1x4xf32> → vector<4xf32>
```

这一版里 contract 被完全展开成三步基础操作：

```mlir
// 这一版
%42 = vector.extract %34[0] : vector<4xf32>          // 取出 A[i,k] 标量
%43 = vector.splat %42 : vector<4xf32>                // 广播为向量 [a, a, a, a]
%44 = vector.fma %43, %38, %arg10 : vector<4xf32>     // a * B[k,:] + C[i,:]
```

循环内的矩阵乘法是 4 行乘 4 步，共 16 次 fma。以输出的第 0 行（`%arg10`）为例，追踪 4 步：

```text
// 步骤 1: A[0,0] × B[0,:] + C[0,:]
%42 = extract %34[0]      // A 的第 0 行的第 0 个元素 → 标量 A[0,0]
%43 = splat %42            // → [A[0,0], A[0,0], A[0,0], A[0,0]]
%44 = fma %43, %38, %arg10 // result = A[0,0]×B[0,:] + C_prev[0,:]

// 步骤 2: A[0,1] × B[1,:] + 上一步结果
%45 = extract %34[1]      // A[0,1]
%46 = splat %45            // → [A[0,1], A[0,1], A[0,1], A[0,1]]
%47 = fma %46, %39, %44   // result = A[0,1]×B[1,:] + 上一步结果

// 步骤 3: A[0,2] × B[2,:] + 上一步结果
%48 = extract %34[2]      // A[0,2]
%49 = splat %48
%50 = fma %49, %40, %47

// 步骤 4: A[0,3] × B[3,:] + 上一步结果
%51 = extract %34[3]      // A[0,3]
%52 = splat %51
%53 = fma %52, %41, %50
```

写成数学公式是：

```text
C[0,:] = A[0,0]×B[0,:] + A[0,1]×B[1,:] + A[0,2]×B[2,:] + A[0,3]×B[3,:] + C_init[0,:]
```

同样的模式再重复三遍，处理第 1 到 3 行（`%arg9`、`%arg8`、`%arg7`）。

循环后的残差减法与上一版完全一致，结构没有变化：

```text
%19-%22 = transfer_read %15 的 4 行     // bias
%23-%26 = arith.subf %18#3-%18#0 - bias  // 残差减法
%27-%30 = transfer_write 逐行写回
%31 = tensor.insert_slice 写回大张量
```

### 五版 IR 的对比

```text
第一版              第二版              第三版              第四版              第五版 (最终)
(vectorization)     (unrolling)        (清理单位维度)      (hoisting)         (lowering)
━━━━━━━━━━━━       ━━━━━━━━━━━━       ━━━━━━━━━━━━━━      ━━━━━━━━━━━━       ━━━━━━━━━━━━
一次                16 次               16 次               16 次              16 组
 vector.contract     contract            contract            contract           extract+splat+fma
 4x4 × 4x4          1x1 × 1x4           1 × 1x4             1 × 1x4            scalar × 4f32
 → 4x4              → 1x4               → 4f32              → 4f32             → 4f32

维度: 2-D           维度: 2-D           维度: 混合           维度: 1-D          维度: 1-D
 vector<4x4>        vector<1x4>         broadcast 桥接       vector<4>          vector<4>
                    vector<1x1>

循环携带:            循环携带:           循环携带:            循环携带:          循环携带:
 tensor<4x4>         tensor<4x4>        tensor<4x4>          4 × vector<4>      4 × vector<4>

循环内 transfer:     循环内 transfer:    循环内 transfer:     循环内 transfer:   循环内 transfer:
 read+write          read+write          read+write           无                 无
 (3+1次)             (12+4次)            (12+4次)             (寄存器中)         (寄存器中)

计算核心:           计算核心:           计算核心:            计算核心:          计算核心:
 vector.contract     vector.contract     vector.contract      vector.contract    vector.fma
 (高维抽象)          (展开但仍抽象)       (混合维度)           (纯1-D向量)        (硬件指令级)
```

在最终的 IR 里，`vector.contract` 被彻底分解成 `vector.extract`（取标量）、`vector.splat`（复制成向量）和 `vector.fma`（融合乘加）三个最基础的操作。这三个操作都可以直接映射到硬件的 SIMD 指令：`vector.extract` 对应寄存器元素的选取，`vector.splat` 对应广播指令，`vector.fma` 对应 FMA 指令。到这里，从 `linalg.matmul` 到硬件可执行指令的 lowering 链就完整了。

## 小结

读这五份 IR，需要记住的语法要点有四个。

1. transfer 操作在张量和向量之间搬运数据，类型后缀同时写出张量类型和向量类型，`in_bounds` 说明向量的每个维度是否保证不越界。
2. `vector.contract` 用 `indexing_maps` 和 `iterator_types` 描述访问模式，写法和 `linalg.generic` 一致，`kind` 说明规约用的操作。
3. `scf.for` 用 `iter_args` 传递循环携带变量，`scf.yield` 给出下一次迭代的值；有多个结果时用 `%22:4` 和 `%22#0` 这样的写法。
4. 向量从高维降到一维，依次用到 `vector.extract_strided_slice`、`vector.broadcast`、`vector.extract`、`vector.splat` 和 `vector.fma`。

本章讲到的操作和它们的定义位置汇总如下。

| 操作 | 定义文件 | TableGen 中的名字 |
|---|---|---|
| `tensor.extract_slice` | `llvm-project/mlir/include/mlir/Dialect/Tensor/IR/TensorOps.td` | `Tensor_ExtractSliceOp` |
| `tensor.insert_slice` | 同上 | `Tensor_InsertSliceOp` |
| `vector.transfer_read` | `llvm-project/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td` | `Vector_TransferReadOp` |
| `vector.transfer_write` | 同上 | `Vector_TransferWriteOp` |
| `vector.contract` | 同上 | `Vector_ContractionOp` |
| `vector.extract_strided_slice` | 同上 | `Vector_ExtractStridedSliceOp` |
| `vector.extract` | 同上 | `Vector_ExtractOp` |
| `vector.splat` | 同上 | `Vector_SplatOp` |
| `vector.fma` | 同上 | `Vector_FMAOp` |
| `scf.for` | `llvm-project/mlir/include/mlir/Dialect/SCF/IR/SCFOps.td` | `ForOp` |
| `scf.yield` | 同上 | `YieldOp` |
| `arith.subf` | `llvm-project/mlir/include/mlir/Dialect/Arith/IR/ArithOps.td` | `Arith_SubFOp` |

原文没有给出 `vector.broadcast` 和 `affine_map` 的定义位置，表中没有列出。

本章内容由该博客中文译本的附录《ch3 附录：IR 语法详解》改写而成，其中的例子和 IR 片段取自 Lei Zhang 的博客文章《MLIR Vector Dialect 以及 Patterns》（[原文链接](https://www.lei.chat/zh/posts/mlir-vector-dialect-and-patterns/)，CC 4.0 BY-SA）。
