# 附录 B 复合算子到基础算子的分解

这个附录要说明的事实是：core ATen 的 161 个基础算子足以表达所有的上层算子。在 PyTorch 前端看到的 `silu`、`gelu`、`softmax`、`binary_cross_entropy` 等“复合算子”并不是新的硬件指令，它们是基础算子（`mul`、`add`、`exp`、`sub`、`where`、`amax`、`cat`、`mm` 等）按固定公式组合出来的。

下面每个小节是一个分解式：先一句话说明功能，再给出可以直接阅读的分解公式，最后列出用到的基础算子和它们所在的章节。这些分解式与 `torch/_decomp/decompositions.py` 里 Inductor 在编译期执行的代码一一对应。阅读它们的目的在于建立“复合算子由基础算子组合而成”的认识：只要把这 161 个基础算子 lowering 到 Triton 或硬件，所有上层模型都能运行，这是 Inductor 的基本编译策略。

分解式用到的基础算子所在的章节如下，各节里只写章号。

| 章 | 标题 |
|---|---|
| [第 1 章](01-逐元素算术.md) | [逐元素算术](01-逐元素算术.md) |
| [第 2 章](02-三角与超越函数.md) | [三角与超越函数](02-三角与超越函数.md) |
| [第 3 章](03-比较与布尔位运算.md) | [比较与布尔位运算](03-比较与布尔位运算.md) |
| [第 4 章](04-规约.md) | [规约](04-规约.md) |
| [第 5 章](05-线性代数核心.md) | [线性代数核心](05-线性代数核心.md) |
| [第 7 章](07-形状与视图.md) | [形状与视图](07-形状与视图.md) |
| [第 8 章](08-拼接与切分.md) | [拼接与切分](08-拼接与切分.md) |
| [第 10 章](10-排序与选取.md) | [排序与选取](10-排序与选取.md) |
| [第 11 章](11-创建与填充.md) | [创建与填充](11-创建与填充.md) |
| [第 12 章](12-内存布局与类型转换.md) | [内存布局与类型转换](12-内存布局与类型转换.md) |

## 激活函数及其反向

### silu

silu 是 Swish 激活函数，输入乘以它自己的 sigmoid：

```python
def silu(x):
    return x * sigmoid(x)
```

用到 `mul`（[第 1 章](01-逐元素算术.md)）和 `sigmoid`（[第 2 章](02-三角与超越函数.md)）。

### hardsigmoid

hardsigmoid 是 ReLU6 风格的 sigmoid 近似，计算成本低，值域是 `[0, 1]`：

```python
def hardsigmoid(x):
    return clamp(clamp(x + 3, min=0), max=6) / 6
```

用到 `add`、`clamp`、`div`，都在[第 1 章](01-逐元素算术.md)。两层 `clamp` 先把 `x+3` 限制在 `[0, 6]`，再除以 6 归一化。

### hardswish

hardswish 是 MobileNetV3 使用的激活函数，把 `hardsigmoid` 当作门控乘回输入：

```python
def hardswish(x):
    return x * hardsigmoid(x)
    # = x * clamp(clamp(x + 3, 0), 6) / 6
```

用到 `mul`（[第 1 章](01-逐元素算术.md)），以及 hardsigmoid 用到的 `add`、`clamp`、`div`。

### gelu（两种前向近似）

gelu 是高斯误差线性单元（Gaussian Error Linear Unit），可以看作平滑的 ReLU。它有两种写法，erf 版是精确的，tanh 版是近似。

erf 版（精确）：

```python
def gelu_erf(x):
    return 0.5 * x * (1 + erf(x / sqrt(2)))
```

tanh 版（近似）：

```python
def gelu_tanh(x):
    return 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x**3)))
```

用到 `erf`、`tanh`（[第 2 章](02-三角与超越函数.md)）和 `mul`、`add`（[第 1 章](01-逐元素算术.md)）。NPU 后端对 `gelu` 采用哪一种分解，见[附录 C](附录C-Inductor-lowering路径速查.md)。

### gelu_backward

gelu 的反向。两种前向近似各对应一条解析导数。

tanh 近似：

```python
def gelu_backward_tanh(grad, x):
    kBeta  = sqrt(2 / pi)      # ≈ 0.7978
    kKappa = 0.044715
    inner = kBeta * (x + kKappa * x**3)
    t = tanh(inner)
    left_d  = 0.5 * (1 + t)
    right_d = 0.5 * x * (1 - t*t) * kBeta * (1 + 3*kKappa*x*x)
    return grad * (left_d + right_d)
```

erf 近似（默认）：

```python
def gelu_backward_erf(grad, x):
    cdf = 0.5 * (1 + erf(x / sqrt(2)))
    pdf = (1/sqrt(2*pi)) * exp(-x*x/2)
    return grad * (cdf + x * pdf)
```

用到 `erf`、`tanh`（[第 2 章](02-三角与超越函数.md)）、`exp`（[第 2 章](02-三角与超越函数.md)）、`mul`、`add`、`sub`（[第 1 章](01-逐元素算术.md)）。

tanh 近似版的推导如下。前向是 `0.5 * x * (1 + t)`，其中 `t = tanh(inner)`，`inner = kBeta * (x + kKappa * x**3)`。对 `x` 求导，得到两部分。`0.5 * (1 + t)` 是 `left_d`。`0.5 * x * (1 - t*t) * kBeta * (1 + 3*kKappa*x*x)` 是 `0.5 * x` 乘以 `t` 对 `x` 的导数，即 `right_d`：`1 - t*t` 是 `tanh` 的导数，`kBeta * (1 + 3*kKappa*x*x)` 是 `inner` 对 `x` 的导数。常数 `kBeta` 的值是 `sqrt(2/pi)`，约 0.7978，与前向 tanh 近似里的系数相同，这样反向里的 `inner` 才与前向的 `tanh` 自变量一致。

erf 近似版的推导更短。前向是 `0.5 * x * (1 + erf(x / sqrt(2)))`，也就是 `x * cdf`，其中 `cdf` 是标准正态分布在 `x` 处的分布函数值。对 `x` 求导得到 `cdf + x * pdf`，`pdf` 是对应的密度函数值 `(1/sqrt(2*pi)) * exp(-x*x/2)`。

### softplus_backward

softplus 的反向。`x * beta` 超过 threshold 时，softplus 处在线性的硬上限段，梯度直接透传；其余位置按 `exp/(1+exp)` 的软段计算：

```python
def softplus_backward(grad, x, beta, threshold):
    z = exp(x * beta)
    return where((x * beta) > threshold, grad, grad * z / (z + 1.0))
```

用到 `mul`（[第 1 章](01-逐元素算术.md)）、`exp`（[第 2 章](02-三角与超越函数.md)）、`where`（[第 3 章](03-比较与布尔位运算.md)）、`gt`（[第 3 章](03-比较与布尔位运算.md)）、`div` 和 `add`（[第 1 章](01-逐元素算术.md)）。软段里的 `z / (z + 1.0)` 就是 `sigmoid(x * beta)`。

### leaky_relu_backward

Leaky ReLU 的反向。输入为正的区间梯度全部通过，为负的区间把梯度乘以斜率 `negative_slope`：

```python
def leaky_relu_backward(grad, x, negative_slope, self_is_result):
    return where(x > 0, grad, grad * negative_slope)
```

用到 `where`（[第 3 章](03-比较与布尔位运算.md)）、`gt`（[第 3 章](03-比较与布尔位运算.md)）和 `mul`（[第 1 章](01-逐元素算术.md)）。

### mish_backward

Mish 定义为 `x * tanh(softplus(x))`，其中 `softplus = log(1 + exp(x))`。它的反向用 `tanh` 的导数 `1 - tanh²` 展开：

```python
def mish_backward(grad, x):
    t = tanh(softplus(x))      # softplus = log(1 + exp(x))
    s = sigmoid(x)
    inner = x * s * (1 - t * t)   # tanh 的导数链
    return grad * (t + inner)
```

用到 `tanh`（[第 2 章](02-三角与超越函数.md)）、`sigmoid`（[第 2 章](02-三角与超越函数.md)）、`mul`、`sub`、`add`（[第 1 章](01-逐元素算术.md)）。对 `x * t` 求导得到 `t + x * t'`。`t'` 是 `tanh` 的导数 `1 - t*t` 乘以 softplus 的导数 `sigmoid(x)`，所以 `x * t'` 就是 `inner`。

## softmax 与损失函数

### softmax

softmax 把任意实数向量变成概率分布，各元素之和为 1。关键的做法是先减去最大值，保证数值稳定：

```python
def softmax(x, dim=-1):
    m = amax(x, dim=dim, keepdim=True)   # 每行最大值
    e = exp(x - m)                        # 减最大值，exp 不会溢出
    return e / sum(e, dim=dim, keepdim=True)
```

用到 `amax`（[第 4 章](04-规约.md)）、`sub`（[第 1 章](01-逐元素算术.md)）、`exp`（[第 2 章](02-三角与超越函数.md)）、`sum`（[第 4 章](04-规约.md)）、`div`（[第 1 章](01-逐元素算术.md)）。不减最大值时，`exp(large)` 会溢出成 inf；减去之后，最大那一项的 exp 恰好是 1，分布的形状不变。

### log_softmax

log_softmax 是 softmax 的对数，直接按 logsumexp 的写法更稳定：

```python
def log_softmax(x, dim=-1):
    m = amax(x, dim=dim, keepdim=True)
    shifted = x - m
    return shifted - log(sum(exp(shifted), dim=dim, keepdim=True))
    # 等价于 logsumexp: log(Σexp) - m 的展开
```

用到 `amax`、`sum`（[第 4 章](04-规约.md)），`sub`（[第 1 章](01-逐元素算术.md)），`exp`、`log`（[第 2 章](02-三角与超越函数.md)）。这就是 logsumexp 的做法：先减去最大值，避免对很大的数取 exp。

### mse_loss

mse_loss 先逐元素计算差的平方，再做 reduction（`mean`、`sum` 或 `none`）：

```python
def mse_loss(x, target, reduction="mean"):
    loss = (x - target) ** 2
    return reduction(loss)   # mean → mean(loss), sum → sum(loss), none → loss
```

用到 `sub`（[第 1 章](01-逐元素算术.md)）、`pow` 或 `mul`（[第 1 章](01-逐元素算术.md)）、`mean` 和 `sum`（[第 4 章](04-规约.md)）。反向同理，是 `2/N * (x - target) * grad`。

### binary_cross_entropy

binary_cross_entropy 是二分类交叉熵 `- [t·log(x) + (1-t)·log(1-x)]`，用 `maximum(..., -100)` 裁掉 `-inf`：

```python
def binary_cross_entropy(x, target, weight=None, reduction="mean"):
    loss = (target - 1) * maximum(log1p(-x), -100) \
         - target * maximum(log(x), -100)
    if weight is not None:
        loss = loss * weight
    return reduction(loss)
```

用到 `sub`、`mul`（[第 1 章](01-逐元素算术.md)），`log`、`log1p`（[第 2 章](02-三角与超越函数.md)），`maximum`（[第 1 章](01-逐元素算术.md)），`mean`（[第 4 章](04-规约.md)）。公式里的 `log1p(-x)` 就是 `log(1-x)`。`maximum(..., -100)` 是手动设置的下限，防止 `log(0) = -inf`。

### std 和 var

方差是平方偏差的均值，无偏的版本用 `N-1` 校正；标准差是方差开方：

```python
def var(x, unbiased=True):
    mu = mean(x)
    n  = x.numel()
    denom = (n - 1) if unbiased else n
    return sum((x - mu) ** 2) / denom

def std(x, unbiased=True):
    return sqrt(var(x, unbiased))
```

用到 `mean`、`sum`（[第 4 章](04-规约.md)），`sub`、`pow`、`div`（[第 1 章](01-逐元素算术.md)），`sqrt`（[第 2 章](02-三角与超越函数.md)）。`unbiased=True` 时分母是 `n-1`。[第 15 章](15-归一化.md)的归一化算子用的是有偏方差，分母是 `N`，只有 BatchNorm 更新 `running_var` 时用无偏方差。

## 形状与视图

### stack

stack 沿一个新的维度把一组形状相同的张量拼接起来：

```python
def stack(tensors, dim=0):
    return cat([unsqueeze(t, dim) for t in tensors], dim=dim)
```

用到 `unsqueeze`（[第 7 章](07-形状与视图.md)）和 `cat`（[第 8 章](08-拼接与切分.md)）。`unsqueeze` 先给每个张量插入一个长度为 1 的新轴，`cat` 再沿这个轴拼接。

### unbind

unbind 沿某一维把张量切成一组切片，并把那一维 squeeze 掉：

```python
def unbind(x, dim=0):
    n = x.shape[dim]
    return [squeeze(slice(x, dim=dim, start=i, end=i+1), dim) for i in range(n)]
```

用到 `slice`（[第 7 章](07-形状与视图.md)）和 `squeeze`（[第 7 章](07-形状与视图.md)）。做法是逐片 `slice`，再去掉长度为 1 的那一维。第 `i` 片由 `slice` 取出 `dim` 维上从 `i` 到 `i+1` 的一段，这一维的长度是 1，`squeeze` 再把它去掉，所以每个结果比输入少一维。

### roll

roll 沿某一维循环移位，做法是把末尾的一段切下来，拼到前面那一段的前面：

```python
def roll(x, shifts, dims):
    # 沿 dims 的每个轴，把 x 切成 [后 shifts 个, 前 N-shifts 个]，再 cat 回去
    back  = slice(x, dim=d, start=-shift, end=size)
    front = slice(x, dim=d, start=0,     end=size-shift)
    return cat([back, front], dim=d)
```

用到 `slice`（[第 7 章](07-形状与视图.md)）和 `cat`（[第 8 章](08-拼接与切分.md)）。对 `dims` 里的每个轴，`back` 是末尾 `shift` 个切片，`front` 是开头 `N-shift` 个切片，把 `back` 放在 `front` 前面再 `cat` 起来，就完成了循环移位。

### matmul

matmul 是通用的矩阵乘，按维度分派到 `mm` 或 `bmm`，更高维的情形靠 `expand` 广播：

```python
def matmul(a, b):
    if a.dim() == 2 and b.dim() == 2:
        return mm(a, b)                       # 纯 2D
    # 批量情形：把批量维 reshape/expand 对齐后走 bmm
    a_b, b_b = align_batch(a, b)              # expand 广播批量维
    return bmm(a_b, b_b).reshape(out_shape)
```

用到 `mm`、`bmm`（[第 5 章](05-线性代数核心.md)），`expand`（[第 7 章](07-形状与视图.md)），以及下面的 `reshape`。

### transpose

transpose 交换两个指定的维度，是 `permute` 的特例：

```python
def transpose(x, dim0, dim1):
    perm = list(range(x.dim()))
    perm[dim0], perm[dim1] = perm[dim1], perm[dim0]
    return permute(x, perm)
```

用到 `permute`（[第 7 章](07-形状与视图.md)）。先得到恒等的排列 `perm`，再把 `dim0` 和 `dim1` 两个位置上的维号互换。

### reshape

reshape 改变形状而不改动数据。张量连续时等价于 `view`，不连续时先 `contiguous` 再 `view`：

```python
def reshape(x, shape):
    if x.is_contiguous():
        return view(x, shape)
    else:
        return view(contiguous(x), shape)
```

用到 `view`（[第 7 章](07-形状与视图.md)）以及下面的 `contiguous`，后者底层是 `clone`。

### contiguous

contiguous 把非连续的张量重排成连续的布局，底层就是一次 `clone`。已经是连续的张量直接返回自身，不拷贝：

```python
def contiguous(x, memory_format=torch.contiguous_format):
    if x.is_contiguous():
        return x
    return clone(x, memory_format=memory_format)
```

用到 `clone`（[第 12 章](12-内存布局与类型转换.md)）。

### to(dtype / device)

类型和设备的转换统一走 `_to_copy`，也就是一次拷贝加转换：

```python
def to(x, dtype=None, device=None):
    return _to_copy(x, dtype=dtype, device=device)
```

用到 `_to_copy`（[第 12 章](12-内存布局与类型转换.md)）。

## 张量构造

### zeros、ones、eye、linspace、randint

这些常量张量的构造全部归结到 `full` 或者 `arange`：

```text
zeros(shape)  = full(shape, 0)
ones(shape)   = full(shape, 1)
eye(n)        = full((n, n), 0) 然后对角填 1   # 用 scatter / index_put
linspace(s, e, n) = arange(n) * ((e-s)/(n-1)) + s
randint(low, high, shape) = (rand(shape) * (high-low) + low).to(int)
```

用到 `full`、`arange`、`rand`（[第 11 章](11-创建与填充.md)），`mul`、`add`（[第 1 章](01-逐元素算术.md)）。`eye(n)` 先用 `full` 生成 `n×n` 的全 0 矩阵，再用 `scatter` 或 `index_put` 把对角线填成 1。`linspace(s, e, n)` 用 `arange(n)` 乘以步长 `(e-s)/(n-1)`，再加上起点 `s`。`randint(low, high, shape)` 用 `rand(shape)` 生成随机数，乘以 `(high-low)` 再加上 `low`，最后转成整数。

## 排序

### argsort

argsort 返回排序后的索引序列，就是 `sort` 返回值里的 `indices` 分量：

```python
def argsort(x, dim=-1):
    values, indices = sort(x, dim=dim)
    return indices
```

用到 `sort`（[第 10 章](10-排序与选取.md)）。

## 这些分解式在编译中的位置

这些分解式不是示意用的，它们就是 Inductor 在 `torch/_decomp/decompositions.py` 里执行的代码。编译时，复合算子先被替换成上面的基础算子组合，然后基础算子再通过 pointwise、reduction、template 三条 lowering 路径翻译成 Triton kernel，最终落到硬件。换句话说，用户写的是 2000 个算子，编译器只关心 161 个。每类基础算子走哪条路径见[附录 C](附录C-Inductor-lowering路径速查.md)，第四条路径 fallback 也在那里说明。

