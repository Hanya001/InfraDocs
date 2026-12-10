# 01 导论：kernel 全流程

本章讨论一个 Triton kernel 从 Python 源码到在硬件上执行的完整过程。输入是一个加了 `@triton.jit` 的 Python 函数、一个启动网格（grid）和一组参数；输出是编译好的 kernel 二进制和启动器（launcher）代码，以及 kernel 的各个 program 实例在硬件上的执行。

对多数用户来说，Triton kernel 的使用体验就是三行代码：定义 kernel、指定 grid、传入参数。

```python
@triton.jit
def my_kernel(...):
    ...
my_kernel[grid](x_ptr, y_ptr, n)
```

这三行代码背后，Triton 完成的是一套跨语言、跨 IR、跨编译期与运行期的协作。Triton 不是又一个 CUDA，而是一个面向高性能算子开发的中间层工具：它用 Python DSL 描述算子级的计算逻辑和访存逻辑，在底层借助完整的编译体系，把高层算法自动映射成接近手写 CUDA、HIP 质量的设备代码，在开发效率和性能可控性之间取得平衡。

Triton 的核心设计是把算法描述和硬件实现策略分开：开发者关心"算什么、怎样访存"，线程绑定、并行度展开、内存布局和指令选择这些细节由编译器与运行时系统协同完成。同时，`BLOCK_SIZE`、`num_warps`、`num_stages` 这些参数又让开发者可以显式地参与性能建模和调优。这种一半抽象、一半显式的设计使 Triton 在 GEMM、Softmax 等核心算子上被广泛采用。它带来的结果是，Triton 的性能不能只归因于 kernel 的算法实现，而是由算法表达、编译优化、自动调优和运行时调度几个阶段共同决定的；实践中常见的性能波动和跨硬件差异，原因往往就在这条完整的编译与执行路径上。

本章按三个层级展开。Python DSL 层级把 kernel 的计算逻辑和并行意图变成一份结构化的中间表示（IR）；Compile 层级把这份中间表示逐级变成目标硬件上的可执行代码；Runtime 层级加载二进制、展开并行实例并启动 kernel。代码走读以 Triton 的 CPU 后端（Triton-CPU）为例，编译各阶段 IR 产物的例子以 NVIDIA 后端上的向量加法 kernel 为例。两个例子用的后端不同，编译的步骤相同（确定后端、注册阶段、生成 TTIR、逐级转换、生成二进制），具体的阶段序列各自不同。

## 三个层级：Python DSL 层、Compile 层和 Runtime 层

从宏观上看，一次 Triton kernel 的执行可以拆成三个层级。下表列出每个层级在总览图中的划分和它负责的事情。

| 层级 | 总览图中的划分 | 负责的事情 |
|---|---|---|
| Python DSL 层级 | Model/Kernel，对应 Triton | 描述 kernel 算什么、以怎样的并行结构去算，包括算子级的计算逻辑和显式的并行维度（program、block）。这一层不执行 kernel，而是把算子级的计算逻辑和并行意图从 Python 的动态语义中抽离出来，捕获并固定为一份结构化的中间表示 |
| Compile 层级 | 前端方言（dialect，TTIR）→ 核心方言（SCF、CF、Arith、Math、Linalg、Affine、MemRef 等）→ 后端方言（LLVM IR）→ 代码生成（ZCC、Clang、GCC，产出 ELF） | 回答高层的算子语义如何在具体的硬件模型中成立。Triton 通过多阶段的 IR 和 pass pipeline，把带有 program、mask、tensor 等抽象概念的中间表示（TTIR）逐步转换成目标架构上可执行的代码 |
| Runtime 层级 | 准备：生成唯一的 launcher 代码、加载 kernel 二进制代码；运行：通过函数指针调用 kernel 函数，传入输入数据及其他参数；目标：RISC-V、NVIDIA、AMD 等 | 让编译好的 kernel 真正运行起来，包括参数封装、并行实例的展开、program 到硬件线程或 core 的映射，以及实际的 launch 与调度 |

总览图下面有一条注：Triton 有一套自动选择后端的机制，在 Compile 层级开始之前会确认唯一的后端，并根据这个后端生成唯一的一份 ELF 文件和 launcher 代码，在对应的硬件上运行。

这种分层设计让同一份 kernel 逻辑可以在不同的设备和 grid 配置下复用。它同时意味着，性能不只由 kernel 代码本身决定，还取决于高层的算子语义在编译和运行过程中怎样被具体化：并行与内存访问在哪些阶段被逐层确定，最终的 launch 方式是否与底层硬件的执行模型相匹配。

## Python DSL 层级：`@triton.jit` 与 `JITFunction`

Python DSL 是 Triton kernel 的入口。这一层的关键在于 kernel 并不在这里被立即执行。为此 Triton 引入了 `@triton.jit`：开发者定义函数并加上这个装饰器时，Triton 捕获函数的 Python AST 或 bytecode，把它封装成一个 `JITFunction` 对象。这个对象只描述"怎样生成 kernel"，真正的编译与执行要到函数被调用时才触发，由此实现延迟执行和跨硬件复用。

### 装饰器做了什么

```python
@triton.jit
def kernel(x, y):
    # kernel code
    pass
```

Python 执行这段代码时，`@triton.jit` 这个装饰器被调用，`kernel` 函数对象作为参数传入 `jit()` 函数，等价于：

```python
# Invoke the decorator and reassign the value
kernel = triton.jit(kernel)
```

`jit()` 的代码如下，省略号是原文省去的部分。它的返回类型是 `Union[JITFunction[T], Callable[[T], JITFunction[T]]]`：

```python
def decorator(fn: T) -> JITFunction[T]:
    assert callable(fn)
    if os.getenv("TRITON_INTERPRET", "0") == "1":
        ...
    else:
        return JITFunction(
            fn,
            version=version,
            do_not_specialize=do_not_specialize,
            do_not_specialize_on_alignment=do_not_specialize_on_alignment,
            debug=debug,
            noinline=noinline,
            repr=repr,
            launch_metadata=launch_metadata,
        )

if fn is not None:
    return decorator(fn)
...
```

`jit()` 返回一个 `JITFunction` 实例，它取代了原来的 `kernel` 函数对象，变量名 `kernel` 现在指向这个 `JITFunction` 实例。这正是 Python 装饰器的做法：以函数为输入，返回一个语义被重新定义的新对象。在 Triton 中，这个新对象就是 `JITFunction`。

### `JITFunction` 的初始化

创建 `JITFunction` 实例时会调用它的 `__init__`。这一步不涉及任何真正的代码生成和设备执行，它完成的是后面所有编译和运行阶段都要依赖的三件事：收集元信息、对参数建模、提取 kernel 的 Python 源码。

对函数语义和参数结构建模：

```python
self.fn = fn
self.signature = inspect.signature(fn)
```

提取 kernel 的 Python 源码：

```python
src = textwrap.dedent(inspect.getsource(fn))
src = src[re.search(r"^def\s+\w+\s*\(", src, re.MULTILINE).start():]
```

`inspect.getsource(fn)` 取出函数的源码，`textwrap.dedent` 去掉公共的前导缩进，正则表达式定位到 `def` 那一行的开头并从那里截取，装饰器那一行被去掉。上面只列出了 `__init__` 中与这三件事相关的几行。初始化完毕后，原来的 `kernel` 变量指向 `JITFunction` 实例。

### `kernel[grid](...)`：`__getitem__` 与 `run`

到这一步为止，仍然停留在 Python DSL 层。`@triton.jit` 的作用是把一个普通的 Python 函数变成可以被实例化的 kernel 描述体（`JITFunction`）。这时函数只是算法意图的一种抽象表示，`tl.load`、`program_id`、`BLOCK_SIZE` 这些算子语义只描述"高层的算子行为加上并行结构"，还不是真实的计算。

用户执行 `kernel[grid](...)` 时，Python DSL 层捕获 kernel 的 grid 形状和运行参数，并把它们与 kernel 的参数绑定。基于 Python 的魔术方法（magic method）机制，表达式 `obj[key]` 会被解释为调用 `obj.__getitem__(key)`，所以 `kernel[grid]` 调用的是 `JITFunction.__getitem__(grid)`：

```python
class JITFunction(KernelInterface[T]):
    ...

class KernelInterface(Generic[T]):
    run: T

    def __getitem__(self, grid) -> T:
        return lambda *args, **kwargs: self.run(
            grid=grid,
            warmup=False,
            *args,
            **kwargs,
        )
```

`__getitem__` 返回一个 lambda，它捕获了 grid 参数；调用这个 lambda 时，它调用 `self.run(grid=grid, warmup=False, *args, **kwargs)`。这里的 `self` 是 `JITFunction` 实例，所以调用的是 `JITFunction.run`。

`JITFunction.run` 完成 kernel 的编译、缓存和运行，并返回编译好的 kernel（`CompiledKernel` 类的实例）。它的流程是：先执行 `create_binder`；然后判断 kernel 缓存是否命中，未命中时先编译 kernel；接着判断 `warmup`，为假时运行 kernel；最后返回 kernel。

```mermaid
flowchart LR
    A["create_binder"] --> B{"Kernel Cache?"}
    B -- "False" --> C["Kernel compile"]
    C --> D{"warmup?"}
    B -- "True" --> D
    D -- "False" --> E["Kernel run"]
    E --> F["Return Kernel"]
    D -- "True" --> F
```

`JITFunction.run` 的代码如下，省略号是原文省去的部分：

```python
def run(self, *args, grid, warmup, **kwargs):
    ...
    # compile the kernel
    src = self.ASTSource(self, signature, constexprs, attrs)
    kernel = self.compile(src, target=target, options=options.dict)
    ...
    kernel.run(grid_0, grid_1, grid_2, stream, kernel.function, kernel.packed_metadata,
               launch_metadata, self.CompiledKernel.launch_enter_hook, self.CompiledKernel.launch_exit_hook,
               *bound_args.values())

    return kernel
```

`JITFunction.run` 先查找缓存的 kernel；没有缓存时，生成 `ASTSource` 并交给后端编译，得到可执行的 kernel。在 `warmup=False` 的情况下，编译好的 kernel 会被立即 launch 执行，完成真正的计算。这样的设计既支持延迟执行和参数缓存，也支持在第一次调用时即时编译并运行。

其中 `self.compile` 和 `kernel.run` 分别是关键的编译入口和运行入口。`self.compile` 在 `create_binder` 函数中被初始化，实际指向 `triton.compiler.compile` 函数。

从 `JITFunction.run()` 被调用起，控制权从 Python 的抽象算子语义转交给 Triton 编译器。编译器随后执行优化、向量化、内存布局调整和代码生成，把高层抽象逐步转换成可以在具体硬件上运行的 kernel 程序。

### 从 Python 源码到 Python AST

编译各阶段的产物用一个向量加法 kernel 作例子，这个例子贯穿到本章的 cubin：

```python
@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)
```

完整的管线是：

```
Python 源码 → Python AST → TTIR → TTGIR → LLIR → PTX → cubin
```

`ast.parse(src)` 之后得到标准的 Python 抽象语法树，这时还没有进入 Triton 的领域：

```python
Module(
  body=[
    FunctionDef(
      name='add_kernel',
      args=arguments(
        args=[
          arg(arg='x_ptr'),
          arg(arg='y_ptr'),
          arg(arg='output_ptr'),
          arg(arg='n_elements'),
          arg(arg='BLOCK_SIZE', annotation=Attribute(value=Name(id='tl'), attr='constexpr')),
        ],
        ...
      ),
      body=[
        Assign(targets=[Name(id='pid')], value=Call(func=Attribute(value=Name(id='tl'), attr='program_id'), keywords=[keyword(arg='axis', value=Constant(value=0))])),
        Assign(targets=[Name(id='block_start')], value=BinOp(left=Name(id='pid'), op=Mult(), right=Name(id='BLOCK_SIZE'))),
        Assign(targets=[Name(id='offsets')], value=BinOp(left=Name(id='block_start'), op=Add(), right=Call(func=Attribute(value=Name(id='tl'), attr='arange'))))),
        Assign(targets=[Name(id='mask')], value=Compare(left=Name(id='offsets'), ops=[Lt()], comparators=[Name(id='n_elements')])),
        Assign(targets=[Name(id='x')], value=Call(func=Attribute(value=Name(id='tl'), attr='load'))),
        Assign(targets=[Name(id='y')], value=Call(func=Attribute(value=Name(id='tl'), attr='load'))),
        Assign(targets=[Name(id='output')], value=BinOp(left=Name(id='x'), op=Add(), right=Name(id='y'))),
        Expr(value=Call(func=Attribute(value=Name(id='tl'), attr='store'))),
      ],
    )
  ]
)
```

这份树里全是纯 Python 的结构：`Assign`、`BinOp`、`Call`、`Compare`。所有 Triton 语义（`tl.load`、`tl.program_id` 等）还是 `Call(func=Attribute(...))` 形式的 AST 节点，尚未解析。`CodeGenerator`（`ast.NodeVisitor` 的子类）随后遍历这些节点，把它们逐个翻译成 TTIR。

## Compile 层级：五个关键步骤

进入编译阶段后，编译器接手的不再是 Python 的函数调用，而是一份可供分析和优化的高层 IR 表示。编译器基于这份表示规划计算顺序、优化内存布局、执行向量化，最后生成能在目标硬件上高效运行的 kernel。编译过程包含五个关键步骤：

1. 初始化目标后端。编译器首先根据目标硬件平台（例如 CPU、GPU）创建唯一的后端实例。
2. 注册编译阶段（`add_stages()`）。基于上一步确定的后端，通过 `add_stages()` 方法注册一系列用于适配这种硬件架构的编译阶段（stage），每个阶段对应一次中间表示的转换。
3. 生成 TTIR（`make_ir()`）。编译器调用 `make_ir()` 方法，把 Python AST 或已有的 IR 源文件转换成初始的 Triton IR（TTIR）。这一步会做基础的优化，例如内联、公共子表达式消除、循环不变式外提，得到一个便于后续优化的中间表示。
4. 沿第 2 步注册的编译阶段逐级翻译，把高层的 TTIR 逐步 lower 成更接近特定硬件的 IR。
5. 生成二进制文件。最后，编译器通过 LLVM 工具链（例如 clang）把 LLVM IR 编译成目标硬件的机器码，生成可执行的二进制文件（例如 `.so` 共享库），完成从高层表示到可执行代码的转换。

编译流程图把这五步画成一条直线：初始化目标后端 → `add_stages()` 根据唯一后端注册特定编译阶段 → `make_ir()` 生成 TTIR → 沿着注册的编译阶段逐级翻译 → 生成二进制文件。编译过程因此不是单纯的代码转换，而是一个多阶段、多层次的优化过程：它要求编译器不仅理解程序的语义，还要把握目标硬件的特性，从高层抽象逐步 lower 到机器码的每一步都靠大量的优化 pass 提升执行效率。

### 后端与驱动的自动发现和延迟激活

在传统的理解里，编译是把一段代码翻译成另一段代码。在 Triton 中，编译的第一步不是 lowering，而是确定语义在哪一种硬件上执行。同一份 TTIR 放到 CPU、CUDA 或 HIP 后端里，`program_id` 的含义、并行展开的方式和内存访问模型都完全不同。所以在执行任何 IR pass 之前，Triton 必须先回答一个更根本的问题：这些算子语义最终要在哪一种硬件执行模型中被解释。为此 Triton 采用了驱动（Driver）与后端（Backend）自动发现、延迟激活、运行时判定的机制，让后面的每个编译阶段都建立在唯一而且一致的硬件语义假设之上。

**后端的注册。** Triton 被 import 时，Python 加载 `triton/__init__.py`，进而触发加载 `triton/runtime/__init__.py`、`triton/runtime/driver.py` 和 `triton/backends/__init__.py`。发现后端的代码如下：

```python
backends = _discover_backends()

def _discover_backends():
    backends = dict()
    root = os.path.dirname(__file__)
    for name in os.listdir(root):
        if not os.path.isdir(os.path.join(root, name)):
            continue
        if name.startswith('__'):
            continue
        compiler = _load_module(name, os.path.join(root, name, 'compiler.py'))
        driver = _load_module(name, os.path.join(root, name, 'driver.py'))
        backends[name] = Backend(_find_concrete_subclasses(compiler, BaseBackend),
                                 _find_concrete_subclasses(driver, DriverBase))
    return backends
```

`_discover_backends` 扫描 backends 目录，跳过非目录项和以 `__` 开头的目录，加载每个后端的 `compiler.py` 和 `driver.py` 模块，从中找出各后端的 `BaseBackend` 子类和 `DriverBase` 子类，再把每个后端的名称映射到全局的 `backends` 字典。这时不创建任何 Driver 和 Backend 的实例。

**驱动的延迟初始化和激活。** Driver 表示当前运行环境中可用的硬件驱动。Triton 用 `DriverConfig` 管理当前活跃的 Driver：

```python
class DriverConfig:
    def __init__(self):
        self.default = LazyProxy(_create_driver)
        self.active = self.default
    ...

driver = DriverConfig()
```

此时 `driver.active` 并不是一个 Driver 实例，而是一个 `LazyProxy`，它内部只保存了构造函数 `_create_driver`。`LazyProxy` 是一个延迟初始化的类，等到第一次被访问时才创建具体后端的实例对象（例如 `CPUDriver`）：

```python
class LazyProxy:
    def __init__(self, init_fn):
        self._init_fn = init_fn
        self._obj = None
```

执行 `kernel[grid](...)` 时，`JITFunction.run` 第一次通过 `driver.active` 访问运行时驱动对象。如果在此之前已经有代码访问过 `driver.active`，例如 `@triton.autotune` 在初始化阶段触发了访问，就以更早的那一次为准。这时 `LazyProxy` 才触发 `_create_driver()`：它遍历 `backends` 字典，调用各后端的 `is_active()`（例如 `CPUDriver.is_active()`），判断当前硬件是否可用，找到唯一返回 `True` 的 Driver 并将它实例化。

```python
def run(self, *args, grid, warmup, **kwargs):
    ...
    # parse options
    device = driver.active.get_current_device()

def _create_driver():
    actives = [x.driver for x in backends.values() if x.driver.is_active()]
    if len(actives) != 1:
        raise RuntimeError(f"{len(actives)} active drivers ({actives}). There should only be one.")
    return actives[0]()
```

活跃的 Driver 必须恰好一个，否则 `_create_driver` 抛出 `RuntimeError`。

**根据 Driver 确定 Backend。** Backend 表示针对某一类 target 的编译后端。在编译阶段（`compile()`）中：

```python
def compile(src, target=None, options=None):
    if target is None:
        target = driver.active.get_current_target()
    backend = make_backend(target)
```

调用者没有给出 `target` 时，由 `driver.active.get_current_target()` 决定当前的 target。以 CPU 驱动为例：

```python
    def get_current_target(self):
        cpu_arch = llvm.get_cpu_tripple().split("-")[0]
        return GPUTarget("cpu", cpu_arch, 0)
```

这个 target 描述三项内容：backend 类型（这里是 `"cpu"`）、架构（`cpu_arch`）和设备编号（`0`）。`make_backend` 据此选出唯一支持这个 target 的 Backend 类，并将它实例化：

```python
def make_backend(target):
    actives = [x.compiler for x in backends.values() if x.compiler.supports_target(target)]
    if len(actives) != 1:
        raise RuntimeError(
            f"{len(actives)} compatible backends for target ({target.backend}) ({actives}). There should only be one.")
    return actives[0](target)
```

兼容的 Backend 同样必须恰好一个。靠这套自动发现、延迟初始化和运行时判定的机制，Triton 在不暴露复杂配置的前提下适配不同的硬件环境，这也是同一份 Triton kernel 代码能够跨 CPU、CUDA、HIP 执行的基础前提。多后端的架构见 [02-导论-编译器架构与多后端适配](02-导论-编译器架构与多后端适配.md)。

### 编译阶段的注册与 `stages` 的语义

确定 Backend 以后，调用 `backend.add_stages()` 注册这个后端的编译阶段：

```python
# run compilation pipeline
stages = dict()
backend.add_stages(stages, options)
```

`add_stages()` 是抽象方法。每个后端目录里都有 `compiler.py` 和 `driver.py` 两个文件，各后端实现自己的编译阶段；运行时根据 Backend 实例的实际类型，动态调用对应后端类的 `add_stages` 方法。以 Triton 的 CPU 后端为例：

```python
def add_stages(self, stages, options):
    stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options)
    stages["ttcir"] = lambda src, metadata: self.make_ttcir(src, metadata, options)
    stages["tttcir"] = lambda src, metadata: self.make_tttcir(src, metadata, options)
    stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options)
    stages["asm"] = lambda src, metadata: self.make_asm(src, metadata, options)
    stages["so"] = lambda src, metadata: self.make_so(src, metadata, options)
```

**`stages` 是什么样的抽象。** 抽象基类对 `add_stages` 方法的说明在 `triton/python/triton/backends/compiler.py` 中：

```
Populates `stages` dictionary with entries of the form:
ir_name [str] => Function[(src: str, metadata: dict) -> str|bytes]
Stages will be run sequentially (in insertion order) and can
communicate using `metadata`.
All stages are expected to return a `str` object, except for the
last stage which returns a `bytes` object for execution by the launcher.
```

也就是说，`stages` 是一个从 IR 扩展名到编译函数的映射，类型是 `dict[str, Callable[[str, dict], str|bytes]]`。它在调用 `add_stages()` 之前是一个空的 `dict()`，调用之后由后端填入编译管线。

它的含义是一个有序的编译阶段注册表。每个 key 是这个阶段输出文件的后缀（例如 `"ttir"`），value 是执行这个阶段转换的可调用对象。Python 的 dict 从 3.7 起保证插入顺序，所以 `stages` 天然就是一个有序的 pipeline。

使用 `stages` 的是 `triton/python/triton/compiler/compiler.py` 中的 `compile()` 函数：

```python
for ext, compile_ir in list(stages.items())[first_stage:]:
    next_module = compile_ir(module, metadata)   # 执行这一阶段的转换
    module = next_module                          # 输出变下一阶段的输入
```

每一轮迭代里，当前的 IR（`module`）被 `compile_ir` 转换成下一级的 IR，再赋给 `module`，进入下一轮，形成一条链：`ttir → ttgir → llir → ptx → cubin`。

**`stages["..."] = ...` 的语义是注册一个编译阶段。** 以 `stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options)` 为例，这一行向编译管线里插入一个名为 `"llir"` 的阶段，该阶段的转换逻辑由 `self.make_llir` 完成。`"llir"` 是阶段名，也是输出文件的后缀（`.llir`），用于缓存文件的命名和 `first_stage` 的定位；右边的 lambda 是这个阶段的转换函数，签名必须符合 `(str, dict) -> str|bytes`。

**最后一个阶段：`make_so`。** `self.make_so(src, metadata, options)` 是 CPU 后端最后一个阶段的转换函数，可以对照 AMD 后端的 `make_hsaco` 来理解：

```python
def make_hsaco(src, metadata, options):
    hsaco = amd.assemble_amdgcn(src, options.arch, target_features)
    # ...链接...
    return ret  # bytes
```

`make_so` 接收 LLVM IR 文本（或汇编文本），调用 LLVM 工具链把它编译成 `.so` 共享库的二进制 bytes。这是从文本 IR 到可执行二进制代码的最后一步，之后这份 bytes 会通过 `ctypes.cdll.LoadLibrary` 加载成 Python 可以调用的函数。它返回的是 `bytes`，符合上面引用的约定：所有阶段都返回 `str`，只有最后一个阶段返回供 launcher 执行的 `bytes`。

### 生成 TTIR

后端注册好阶段之后，编译器生成初始的 TTIR：

```python
module = src.make_ir(options, codegen_fns, module_map, context)
```

`make_ir` 把 Python AST 转换成 Triton IR（TTIR）。本章后面在 CPU 上运行的 softmax 算子，生成的 `tt.ir` 的一部分如下：

```
module {
  tt.func public @softmax_kernel_2(
      %arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %arg2: i32
    ) attributes { noinline = false } {

    %c1024_i32 = arith.constant 1024 : i32

    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c1024_i32 : i32

    %2 = tt.make_range
      { start = 0 : i32, end = 1024 : i32 }
      : tensor<1024xi32>

    %3 = tt.splat %1 : i32 -> tensor<1024xi32>
    %4 = arith.addi %3, %2 : tensor<1024xi32>

    %5 = tt.splat %arg2 : i32 -> tensor<1024xi32>
    %6 = arith.cmpi slt, %4, %5 : tensor<1024xi32>

    %7 = tt.splat %arg0
      : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>

    %8 = tt.addptr %7, %4
      : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>

    %9 = tt.load %8, %6
      : tensor<1024x!tt.ptr<f32>>

    %10 = "tt.reduce"(%9)
      <{ axis = 0 : i32 }> ({
        ^bb0(%arg3: f32, %arg4: f32):
          %19 = arith.maxnumf %arg3, %arg4 : f32
          tt.reduce.return %19 : f32
      })
      : (tensor<1024xf32>) -> f32

    ...
  }
}
```

这份 IR 里的操作与 Python 源码的对应关系，和下面向量加法的对照表是同一套：`tt.get_program_id x` 对应 `tl.program_id(0)`；`tt.make_range {start = 0, end = 1024}` 对应 `tl.arange(0, 1024)`；`tt.splat` 把标量广播成张量；`tt.addptr` 是指针加偏移；`tt.load %8, %6` 带着掩码 `%6` 加载；`"tt.reduce"` 沿 `axis = 0` 做规约，区域里的合并函数是 `arith.maxnumf`，也就是求这一行的最大值，结果是一个标量 `f32`。

TTIR 是算子级的 IR，与硬件无关。所有类型都是 `tensor<N x dtype>`，有 `tt.load`、`tt.store`、`tt.dot` 这样的高级算子，但没有线程、block、warp 这些 GPU 硬件概念。向量加法 kernel 的 TTIR 如下，这个例子里 `BLOCK_SIZE` 是 1024：

```mlir
module {
  tt.func public @add_kernel(
    %arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
    %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32},
    %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32},
    %arg3: i32
  ) attributes {noinline = false} {
    %c1024_i32 = arith.constant 1024 : i32
    %0 = tt.get_program_id x : i32                    // pid = tl.program_id(0)
    %1 = arith.muli %0, %c1024_i32 : i32               // block_start = pid * BLOCK_SIZE
    %2 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>  // tl.arange(...)
    %3 = tt.splat %1 : i32 -> tensor<1024xi32>         // 广播标量→张量
    %4 = arith.addi %3, %2 : tensor<1024xi32>          // offsets = block_start + arange
    %5 = tt.splat %arg3 : i32 -> tensor<1024xi32>      // 广播 n_elements
    %6 = arith.cmpi slt, %4, %5 : tensor<1024xi32>     // mask = offsets < n_elements
    %7 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %8 = tt.addptr %7, %4 : tensor<1024x!tt.ptr<f32>>  // x_ptr + offsets
    %9 = tt.load %8, %6 : tensor<1024x!tt.ptr<f32>>    // tl.load(..., mask=mask)
    // ...对称的 y_ptr load...
    %13 = arith.addf %9, %12 : tensor<1024xf32>        // output = x + y
    tt.store %15, %13, %6 : tensor<1024x!tt.ptr<f32>>  // tl.store(..., mask=mask)
    tt.return
  }
}
```

**Python 与 TTIR 的翻译对照：**

| Python / Triton DSL | TTIR |
|---------------------|------|
| `tl.program_id(0)` | `tt.get_program_id x : i32` |
| `tl.arange(0, 1024)` | `tt.make_range {start=0, end=1024} : tensor<1024xi32>` |
| `pid * BLOCK_SIZE` | `arith.muli %pid, %c1024_i32` |
| `offsets < n_elements` | `arith.cmpi slt, %4, %5` |
| `tl.load(ptr, mask=mask)` | `tt.load %ptr, %mask` |
| `tl.store(ptr, val, mask=mask)` | `tt.store %ptr, %val, %mask` |
| `x + y` | `arith.addf %x, %y` |
| scalar → broadcast | `tt.splat %scalar -> tensor<...>` |
| ptr + offset | `tt.addptr %ptr, %offset` |

TTIR 方言里各个操作的语义见 [06-MLIR基础设施与TTIR](06-MLIR基础设施与TTIR.md)。

### 沿着 stage 逐级转换

TTIR 是 Triton 编译流程中最后一个仍然显式保留 Triton DSL 专有语义的 IR 层。在这一层里，`program_id`、非结构化的 mask、指针算术以及 tensor 级算子仍以高层抽象的形式存在。以上面 softmax 的 TTIR 为例，`tt.load` 的 mask 参数 `%6` 并不是控制流或标量条件，它在 TTIR 中表达的是向量级的谓词化（predication）语义：向量中每个 lane 根据 mask 的布尔值决定是否从内存加载数据，所有 lane 都在同一条指令下并行执行。

```
%9 = tt.load %8, %6 : tensor<1024x!tt.ptr<f32>>
```

LLVM IR 本身采用单线程、显式控制流的执行模型，无法直接表达隐式的并行实例（`program_id`）和数据级的谓词化（`mask`）这些语义；而且 TTIR 无法一次 lower 到目标二进制。Triton 因此引入以 stage 为单位的分阶段编译机制，在每个 stage 中组合多种 MLIR dialect 的 pass，逐步把算子语义转换成可执行的语义。

stage 并不严格等价于某一个 IR dialect，它是 Triton 为了组织 lowering 过程而定义的逻辑编译阶段。每个 stage 可能涉及多个 dialect 的协同转换，它的输出作为下一阶段的输入，直到最终生成 LLVM IR，再由后端编译成面向目标架构的可加载的二进制（通常以 ELF 形式存在）。

不同后端（例如 CPU、CUDA）各自定义 stage 序列和 pass 组合。在 Triton 的 CPU 后端中，`make_llir` 阶段会引入 `vector-to-SCF`、`SCF-to-CF` 以及把 `program_id` 映射到 LLVM IR 的 pass，把隐式的并行和向量语义逐步转换成 LLVM 可以接受的控制流和标量、向量操作：

```python
def make_llir(self, src, metadata, options):
    ...
    cpu.passes.ttcpuir.add_vector_to_scf(pm, True, 1, False)
    ...
    passes.convert.add_scf_to_cf(pm)
    cpu.passes.ttcpuir.add_program_id_to_llvmir(pm)
```

编译完成后，Triton 把生成的中间 IR、目标二进制和相关元数据缓存起来，并返回一个 `CompiledKernel` 对象。这个对象不是可以直接执行的函数，而是包含二进制句柄、ABI 绑定信息和运行时元数据的封装，留给后面的 kernel launch 阶段使用。

从工程的角度看，stage 的存在使 Triton 得以在保持 DSL 表达能力的同时逐步向低层 IR 过渡；从编译器设计的角度看，这是一个语义逐级消解（semantic erosion）的过程。dialect 与 pass pipeline 的整体设计见 [03-导论-Dialect与Pass流水线](03-导论-Dialect与Pass流水线.md)。

下面在 NVIDIA 后端上看向量加法 kernel 从 TTIR 开始每一级的产物。NVIDIA 后端的阶段序列是 `ttir → ttgir → llir → ptx → cubin`，其中 TTGIR、LLIR、PTX、cubin 分别由 `make_ttgir()`、`make_llir()`、`make_ptx()`、`make_cubin()` 输出。

#### TTGIR：给每个 tensor 标注数据分布

TTGIR 由 `make_ttgir()` 输出。它在 TTIR 的基础上引入 GPU 硬件抽象：数据分布的 layout（`#ttg.blocked`）、warp 数、CTA 数等。算子的结构几乎没有变化，但每个 `tensor` 类型多了一个 layout 标注。

```mlir
#blocked = #ttg.blocked<{          // 数据分布策略：
  sizePerThread = [4],              //   每个线程算 4 个元素
  threadsPerWarp = [32],            //   每个 warp 32 线程
  warpsPerCTA = [4],                //   每个 CTA 4 个 warp
  order = [0]                       //   沿 dim=0 离散分布
}>

module attributes {
  "ttg.num-ctas" = 1 : i32,
  "ttg.num-warps" = 4 : i32,       // 硬件映射参数
  ttg.target = "cuda:90",
  "ttg.threads-per-warp" = 32 : i32
} {
  tt.func public @add_kernel(...) {
    %c1024_i32 = arith.constant 1024 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c1024_i32 : i32
    %2 = tt.make_range {end = 1024 : i32, start = 0 : i32}
      : tensor<1024xi32, #blocked>   // 每个 tensor 都带上了 #blocked layout
    %3 = tt.splat %1 : i32 -> tensor<1024xi32, #blocked>
    %4 = arith.addi %3, %2 : tensor<1024xi32, #blocked>
    %5 = tt.splat %arg3 : i32 -> tensor<1024xi32, #blocked>
    %6 = arith.cmpi slt, %4, %5 : tensor<1024xi32, #blocked>
    // ... load/store 全部标注了 tensor<...x..., #blocked> ...
    tt.store %15, %13, %6 : tensor<1024x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
```

**TTIR 到 TTGIR 的核心变化：**

| 变化点 | 说明 |
|--------|------|
| `#ttg.blocked<...>` | 每个 tensor 增加了数据分布描述，规定了 1024 个元素如何分散到 4×32=128 条物理线程上 |
| `ttg.num-warps` / `ttg.num-ctas` | module 属性新增 GPU 硬件配置参数 |
| `ttg.target` | 标记目标硬件架构（如 `cuda:90`） |
| `ttg.*` ops | 引入 GPU 专有算子：`ttg.barrier`（同步）、`ttg.warp_specialize`（warp 特化）等 |

layout 系统的设计见 [07-TTGIR设计](07-TTGIR设计.md)，TTIR 到 TTGIR 的转换过程见 [09-TTIR到TTGIR的lowering](09-TTIR到TTGIR的lowering.md)。

#### LLIR：指针运算和向量操作显式化

LLIR 由 `make_llir()` 输出，是 MLIR 的 LLVM dialect。高级算子（`tt.load`、`arith.addf` 等）被 lower 成 LLVM 风格的指令，指针操作、向量化和地址计算全部显式化。

```llvm
llvm.func @add_kernel(%arg0: !llvm.ptr<1>, %arg1: !llvm.ptr<1>,
                       %arg2: !llvm.ptr<1>, %arg3: i32) {
  %c9_i32 = llvm.mlir.constant(9 : i32) : i32                      // 常量
  %pid = nvvm.read.ptx.sreg.ctaid.x : i32                          // cta id（硬件寄存器读）
  %block_start = llvm.mul %pid, %c9_i32 : i32                      // 整数乘法
  %offsets = llvm.add %block_start, %c9_i32 : i32                  // 整数加法
  %mask = llvm.icmp "slt" %offsets, %arg3 : i32                    // 比较
  %x_ptr = llvm.getelementptr %arg0[%block_start]                  // 指针偏移
             : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32
  %x_vec = llvm.load %x_ptr : !llvm.ptr<1> -> vector<4xf32>        // 向量化加载
  %x_scalar = llvm.extractelement %x_vec[%c0_i32 : i32]
             : vector<4xf32>                                        // 从向量中提取标量
  %y_scalar = ...                                                   // 对称
  %output = llvm.fadd %x_scalar, %y_scalar : f32                   // 浮点加
  llvm.store %output, %out_ptr : !llvm.ptr<1>, f32                 // 存储
  llvm.return
}
```

这段清单是示意性的，其中的常量和个别名字与前面的 TTIR 清单没有逐项对应（例如常量写的是 9）。

**TTGIR 到 LLIR 的核心变化：**

| 变化点 | 说明 |
|--------|------|
| `tensor<1024xf32, #blocked>` → `vector<4xf32>` | 按 blocked layout 拆成每线程的向量 |
| `tt.load` / `tt.store` → `llvm.load` / `llvm.store` | 带上显式的 `getelementptr` 地址计算 |
| `tt.get_program_id` → `nvvm.read.ptx.sreg.ctaid.x` | 从 IR 算子 lower 为直接读 GPU 硬件寄存器 |
| `#blocked` layout 消失 | 数据分布已在 lowering 过程中"物理化"为向量操作 |

TTGIR 到 LLVM IR 的转换在 [12-指令选择](12-指令选择.md) 中展开。

#### PTX：NVIDIA GPU 的汇编

PTX 由 `make_ptx()` 输出。MLIR 的 LLVM dialect 被翻译为 NVIDIA GPU 的中间汇编语言（PTX，Parallel Thread Execution），是文本形式，不是二进制。

```ptx
.visible .entry add_kernel(
    .param .u64 add_kernel_param_0,     // x_ptr
    .param .u64 add_kernel_param_1,     // y_ptr
    .param .u64 add_kernel_param_2,     // output_ptr
    .param .u32 add_kernel_param_3      // n_elements
) {
    .reg .pred  %p<4>;                  // 谓词寄存器
    .reg .b32   %r<20>;                 // 32-bit 通用寄存器
    .reg .f32   %f<8>;                  // 32-bit 浮点寄存器
    .reg .b64   %rd<8>;                 // 64-bit 地址寄存器

    ld.param.u64    %rd1, [add_kernel_param_0];   // 加载参数
    ld.param.u64    %rd2, [add_kernel_param_1];
    ld.param.u64    %rd3, [add_kernel_param_2];
    ld.param.u32    %r1, [add_kernel_param_3];

    mov.u32     %r2, %tid.x;            // 线程 id
    mov.u32     %r3, %ctaid.x;          // block id
    mov.u32     %r4, %ntid.x;           // block 内线程数

    mad.lo.s32  %r5, %r3, %r4, %r2;    // 全局线程索引
    setp.lt.s32 %p1, %r5, %r1;         // mask = tid < n_elements

    shl.b32     %r6, %r5, 2;           // 偏移量 = tid * 4 (sizeof float)
    add.s64     %rd4, %rd1, %r6;       // x_addr = x_ptr + offset
    add.s64     %rd5, %rd2, %r6;       // y_addr = y_ptr + offset
    add.s64     %rd6, %rd3, %r6;       // out_addr = output_ptr + offset

    ld.global.f32   %f1, [%rd4], %p1;  // 条件加载 x
    ld.global.f32   %f2, [%rd5], %p1;  // 条件加载 y
    add.f32         %f3, %f1, %f2;     // output = x + y
    st.global.f32   [%rd6], %f3, %p1;  // 条件存储

    ret;
}
```

**LLIR 到 PTX 的核心变化：**

| 变化点 | 说明 |
|--------|------|
| `llvm.func` → `.visible .entry` | PTX 入口函数声明 |
| `llvm.load` → `ld.global.f32` | 全局内存加载指令 |
| `llvm.store` → `st.global.f32` | 全局内存存储指令 |
| `llvm.fadd` → `add.f32` | 浮点加法指令 |
| `llvm.icmp` → `setp.lt.s32` | 比较 → 谓词寄存器 |
| mask → `%p1`（谓词化执行） | `ld.global.f32 ..., %p1` 表示条件执行 |
| 引入寄存器声明 | `.reg .pred`, `.reg .b32`, `.reg .f32`, `.reg .b64` |

#### cubin：GPU 可执行的二进制

cubin 由 `make_cubin()` 输出。PTX 通过 NVIDIA 的 `ptxas` 汇编器翻译为 GPU 可执行的二进制代码（ELF 格式），无法直接阅读：

```
\x7fELF\x02\x01\x01\x03\x00\x00\x00...（二进制数据流）
```

可以通过 `cuobjdump -sass` 把它反汇编为 SASS（机器码级的指令），查看最终的硬件指令。从 LLVM IR 到 PTX 再到 CUBIN 的过程见 [15-后端代码发射](15-后端代码发射.md)。

#### 各阶段产物对照

| 阶段 | 产物 | 产出函数 | 核心特征 |
|------|------|----------|----------|
| **Python 源码** | `str` | 用户手写 | `@triton.jit`, `tl.load`, `tl.program_id` |
| **Python AST** | `ast.AST` | `ast.parse(src)` | `FunctionDef`, `Assign`, `Call`，纯 Python 树 |
| **TTIR** | MLIR text | `ast_to_ttir()` | `tt.load`, `tt.store`, `tensor<N x dtype>`，硬件无关的算子 IR |
| **TTGIR** | MLIR text | `make_ttgir()` | 同上，加上 `#ttg.blocked<...>` layout 和 `ttg.num-warps`，加入 GPU 数据分布 |
| **LLIR** | MLIR text | `make_llir()` | `llvm.load`, `llvm.getelementptr`, `vector<4xf32>`，显式的指针和向量 |
| **PTX** | text | `make_ptx()` | `ld.global.f32`, `setp.lt.s32`, `mad.lo.s32`，NVIDIA GPU 汇编 |
| **cubin** | bytes | `make_cubin()` | ELF 二进制，直接交给 CUDA driver 执行 |

表中 TTIR 一行的产出函数写作 `ast_to_ttir()`，前文 `compile()` 的代码里调用的是 `src.make_ir(...)`，两个名字指的是同一步：把 Python AST 变成 TTIR。

#### program 到硬件线程的映射

把这几级 IR 放在一起，可以看出一个 program 实例怎样一步步对应到硬件线程。

- 在 TTIR 里，并行实例只由 `tt.get_program_id` 隐式地表达，一个块是 `tensor<1024x...>`，没有线程的概念。
- 在 TTGIR 里，`#ttg.blocked` 规定 1024 个元素怎样分布到线程上：每个线程 4 个元素，每个 warp 32 个线程，每个 CTA 4 个 warp，合计 128 条线程。模块属性给出 CTA 数、warp 数和每个 warp 的线程数。
- 在 LLIR 里，`tt.get_program_id` 变成读硬件寄存器 `nvvm.read.ptx.sreg.ctaid.x`，带 layout 的 `tensor<1024xf32, #blocked>` 变成每条线程手里的 `vector<4xf32>`。
- 在 PTX 里，线程编号、块编号和块内线程数分别来自寄存器 `%tid.x`、`%ctaid.x`、`%ntid.x`，全局线程索引由 `mad.lo.s32` 一条指令算出。
- 在 CPU 后端上，并行实例由 launcher 里的 OpenMP 循环展开，program 的坐标作为参数追加到 kernel 函数参数表的末尾，见本章后面的"Host 与 Device 的协同"一节。

## Runtime 层级：`CompiledKernel` 的延迟初始化

TTIR 经历多阶段的 lowering、最终生成目标架构的二进制代码之后，kernel 的计算逻辑已经完整并且可以执行，但并行实例的展开、参数从 Python 到设备的传递、线程或 core 的调度仍然要由运行时系统负责。这些由 Runtime 层级完成。

编译阶段创建 `CompiledKernel` 对象时，会调用它的 `__init__`。这时 `self.kernel`、`self.metadata` 和 `self.asm` 都已经初始化；运行时相关的 `self.run`、`self.module` 和 `self.function` 还没有初始化，启动 kernel 函数的代码也还没有生成。

`CompiledKernel` 同样使用延迟初始化，流程如下图所示。`kernel[grid]` 触发 `JITFunction.run`，后者调用 `kernel.run`；`kernel` 是 `CompiledKernel` 对象，对 `run` 属性的访问被 `__getattribute__` 拦截，先执行 `_init_handles`，把 `self.run` 设为后端的 launcher 实例（例如 `CPULauncher`）；随后被调用的就是 `CPULauncher.__call__`。`_init_handles` 里做两件事：launcher 调用 `make_launcher` 生成启动代码并初始化 `self.run`；`load_binary` 初始化 `self.function` 和 `self.module`。

```mermaid
flowchart LR
    A["kernel[grid]"] --> B["JITFunction.run"]
    B --> C["kernel.run"]
    C --> D["__getattribute__"]
    D --> E["_init_handles：self.run 设为后端的 launcher 实例"]
    E --> F["CPULauncher.__call__"]
    D --> G["launcher 调用 make_launcher 生成启动代码，初始化 self.run"]
    D --> H["load_binary 初始化 self.function 和 self.module"]
```

`CompiledKernel` 定义了 `__getattribute__`，它会拦截所有的属性访问（例如 `kernel.run`）。于是调用 `kernel.run()` 时，`__getattribute__` 先通过 `_init_handles` 完成初始化，再返回 `self.run` 对象：

```python
def __getattribute__(self, name):
    if name == 'run':
        self._init_handles()
    return super().__getattribute__(name)

def _init_handles(self):
    ...
    self.run = driver.active.launcher_cls(self.src, self.metadata)
    ...
    self.module, self.function, self.n_regs, self.n_spills = driver.active.utils.load_binary(
        self.name, self.kernel, self.metadata.shared, device)
```

到这里，运行时相关的 `self.run`、`self.module`、`self.function` 被初始化，供后面使用。`_init_handles` 里做的三件事分述如下。

### 初始化 `self.run`

**确定 device。**

```python
device = driver.active.get_current_device()
```

做法与前面确定活跃驱动相同。

**初始化 `launcher_cls`。** `_create_driver()` 遍历 `backends` 字典，调用各后端的 `is_active()`。找到激活的后端之后，`actives[0]()` 把它实例化（例如 `CPUDriver()`）并执行 `__init__`，`launcher_cls` 在这时被初始化：

```python
class CPUDriver(DriverBase):
    def __init__(self):
        self.utils = CPUUtils()
        self.launcher_cls = CPULauncher
        super().__init__()
```

**创建 launcher。** 实例化时已经在 `__init__` 里设置了 `self.launcher_cls = CPULauncher`，所以

```python
self.run = driver.active.launcher_cls(self.src, self.metadata)
```

通过 `launcher_cls` 类创建一个启动器实例（`CPULauncher`，或者 CUDA 后端的 `CudaLauncher`），并返回给 `self.run`。在 `CPULauncher` 实例化的过程中，会通过调用 `make_launcher` 函数生成启动 kernel 的代码。

### 初始化 `self.module` 和 `self.function`

调用 `load_binary` 函数获取二进制内容以及 `self.function`，后者是 kernel 函数的函数指针，也就是可以调用的地址：

```python
def load_binary(self, name, kernel, shared_mem, device):
    with tempfile.NamedTemporaryFile(mode="wb", suffix=".so") as f:
        f.write(kernel)
        f.flush()
        import ctypes
        lib = ctypes.cdll.LoadLibrary(f.name)
        fn_ptr = getattr(lib, name)
        # 获取kernel函数的指针，后续传给launch()
        fn_ptr_as_void_p = ctypes.cast(fn_ptr, ctypes.c_void_p).value
        return (lib, fn_ptr_as_void_p, 0, 0)
```

这是 CPU 后端的 `load_binary`：它把 kernel 的二进制内容写进一个后缀为 `.so` 的临时文件，用 `ctypes.cdll.LoadLibrary` 加载这个文件，按名字取出 kernel 函数，再把函数指针转成 `c_void_p`。返回的四元组 `(lib, fn_ptr_as_void_p, 0, 0)` 依次赋给 `self.module`、`self.function`、`self.n_regs`、`self.n_spills`。

### 生成启动代码并初始化 `self.launch`

通过 `launcher_cls` 类创建启动器实例（`CPULauncher`）时调用 `__init__`，其中会调用 `make_launcher` 函数。这个函数生成启动器的 C++ 代码，用来解析 Python 参数，并真正调用用户写的 kernel 函数；随后通过 `_build` 函数把这段 C++ 代码编译为共享库，并作为 Python 模块加载；最后初始化 `self.launch`。

```python
    def __init__(self, src, metadata):
        ids = {"ids_of_const_exprs": src.fn.constexprs if hasattr(src, "fn") else tuple()}
        constants = src.constants if hasattr(src, "constants") else dict()
        cst_key = lambda i: src.fn.arg_names.index(i) if isinstance(i, str) else i
        constants = {cst_key(key): value for key, value in constants.items()}
        signature = {cst_key(key): value for key, value in src.signature.items()}
        src = make_launcher(constants, signature, ids)
        mod = compile_module_from_src(src, "__triton_cpu_launcher")
        self.launch = mod.launch
```

`make_launcher` 接收三个参数：常量参数下标的集合 `ids`、常量的值 `constants` 和函数签名 `signature`。`constants` 和 `signature` 原本以参数名为 key，`cst_key` 把参数名换成它在参数列表里的下标。生成的源码经 `compile_module_from_src` 编译并加载成名为 `__triton_cpu_launcher` 的模块，模块里的 `launch` 函数赋给 `self.launch`。原文正文说编译这一步由 `compile_native` 中的 `_build` 函数完成，代码里调用的入口是 `compile_module_from_src`。

## Host 与 Device 的协同：以 Triton-CPU 为例

到这里，编译和运行时初始化的流程已经分析完：一次 Triton kernel 调用怎样从 Python DSL 出发，跨越语言的层级，最终生成可以在真实硬件上并行执行的 kernel 动态库；启动代码怎样生成、编译成共享库并被使用。但在具体的硬件架构上执行 Triton kernel 的流程还没有串起来，尤其是数据从 Host 到 Device 的传输和 kernel 的执行机制。

这里选择 Triton-CPU 作为例子。Triton-CPU 是 Triton 框架在 CPU 环境下的运行时实现，它让用户在没有 GPU 的机器上运行 Triton kernel，同时保持与 GPU 版本类似的 Python DSL 编程体验。选择它有两个原因：与 GPU 相比，CPU 的内存访问模型和线程调度机制更直观，便于说明数据传输、调度和执行的整体流程；它也不依赖特定的 GPU 硬件和驱动，概念性的分析更通用。

### 通用运行流程

`kernel[grid]` 完成编译流程、执行到 `kernel.run` 时，`kernel.run` 已经被初始化为 `CPULauncher` 对象，Python 调用它的 `call` 方法。所以 `kernel.run(...)` 等价于 `CPULauncher.call(...)`，也等价于 `self.launch(*args, **kwargs)`：

```python
    def call(self, *args, **kwargs):
        self.launch(*args, **kwargs)
```

在 `CPULauncher.__init__` 中，Triton 通过 `compile_module_from_src` 函数把生成的 C++ 启动代码编译为一个 Python 扩展共享对象（`.so`），并利用 `importlib` 动态加载为 Python 模块。这个模块在初始化阶段注册了用于 kernel 启动的 C++ 接口，所以 `self.launch` 实际上是对 `__triton_launcher.cpp` 中 `launch()` 函数的 Python 绑定入口。

kernel 调用过程中，Python 一侧传入的张量数据与运行参数被封装并传递至 `launch()` 函数。C++ 一侧由它完成参数解析、并行实例（program）展开以及 CPU 执行调度，并通过已绑定的 kernel 函数指针调用编译生成的 kernel 代码，从而在 CPU 硬件上完成实际计算。

下面以 softmax 算子为例，说明从 Python 数据传入到 CPU 上 kernel 执行完成的完整流程。

### softmax kernel 与调用

```python
@triton.jit
def softmax_kernel(
    output_ptr,           # 输出指针 (*fp32)
    input_ptr,            # 输入指针 (*fp32)
    input_row_stride,     # 输入行步长 (i32)
    output_row_stride,    # 输出行步长 (i32)
    n_cols,               # 列数 (i32)
    BLOCK_SIZE: tl.constexpr,  # 块大小 (编译时常量)
):
    row_idx = tl.program_id(0)
    # ... softmax 计算逻辑
```

生成随机输入数据，形状是 (1823, 781)：

```python
x = torch.randn(1823, 781, dtype=torch.float32, device='cpu')
```

调用 kernel：

```python
def softmax(x):
    n_rows, n_cols = x.shape  # n_rows=1823, n_cols=781
    BLOCK_SIZE = triton.next_power_of_2(n_cols)  # 1024
    y = torch.empty_like(x)
    softmax_kernel[(n_rows,)](
        y,                    # output_ptr
        x,                    # input_ptr
        x.stride(0),          # input_row_stride = 781
        y.stride(0),          # output_row_stride = 781
        n_cols,               # n_cols = 781
        BLOCK_SIZE=BLOCK_SIZE, # BLOCK_SIZE = 1024 (编译时常量)
    )
    return y
```

`n_cols` 是 781，向上取到 2 的幂得到 `BLOCK_SIZE = 1024`。grid 是 `(1823,)`，kernel 里用 `tl.program_id(0)` 取行号，每个 program 处理一行。

### 运行入口：`JITFunction.run` 传出的参数

用户代码调用 `softmax_kernel[(1823,)]`，等价于进入 `JITFunction.run`，它调用 `kernel.run`，各个实参的取值如下：

```python
kernel.run(grid_0, grid_1, grid_2, stream, kernel.function, kernel.packed_metadata,
           launch_metadata, self.CompiledKernel.launch_enter_hook, self.CompiledKernel.launch_exit_hook,
           *bound_args.values())
# grid[0],      # 1823
# grid[1],      # 1
# grid[2],      # 1
# stream,       # None
# kernel.function,  # kernel 函数指针 (void*)，此时还没有被更新
# kernel.packed_metadata,
# launch_metadata,
# None,  # self.CompiledKernel.launch_enter_hook
# None,  # self.CompiledKernel.launch_exit_hook
# *args  # (y, x, 781, 781, 781, 1024)
```

### Backend 调用：`CPULauncher.call`

`kernel.run` 是 `CPULauncher` 对象，`kernel.run(...)` 就是 `CPULauncher.call(...)`。它收到的参数依次是：

```python
class CPULauncher:
    def call(self, *args, **kwargs):
        # args[0]  gridX = 1823
        # args[1]  gridY = 1
        # args[2]  gridZ = 1
        # args[3]  stream = None (PyObject*)
        # args[4]  function = 0x78711f27c320 (kernel 函数指针, void*)，后续会被运行时代码使用
        # args[5]  packed_metadata = <PyObject*>
        # args[6]  launch_metadata = <PyObject*>
        # args[7]  launch_enter_hook = None (PyObject*)
        # args[8]  launch_exit_hook = None (PyObject*)
        # args[9]  y (torch.Tensor, PyObject*)
        # args[10] x (torch.Tensor, PyObject*)
        # args[11] input_row_stride = 781 (int32_t)
        # args[12] output_row_stride = 781 (int32_t)
        # args[13] n_cols = 781 (int32_t)
        # args[14] block_size = 1024
        self.launch(*args, **kwargs)  # 调用编译后的 C++ launch 函数
```

前九个是 grid 的三个维度、stream、kernel 函数指针和四个元数据或钩子参数，后面六个是 kernel 的实参。`self.launch` 调用的是编译后的 C++ `launch` 函数。

### 启动入口：生成的 `launch` 函数

`__triton_launcher.cpp` 是生成的启动器代码，包含 `launch` 函数，作为 Python 入口点。它的结构分三部分：

```cpp
// 1. 定义 kernel 函数指针类型，此时函数的参数类型需要和kernel.so的形参一一对应
using kernel_ptr_t = void(*)(...参数类型...);

// 2. 并行执行函数 (run_omp_kernels)
static void run_omp_kernels(int gridX, int gridY, int gridZ, int num_threads,
                            kernel_ptr_t kernel_ptr, ...实际参数...) {
    // 使用 OpenMP 并行执行
    #pragma omp parallel for
    for (size_t i = 0; i < N; ++i) {
        (*kernel_ptr)(...参数..., x, y, z, gridX, gridY, gridZ);
    }
}

// 3. Python C API 入口函数
static PyObject* launch(PyObject* self, PyObject* args) {
    // 解析 Python 参数
    // 提取指针信息
    // 调用 run_omp_kernels
}
```

`run_omp_kernels` 的"实际参数"是 `make_launcher(constants, signature, ids)` 传进来的 `signature` 的各项。以 softmax 为例，签名是 `{'output_ptr': '*fp32', 'input_ptr': '*fp32', 'input_row_stride': 'i32', 'output_row_stride': 'i32', 'n_cols': 'i32', 'BLOCK_SIZE': 'constexpr'}`。

softmax 测试用例实际生成的 `__triton_launcher.cpp` 中，`launch` 函数的代码如下：

```cpp
// 生成的函数签名
static PyObject* launch(PyObject* self, PyObject* args) {
    ...
    // 1. 提取 kernel 函数指针
    kernel_ptr_t kernel_ptr = reinterpret_cast<kernel_ptr_t>(pKrnl);
    // kernel_ptr = 函数地址 0x78711f27c320，此时函数指针的地址和self.function的地址一致
    // 因此运行时，程序可以跳转到正确的kernel函数

    ...
    // 2. 调用并行执行函数
    // BLOCK_SIZE为常数，因此不生成
    run_omp_kernels(gridX, gridY, gridZ, num_threads, kernel_ptr,
                    ptr_info0.dev_ptr,  // void* output_ptr
                    ptr_info1.dev_ptr,  // void* input_ptr
                    arg2,               // input_row_stride = 781
                    arg3,               // output_row_stride = 781
                    arg4);              // n_cols = 781
}
```

`launch` 函数先从 Python 参数中提取 kernel 函数指针 `pKrnl`，转成 `kernel_ptr_t` 类型；这个地址与 `self.function` 的地址一致，运行时程序因此可以跳转到正确的 kernel 函数。然后它调用 `run_omp_kernels`。`BLOCK_SIZE` 是编译时常数，虽然出现在 Python 侧的参数里（`args[14]`），生成的 `launch` 函数不把它传给 `run_omp_kernels`。

### 并行执行：`run_omp_kernels`

```cpp
static void run_omp_kernels(
    int gridX,      // 1823
    int gridY,      // 1
    int gridZ,      // 1
    int num_threads,
    kernel_ptr_t kernel_ptr,  // 0x7f8a2c001000
    void* arg0,     // output_ptr = 0x7f8a1d000000
    void* arg1,     // input_ptr = 0x7f8a1c000000
    int32_t arg2,   // input_row_stride = 781
    int32_t arg3,   // output_row_stride = 781
    int32_t arg4    // n_cols = 781
) {
    // 1. 生成所有 grid 点坐标
    ...

    // 2. OpenMP 并行执行
    #pragma omp parallel for schedule(static) num_threads(max_threads)
    for (size_t i = 0; i < 1823; ++i) {
        const auto [x, y, z] = all_grids[i];
        // x = 0..1822, y = 0, z = 0

        // 3. 调用实际的 kernel 函数
        (*kernel_ptr)(
            arg0,   // output_ptr = 0x7f8a1d000000
            arg1,   // input_ptr = 0x7f8a1c000000
            arg2,   // input_row_stride = 781
            arg3,   // output_row_stride = 781
            arg4,   // n_cols = 781
            x,      // 当前行索引 (0..1822)
            y,      // 0
            z,      // 0
            1823,   // gridX
            1,      // gridY
            1       // gridZ
        );
    }
}
```

`run_omp_kernels` 先生成所有 grid 点的坐标，再用一条 `#pragma omp parallel for` 循环把 1823 次迭代分给多个线程。每次迭代取出一组坐标 `(x, y, z)`，这里是 `x = 0..1822`、`y = 0`、`z = 0`，然后通过函数指针调用 kernel 函数：前面 5 个实参是 kernel 自己的参数，后面 6 个是 program 的坐标 `x`、`y`、`z` 和网格的大小 `gridX`、`gridY`、`gridZ`。

两段清单里的函数指针数值不同（`0x78711f27c320` 和 `0x7f8a2c001000`），这里按原文各自保留。它们要说明的是同一个对应关系：传给 `run_omp_kernels` 的 `kernel_ptr` 就是 `_init_handles` 中 `load_binary` 返回的 `self.function`。

### kernel 函数的调用接口

编译出的 kernel 函数在 IR 中的签名如下：

```
define void @softmax_kernel(ptr %0, ptr %1, i32 %2, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i32 %8, i32 %9, i32 %10)
```

参数一共 11 个，正好对应 `run_omp_kernels` 函数中调用 kernel 函数时传入的参数个数：前 5 个是 `output_ptr`、`input_ptr` 和三个 `i32`（两个行步长和 `n_cols`），后 6 个是 program 的坐标 `x`、`y`、`z` 和网格大小 `gridX`、`gridY`、`gridZ`。这就是 Triton 编译以及不同 grid 并行运行在真实硬件上的全流程。这部分对用户是隐藏的，用户写算法时不需要考虑复杂的硬件适配。

## 小结

Triton 的性能并非只由 kernel 算法本身决定，而是由编译优化、IR 设计、后端建模、自动调优（autotune）以及运行时启动策略等多个环节协同决定。

一次 kernel 调用经过三段。`@triton.jit` 把 Python 函数变成 `JITFunction`，`kernel[grid](...)` 触发 `JITFunction.run`。编译器先确定唯一的 Driver 和 Backend，按 Backend 注册的 `stages` 把 Python AST 变成 TTIR，再逐级 lower 成二进制，结果封装成 `CompiledKernel`。第一次访问 `kernel.run` 时 `_init_handles` 加载二进制并生成 launcher 代码，launcher 把 grid 展开成对 kernel 函数的一系列调用，program 的坐标和网格大小作为参数传给 kernel。

熟悉 kernel 的全生命周期，本质上是在学习怎样与编译器协作：把算法语义、并行结构和硬件约束以显式、结构化、可分析的方式编码到中间表示和调度模型中。

本章取材自兆松科技（武汉）有限公司的博客文章《Triton Kernel 全流程揭秘：从编译到运行》（2026 年 1 月 9 日）及其附录中的《编译各阶段 IR 产物详解》和《stages 抽象与 stage 注册语义解析》两部分，[原文链接](https://www.terapines.com/articles/2026-01-09-Triton-Kernel-%E5%85%A8%E6%B5%81%E7%A8%8B%E6%8F%AD%E7%A7%98%EF%BC%9A%E4%BB%8E%E7%BC%96%E8%AF%91%E5%88%B0%E8%BF%90%E8%A1%8C/)。

