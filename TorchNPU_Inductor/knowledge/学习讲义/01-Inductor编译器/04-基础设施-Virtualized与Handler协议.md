# 04 基础设施：Virtualized 与 Handler 协议

Inductor 的 IR 不是一份静态的数据结构，而是一组 Python 闭包（closure）。lowering 阶段为每个计算节点创建一个 `inner_fn`，闭包体里写的是 `ops.load(...)`、`a + b`、`ops.store(...)` 这样的调用。此后的依赖分析、操作计数、值域分析（value range analysis）和代码生成都要读这份 IR，做法是把同一个闭包再执行一遍，只是在执行之前把它调用的 `ops` 换成一个 handler。handler 是实现了 `OpsHandler` 协议的对象，它决定这次执行里每个操作产生什么结果。本章讲这套机制的两个部分：`Virtualized<T>` 提供线程局部、随 `with` 语句自动切换和恢复的全局上下文，模块级对象 `V` 是它对外的统一入口；`OpsHandler[T]` 协议规定 handler 必须实现的一组操作方法，`OpsValue`、`OpsWrapper`、`CSEProxy` 等类负责把闭包里的一个 `a + b` 送到当前 handler，再把它变成目标代码。

这一章的输入是 lowering 产生的 IR 闭包，输出是对闭包的解释结果：读写依赖的集合、操作计数、值域范围，或者 Triton、C++ 的代码字符串。闭包怎样创建见 [07-Lowering-从FX图到Inductor-IR](07-Lowering-从FX图到Inductor-IR.md)，闭包在 IR 数据结构里的位置见 [05-中间表示-数据结构与设计思想](05-中间表示-数据结构与设计思想.md)。本章用 `a + b` 作为贯穿的例子，它是 `exp(A + B)` 里加法的那一步；下面会从 `a + b` 这行 Python 表达式开始，一直追到它成为 Triton kernel 里的一行计算代码。

## 编译器怎样在各阶段之间共享上下文

任何多遍（multi-pass）编译器都需要在各个阶段之间共享全局上下文。传统的编译器实现有三种管理方式：

| 方式 | 做法 | 缺点 |
|---|---|---|
| 显式参数传递 | 每个函数签名都携带一个 `context` 或 `pass_data` 参数 | 调用链越深，需要逐层传递这个参数的函数越多 |
| 全局变量 | 直接定义模块级变量 | 多线程不安全，嵌套编译场景容易出错 |
| 单例对象 | 用一个全局单例（如 LLVM 的 `LLVMContext`）封装所有状态 | 切换上下文需要手动保存和恢复，遗漏一处就出 bug |

GCC 和 LLVM 分别是其中两种做法的代表。GCC 用全局变量，源码中到处都是 `current_function_decl`、`cfun`、`input_location`；LLVM 用显式传递，几乎所有 API 都要求传入 `LLVMContext&`。两条路都能工作，但各有上面列出的痛点。Inductor 选的是另一种做法：动态作用域（dynamic scoping）。

### 动态作用域

动态作用域是一个很早就有的概念，最早可以追溯到 Lisp 语言的 `fluid-let` 和 Scheme 的 `parameterize`。它的规则是：变量的值不取决于它在源码中的词法位置，而取决于运行时的调用栈（call stack）。

在静态作用域（Python、C、Java 采用的规则，也叫词法作用域，lexical scope）下，函数里一个自由变量的值由函数定义处的词法环境决定：

```python
x = 10
def foo():
    print(x)  # 打印 10，取决于定义时的词法环境
```

在动态作用域（Lisp 的 `fluid-let`，或 Inductor 的 `V.ops`）下，同一个函数在不同时刻被调用，看到的值可以不同：

```python
# 伪代码：动态作用域
handler = DefaultHandler

def inner_fn():       # inner_fn 不知道当前 handler 是什么
    handler.add(a, b) # 取决于谁在调用它、运行时绑定了什么

with set_handler(RecordLoadStore()):  # 动态绑定 handler
    inner_fn()   # 此处 handler = RecordLoadStore

with set_handler(CSEProxy(...)):      # 动态绑定另一个 handler
    inner_fn()   # 此处 handler = CSEProxy
```

这段伪代码里 `inner_fn` 被调用了两次。它自己不知道当前 handler 是什么，每次用的是进入 `with` 块时绑定的那一个。

Inductor 对这条规则的用法是：IR 的循环体（loop body）本质上是一个 Python callable（闭包），内部调用 `ops.add()`、`ops.load()`、`ops.store()` 等方法。只要 `ops` 的实际行为可以在运行时切换，同一个闭包就能被多次执行，每次产生不同的结果，分别用于依赖分析、值域推断和代码生成。这就是 Inductor 的 define-by-run 方式：IR 不是一个数据结构，而是一个 Python callable，它的语义由当前活跃的 handler 决定。

## Virtualized<T> 的实现

源码位置：`torch/_inductor/virtualized.py:107-153`。

```python
class Virtualized(Generic[T]):
    """
    Implements a global variable that redirects via thread local variable
    (NB: construct this class to create the global variable; this is not
    a singleton class!)
    """

    def __init__(self, vname: str, default: Union[Callable[[], T], type[NullHandler]]):
        self._vname = vname
        self._key: str = f"__torchinductor_{vname}"
        self._default = default

    def _set_handler(self, value: T) -> AbstractContextManager[None]:
        prior = self._get_handler(False)
        setattr(threadlocal, self._key, value)

        @contextmanager
        def ctx():
            try:
                yield
            finally:
                self._set_handler(prior)

        return ctx()

    def _get_handler(self, check_poisoned: bool = True) -> T:
        try:
            value = getattr(threadlocal, self._key)
            if check_poisoned and value is _PoisonedVirtual:
                raise RuntimeError(
                    f"Attempt to use poisoned virtualized value '{self._vname}'."
                )
            return value
        except AttributeError:
            return self._default()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._get_handler(), name)
```

这个类不到 50 行，可以按存储、设值、取值、属性转发四部分来看。

### 存储：线程局部对象

```python
threadlocal = local()  # virtualized.py:86
```

所有 handler 的当前值都存储在这个线程局部对象上。`threading.local()` 保证每个线程有独立的命名空间，多线程编译时互不干扰。这也是 Inductor 和 GCC 的一个区别：GCC 的 `current_function_decl` 是真正的全局变量，Inductor 的 `V.graph` 则是线程局部的。

### 设值：_set_handler 保存旧值并返回 context manager

```python
def _set_handler(self, value: T) -> AbstractContextManager[None]:
    prior = self._get_handler(False)   # 保存旧值
    setattr(threadlocal, self._key, value)  # 设新值

    @contextmanager
    def ctx():
        try:
            yield
        finally:
            self._set_handler(prior)   # 恢复旧值

    return ctx()
```

`_set_handler` 分三步工作：先把当前值保存到 `prior`，再设置新值，最后返回一个 context manager，它在 `with` 块退出时恢复 `prior`。因此嵌套使用是安全的，每一层退出时恢复的都是进入这一层之前的值：

```python
with V.set_ops_handler(handler_A):        # push A
    # V.ops = handler_A
    with V.set_ops_handler(handler_B):    # push B (prior = A)
        # V.ops = handler_B
        pass
    # V.ops = handler_A (自动恢复)
# V.ops = 之前的 handler (自动恢复)
```

### 取值：_get_handler 与默认工厂

```python
def _get_handler(self, check_poisoned: bool = True) -> T:
    try:
        value = getattr(threadlocal, self._key)
        if check_poisoned and value is _PoisonedVirtual:
            raise RuntimeError(...)
        return value
    except AttributeError:
        return self._default()
```

如果线程局部存储中没有对应的键，`_get_handler` 就调用构造时传入的 `default` 工厂函数。对大多数上下文来说，默认工厂是 `NullHandler`，它是一个任何属性访问都会抛出 `AttributeError` 的哨兵（sentinel）对象；对 `V.choices` 来说，默认工厂是 `_choices_default()`，一个延迟初始化的函数。

`check_poisoned` 参数决定是否检查 `_PoisonedVirtual` 这个哨兵值，这个检查和子进程编译有关。编译发生在子进程中时，父进程的 `V` 状态不会（也不应该）被子进程继承；Inductor 把子进程中的所有虚拟化值都设为 `_PoisonedVirtual`，子进程一旦读取它们就会得到 `RuntimeError`，因此不会误读父进程的上下文。

### 属性转发：__getattr__

```python
def __getattr__(self, name: str) -> Any:
    return getattr(self._get_handler(), name)
```

`__getattr__` 把属性访问转发到当前 handler 上。以 `V.graph.sizevars` 为例，先从 threadlocal 取出当前的 handler（比如一个 `GraphLowering` 实例），再在那个实例上查找 `sizevars`。对调用者来说，`V.graph` 和直接持有一个 `GraphLowering` 引用没有区别，只是这个值可以在运行时随时切换。

### Virtualized 的输入和输出

`Virtualized<T>` 本身没有显式的数据流。它不接收函数参数，也不返回计算结果，它承担的是一个隐式上下文（implicit context）的角色：

```
写入（设值）:  V.set_xxx(value)   → 值存入 threadlocal
读取（取值）:  V.xxx              → 从 threadlocal 读取当前值
代理访问:    V.xxx.some_method() → 从 threadlocal 取值，调用其方法
```

编译器里的符号表栈（symbol table stack）是同类结构：进入一个新作用域时压入新的符号表，离开时弹出。两者不同的是，Inductor 这里存放的不是变量名到类型的映射，而是任意类型的“当前上下文”。

## V 管理的全局上下文

### _V：统一入口

源码位置：`torch/_inductor/virtualized.py:336-411`（下文只写文件名）。

`_V` 是 Inductor 暴露给外部的统一入口，通过 `from torch._inductor.virtualized import V` 导入。它把所有 `Virtualized<T>` 实例的设值和取值操作封装成属性和方法：

```python
class _V:
    # re-export 常用类型
    MockHandler = MockHandler
    KernelFormatterHandler = KernelFormatterHandler
    WrapperHandler = WrapperHandler

    # 设值方法 — 直接委托到对应 Virtualized 实例的 _set_handler
    set_ops_handler = _ops._set_handler
    set_graph_handler = _graph._set_handler
    set_kernel_handler = _kernel._set_handler
    set_fake_mode = _fake_mode._set_handler
    # ... 更多

    # 取值方法 — 通过 property 实现
    @property
    def ops(self) -> OpsHandler[Any]:
        return _ops._get_handler()

    @property
    def graph(self) -> GraphLowering:
        return _graph._get_handler()

    @property
    def kernel(self):
        return _kernel._get_handler()
    # ... 更多

V = _V()
```

`_V` 不是 `Virtualized` 的子类，而是一个门面（Facade）：它聚合了所有的 `Virtualized` 实例，对外提供统一的接口。调用者只需要 `import V` 就能访问所有全局上下文，不需要知道内部各个 `Virtualized` 实例的存在。设值方法（`set_ops_handler` 等）直接就是对应实例的 `_set_handler`；取值方法（`ops`、`graph` 等）是 property，每次访问时调用 `_get_handler()` 从 threadlocal 读出当前值。

### 上下文清单

各个 `Virtualized` 实例在模块加载时创建（`virtualized.py:182-213`）：

```
 _ops          = Virtualized("ops",             MockHandler)          # L182
 _graph        = Virtualized("graph",            NullHandler)          # L185
 _real_inputs  = Virtualized("real_inputs",      NullHandler)          # L186
 _fake_mode    = Virtualized("fake_mode",        NullHandler)          # L187
 _kernel       = Virtualized("kernel",           NullKernelHandler)    # L188
 _debug        = Virtualized("debug",            NullHandler)          # L191
 _interpreter  = Virtualized("interpreter",      NullHandler)          # L192
 _aot_compilation = Virtualized("aot_compilation", NullHandler)        # L193
 _current_node = Virtualized("current_node",     NullHandler)          # L194
 _local_buffer_context = Virtualized("local_buffer_context", NullHandler) # L195
 _choices      = Virtualized("choices",          _choices_default)     # L213
```

下表列出 `V` 管理的 12 个全局上下文。前 11 个是上面这些 `Virtualized` 实例；第 12 个 `ops` 是模块级变量，不是 `V` 的属性。

| # | 访问路径 | 类型参数 | 默认值 | 语义 |
|---|---------|---------|--------|------|
| 1 | `V.graph` | `GraphLowering` | `NullHandler` | 当前正在编译的计算图 |
| 2 | `V.kernel` | `NullKernelHandler` | `NullKernelHandler()` | 当前正在 codegen 的 kernel |
| 3 | `V.ops` | `OpsHandler[Any]` | `MockHandler` | 当前 IR 操作处理器 |
| 4 | `V.choices` | `InductorChoices` | 懒初始化 `_choices_default()` | 编译启发式/调优策略 |
| 5 | `V.real_inputs` | `list[Tensor]` | `NullHandler` | 非 fake 的真实输入 |
| 6 | `V.fake_mode` | `FakeTensorMode` | `NullHandler` | Fake tensor 模式 |
| 7 | `V.debug` | `DebugContext` | `NullHandler` | 调试上下文 |
| 8 | `V.interpreter` | `InterpreterShim` | `NullHandler` | FX 解释器 shim |
| 9 | `V.aot_compilation` | `bool` | `NullHandler` | 是否 AOT 编译模式 |
| 10 | `V.current_node` | `fx.Node` | `NullHandler` | 当前处理的 FX 节点 |
| 11 | `V.local_buffer_context` | `LocalBufferContext` | `NullHandler` | 局部 buffer 管理上下文 |
| 12 | `ops`（模块级） | `OpsWrapper` | `OpsWrapper()` | ops 的算术重载入口 |

第 12 项 `ops` 是模块级变量（`virtualized.py:333`），类型是 `OpsWrapper`。它是 `V.ops` 机制的延伸：在 `V.ops` 的基础上增加了 `OpsValue` 运算符重载。IR 代码里 `a * b + c` 这种写法能够工作，就是因为这个模块级变量在背后做了包装和解包（wrap/unwrap）。

### 各上下文的生命周期

| V 上下文 | 创建（set）时机 | 销毁（restore）时机 | 存活范围 | 典型实例数 |
|---------|---------------|-------------------|---------|-----------|
| `V.graph` | `compile_fx.py` 编译开始 | 编译结束 | 整个编译过程（可嵌套子图） | 1 主图 + N 子图 |
| `V.kernel` | `Kernel.__enter__` | `Kernel.__exit__` | 单个 kernel 的 codegen 过程 | 0 或 1 |
| `V.ops` | `Kernel.__enter__` 或分析阶段 | 对应 `with` 块结束 | kernel codegen 或 IR 分析期间 | 0 或 1 |
| `V.choices` | 首次访问时懒初始化 | 编译进程结束 | 整个进程 | 1（全局共享） |
| `V.fake_mode` | `compile_fx.py` 编译开始 | 编译结束 | 整个编译过程 | 0 或 1 |
| `V.current_node` | `GraphLowering.run_node` | 下一个节点 | 单个 FX 节点的处理过程 | 0 或 1 |
| `V.local_buffer_context` | `LocalBufferContext.__enter__` | `__exit__` | kernel codegen 中局部 buffer 使用期间 | 0 或 1 |
| `V.real_inputs` | 仅 minifier/repro | repro 结束 | 很少使用 | 0 或 1 |
| `V.debug` | `DebugContext.__enter__` | `__exit__` | 调试期间 | 0 或 1 |
| `V.aot_compilation` | `compile_fx.py` | 编译结束 | 整个编译过程 | 0 或 1 |
| `V.interpreter` | `InterpreterShim` 使用时 | shim 结束 | loop body 解释执行期间 | 0 或 1 |

表中的 `compile_fx.py` 指 `torch/_inductor/compile_fx.py`。

### 三种使用模式

源码注释（`virtualized.py:17-55`）把这些上下文的用法分成三类。

第一类是隐式参数传递，`V.current_node`、`V.aot_compilation` 是典型代表。它们的值在整个编译过程中可能频繁变化，而深层代码需要读取它们。如果用参数传递，每个函数签名都要加一个 `current_node` 参数；借助 `V` 的动态作用域，深层代码直接写 `V.current_node` 即可，不需要知道这个值从哪里来。

第二类是编译全局状态，`V.graph`、`V.fake_mode` 是典型代表。它们在编译开始时设置一次，编译结束时恢复，在整个编译过程中基本不变（`V.graph` 在子图编译时会临时切换）。它们关联着复杂的内部状态，例如 `V.graph` 持有所有 IR 节点、buffer 映射和调度器，不适合用全局函数替代。

第三类是 define-by-run 的多态解释，`V.ops`、`V.kernel` 是这一类的典型代表。同一个 IR 闭包（loop body callable）被多次执行，每次安装不同的 handler：依赖分析阶段安装 `RecordLoadStore`，代码生成阶段安装 `CSEProxy(TritonOverrides)`。IR 闭包本身不变，改变的只是解释它的方式。

### 与 GCC、LLVM 的对比

| 编译器 | 全局上下文机制 | 典型变量 | 线程安全 | 类型安全 |
|--------|--------------|---------|---------|---------|
| GCC | 全局变量 | `current_function_decl`, `cfun`, `input_location` | 不安全 | 不安全（C 语言） |
| LLVM | 显式传递 `LLVMContext&` | `LLVMContext`, `IRBuilder` | 安全 | 安全（C++） |
| Inductor | `Virtualized<T>` 动态作用域 | `V.graph`, `V.ops`, `V.kernel` | 安全（`threadlocal`） | 安全（泛型 `T`） |

Inductor 的做法同时具备三方面的性质：深层代码可以直接访问 `V.xxx`，不需要逐层传递参数；线程局部存储加上泛型类型参数，保证了线程安全和类型正确；`with V.set_xxx()` 在退出时自动恢复，嵌套使用也安全。

## 三个哨兵对象

`V` 的各个上下文有三个特殊的取值：`NullHandler`、`NullKernelHandler` 和 `_PoisonedVirtual`。它们分别对应三种情况：上下文还没有设置就被使用、没有活跃的 kernel 但需要读 `V.kernel` 的少数属性、在不应该访问的进程里访问。

### NullHandler：未设置时的默认值

源码位置：`torch/_inductor/virtualized.py:91-97`。

```python
class NullHandler:
    """
    Sentinel indicating that a global variable is unset ala None.  Typically,
    attempting to access the global variable before it's set is an error, but with
    NullHandler it won't fail until you try to access an attribute on it.
    """
```

`NullHandler` 是一个完全空的类，没有方法、属性和任何特殊行为。它的作用体现在错误信息上：handler 还没有安装时访问 `V.graph.xxx`，得到的不是 `AttributeError: 'NoneType' object has no attribute 'xxx'`，而是 `AttributeError: 'NullHandler' object has no attribute 'xxx'`。后一条信息明确说明被访问的是一个未设置的虚拟化全局变量。

这是空对象模式（Null Object pattern）的一个变体。经典的空对象模式提供一个“什么都不做”的默认行为；`NullHandler` 则是什么都不提供，并且让错误信息说明原因。它是一个哨兵：存在的目的不是提供功能，而是在错误发生时给出更清晰的诊断。它相当于 C/C++ 里的 `assert(ptr != NULL)` 检查，只不过这个检查由 Python 的属性查找机制自动完成，任何对未初始化上下文的属性访问都会立即失败。

### NullKernelHandler：没有活跃 kernel 时的安全默认值

源码位置：`virtualized.py:156-179`。

```python
class NullKernelHandler(NullHandler):
    """
    We need access `V.kernel.removed_buffers` in DeferredLine class when there
    is no kernel in the context. This happens when codegening the wrapper.
    Initialize `removed_buffers` and `inplaced_to_remove` explicitly so we don't
    need call 'getattr' with default value which is error prone to typo in
    attribute name.
    """

    def __init__(self):
        super().__init__()
        self.removed_buffers = OrderedSet[Any]()
        self.inplaced_to_remove = OrderedSet[Any]()
        self.index_dtype = "tl.int64"

    def get_index_dtype_as_torch_dtype(self):
        import torch
        if self.index_dtype == "tl.int64":
            return torch.int64
        elif self.index_dtype == "tl.int32":
            return torch.int32
        else:
            raise ValueError(f"Unknown dtype: {self.index_dtype}")
```

`NullKernelHandler` 的目的不是让错误尽早暴露，而是在没有 kernel 的时候给出一个正确的默认值。背景是：wrapper 代码生成阶段，编译器已经完成了所有 kernel 的代码生成，`V.kernel` 已经恢复为默认值，没有活跃的 kernel；但生成 wrapper 代码时要读取 `V.kernel.removed_buffers`，也就是记录了哪些 buffer 已经被优化掉的集合。如果默认值是 `NullHandler`，读取 `removed_buffers` 会直接崩溃。`NullKernelHandler` 提供了空的 `removed_buffers`（`OrderedSet()`）和空的 `inplaced_to_remove`，代码在没有活跃 kernel 时查询这些属性，得到的是“没有任何 buffer 被移除”，这在语义上是正确的，不会导致错误的行为。源码注释说明了为什么要显式初始化这两个属性：`DeferredLine` 类在没有 kernel 的上下文中（生成 wrapper 代码时）需要访问 `V.kernel.removed_buffers`；显式初始化之后就不必用带默认值的 `getattr` 去读，那种写法容易在属性名拼错时出错。

`NullKernelHandler` 还提供 `index_dtype = "tl.int64"` 和 `get_index_dtype_as_torch_dtype()` 方法，后者把 `tl.int64` 映射为 `torch.int64`、`tl.int32` 映射为 `torch.int32`，遇到其他值抛出 `ValueError`。索引 dtype 是许多代码路径都需要查询的属性，即使不在 kernel 内部也需要一个合理的默认值。

### _PoisonedVirtual：子进程隔离

源码位置：`virtualized.py:99-104`。

```python
# If a virtualized value is set to _PoisonedVirtual then any attempt to get the
# value will result an an exception being raised. This is useful if we want to
# trap uninitialized reads of virtualized globals - for example when compiling
# in a subprocess we don't want the child reading globals that weren't copied
# from the parent.
_PoisonedVirtual = object()
```

`_PoisonedVirtual` 用于子进程隔离。Inductor 使用子进程编译时（例如 autotuning），父进程的 `threadlocal` 状态不应该被子进程看到，因为子进程可能有完全不同的编译上下文；如果子进程意外读取了父进程残留的 handler，会产生难以追踪的 bug。把所有虚拟化变量的值设为 `_PoisonedVirtual` 之后，子进程中任何对 `V.xxx` 的访问都会触发 `_get_handler()` 里的 `check_poisoned` 检查，抛出：

```
RuntimeError: Attempt to use poisoned virtualized value 'graph'.
```

它比 `NullHandler` 更严格。`NullHandler` 允许读取，只在访问属性时报告“没有设置”；`_PoisonedVirtual` 表示这个值不应该在这里被访问。

### 三者的分工

| 哨兵 | 含义 | 行为 |
|---|---|---|
| `_PoisonedVirtual` | 不应该在这里访问（进程隔离） | `_get_handler` 直接抛出 `RuntimeError` |
| `NullHandler` | 还没有设置就被使用（编程错误） | 读取本身成功，访问它的任何属性时抛出 `AttributeError` |
| `NullKernelHandler` | 没有设置也安全（合理的默认值） | 提供 `removed_buffers`、`inplaced_to_remove`、`index_dtype` 等默认值 |

## 一次编译中各上下文的切换

### 完整时间线

下面以 Triton GPU 后端为例，追踪一次 `torch.compile()` 调用中 `V` 的各个上下文在什么时候设置、什么时候恢复。`compile_fx_inner` 的整体流程见 [01-全景-编译生命周期与数据流](01-全景-编译生命周期与数据流.md)，这里只看 `V` 的状态。

```
compile_fx_inner(graph):
  │
  │  ┌─ with V.set_fake_mode(fake_mode):                # 上下文 6: FakeTensorMode
  │  │  │
  │  │  │  ┌─ with V.set_aot_compilation(True/False):   # 上下文 9: AOT 标志
  │  │  │  │  │
  │  │  │  │  │  ─── Phase 0: 常量折叠（可选） ───
  │  │  │  │  │
  │  │  │  │  │  const_graph = GraphLowering(const_gm, ...)
  │  │  │  │  │  with V.set_graph_handler(const_graph):  # 上下文 1: 临时切换到常量子图
  │  │  │  │  │    const_graph.run()                     #   Lowering 常量子图
  │  │  │  │  │    const_graph.codegen_with_cpp_wrapper()
  │  │  │  │  │  └─ V.graph 恢复为 NullHandler           #   常子图编译结束
  │  │  │  │  │
  │  │  │  │  │  ─── Phase 1: 主图 Lowering ───
  │  │  │  │  │
  │  │  │  │  │  graph = GraphLowering(gm, ...)
  │  │  │  │  │  with V.set_graph_handler(graph):        # 上下文 1: 设置主图
  │  │  │  │  │    │
  │  │  │  │  │    graph.run(*example_inputs)
  │  │  │  │  │    │  │
  │  │  │  │  │    │  │  GraphLowering 继承自 torch.fx.Interpreter，
  │  │  │  │  │    │  │  逐节点遍历 FX Graph：
  │  │  │  │  │    │  │
  │  │  │  │  │    │  for node in fx_graph.nodes:
  │  │  │  │  │    │    with V.set_current_node(node):   # 上下文 10: 当前节点
  │  │  │  │  │    │      result = lowerings[target](*args)
  │  │  │  │  │    │      # 创建 IR 节点（Pointwise, Reduction 等）
  │  │  │  │  │    │      # IR 节点持有 inner_fn（Python 闭包）
  │  │  │  │  │    │      # inner_fn 内部调用 ops.load/add/store
  │  │  │  │  │    │      # 此时 V.ops = MockHandler（默认状态）
  │  │  │  │  │    │
  │  │  │  │  │    │  ─── Phase 2: Scheduling ───
  │  │  │  │  │    │
  │  │  │  │  │    graph.compile_to_fn()
  │  │  │  │  │    │  │
  │  │  │  │  │    │  │  scheduler = Scheduler(graph)
  │  │  │  │  │    │  │  │
  │  │  │  │  │    │  │  │  对每个 IR 节点进行多遍分析：
  │  │  │  │  │    │  │  │
  │  │  │  │  │    │  │  │  ─ 分析 1: 依赖分析 ─
  │  │  │  │  │    │  │  │  with V.set_ops_handler(
  │  │  │  │  │    │  │  │    RecordLoadStore(...)
  │  │  │  │  │    │  │  │  ):                             # 上下文 3: 依赖分析 handler
  │  │  │  │  │    │  │  │    inner_fn(*index_vars)        # ← inner_fn 第 1 次执行
  │  │  │  │  │    │  │  │    # RecordLoadStore 记录读/写依赖
  │  │  │  │  │    │  │  │    # 产出: ReadWrites{reads, writes}
  │  │  │  │  │    │  │  │    V.ops 恢复
  │  │  │  │  │    │  │  │
  │  │  │  │  │    │  │  │  ─ 分析 2: op 计数 ─
  │  │  │  │  │    │  │  │  with V.set_ops_handler(
  │  │  │  │  │    │  │  │    OpCounterCSE(V.MockHandler())
  │  │  │  │  │    │  │  │  ):                             # 上下文 3: 计数 handler
  │  │  │  │  │    │  │  │    inner_fn(*index_vars)        # ← inner_fn 第 2 次执行
  │  │  │  │  │    │  │  │    # 产出: OpCountResult{num_ops}
  │  │  │  │  │    │  │  │    V.ops 恢复
  │  │  │  │  │    │  │  │
  │  │  │  │  │    │  │  │  ─ 分析 3: 值域分析 ─
  │  │  │  │  │    │  │  │  with V.set_ops_handler(
  │  │  │  │  │    │  │  │    ValueRangeAnalysis()
  │  │  │  │  │    │  │  │  ):                             # 上下文 3: 值域 handler
  │  │  │  │  │    │  │  │    inner_fn(*index_vars)        # ← inner_fn 第 3 次执行
  │  │  │  │  │    │  │  │    # 产出: ValueRanges{lower, upper}
  │  │  │  │  │    │  │  │    V.ops 恢复
  │  │  │  │  │    │  │  │
  │  │  │  │  │    │  │  │  ─ 融合决策、拓扑排序 ─
  │  │  │  │  │    │  │  │  根据 ReadWrites 做融合
  │  │  │  │  │    │  │  │  根据 OpCountResult 做是否 realize 的决策
  │  │  │  │  │    │  │  │
  │  │  │  │  │    │  │  │  scheduler.compile()
  │  │  │  │  │    │  │  │  │
  │  │  │  │  │    │  │  │  │  ─── Phase 3: Codegen ───
  │  │  │  │  │    │  │  │  │
  │  │  │  │  │    │  │  │  │  对每个融合后的节点组：
  │  │  │  │  │    │  │  │  │  TritonScheduling.codegen_nodes(nodes)
  │  │  │  │  │    │  │  │  │  │
  │  │  │  │  │    │  │  │  │  │  with TritonKernel(...) as kernel:
  │  │  │  │  │    │  │  │  │  │    │
  │  │  │  │  │    │  │  │  │  │    │  Kernel.__enter__():
  │  │  │  │  │    │  │  │  │  │    │    V.ops   ← CSEProxy(kernel, TritonKernelOverrides())
  │  │  │  │  │    │  │  │  │  │    │    V.kernel ← TritonKernel 实例
  │  │  │  │  │    │  │  │  │  │    │
  │  │  │  │  │    │  │  │  │  │    │  对融合组内每个节点:
  │  │  │  │  │    │  │  │  │  │    │    node.codegen(index_vars)
  │  │  │  │  │    │  │  │  │  │    │    │
  │  │  │  │  │    │  │  │  │  │    │    │  with V.set_ops_handler(
  │  │  │  │  │    │  │  │  │  │    │    │    SimplifyIndexing(
  │  │  │  │  │    │  │  │  │  │    │    │      CSEProxy(...),
  │  │  │  │  │    │  │  │  │  │    │    │      var_ranges
  │  │  │  │  │    │  │  │  │  │    │    │    )
  │  │  │  │  │    │  │  │  │  │    │    │  ):  ← 包装 SimplifyIndexing
  │  │  │  │  │    │  │  │  │  │    │    │    self._body(*index_vars)
  │  │  │  │  │    │  │  │  │  │    │    │                            # ← inner_fn 第 4 次执行
  │  │  │  │  │    │  │  │  │  │    │    │    # 生成 Triton kernel 代码
  │  │  │  │  │    │  │  │  │  │    │    │    # 写入 V.kernel.compute 缓冲区
  │  │  │  │  │    │  │  │  │  │    │    │    V.ops 恢复（去掉 SimplifyIndexing）
  │  │  │  │  │    │  │  │  │  │    │
  │  │  │  │  │    │  │  │  │  │    │  Kernel.__exit__():
  │  │  │  │  │    │  │  │  │  │    │    V.ops   ← 恢复为之前的 handler
  │  │  │  │  │    │  │  │  │  │    │    V.kernel ← 恢复为 NullKernelHandler
  │  │  │  │  │    │  │  │  │  │
  │  │  │  │  │    │  │  │  │  ─── Phase 4: Wrapper Codegen ───
  │  │  │  │  │    │  │  │  │  │
  │  │  │  │  │    │  │  │  │  │  V.kernel = NullKernelHandler（默认值）
  │  │  │  │  │    │  │  │  │  │  V.ops = MockHandler（默认值）
  │  │  │  │  │    │  │  │  │  │
  │  │  │  │  │    │  │  │  │  │  wrapper_code.generate()
  │  │  │  │  │    │  │  │  │  │  → 组装所有 kernel 调用为 Python 函数
  │  │  │  │  │    │  │  │  │  │  → 读取 V.kernel.removed_buffers（安全，返回空集合）
  │  │  │  │  │    │  │  │  │  │
  │  │  │  │  │    │  │  │  │  └─── 编译完成
  │  │  │  │  │    │  │  │
  │  │  │  │  │    │  └─── graph.compile_to_fn() 返回
  │  │  │  │  │    │
  │  │  │  │  │    └─── V.graph 恢复
  │  │  │  │  │
  │  │  │  └─── V.aot_compilation 恢复
  │  │  │
  │  └─── V.fake_mode 恢复
  │
  └─── compile_fx_inner() 返回 compiled_fn
```

### 长生命周期和短生命周期的上下文

时间线显示的规律是：生命周期长的上下文在外层设置，生命周期短的上下文在内层动态切换。

```
外层（长生命周期）:
  V.fake_mode       ─── 整个编译过程
  V.aot_compilation ─── 整个编译过程
  V.graph           ─── 整个编译过程（子图编译时临时切换）
  V.choices         ─── 整个进程（懒初始化，永不销毁）

内层（短生命周期，频繁切换）:
  V.current_node    ─── 单个 FX 节点的处理
  V.ops             ─── 单次分析或单个 kernel 的 codegen
  V.kernel          ─── 单个 kernel 的 codegen
  V.local_buffer_context ─── kernel 内局部 buffer 使用期间
```

### IR 闭包的四次执行

时间线里，同一个 IR 闭包（`inner_fn`）在编译过程中至少被执行四次，每次安装的 `V.ops` handler 不同，产生的作用也不同。下面用一个简单的闭包来追踪这四次执行，各个 handler 的实现在后文分别说明：

```python
def inner_fn(index):
    a = ops.load("buf_a", index)
    b = ops.load("buf_b", index)
    result = a * b + ops.constant(1.0, torch.float32)
    ops.store("buf_out", index, result)
```

#### 第一次执行：依赖分析（RecordLoadStore）

```
Handler: RecordLoadStore (继承自 MockHandler)

执行过程:
  ops.load("buf_a", index)
    → RecordLoadStore.load() → 记录 MemoryDep("buf_a", index) → 返回占位字符串
  ops.load("buf_b", index)
    → RecordLoadStore.load() → 记录 MemoryDep("buf_b", index) → 返回占位字符串
  a * b
    → OpsValue.__mul__ → ops.mul(占位值, 占位值)
    → MockHandler 的字符串路径 → 返回 "buf_a * buf_b" (仅传递值)
  ... + ops.constant(...)
    → MockHandler 的字符串路径 → 返回 "buf_a * buf_b + ops.constant(...)"
  ops.store("buf_out", index, ...)
    → RecordLoadStore.store() → 记录 MemoryDep("buf_out", index)

产出:
  ReadWrites = {
    reads:  { MemoryDep("buf_a", ...), MemoryDep("buf_b", ...) },
    writes: { MemoryDep("buf_out", ...) }
  }
```

`RecordLoadStore` 只关心 `load` 和 `store`，它们是内存访问点，决定了数据依赖。`mul`、`add` 等纯计算操作走 `MockHandler` 的字符串路径，只作为传递值的通道，不产生任何副作用。得到的 `ReadWrites` 用于融合决策和拓扑排序，这一部分见 [08-依赖分析](08-依赖分析.md) 和 [09-融合策略与调度](09-融合策略与调度.md)。

#### 第二次执行：操作计数（OpCounterCSE）

```
Handler: OpCounterCSE (带 CSE 的计数器)

执行过程:
  ops.load("buf_a", index)  → 计数器["load"] += 1
  ops.load("buf_b", index)  → 计数器["load"] += 1
  a * b                     → 计数器["mul"] += 1
  ... + constant            → 计数器["add"] += 1
  ops.store("buf_out", ...) → 计数器["store"] += 1

  注: 如果同一个子表达式出现多次，CSE 会去重，只计一次

产出:
  OpCountResult = { num_ops: 5, ... }
```

调度器用这个计数判断一个 loop body 的计算量是否太大：操作太多时，就先把它实体化（realize）为一个独立的 buffer，避免在融合后的 kernel 中重复计算。操作计数还用于融合盈利性分析（两个计算节点融合后产生的操作数量是否合理）和 kernel 复杂度评估。

#### 第三次执行：值域分析（ValueRangeAnalysis）

```
Handler: ValueRangeAnalysis

执行过程:
  ops.load("buf_a", index)
    → ValueRangeAnalysis.load() → 返回 ValueRanges.unknown()  # 不知 buffer 内容范围
  ops.load("buf_b", index)
    → ValueRangeAnalysis.load() → 返回 ValueRanges.unknown()
  a * b
    → ValueRangeAnalysis.mul() → ValueRanges(-inf, +inf)  # 两个 unknown 相乘仍 unknown
  ... + constant(1.0, float32)
    → ValueRangeAnalysis.add() → ValueRanges(-inf, +inf)

产出:
  ValueRanges = { lower: -inf, upper: +inf }  # 对于未知输入，结果也是未知
```

对内容未知的 buffer，`load` 返回 `ValueRanges.unknown()`，即 `[-inf, +inf]`，后续运算的结果也保持未知。如果输入有已知的范围约束（比如 `buf_a` 是 sigmoid 的输出，范围 `[0, 1]`），值域分析可以推导出更精确的输出范围。分析结果用在下面几处：

- 决定 Triton kernel 的数据类型（是否可以用更低精度），以及 dtype 转换是否安全；
- 在 `SimplifyIndexing` 中简化索引表达式，利用范围信息消除不可能的分支；
- 间接索引的边界检查消除：索引值始终在合法范围内时，省略运行时边界检查；
- 分支消除：`where` 的条件恒为真或恒为假时，消除分支；
- 溢出检测：检测整数运算是否可能溢出。

#### 第四次执行：代码生成（SimplifyIndexing、CSEProxy、TritonKernelOverrides）

```
Handler 链: SimplifyIndexing → CSEProxy → TritonKernelOverrides

执行过程:
  ops.load("buf_a", index)
    → SimplifyIndexing: 简化 index（如果有可化简的 sympy 表达式）
    → CSEProxy.load(): 检查 store cache → 没命中
    → TritonKernel.load(): 生成 "tl.load(buf_a_ptr + index, mask=...)"
    → CSE 分配: CSEVariable("tmp0", dtype=float32)
    → 写入 V.kernel.loads: "tmp0 = tl.load(buf_a_ptr + index, ...);"

  ops.load("buf_b", index)
    → 同上 → CSEVariable("tmp1")

  a * b
    → OpsValue.__mul__ → ops.mul(OpsValue("tmp0"), OpsValue("tmp1"))
    → OpsWrapper: unwrap → _ops.mul("tmp0", "tmp1")
    → CSEProxy._default("mul", ...):
        ① 值域追踪: ValueRangeAnalysis.mul(bounds_tmp0, bounds_tmp1)
        ② 代码生成: TritonKernelOverrides.mul("tmp0", "tmp1") → "tmp0 * tmp1"
        ③ dtype 推导: DtypePropagationOpsHandler.mul(float32, float32) → float32
        ④ CSE 去重: 检查 "tmp0 * tmp1" 是否已存在 → 否
           → V.kernel.compute 追加: "tmp2 = tmp0 * tmp1"
        → 返回 CSEVariable("tmp2")

  ... + constant(1.0, float32)
    → CSEProxy._default("add", ...):
        ① 值域追踪: bounds
        ② 代码生成: "tmp2 + 1.0"
        ③ dtype 推导: float32
        ④ CSE: "tmp3 = tmp2 + 1.0"
        → 返回 CSEVariable("tmp3")

  ops.store("buf_out", index, OpsValue("tmp3"))
    → OpsWrapper: unwrap → CSEProxy.store("buf_out", index, "tmp3")
    → 更新 store cache: {"buf_out": CSEVariable("tmp3")}
    → TritonKernel.store(): 生成 "tl.store(buf_out_ptr + index, tmp3, ...)"
    → 写入 V.kernel.stores: "tl.store(buf_out_ptr + index, tmp3, ...);"

产出:
  V.kernel.loads   ← "tmp0 = tl.load(...); tmp1 = tl.load(...);"
  V.kernel.compute ← "tmp2 = tmp0 * tmp1; tmp3 = tmp2 + 1.0;"
  V.kernel.stores  ← "tl.store(buf_out_ptr + index, tmp3, ...);"
```

这次执行写出的内容分成三部分：`V.kernel.loads` 里的加载代码、`V.kernel.compute` 里的计算代码和 `V.kernel.stores` 里的存储代码。它们组成一个完整的 Triton kernel 的计算部分，再加上 kernel 的框架代码（函数签名、grid 配置等），就是一个可执行的 `@triton.jit` kernel。

#### 四次执行的对比

| 执行 | handler | 产出 | 用途 |
|---|---|---|---|
| 第 1 次（依赖分析） | `RecordLoadStore` | `ReadWrites{reads, writes}` | 融合决策和拓扑排序 |
| 第 2 次（计算量评估） | `OpCounterCSE` | `OpCountResult{num_ops}` | 决定是否 realize |
| 第 3 次（值域推断） | `ValueRangeAnalysis` | `ValueRanges{lower, upper}` | CSE 优化和索引简化 |
| 第 4 次（代码生成） | `SimplifyIndexing`、`CSEProxy`、`TritonOverrides` | 目标语言代码字符串，写入 `V.kernel.compute` | 最终成为 `@triton.jit` kernel |

IR 只定义了一次，也就是 lowering 阶段创建 `inner_fn` 闭包的时候，但它在整个编译过程中被解释了四次。每次解释使用不同的 handler，得到不同类型的结果。IR 不是数据结构，而是 Python callable；handler 的角色不是遍历数据结构的 visitor（访问者），而是解释器。

### V.graph 的嵌套切换：子图编译

`V.graph` 在编译过程中通常是稳定的，只在子图编译时发生嵌套切换。一个典型的例子是 `Conditional` IR 节点，它对应 Python 的 `if/else` 控制流：

```
主图 codegen 中遇到 Conditional IR:
  │
  │  V.graph = 主图 GraphLowering
  │
  ├─ Conditional.codegen(wrapper_code)
  │    │
  │    ├─ 编译 true 分支:
  │    │    with V.set_graph_handler(true_subgraph.graph):  ← 临时切换
  │    │      │  V.graph = true_subgraph
  │    │      │  true_subgraph 内部的 lowering + codegen
  │    │      │  （V.graph.wrapper_code 仍指向主图的 wrapper，因为是共享的）
  │    │    ← 退出 with，V.graph 恢复为主图
  │    │
  │    ├─ 编译 false 分支:
  │    │    with V.set_graph_handler(false_subgraph.graph): ← 临时切换
  │    │      │  V.graph = false_subgraph
  │    │    ← 退出 with，V.graph 恢复为主图
  │    │
  │    └─ 生成 if/else wrapper 代码
  │
  └─ V.graph = 主图 GraphLowering（不变）
```

这种嵌套切换和 GCC 编译内联函数时临时切换 `current_function_decl` 类似。区别在于 Inductor 由 context manager 自动恢复，不会出现 GCC 里那种忘记恢复全局变量的错误。

### V.kernel 的生命周期：单个 kernel 的代码生成

`V.kernel` 的生命周期是所有上下文中最短的，只在单个 kernel 的代码生成期间存在。以 CPU C++ kernel 为例：

```
时间 ──────────────────────────────────────────────────────────────►

  V.kernel = NullKernelHandler (默认空状态)
     │
     │  CppScheduling.codegen_node() 开始
     │
     ├─ CppKernelProxy(kernel_group) 创建（此时还不是 V.kernel）
     │
     ├─ proxy.codegen_nodes(nodes)
     │    └─ codegen_functions()
     │         └─ with kernel_group.new_kernel(CppKernel) as kernel:
     │              │
     │              ├─ CppKernel.__enter__():
     │              │    ├─ V.set_ops_handler(CSEProxy(kernel, CppOverrides()))
     │              │    │       ← V.ops = CSEProxy(CppOverrides)
     │              │    └─ V.set_kernel_handler(kernel)
     │              │           ← V.kernel = CppKernel 实例
     │              │
     │              │  ┌─ V.kernel = CppKernel ───────────────────────────┐
     │              │  │  V.ops = CSEProxy(CppOverrides)                  │
     │              │  │                                                  │
     │              │  │  遍历融合组内所有节点的 inner_fn:                │
     │              │  │    for node in nodes:                            │
     │              │  │      node.codegen(index_vars)                    │
     │              │  │        → inner_fn(*index_vars)                   │
     │              │  │          → ops.load(...) → V.kernel.loads        │
     │              │  │          → ops.add(...) → V.kernel.compute       │
     │              │  │          → ops.store(...) → V.kernel.stores      │
     │              │  │                                                  │
     │              │  │  V.kernel.removed_buffers 被填充                  │
     │              │  │  V.kernel.inplaced_to_remove 被填充              │
     │              │  └──────────────────────────────────────────────────┘
     │              │
     │              ├─ CppKernel.__exit__():
     │              │    ├─ remove_kernel_local_buffers()
     │              │    ├─ V.ops 恢复为 MockHandler
     │              │    └─ V.kernel 恢复为 NullKernelHandler
     │              │
     │              └─ 返回 kernel 实例
     │
     └─ kernel_group.finalize_kernel(proxy, nodes)
        → 组装 kernel 代码（循环嵌套 + loads + compute + stores）

  V.kernel = NullKernelHandler (恢复空状态)
```

`Kernel.__enter__` 的行为是（`torch/_inductor/codegen/common.py:2140-2147`）：

```python
def __enter__(self) -> Self:
    super().__enter__()
    assert self.overrides
    self.exit_stack.enter_context(
        V.set_ops_handler(CSEProxy(self, self.overrides()))
    )
    self.exit_stack.enter_context(V.set_kernel_handler(self))
    return self
```

它用 `contextlib.ExitStack` 管理两个 context manager，即 `V.set_ops_handler` 和 `V.set_kernel_handler`。`ExitStack` 保证退出时按相反的顺序恢复，即使中途发生异常也不会留下没有恢复的状态。kernel 的三段式组织和各个后端 kernel 类的细节见 [14-Kernel代码生成](14-Kernel代码生成.md)。

### V.ops 的切换序列

把 `V.ops` 单独拿出来看，一次编译过程中它经历多次切换。下面是一个简化的切换序列：

```
初始状态:
  V.ops = MockHandler (virtualized.py 中 MockHandler 作为 _ops 的默认工厂)

Scheduler 构造阶段:
  │
  ├─ 依赖分析: with V.set_ops_handler(RecordLoadStore(...)):
  │    V.ops = RecordLoadStore
  │    执行 inner_fn → 收集 ReadWrites
  │  V.ops = MockHandler (恢复)
  │
  ├─ Op 计数: with V.set_ops_handler(OpCounterCSE(MockHandler())):
  │    V.ops = OpCounterCSE
  │    执行 inner_fn → 统计 op 数量
  │  V.ops = MockHandler (恢复)
  │
  ├─ 值域分析: with V.set_ops_handler(ValueRangeAnalysis()):
  │    V.ops = ValueRangeAnalysis
  │    执行 inner_fn → 收集值域范围
  │  V.ops = MockHandler (恢复)
  │
  ├─ 自由符号收集: with V.set_ops_handler(FreeSymbolsOpsHandler()):
  │    V.ops = FreeSymbolsOpsHandler
  │    执行 inner_fn → 收集 sympy 符号
  │  V.ops = MockHandler (恢复)

Scheduler codegen 阶段:
  │
  ├─ Kernel.__enter__():
  │    V.ops = CSEProxy(kernel, TritonKernelOverrides())
  │
  │  ├─ node.codegen():
  │  │    with V.set_ops_handler(
  │  │      SimplifyIndexing(V.get_ops_handler(), var_ranges)
  │  │    ):
  │  │      V.ops = SimplifyIndexing → CSEProxy → TritonKernelOverrides
  │  │      执行 inner_fn → 生成 Triton 代码
  │  │    V.ops = CSEProxy → TritonKernelOverrides (去掉 SimplifyIndexing)
  │
  ├─ Kernel.__exit__():
  │    V.ops = MockHandler (恢复)

Wrapper codegen 阶段:
  V.ops = MockHandler (默认，不再切换)
```

这个序列里，`V.ops` 这个入口始终不变，变的是安装在它后面的 handler。分析阶段的 handler 各自只在一个 `with` 块内有效，用完就恢复为 `MockHandler`。代码生成阶段的链最长：`Kernel.__enter__` 先安装 `CSEProxy`，`node.codegen` 再用 `SimplifyIndexing(V.get_ops_handler(), var_ranges)` 把当前的 handler（也就是这个 `CSEProxy`）包在里面，这层包装只在执行 `inner_fn` 期间存在。wrapper 代码生成阶段不再切换 handler。

## OpsHandler[T] 协议

`torch/_inductor/ops_handler.py` 第 44 行定义了 `OpsHandler(Generic[T])`，所有 handler 都遵守这个协议。它声明了约 100 余个标量操作方法，覆盖 Inductor 需要的全部标量语义运算，大致分为六类：

| 类别 | 方法 |
|---|---|
| 基础运算 | `add`、`sub`、`mul`、`truediv`、`floordiv`、`mod`、`pow` 等，对应算术基本操作 |
| 数学函数 | `sin`、`cos`、`exp`、`sqrt`、`log`、`tanh`、`sigmoid`、`erf` 等初等与特殊函数 |
| 比较与逻辑 | `eq`、`ne`、`lt`、`gt`、`le`、`ge`、`logical_and`、`logical_or`、`logical_not`、`where` 等 |
| 类型转换 | `to_dtype`、`to_dtype_bitcast`、`trunc_to_int`、`ceil_to_int`、`floor_to_int` 等，处理不同数据类型之间的转换 |
| 内存操作（仅 kernel 上下文可用） | `load`、`store`、`reduction`、`store_reduction`、`scan`、`sort` 等 |
| 辅助操作 | `constant`、`index_expr`、`masked`、`indirect_indexing`、`check_bounds` 等 |

### 泛型参数 T 与抽象域

泛型参数 `T` 的含义，源码注释是这样写的：

> The type T signifies the domain of the abstract analysis AKA what all the functions return / take as arguments anywhere compute occurs.

也就是说，`T` 定义了语义域（semantic domain）：在 handler 中流动的值的具体类型，所有方法的输入和输出都围绕 `T` 展开。

抽象解释（abstract interpretation）是编译器理论中的一个框架，用来在不实际执行程序的前提下计算程序的近似性质。它的做法是：同一份程序，在不同的抽象域下解释执行，就得到不同层面的分析结果。抽象解释的术语里，具体域（concrete domain）是程序执行时的真实值（例如 Python 中的浮点数）；抽象域（abstract domain）是对具体域的近似（例如值范围 `[0, 1]` 近似了“0 到 1 之间的所有浮点数”）；伽罗瓦连接（Galois connection）描述具体域和抽象域之间的映射关系。Inductor 没有显式定义伽罗瓦连接，但每个 handler 的实现本质上是一组抽象转移函数（abstract transfer functions）。例如 `ValueRangeAnalysis.add` 定义了加法在值范围域上的抽象语义：`[a_lo, a_hi] + [b_lo, b_hi] = [a_lo + b_lo, a_hi + b_hi]`。

`T` 的不同取值对应不同的 handler：

| T 的类型 | Handler 实现 | 语义域 | 编译阶段用途 |
|----------|-------------|--------|------------|
| `str` | `MockHandler` | 字符串表示 | IR 调试与可视化 |
| `torch.dtype` | `DtypePropagationOpsHandler` | 数据类型 | 类型推断 |
| `ValueRanges[Expr]` | `ValueRangeAnalysis` | 值范围区间 | 越界检查、优化决策 |
| `TypedExpr` | `SymPyOps` / `IndexPropagation` | 符号表达式 | 常量折叠、索引简化 |
| `None` | `FreeSymbolsOpsHandler` | 副作用：符号集合 | 活跃变量分析 |
| `str`（带副作用） | `_RecordLoadStoreInner` | 副作用：依赖集合 | 数据依赖分析 |
| `CSEVariable` | `CSEProxy` + BackendOverrides | 带元信息的代码变量 | 代码生成 |

从这个角度看，handler 协议没有用一个庞大的 switch-case 来分发操作。它利用 Python 的动态分派：IR 闭包里写的是 `ops.add(...)` 这样的调用，`ops` 当前指向哪个 handler，调用就由谁来处理。同一份 IR 闭包换一个 handler 执行，结果就不同，在依赖分析阶段得到读写集合，在代码生成阶段得到 Triton 或 C++ 代码。这是抽象解释在 Inductor 里的实际用法。

### handler 的调用机制

handler 不被直接调用，调用经过三步：

1. 安装：`V.set_ops_handler(handler)` 把 handler 设置为线程局部变量 `V.ops` 的当前值。
2. 执行：IR 是一个 Python 闭包，闭包内部调用 `V.ops.xxx` 方法（IR 代码通常导入模块级的 `ops`，它最终也走到 `V.ops`，见下一节）。
3. 动态分派：`V.ops` 指向当前安装的 handler，每次 `V.ops.add(a, b)` 都被转发到这个 handler 的 `add` 方法。

转发由前面讲过的 `Virtualized` 完成：

```python
class Virtualized(Generic[T]):
    def __init__(self, vname, default):
        self._key = f"__torchinductor_{vname}"
        self._default = default

    def _set_handler(self, value):
        prior = self._get_handler(False)
        setattr(threadlocal, self._key, value)
        # 返回一个 context manager，退出时恢复 prior
        ...

    def __getattr__(self, name):
        return getattr(self._get_handler(), name)

_ops = Virtualized("ops", MockHandler)
```

`V.ops.add(...)` 里对属性 `add` 的查找经由 `_ops.__getattr__` 完成，被转发到当前线程局部存储中的 handler 对象上。

从输入和输出的角度看这套机制：输入是 IR 闭包（一个内部调用 `V.ops.xxx` 的 Python callable）加上通过 `V.set_ops_handler` 安装的 handler 实例；输出是 `T` 类型的值，也就是 handler 对每个操作方法的返回值。

## 从 a + b 到目标代码的四层结构

IR 闭包里的一行 `a + b` 在到达 handler 之前和之后要经过三个中间对象，加上 handler 本身一共四层。每一层解决一个独立的问题，各层不能合并。

```
IR 代码: a + b
   │
   ▼
OpsValue      让任意类型的值支持 Python 的算术运算符
   │
   ▼
OpsWrapper    在 OpsValue 和裸值之间转换
   │
   ▼
Virtualized   找到当前安装的 handler
   │
   ▼
Handler       决定这个操作产生什么结果
```

### OpsValue：让 handler 的返回值支持运算符

`ops.load()` 返回的不是 Python 内置类型，而是当前 handler 生成的某种值，可能是 `CSEVariable`、`ValueRanges` 或者 `str`。Python 的 `+`、`*` 等运算符只能直接作用于内置类型，这些自定义类型不支持。IR 循环体里有大量数学公式，如果全部写成嵌套的函数调用，可读性和可维护性都会很差。以 tanh 的 Chebyshev 展开为例，没有 `OpsValue` 时只能这样写：

```python
result = ops.add(
    ops.mul(
        ops.mul(
            ops.sub(ops.mul(_Ap2, x), _Ap3),
            x
        ),
        x
    ),
    _1
)
```

有了 `OpsValue` 并重载 `__add__`、`__mul__` 之后，同一个公式可以写成：

```python
result = (_Ap2 * x - _Ap3) * x * x + _1
```

`OpsValue` 的做法是把 handler 的返回值包一层，在这一层上重载所有算术运算符。每个运算符方法只做一件事，转发到对应的 `ops` 调用：

```python
def __add__(self, other):
    return ops.add(self, other)
```

`OpsValue` 是一个代理对象（proxy）：它本身不带有任何语义，只持有 `.value` 和运算符重载，作用是让任意类型的值都能参与 Python 原生运算；真正的计算逻辑在 `ops.add` 里。这一层不能去掉，否则所有 IR 代码都必须写成嵌套的函数调用。

### OpsWrapper：在 OpsValue 和裸值之间转换

`ops.add(OpsValue("tmp0"), OpsValue("tmp1"))` 被调用之后，需要把参数上的 `OpsValue` 去掉才能传给真正的 handler，因为 handler 只认识裸值（`CSEVariable`、`str` 等），不认识 `OpsValue`。反过来，handler 返回的裸值（如 `CSEVariable("tmp2")`）必须包回 `OpsValue`，否则 `result * 2` 这样的链式运算就接不下去：值不在 `OpsValue` 里，就不会触发 `__mul__`。

`OpsWrapper` 是模块级变量 `ops` 的实际类型。它在真正的 handler 前后各做一步转换：

```
调用前: unwrap(OpsValue) → 裸值       ← 去掉包装
调用:   _ops.add(裸值)                 ← 交给真正的 handler
返回后: wrap(handler结果) → OpsValue   ← 重新包装
```

```python
def _default(self, name, args, kwargs):
    new_args = [OpsWrapper._unwrap(a) for a in args]      # 去掉包装
    result = getattr(_ops, name)(*new_args, **new_kwargs)  # 调真正的 handler
    return OpsWrapper._wrap(result)                        # 重新包装
```

这一层起的是适配器（adapter）的作用：`OpsValue` 一侧要求值带有包装，handler 一侧只认裸值，两边之间需要一个翻译层。这一层不能合并到其他任何一层：

- 不能合并到 `OpsValue`。`OpsValue` 是数据对象，只持有 `.value` 和运算符重载。它不应该知道怎样找到真正的 handler（那是 `Virtualized` 的职责），也不应该知道需要 unwrap 和 wrap（这是调用过程的需求）。
- 不能合并到 `Virtualized`。`Virtualized` 是通用机制，`V.kernel`、`V.graph` 都用它，它只负责线程局部存储和切换，不知道“ops 的返回值要包成 `OpsValue`”这个 ops 特有的需求。
- 不能合并到 handler。handler 是策略对象，每种 handler 有自己的逻辑（`CppOverrides` 生成 C++，`RecordLoadStore` 记录依赖）。如果让每个 handler 自己处理 `OpsValue` 的 wrap 和 unwrap，100 个方法乘以 33 种 handler，会产生大量重复代码。

### Virtualized：找到当前安装的 handler

每种 handler 需要在不同的时机生效。不用动态作用域的话有两种做法，都有问题。

一种是用全局变量加手动保存和恢复：

```python
old_handler = current_ops_handler
current_ops_handler = RecordLoadStore(...)
try:
    inner_fn(*args)     # 执行时 current_ops_handler 是 RecordLoadStore
finally:
    current_ops_handler = old_handler   # 手动恢复
```

忘记恢复或者在嵌套场景里写错，bug 都很难追踪，多线程下更危险。

另一种是把 handler 作为参数传递：

```python
def inner_fn(handler, *args):
    a = handler.load("buf0", index)
    b = handler.load("buf1", index)
    result = handler.add(a, b)
    handler.store("out", index, result)
```

这样 `inner_fn` 的签名变成 `inner_fn(handler, index_vars)`，所有内部调用都要传递 handler 参数。`inner_fn` 是闭包，经常嵌套多层 lambda 和 callback，把 handler 一路传到最内层很繁琐。

`Virtualized` 的做法是用 threadlocal 存储，由 context manager 管理生命周期：

```python
with V.set_ops_handler(RecordLoadStore(...)):
    inner_fn(*args)    # 内部 V.ops 自动是 RecordLoadStore
# 离开 with 块后自动恢复，不会忘记
```

变量的绑定跟随调用栈变化，和 Lisp 的 special variable 是同一种作用域规则。`with` 进入时设置新值，退出时自动恢复；深层代码不需要知道 handler 从哪里来，直接用 `V.ops`。

这一层也不能合并到别处。`Virtualized` 是通用基础设施，`V.ops`、`V.kernel`、`V.graph`、`V.fake_mode` 等全局变量都用同一个 `Virtualized` 类。它不包含 ops 的特殊逻辑，只提供线程局部存储、切换和恢复。

### Handler：决定每个操作的效果

没有 handler 就只有一种固定的行为，而编译器需要在多个阶段对同一份 IR 做完全不同的事：

| 阶段 | 需要做什么 | 没有 handler 时 |
|------|-----------|----------------------|
| 依赖分析 | 记录读/写了哪些 buffer | 需要一套完全独立的“分析 IR”数据结构 |
| 值域分析 | 推断每个变量的上下界 | 同上 |
| C++ 代码生成 | 生成 `auto tmp = a + b;` | 需要一套“C++ IR” |
| Triton 代码生成 | 生成 `tl.load() + tl.load()` | 需要一套“Triton IR” |

IR 定义的是做哪些运算，每个阶段需要的是怎样解释这些运算。如果没有 handler 这层抽象，就要为每个阶段维护一套独立的 IR 表示和遍历逻辑。

所有 handler 实现同一个 `OpsHandler` 接口，返回值各不相同：

```python
# Triton 代码生成
TritonOverrides.add("tmp0", "tmp1")   → "tmp0 + tmp1"

# C++ 代码生成（生成带显式类型转换的代码）
CppOverrides.add("tmp0", "tmp1")      → "decltype_promoted(tmp0, tmp1)(tmp0 + tmp1)"

# 依赖分析（走 MockHandler 的字符串路径）
MockHandler.add("tmp0", "tmp1")      → "tmp0 + tmp1" (只传值)

# 值域分析
ValueRangeAnalysis.add(range_a, range_b) → ValueRanges(lower=a.low+b.low, upper=a.high+b.high)

# op 计数
OpCounterCSE._default("add", ...)     → 计数器+1，返回字符串
```

这是策略模式（Strategy pattern）：`inner_fn` 是上下文，定义了按什么顺序做什么运算；handler 是策略，定义了每个运算产生什么效果。切换策略就是切换行为，IR 代码不用改。这一层是整个机制存在的原因：不需要多种行为，就不需要前面的切换机制。

四层的分工和不能合并的原因归纳如下：

| 层 | 解决的问题 | 不能并入相邻层的原因 |
|----|--------|------|
| `OpsValue` | 让任意值支持 `+` `-` `*` 运算符 | IR 公式需要数学写法；handler 不应该知道 `OpsValue` 的存在 |
| `OpsWrapper` | 在 OpsValue 包装和裸值之间翻译 | 它是两侧之间的翻译层，放在哪一侧都不合适 |
| `Virtualized` | 线程局部存储，由 context manager 自动切换 | `V.kernel`、`V.graph` 等也用它，是通用机制，不应耦合 ops 特有的逻辑 |
| `Handler` | 同一个 op 在不同阶段有不同行为 | 行为随阶段变化，需要可以替换 |

## a + b 变成目标代码的完整过程

有了上面四层，可以逐步追踪 IR 循环体里的这一行（`ir.py` 即 `torch/_inductor/ir.py`）：

```python
# ir.py 中某个 Pointwise 的 inner_fn 闭包
a = ops.load("buf0", index)   # 从 buf0 加载
b = ops.load("buf1", index)   # 从 buf1 加载
result = a + b                 # Python 原生加法
ops.store("out_buf", index, result)
```

当前处于代码生成阶段，`V.ops` 上安装的 handler 是 `CSEProxy`，它的 `kernel` 是当前的 `TritonKernel`，`parent_handler` 是 kernel 作用域的 Triton 后端 `TritonKernelOverrides()`。两次 `ops.load` 已经各返回一个 `OpsValue`，里面是 `CSEVariable` 对象 `"tmp0"` 和 `"tmp1"`。下面看 `a + b` 这一行经过哪些步骤变成 Triton 代码。

### 步骤 1：Python 调用 OpsValue.__add__

`a` 和 `b` 是 `ops.load()` 的返回值，类型是 `OpsValue`。Python 解释器看到 `+` 运算符，调用 `OpsValue.__add__`（`virtualized.py:241-242`）：

```python
def __add__(self, other):
    return ops.add(self, other)
```

此时 `self = OpsValue("tmp0")`，`other = OpsValue("tmp1")`。这一步把 `+` 运算符翻译成 `ops.add(OpsValue("tmp0"), OpsValue("tmp1"))`。

### 步骤 2：模块级 ops 接收调用

`ops` 是 virtualized.py 中的模块级变量（`virtualized.py:333`）：

```python
ops: OpsHandler[Any] = OpsWrapper()
```

`OpsWrapper.add()` 这个方法不是手写的，而是由 `DefaultHandler._init_cls()` 元编程生成的：

```python
def add(self, a, b):
    return self._default('add', (a, b), {})
```

这一步把具体的方法调用统一成 `_default("add", (OpsValue("tmp0"), OpsValue("tmp1")), {})`。

### 步骤 3：OpsWrapper._default 去掉参数上的 OpsValue

`virtualized.py:307-310`：

```python
def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    new_args = [OpsWrapper._unwrap(a) for a in args]
    new_kwargs = {k: OpsWrapper._unwrap(v) for k, v in kwargs.items()}
    return OpsWrapper._wrap(getattr(_ops, name)(*new_args, **new_kwargs))
```

`_unwrap` 逐个去掉参数上的 `OpsValue` 包装：

```python
@staticmethod
def _unwrap(x):
    if isinstance(x, OpsValue):
        return x.value     # OpsValue("tmp0") → "tmp0"
    return x
```

`OpsValue("tmp0")` 变成它里面的 `"tmp0"`（一个 `CSEVariable` 对象），`OpsValue("tmp1")` 同理。传给真正 handler 的参数因此是裸值 `("tmp0", "tmp1")`。

### 步骤 4：_ops 从 threadlocal 取出当前的 handler

`_ops` 是 `Virtualized[OpsHandler]` 实例。`getattr(_ops, "add")` 触发它的 `__getattr__`（`virtualized.py:152-153`）：

```python
def __getattr__(self, name: str) -> Any:
    return getattr(self._get_handler(), name)
```

`_get_handler()` 从 `threadlocal.__torchinductor_ops` 取出当前的 handler，得到 `CSEProxy` 实例。于是 `_ops.add("tmp0", "tmp1")` 等价于 `CSEProxy.add("tmp0", "tmp1")`，调用被交给当前安装的 handler。

### 步骤 5：CSEProxy._default 生成代码

`CSEProxy.add()` 同样是元编程生成的，转发到 `_default`（`codegen/common.py:2386-2442`）：

```python
def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    # ① 计算值域 bounds
    bounds = self._bound_variable(name, *args, **kwargs)

    # ② 调用 backend overrides 生成代码字符串
    value = getattr(self.parent_handler, name)(*args, **kwargs)

    # ③ 推导 dtype
    dtype_handler = DtypePropagationOpsHandler()
    output_dtype = dtype_handler.add(*args, **kwargs)  # → torch.float32

    # ④ CSE 去重 + 写入代码缓冲区
    def do_cse(v: str) -> CSEVariable:
        csevar = V.kernel.cse.generate(
            V.kernel.compute, v, bounds=bounds, dtype=output_dtype
        )
        return csevar

    return pytree.tree_map(do_cse, value)
```

这一步做四件事。

第一，计算值域。`_bound_variable("add", tmp0, tmp1)` 通过 `ValueRangeAnalysis` 推断 `tmp0 + tmp1` 的可能范围，结果存入 `bounds`，例如 `ValueRanges(-inf, inf)`。

第二，生成代码字符串。`getattr(self.parent_handler, "add")` 取到后端的 `add` 实现（`TritonKernelOverrides` 从基类继承它）：

```python
@staticmethod
def add(a, b):
    return f"{a} + {b}"   # Triton 不需要类型转换包装
```

输入 `a="tmp0"`、`b="tmp1"`，输出字符串 `"tmp0 + tmp1"`。如果是 C++ 后端，`CppOverrides.add` 返回的是带显式类型转换的 `decltype_promoted(a, b)(a + b)` 这种形式，例如 `at::vec::Vectorized<float>(tmp0 + tmp1)`。

第三，推导 dtype。`DtypePropagationOpsHandler.add(tmp0, tmp1)` 返回 `torch.float32`。

第四，公共子表达式消除（common subexpression elimination，CSE）并写入代码。`V.kernel.cse.generate(V.kernel.compute, "tmp0 + tmp1", ...)` 检查这个表达式是否已经生成过：

- 如果 `"tmp0 + tmp1"` 之前没有出现过，就在 `V.kernel.compute` 这个 buffer 里追加一行计算代码，返回新的 `CSEVariable("tmp2")`；
- 如果之前已经有，就不再追加代码，直接返回已有的 `CSEVariable`。

这一步的结果是 `V.kernel.compute` 里新增了一行计算代码，返回值是 `CSEVariable("tmp2")`。

### 步骤 6：回到 OpsWrapper._default，把结果包成 OpsValue

步骤 3 里 `OpsWrapper._default` 的最后一行是

```python
return OpsWrapper._wrap(getattr(_ops, name)(*new_args, **new_kwargs))
```

`_ops.add("tmp0", "tmp1")` 返回了 `CSEVariable("tmp2")`，`_wrap` 把它包起来：

```python
@staticmethod
def _wrap(x):
    return OpsValue(x)
```

`CSEVariable("tmp2")` 变成 `OpsValue(CSEVariable("tmp2"))`。

### 步骤 7：后面的 ops.store 使用这个结果

```python
ops.store("out_buf", index, result)   # result = OpsValue(CSEVariable("tmp2"))
```

`OpsWrapper.store()` 对 `result` 做 unwrap，得到 `CSEVariable("tmp2")`，然后调用 `CSEProxy.store()`，最终由 Triton kernel 生成对应的存储代码。

### 调用链汇总

```
IR 代码:  result = a + b
  │
  ├─ Step 1: OpsValue.__add__    Python "+" 运算符触发，调用 ops.add(self, other)
  │
  ├─ Step 2: OpsWrapper.add()    元编程生成的转发方法，调用 _default("add", args)
  │
  ├─ Step 3: _unwrap(args)       去掉 OpsValue 包装：OpsValue("tmp0") → "tmp0"
  │
  ├─ Step 4: _ops.__getattr__    从 threadlocal 取出当前的 handler：CSEProxy 实例
  │
  ├─ Step 5: CSEProxy._default   代码生成
  │        ① 值域追踪 bounds
  │        ② TritonOverrides.add() → "tmp0 + tmp1"
  │        ③ dtype 推导 → float32
  │        ④ CSE 去重 → tmp2
  │        ⑤ 写入 V.kernel.compute
  │
  └─ Step 6: OpsWrapper._wrap    把结果包装为 OpsValue：
                                 CSEVariable("tmp2") → OpsValue(CSEVariable("tmp2"))
     │
     ▼
  result 可以继续参与运算 (如 result * 2, result + z ...)
```

这一行 `a + b` 从 Python 表达式变成目标代码，依次经过 `OpsValue`、`OpsWrapper`、`Virtualized`、`CSEProxy` 和后端 overrides，每一层只做一件事。最终的产物是 `V.kernel.compute` 里新增的一行计算代码。

### 同一个 a + b 换一个 handler

如果步骤 4 里从 threadlocal 取出的 handler 不是 `CSEProxy` 加 Triton 的 overrides，而是做依赖分析的 `_RecordLoadStoreInner`，同一个 `a + b` 的执行过程变成：

```
Step 4: _ops → _RecordLoadStoreInner 实例
Step 5: _RecordLoadStoreInner 没有重写 add()
        → 走 MockHandler 的字符串路径（基础运算由 BasicMathOpsMixin 处理）
        → 返回 "tmp0 + tmp1" (字符串，仅传递值)
        → 不写入任何代码缓冲区
Step 6: OpsValue("tmp0 + tmp1") 继续传递
```

`_RecordLoadStoreInner` 只关心 `load` 和 `store`，`add` 这类数学运算只作为传递值的通道。真正的分析发生在 `load("buf0", ...)` 和 `store("out_buf", ...)` 的时候：`load` 把 `MemoryDep("buf0", index)` 记到 `_reads` 里，`store` 把 `MemoryDep("out_buf", index)` 记到 `_writes` 里。

同一个 `a + b`，handler 不同，结果完全不同：

| 安装的 handler | `a + b` 的结果 |
|---|---|
| `CSEProxy` + `TritonOverrides` | 生成 Triton 计算代码 |
| `CSEProxy` + `CppOverrides` | 生成 C++ 计算代码，如 `auto tmp2 = at::vec::Vectorized<float>(tmp0 + tmp1);` |
| `_RecordLoadStoreInner` | 字符串透传，在 `load` 和 `store` 处记录依赖 |
| `ValueRangeAnalysis` | 返回 `ValueRanges(lower, upper)` 值域范围 |
| `OpCounterCSE` | 计数器加 1 |

IR 只定义一次，新的解释方式通过增加 handler 来扩展。

## handler 的基类

### DefaultHandler：用元编程生成全部操作方法

源码位置：`torch/_inductor/ops_handler.py:719`（下文只写文件名）。`DefaultHandler` 是大多数 handler 的直接基类。它用元编程自动生成约 100 个操作方法的转发实现，子类只需要覆盖 `_default` 方法或特定的操作方法：

```python
class DefaultHandler(OpsHandler[Any]):
    def _default(self, name, args, kwargs):
        """所有未被覆盖的 ops 的默认实现"""
        raise NotImplementedError
```

`_init_cls` 是一个 classmethod，在类定义之后立即调用 `DefaultHandler._init_cls()`。它用 `exec` 动态生成方法代码：

```python
@classmethod
def _init_cls(cls):
    code = StringIO()
    for target in OP_NAMES:
        sig = inspect.signature(getattr(OpsHandler, target))
        if all(p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
               and p.default is inspect.Parameter.empty
               for p in sig.parameters.values()):
            self_arg, *args = sig.parameters.keys()
            # 动态生成类似以下代码：
            # def add(self, x0, x1):
            #     return self._default('add', (x0, x1), {})
            code.write(f"""
            def {target}(self, {", ".join(args)}):
                return self._default({target!r}, ({", ".join(args)},), {{}})
            """)
        else:
            # 带默认参数或可变参数的操作，用较慢的 setattr 方式
            setattr(cls, target, cls._call_default(target))

    ctx = {}
    exec(code.getvalue(), ctx)
    for target, impl in ctx.items():
        if target in OP_NAMES:
            setattr(cls, target, impl)
```

生成规则是：对 `OP_NAMES` 里的每个操作，查看它在 `OpsHandler` 上的签名。如果所有参数都是没有默认值的位置或关键字参数，就生成一个固定参数个数的方法，它只调用 `self._default(<操作名>, <参数元组>, {})`；带默认参数或可变参数的操作，改用 `setattr(cls, target, cls._call_default(target))` 这种较慢的方式安装。生成之后，代码在 `exec` 里执行，结果中名字属于 `OP_NAMES` 的函数被安装到类上。

这里用 `exec` 生成固定签名的函数，而不用统一的 `__getattr__` 拦截，源码注释给出的原因是：`exec` 生成的函数比 CPython 解析 `*args, **kwargs` 快约 1.2 倍，而这条路径在编译时执行得很频繁。

这是模板方法模式（Template Method）和元编程（metaprogramming）的结合：`_default` 是模板方法，元编程负责把所有操作都路由到它。子类只需说明自己对全部操作或者特定操作做什么，不必逐个实现 100 多个方法。

`DefaultHandler` 还定义了 `__getattr__` 作为最后的补救：如果有操作在 `OP_NAMES` 集合之外被调用，它会发出警告，并动态创建一个转发方法。

### WrapperHandler：持有内部 handler 并转发

源码位置：`ops_handler.py:1002`。

```python
class WrapperHandler(DefaultHandler):
    def __init__(self, inner):
        self._inner = inner

    def _default(self, name, args, kwargs):
        return getattr(self._inner, name)(*args, **kwargs)
```

`WrapperHandler` 持有一个内部 handler `_inner`，对所有操作透明转发。子类可以覆盖特定的操作，把其余操作交给内部 handler。这是装饰器模式（Decorator pattern），handler 链的构建大量依赖它，每一层在透明转发的基础上增加一个独立的关注点：

- 代码生成阶段，`SimplifyIndexing` 包着 `CSEProxy`，后者又包着后端的 overrides；
- IR tracing（追踪）阶段，`IndexPropagation` 包着 `CountOps`，后者又包着 `CaptureIndexing`。

### MockHandler：把 IR 变成字符串

源码位置：`ops_handler.py:900`。

```python
class MockHandler(BasicMathOpsMixin, DefaultHandler):
    name = "MockHandler"

    def _default(self, name, args, kwargs):
        fargs = [*map(_arg_str, args)]
        for k, v in kwargs.items():
            fargs.append(f"{k}={_arg_str(v)}")
        return f"ops.{name}({', '.join(fargs)})"
```

`MockHandler` 的语义域是字符串。对每个操作，它返回形如 `"ops.add(x, y)"` 的字符串。它通过 `BasicMathOpsMixin` 混入了基础数学运算的特殊处理：`add` 这类基础运算返回 `f"{a} + {b}"`，而不是 `"ops.add(a, b)"`。前面几次追踪里说的“走 `MockHandler` 的字符串路径”，指的就是这两种返回字符串的方式。

`MockHandler` 有三个用途：调试时把 IR 闭包执行成人类可读的字符串；`KernelFormatterHandler` 用它生成 IR 的格式化表示；`RecordLoadStore` 以它为基类，在依赖分析中生成占位字符串。它相当于编译器里的 IR 打印器（IR printer/dumper）。

### NoopHandler：对所有操作返回 None

源码位置：`ops_handler.py:794`。

```python
class NoopHandler(DefaultHandler):
    name = "NoopHandler"

    def _default(self, name, args, kwargs):
        return None
```

`NoopHandler` 用在需要“执行” IR 但不关心结果的场景，例如只需要验证 IR 的结构完整性，或者只需要 handler 中的副作用（如 `FreeSymbolsOpsHandler` 收集符号时不需要计算值）。它相当于死代码消除（dead code elimination，DCE）验证阶段的空执行器，只验证结构，不产生结果。

## 分析型 handler

分析型 handler 都服务于编译期的分析任务。它们把 IR 闭包当作一段待分析的程序，在特定的抽象域上执行，从中提取需要的静态性质。

### DtypePropagationOpsHandler：推断输出 dtype

源码位置：`torch/_inductor/dtype_propagation.py:81`。目的是对每个操作推断输出数据类型。它的语义域是 `torch.dtype`：输入是带有 dtype 标签的操作参数，输出是结果的 `torch.dtype`。

```python
class DtypePropagationOpsHandler:
    _instance = None  # 单例模式

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        # 元编程：从规则表安装方法
        for op, rule in utils.op_dtype_propagation_rules.items():
            fn = functools.partial(self.op_dtype_rule,
                                   type_promotion_kind=rule.type_promotion_kind)
            setattr(self, op, fn)
```

这个 handler 用单例模式，因为元编程生成方法的开销只需要付出一次。它的主要逻辑是一张类型提升规则表：对每个操作，根据输入参数的 dtype 和规则表里的 `type_promotion_kind` 推导输出的 dtype。几个例子：

- `add(float32, float16)` 得到 `float32`（默认类型提升规则）；
- `where(bool, float32, float64)` 得到 `float64`（根据 b 和 c 的类型提升）；
- `load(name, index)` 得到 `V.graph.get_dtype(name)`，即从图的全局 dtype 信息获取。

`op_dtype_rule` 和 `promote_types` 两个方法通过 PyTorch 的 `elementwise_dtypes` 系统完成类型提升，和 PyTorch 前端的类型提升逻辑保持一致。它相当于静态类型编译器里的类型推断（type inference）：LLVM 里对应 `DataLayout` 和 `Type` 系统的工作，GCC 里对应 GIMPLE 的类型传播。Inductor 需要精确的 dtype 信息来生成正确的类型转换代码，例如 Triton 代码里的 `.to(tl.float32)` 转换。

### ValueRangeAnalysis：推断值的上下界

源码位置：`torch/_inductor/bounds.py:152`。目的是计算每个操作结果的值范围。它的语义域是 `ValueRanges[Expr]`，即一个包含下界 `lower` 和上界 `upper` 的区间，界值是 SymPy 表达式；输入是带有 `ValueRanges` 标签的操作参数，输出是结果的 `ValueRanges`。

```python
class ValueRangeAnalysis(SymPyValueRangeAnalysis, DefaultHandler):
    def __init__(self):
        self.name = "ValueRangeAnalysis"

    def _default(self, name, args, kwargs):
        # 对于未实现的操作，保守地返回 unknown range
        return ValueRanges.unknown()

    @staticmethod
    def neg(x):
        return ValueRanges.decreasing_map(x, operator.neg)

    @classmethod
    def sub(cls, a, b):
        return cls.add(a, cls.neg(b))
```

每个操作实现一条区间算术（interval arithmetic）规则，几个操作的范围计算如下：

| 操作 | 结果范围 | 说明 |
|---|---|---|
| `add(a, b)` | `[a.lower + b.lower, a.upper + b.upper]` | 区间加法 |
| `sub(a, b)` | `add(a, neg(b))`，即 `[a.lower - b.upper, a.upper - b.lower]` | 化为加法和取负 |
| `neg(a)` | `[-a.upper, -a.lower]` | 单调递减映射翻转上下界 |
| `square(a)` | 下界至少为 0 | 使用凸函数映射 |
| `relu(a)` | `[max(0, a.lower), max(0, a.upper)]` | |
| `to_dtype(x, bool)` | 如果 0 不在 x 的范围内，返回确定的 `True`/`False` | |

不能精确计算范围的操作（如 `load`）保守地返回 `ValueRanges.unknown()`，即 `[-inf, +inf]`；没有实现的操作走 `_default`，返回同样的 unknown range。分析结果的用途在“IR 闭包的四次执行”一节已经列出，归纳起来是索引优化（消除不必要的边界检查、简化间接索引）、分支消除、溢出检测和 dtype 决策。

它相当于编译器里经典的范围分析（range analysis）：LLVM 里对应 `ScalarEvolution` 和 `LazyValueInfo`，GCC 里对应 VRP（Value Range Propagation）。

### SymPyOps 与 IndexPropagation：符号常量折叠

源码位置：`torch/_inductor/index_propagation.py:71`（`SymPyOps`）、同文件第 191 行（`IndexPropagation`）。目的是尽可能在编译期把索引表达式化简为 SymPy 符号表达式，实现常量折叠（constant folding）和索引简化。语义域是 `TypedExpr`，即一个带有 `torch.dtype` 的 SymPy 表达式。输入是操作参数（其中的索引表达式可能是 SymPy 符号），输出是 `IndexPropVar`，它可能是符号化的 `TypedExpr`，也可能是未符号化的原始值。

```python
@dataclass
class TypedExpr:
    expr: Union[sympy.Expr, float, int, bool]
    dtype: torch.dtype

class SymPyOps:
    @staticmethod
    def add(x: TypedExpr, y: TypedExpr) -> TypedExpr:
        result_type = torch.promote_types(x.dtype, y.dtype)
        return TypedExpr(x.expr + y.expr, result_type)

    @staticmethod
    def mul(x: TypedExpr, y: TypedExpr) -> TypedExpr:
        result_type = torch.promote_types(x.dtype, y.dtype)
        return TypedExpr(x.expr * y.expr, result_type)

    @staticmethod
    def floordiv(x: TypedExpr, y: TypedExpr) -> TypedExpr:
        result_type = torch.promote_types(x.dtype, y.dtype)
        if not is_integer_dtype(result_type):
            return NotImplemented
        return TypedExpr(FloorDiv(x.expr, y.expr), result_type)
```

`SymPyOps` 是一组纯函数，把每个操作转化为 SymPy 表达式的组合，结果 dtype 由 `torch.promote_types` 按两个输入的 dtype 提升。当操作不能用 SymPy 表达式表示时（如某些浮点操作；上面的代码里，`floordiv` 在结果类型不是整数时就属于这种情况），返回 `NotImplemented` 作为回退信号。

`IndexPropagation` 的代码里继承的是 `DefaultHandler`，它像 `WrapperHandler` 一样持有一个底层 handler（`_inner`），并在它的基础上增加符号传播能力：

```python
class IndexPropagation(DefaultHandler):
    def __init__(self, inner, iter_ranges, indirect_var_ranges):
        self._inner = inner
        self.shape_env = V.graph.sizevars.shape_env
        ...

    def _default(self, name, args, kwargs):
        # 检查 SymPyOps 是否支持该操作
        if not hasattr(SymPyOps, name):
            return self.fallback(name, args, kwargs)

        # 检查所有变量参数是否都是符号化的
        var_arguments = [a for a in args if isinstance(a, IndexPropVar)]
        if not all(v.is_symbolic for v in var_arguments):
            return self.fallback(name, args, kwargs)

        # 尝试构建 SymPy 表达式
        return self.propagate_sympy(name, args, kwargs)
```

处理一个操作时先做两个检查：`SymPyOps` 是否支持这个操作，所有类型为 `IndexPropVar` 的参数是否都是符号化的。任何一个检查不通过，就走 `fallback` 交给底层 handler；两个检查都通过，就用 `propagate_sympy` 构建 SymPy 表达式。

`IndexPropagation` 的一个重要作用是把某些间接索引（`indirect_indexing`）化简为直接索引：

```python
# 原始 IR：
tmp0 = ops.index_expr(x, torch.int32)      # x 是循环变量
tmp1 = ops.constant(2, torch.int32)          # 常量 2
tmp2 = ops.mul(tmp0, tmp1)                   # x * 2
tmp3 = ops.indirect_indexing(tmp2, x_size)   # 间接索引

# IndexPropagation 化简后：
# 底层 Handler 直接看到：ops.load("buf0", x * 2)
# 间接索引变成了直接索引表达式
```

它是常量折叠和符号执行（symbolic evaluation）的结合：LLVM 里对应 `InstSimplify` 和 `SCCP`（Sparse Conditional Constant Propagation）pass 的部分功能，GCC 里对应 `fold-const.cc` 中的常量折叠逻辑。

### FreeSymbolsOpsHandler：收集自由符号

源码位置：`torch/_inductor/dependencies.py:753`。目的是收集 IR 中使用的所有自由 SymPy 符号，也就是没有绑定到具体值的符号。它是一个副作用型的 handler，语义域为 `None`：不产生有意义的返回值，结果在内部积累。输入是 IR 闭包，输出是 `OrderedSet[sympy.Symbol]`，通过 `handler.symbols` 属性读取。

```python
class FreeSymbolsOpsHandler(DefaultHandler):
    def __init__(self, unbacked_only=True):
        self.symbols = OrderedSet()
        self.get_symbols = free_unbacked_symbols if unbacked_only else free_symbols

    def _default(self, name, args, kwargs):
        for a in itertools.chain(args, kwargs.values()):
            if isinstance(a, (sympy.Expr, sympy.logic.boolalg.Boolean)):
                self.symbols |= self.get_symbols(a)
```

每个操作的每个参数都会被检查：如果是 SymPy 表达式或布尔表达式，就提取其中的自由符号加入集合。`unbacked_only` 参数决定收集所有自由符号还是只收集 unbacked 符号；unbacked 符号指没有后备存储的符号，也就是在编译期无法确定具体值的动态尺寸符号。

```python
handler = FreeSymbolsOpsHandler(unbacked_only=True)
with V.set_ops_handler(handler):
    ir_fn(index, rindex)
free_syms = handler.symbols  # 获取所有收集到的符号
```

它和编译器里的活跃变量分析（liveness analysis）作用相近。传统编译器里，活跃变量分析确定程序每个点上哪些变量的值将来还会被使用；Inductor 里，自由符号收集确定 IR 闭包依赖哪些动态尺寸参数，这对生成正确的 kernel 函数签名是必需的。

### _RecordLoadStoreInner：记录读写依赖

源码位置：`torch/_inductor/dependencies.py:444`。目的是记录 IR 闭包中所有的内存读写操作，为构建数据依赖图提供输入。它的语义域是 `str`，返回值只是占位字符串，真正的输出是在副作用中积累的依赖集合。输入是 IR 闭包和变量范围信息 `var_ranges`，输出是两个集合：读依赖 `reads: OrderedSet[Dep]` 和写依赖 `writes: OrderedSet[MemoryDep]`。

```python
class _RecordLoadStoreInner(V.MockHandler):
    def __init__(self, var_ranges, normalize):
        super().__init__()
        self._reads = OrderedSet()     # 读依赖集合
        self._writes = OrderedSet()    # 写依赖集合
        self._index_exprs = OrderedSet()  # 索引表达式集合
        self._var_ranges = var_ranges
        self._should_normalize = normalize

    def load(self, name, index):
        self._reads.add(MemoryDep(name, *self.canonicalize(index)))
        return f"load({name}, {sympy_str(index)})"

    def store(self, name, index, value, mode=None):
        self._writes.add(MemoryDep(name, *self.canonicalize(index), mode=mode))
        return f"store({name}, {sympy_str(index)}, {value}, {mode})"
```

`_RecordLoadStoreInner` 继承自 `MockHandler`。IR 闭包调用 `load` 或 `store` 时，它不执行真正的内存操作，而是把这次访问记为一个 `MemoryDep` 对象，并返回一个只起占位作用的字符串；其他操作（如 `add`）沿用 `MockHandler` 的字符串路径，不产生任何副作用。`MemoryDep` 是一个冻结的 dataclass，包含以下字段：

- `name`：buffer 名称；
- `index`：索引表达式（SymPy 表达式）；
- `var_names`：索引中使用的循环变量名；
- `size`：各维度的大小；
- `mode`：存储模式（如 `atomic_add`）。

`canonicalize` 方法把索引表达式归一化为标准形式，使不同循环变量命名下的等价索引能被识别为同一个依赖。这一步是后续调度和融合决策的基础。

```python
rw = RecordLoadStore(var_ranges, normalize=False)
with V.set_ops_handler(rw):
    ir_fn(*args)
# rw.parent_handler._reads 和 _writes 包含完整的数据依赖
```

数据依赖分析是自动并行化、循环变换和融合的基础：LLVM 里对应 `DependenceAnalysis` pass；在传统编译器文献中，Banerjee 测试和 GCD 测试等依赖分析算法处理的就是这类读写信息。在 Inductor 中，依赖分析的结果直接决定哪些 kernel 可以被融合，只有读写依赖不冲突的计算才能安全融合。收集到的依赖怎样变成依赖图并进入调度，见 [08-依赖分析](08-依赖分析.md)。

### CountOps：统计操作次数

源码位置：`torch/_inductor/loop_body.py:518`。目的是统计 IR 闭包中各种操作出现的次数。输入是 IR 闭包，输出是一个 `collections.Counter[str]`，即操作名到出现次数的映射；返回值则原样透传给内部 handler。

```python
class CountOps(DefaultHandler):
    def __init__(self, inner, counts):
        self._inner = inner
        self._counts = counts

    def _default(self, name, args, kwargs):
        self._counts[name] += 1  # 计数
        return getattr(self._inner, name)(*args, **kwargs)  # 透传
```

`CountOps` 包装另一个 handler，在转发操作的同时计数。它用在融合盈利性分析（判断两个计算节点融合后产生的操作数量是否合理）和 kernel 复杂度评估（为调度器提供计算密集度的粗略估计）上，提供的是代价模型（cost model）的输入数据：LLVM 里 `TargetTransformState::getInstructionCost` 做类似的事情，GCC 里 `estimate_num_insns` 函数统计指令数量用于内联决策。

### CaptureIndexing：记录索引表达式

源码位置：`torch/_inductor/loop_body.py:528`。目的是在 IR tracing 阶段捕获所有的索引表达式，构建 `LoopBody` 的索引表达式映射。它的语义域是 `torch.fx.Proxy`，即 FX 追踪阶段的代理对象。输入是 IR 闭包、`LoopBody` 实例和一个 `LightTracer`；输出通过副作用写入 `body.indexing_exprs` 和 `body.memory_usage`。

```python
class CaptureIndexing(WrapperHandler):
    def __init__(self, inner, body, tracer):
        super().__init__(inner)
        self.body = body
        self.tracer = tracer

    def load(self, name, index):
        index = self._simplify(index)  # SymPy 简化
        index = self._add_index(index, MemoryUsageType.LOAD, buffer_name=name)
        return self._inner.load(name, index)

    def store(self, name, index, value, mode=None):
        index = self._simplify(index)
        index = self._add_index(index, MemoryUsageType.STORE, buffer_name=name)
        return self._inner.store(name, index, value, mode)
```

`CaptureIndexing` 在 `LoopBody` 的 tracing 阶段使用（`LoopBodyBlock.__init__` 中）。它在 FX 图构建的同时，记录每个 `load`、`store`、`index_expr` 操作涉及的索引表达式：`_add_index` 方法把索引表达式登记到 `body.indexing_exprs` 字典中，并把它的类型（LOAD、STORE、INDEX_EXPR 等）记录到 `body.memory_usage` 中。有了这些记录，后续的分析 pass 可以直接查询 `body.indexing_exprs` 获取所有索引信息，而不需要重新执行 IR。它是 IR 从 Python callable 转化为 FX 图的关键环节之一，相当于编译器前端在构建 IR 时同时建立的辅助数据结构（auxiliary data structures），例如 def-use chain 和各种 side table。

## 代码生成型 handler

代码生成型 handler 把 IR 操作翻译成目标语言的代码，是 Inductor 各后端最终执行翻译的部分。kernel 代码生成的整体流程见 [14-Kernel代码生成](14-Kernel代码生成.md)。

### OpOverrides：所有后端的基类

源码位置：`codegen/common.py:876`。

```python
class OpOverrides(BasicMathOpsMixin, OpDecompositions, OpsHandler[Any]):
```

`OpOverrides` 是所有后端代码生成 handler 的基类，继承自三个父类：

- `BasicMathOpsMixin` 提供基础数学运算的通用字符串模板，如 `f"{a} + {b}"`；
- `OpDecompositions` 把复杂操作分解为简单操作，如 `reciprocal(x)` 分解为 `truediv(constant(1), x)`；
- `OpsHandler[Any]` 满足 handler 协议的接口要求。

`load`、`store`、`reduction`、`scan`、`sort` 等内存和聚合操作在 `OpOverrides` 中被标记为 `raise NotImplementedError`，并带有明确的消息 "should be handled by CSEProxy"：这些操作不在 overrides 这一层处理，而是由 `CSEProxy` 一层统一管理。

`_initialize_pointwise_overrides` 方法通过 `pointwise_overrides_data` 字典为每个后端安装操作实现：

```python
@classmethod
def _initialize_pointwise_overrides(cls, target):
    # target 可以是 "triton", "cpp", "cppvec", "halide", "mps"
    for funcname, data in pointwise_overrides_data.items():
        impl = getattr(data, target)
        if impl is None:
            if cls._is_unimplemented(funcname):
                setattr(cls, funcname, cls._unimplemented(funcname))
        else:
            setattr(cls, funcname, staticmethod(impl))
```

`pointwise_overrides_data` 是一个数据驱动的字典，每个条目是一个 `OverridesData` 对象：

```python
@dataclasses.dataclass
class OverridesData:
    name: str
    cpp: Callable  # C++ 实现
    triton: Optional[Callable] = None  # Triton 实现
    cppvec: Optional[Callable] = None  # C++ SIMD 向量化实现
    halide: Optional[Callable] = None  # Halide 实现
    mps: Optional[Callable] = None     # MPS 实现
    type_promotion_kind = ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT
```

对某个后端（`target`）初始化时，逐条查看字典：如果这个条目提供了该后端的实现，就把它作为静态方法安装到类上；如果这个条目没有提供该后端的实现（`impl is None`），并且 `cls._is_unimplemented(funcname)` 为真，就安装 `cls._unimplemented(funcname)`。这样，添加一个新的特殊函数只需要在 `pointwise_overrides_data` 中增加一条记录，所有后端都会自动获得对应的实现（前提是提供了该后端的 lambda）。例如 `bessel_j0` 的定义：

```python
bessel_j0=OverridesData(
    type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT,
    cpp=lambda x: f"bessel_j0_forward({x})",
    triton=lambda x: f"libdevice.j0({x})",
    name="special_bessel_j0",
),
```

它相当于编译器后端的指令选择（instruction selection）：LLVM 里 `TargetLowering` 类定义了每种 IR 操作怎样翻译成目标机器指令，GCC 里 `.md`（machine description）文件起类似的作用。`pointwise_overrides_data` 就是一份这样的“机器描述”。

### TritonOverrides：Triton 后端

源码位置：`torch/_inductor/codegen/triton.py:852`。目的是把 IR 操作翻译为 Triton Python API 调用。语义域是 `str`（Triton Python 代码字符串）：输入是 IR 操作及其参数，输出是 Triton Python 代码片段。

```python
class TritonOverrides(OpOverrides):
    """Map element-wise ops to Triton"""

    @staticmethod
    def abs(x):
        return f"tl_math.abs({x})"

    @staticmethod
    def relu(x):
        return ops.maximum(ops.constant(0, torch.int32), x)

    @staticmethod
    def sigmoid(x):
        return f"tl.sigmoid({x})"

    @staticmethod
    def minimum(a, b):
        return f"triton_helpers.minimum({a}, {b})"

    @staticmethod
    def maximum(a, b):
        return f"triton_helpers.maximum({a}, {b})"

    @staticmethod
    def where(a, b, c):
        return f"tl.where({a}, {b}, {c})"

    @staticmethod
    def cos(x):
        return f"tl_math.cos({x})"

    @staticmethod
    def sin(x):
        return f"tl_math.sin({x})"

    @staticmethod
    def erf(x):
        return f"libdevice.erf({x})"

    @staticmethod
    def tanh(x):
        return f"libdevice.tanh({x})"
```

Triton 后端的代码生成就是字符串拼接：按操作类型生成调用 `tl.xxx`（Triton 内建函数）、`tl_math.xxx`（Triton 数学函数）、`libdevice.xxx`（CUDA libdevice 函数）或 `triton_helpers.xxx`（自定义辅助函数）的代码字符串。

`relu` 的实现不是翻译成某个 Triton 内建函数，而是分解为 `maximum(constant(0), x)`。这种操作分解（op decomposition）在编译器里很常见：把高层的操作改写成目标支持的基本操作。

它相当于 LLVM 的 `TargetLowering::LowerOperation`，把 IR 操作翻译成特定目标的机器指令；Triton 在这里扮演“目标机器”的角色，`TritonOverrides` 是指令选择器。

### TritonKernelOverrides：kernel 作用域内的 Triton 后端

源码位置：`torch/_inductor/codegen/triton.py:1321`。目的是在 Triton kernel 函数体内生成代码，可以使用 kernel 作用域内已经定义的索引变量和 mask 变量。

```python
class TritonKernelOverrides(TritonOverrides):
    """Map element-wise ops to Triton within a TritonKernel

    Unlike TritonOverrides, these assume the code is going to be inserted into
    the body of the main triton kernel and so it may use indexing and mask
    variables which are assumed to already be defined in the current scope.
    """
```

`TritonKernelOverrides` 继承 `TritonOverrides`，增加了对 kernel 作用域的感知，区别有四点：

1. `constant` 的形状感知：生成的常量需要匹配 kernel 的维度（`ndim`），因为 Triton 要求标量常量与 kernel 的维度匹配。
2. `index_expr` 的 kernel 感知：使用 `V.kernel.indexing` 生成与 kernel 当前 block 配置匹配的索引代码。
3. libdevice 路由：`_setup_libdevice_routing` 方法为 fp64 输入设置 libdevice 路由，即对 float64 输入使用 NVIDIA 的 libdevice 库实现，而不用 Triton 内建函数。
4. `load`、`store`、`reduction`：使用 kernel 的 buffer 管理系统生成指针算术、mask 生成和向量化加载/存储。

它相当于从“指令选择”扩展到“指令发射（instruction emission）”：不仅选择正确的指令，还要利用寄存器分配和指令调度等上下文信息。

### CppOverrides：C++ CPU 后端

源码位置：`torch/_inductor/codegen/cpp.py:664`。目的是把 IR 操作翻译为 C++ 代码，语义域是 `str`（C++ 代码字符串）。

```python
class CppOverrides(OpOverrides):
    """Map element-wise ops to C++"""

    @staticmethod
    def add(a, b):
        return f"{decltype_promoted(a, b)}({a} + {b})"

    @staticmethod
    def abs(x):
        return f"std::abs({x})"

    @staticmethod
    def sin(x):
        return f"std::sin({x})"

    @staticmethod
    def sqrt(x):
        return f"std::sqrt({x})"

    @staticmethod
    def exp(x):
        return f"std::exp({x})"

    @staticmethod
    def neg(x):
        return f"decltype({x})(-{x})"

    @staticmethod
    def relu(x):
        return f"std::max({x}, decltype({x})(0))"

    @staticmethod
    def where(a, b, c):
        return f"{a} ? {b} : {c}"

    @staticmethod
    def minimum(a, b):
        return f"min_propagate_nan({a}, {b})"

    @staticmethod
    def maximum(a, b):
        return f"max_propagate_nan({a}, {b})"
```

C++ 后端的一个特点是类型显式化：用 `decltype` 和显式类型转换保证 C++ 代码的类型正确。`add` 生成的代码是 `decltype_promoted(a, b)(a + b)` 这种带显式类型转换的形式，而不是简单的 `a + b`，因为 C++ 的整数提升规则可能与 PyTorch 的语义不同。`relu` 的实现 `std::max(x, decltype(x)(0))` 使用 C++ 标准库的 `std::max`，并用 `decltype` 保证比较时两边的类型一致。

### CppVecOverrides：SIMD 向量化的 C++ 后端

源码位置：`torch/_inductor/codegen/cpp.py:1097`。目的是生成 SIMD 向量化的 C++ 代码，利用 CPU 的向量指令集。`CppVecOverrides` 继承 `CppOverrides`，重写部分操作，改用向量化的函数实现，例如 `digamma`：

```python
# CppOverrides (标量版)
digamma = lambda x: f"calc_digamma({x})"

# CppVecOverrides (向量版)
digamma = lambda x: f"{x}.digamma()"  # 使用向量化类型的成员函数
```

`CppVecOverrides` 通常与 `#pragma omp simd` 或编译器内置的 SIMD 向量化配合使用，把标量循环自动转化成向量化的 SIMD 循环。

### CppTile2DOverrides：二维分块的向量化 C++ 后端

源码位置：`torch/_inductor/codegen/cpp.py:1868`。它专为图像处理等二维访问模式优化。`CppTile2DOverrides` 继承 `CppVecOverrides`，针对二维数据访问模式（如卷积操作中的 im2col）做了专门的重写：它重写了 `load` 和 `store` 方法，生成二维分块（tiled）的内存访问代码，以提高缓存局部性。

### HalideOverrides 与 MPSOverrides

Inductor 还支持其他后端，它们遵循相同的模式：`HalideOverrides` 把操作翻译为 Halide 调度语言，用于图像处理 pipeline 的优化；`MPSOverrides` 把操作翻译为 Apple Metal Performance Shaders 的代码。它们都继承自 `OpOverrides`，通过 `_initialize_pointwise_overrides` 安装各自的操作实现。

## 工具型 handler

### SimplifyIndexing：简化索引表达式

源码位置：`torch/_inductor/sizevars.py:950`。目的是用 SymPy 简化索引表达式，消除冗余计算。它不改变底层 handler 的返回值类型，只拦截并简化操作里的索引表达式。

```python
class SimplifyIndexing(V.WrapperHandler):
    """A wrapper around .virtualize.ops that uses var range information
    to simplify ModularIndexing/FloorDiv."""

    def __init__(self, inner, var_ranges):
        super().__init__(inner)
        self._simplify = lambda index: \
            V.graph.sizevars.simplify_with_ranges(index, var_ranges)

    def load(self, name, index):
        return self._inner.load(name, self._simplify(index))

    def store(self, name, index, value, mode=None):
        return self._inner.store(name, self._simplify(index), value, mode=mode)

    def index_expr(self, index, dtype):
        return self._inner.index_expr(self._simplify(index), dtype)
```

`SimplifyIndexing` 拦截所有带索引表达式的操作（`load`、`store`、`index_expr`、`check_bounds`），用 `V.graph.sizevars.simplify_with_ranges` 做 SymPy 层面的简化，简化时用到循环变量的取值范围 `var_ranges`。典型的简化有：

- `(i * 2) + (i * 3)` 化为 `i * 5`（合并同类项）；
- `ModularIndexing(i * 4, 1, 4)` 化为 `i % 4`（化简模运算）；
- `FloorDiv(i, 1)` 化为 `i`（消除恒等除法）。

它在 handler 链中的位置是最外层。`Kernel.__enter__` 安装的是 `CSEProxy(kernel, 后端 overrides)`，执行每个节点的 `inner_fn` 之前再在外面套一层 `SimplifyIndexing`，于是调用路径是：

```
IR 闭包 → SimplifyIndexing → CSEProxy → 后端 overrides（如 TritonKernelOverrides）
```

它相当于编译器里的指令简化（instruction simplification），LLVM 里对应 `InstSimplify` 和 `InstCombine` pass 的部分功能。

### CSEProxy：公共子表达式消除与代码写入

源码位置：`codegen/common.py:2375`。`CSEProxy` 把几项编译期的分析和优化集中在一个 handler 里：

1. 公共子表达式消除（CSE）；
2. 值域分析（通过 FX 节点的 bounds 或实时计算）；
3. dtype 传播；
4. 把代码行写入 kernel 的 buffer；
5. store cache 管理（store 之后紧跟 load 的优化）。

```python
class CSEProxy(DefaultHandler):
    name = "CSEProxy"

    def __init__(self, kernel, parent_handler):
        super().__init__()
        self.vr_analysis = ValueRangeAnalysis()
        self.kernel = kernel
        self.parent_handler = parent_handler

    def _default(self, name, args, kwargs):
        # 1. 计算值范围
        bounds = self._bound_variable(name, *args, **kwargs)

        # 2. 调用底层 Handler 生成代码
        value = getattr(self.parent_handler, name)(*args, **kwargs)

        # 3. 推断 dtype
        dtype_handler = DtypePropagationOpsHandler()
        output_dtype = getattr(dtype_handler, name)(*args, **kwargs)

        # 4. CSE + 代码写入
        def do_cse(v):
            csevar = V.kernel.cse.generate(
                V.kernel.compute, v,
                bounds=bounds, dtype=output_dtype
            )
            csevar.update_on_args(name, args, kwargs)
            return csevar

        return pytree.tree_map(do_cse, value)
```

`CSEProxy` 持有两个对象：`kernel` 是当前的 kernel 实例，`parent_handler` 是被它包装的后端 overrides。对每个操作，它先算出值域，再让后端 overrides 生成代码字符串，然后推导 dtype，最后交给 CSE 引擎去重并写入代码。前面的 `a + b` 追踪里步骤 5 讲的就是这个方法。

`V.kernel.cse` 是一个 `CSE` 类实例（`codegen/common.py:1772`），它维护三个数据结构：

- `_cache`：表达式字符串到 `CSEVariable` 的映射。同一个表达式第二次出现时，直接返回缓存的变量。
- `store_cache`：buffer 名称到最后一次存储的 `CSEVariable` 的映射。`store(buf, idx, val)` 之后紧跟 `load(buf, idx)` 时，直接返回 `val` 对应的缓存变量，不生成实际的内存加载。
- `invalidated_stores`：某些变量失效时，标记 `store_cache` 中对应的条目无效。

`CSE` 类里完成去重和代码写入的方法是 `CSE.generate`：

```python
def generate(self, buffer, expr, bounds=ValueRanges.unknown(),
             write=True, assignment=True, dtype=None):
    if isinstance(expr, CSEVariable):
        # 已经是 CSEVariable，直接更新 bounds 和 use_count
        expr.bounds = expr.bounds.tighten(bounds)
        expr.use_count += 1
        return expr

    cache_key = expr  # 字符串表达式
    var = self.try_get(cache_key)
    if not var:
        # 新表达式：创建新变量并写入代码
        var = self.newvar(bounds, dtype)
        self.put(cache_key, var)
        if write:
            buffer.writeline(f"{self.prefix}{var} = {expr}{self.suffix}")
    return var
```

如果传入的 `expr` 已经是一个 `CSEVariable`，就只收紧它的 bounds 并把 `use_count` 加一；否则用表达式字符串做缓存键查找，没找到就创建一个新变量，登记到缓存里，并在 `write` 为真时向 buffer 写入一行 `{prefix}{var} = {expr}{suffix}`。

`CSEVariable` 是在 `CSEProxy` 这一层流动的基本值单元：

```python
class CSEVariable:
    def __init__(self, name, bounds, dtype=None):
        self.name = name       # 变量名，如 "tmp0"
        self.bounds = bounds   # ValueRanges，值范围
        self.use_count = 1     # 使用次数（用于寄存器分配决策）
        self.dtype = dtype     # torch.dtype
```

`load` 方法里有 store cache 的优化：

```python
def load(self, name, index):
    # 检查是否刚存储过同样的缓冲区
    store_cache = self.kernel.cse.store_cache
    if name in store_cache:
        return store_cache[name]  # 直接返回缓存的 CSEVariable
    out = self.kernel.load(name, index)
    return out
```

也就是说：

```python
# IR 中：
store("buf", idx, tmp0)   # store_cache["buf"] = tmp0
# ... 其他操作 ...
x = load("buf", idx)      # 直接返回 tmp0，不生成 tl.load 代码
```

这是经典的 store-to-load 转发（store-to-load forwarding）优化，在硬件层面对应 CPU/GPU 从 store buffer 读取的优化。

`CSEProxy` 一层同时做了传统编译器里分属几个 pass 的事情：

| 传统 pass | 在 CSEProxy 中的对应 |
|---|---|
| 公共子表达式消除（CSE） | `_cache` 的去重逻辑 |
| 寄存器缓存（register caching） | `store_cache` 的 store-to-load 转发 |
| 类型传播（type propagation） | 通过 `DtypePropagationOpsHandler` |
| 值域跟踪（value range tracking） | 通过 `ValueRangeAnalysis` |
| 代码发射（code emission） | 把优化后的代码写入 `IndentedBuffer` |

### AddParenHandler、OpCounterCSE、SimpleCSEHandler、ExtractConstantsHandler

`AddParenHandler`（`ops_handler.py:1010`）是 `WrapperHandler` 的子类，为表达式加括号以保证运算优先级。这在 C++ 代码生成中尤其重要，因为 `a + b * c` 和 `(a + b) * c` 的语义完全不同。

```python
class AddParenHandler(WrapperHandler):
    def _default(self, name, args, kwargs):
        val = getattr(self._inner, name)(*args, **kwargs)
        if not val or isinstance(val, (sympy.Expr, tuple, list)):
            return val
        return f"({val})"
```

底层 handler 的返回值为空，或者是 SymPy 表达式、元组、列表时，原样返回；其他情况在两边加上括号。

`OpCounterCSE`（`ops_handler.py:1025`）在 CSE 去重的基础上统计操作数量。它比 `CountOps` 更精确，因为它考虑了 CSE 消除重复计算之后的实际操作数，用于融合盈利性分析。

`SimpleCSEHandler`（`ops_handler.py:1118`）是简化版的 CSE handler，用于非代码生成的场景。它只做去重，不支持 store cache 失效机制。

`ExtractConstantsHandler`（`ops_handler.py:1106`）继承 `NoopHandler`，只特殊处理 `constant` 操作，把它转化为 `ir.Constant` 节点，用于从 IR 中提取常量值。

## handler 链

多层 handler 可以层层包裹，每一层增加一个独立的关注点。调用从最外层进入，逐层传到最内层，结果再逐层返回。下面是两个阶段实际使用的链。

### 代码生成阶段的链

```
最外层：SimplifyIndexing
    │  负责：SymPy 索引简化
    │
    └─ CSEProxy
         │  负责：CSE 去重 + dtype 传播 + bounds 计算 + 代码写入
         │  （它使用的 V.kernel.cse 是执行公共子表达式消除的引擎）
         │
         └─ TritonOverrides（或 CppOverrides 等后端的 overrides）
              │  负责：将操作翻译为目标语言代码字符串
              │
              └─ OpOverrides                  ← 以下是继承关系
                   └─ OpDecompositions
                        └─ BasicMathOpsMixin
```

最外层的 `SimplifyIndexing` 由 `node.codegen` 在执行 `inner_fn` 之前安装，它包着的 `CSEProxy` 由 `Kernel.__enter__` 安装，`CSEProxy` 的 `parent_handler` 是当前后端的 overrides。图的最下面三行是 overrides 一侧的继承关系：`TritonOverrides` 继承 `OpOverrides`，后者继承 `OpDecompositions` 和 `BasicMathOpsMixin`。

### IR tracing 阶段的链

```
最外层：IndexPropagation
    │  负责：符号常量折叠 + 间接索引化简
    │
    └─ CountOps
         │  负责：操作计数
         │
         └─ CaptureIndexing
              │  负责：索引表达式捕获
              │
              └─ (torch.fx.Proxy —— FX 追踪代理)
```

这个链在 `LoopBody` 做 tracing 时使用，最内层接到 FX 的追踪代理上。

每一层都是独立的、可以替换的：去掉 `SimplifyIndexing` 这一层，代码仍然正确，但可能不够高效；把 `TritonOverrides` 换成 `CppOverrides`，就切换到了 CPU 后端；要增加新的分析或优化，写一个 `WrapperHandler` 并插到链里合适的位置即可。

### 同一个 IR 在四种 handler 下的执行结果

用计算 `relu(x + y)` 的闭包来看同一个 IR 在四种 handler 下的结果：

```python
def inner_fn(index):
    x = ops.load("x", index)
    y = ops.load("y", index)
    result = ops.add(x, y)
    result = ops.relu(result)
    ops.store("out", index, result)
```

#### MockHandler：调试和可视化

```python
with V.set_ops_handler(MockHandler()):
    inner_fn(index)
```

得到的是表示操作序列的字符串树：

```
ops.store('out', i,
    ops.relu(
        ops.add(
            ops.load('x', i),
            ops.load('y', i)
        )
    )
)
```

`MockHandler` 把每个操作变成 `"ops.xxx(args)"` 形式的字符串，组合起来就是 IR 的字符串表示，调试时可以直接看到 IR 的结构。

#### _RecordLoadStoreInner：依赖分析

```python
handler = _RecordLoadStoreInner(var_ranges, normalize=False)
with V.set_ops_handler(handler):
    inner_fn(index)
```

得到两个依赖集合：

```
reads = {
    MemoryDep("x", d0, (d0,), (S,)),   # 读缓冲区 x
    MemoryDep("y", d0, (d0,), (S,)),   # 读缓冲区 y
}
writes = {
    MemoryDep("out", d0, (d0,), (S,)), # 写缓冲区 out
}
```

`_RecordLoadStoreInner` 不关心计算细节，只记录谁读了什么、谁写了什么。调度器用这些信息判断两个计算节点能否融合：如果节点 A 写了某个 buffer，节点 B 也写了同一个 buffer（并且不是原子操作），它们就不能融合。

#### ValueRangeAnalysis：值域分析

```python
with V.set_ops_handler(ValueRangeAnalysis()):
    # 假设 x_range = ValueRanges[Expr](0, 1), y_range = ValueRanges[Expr](0, 1)
    result = inner_fn(index)
```

假设 `x` 和 `y` 的范围都是 `[0, 1]`，值范围的传播过程是：

```
load("x", d0)    → ValueRanges(0, 1)        # 保守假设：加载值范围未知
load("y", d0)    → ValueRanges(0, 1)        # 保守假设
add([0,1], [0,1]) → ValueRanges(0, 2)       # [0+0, 1+1] = [0, 2]
relu([0,2])       → ValueRanges(0, 2)       # max(0, [0,2]) = [0, 2]
```

`add` 的结果是两个区间的端点分别相加，`[0+0, 1+1] = [0, 2]`；`relu` 的结果是 `max(0, [0,2]) = [0, 2]`。值域分析的结果随后用于判断 `indirect_indexing` 是否需要边界检查，以及决定 dtype 转换是否安全。

#### CSEProxy、SimplifyIndexing、TritonKernelOverrides：代码生成

```python
# Kernel.__enter__ 已经安装了 CSEProxy(kernel, TritonKernelOverrides())
# node.codegen 在执行 inner_fn 之前再套一层 SimplifyIndexing
with V.set_ops_handler(SimplifyIndexing(V.get_ops_handler(), var_ranges)):
    inner_fn(index)
```

输出的 Triton Python 代码：

```python
tmp0 = tl.load(x_ptr + d0, mask=mask)      # load x
tmp1 = tl.load(y_ptr + d0, mask=mask)      # load y
tmp2 = triton_helpers.maximum(0, tmp0 + tmp1)  # relu(add(x, y))
tl.store(out_ptr + d0, tmp2, mask=mask)    # store result
```

在这条执行路径上，各层依次起作用：`CSEProxy` 检查每个操作是否是已经见过的公共子表达式（这次没有命中缓存）；`SimplifyIndexing` 简化索引表达式（这次索引 `d0` 已经是最简形式）；`TritonKernelOverrides` 把操作翻译成 Triton 代码；`CSEProxy` 把生成的代码写入 kernel 的 `IndentedBuffer`。

## 同一份 IR 的多种解释、handler 组合与副作用控制

**同一份 IR，多种解释。** IR 只表示一次（作为 Python 闭包），可以被不同的 handler 解释出完全不同的结果，因此不需要为每种分析单独构建 IR 数据结构。

**Python 解释器就是 IR 的解释器。** IR 是 Python callable，Python 的函数调用机制就是 IR 的执行引擎，不需要另外实现 IR 遍历器或解释器。

**handler 可以组合。** `WrapperHandler` 的装饰器模式使 handler 能自由组合。增加一个新的分析或优化 pass，只需要写一个 `WrapperHandler` 并插入到链中合适的位置。

**副作用的范围由每个 handler 自己决定。** 有的 handler 完全为了副作用（如 `FreeSymbolsOpsHandler` 收集符号），有的完全为了返回值（如 `TritonOverrides` 生成代码），有的两者兼有（如 `CSEProxy`）。

这套做法和访问者模式（Visitor pattern）要解决的是同一个问题，但方向相反。传统的做法是为每种分析写一个 visitor 类去遍历 AST；Inductor 里只需要写一个 handler 类并把它安装为 `V.ops`，Python 的方法分派机制完成剩下的工作。IR 不被遍历，而是 IR 闭包在执行时回调 handler。

## handler 全景与源码位置索引

IR 闭包通过 `V.ops` 这个线程局部的代理访问 handler。handler 分为分析型、工具型和代码生成型三类，覆盖了从类型推断、值域分析、数据依赖分析到多后端代码生成的各个编译阶段：

```
               ┌──────────────────────────────────────────────┐
               │         IR Closure (Python Callable)         │
               │    内部调用 V.ops.load / V.ops.add / ...     │
               └───────────────────────┬──────────────────────┘
                                       │
                                       ▼
               ┌──────────────────────────────────────────────┐
               │          V.ops (Thread-Local Proxy)          │
               │     V.set_ops_handler(handler) 切换实现      │
               └───────────────────────┬──────────────────────┘
           ┌───────────────────────────┼────────────────────────────┐
           │                           │                            │
┌──────────▼─────────┐      ┌──────────▼─────────┐      ┌───────────▼──────────┐
│ 分析型 handler     │      │ 工具型 handler     │      │ 代码生成型 handler   │
├────────────────────┤      ├────────────────────┤      ├──────────────────────┤
│ DtypePropagation   │      │ SimplifyIndexing   │      │ OpOverrides (基类)   │
│ ValueRangeAnalysis │      │ CSEProxy           │      │ ├─ TritonOverrides   │
│ IndexPropagation   │      │ AddParenHandler    │      │ │  └─ TritonKernel...│
│ FreeSymbols        │      │ OpCounterCSE       │      │ ├─ CppOverrides      │
│ RecordLoadStore    │      │ SimpleCSEHandler   │      │ │  └─ CppVecOverrides│
│ CountOps           │      │                    │      │ │     └─ CppTile2D...│
│ CaptureIndexing    │      │                    │      │ ├─ HalideOverrides   │
│                    │      │                    │      │ └─ MPSOverrides      │
└────────────────────┘      └────────────────────┘      └──────────────────────┘
```

各 handler 的源码位置、语义域和用途汇总如下（同一个文件第二次出现时只写文件名）：

| handler | 源码位置 | 语义域 | 用途 |
|---|---|---|---|
| `DefaultHandler` | `torch/_inductor/ops_handler.py:719` | 由子类决定 | 大多数 handler 的基类，用 `_init_cls` 生成全部操作方法 |
| `WrapperHandler` | `ops_handler.py:1002` | 透传 | 持有内部 handler 并转发的基类 |
| `MockHandler` | `ops_handler.py:900` | `str` | IR 调试与可视化；`RecordLoadStore` 的基类 |
| `NoopHandler` | `ops_handler.py:794` | `None` | 只验证结构或只取副作用的场景 |
| `DtypePropagationOpsHandler` | `torch/_inductor/dtype_propagation.py:81` | `torch.dtype` | 类型推断 |
| `ValueRangeAnalysis` | `torch/_inductor/bounds.py:152` | `ValueRanges[Expr]` | 越界检查、优化决策 |
| `SymPyOps` | `torch/_inductor/index_propagation.py:71` | `TypedExpr` | 常量折叠、索引简化 |
| `IndexPropagation` | `index_propagation.py:191` | `TypedExpr` | 同上，在底层 handler 之上增加符号传播 |
| `FreeSymbolsOpsHandler` | `torch/_inductor/dependencies.py:753` | `None` | 活跃变量分析 |
| `_RecordLoadStoreInner` | `dependencies.py:444` | `str`（带副作用） | 数据依赖分析 |
| `CountOps` | `torch/_inductor/loop_body.py:518` | 透传 | 操作计数 |
| `CaptureIndexing` | `loop_body.py:528` | `torch.fx.Proxy` | 索引表达式追踪 |
| `SimplifyIndexing` | `torch/_inductor/sizevars.py:950` | 透传 | SymPy 索引简化 |
| `CSEProxy` | `codegen/common.py:2375` | `CSEVariable` | CSE、dtype 传播、值域分析、代码写入、store cache |
| `AddParenHandler` | `ops_handler.py:1010` | — | 为表达式加括号 |
| `OpCounterCSE` | `ops_handler.py:1025` | — | CSE 去重基础上的操作计数 |
| `SimpleCSEHandler` | `ops_handler.py:1118` | — | 简化版 CSE，只做去重 |
| `ExtractConstantsHandler` | `ops_handler.py:1106` | — | 把常量提取为 `ir.Constant` 节点 |
| `OpOverrides` | `codegen/common.py:876` | `str` | 所有后端 overrides 的基类 |
| `TritonOverrides` | `torch/_inductor/codegen/triton.py:852` | `str` | Triton 后端 |
| `TritonKernelOverrides` | `triton.py:1321` | `str` | kernel 作用域内的 Triton 后端 |
| `CppOverrides` | `torch/_inductor/codegen/cpp.py:664` | `str` | C++ CPU 后端 |
| `CppVecOverrides` | `cpp.py:1097` | `str` | SIMD 向量化的 C++ 后端 |
| `CppTile2DOverrides` | `cpp.py:1868` | `str` | 二维分块的向量化 C++ 后端 |
| `HalideOverrides`、`MPSOverrides` | — | `str` | Halide、Apple MPS 后端 |

## 小结

这一章的结论可以归纳为以下几点。

1. `Virtualized<T>` 用线程局部存储加 context manager 实现动态作用域：`with V.set_xxx(...)` 进入时保存旧值并设置新值，退出时恢复旧值，嵌套使用安全，多线程之间互不干扰。`V` 是所有 `Virtualized` 实例的统一入口；生命周期长的上下文（`V.fake_mode`、`V.graph` 等）在外层设置，生命周期短的上下文（`V.ops`、`V.kernel`、`V.current_node` 等）在内层切换。
2. IR 是 Python 闭包，只定义一次。依赖分析、操作计数、值域分析、代码生成各自安装一个 handler，把同一个闭包重新执行一遍，得到不同类型的结果。handler 中流动的值的类型由 `OpsHandler[T]` 的类型参数 `T` 决定。
3. 闭包里的一个 `a + b` 依次经过 `OpsValue`（重载运算符）、`OpsWrapper`（在 `OpsValue` 和裸值之间转换）、`Virtualized`（找到当前 handler）和 handler 本身。代码生成阶段的 handler 链是 `SimplifyIndexing`、`CSEProxy` 和后端 overrides，其中 `CSEProxy._default` 依次完成值域计算、代码字符串生成、dtype 推导和 CSE 去重。
4. 增加一种新的解释方式，做法是写一个 handler 并用 `V.set_ops_handler` 安装：继承 `DefaultHandler` 时只需覆盖 `_default` 或特定的操作；新的分析或优化也可以写成 `WrapperHandler` 的子类，插入到 handler 链中。增加一个新的后端，做法是继承 `OpOverrides`，并在 `pointwise_overrides_data` 里提供各个后端的实现。
