# 16 JIT 编译系统与缓存

Triton 把一个 kernel 从 Python 源码编译到 CUBIN，要经过 TTIR、TTGIR、LLVM IR、PTX 等阶段。除了各个阶段内部的变换，编译系统还要回答另一个问题：编译在什么时候发生、怎样组织。具体地说，用户写完一个带 `@triton.jit` 的函数并调用它之后，运行时怎样决定是编译还是复用已有结果，`compile()` 怎样把后端注册的各个阶段串起来，缓存用什么做键、什么情况下会失效，多个 kernel 的编译怎样并行，以及不需要 Python 运行时的提前编译怎样做。

这一层的输入是 `JITFunction` 对象和一次调用的实际参数，输出是已经加载到 GPU 上、可以直接启动的 `CompiledKernel`。整个系统分成三层：`JITFunction.run()` 管理进程内的内存缓存，并决定是编译还是命中缓存；`compile()` 编排编译流水线，管理磁盘缓存和远程缓存；后端的 `add_stages()` 给出具体的 pass 序列。

## JIT 编译与提前编译

即时编译（Just-In-Time，JIT）是相对提前编译（Ahead-Of-Time，AOT）的一种编译策略。AOT 编译器在程序运行之前完成全部编译工作，例如 `gcc` 编译 C 程序；JIT 编译器把编译推迟到程序运行时，在需要执行某段代码时才触发编译。按照 *Engineering a Compiler* 第 1 章 "Compilation and Interpretation" 一节的归纳，JIT 编译有三个关键特征：

1. 延迟编译（lazy compilation）：只编译实际被调用的代码路径，未使用的代码不产生编译开销。
2. 运行时信息可用：JIT 编译器能拿到 AOT 编译器拿不到的运行时信息，例如输入数据的确切大小、具体的硬件参数，因此可以做出更激进的优化。
3. 编译开销在关键路径上：编译耗时直接增加程序的启动延迟，所以必须用缓存来避免重复编译。

GPU kernel 的编译同时体现这三点。kernel 的实例化参数，例如块（tile）大小、数据类型、`num_warps`，要到运行时才确定。如果采用 AOT，就必须为所有可能的参数组合预先编译，编译时间会随组合数增长。JIT 让每次编译只针对实际使用的参数组合，编译次数大幅减少。

在 Triton 中，`@triton.jit` 装饰器创建 `JITFunction` 对象。kernel 第一次以特定参数被调用时，`JITFunction.run()` 触发编译；之后相同参数的调用直接从缓存里取出 `CompiledKernel` 对象（`triton/python/triton/runtime/jit.py:720-775`，下文只写文件名 `jit.py`）。

## 为什么 Triton 选择 JIT

Triton 的编程模型以块为基本单元。kernel 的块大小（`BLOCK_SIZE`）、warp 数量（`num_warps`）、流水线的级数（`num_stages`）等参数必须在编译时确定，因为它们直接影响寄存器分配、共享内存分配和指令调度。这些参数取什么值最好，取决于三方面：输入数据的形状和数据类型，GPU 的具体型号和能力，这两者要到运行时才知道；还有用户给定的约束，例如延迟和吞吐量之间的取舍。

如果采用 AOT，就要为所有参数组合预先编译。按一个典型的搜索空间估算：`BLOCK_SIZE` 取 16 到 512 之间的 2 的幂，共 6 种；`num_warps` 4 种；`num_stages` 3 种；再乘上 N 种数据类型。组合数太多，AOT 无法实行。JIT 加缓存是另一种做法：按需编译，一次编译，多次使用。

## 三层调度结构

Triton 的编译调度分成三层：

```
Layer 1: JITFunction.run()       —— 用户调用入口，管理内存缓存，决定编译还是命中缓存
Layer 2: compiler.compile()      —— 编译流水线编排，管理磁盘缓存和远程缓存，驱动各个 pass 阶段
Layer 3: backend.add_stages()    —— 提供具体的 pass 序列，执行 IR → IR → ... → binary 的变换
```

Layer 1 面向用户，Layer 2 面向编译器开发者，Layer 3 面向后端开发者，三层之间通过固定的接口通信。

三层合起来实现三个核心功能。第一是 JIT 编译：`@triton.jit` 装饰的 Python 函数在首次调用时触发完整的编译流水线。第二是内容寻址缓存：缓存键由源码、选项、硬件、环境变量的哈希生成，用它自动判断是否需要重新编译。第三是异步编译：通过 `concurrent.futures` 把编译任务提交到线程池，让编译与 kernel 执行重叠。

## 核心类的继承与组合关系

```mermaid
classDiagram
    class JITCallable {
        +fn: Function
        +signature: Signature
        +_src: str
        +hash: str
        +used_global_vals: dict
        +cache_key: str
        +parse(): AST
    }

    class JITFunction {
        +params: list~KernelParam~
        +device_caches: defaultdict
        +run(*args, grid, warmup, **kwargs)
        +_do_compile(key, signature, device, constexprs, options, attrs, warmup)
        +create_binder()
    }

    class ASTSource {
        +fn: JITFunction
        +signature: dict
        +constants: dict
        +attrs: dict
        +hash(): str
        +make_ir(target, options, codegen_fns, module_map, context)
    }

    class CompiledKernel {
        +src: ASTSource
        +hash: str
        +metadata: KernelMetadata
        +asm: AsmDict
        +kernel: bytes
        +run( grid_x, grid_y, grid_z, ...)
        +launch_metadata(grid, stream, *args)
    }

    class CacheManager {
        <<abstract>>
        +get_file(filename): Optional[str]
        +put(data, filename, binary): str
        +get_group(filename): Optional[Dict]
        +put_group(filename, group)
    }

    class FileCacheManager {
        +cache_dir: str
        +_make_path(filename): str
        +put(data, filename, binary): str
    }

    class RemoteCacheManager {
        +_backend: RemoteCacheBackend
        +_file_cache_manager: FileCacheManager
    }

    class FutureKernel {
        +future: Future
        +kernel: CompiledKernel
        +result(): CompiledKernel
    }

    class AsyncCompileMode {
        +executor: Executor
        +submit(key, compile_fn, finalize_fn): FutureKernel
    }

    class compile_fn["compile()"]

    JITCallable <|-- JITFunction
    JITFunction --> ASTSource : creates
    ASTSource --> compile_fn : feeds into
    compile_fn --> CompiledKernel : returns
    CacheManager <|-- FileCacheManager
    CacheManager <|-- RemoteCacheManager
    AsyncCompileMode --> FutureKernel : creates
```

下面按类逐一说明。`JITFunction` 由 `@triton.jit` 创建，它为一次编译创建 `ASTSource`；`ASTSource` 作为输入交给 `compile()`，`compile()` 返回 `CompiledKernel`。缓存由抽象类 `CacheManager` 的两个子类负责：`FileCacheManager` 管磁盘，`RemoteCacheManager` 持有一个 `FileCacheManager` 和一个远程后端。异步编译由 `AsyncCompileMode` 提交任务，返回 `FutureKernel`。

## JITFunction：调用入口与内存缓存

`JITFunction` 的定义是 `class JITFunction(JITCallable, KernelInterface[T])`（`jit.py:622`，整个类在 622-920 行）。它是 `@triton.jit` 装饰器的产物，也是缓存的持有者，`run()` 方法管理内存层的 kernel 缓存。它是线程安全的，每个设备有独立的 `device_caches`。

它有两个关键属性。`params` 是 `list[KernelParam]`，即函数参数的元数据列表；每个 `KernelParam` 记录参数名、类型注解、是否为 `constexpr`、是否不做特化（specialization）。`device_caches` 是一个 `defaultdict`，内容是 `{device_id: (kernel_cache, kernel_key_cache, target, backend, binder)}`（`jit.py:802`），其中 `kernel_cache` 是 `dict[tuple, CompiledKernel]`，也就是内存层缓存，保存"键到 `CompiledKernel`"的映射（`jit.py:732`）。

一次调用里的缓存检查流程如下（`jit.py:720-775`）：

```
run(*args, grid, warmup, **kwargs)
  ├── binder(*args, **kwargs) → bound_args, specialization, options
  ├── compute_cache_key(kernel_key_cache, specialization, options) → key
  ├── kernel = kernel_cache.get(key)
  │   ├── HIT: 检查 used_global_vals 是否变化 → launch or return
  │   └── MISS: _do_compile(key, ...)
  │       ├── 创建 ASTSource(self, signature, constexprs, attrs)
  │       ├── 检查 AsyncCompileMode 是否激活
  │       │   ├── 是: async_mode.submit(cache_key, compile_fn, finalize_fn) → FutureKernel
  │       │   └── 否: self.compile(src, target, options) → CompiledKernel
  │       └── kernel_cache[key] = kernel
  └── launch kernel
```

这里有两个设计决策。第一，`device_caches` 用 `defaultdict(self.create_binder)`，而不是一个全局的 `dict`，因为不同 GPU（例如 NVIDIA 和 AMD）的后端和选项体系完全不同，必须按设备隔离。第二，`create_binder()` 预先计算 `CompiledKernel`、`compile`、`ASTSource` 等类的引用，避免每次调用 `run()` 时重新 import，从而减少 kernel 启动在 Python 层的开销。

## 块级编程模型对缓存键的影响

Triton 的语义要求块大小在编译时确定，因此同一个 kernel 的不同块大小组合会被当作不同的编译实例，各有独立的缓存键和编译产物。编译系统要高效地管理成千上万个这样的变体，不能依赖"一个函数对应一个编译结果"的简单映射。这就是内存缓存使用二维键（`specialization + options`）、而不是一维的函数名键的原因。`compute_cache_key()`（`jit.py:586-607`）专门处理 `JITCallable` 对象的序列化：把它替换成 `cache_key` 字符串，使 `specialization` 元组可以被哈希。

## ASTSource：编译输入的统一表示

`ASTSource`（`triton/python/triton/compiler/compiler.py:52-81`，下文这个主模块只写文件名 `compiler.py`）是编译流水线输入的统一表示。它封装四样内容：被编译的函数对象 `fn`，函数签名 `signature`，编译时常量 `constants`（`constexpr` 参数的具体值），以及属性 `attrs`（例如对齐提示 `tt.divisibility`）。

`hash()` 方法（`compiler.py:71-76`）把这些内容拼成一个字符串再取 SHA-256：

```python
def hash(self):
    sorted_sig = [v for k, v in sorted(self.signature.items())]
    get_key = lambda x: x.cache_key if hasattr(x, 'cache_key') else str(x)
    constants_key = '-'.join([get_key(v) for k, v in sorted(self.constants.items())])
    key = f"{self.fn.cache_key}-{str(self.attrs)}-{sorted_sig}-{constants_key}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()
```

其中 `self.fn.cache_key` 是 `JITCallable` 的 `cache_key` 属性（`jit.py:511-532`），它递归地包含函数源码、所有被引用的 `JITCallable` 的缓存键，以及用到的全局变量的值。这条包含关系是递归的，所以依赖一变，主 kernel 的缓存键随之改变，缓存自动失效。

`make_ir()` 方法（`compiler.py:78-81`）把工作委托给 `code_generator.ast_to_ttir()`，由它把 Python AST 转换成 MLIR 的 TTIR 模块：

```python
def make_ir(self, target, options, codegen_fns, module_map, context):
    from .code_generator import ast_to_ttir
    return ast_to_ttir(self.fn, self, context=context, options=options,
                       codegen_fns=codegen_fns, module_map=module_map)
```

## 缓存键的组成

缓存系统需要一种办法判断两个编译请求是否等价，这靠缓存键（cache key）实现：把影响编译结果的所有因素（源代码、编译选项、硬件架构、依赖库版本等）编码成一个字符串，再对它取哈希。

Triton 的缓存以内容寻址（content-addressing）为设计原则：缓存键由内容（源码哈希、backend 哈希等）计算得出，不由文件名或时间戳决定。这带来两个结果。内容相同的 kernel 总能命中缓存，不管它在代码库的什么位置定义；Triton 编译器自身代码的修改会通过 `triton_key()` 自动改变所有缓存键，用户不需要手动清理缓存。

`get_cache_key()`（`triton/python/triton/runtime/cache.py:315-317`，下文只写文件名 `cache.py`）把五个组成部分用 `-` 拼接起来：

```python
key = f"{triton_key()}-{src.hash()}-{backend.hash()}-{backend_options.hash()}-{str(sorted(env_vars.items()))}"
```

| 组成部分 | 内容 |
|---|---|
| `triton_key()` | Triton 编译器自身源码和 `libtriton.so` 的版本哈希（`cache.py:279-312`） |
| `src.hash()` | kernel 源码的哈希，即 `ASTSource.hash()` |
| `backend.hash()` | 后端（如 CUDA）的哈希 |
| `backend_options.hash()` | 编译选项的哈希 |
| `str(sorted(env_vars.items()))` | 影响编译的环境变量列表 |

从最内层到最外层，完整的组成如下：

```
get_cache_key(src, backend, backend_options, env_vars)
 =
  triton_key()                     # 所有 Triton 编译器源码 + libtriton.so 的 SHA-256 聚合
  + "-" + src.hash()               # ASTSource.hash(): fn.cache_key + attrs + signature + constants
  + "-" + backend.hash()           # CUDABackend.hash(): ptxas 版本 + target arch
  + "-" + backend_options.hash()   # CUDAOptions.hash(): num_warps, num_ctas, extern_libs 等
  + "-" + str(sorted(env_vars.items()))  # 影响编译的环境变量键值对

其中:
  fn.cache_key =
    DependenciesFinder.ret  (函数源码 + 所有依赖 JITCallable 的 cache_key 的 SHA-256)
    + starting_line_number
    + constexpr 全局变量的值

  triton_key() =
    __version__
    + SHA-256(cache.py)
    + SHA-256(所有 triton/compiler/* 文件)
    + SHA-256(所有 triton/backends/* 文件)
    + SHA-256(libtriton.so)
    + SHA-256(所有 triton/language/* 文件)
```

这套组成回答了三个设计问题。

为什么 `fn.cache_key` 要包含 `starting_line_number`？两个内容相同的 kernel 如果定义在不同的行号，行号会进入调试信息（PTX 里的 line info），影响生成的 `.loc` 指令，编译产物并不相同。

为什么 `triton_key()` 包含这么多内容？缓存键要在"稳定"和"安全"之间取舍：稳定指不轻易变化，以保证缓存命中率；安全指任何可能影响编译结果的变化都导致失效。当前的设计偏向安全，Triton 编译器代码的任何修改都会让所有缓存失效。这样取舍的理由是编译正确性比编译速度更重要。

为什么把 `env_vars` 作为独立的一项？某些环境变量（如 `TRITON_DEBUG`）会改变编译行为，但不会自动体现在选项的计算里。`get_cache_invalidating_env_vars()` 返回的就是这类变量的列表。

## 缓存失效策略

缓存失效要在两种倾向之间取得平衡：过于保守会带来不必要的重编译，过于激进会使用已经过期的缓存结果。常见的失效策略有三种：

| 策略 | 做法 | 特点 |
|---|---|---|
| 全量失效（full invalidation） | 任何变化都让全部缓存失效 | 最简单，也最低效 |
| 细粒度失效（fine-grained invalidation） | 只让受影响的部分失效 | 实现复杂，效率高 |
| 基于环境变量的失效 | 跟踪环境变量的变化来触发失效 | 补充前两种策略覆盖不到的情况 |

Triton 采用混合策略。核心是内容寻址：缓存键包含所有相关因素的哈希，任何变化都会改变哈希值，得到不同的键，这属于细粒度失效。在此之上，`get_cache_invalidating_env_vars()`（C++ 实现，定义在 `libtriton` 中）返回一组关键环境变量的列表，这些环境变量的变化应当迫使缓存失效，因为它们可能改变编译行为，却不一定体现在源码或选项的哈希里。

## 为什么用内容寻址而不是路径寻址

传统的编译器缓存（如 `ccache`）通常把文件路径作为缓存键的一部分。Triton 选择内容寻址，有三个原因。

1. Python 的动态性。同一个 Python 文件可能被复制到多个项目里，kernel 代码也可能通过 `exec()` 动态生成。路径不可靠，内容才可靠。
2. 依赖追踪。`JITFunction.cache_key`（`jit.py:511-532`）不仅包含函数自身的源码，还包含它依赖的所有 `JITCallable` 的 `cache_key`。一个 kernel 调用 helper 函数时，helper 函数的变化会自动反映到主 kernel 的缓存键里。
3. Triton 版本升级。`triton_key()`（`cache.py:279-312`）扫描并哈希所有 Triton 源码文件（frontend、compiler、backends、language）和 `libtriton.so`。用户升级 Triton 之后，即使 kernel 代码不变，编译结果也可能不同，因为编译器的优化策略变了。缓存键里包含编译器的版本信息，这种情况就自动处理了。

## SHA-256 与 Base32

Triton 的缓存系统大量使用 `hashlib.sha256()`。SHA-256 属于 SHA-2 家族，产生 256 位（64 个十六进制字符）的哈希值，具有三条性质：

- 确定性（deterministic）：相同输入总是产生相同输出。
- 抗碰撞性（collision resistance）：实际应用中，不同输入产生相同哈希值的概率极低（约 $2^{-128}$）。
- 雪崩效应（avalanche effect）：输入的微小变化导致输出剧烈变化。

在 Triton 缓存中，确定性保证了缓存的可重现性；雪崩效应保证任何参数的微小变化（例如修改一个 `constexpr` 的值）都会产生完全不同的缓存键。

`cache.py:249-251` 的 `_base32()` 把十六进制的哈希键转换成 Base32 编码：

```python
def _base32(key):
    return base64.b32encode(bytes.fromhex(key)).decode("utf-8").rstrip("=")
```

这样做的目的是缩短目录名长度，并避免文件系统上的特殊字符问题。Base32 使用 `A-Z` 和 `2-7` 共 32 个字符，不含特殊符号，适合做文件系统路径。`get_cache_manager()` 用 `_base32()` 编码后的哈希作为缓存子目录名。

## 缓存的三个层次

编译器缓存的本质是用空间换时间：把昂贵计算（编译）的结果（生成的二进制代码）存起来，用输入（源代码、编译选项）的哈希值做键来查找。*Engineering a Compiler* 第 1 章 "Compiler Organization" 一节把缓存设计要考虑的层次分为三种：

| 层次 | 存储位置 | 生命周期 | 访问速度 |
|---|---|---|---|
| 内存缓存（in-memory cache） | 进程内存中的 Python `dict` | 进程内 | 最快 |
| 磁盘缓存（disk cache） | 文件系统 `~/.triton/cache/` | 跨进程持久化 | 中等 |
| 远程缓存（remote cache） | Redis 等分布式存储 | 跨机器共享 | 最慢 |

单一层次的缓存无法兼顾所有场景。内存缓存提供亚微秒级查找，但进程重启后丢失；磁盘缓存跨进程持久化，但需要文件系统 I/O；远程缓存在多机训练场景里避免每台机器重复编译同一个 kernel。

Triton 里三层的对应实现如下：

- 内存缓存：`JITFunction.device_caches`（`jit.py:802`），按 GPU 设备分组的 `defaultdict`，存储"键到 `CompiledKernel`"的映射（`jit.py:732`）。
- 磁盘缓存：`FileCacheManager`（`cache.py:36-126`），读写 `~/.triton/cache/` 下的文件。
- 远程缓存：`RemoteCacheManager`（`cache.py:168-246`）和 `RedisRemoteCacheBackend`（`cache.py:146-165`），通过环境变量 `TRITON_REMOTE_CACHE_BACKEND` 配置。

## Kernel 缓存与编译产物缓存的分工

进程内的 kernel 缓存和磁盘上的编译产物缓存是两级不同的缓存：

| 缓存层 | 位置 | 职责 | 关键代码 |
|---|---|---|---|
| Kernel 缓存 | `JITFunction.device_caches[device]` | 避免重复调用 `compile()` | `jit.py:732, 744, 896-897` |
| 编译产物缓存 | `FileCacheManager`，位于 `~/.triton/cache/` | 避免重复执行整个编译流水线 | `compiler.py:246-251` |

Kernel 缓存解决的问题是"同一个进程内，同一参数组合的 kernel 只编译一次"。编译产物缓存解决的问题是"同一台机器上，同一个 kernel 跨进程只编译一次"。两者互补，一次调用有三种情况：

- 进程内命中 kernel 缓存：完全跳过 `compile()`，比走磁盘缓存更快。
- 进程内未命中、磁盘缓存命中：跳过编译流水线，但需要读取缓存的二进制并加载到 GPU。
- 两者都未命中：触发完整编译。

## FileCacheManager：磁盘缓存

抽象类 `CacheManager` 规定四个方法：`get_file(filename)` 和 `put(data, filename, binary)` 读写单个文件，`get_group(filename)` 和 `put_group(filename, group)` 读写一组文件。它的本地文件系统实现是 `class FileCacheManager(CacheManager)`（`cache.py:36-126`），持有 `cache_dir`，用 `_make_path(filename)` 拼出文件路径。缓存目录 `cache_knobs.dir` 的默认值是 `~/.triton/cache/`（`triton/python/triton/knobs.py`，L343-354）。

缓存目录的结构如下：

```
~/.triton/cache/
└── <base32_hash>/
    ├── __grp__kernel_name.json     # group metadata (child_paths 映射)
    ├── kernel_name.json            # JSON 元数据文件
    ├── kernel_name.ttir            # TTIR dump
    ├── kernel_name.ttgir           # TTGIR dump
    ├── kernel_name.llir            # LLVM IR dump
    ├── kernel_name.ptx             # PTX 汇编
    ├── kernel_name.cubin           # CUBIN 二进制
    └── lock                        # 文件锁标记
```

`put()` 方法（`cache.py:102-126`）用"临时目录加 `os.replace()`"的办法保证写入是原子的：

```python
temp_dir = os.path.join(self.cache_dir, f"tmp.pid_{pid}_{rnd_id}")
os.makedirs(temp_dir, exist_ok=True)
temp_path = os.path.join(temp_dir, filename)
with open(temp_path, mode) as f:
    f.write(data)
os.replace(temp_path, filepath)  # atomic on POSIX
os.removedirs(temp_dir)
```

`os.replace()` 在 POSIX 系统上是原子操作，所以即使进程在写入过程中崩溃，`filepath` 也不会出现半写入的文件。多个进程并发编译同一个 kernel 时，这一点是必要的。

一个 kernel 的编译会产生多个文件（TTIR、TTGIR、LLIR、PTX、CUBIN、JSON 元数据）。`put_group()` 把这些文件组织成一个 group，用带 `__grp__` 前缀的 JSON 文件记录 `child_paths` 映射。这样在缓存命中时可以一次性确认所有文件都在。

## compile() 怎样编排各编译阶段

`compile()`（`compiler.py:226-363`）是编译流水线的编排器。下面的时序图给出一次调用里内存缓存、磁盘缓存和编译阶段之间的关系：

```mermaid
sequenceDiagram
    participant User as User Code
    participant JIT as JITFunction.run()
    participant Compile as compile()
    participant Backend as CUDABackend
    participant Cache as FileCacheManager
    participant GPU as GPU Driver

    User->>JIT: kernel[grid](args)
    JIT->>JIT: binder → specialization, options
    JIT->>JIT: compute_cache_key → key
    JIT->>JIT: kernel_cache.get(key)
    alt Memory cache HIT
        JIT->>GPU: kernel.run(grid, stream, args)
    else Memory cache MISS
        JIT->>JIT: _do_compile()
        JIT->>JIT: ASTSource(self, sig, constexprs, attrs)
        JIT->>Compile: compile(src, target, options)
        Compile->>Compile: get_cache_key(src, backend, options, env_vars)
        Compile->>Cache: get_cache_manager(hash)
        Compile->>Cache: get_group(metadata_filename)
        alt Disk cache HIT
            Cache-->>Compile: metadata_group
            Compile-->>JIT: CompiledKernel (from cache)
        else Disk cache MISS
            Compile->>ASTSource: make_ir() → TTIR module
            Compile->>Compile: store TTIR to cache
            loop For each stage in stages
                Compile->>Backend: compile_ir(module, metadata)
                Backend-->>Compile: next_module
                Compile->>Cache: put(next_module, filename)
            end
            Compile->>Cache: put_group(metadata_filename, group)
            Compile-->>JIT: CompiledKernel (newly compiled)
        end
        JIT->>JIT: kernel_cache[key] = kernel
        JIT->>GPU: kernel.run(grid, stream, args)
    end
```

内存缓存未命中时，`compile()` 先用 `get_cache_key(src, backend, options, env_vars)` 算出键，用 `get_cache_manager(hash(key))` 得到 `FileCacheManager`，再调用 `get_group(metadata_filename)` 查磁盘缓存。磁盘也未命中时，它创建 MLIR context 并加载 dialect，调用 `src.make_ir()` 生成 TTIR 模块并存入缓存，然后逐个执行后端注册的阶段，把每个阶段的输出写进缓存，最后用 `put_group(metadata_filename, group)` 写入 group 元数据并返回 `CompiledKernel`。

各阶段由后端的 `add_stages()` 注册。NVIDIA 后端的注册代码在 `triton/third_party/nvidia/backend/compiler.py` 的 576-587 行，阶段顺序是 `ttir → ttgir → llir → ptx → cubin`（579-585 行）。`compile()` 按顺序调用它们（`compiler.py:326-356`）：

```python
for ext, compile_ir in list(stages.items())[first_stage:]:
    next_module = compile_ir(module, metadata)
    # ... cache management ...
    module = next_module
```

每个阶段的输出都写入缓存，形成 `{name}.ttir`、`{name}.ttgir`、`{name}.llir`、`{name}.ptx`、`{name}.cubin` 文件。这种按阶段缓存的机制允许后续调用跳过已经完成的编译步骤，循环从阶段列表里 `first_stage` 指定的位置开始。各阶段内部的 pass 流水线见 [18-端到端流程回顾](18-端到端流程回顾.md)。

## CompiledKernel：编译产物的运行时表示

`CompiledKernel`（`compiler.py:407-513`）封装编译完成的 kernel，包含以下内容：

- `src: ASTSource`，即这次编译的输入。
- `hash: str`。
- `metadata: KernelMetadata`，一个 namedtuple，字段来自 JSON 元数据文件，包括 `num_warps`、`shared`、`name` 等。
- `asm: AsmDict`，各阶段 IR 文本（`ttir`、`ttgir`、`llir`、`ptx`）和二进制（`cubin`）。
- `kernel: bytes`，CUBIN 二进制的引用。
- `module`、`function`，CUDA module 和 function 句柄，延迟到 `_init_handles()` 里加载。

延迟加载的代码在 `compiler.py:448-483`：

```python
def _init_handles(self):
    if self.module is not None:
        return
    device = driver.active.get_current_device()
    self._run = driver.active.launcher_cls(self.src, self.metadata)
    self.module, self.function, self.n_regs, self.n_spills, self.n_max_threads = \
        driver.active.utils.load_binary(self.name, self.kernel, self.metadata.shared, device)
```

`module` 和 `function` 在第一次实际启动时才加载，由 `run` 属性触发。这样做有两个好处。第一，命中了缓存但从未被实际执行的 kernel（例如被 autotuner 剪掉的 config）不会占用 GPU 资源去加载二进制。第二，在异步编译场景中，`FutureKernel` 可以先返回一个 `CompiledKernel` 的引用，不用等 CUDA driver 完成加载。

## 异步编译：FutureKernel 与 AsyncCompileMode

一个包含数百个 kernel 的大模型（例如 LLM 推理），如果顺序编译每个 kernel，可能要几分钟。Triton 利用两个事实来缩短这段时间：kernel 之间的编译互相独立；编译不依赖 GPU 执行。因此它用 `ThreadPoolExecutor` 并行编译多个 kernel，并引入代理对象 `FutureKernel`，让调用者像使用普通 `CompiledKernel` 一样使用它。只有当调用者真正需要结果时（调用 `result()`，或访问 `CompiledKernel` 的任何属性），才阻塞等待编译完成。这与 PyTorch 的 CUDA 异步执行的思路一致：在可能的时候让计算与通信、编译重叠。

`FutureKernel`（`triton/python/triton/runtime/_async_compile.py:9-34`）：

```python
class FutureKernel:
    def __init__(self, finalize_compile, future):
        self.finalize_compile = finalize_compile
        self.kernel = None
        self.future = future

    def result(self, ignore_errors=False):
        if self.kernel is not None:
            return self.kernel
        kernel = self.future.result()  # blocks until compile done
        self.finalize_compile(kernel)  # register in memory cache
        self.kernel = kernel
        return kernel

    def __getattr__(self, name):
        return getattr(self.result(), name)
```

`FutureKernel` 是一个代理对象（proxy）。调用者通过 `__getattr__` 的委托把它当作普通的 `CompiledKernel` 操作，而在它背后，真正的 `CompiledKernel` 可能还在编译，这时 `result()` 会阻塞等待。`result()` 拿到 kernel 之后调用 `finalize_compile`，把 kernel 登记到内存缓存。

`AsyncCompileMode`（`_async_compile.py:37-67`）持有 `executor`，提供 `submit(key, compile_fn, finalize_fn)`，返回 `FutureKernel`。它用上下文管理器（context manager）的方式使用：

```python
with AsyncCompileMode(executor) as mode:
    kernel1 = jit_fn[grid](args1)  # 把编译提交给 executor，返回 FutureKernel
    kernel2 = jit_fn[grid](args2)  # 把编译提交给 executor，返回 FutureKernel
    # ... 做其他工作 ...
    result = kernel1.result()      # 阻塞到 kernel1 编译完成
```

退出 `with` 块时，`AsyncCompileMode` 在 `__exit__` 里用 `as_completed(self.raw_futures)` 等待所有已提交的编译任务完成。

## 用 Python 做宿主语言带来的缓存问题

Triton 用 Python 作为 DSL 的宿主语言，缓存因此遇到两个问题，同时也得到一个好处。

第一是动态性。Python 函数可以依赖全局变量、闭包变量和模块级状态。`DependenciesFinder`（`jit.py:39-265`）用 AST 访问者模式追踪所有外部引用，并把这些引用编码进 `cache_key`。

第二是可哈希性。Python 对象种类繁多，而且不一定可哈希。`JITFunction` 的 `serialize_specialization_data()`（`jit.py:374-389`）负责把 specialization 数据做 JSON 序列化，其中的 `JITFunction` 对象被替换成字符串 `f"{module}:{fn.__qualname__}"`。

好处来自同一个动态性：用户可以在运行时构造 kernel，例如根据配置文件生成 `tl.constexpr` 参数，JIT 编译让这种灵活性成为可能。

## 完整流程追踪：向量加法 kernel

下面用一个简单的向量加法 kernel，追踪从 `@triton.jit` 到 CUBIN 加载的完整流程：

```python
import triton
import triton.language as tl
import torch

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

x = torch.randn(1024, device='cuda')
y = torch.randn(1024, device='cuda')
output = torch.empty_like(x)
# 首次调用 —— 触发 JIT 编译
add_kernel[(32, 1, 1)](x, y, output, 1024, BLOCK_SIZE=32)
# 第二次调用 —— 命中缓存
add_kernel[(32, 1, 1)](x, y, output, 1024, BLOCK_SIZE=32)
```

首次调用的流程如下。第 6 到第 10 步里的行号都指 NVIDIA 后端的 `triton/third_party/nvidia/backend/compiler.py`（各 stage 方法位于 L245-574）。

```
1. @triton.jit 装饰器
   → 创建 JITFunction(add_kernel)，解析参数列表、类型注解、constexpr 标记
   → DependenciesFinder 遍历 AST，计算 cache_key (SHA-256)
   → create_binder() 预计算 CompiledKernel, compile, ASTSource 引用

2. add_kernel[(32, 1, 1)](x, y, output, 1024, BLOCK_SIZE=32)
   → JITFunction.__getitem__((32,1,1)) → lambda
   → lambda 调用 JITFunction.run(grid=(32,1,1), warmup=False, *args)

3. JITFunction.run()
   → binder(x, y, output, 1024, BLOCK_SIZE=32)
     → specialization = [('*fp32', ptr_x), ('*fp32', ptr_y), ('*fp32', ptr_out),
                          ('i32', 1024_dtype), ('constexpr', 32)]
     → options = CUDAOptions(num_warps=4, num_ctas=1, num_stages=3, ...)
   → compute_cache_key(key_cache, specialization, options) → key
   → kernel_cache.get(key) → None (首次，MISS)
   → _do_compile(key, signature, device, constexprs, options, attrs, warmup=False)

4. _do_compile()
   → 创建 ASTSource(self, signature={'x_ptr': '*fp32', ...}, constexprs={(4,): 32}, attrs={})
   → self.compile(ASTSource, target=GPUTarget('cuda', 80, 32), options={...})

5. compile()
   → get_cache_key(src, backend, options, env_vars) → key 字符串
   → get_cache_manager(hash(key)) → FileCacheManager
   → get_group(metadata_filename) → None (首次，磁盘 MISS)
   → 创建 MLIR context, 加载 dialects
   → src.make_ir() → ast_to_ttir() → TTIR module (MLIR)
   → 存入缓存: kernel_name.source
   → backend.add_stages()
   → for ext, compile_ir in stages:        # [ttir, ttgir, llir, ptx, cubin]
       module = compile_ir(module, metadata)
       存入缓存: kernel_name.{ext}
   → 存入 group metadata
   → 返回 CompiledKernel

6. make_ttir (CUDABackend, compiler.py:245-258)
   → inline → canonicalize → combine → reorder_broadcast → CSE → symbol DCE → loop unroll

7. make_ttgir (CUDABackend, compiler.py:261-338)
   → convert_to_ttgpuir (TTIR→TTGIR lowering, 分配 layout)
   → coalesce (内存合并) → remove_layout_conversions
   → accelerate_matmul → optimize_dot_operands
   → pipeline (软件流水线) → prefetch
   → fence insertion → lower MMA
   → canonicalize → CSE

8. make_llir (CUDABackend, compiler.py:366-463)
   → allocate_shared_memory (分配共享内存)
   → tritongpu_to_llvm (指令选择)
   → canonicalize → CSE → symbol DCE
   → nvvm_to_llvm
   → LLVM opt (O3)

9. make_ptx (CUDABackend, compiler.py:465-489)
   → llvm.translate_to_asm() → PTX 文本
   → 查找 .visible .entry → 提取 kernel name → 存入 metadata["name"]

10. make_cubin (CUDABackend, compiler.py:491-574)
    → 将 PTX 写入临时文件
    → subprocess: ptxas → CUBIN binary
    → 返回 bytes

11. 回到 JITFunction.run()
    → kernel_cache[key] = kernel
    → kernel.run(grid_0, grid_1, grid_2, stream, kernel.function, ...)
      → 触发 _init_handles(): CUDA driver 加载 CUBIN → module, function
      → CUDA driver launch kernel

12. 第二次调用
    → JITFunction.run()
    → kernel_cache.get(key) → CompiledKernel (HIT!)
    → 跳过整个 compile() 流程，直接 launch
```

## AOT 编译模式

Triton 也提供提前编译工具 `triton/python/triton/tools/compile.py`（AOT 编译流程在 L80-207），它把 Triton kernel 编译成独立的 C 源文件，其中嵌入 CUBIN 数据以及加载、卸载、启动的逻辑。工作流程的命令形式如下：

```
triton/tools/compile.py kernel.py -n kernel_name -s "*fp32:16,i32:16,1024,i32" -g "1,1,1"
```

工具依次做六件事：

1. 解析 kernel 签名，包括类型、`constexpr` 值和对齐提示（签名里的 `:16` 表示该参数能被 16 整除）。
2. 创建 `ASTSource`，方式与 JIT 相同。
3. 调用 `triton.compile()` 执行完整的编译流水线，得到 `CompiledKernel`。
4. 提取 CUBIN 二进制，转换成十六进制字符串。
5. 用模板文件（如 `third_party/<backend>/extra/<backend>/compile.c`）生成 C 源文件。
6. 输出 `.c` 文件和 `.h` 文件。

JIT 与 AOT 两种模式的差别如下：

| 维度 | JIT | AOT |
|---|---|---|
| 触发时机 | 首次调用 kernel | 显式运行 `compile.py` |
| 缓存 | 自动放在 `~/.triton/cache/` | 输出的 C 文件由用户管理 |
| 适用场景 | 研究、开发、灵活部署 | 生产环境（没有 Python 运行时） |
| 部署依赖 | Python 加 Triton | C 编译器加 CUDA Driver |
| 参数灵活性 | 每个参数组合独立编译，运行时选择 | 编译时固定签名 |

AOT 编译适用于要在没有 Python 的环境里部署 Triton kernel 的场景，例如嵌入式设备和生产推理服务。

## Autotuner 缓存

Autotuner 的缓存与主编译缓存分开管理。两者不是互不相干的两套系统，而是两个层面的缓存：Autotuner 缓存回答"哪个 config 最快"，主编译缓存回答"这个 config 对应的 CUBIN 是什么"。

Autotuner 的缓存键（`triton/python/triton/runtime/autotuner.py:188-195`，下文只写文件名 `autotuner.py`）由六部分拼成：

```python
cache_key = [
    triton_key(),
    make_backend(target).hash(),
    fn.cache_key,
    str(sorted(env_vars.items())),
    str(tuning_key),  # 基于输入参数（dtype、shape 等）
] + [str(c) for c in configs]  # 所有候选 config 的序列化
cache_key = hashlib.sha256("-".join(cache_key).encode("utf-8")).hexdigest()
```

缓存内容（`autotuner.py:208-214`）是一个 JSON 文件，包含 `key`（tuning key）和 `configs_timings`（每个 config 的性能数据列表），文件名格式是 `{fn_name}.autotune.json`。

缓存检查的流程（`autotuner.py:175-215`）：

```
check_disk_cache(tuning_key, configs, bench_fn)
  ├── 如果任何 config 有 pre_hook → 跳过缓存，直接 bench
  ├── 计算 cache_key
  ├── 查找缓存文件
  │   ├── HIT: 读取 JSON → 找到最快 config → 缓存到 self.cache[tuning_key]
  │   └── MISS: 调用 bench_fn() → 写入缓存
  └── 返回是否命中缓存
```

两层缓存协同工作。Autotuner 缓存避免重复的 benchmarking，因为测量每个 config 的性能可能耗时数秒到数十秒；编译缓存避免重复的 compilation，因为每个 config 的编译耗时约数秒。两者都命中时，kernel 启动的延迟降到毫秒级。Autotuner 的完整工作方式见 [17-Autotuning](17-Autotuning.md)。

## 调试开关与可观测性钩子

Triton 的编译系统不需要用户配置。`@triton.jit` 装饰之后，用户可以直接调用 kernel，不必显式调用编译函数；缓存自动管理在 `~/.triton/cache/` 下，不需要手动清理。需要观察编译过程时，有几个环境变量可用：

| 环境变量 | 作用 |
|---|---|
| `TRITON_KERNEL_DUMP=1` | 把编译产物 dump 到独立目录查看 |
| `TRITON_KERNEL_OVERRIDE=1` | 手动替换某个 IR 阶段的产物，用于开发和调试 |
| `TRITON_INTERPRET=1` | 切换到解释器模式，完全跳过编译 |

缓存里保存了所有中间 IR 产物（TTIR、TTGIR、LLVM、PTX、CUBIN），上面的 dump 和阶段覆盖都以此为基础。

编译系统还内建了一组可观测性钩子，定义在 `triton/python/triton/knobs.py`（`compilation_knobs` 在 L357-372，`autotuning_knobs` 在 L382-385）：

| 钩子 | 调用时机与接收的内容 |
|---|---|
| `knobs.compilation.listener` | 接收 `CompileTimes` 对象，记录每个阶段的耗时（`ir_initialization`、各 `lowering_stages`、`store_results`） |
| `knobs.autotuning.listener` | 接收 autotuning 结果（最佳 config、各 config 的 timings、cache hit 状态） |
| `knobs.runtime.jit_cache_hook`、`knobs.runtime.jit_post_compile_hook` | 分别在编译前后调用，接收 specialization data |
| `knobs.runtime.launch_enter_hook`、`knobs.runtime.launch_exit_hook` | 在 kernel 启动前后调用 |

PyTorch Inductor 等上层框架通过这些钩子介入 Triton 的编译过程，实现编译统计、profiling 和调试。Inductor 这边的用法见 [14-Kernel代码生成](../01-Inductor编译器/14-Kernel代码生成.md) 和 [16-代码生成代码走读与调试](../01-Inductor编译器/16-代码生成代码走读与调试.md)。

## 小结

- 编译调度分三层：`JITFunction.run()` 管理进程内的内存缓存，`compile()` 管理磁盘缓存和远程缓存，后端的 `add_stages()` 提供 pass 流水线。
- 缓存采用内容寻址：缓存键不依赖文件路径，由源码哈希、函数依赖、编译选项、硬件架构、环境变量等因素共同确定，任何因素变化都会得到不同的键。
- `JITCallable.cache_key` 递归地包含它依赖的所有 `JITCallable` 的 `cache_key`（由 `DependenciesFinder` 遍历 AST 和全局变量得到），所以依赖变化时会自动重新编译。
- `FileCacheManager.put()` 用临时目录加 `os.replace()` 实现原子写入，多个进程可以安全地并发写缓存。
- `AsyncCompileMode` 用 `ThreadPoolExecutor` 加 `FutureKernel` 代理对象，让多个 kernel 的编译与执行重叠，缩短冷启动延迟。
- 缓存保存所有中间 IR 产物（TTIR、TTGIR、LLIR、PTX、CUBIN），支持 dump 和按阶段覆盖（`TRITON_KERNEL_OVERRIDE`）。

## 延伸阅读

- *Engineering a Compiler*（Cooper & Torczon，第 3 版）第 1 章 "Overview of Compilation"：编译器的整体组织和 pass 管理。
- CCache 文档（https://ccache.dev/）：工业级的 C/C++ 编译缓存系统，可以对照它的缓存键设计。
- Redis 文档：Triton 的 `RedisRemoteCacheBackend` 使用的分布式缓存。
- Python `concurrent.futures` 文档：`AsyncCompileMode` 使用的并发原语。
- `triton/tools/compile.py` 源码：AOT 编译的完整实现。
