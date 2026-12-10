# 第 13 章 编译缓存与 AOT

推理服务每次启动都要在编译上花几十秒到几分钟。第 9 章讲过，每个片段（piece）要乘上若干尺寸点和区间（range）分别编译，一个多层模型的 Inductor 编译次数动辄上百次。线上系统经常滚动发布，故障之后要尽快恢复；如果每次启动、每扩容一台新机器都要重新付出这段时间，用启动时间换取运行时性能的做法在运维上就难以接受。于是问题是：这一次启动编译出来的产物，能不能原样留给下一次启动使用。

vLLM 的做法是把全部产物组织进一棵目录树，目录名由四个哈希拼接而成，这四个哈希分别对应环境变量、配置、模型源码和编译器四类要素。启动时先计算哈希、查找目录：命中就从盘上复原产物，未命中才编译，并把产物写回目录。目录里还有一个文件 `cache_key_factors.json`，记录四要素的原始取值，所以每一次命中或未命中都能查出原因。在这套缓存之上另有一条 AOT（ahead-of-time，提前编译）路线，它把整个编译函数序列化成一个文件，连装载之后重新组装这一步也省掉。

本章的内容横跨编译流水线写入和读取的两侧：

```text
torch.compile(model)
│
├─ dynamo 一次捕获 ─▶ 整图 FX
├─ 切分 ─▶ submod_0..N
├─ 全量预编译(片段 × range):AOT → pass → Inductor
├─ 造外壳
│
├─ 缓存与 AOT ◄== 本章(横跨管线的存/取两侧)
│    ├─ 写侧:四要素哈希定目录,产物与 handle 记录落盘
│    ├─ 读侧:handle 命中 → 免编译直接装载
│    └─ AOT:整体 pickle,连 trace 都免
│
└─ serve 期:查 range 执行(命中缓存时启动秒级)
```

缓存改变的是编译代价的计量单位。[第 1 章](01-为何推理服务需要torch-compile.md)给出的因果关系是：decode 受 CPU 和 kernel 启动的限制，所以必须消除 Python 开销；消除 Python 开销要靠编译，编译的代价是启动时间；所以全部编译提前到启动期，并配合缓存。前面各章做到了“启动期编完一切”，这是[第 3 章](03-编译栈全景架构.md)列出的四条不变量中的第 (b) 条。但是编译结果如果只留在进程内存里，进程退出就丢失了，每次启动都要把编译重新做一遍。缓存把这批结果从进程内存搬到盘上，“只编译一次”里的“一次”就从每次进程启动变成每台机器一次：从第二次启动开始，启动时间里编译这一项为零，只剩下装载。[第 12 章](12-CUDA-Graph与运行时分派.md)讲的 CUDA Graph 捕获和重放保证服务期不发生编译；本章的缓存保证启动期也只有第一次需要编译。这是命题 P1（compile once, run forever：只编译一次，之后一直运行编译产物）在缓存上的含义，七条命题的完整定义见[第 14 章](14-设计哲学总结.md)。

本章的内容位于六步流水线（见[第 8 章](08-VllmBackend总编排.md)）的两个位置：第 1 步计算缓存哈希并确定目录；第 4 步 `CompilerManager.compile` 先尝试 `load`，未命中才 `compile`。此外还有一条 AOT 路线，见下文。

## 缓存目录的组织

四要素哈希算出来之后，vLLM 把四个哈希放进列表 `factors`，对列表的字符串形式取 SHA-256 的前 10 位作为目录名，再逐级派生出 rank 目录和 prefix 目录：

```python
# vllm/compilation/backends.py:1063-1079 (v0.27.1,节选)
factors = [env_hash, config_hash, code_hash, compiler_hash]
# Use SHA-256 for cache key hashing to be consistent across
# compute_hash functions. Truncate for a short cache dir name.
hash_key = hashlib.sha256(str(factors).encode()).hexdigest()[:10]
cache_dir = os.path.join(envs.VLLM_CACHE_ROOT, "torch_compile_cache", hash_key)
...
rank = vllm_config.parallel_config.rank
dp_rank = vllm_config.parallel_config.data_parallel_index
local_cache_dir = os.path.join(cache_dir, f"rank_{rank}_{dp_rank}", self.prefix)
```

随后 `CompilerManager.initialize_cache`（`vllm/compilation/backends.py:163-214`）读入已有的记录，并把 Inductor 和 Triton 的缓存重定向到这棵树里。得到的目录树如下，产物和记录都落在里面：

```text
$VLLM_CACHE_ROOT/torch_compile_cache/<hash10>/    ← 默认 ~/.cache/vllm
├── cache_key_factors.json   四要素原始值(调试用,best-effort 写入)
└── rank_<rank>_<dp>/        本 rank 专属;多 prefix 共享下面两个目录
    ├── inductor_cache/      TORCHINDUCTOR_CACHE_DIR 重定向至此
    ├── triton_cache/        TRITON_CACHE_DIR 重定向至此
    └── <prefix>/            backbone / eagle_head 各占一份
        ├── vllm_compile_cache.py  (Range,graph_idx,compiler)→handle 记录
        ├── computation_graph.py   切分后整图 print_readable 转储
        └── transformed_code.py    dynamo 变换后 bytecode 的 depyf 转储(见下文)
```

根目录下的 `<hash10>` 就是上面算出的 `hash_key`。`VLLM_CACHE_ROOT` 的默认值 `~/.cache/vllm` 定义在 `vllm/envs.py:34`。`rank_<rank>_<dp>` 目录由 `parallel_config.rank` 和 `data_parallel_index` 拼出，每个 rank 各有一个；多个 prefix 共享它下面的两个缓存目录。目录里有记录和产物两类内容，下面分别说明。

`vllm_compile_cache.py` 是 `CompilerManager.cache` 在盘上的形式。它的键是 `(Range, graph_index, compiler_name)` 三元组，值是 `{"graph_handle": handle, "cache_key": cache_key}`。这里的 handle 是缓存句柄，由适配器在编译时产出、`CompilerManager` 写入这个文件：Inductor 路线下是 `(hash_str, file_path)`（`vllm/compilation/backends.py:370-373`），standalone 路线下是 `(key, path)`。之后 `load` 凭这个 handle 直接取到产物，不再进入编译。这个文件不用 JSON 序列化，而是由 `save_to_file`（`backends.py:215-222`）用 `pprint.pformat` 写成 Python 文件，读回时用 `ast.literal_eval`。不用 JSON 的原因写在 `backends.py:134-136`：键里有 int，JSON 不支持 int 作键。写成 Python 文件还有一个作用：直接打开这个文件查看，就是一种合法的调试手段。

Inductor 和 Triton 各有自己的缓存目录。`InductorAdaptor.initialize_cache`（`vllm/compilation/compiler_interface.py:463-480`）把环境变量 `TORCHINDUCTOR_CACHE_DIR` 和 `TRITON_CACHE_DIR` 重定向到 rank 目录下的 `inductor_cache/` 和 `triton_cache/`。源码注释写明了意图：这样用户只需拷贝 `cache_dir` 这一个目录，就能把缓存原样搬到另一台机器复用。对 `InductorAdaptor` 来说，这次重定向就是它全部的缓存初始化工作。两个缓存目录挂在 rank 目录下而不是 prefix 目录下：`initialize_cache` 用 `cache_dir` 去掉 prefix 得到 `base_cache_dir`。它的 docstring 写明了这个组织约定：backbone 和 eagle_head 各有一份自己的记录，分别在各自的 prefix 目录里；底层的编译产物共享一份 base 目录。`InductorStandaloneAdaptor` 的产物则直接以 `cache_dir/key` 文件落在 prefix 目录里。

prefix 目录里另外两个文件是调试用的转储。`computation_graph.py` 是切分后整张图的 `print_readable` 转储（`vllm/compilation/backends.py:1259-1272`）。`transformed_code.py` 是 Dynamo 变换后字节码的 depyf 反编译结果，它与 docstring 的描述不一致：`initialize_cache` 的 docstring 仍把它列在缓存目录里，但在 0.27.1 中它实际写在 `debug_dump_path` 调试目录下（`vllm/compilation/wrapper.py:232`），必须显式配置才会生成。

## 四要素哈希的构成

四要素哈希（cache hash）在 `VllmBackend.__call__` 的开头计算（`vllm/compilation/backends.py:1031-1057`），这是第 8 章六步流水线的第 1 步。它的输入有四项：vLLM 的环境变量注册表（`vllm/envs.py`）、`vllm_config`、`traced_files` 清单和编译器自身的状态。输出是 `factors` 列表，以及尽力写入盘上的 `cache_key_factors.json`（`backends.py:1121-1134`）。四个哈希的计算方法各不相同，下面逐个说明。

### env_hash：几乎哈希全部环境变量，只排除少数

`compile_factors`（`vllm/envs.py:2131-2261`）的做法是先收集全部，再排除少数：遍历所有注册的 vLLM 环境变量，跳过 `ignored_factors` 集合（共 71 项）里的条目，其余的变量都经过 `normalize_value` 处理后放进字典。最后再把 9 个 Ray 的 `RAY_EXPERIMENTAL_NOSET_*` 设备可见性开关显式加进哈希。这 9 个变量决定 Ray 是否替各个 worker 重写设备可见性；它们的取值在各个 rank 上相同，加进哈希不会破坏跨 rank 的一致性。

被排除的这 71 项属于“确定不影响编译产物”的几类：

| 类别 | 例子 | 排除的原因 |
|---|---|---|
| 路径与位置 | `VLLM_CACHE_ROOT`、`VLLM_CONFIG_ROOT`、`LD_LIBRARY_PATH` | 源码注释写明：缓存目录搬家不应让缓存全部作废 |
| 日志 | `VLLM_LOGGING_LEVEL` 等 | 不影响编译产物 |
| 媒体与超时 | — | 不影响编译产物 |
| S3 密钥 | — | 不影响编译产物 |
| 每个 rank 各不相同的变量 | `CUDA_VISIBLE_DEVICES`、`LOCAL_RANK` | 进入哈希会破坏跨 rank 的一致性 |

各 rank 之间目录名是否一致，就是由这一条保证的：`CUDA_VISIBLE_DEVICES`、`LOCAL_RANK` 这类每个 rank 必然不同的变量被排除在哈希之外，所以各 rank 算出同一个目录名。

这个策略的取舍是：`ignored_factors` 之外的任何一个环境变量变了值，缓存就换目录。多算了一个不影响编译的变量，代价只是多编译一次；少排除一个会影响编译的变量，后果是在不该复用的时候复用了旧产物，而且没有任何报错。vLLM 选择了前一种代价。这是命题 P2 的一个变体，P2 的内容是用启动期可以证明的不变量换掉运行时检查，并且在被破坏时直接报错（见第 14 章）；这里是用一次能察觉到的缓存失效，避免一次察觉不到的错误。

### config_hash：整套配置折叠成一个哈希

`config_hash` 来自 `vllm_config.compute_hash()`（`backends.py:1034`），它把模型、并行、调度、KV cache 等整套配置折叠成一个哈希。换 `max_num_batched_tokens`、换 TP 度，目录名都会变。

### code_hash：被 trace 的源文件的完整内容

`code_hash` 逐个读取 `traced_files` 里每个源文件的完整内容，只跳过 `<string>` 这类由 `exec` 生成的动态代码，把路径与内容拼接后取 sha256。`traced_files` 是第 5 章 Dynamo 在 inline 时记录下的源文件清单（`vllm/compilation/decorators.py:604-615`）。哈希算完立刻调用 `traced_files.clear()`，这份清单只用一次。

### compiler_hash：系统、torch 版本和 Inductor 配置

`compiler_hash` 来自 `get_inductor_factors`（`vllm/compilation/compiler_interface.py:170-190`），由三部分组成：`CacheBase.get_system()` 给出系统与硬件因素；`torch_key()` 给出 torch 版本；另有 Inductor 与 functorch 两份 `save_config_portable()`。torch 升级、换 GPU 型号、修改 Inductor 配置，任何一项都会让目录名改变。

### 两个常见问题

“我只改了一行模型代码，缓存怎么就失效了？”因为 `code_hash` 哈希的是文件内容，而不是路径清单。在 modeling 文件里加一行注释，Dynamo 下次 trace 仍然会 inline 到这个文件；文件内容一变，`code_hash` 就变，`factors` 随之变化，目录名也跟着变（`backends.py:1063-1066`）。旧目录不会被删除，新目录在它旁边另外建立。

“我什么都没改，缓存怎么也失效了？”四要素里除 code 之外的三个都可能在用户没有留意的地方变化：部署脚本新设置了一个不在 `ignored_factors` 里的环境变量；torch 或驱动升级改变了 `compiler_hash` 里的 system 因素；配置文件里某个字段的默认值随版本变化。验证的办法是比较新旧两个目录的 `cache_key_factors.json`。`backends.py:1121-1134` 写入的是环境变量的原始值和另外三个哈希，比较之后可以直接看出是哪个因素变了。

### 一个例外：ngram GPU 投机解码

ngram GPU 投机解码被强制关闭缓存（`backends.py:1084-1089`）。源码里的 TODO 注释写明原因：“ngram gpu kernel 会造成缓存错误”。在这个正确性问题修好之前，这条路径每次启动都重新编译。

## 内容寻址的缓存键

整个缓存体系里没有版本号。把三处机制放在一起看：pass 的 uuid 是它的源码的 sha256（[第 10 章](10-Pass流水线与算子融合.md)，`vllm/compilation/passes/inductor_pass.py:72-79`）；片段产物的存储键是其 bytes 的 sha256（[第 11 章](11-代码生成与可序列化产物.md)，`StandaloneCompiledArtifacts.insert`，`vllm/compilation/caching.py:59-83`）；缓存目录名是四要素拼串的 sha256 前 10 位（`backends.py:1066`）。三层键全部由内容构成，而不是由“版本号、时间戳加 changelog”构成。

版本号方案有两类事故：忘记递增版本号，新旧产物被混用；递增了版本号但内容没有变，产生不必要的重编译。按内容计算键之后，这两类事故都不会发生：内容变了键一定变，内容不变键一定不变，缓存失效是否正确不再依赖人维护版本号。

缓存是否命中也总是可以解释。目录里的 `cache_key_factors.json` 保存着四要素的原始值，失配时比较新旧两份文件，就能知道是哪个因素变了。这是命题 P5（显式优于隐式：影响行为的决定要写成代码或文件里可以读到的事实，见第 14 章）在缓存上的体现。

## 载入路径：凭 handle 复原，不进入 Inductor

`CompilerManager.load`（`vllm/compilation/backends.py:223-261`）做的事是凭 handle 跳过编译复原产物。它的输入是从 `vllm_compile_cache.py` 查到的 handle 二元组，输出是可以直接调用的 runnable，填进 `PiecewiseBackend`（见[第 9 章](09-逐range编译与Inductor对接.md)）。有了这条路径，命中缓存的启动（下文称热启动）里每一次编译请求都变成一次读取。整个过程不进入编译。

`load` 先查记录。三元组键不在记录里，返回 None。记录条目解析失败（旧版本的格式）时，静默忽略并返回 None：过期的缓存本来就应该重新生成，这不是错误。

命中之后按适配器分成两路，两路的差别正是第 9 章两条编译路线的差别。

`InductorAdaptor.load`（`compiler_interface.py:660-727`）从 Inductor 自己的缓存里取。它先把 `FxGraphCache._get_shape_env` patch 成永真的 `AlwaysHitShapeEnv`。这是第 9 章那组补丁里的第 1 条，装载时同样必须做：不通过 shape_env 的检查，命中的缓存会被误判为失效。然后它直接从 Inductor 的缓存目录（已经重定向进上面的目录树）查找并复原产物。查找失败时，断言的报错信息直接建议删除缓存目录后重试。

`InductorStandaloneAdaptor.load`（`compiler_interface.py:416-446`）更简单：按路径直接读取文件（`CompiledArtifact.load` 加 tuple 解包）。走 `standalone_compile` 的路线不需要缓存查找的补丁。

再往上一层是 `VllmSerializableFunction` 的复原。`VllmSerializableFunction` 是第 11 章产物的最终封装，内含 FX 图、execution_code 与常量表，可以整体 pickle（`vllm/compilation/caching.py:166`）。它的复原由 `deserialize_compile_artifacts`（`caching.py:299-373`）完成，有两条路径。

常规路径（`caching.py:360-369`）在反序列化出 FX 图之后不立即重跑流水线。`optimized_call` 是一个惰性闭包，首次调用时才新建 `VllmBackend`，把六步流水线重走一遍。这一次 Dynamo 不再 trace，因为图已经在盘上；每个 piece 走到 `CompilerManager.compile` 时都命中盘上的 handle，所以几秒内就绪。`finalize_loading`（`caching.py:375-401`）提供了立即装载各 piece 的入口，供热启动使用，AOT 路线用的就是它。

mega 路径（`caching.py:319-342`）连六步流水线都不跑。`StandaloneCompiledArtifacts`（`caching.py:37-151`）用 sha256 做两级去重，它的 `load_all`（`caching.py:119-140`）用 `ThreadPoolExecutor` 并行反序列化全部产物 bytes，按第 11 章的镜像流程重建，不做任何编译。

把写侧和读侧放在一起，启动时的流程如下：

```mermaid
flowchart TB
    START([模型首次调用，编译配置就绪])
    AOT{开启了<br/>VLLM_USE_AOT_COMPILE?}
    AH[计算 env、config 与模型函数的哈希<br/>不含源码要素]
    AD[(torch_aot_compile 哈希目录下<br/>rank 目录的 model 文件)]
    AV{产物存在且<br/>源码校验通过?}
    FH[计算四要素哈希<br/>env、config、code、compiler]
    FD[(torch_compile_cache 哈希目录下<br/>rank 目录与 prefix 目录)]
    HIT{记录里有该区间<br/>该 piece 的 handle?}
    LOAD[CompilerManager.load<br/>凭 handle 复原 runnable]
    COMP[六步流水线完整编译<br/>Dynamo trace 加逐 piece 编译]
    SAVE[handle 记录与产物落盘<br/>cache_key_factors.json 同步写入]
    READY([进入 warmup 与 cudagraph capture])

    START ==> AOT
    AOT -- 是 --> AH ==> AD ==> AV
    AV -- 命中 --> READY
    AV -- 未命中或校验失败 --> FH
    AOT -- 否 --> FH
    FH ==> FD ==> HIT
    HIT -- 命中 --> LOAD ==> READY
    HIT -- 未命中 --> COMP ==> SAVE ==> READY
```

## AOT 路线：把整个编译函数 pickle 到盘上

启动时的编译代价分三级：

| 级别 | 启动时做的事 | 启动代价 |
|---|---|---|
| 无缓存 | Dynamo trace、六步流水线、每个 piece 在每个区间各一次 Inductor 编译，全部要做 | 完整 |
| 常规缓存（默认） | Dynamo trace 与六步流水线照常执行，但第 4 步的每次编译被 `load` 替代，Inductor 不再参与 | 秒级 |
| AOT（`VLLM_USE_AOT_COMPILE`，默认关） | 连 Dynamo trace 也省掉，由 `torch.compiler.load_compiled_function` 直接装载编译函数 | 直接装载 |

无缓存时，Dynamo trace、六步流水线和每个 piece 在每个区间各一次 Inductor 编译都要做，代价是完整的。常规缓存是默认方式：Dynamo trace 与六步流水线照常执行，但第 4 步的每次编译被 `load` 替代，Inductor 不再参与，耗时降到秒级。AOT 由环境变量 `VLLM_USE_AOT_COMPILE` 开启，默认关闭：它连 Dynamo trace 也省掉，由 `torch.compiler.load_compiled_function`（`vllm/compilation/decorators.py:299`）直接装载编译函数。每一级去掉的都是上一级剩余耗时里最大的那一项。

保存发生在编译完成的模型类实例上，也就是 `decorators.py` 里 `__call__` 的末尾。`save_aot_compiled_function`（`decorators.py:688-717`）调用产物自带的 `save_compiled_function` 方法，把 `VllmSerializableFunction` 连同产物整体 pickle 成一个文件，路径是 `torch_aot_compile/<hash>/rank_<rank>_<dp>/model`。下次启动直接装载这个文件。

AOT 的目录键与四要素不同。`aot_compile_hash_factors`（`caching.py:565-581`）只含 env_hash 和 config_hash（mega 模式下追加 Inductor 因素），再拼上 `_model_hash_key`（`decorators.py:255-262`），即 sha256(vllm 版本 + forward 的 qualname + 首行号)。这里刻意不含 code hash。源码注释（`decorators.py:529-535`）给出了原因：计算目录键时 Dynamo 还没有运行，不知道会 trace 到哪些源文件。因此源码变化的检测被推迟到装载时的第一步。

装载链由 `_try_load_aot_compiled_fn`（`decorators.py:284-328`）完成，共四步：

| 步骤 | 目的 | 动作 |
|---|---|---|
| 1. 校验源码，`_verify_source_unchanged`（`decorators.py:265-281`） | 发现“目录键算完之后源码又变了” | 对序列化产物里保存的 inline 源码重新哈希，与磁盘上的现状比较；不一致时抛出 RuntimeError，退回完整编译 |
| 2. 关闭 guard 检查 | guards 本来就应该全部丢弃（见[第 5 章](05-Dynamo前端与一次捕获.md)），装载时再检查一遍是自相矛盾的 | 用 `disable_guard_check` 关掉装载函数的 guard 检查 |
| 3. 立即复原 | 此时 `traced_files` 已被第一步填好，缓存目录可以算出，不必等到首次调用 | `finalize_loading` 立即装载各个 piece |
| 4. 损坏容错 | 缓存文件损坏不应中断启动 | 捕获 EOFError，报告“缓存文件损坏”后给出警告并重新编译；`VLLM_FORCE_AOT_LOAD` 把失败升级为异常，供 CI 验证 AOT 确实命中 |

保存时写文件的做法值得单独说明，它是原子写：

```python
# vllm/compilation/decorators.py:701-706 (v0.27.1,节选)
os.makedirs(self._aot_cache_dir, exist_ok=True)
# File saving should be atomic, so we will save to a temporary location
# first. Should be upstreamed to PyTorch 2.12 as well.
tmp_file = f"{self._aot_compilation_path}.{os.getpid()}.tmp"
self.aot_compiled_fn.save_compiled_function(tmp_file)
os.replace(tmp_file, self._aot_compilation_path)
```

先写入带 pid 后缀的临时文件，再用 `os.replace` 原子地改名。这样多个进程并发写同一目录时不会留下只写了一半的文件；进程中途被杀，盘上最多多出一个无害的 `.tmp` 文件。读文件的一方只会看到完整的文件，或者看不到文件，不会读到一半。源码注释还写明，这个做法应当合并到 PyTorch 2.12。也就是说，本应由上游提供的功能暂时由 vLLM 自己实现，并且记下了归还上游的条件。第 14 章把这类对上游的修改归在命题 P4（最小侵入上游）之下。

`VLLM_USE_MEGA_AOT_ARTIFACT`（默认关）是 AOT 内部的一个取舍。常规的 AOT 产物只序列化 FX 图与源码，体积小，但装载时要重跑六步流水线，只是各个 piece 都命中缓存。开启 mega 之后，`StandaloneCompiledArtifacts` 的全部产物 bytes 随包保存（`caching.py:288-296`），用体积换掉全部编译。mega 要求 torch≥2.10，并且开启 standalone 编译（见第 11 章）。

AOT 目录下同样强制设置 `TORCHINDUCTOR_CACHE_DIR`（`decorators.py:552-558`）。这里不用 `setdefault`，注释给出的原因是 torch 可能在 import 期已经把它设成了 `/tmp` 下的默认值。

缓存里的一个产物从生成到失效，经历下面几个状态：

```mermaid
stateDiagram-v2
    direction LR
    [*] --> 生成 : 启动期该 piece 在该区间没有 handle
    生成 --> 落盘 : 产物与 handle 记录写入缓存树
    落盘 --> 休眠 : 进程退出，产物留在盘上
    休眠 --> 复用 : 下次启动四要素相同，handle 命中
    复用 --> 休眠 : load 复原 runnable 后照常退出
    休眠 --> 失效 : 源码、配置、env、pass 中任何一项变更
    失效 --> [*] : 新哈希另立新目录，旧目录保留下来可以比较
```

## 缓存开关与缓存损坏时的处理

缓存是否开启由 `is_compile_cache_enabled`（`compiler_interface.py:193-207`）决定，它是三个否定条件的与。下面三项中任何一项成立，缓存就关闭：

- `VLLM_DISABLE_COMPILE_CACHE` 被设置。这是排查缓存问题时使用的总开关。
- `torch._inductor.config.force_disable_caches` 为真。这是上游提供的全局关闭缓存的选项。
- 用户在编译配置里设置了 `force_disable_caches`。

AOT 和缓存开关的默认值定义在 `vllm/envs.py:114-117` 和 `vllm/envs.py:151`。缓存关闭之后一切照常编译，只是不写盘也不装载。

vLLM 没有远程缓存。`fx_graph_remote_cache=False` 在 `InductorAdaptor` 里是硬编码（`compiler_interface.py:500`），也就是说 vLLM 不通过 S3 或共享存储层分发缓存。多机部署时每台机器各自冷启动，拷贝自包含的目录树是唯一的分发手段：先在一台机器上预热，再拷贝目录分发。官方文档中跨机复用的说法指的就是这种做法（见参考资料 1）。

缓存损坏时的处理有三处，它们的建议各不相同：

| 场景 | 源码给出的处置 | 位置 |
|---|---|---|
| `InductorAdaptor` 取不到缓存哈希 | 抛出 RuntimeError，建议删除 `~/.cache/vllm/torch_compile_cache` 后重试 | `compiler_interface.py:645-654` |
| standalone 路线的产物不可序列化 | 报错，建议设置 `VLLM_DISABLE_COMPILE_CACHE=1` 绕过 | `compiler_interface.py:399-413` |
| AOT 装载失败 | 默认给出警告后退回重新编译 | `decorators.py:284-328` |

三处的共同点是：缓存损坏不算故障，重新编译一次就是修复。因为缓存键由内容构成，重新编译出来的产物与丢失的产物哈希相同。

## 冷启动与热启动的日志对照

同一个模型、同一台机器，冷启动（没有缓存）和热启动（命中缓存）两次启动的日志和计数器如下表。表中的日志文字都来自源码；后四行的读数来自 `compilation_counter`，它是 `vllm/compilation/counter.py:13-41` 定义的 16 个字段的单例。

| 观察项 | 冷启动（无缓存） | 热启动（命中缓存） |
|---|---|---|
| `Dynamo bytecode transform time: X s`（`backends.py:1155-1158`） | 出现，秒级 | 出现（常规缓存仍要 trace） |
| `Compiling a graph for compile range ... takes X s`（`backends.py:391-397`） | 每个区间一条 | 无 |
| `Cache the graph of compile range ... for later use`（`backends.py:378-381`） | 出现 | 无 |
| `Directly load the compiled graph(s) ... took X s`（`backends.py:292-297`） | 无 | 每个区间一条，通常小于 1 秒 |
| `num_backend_compilations`（进入 manager 的次数，`backends.py:280`） | 大于 0 | 仍大于 0，因为装载也经过 compile 入口 |
| `num_inductor_compiles`（真正的编译，`compiler_interface.py:289`、`:491`） | 大于 0 | 等于 0 |
| `num_cache_entries_updated`（`backends.py:374`） | 大于 0 | 等于 0 |
| `num_compiled_artifacts_loaded`（standalone 装载，`compiler_interface.py:431`） | 等于 0 | 大于 0 |

热启动时 `num_backend_compilations` 仍然大于 0 而 `num_inductor_compiles` 等于 0，这两个读数合在一起说明：编译请求都发出了，但每一个都由 `load` 完成，没有进入 Inductor。

有两种失效可以用实验复现：

1. **code_hash 实验。** 启动一次，确认缓存目录已经生成；在模型源码文件里加一行注释，再启动一次。`ls ~/.cache/vllm/torch_compile_cache/` 里出现一个新的 10 位哈希目录；比较新旧两个目录的 `cache_key_factors.json`，只有 `code_hash` 一项不同。
2. **env_hash 实验。** 设置一个参与哈希的环境变量再启动，例如 `VLLM_PP_LAYER_PARTITION="1,1"`（注册于 `envs.py:854`，不在 `ignored_factors` 里）。新的目录出现，`cache_key_factors.json` 的 env 原始值里能找到这个变量。反过来，设置 `VLLM_LOGGING_LEVEL=DEBUG`（它在 `ignored_factors` 里，见 `envs.py:2169`），目录不变。两个方向各做一次，就用实验确认了 `ignored_factors` 的边界。

## 小结

缓存目录名由环境变量、配置、源码、编译器四要素的哈希决定，其中任何一项变化，缓存自动失效；三层缓存键全部由内容构成，体系里没有版本号。handle 记录使 piece 级的复原不经过 Inductor，热启动只需秒级。缓存目录树是自包含的：Inductor 和 Triton 的缓存都被重定向进来，拷贝一个目录就把缓存迁移到另一台机器。AOT 在此之上连 Dynamo trace 也省掉，并用源码校验和原子写保证正确性。vLLM 没有远程缓存，多机部署时各台机器各自冷启动；缓存损坏时的处理是重新编译。本章的机制对应命题 P1（只编译一次）和 P5（缓存是否命中可以解释）。

## 参考资料

1. [vLLM design doc — torch.compile](https://docs.vllm.ai/en/latest/design/torch_compile/) — 仅作背景叙述（Compilation Cache 一节：全部编译在服务启动前完成、整个目录拷贝复用、`VLLM_DISABLE_COMPILE_CACHE`；其中跨机复用的说法与 `initialize_cache` 的注释一致）
2. [vLLM blog — Introduction to torch.compile and How It Works with vLLM (2025-08-20)](https://vllm.ai/blog/2025-08-20-torch-compile) — 仅作背景叙述
3. [vLLM design doc — Debug vLLM Compile](https://docs.vllm.ai/en/latest/design/debug_vllm_compile/) — 仅作背景叙述（Debugging vLLM-compile cache 一节：`VLLM_DISABLE_COMPILE_CACHE` 与删除 `~/.cache/vllm` 的官方处置，见[第 15 章](15-动手实践与调试.md)）
4. [vLLM design doc — Optimization Levels](https://docs.vllm.ai/en/latest/design/optimization_levels/) — 仅作背景叙述（CUDA Graph 捕获与热启动的时序，见第 12 章）
5. [vLLM design doc — CUDA Graphs](https://docs.vllm.ai/en/stable/design/cuda_graphs/) — 仅作背景叙述
6. [RFC issue #6378 — A Graph Optimization System in vLLM using torch.compile](https://github.com/vllm-project/vllm/issues/6378) — 仅作背景叙述
7. [PyTorch blog — PyTorch + vLLM](https://pytorch.org/blog/pytorch-vllm-%E2%99%A5%EF%B8%8F/) — 仅作背景叙述（上游关于 AOT 保存和装载编译函数的协作背景）
8. [vLLM v0.8.1 设计文档 — torch_compile（历史版）](https://docs.vllm.ai/en/v0.8.1/design/v1/torch_compile.html) — 仅作背景叙述，用于对比演进过程：早期只编译单一的符号 shape，handle 装载已经存在，四要素哈希、区间记录和 AOT 是后来加入的

## 源码锚点索引

| 锚点 | 内容 |
|---|---|
| `vllm/compilation/backends.py:1031-1057` | 四要素：env、config、compiler、code 哈希与 `traced_files.clear` |
| `vllm/compilation/backends.py:1058-1079` | `hash_key[:10]`、`cache_dir` 与 `local_cache_dir` 的派生 |
| `vllm/compilation/backends.py:1081-1101` | 关闭缓存的三个来源与 ngram 例外；`initialize_cache` 调用 |
| `vllm/compilation/backends.py:1121-1134` | `cache_key_factors.json` 尽力写入 |
| `vllm/compilation/backends.py:163-214`（`CompilerManager.initialize_cache`） | 目录组织的 docstring；`ast.literal_eval` 装载；`parse_key` |
| `vllm/compilation/backends.py:215-222`（`save_to_file`） | 用 pprint 把 handle 记录写盘（不用 JSON 的原因在 `:134-136`） |
| `vllm/compilation/backends.py:223-261`（`load`） | 键缺失或过期时返回 None；`compiler.load`；`loaded_artifacts` |
| `vllm/compilation/backends.py:280-297` | `num_backend_compilations`；热装载日志 `took %.3f s` |
| `vllm/compilation/backends.py:369-397` | 缓存条目写入、`num_cache_entries_updated`、冷编译日志 |
| `vllm/compilation/backends.py:1259-1272` | `computation_graph.py` 转储（整图 `print_readable`） |
| `vllm/envs.py:2131-2261`（`compile_factors`） | 全量哈希、71 项 `ignored_factors`、Ray 变量 |
| `vllm/envs.py:34,114-117,151` | `VLLM_CACHE_ROOT` 默认值与 AOT、缓存开关的默认值 |
| `vllm/compilation/compiler_interface.py:170-190`（`get_inductor_factors`） | system、`torch_key`、两份 `save_config_portable` |
| `vllm/compilation/compiler_interface.py:193-207`（`is_compile_cache_enabled`） | 缓存的三个开关 |
| `vllm/compilation/compiler_interface.py:399-413` | standalone 产物落盘与不可序列化的报错 |
| `vllm/compilation/compiler_interface.py:416-446`（`InductorStandaloneAdaptor.load`） | `CompiledArtifact.load` 与 tuple 解包 |
| `vllm/compilation/compiler_interface.py:463-480`（`InductorAdaptor.initialize_cache`） | `base_cache_dir`；两个缓存目录的重定向；拷贝目录迁移的注释 |
| `vllm/compilation/compiler_interface.py:660-727`（`InductorAdaptor.load`） | `AlwaysHitShapeEnv` 与 `FxGraphCache._lookup_graph` |
| `vllm/compilation/compiler_interface.py:645-654` | 哈希缺失时的报错：删除 `~/.cache/vllm/torch_compile_cache` |
| `vllm/compilation/caching.py:37-151`（`StandaloneCompiledArtifacts`） | sha256 两级去重；`load_all` 线程池 `:119-140` |
| `vllm/compilation/caching.py:288-296` | mega 模式随包保存 standalone 产物 |
| `vllm/compilation/caching.py:299-373`（`deserialize_compile_artifacts`） | 常规路径惰性重跑 `:360-369`；mega 零编译 `:319-342` |
| `vllm/compilation/caching.py:375-401`（`finalize_loading`） | 热启动的立即装载 |
| `vllm/compilation/caching.py:565-581`（`aot_compile_hash_factors`） | AOT 目录键：不含 code hash |
| `vllm/compilation/decorators.py:255-262`（`_model_hash_key`） | sha256(vllm 版本、qualname、首行号) |
| `vllm/compilation/decorators.py:265-281`（`_verify_source_unchanged`） | 装载时重新哈希 inline 源码并比较 |
| `vllm/compilation/decorators.py:284-328`（`_try_load_aot_compiled_fn`） | load、verify、`disable_guard_check`、finalize、容错 |
| `vllm/compilation/decorators.py:525-574` | AOT 目录派生；不含 code hash 的原因注释 `:529-535`；强制设置 `TORCHINDUCTOR_CACHE_DIR` `:552-558` |
| `vllm/compilation/decorators.py:688-717`（`save_aot_compiled_function`） | 临时文件加 `os.replace` 的原子写 `:701-706` |
| `vllm/compilation/counter.py:13-41` | 冷热启动对照所用的全部计数器 |
| `vllm/compilation/wrapper.py:232` | `transformed_code.py` 转储（落在 `debug_dump_path` 调试目录） |
