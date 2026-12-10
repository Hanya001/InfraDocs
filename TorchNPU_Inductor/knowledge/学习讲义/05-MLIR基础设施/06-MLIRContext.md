# 06 MLIRContext：对象的所有权与唯一化

MLIR 里的每一个 Operation、Type、Attribute 都存活在一个 `MLIRContext` 对象里。对 Type 和 Attribute 的创建请求（例如 `builder.getI32Type()`）最终都落到 context 上，返回的是一个指向 context 内部存储的指针；方言（dialect）也是在运行时被加载进 context 的。这一章回答两个问题：`MLIRContext` 用哪些数据结构持有数量庞大的 IR 对象；为什么 Type 和 Attribute 要被唯一化，而 Operation 不需要。

本章的源码引用基于 LLVM 19.1.7，文件路径相对 `third_party/llvm-project/` 目录。

## 编译器为什么需要一个统一的所有权者

一个稍大的程序，它的 AST 或 IR 有几十万到上百万个节点，每个节点上的类型（`i32`、`tensor<...>`）和属性（常量、名字）数量更多。如果这些对象由创建者各自管理，谁创建谁释放，会带来三个工程问题。

1. 生命周期难以管理。一个 `i32` 类型可能被几千个 op 引用，它归谁所有、什么时候释放，很难判定，处理不当就是悬挂指针或内存泄漏。
2. 重复创建浪费内存。如果每用一次 `i32` 就 new 一个新的类型对象，同样的信息会重复存储几千份。
3. 等价判断效率低。两个类型如果是不同的对象，判断相等就要逐字段比较；如果能保证它们是同一个对象，比较指针即可。

编译器解决这个问题的传统做法是引入一个统一的所有权者，由符号表和类型表承担。Dragon Book 第 2.7 节描述的符号表，就是把"名字到声明"的映射集中管理起来。MLIR 在这个基础上加了两条性质。

- 统一所有权：Type、Attribute 和已加载的方言，生命周期都绑定到 `MLIRContext`，context 析构时整体回收。
- 唯一化（intern）：结构相同的 Type 与 Attribute 在内存里只保存一份，等价判断简化为指针比较。

下面看 MLIR 怎样实现这两条性质。

## pImpl：MLIRContext 类本身只有一个指针

`MLIRContext` 类本身几乎不持有任何数据。它使用 C++ 的 pImpl（pointer to implementation，指向实现的指针）手法，整个类只有一个私有成员，指向一个对外不可见的实现对象：

```cpp
// mlir/include/mlir/IR/MLIRContext.h 第 297 行
class MLIRContext {
private:
  const std::unique_ptr<MLIRContextImpl> impl;   // 唯一成员
};
```

真正的持有结构都在 `MLIRContextImpl` 里，它的定义在 `mlir/lib/IR/MLIRContext.cpp` 中，从第 123 行开始，头文件的使用者看不到它，外部只通过 `getImpl()` 访问这个实现对象。

pImpl 不是编译器专属的技术，它是 C++ 工程里常见的封装手法，Herb Sutter 在 *Exceptional C++* 中有系统论述。做法是把实现细节移到 .cpp 文件，对外只暴露一个不透明指针，好处有三点：头文件干净；ABI 稳定，修改内部容器不影响二进制兼容；形成编译防火墙，修改实现不会触发使用方重编译。Dragon Book 不讨论 pImpl，因为它属于语言工程问题而不是编译原理，但 LLVM、GCC、MLIR 这些大型编译器都用它管理复杂的内部状态。读 MLIR 源码时要记住，`MLIRContext` 只是对外的接口，实现都在 `MLIRContextImpl` 里。

## MLIRContextImpl 用哪些容器持有哪些对象

下表是 `MLIRContextImpl` 实际使用的容器，源码位置均在 `mlir/lib/IR/MLIRContext.cpp` 中。

| 持有什么 | 容器或形式 | key 到 value | 行号 |
|---|---|---|---|
| 已加载的方言实例 | `DenseMap<StringRef, std::unique_ptr<Dialect>> loadedDialects` | namespace 名到 owned Dialect | 第 196 行 |
| 可加载方言的构造器 | `DialectRegistry dialectsRegistry`（值对象，内部是 `std::map<string, pair<TypeID, allocator>>`） | namespace 到构造方法 | 第 197 行 |
| type 唯一化池 | `StorageUniquer typeUniquer`（按值内嵌） | TypeID 到一池 Storage | 第 214 行 |
| attribute 唯一化池 | `StorageUniquer attributeUniquer` | TypeID 到一池 Storage | 第 246 行 |
| affine 唯一化池 | `StorageUniquer affineUniquer` | TypeID 到一池 Storage | 第 207 行 |
| 出现过的 op 名 | `llvm::StringMap<std::unique_ptr<OperationName::Impl>> operations` | op 全名到描述符 | 第 183 行 |
| 已注册 op（多索引） | `DenseMap<TypeID,RON>` + `StringMap<RON>` + `SmallVector<RON>`（排序快照） | TypeID 或名字到 `RegisteredOperationName` | 第 186–191 行 |
| 已注册 type 和 attr 的元信息 | `DenseMap<TypeID, AbstractType*>` + `DenseMap<StringRef, AbstractType*>`（attr 同构） | TypeID 或名字到元信息 | 第 213、221 行 |
| 上述小对象的内存 | `llvm::BumpPtrAllocator abstractDialectSymbolAllocator` | | 第 180 行 |
| 热点 type 和 attr 的缓存 | 值成员 `IntegerType int32Ty; Float32Type f32Ty; BoolAttr trueAttr; ...` | | 第 224–261 行 |
| 诊断引擎、线程池、action handler | `DiagnosticEngine diagEngine`、`ThreadPoolInterface*`、`std::function` | | 第 137、173、131 行 |

表中 RON 是 `RegisteredOperationName` 的缩写。

读这张表有四点要注意。方言实例用 `DenseMap<名字, unique_ptr>` 持有，context 独占所有权，context 析构时 `unique_ptr` 自动释放。type 和 attr 用三个 `StorageUniquer` 值成员持有，下一节讲。op 名用 `StringMap` 持有。整个结构里几乎没有悬空的裸指针：能用 `unique_ptr` 或值成员的地方都用了；少数裸指针（例如 `AbstractType*`）指向的内存由 `BumpPtrAllocator` 分配，同样在 context 析构时整体回收。

把这张表画成所有权全景图：

```text
MLIRContext
 └─ unique_ptr ─→ MLIRContextImpl (定义在 .cpp 里)
                  ├─ DenseMap<StringRef, unique_ptr<Dialect>> loadedDialects   ← 方言全部在这里
                  ├─ StorageUniquer typeUniquer       ┐
                  ├─ StorageUniquer attributeUniquer  ├─ 三个 intern 池（type / attr / affine）
                  ├─ StorageUniquer affineUniquer     ┘
                  ├─ StringMap<unique_ptr<OpName::Impl>> operations  ← op 名表
                  ├─ DenseMap<TypeID,AbstractType*> registeredTypes  (+ nameToType / attr 同构)
                  ├─ BumpPtrAllocator   ← 给上面那些小对象分配内存
                  ├─ int32Ty / f32Ty / trueAttr / ...（缓存的热点 type/attr 实例）
                  └─ diagEngine / threadPool / actionHandler
```

所以"用什么形式持有"的答案是一组 LLVM 的容器和分配器：哈希表、字符串表、值成员，加上一个按块分配的分配器。

## StorageUniquer 与唯一化

### 唯一化的来历

唯一化（intern，也叫 hash-consing）是编译器和函数式语言里的经典技术：结构相等的对象只保存一份，所有引用指向这同一份，等价判断于是简化为指针比较，开销是 O(1)，不必逐字段比较。

Dragon Book 没有专门讲 intern，它把符号表当作"名字到声明"的映射；但符号表里的字符串池（string pool）本质上就是 intern，同一个标识符字符串在内存里只存一份。Lisp 的 symbol、Erlang 的 atom、Java 的 `String.intern()`、OCaml 对原子类型做 polymorphic comparison 时的优化，都是同一思想的不同实现。

MLIR 把 intern 用在所有按结构比较相等性的 IR 对象上，也就是 Type 和 Attribute。因此 `builder.getI32Type()` 无论调用多少次，返回的都是同一个指针，两个 `i32` 比较相等就是 `a == b` 的指针比较。Type 和 Attribute 在编译过程中创建得非常频繁，这样做同时省去了重复创建的内存开销和逐次比较的时间开销。

### StorageUniquer 的数据结构

`StorageUniquer`（`mlir/lib/Support/StorageUniquer.cpp`）用两张按 TypeID 分桶的哈希表来组织：

```cpp
// StorageUniquer.cpp 第 347-353 行
DenseMap<TypeID, std::unique_ptr<ParametricStorageUniquer>> parametricUniquers;  // 带参数的类型（如 i32、NSTensor<...>）
DenseMap<TypeID, BaseStorage *> singletonInstances;                              // 单例类型（如 index、none）
```

每注册一种带参数的类型（例如 `IntegerType`），就用它的 `TypeID` 在 `parametricUniquers` 里建一个专属的桶 `ParametricStorageUniquer`。为了减少多线程下的锁竞争，每个桶再按 hash 值的低几位切成多个 `Shard`（默认 8 个，必须是 2 的幂），每片各持一把读写锁。真正存放唯一化后的 Storage 对象的容器，是每个 Shard 里的一个哈希集合：

```cpp
// StorageUniquer.cpp 第 42-47、76 行
struct HashedStorage { unsigned hashValue; BaseStorage *storage; };   // 存的是指针，不是对象副本
using StorageTypeSet = DenseSet<HashedStorage, StorageKeyInfo>;        // 即 Shard::instances
```

这个 `DenseSet` 的元素是"预先算好的 hash 值加一个指向 storage 的裸指针"。storage 本身的内存来自一个 `BumpPtrAllocator`，分配之后不单独释放，直到 context 析构才整体回收，所以称为 immortal（永生）。

"同一个 i32 永远是同一个指针"就来自这里：

```text
typeUniquer
 └─ parametricUniquers: DenseMap<TypeID, unique_ptr<ParametricStorageUniquer>>
      └─ [TypeID = IntegerType] → ParametricStorageUniquer
            └─ shards[8]（按 hash 切片）
                  └─ shard.instances: DenseSet<HashedStorage>
                        └─ { hash, &IntegerTypeStorage(width=32, signless) }   ← 唯一的 i32 实例
                                （storage 内存来自 BumpPtrAllocator，永生）
```

### 为什么用 BumpPtrAllocator 而不是逐个释放

这是编译器对 IR 对象生命周期的一个取舍。Type 和 Attribute 的使用模式是"创建得多、从不单独销毁、随 context 一起消失"。对这种模式，逐个 `delete` 既慢（每次 delete 都要更新 free list）也没有必要（最后反正一次性回收）。LLVM 的 `BumpPtrAllocator` 就是为这种模式设计的：分配只是把一个指针向前移（bump），O(1) 且没有碎片；销毁时整块内存一起归还。Dragon Book 不讨论分配器，但这是写编译器时必须做的工程权衡，MLIR 能高效处理百万级的 IR 对象依赖于此。

### 一次 IntegerType::get(ctx, 32) 经过哪些步骤

把上面三层串起来。`builder.getI32Type()` 最终落到 `IntegerType::get(ctx, 32)`，完整路径如下：

```text
IntegerType::get(ctx, 32)                                  // 入口，MLIRContext.cpp 第 1060-1091 行
   ├─ 先查缓存：context 里的 int32Ty 成员（命中就直接返回，O(1)）         ← 大多数 i32 请求走这条路径
   └─ 未命中 → Base::get(ctx, 32, signless)                  // StorageUniquerSupport.h 第 173 行，即 StorageUserBase::get
        └─ TypeUniquer::get<IntegerType>(ctx, 32, ...)       // TypeSupport.h 第 212 行
             └─ ctx->getTypeUniquer().get<IntegerTypeStorage>(initFn, typeID, 32, signless)
                  // 取的是 context 持有的 typeUniquer 成员（MLIRContext.cpp 第 1010 行）
                  └─ StorageUniquer::get (StorageUniquer.h 第 194-219 行)
                       ├─ getKey  → KeyTy = (32, Signless)
                       ├─ getHash → hashValue
                       ├─ isEqual = lambda（调 IntegerTypeStorage::operator==）
                       └─ ctorFn  = lambda（调 IntegerTypeStorage::construct）
                            └─ getParametricStorageTypeImpl → getOrCreate (StorageUniquer.cpp 第 263 行)
                                 ├─ 用 parametricUniquers[TypeID] 取出 IntegerType 的桶
                                 ├─ getShard(hashValue) 选分片
                                 ├─ 持读锁 find_as(LookupKey)：命中，返回已有 storage 指针
                                 └─ 未命中：持写锁 getOrCreateUnsafe，执行 insert_as + ctorFn()，真正 new 一个 storage
```

这条路径上有两个优化。第一是热点缓存：`i32`、`f32` 这类极常用的类型，context 直接把它们作为值成员缓存（`int32Ty`、`f32Ty`），`IntegerType::get` 一开始就先查这个缓存，命中时连哈希查找都省了。第二是分片：多线程编译时，hash 值不同的类型查找走不同的 Shard，锁不冲突。

路径的结论是：`IntegerType` 对象（`IntegerTypeStorage`）的内存由 context 的 `typeUniquer` 池持有，不属于任何 op。`IntegerType` 这个 C++ 类本身只是一个指针 `ImplType *impl`，`mlir/include/mlir/IR/Types.h` 第 20–31 行的注释写明它 "wraps a pointer to the storage object owned by MLIRContext"。`Attribute` 的结构完全相同，`mlir/include/mlir/IR/Attributes.h` 第 19–25 行的注释说它 "references to immortal ... storage owned by MLIRContext"。

## type 和 attribute 属于 context，不属于 op

由上一节可以得到一个在后面各章反复用到的结论：type 和 attribute 属于 context，不属于 op。op 只是在自己的 `attrs` 字段里保存了一个指针，指向 context 池里的对象。op 被销毁时不会影响 context 池里的任何内容，讨论 erase 时会再次用到这一点，参见 [15-replaceOp-RAUW与erase](15-replaceOp-RAUW与erase.md)。

## 方言的加载

MLIR 的核心设计是可扩展：任何人都可以定义自己的方言。方言在运行时被加载进 context 的方式如下：

```cpp
mlir::MLIRContext ctx;
ctx.getOrLoadDialect<mlir::func::FuncDialect>();   // 用到哪个方言就加载哪个
ctx.getOrLoadDialect<mlir::arith::ArithDialect>();
```

`getOrLoadDialect` 的语义是"获取或加载"：如果这个方言已经在 `loadedDialects` 里，直接返回；否则从 `dialectsRegistry` 找到它的构造器，new 一个实例，放进 `loadedDialects`。

这种用到才加载的方式（lazy loading，惰性加载）对应编译器的实际工作模式：一次编译只用到少数几个方言，没有必要把所有方言都加载进来。所以方言数量的增加不会拖慢单次编译。

一个方言被加载时，它做的关键事情是注册自己定义的 Type、Attribute 和 Operation。这些注册把方言的元信息（`AbstractType`、`AbstractAttribute`、`RegisteredOperationName`）写进 context 的相应表里，也就是前面表格中的那几张。此后 context 就认识这个方言的所有实体了。

方言机制是 MLIR 论文（Lattner 2020）的核心贡献。传统编译器（LLVM、GCC）的指令集是固定的，要增加一条指令必须修改编译器源码；MLIR 把定义指令的权力交给方言，编译器因此成为一个"IR 框架"而不只是"一种 IR"。这与 Lisp 允许用户定义新语法（macro）、Prolog 允许用户定义新谓词的做法一致，都是把元语言下放给用户。`Operation::create` 的声明式定义（TableGen）会再一次体现这个思路：MLIR 不仅让方言可以扩展，连"怎样声明一个 op"都是声明式的，参见 [12-Operation-create与尾分配](12-Operation-create与尾分配.md)。

## Operation 为什么不被唯一化

与 Type 和 Attribute 相反，Operation 不被唯一化。两个内容相同的 Operation 是不同的对象，它们有不同的 location，也可能嵌套在不同的位置。Operation 同样存活在 context 之内，但它的所有权由它所在的 Block 持有，不进入 context 的唯一化池，参见 [08-Block-Region与控制流](08-Block-Region与控制流.md) 和 [12-Operation-create与尾分配](12-Operation-create与尾分配.md)。

这个差异来自两类对象的性质不同。Type 和 Attribute 是没有身份的值对象（value-equal）：`i32` 就是 `i32`，没有"哪一个 i32"的区别。Operation 是有身份的实体对象（identity-bearing）：同样是 `addi`，这一个和那一个是不同的运算，发生在程序的不同位置。编译器需要区分这两类对象，并对它们使用不同的所有权策略，这是 MLIR 内存模型的一条设计原则。

## 小结

- `MLIRContext` 是统一的所有权者，Type、Attribute 和已加载的方言的生命周期都绑定在它上面，context 析构时整体回收，对象的所有权不会散落在各处。
- `MLIRContext` 类本身只有一个 `unique_ptr<MLIRContextImpl>` 成员，所有容器都在 `.cpp` 里的 `MLIRContextImpl` 中。
- Type 和 Attribute 经 `StorageUniquer` 唯一化：按 TypeID 分桶、按 hash 分片的哈希表，加上 `BumpPtrAllocator`，使结构相等的对象在内存里只有一份，等价判断是 O(1) 的指针比较。
- Operation 不被唯一化，它的所有权属于所在的 Block。

## 参考文献

- [Aho 2006] Dragon Book，第 2.7 节（符号表）。
- [Sutter 1999] Herb Sutter. *Exceptional C++: 47 Engineering Puzzles, Programming Problems, and Solutions*. Addison-Wesley, 1999.（pImpl 与编译防火墙）
- [Lattner 2020] Lattner et al. "MLIR: Scaling Compiler Infrastructure for Domain Specific Computation." arXiv:2002.11054.
- [Ershov 1958] Andrei Ershov 对 hash-consing 的早期工作（编译器上下文）。
