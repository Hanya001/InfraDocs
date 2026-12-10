# 12 Operation::create 与尾分配

这一章讨论一个 `Operation` 对象是怎样从声明变成内存里的实体的。起点是前端或者 pass 里的一行 `builder.create<SoftmaxOp>(loc, input, axis)`，终点是一个位于堆上的 `Operation`：它的结果、操作数、区域、后继和属性都已经就位，并且它已经作为使用者挂在了各个操作数的 use-list（使用者链表）上。这个过程跨越三层。声明层用 TableGen 的 `.td` 文件描述操作的结构；生成层由 `mlir-tblgen` 把声明翻译成 C++ 代码（`.inc` 文件），提供 `build` 函数、`verify` 和各种访问函数；运行时层由 `OpBuilder::create` 依次完成构造 `OperationState`、调用 `build` 填充、调用 `Operation::create` 分配内存并初始化。第 11 章讲 `OpBuilder` 时讲到了这三段式的写法（参见 [11-从AST到IR-OpBuilder](11-从AST到IR-OpBuilder.md)）。这一章打开 `Operation::create` 的内部，回答两个问题：`.td` 声明里的替换变量怎样变成 C++ 代码；`Operation::create` 怎样用一次 `malloc` 分配出全部存储，也就是尾分配（trailing objects）的内存模型。

全章的例子是 NorthStar 方言的 `SoftmaxOp`。源码基于 LLVM 19.1.7，位于 `MLIR-Tutorial/third_party/llvm-project/mlir/`，下文的 MLIR 源码路径都相对于这个目录；生成的 `*.inc` 文件取自 NorthStar 教程第 5 章（`5-define_operation`）的构建目录。

## 构建管线的三个层级

一个操作的诞生要经过三个阶段，每个阶段回答一个不同的问题。`.td` 声明回答"这个操作有哪些操作数、属性和结果"；`mlir-tblgen` 生成的代码回答"怎样用 C++ 构造和访问它"；运行时的 `Operation::create` 回答"它在内存里怎样存放"。

```text
+------------------------------------------------------------------+
| 第 1 层: 声明层 (.td)                                            |
|   NorthStarOps.td: SoftmaxOp 的 TableGen 声明                    |
|   描述: 操作数类型、结果类型、属性、builder 模板、verify 标记    |
+--------------------------------+---------------------------------+
                                 | mlir-tblgen
                                 v
+------------------------------------------------------------------+
| 第 2 层: 生成层 (.inc)                                           |
|   NorthStarOps.h.inc: 类声明 + Properties struct                 |
|   NorthStarOps.cpp.inc: build() / verify() / accessor 实现       |
+--------------------------------+---------------------------------+
                                 | C++ 编译 + 运行时调用
                                 v
+------------------------------------------------------------------+
| 第 3 层: 运行时 IR 层                                            |
|   OpBuilder::create -> build() -> Operation::create -> Operation |
|   内存中实例化的不可变 IR 节点 + use-def 链                      |
+------------------------------------------------------------------+
```

下面按这个顺序逐层展开：先看 `.td` 怎样声明一个 op，再看 `mlir-tblgen` 生成了什么，最后看 `Operation::create` 怎样分配内存并初始化。

## 声明层：在 `.td` 文件里声明 `SoftmaxOp`

MLIR 用 TableGen 语言描述方言里的实体（Type、Attribute、Operation），再由 `mlir-tblgen` 生成 C++ 代码（`.inc` 文件）；手写的 `.h` 和 `.cpp` 依赖这些生成产物。这套机制叫作操作定义规范（Operation Definition Specification，ODS）。它让方言的定义成为声明式的：定义者只描述操作的结构，实现代码由工具生成，定义本身也可以由工具检查。

`SoftmaxOp` 的声明在 `5-define_operation/include/Dialect/NorthStar/IR/NorthStarOps.td` 第 59-70 行：

```tablegen
def NorthStar_SoftmaxOp : NorthStar_UnaryOp<"softmax", AnyNSTensor, AnyNSTensor,
                                            [], (ins I64Attr:$axis)>{
    let hasVerifier = 1;
    let builders = [
        OpBuilder<(ins "::mlir::Value":$input, "int64_t":$axis),
            [{
                $_state.addOperands(input);
                $_state.getOrAddProperties<Properties>().axis =
                    $_builder.getIntegerAttr($_builder.getIntegerType(64,true), axis);
                $_state.addTypes(input.getType());
            }]>
    ];
}
```

它继承的基类 `NorthStar_UnaryOp` 在 `NorthStarOps.td` 第 28-37 行。基类把 `arguments` 展开为 `(ins OperandType:$input, <attributes>)`，把 `results` 展开为 `(outs resultType:$result)`。因此 `SoftmaxOp` 实际声明的内容是：一个类型为 `AnyNSTensor` 的操作数 `$input`，一个类型为 `I64Attr` 的属性 `$axis`，以及一个类型为 `AnyNSTensor` 的结果。

这段声明里有三处需要说明。`let hasVerifier = 1` 表示这个操作带有 verifier，`verify` 的实现是手写的，放在 `NorthStarOps.cpp` 里。`OpBuilder<(ins "::mlir::Value":$input, "int64_t":$axis), [{ ... }]>` 是一个手写的 builder，其中 `(ins ...)` 部分声明用户调用时要传的参数，即一个 `Value` 类型的 `input` 和一个 `int64_t` 类型的 `axis`；`[{ }]` 里的内容是代码模板，`mlir-tblgen` 会把它展开成真正的 C++ 函数，展开规则见下一节。概括起来，`.td` 里声明的是一个操作的"形状"：有哪些操作数、哪些属性、哪些结果，以及 builder 的模板。

用 DSL 描述 IR 指令、再由工具生成实现，是编译器框架的成熟传统。GCC 用 `.md` 文件（machine description，机器描述）描述目标指令；LLVM 用 TableGen 描述指令、寄存器和调度信息；MLIR 把 TableGen 用到了方言的 op、type、attribute 的定义上。这样做把"op 的结构"（声明）和"op 怎样实现"（生成的代码）分开，op 的定义因此可以校验，也可以被工具处理。Dragon Book 不讨论这个话题，它属于编译器自身如何构造的问题；但任何大型编译器都要用某种声明式机制来管理数量庞大的指令定义。第 06 章讲的方言加载机制和这一章的 ODS 都属于这个传统。ODS 也落实了第 05 章讲过的可扩展 IR 的设计：定义一个新 op 只是写一份声明，不需要修改框架。

## 生成层：`mlir-tblgen` 的产物与替换变量

`mlir-tblgen` 为 `SoftmaxOp` 生成的关键产物有三处：`SoftmaxOp::build` 的一组重载，其中手写 builder 展开出来的那个在 `NorthStarOps.cpp.inc` 第 1107-1112 行；嵌套的结构体 `Properties`，在 `NorthStarOps.h.inc` 第 1432-1451 行；`getAxis`、`setAxis`、`getAxisAttr` 等访问函数，在 `NorthStarOps.cpp.inc` 第 1098-1105 行。`.h.inc` 的完整路径是 `5-define_operation/build/5-define_operation/include/Dialect/NorthStar/IR/NorthStarOps.h.inc`。

理解生成代码的关键是 TableGen 替换变量的语义。`.td` 里 `OpBuilder` 后面 `[{ }]` 中的代码块是代码模板（code template），不是普通的 C++，`mlir-tblgen` 展开时对它做文本替换，`$_xxx` 是预定义的替换变量：

| 替换变量 | 展开为 | 实际类型 |
|---|---|---|
| `$_state` | `odsState` | `OperationState &` |
| `$_builder` | `odsBuilder` | `OpBuilder &` |

把 `NorthStarOps.td` 第 63-67 行的手写 builder 和生成产物 `NorthStarOps.cpp.inc` 第 1107-1112 行逐字对照，可以看到替换的结果：

```cpp
void SoftmaxOp::build(::mlir::OpBuilder &odsBuilder,
                      ::mlir::OperationState &odsState,
                      ::mlir::Value input, int64_t axis) {
    odsState.addOperands(input);                   // $_state  -> odsState
    odsState.getOrAddProperties<Properties>().axis =
        odsBuilder.getIntegerAttr(
            odsBuilder.getIntegerType(64,true), axis);  // $_builder -> odsBuilder
    odsState.addTypes(input.getType());            // $_state  -> odsState
}
```

替换关系是明确的：`$_state` 变成 `odsState`，`$_builder` 变成 `odsBuilder`。

这样设计是为了把这两个变量的命名权交给生成器，而不是把名字固定写在 `.td` 里。`.td` 只描述操作本身，不依赖生成出来的 C++ 签名细节：框架参数（builder 和 state）由 `$_xxx` 隐式注入，用户参数（`input` 和 `axis`）在 `(ins ...)` 里显式声明。有了这层隔离，MLIR 升级内部实现时不需要改动方言的 `.td` 文件。

## `OperationState` 的字段

`build` 函数填充的对象是 `OperationState`，定义在 `mlir/include/mlir/IR/OperationSupport.h` 第 950-1075 行。第 11 章从 `OpBuilder` 的角度讲过它的用法，这里看它的字段：

```cpp
struct OperationState {
  Location location;
  OperationName name;
  SmallVector<Value, 4> operands;                  // 操作数收集器
  SmallVector<Type, 4> types;                      // 结果类型
  NamedAttrList attributes;                        // 可丢弃属性
  SmallVector<Block*, 1> successors;               // 控制流后继
  SmallVector<std::unique_ptr<Region>, 1> regions; // 嵌套区域
  Attribute propertiesAttr;                        // 未注册 Op 的属性回退
private:
  OpaqueProperties properties;   // inherent 属性（Properties struct）
  TypeID propertiesId;
  llvm::function_ref<void(OpaqueProperties)> propertiesDeleter;
  llvm::function_ref<void(OpaqueProperties, const OpaqueProperties)> propertiesSetter;
  ...
};
```

这些字段可以分成三类。身份字段是 `location` 和 `name`，决定"是什么 op、在哪里"。结构字段是 `operands`、`types`、`successors`、`regions`，决定数据流图和控制流的拓扑。配置字段是 `attributes` 以及 `properties` / `propertiesAttr`，决定编译期的参数；其中 `attributes` 存可丢弃属性（discardable attribute），`properties` 存固有属性（inherent attribute），`propertiesAttr` 是给没有注册的 op 使用的回退形式。

`OperationSupport.h` 第 946-949 行的注释说明了它的定位："This object is a large and heavy weight object meant to be used as a temporary object on the stack."，意思是它是一个很大、很重的对象，只作为栈上的临时对象使用。`OperationState` 是栈上的临时对象：`build` 函数往里填内容，`Operation::create` 读取它并构造 `Operation`。它析构时（`mlir/lib/IR/OperationSupport.cpp` 第 196-199 行），如果持有 properties，就调用 deleter 把 properties 释放掉。

## `build` 函数的三条语句

`SoftmaxOp::build` 的函数体只有三条语句，下面逐条看它们做了什么。

第一条是 `addOperands(input)`，它在 `OperationSupport.h` 第 1023 行声明，在 `OperationSupport.cpp` 第 212-214 行实现：

```cpp
void OperationState::addOperands(ValueRange newOperands) {
  operands.append(newOperands.begin(), newOperands.end());
}
```

它把传入的 `Value` 追加到 `operands` 向量里。`input` 是对另一个 op 的结果的引用，也就是数据流图上的一条边。这时 use-def 链还没有建立，`addOperands` 只记录了"这个 op 要使用这个值"的意图；建立 use-def 链是 `Operation::create` 的工作，见 [13-use-def链的形成](13-use-def链的形成.md)。

第二条语句是 `$_state.getOrAddProperties<Properties>().axis = $_builder.getIntegerAttr(...)`，它分成两步：先拿到 `Properties` 的引用，再把 `int64_t` 的 `axis` 装箱成 `IntegerAttr`，赋给它的 `axis` 字段。

`getOrAddProperties` 在 `OperationSupport.h` 第 998-1014 行：

```cpp
template <typename T>
T &getOrAddProperties() {
  if (!properties) {
    T *p = new T{};                  // 堆上构造空 Properties
    properties = p;                  // 存入 OpaqueProperties（void* 包装）
    propertiesDeleter = [](OpaqueProperties prop) {
      delete prop.as<const T *>();
    };
    propertiesSetter = [](OpaqueProperties new_prop, const OpaqueProperties prop) {
      *new_prop.as<T *>() = *prop.as<const T *>();
    };
    propertiesId = TypeID::get<T>(); // 类型标识，防串台
  }
  assert(propertiesId == TypeID::get<T>() && "Inconsistent properties");
  return *properties.as<T *>();      // 返回引用，供 .axis = ... 赋值
}
```

它惰性地创建一个 `Properties` 实例，返回引用，让调用方可以直接给成员赋值。`properties` 是一个不透明的指针（`OpaqueProperties`，对 `void*` 的包装），`OperationState` 不知道它的具体类型，所以同时登记了三项：`propertiesDeleter` 负责释放，`propertiesSetter` 负责拷贝赋值，`propertiesId` 记录类型标识，末尾的断言用它防止不同类型的 properties 混用。

这里的 `Properties` 是 `mlir-tblgen` 生成的嵌套结构体，见 `NorthStarOps.h.inc` 第 1432-1451 行：

```cpp
struct Properties {
  using axisTy = ::mlir::IntegerAttr;
  axisTy axis;   // 字段类型是 IntegerAttr，不是 int64_t

  auto getAxis() { return ::llvm::cast<::mlir::IntegerAttr>(this->axis); }
  void setAxis(const ::mlir::IntegerAttr &propValue) { this->axis = propValue; }
  bool operator==(const Properties &rhs) const {
    return rhs.axis == this->axis && true;
  }
  bool operator!=(const Properties &rhs) const { return !(*this == rhs); }
};
```

`Properties::axis` 的类型是 `::mlir::IntegerAttr`，不是原生的 `int64_t`。也就是说，Properties 里存的仍然是 Attribute，只是用一个强类型的结构体把它们组织起来。第 07 章讲过"Properties 用强类型的 struct 组织 Attribute"，这就是它在生成代码里的样子。

正因为 `axis` 字段的类型是 `IntegerAttr`，`int64_t` 的实参必须先转换成 `IntegerAttr`，这就是 `getIntegerAttr` 做的事：

```cpp
$_builder.getIntegerAttr($_builder.getIntegerType(64,true), axis)
```

它分两步。先调用 `getIntegerType(64, true)` 得到 `i64` 类型（signless，无符号性整数）的 Type 对象，这个对象来自 context 的唯一化池（见 [06-MLIRContext](06-MLIRContext.md)）。再调用 `getIntegerAttr(type, axis)`，把 `int64_t` 的 `1` 装箱成 `IntegerAttr`，它内部持有一个 `APInt`，经 `StorageUniquer` 唯一化后存进 context 的 attributeUniquer 池。

装箱（boxing）是必需的，因为 IR 里一切静态值都是 Attribute。原生的 `int64_t` 没有类型，不能被唯一化，也不能被序列化，不能直接进入 IR。`IntegerAttr` 把"整数值和它的 Type"打包成一个可以进入 IR 的对象。这个过程和 Java 里 `int` 到 `Integer` 的装箱是同一个道理。

第三条是 `addTypes(input.getType())`，它在 `OperationSupport.h` 第 1025-1027 行：

```cpp
void addTypes(ArrayRef<Type> newTypes) {
  types.append(newTypes.begin(), newTypes.end());
}
```

结果类型（这里是输入张量的类型 `!ns.tensor<2x2xf32, device=0>`）被登记到 `types` 向量。这里登记的只是类型，真正的 `OpResult`（存放 SSA value 的对象）要到 `Operation::create` 阶段才分配。

## `Operation::create` 的调用链

`build` 返回之后，`OpBuilder::create` 调用 `Operation::create(state)` 完成实例化。先把调用链完整列出来。`OpBuilder::create<OpTy>` 模板在 `mlir/include/mlir/IR/Builders.h` 第 508-517 行：

```cpp
template <typename OpTy, typename... Args>
OpTy create(Location location, Args &&...args) {
  OperationState state(location,
                       getCheckRegisteredInfo<OpTy>(location.getContext()));
  OpTy::build(*this, state, std::forward<Args>(args)...);  // 填充 state
  auto *op = create(state);                                 // 实例化
  auto result = dyn_cast<OpTy>(op);
  assert(result && "builder didn't return the right type");
  return result;
}
```

它先在栈上构造 `OperationState`，用 op 的名字初始化，操作名的形式是 `dialect.opname`，对 `SoftmaxOp` 来说是 `north_star.softmax`；然后调用 `OpTy::build` 填充；最后调用成员函数 `create(state)` 得到 `Operation *`，并转成具体的 op 类型返回。这个成员函数的实现是 `insert(Operation::create(state))`（`mlir/lib/IR/Builders.cpp` 第 468-470 行），也就是先分配，再把新的 op 插进当前插入点所在的 Block，插入点的规则见本章"插入 Block"一节。

`Operation::create(const OperationState &)` 在 `mlir/lib/IR/Operation.cpp` 第 34-48 行，它转发给按字段传参的重载。MLIR 里所有 `Operation` 的实例化都走这一条路径：

```text
create(OperationState)                              [Operation.cpp:34]
  └→ create(..., NamedAttrList + RegionRange)       [Operation.cpp:51]   接收各个 region 的内容
       └→ create(..., NamedAttrList + numRegions)   [Operation.cpp:67]   接收 region 的数量，填充默认值
            └→ create(..., DictionaryAttr + numRegions) [Operation.cpp:82]
                 │
                 ├─ 计算 byteSize = totalSizeToAlloc<OperandStorage, OpProperties,
                 │                             BlockOperand, Region, OpOperand>(...)
                 ├─ 计算 prefixByteSize = alignTo(prefixAllocSize(...), alignof(Operation))
                 ├─ malloc(byteSize + prefixByteSize)            [cpp:114]
                 ├─ placement new Operation(rawMem, ...)          [cpp:118]
                 ├─ placement new InlineOpResult[0..4]            [cpp:127-130]
                 ├─ placement new OutOfLineOpResult[5..]          [cpp:131-132]
                 ├─ placement new Region[0..r]                    [cpp:135-136]
                 ├─ placement new OperandStorage(...)              [cpp:139-142]
                 │   └→ for each operand: placement new OpOperand(owner, value[i])
                 │        └→ IROperand(owner, value) ctor → insertIntoCurrent()
                 ├─ placement new BlockOperand[0..s]              [cpp:145-147]
                 └─ setAttrs(attributes)                          [cpp:150]
```

最后真正做分配和初始化的是第 82-153 行的重载，下面几节按它的执行顺序展开。图中的 placement new 指在指定的内存地址上调用构造函数，它不自己分配内存。

## 内存布局：前缀区与尾分配区

`Operation` 的定义在 `mlir/include/mlir/IR/Operation.h` 第 31-83 行，其中的注释称它是 MLIR 中基本的执行单元（"Operation is the basic unit of execution within MLIR"）。它由 Name、Results、Operands、Attributes / Properties、Regions、Successors、Location 这些部件组成，各部件的含义见 [07-Operation](07-Operation.md)。类的声明在同一文件第 84-88 行：`Operation` 继承自 `llvm::TrailingObjects`，用的是 LLVM 的尾分配（trailing objects）惯用法，在对象主体的后面预留不定长的空间，用来存放它的附属对象。`Operation.h` 第 42-67 行的注释给出了整块内存的布局：

```text
[ OutOfLineOpResults... ][ InlineRes4..0 ][ Operation body ][OperandStorage][OpProperties][BlockOperand*s][Region*r][OpOperand*m]
<---------------- prefix ----------------><------------------------------------- trailing -------------------------------------->
                                          ^ Operation*（create 的返回值）指向这里
```

一块内存从低地址到高地址分成四部分。最前面是不定长的 `OutOfLineOpResult` 数组，然后是最多 5 个定长的 `InlineOpResult`，这两部分合起来是结果数组 `OpResult[]`，也就是这个 op 产生的 SSA value，即数据流图的输出边，称为前缀区（prefix）。接下来是 `Operation` 主体。主体之后是尾分配区（trailing），依次是 `OperandStorage`、`OpProperties`、`BlockOperand[]`、`Region[]`、`OpOperand[]`，其中 `OpOperand[]` 是这个 op 消费的 SSA value，即数据流图的输入边。`Operation*` 指向主体的开头，它是 `create` 的返回值，而不是整块内存的开头。

第 11 章把构建过程中将一个 IR 对象连到另一个对象上的动作称为挂接，并编了号：①Region→Op、②Attribute→Op、③Op→Block、④Block→Region、⑤BlockArgument→Block、⑥OpResult→Op、⑦Operand→Value。`Operation::create` 负责的是①②⑥⑦，③由 `OpBuilder::insert` 完成。

这个布局有两点和直觉不同。

第一，结果存放在 `Operation*` 之前，而且顺序与结果序号相反。一个有 3 个结果的 op，内存里的顺序是 `[Result2, Result1, Result0, Operation]`。这样做是为了支持 `OutOfLineOpResult`（结果序号大于 5 时使用的那一种）的不定长存储。因为 `Operation*` 指向的是主体，结果不在它所指的地址里，而在它的前面，所以访问结果要通过指针算术往回找。

第二，结果有两种形态（`mlir/include/mlir/IR/Value.h` 第 366-432 行）：

| 形态 | 适用范围 | 结果序号的存放方式 |
|---|---|---|
| `InlineOpResult` | 前 5 个结果 | 序号编码在 `ValueImpl::typeAndKind` 的 3 个 bit 里，不需要额外字段 |
| `OutOfLineOpResult` | 第 6 个及以后的结果 | 需要额外的 `outOfLineIndex` 字段 |

`Operation` 类的声明带有 `alignas(8)`，因为尾分配区各个部分的位置是靠指针算术算出来的，主体必须按 8 字节对齐。它的固定字段只有 `block`、`location`、`orderIndex`、`numResults`、`numSuccs`、`numRegions`、`hasOperandStorage`、`propertiesStorageSize`、`name` 和 `attrs`（`Operation.h` 第 1035-1066 行，各字段的含义见 [07-Operation](07-Operation.md)）。操作数、结果、区域和后继都不在这些字段里，它们在前缀区和尾分配区里。

## 大小计算与一次 `malloc`

`Operation.cpp` 第 90-116 行计算需要多少字节，然后一次分配：

```cpp
unsigned numTrailingResults = OpResult::getNumTrailing(resultTypes.size());
unsigned numInlineResults  = OpResult::getNumInline(resultTypes.size());
unsigned numOperands = operands.size();
int opPropertiesAllocSize = llvm::alignTo<8>(name.getOpPropertyByteSize());
bool needsOperandStorage = operands.empty()
    ? !name.hasTrait<OpTrait::ZeroOperands>() : true;

size_t byteSize = totalSizeToAlloc<detail::OperandStorage, detail::OpProperties,
                                   BlockOperand, Region, OpOperand>(
    needsOperandStorage ? 1 : 0, opPropertiesAllocSize, numSuccessors,
    numRegions, numOperands);
size_t prefixByteSize = llvm::alignTo(
    Operation::prefixAllocSize(numTrailingResults, numInlineResults),
    alignof(Operation));
char *mallocMem = reinterpret_cast<char *>(malloc(byteSize + prefixByteSize));
void *rawMem = mallocMem + prefixByteSize;   // Operation* 跳过前缀
Operation *op = ::new (rawMem) Operation(...);  // placement new
```

前四行算出各项的数量：out-of-line 结果的个数 `numTrailingResults`，inline 结果的个数 `numInlineResults`，操作数的个数 `numOperands`，以及 properties 对齐到 8 字节后的大小 `opPropertiesAllocSize`。`needsOperandStorage` 的取值规则是：如果这次要建的操作数非空，就需要 `OperandStorage`；如果操作数为空，那么只有当 op 没有声明 `ZeroOperands` trait 时才需要。一个带 `ZeroOperands` trait 的 op 在创建时没有操作数，就不为它分配 `OperandStorage`，省下这部分内存。

`byteSize` 是尾分配区的总大小，由 `totalSizeToAlloc` 按五类尾分配对象的数量算出：`OperandStorage`（0 个或 1 个）、`OpProperties`（按 `opPropertiesAllocSize` 字节计）、`numSuccessors` 个 `BlockOperand`、`numRegions` 个 `Region`、`numOperands` 个 `OpOperand`。`prefixByteSize` 是前缀区的大小，由 `prefixAllocSize` 按两种结果的个数算出，再对齐到 `alignof(Operation)`。

最后三行是分配本身。`malloc` 一次申请 `byteSize + prefixByteSize` 字节（`Operation.cpp` 第 113-114 行），同时覆盖结果前缀区、`Operation` 主体和所有尾分配对象，之后没有任何堆分配。`rawMem` 跳过前缀区，指向主体；placement new 在这个地址上调用 `Operation` 的构造函数。

不为 `ZeroOperands` 的 op 分配 `OperandStorage` 带来一个使用上的限制：这样的 op 之后再用 `setOperands` 动态添加操作数会触发断言，因为 `setOperands` 检查 `operands.empty()`。创建 op 时就要保证它有操作数存储，相关的检查清单见 [15-replaceOp-RAUW与erase](15-replaceOp-RAUW与erase.md)。

## 对象初始化的顺序

内存分好之后，`Operation.cpp` 第 125-152 行依次在这块内存上构造各个对象：

```cpp
// 1. 初始化结果（placement new 到前缀区）
for (unsigned i = 0; i < numInlineResults; ++i, ++resultTypeIt)
  new (op->getInlineOpResult(i)) detail::InlineOpResult(*resultTypeIt, i);
for (unsigned i = 0; i < numTrailingResults; ++i, ++resultTypeIt)
  new (op->getOutOfLineOpResult(i)) detail::OutOfLineOpResult(*resultTypeIt, i);

// 2. 初始化区域
for (unsigned i = 0; i != numRegions; ++i)
  new (&op->getRegion(i)) Region(op);     // 挂接①

// 3. 初始化操作数（use-def 链在这里建立，见第 13 章）
if (needsOperandStorage) {
  new (&op->getOperandStorage()) detail::OperandStorage(
      op, op->getTrailingObjects<OpOperand>(), operands);
}

// 4. 初始化后继
for (unsigned i = 0; i != numSuccessors; ++i)
  new (&blockOperands[i]) BlockOperand(op, successors[i]);

// 5. 设置属性（须在 properties 初始化之后）
op->setAttrs(attributes);
```

| 步骤 | 做了什么 | 对象所在位置 | `Operation.cpp` 行号 |
|---|---|---|---|
| 1 | 在前缀区 placement new `InlineOpResult[0..4]` 和 `OutOfLineOpResult[5..]`，类型依次取自 `resultTypes` | 前缀区 | 127-130，131-132 |
| 2 | 对每个 region placement new 一个 `Region(op)`，传入 op 指针，region 的 `container` 指针指向属主 op（挂接①） | 尾分配区 | 135-136 |
| 3 | placement new `OperandStorage`，传入 op、尾分配区里 `OpOperand` 数组的位置和操作数列表；它内部对每个操作数构造一个 `OpOperand`（挂接⑦） | 尾分配区 | 139-142 |
| 4 | 对每个后继 placement new 一个 `BlockOperand(op, successors[i])` | 尾分配区 | 145-147 |
| 5 | `setAttrs(attributes)` 把属性字典挂到 op 上（挂接②） | 主体的 `attrs` 字段 | 150 |

第 3 步就是 use-def 链建立的时刻。`OperandStorage` 的构造函数逐个 placement new `OpOperand`，每个 `OpOperand` 在构造时自动把自己插进所引用 Value 的 use-list。这个机制是第 13 章的主题，这里只指出它在 `create` 内部的哪一步发生。

构造函数本体在 `Operation.cpp` 第 155-175 行，它初始化 `location`、`name` 和各个计数字段，有一段受 `NDEBUG` 宏控制的检查用来校验方言已注册，最后调用 `name.initOpProperties` 初始化 properties。第 5 步的注释说明了顺序上的依赖：属性必须等 properties 初始化之后再设置。

## `destroy()` 的指针回退

结果存放在 `Operation*` 之前，这带来一个后果：释放内存时必须先把指针退回到整块内存的开头。`Operation::destroy()`（`Operation.cpp` 第 208-215 行）做的就是这件事：

```cpp
void Operation::destroy() {
  char *rawMem = reinterpret_cast<char *>(this)
    - llvm::alignTo(prefixAllocSize(), alignof(Operation));
  this->~Operation();
  free(rawMem);
}
```

它从 `this` 后退 `prefixAllocSize()` 返回的字节数（对齐到 `alignof(Operation)`），得到当初 `malloc` 返回的地址，析构之后把这个地址交给 `free`。这也是不能写 `delete op` 的原因：`delete` 只认识 `Operation*`，前缀区不会被释放，原始的 `malloc` 指针也就丢失了。删除一个 op 要用 `op->erase()` 或 `op->destroy()`（见第 15 章）。

## 为什么用尾分配

MLIR 的 IR 节点数量可以达到百万级。一个典型的神经网络 lowering 过程中，中间会生成几十万到几百万个 `Operation`。如果每个 `Operation` 是一个普通的 C++ 对象，操作数、结果、区域各自做独立的堆分配，那么每个 op 带来的多次 `malloc` 和内存碎片会随节点数量累积。尾分配把 `Operation` 主体和所有附属对象（`OperandStorage`、`OpProperties`、`BlockOperand`、`Region`、`OpOperand`）放进同一次 `malloc`，没有任何额外的堆开销；在百万级的规模下，节省的内存和分配时间是数量级的。

Dragon Book 把 IR 当作逻辑结构，不讨论这种工程上的优化；LLVM、MLIR、Graal 这些高性能编译器都要做类似的紧凑布局。LLVM 的 `TrailingObjects` 框架、C 语言的 flexible array member、Linux 内核用 `kmalloc` 一次分配结构体和它尾部的数组，都是同一个思路的不同实现。

## 插入 Block：`OpBuilder` 的插入点

`Operation::create` 返回的 op 此时不属于任何 Block。`OpBuilder::create(OperationState &)` 在它外面再包了一步 `insert`：如果 builder 当前有插入点，就把 op 插进那个 Block 的链表；没有插入点时 op 不会被插入任何 Block。这一步的代码在第 11 章讲过（`Builders.cpp` 第 432-439 行）。

插入点由一个 `(Block *, Block::iterator)` 对定义，`OpBuilder` 中与插入点有关的部分在 `Builders.h` 第 210-449 行：

| 设置插入点的函数 | 插入点的位置 |
|---|---|
| `setInsertionPoint(Operation *op)` | `op` 之前 |
| `setInsertionPointAfter(Operation *op)` | `op` 之后 |
| `setInsertionPointAfterValue(Value val)` | 定义 `val` 的 op 之后；如果 `val` 是 BlockArgument，则是所在 block 的开头 |
| `setInsertionPointToStart(Block *block)` | block 的开头 |
| `setInsertionPointToEnd(Block *block)` | block 的末尾 |

`saveInsertionPoint()` 返回当前的插入点，`restoreInsertionPoint(InsertPoint ip)` 把它恢复回去。

```cpp
OpBuilder builder(ctx);
builder.setInsertionPointToStart(&block);
auto op = builder.create<MyOp>(loc, operand1, attr);
// op 已挂链到 block + operand1 的 use-list
```

这是通常的用法：先设置插入点，再 `create`。`create` 返回时，op 已经在 Block 里，它的操作数也已经挂到了相应 Value 的 use-list 上。调用方没有写任何"插入 Block"或"建立 use-def 边"的代码，这两件事都发生在 `OpBuilder::create` 和 `Operation::create` 的内部。

## 为什么 `Operation` 不被唯一化

第 06 章讲过，Type 和 Attribute 由 context 唯一化（intern）：结构相等的对象在内存里只有一个。`Operation` 不做唯一化，原因在于两类对象的性质不同。

Type 和 Attribute 是没有身份的对象，相等只看值（value-equal）：`i32` 就是 `i32`，没有"哪一个 `i32`"的区别。结构相等的 Type 在内存里是同一个对象，相等判断退化成指针比较。对这类对象做唯一化是有意义的。

`Operation` 是有身份的对象（identity-bearing）：同样是 `addi %a, %b`，这一个和那一个是两次不同的运算。它们发生在程序的不同位置（`location` 不同），嵌套在不同的 Block 里，还可能有不同的属性。两个内容完全相同的 `Operation` 仍然是不同的对象，不能合并。

这个区分对应编程语言理论里的值语义（value semantics）和实体语义（entity semantics）。Type 和 Attribute 是值，只关心它是什么；`Operation` 是实体，关心它是哪一个。函数式语言强调值语义，`1 == 1` 永远成立，不关心"哪一个 1"；命令式语言强调实体语义，两个对象即使内容相同也是不同的对象。编译器的 IR 必须同时处理这两类对象：Type 和常量是值，指令和运算是实体。LLVM 也有同样的区分，`Type` 是值，`Instruction` 是实体。MLIR 沿用了这个设计，并用"唯一化还是不唯一化"以及不同的所有权策略把它表达出来：

| 对象类型 | 语义 | 所有权 | 唯一化 |
|---|---|---|---|
| Type / Attribute | 值（value-equal） | context 池（immortal，不单独销毁） | 唯一化 |
| `Operation` | 实体（identity-bearing） | 所在的 Block（见 [08-Block-Region与控制流](08-Block-Region与控制流.md)） | 不唯一化 |

## 完整案例：`SoftmaxOp` 的构建过程

把三层串起来看一遍。NorthStar 教程第 5 章的 `main.cpp` 第 291-300 行先创建一个 `GetTensorOp`，再以它的结果为输入创建 `SoftmaxOp`：

```cpp
auto get_tensor_op_1 = builder.create<mlir::north_star::GetTensorOp>(
    loc, tensor_type_1, buffer_op, 0);          // 产生 %0
...
auto softmax_op =
    builder.create<mlir::north_star::SoftmaxOp>(loc, get_tensor_op_1, 1);
```

完整的调用链如下，由 `main.cpp` 第 300 行的 `create<SoftmaxOp>` 触发：

```text
① builder.create<SoftmaxOp>(loc, get_tensor_op_1, 1)
   │  [Builders.h:508-517]
   ├─ 构造 OperationState state{loc, "north_star.softmax"}
   ├─ SoftmaxOp::build(odsBuilder, state, get_tensor_op_1, 1)
   │     [NorthStarOps.cpp.inc:1107-1112]
   │   ├─ state.addOperands(%0)                     → state.operands=[%0]
   │   ├─ state.getOrAddProperties<Properties>().axis
   │   │     = IntegerAttr(i64, 1)                  → state.properties.axis=i64(1)
   │   └─ state.addTypes(ns.tensor<2x2xf32,dev=0>)  → state.types=[<...>]
   ├─ create(state) → Operation::create(state)  [Operation.cpp:34-48]
   │     [Operation.cpp:82-153]
   │   ├─ malloc(prefix + body + trailing)          ← 尾分配，一次分配
   │   ├─ placement new Operation(...)
   │   ├─ 初始化 OpResult（前缀区）→ %1 = softmax 结果
   │   ├─ placement new OperandStorage(softmaxOp, trailingOps, [%0])
   │   │     └─ new OpOperand(softmaxOp, %0)
   │   │           └─ insertIntoCurrent() → %0.useList 头插
   │   │                 【use-def 链建立：softmaxOp 成为 %0 的 user】
   │   └─ setAttrs(...)
   └─ dyn_cast<SoftmaxOp> 返回
```

最终的 IR 文本（`.dump()` 的输出）是：

```mlir
%1 = "north_star.softmax"(%0) <{axis = 1 : i64}>
    : (!ns.tensor<2x2xf32, device = 0>) -> !ns.tensor<2x2xf32, device = 0>
```

`%0` 是操作数，表示数据流图上的一条边；`axis = 1 : i64` 是固有属性，来自 `Properties`。这两类信息放在一起，构成了 `SoftmaxOp` 这个 IR 节点。两者的区别和判断方法在第 13 章讨论。

## 关键源码文件索引

本章用到的文件分两层。NorthStar 方言层是教程自己的代码：

| 文件 | 内容 |
|---|---|
| `NorthStarOps.td` | Op 的 TableGen 声明 |
| `main.cpp` | 教程第 5 章的入口，构造并 dump IR |
| `NorthStarOps.cpp` | 手写的 verify 实现 |
| `NorthStarOps.h.inc` | 生成的声明 |
| `NorthStarOps.cpp.inc` | 生成的实现 |

MLIR 核心层的文件位于 `MLIR-Tutorial/third_party/llvm-project/mlir/`（LLVM 19.1.7）：

| 文件 | 内容 |
|---|---|
| `include/mlir/IR/Operation.h` | `Operation` 类与内存布局注释 |
| `lib/IR/Operation.cpp` | `Operation::create` 的实现 |
| `include/mlir/IR/OperationSupport.h` | `OperationState`、`OperandStorage`、`OpaqueProperties` |
| `lib/IR/OperationSupport.cpp` | `addOperands`、`OperandStorage` 的构造函数 |
| `include/mlir/IR/Builders.h` | `OpBuilder::create<OpTy>` 模板 |
| `include/mlir/IR/UseDefLists.h` | `IROperandBase`、`IROperand`、`IRObjectWithUseList` |
| `include/mlir/IR/Value.h` | `ValueImpl`、`OpResultImpl`、`InlineOpResult`、`OutOfLineOpResult` |

## 小结

一个 `Operation` 的诞生跨越三层：`.td` 声明描述它的结构，`mlir-tblgen` 生成 `build`、`verify` 和访问函数，运行时的 `Operation::create` 把 `OperationState` 里的内容变成内存中的对象。`$_state` 和 `$_builder` 是 TableGen 的替换变量，它们让 `.td` 不依赖生成的 C++ 签名。

`OperationState` 是栈上的临时对象，字段分为身份、结构、配置三类。`build` 里的 `addOperands` 只记录操作数，不建立 use-def 链；`addTypes` 也只登记结果类型，`OpResult` 到 `Operation::create` 里才分配。

`Operation::create` 用一次 `malloc` 分配出结果前缀区、`Operation` 主体和全部尾分配对象，按结果、区域、操作数、后继、属性的顺序初始化。结果存放在 `Operation*` 之前，所以 `destroy()` 要先把指针退回前缀区之前才能 `free`，也因此不能对 op 用 `delete`。

`Type` 和 `Attribute` 是没有身份的值，由 context 唯一化；`Operation` 是有身份的实体，由所在的 Block 持有，不做唯一化。

## 参考文献

- [Aho 2006] Dragon Book，第 8 章（IR 构造，尾分配的内存紧凑性动机）。
- [Lattner 2020] Lattner C., Amini M. 等. "MLIR: A Compiler Infrastructure for the End of Moore's Law." arXiv:2002.11054, 2020。TableGen/ODS 与 Operation 内存模型的设计。
- LLVM `TrailingObjects` 文档与 `ilist` 文档，尾分配与侵入式链表的工程传统。
- GCC `.md` machine description，声明式 IR 定义的早期传统。
- MLIR 官方文档：Operations（https://mlir.llvm.org/docs/LangRef/#operations）；Understanding the IR Structure（https://mlir.llvm.org/docs/Tutorials/UnderstandingTheIRStructure/）；Operation Definition Specification (ODS)（https://mlir.llvm.org/docs/DefiningDialects/Operations/）。
- violetDelia. NorthStar MLIR Tutorial. Apache-2.0 License。
