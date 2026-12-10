# 17 type 的 parse 与 print 往返

前面的章节讲 IR 在内存里怎样表示、构造和重写，这一章讲 IR 的文本形态：怎样把内存里的 IR 对象序列化成文本（print），又怎样把文本还原成内存对象（parse）。Type、Attribute、Operation 都有这两种形态。这一章以 NorthStar 方言的 `NSTensorType` 解析 `!ns.ns_tensor<2x3xf32, 0>` 为例，先说明 `parse` 的输入和输出各是什么，再逐 token 重建解析过程，最后说明 `parse` 作为反序列化器的语义，以及它与传统编译器前端分层的差别。

## IR 的两种存在形态

MLIR 的 IR 实体在系统中有两种等价的存在形态：

- 内存对象（runtime object）唯一化在 `MLIRContext` 管理的 arena 中，是 IR 的本体（见 [06-MLIRContext](06-MLIRContext.md)）。
- assembly 文本是线性字符串，是对象的序列化形态。

二者由一对互逆的过程连接：`print` 把对象序列化成文本，`parse` 把文本反序列化成对象。JSON、protobuf、LLVM IR（`.ll` 文件）的解析都是同样的序列化与反序列化往返（round-trip）。

例子取自 NorthStar 教程第 4 章（`4-define_attribute`）里的 `NSTensorType`，输入是 `!ns.ns_tensor<2x3xf32, 0>`。涉及两份代码：手写解析器在 `MLIR-Tutorial/4-define_attribute/src/Dialect/NorthStar/IR/NorthStarTypes.cpp` 第 51–69 行，TableGen 生成的分派器在 `MLIR-Tutorial/build/4-define_attribute/include/Dialect/NorthStar/IR/NorthStarTypes.cpp.inc`。

## `parse` 的接口：输入 `AsmParser`，输出 `Type`

`NSTensorType::parse` 的签名是：

```cpp
Type NSTensorType::parse(AsmParser &parser);
```

它以一个 `AsmParser` 对象为输入，返回一个 `Type` 值类。两者都不是简单的数据类型，需要展开内部结构才能说清这份接口。

### 输入：`AsmParser` 的内部结构

`AsmParser` 不是裸字符串，而是一个封装了源文本、词法分析器和解析游标的对象。下面的结构以输入进入本方言的解析器时的状态为准：

```text
AsmParser
├─ 源码 buffer : "ns_tensor<2x3xf32, 0>"     // 实际被解析的文本
│               （框架已在更外层剥离 "!ns." 方言前缀）
├─ Lexer      : 将字符流切分为 token 序列
│    [kw:ns_tensor] [<] [2] [x] [3] [x] [type:f32] [,] [0] [>]
├─ 游标        : 进入 generatedTypeParser 时指向 ns_tensor；
│               经 KeywordSwitch 消费后、进入 NSTensorType::parse 时指向 '<'
└─ context    : MLIRContext*，构造对象时所需
```

入口形式上是一个解析器对象，实际被解析的内容是它内部持有的字符串。

### 输出：`Type` 值类与唯一化的 storage

返回类型 `Type` 实际是 `NSTensorType`，经向上隐式转换得到。`Type` 是值类，大小等于一个指针，本身不承载数据，只包装一个指向 `TypeStorage` 的指针。本例的产物展开如下，其中 `detail::NSTensorTypeStorage` 的定义见 `NorthStarTypes.cpp.inc` 第 43–70 行：

```text
NSTensorType  (= Type，值类，sizeof = 一个指针)
└─ impl : TypeStorage* ──► arena 中的唯一化 storage
                            │
                            ▼
          detail::NSTensorTypeStorage
          ├─ shape       : ArrayRef<int64_t> = [2, 3]
          ├─ elementType : Type             = f32 (Float32Type)
          ├─ device_id   : int64_t          = 0
          │
          └─〔继承自 TypeStorage〕
             ├─ TypeID kind   // 标识具体子类，为 isa / dyn_cast 的依据
             └─ 由 StorageUniquer 全局唯一化：
                相同 (shape, elementType, device_id) 三元组全局唯一
```

出口形式上是一个值类，实质是指向 arena 中唯一化 storage 的指针，storage 里保存解析得到的三个字段和类型标识。这个 Type 最终会挂在 Operation 的 result 或 operand 上（见 [07-Operation](07-Operation.md)）。

`parse` 的接口因此可以这样表述：以一个封装了字符串的解析器对象为输入，产出一个指向 arena 中唯一化 storage 的值类指针。

## 三段接力：从框架层到体解析层

完整的类型解析分三段，每段消费文本的一部分，再交给下一段。

1. 框架层。MLIR 的 `Parser` 识别 `!` 和方言名 `ns`，剥离前缀 `!ns.`，路由到 `NorthStarDialect::parseType`（`NorthStarTypes.cpp.inc` 第 107 行）。
2. 分派层。`generatedTypeParser`（`NorthStarTypes.cpp.inc` 第 19–29 行）用 `KeywordSwitch` 读取 mnemonic `ns_tensor`，匹配 `.Case("ns_tensor")`（第 20–24 行），调用 `NSTensorType::parse`。
3. 体解析层。`NSTensorType::parse`（`NorthStarTypes.cpp` 第 51 行起）消费 `<...>` 体并构造对象。

进入第三段时，mnemonic 已经被消费，游标位于 `<`。此后 `parse` 用一串 `parseXxx` 调用逐 token 推进游标，每一步对应产生式右部一个符号的识别。下表中的行号均指 `NorthStarTypes.cpp`。

| 步 | 游标后剩余输入 | 调用 | 消费 token | 状态 / 中间结果 |
|---|---|---|---|---|
| 0 | `!ns.ns_tensor<2x3xf32, 0>` | MLIR 框架 `Parser` | `!ns.` | 路由至方言 `parseType` |
| 1 | `ns_tensor<2x3xf32, 0>` | 进入 `generatedTypeParser` | — | `KeywordSwitch` 启动 |
| 2 | `ns_tensor<2x3xf32, 0>` | `KeywordSwitch` 读 keyword | `ns_tensor` | 命中 `.Case`，调用 `NSTensorType::parse` |
| 3 | `<2x3xf32, 0>` | 进入 `NSTensorType::parse` | — | 体解析开始 |
| 4 | `<2x3xf32, 0>` | `parseLess()`（第 52 行） | `<` | — |
| 5 | `2x3xf32, 0>` | `parseDimensionList(allowDynamic=1, withTrailingX=1)`（第 55–56 行） | `2x3x` | dimensions = [2, 3] |
| 6 | `f32, 0>` | `parseType(elementType)`（第 61 行） | `f32` | elementType = Float32Type（递归 builtin parser） |
| 7 | `, 0>` | `parseComma()`（第 63 行） | `,` | — |
| 8 | `0>` | `parseInteger(device_id)`（第 65 行） | `0` | device_id = 0 |
| 9 | `>` | `parser.getChecked<NSTensorType>(...)`（第 67–68 行） | 不消费文本 | verify 通过，StorageUniquer 做完唯一化，得到 NSTensorType |
| 10 | `>` | 返回 `generatedTypeParser` | — | value = 对象；返回 `OptionalParseResult(success)` |
| 11 | `>` | 返回 `parseType` | — | `has_value()` 为真，返回该对象 |

整个函数体是一条产生式 `ns_tensor := '<' dimlist type ',' int '>'` 的手写递归下降展开，`AsmParser` 是一个带游标的递归下降解析器。

### 递归下降解析

Dragon Book 第 4.4 节 [Aho 2006] 描述的递归下降解析（recursive descent parsing）是为每个非终结符写一个过程，过程体按产生式右部逐个调用其他过程或匹配 token。MLIR 的 `parse` 函数体就是这个模式：`parseLess`、`parseDimensionList`、`parseType`、`parseComma`、`parseInteger` 分别对应产生式右部的各个符号。这是手写解析器的标准写法，与 Dragon Book 描述的 LL(1) 递归下降同构。

## `parse` 是反序列化器

`parse` 是 IR 对象的反序列化器（deserializer）：它以 IR 的可打印序列化形态（assembly 文本）为输入，按递归下降规则逐 token 消费、确认结构合法，同时把识别出的片段重新物化（reify）为 arena 中唯一化的 IR 对象，并在构造时施加语义校验。它是 `print` 的逆运算，是从文本表示到对象本体的通路。

### 六个语义维度

从这个例子可以归纳出 `parse` 的六个语义维度，每一条对应一项编译器基础概念。

**反序列化，`print` 的逆运算。** IR 有内存对象和文本两种形态，`print` 负责序列化，`parse` 负责反序列化，与 JSON、protobuf、LLVM IR（`.ll`）的解析同构。

**递归下降的语法分析。** `parse` 的函数体是产生式的手写展开，每个 `parseXxx` 消费一个文法符号，调用顺序就是产生式右部。

**语法识别与语义构造合一，没有独立的 AST。** 传统编译器里，parse 只产出 AST，语义分析是独立的后续阶段。MLIR 的 `parse` 跳过了 AST 这个中间层：它一边识别结构，一边经 `getChecked` 构造 IR 对象，语义校验（`verify`，`NorthStarTypes.cpp` 第 39–49 行）也在构造过程中完成。这样做的依据是，assembly 文本本来就是 IR 的忠实序列化，不存在从高级语言到 IR 的语义差距。

**依赖上下文，有副作用。** `parse` 携带 `MLIRContext`，构造对象时访问它的 `StorageUniquer` 做唯一化（intern），首次出现的三元组会在 arena 中分配新的 storage。`parse` 不是纯函数，它读写 context 的全局唯一化表。

**可能失败，用空值传播错误。** 任何一个 token 失配，`parse` 就返回空 `Type()`，结果沿调用链向上传递，与 `generatedTypeParser` 的 `OptionalParseResult` 三态约定对接，构成统一的错误协议。

**分派认领与体解析两段式。** 完整的解析由 `KeywordSwitch` 认领 mnemonic 和手写的 `parse` 消费体两部分组成。这是多方言的可扩展类型空间必然的要求：单个 `parse` 只处理它自己的 mnemonic 之后的部分。

### 与传统编译器分层的对照

| 编译器阶段 | 传统编译器 | 本例中的对应 |
|---|---|---|
| Lexing（词法） | lexer 切分 token | `AsmParser` 内部 Lexer（隐式） |
| Parsing（语法） | token → AST | `parseLess`、`parseDimensionList`、`parseType` 等逐 token 消费 |
| Semantic analysis（语义） | 类型检查、符号决议 | 合并到构造中：`getChecked` 触发的 `verify` |
| IR 构造 | AST → IR（独立一趟） | `parse` 直接产出 IR 对象（没有独立的 AST） |

MLIR 与 LLVM IR 一样，把词法分析、语法分析、语义校验、IR 构造四步压缩进了一个 `parse` 函数。它能这样做，取决于输入的性质。Dragon Book 第 2–4 章描述的前端流水线是为"源语言到 IR"设计的：C++ 这样的源语言有复杂的语法和语义，需要 AST 这个中间层来做类型检查、重载决议、模板实例化。MLIR 的 `parse` 面对的输入是 IR 的序列化形态，它本身就是 IR，只是用文本写出来；把文本 IR 翻成内存 IR 不需要跨越从源语言到 IR 的概念差异，所以可以边解析边构造。这是 MLIR 和 LLVM IR 对传统前端流水线的一处简化，也是 MLIR 作为 IR 优先的编译器具有的一项特征：当输入就是 IR 的序列化形态时，传统流水线里彼此分离的词法、语法、语义与构造四个阶段可以合并成一个 `parse` 过程。这也解释了 MLIR 的 `parse` 为什么看起来既像 parser 又像 constructor。

## 副作用与边界条件

### 本次解析的副作用

对输入 `!ns.ns_tensor<2x3xf32, 0>`，这次解析实际产生了三项副作用：

- 游标推进。游标从输入首字符推进到 `>` 之前，共消费了 `ns_tensor<2x3xf32, 0>`。
- arena 分配。如果三元组 `(shape=[2,3], f32, 0)` 是第一次出现，`StorageUniquer` 分配并登记一个新的 `NSTensorTypeStorage`；否则复用已有的实例，不发生分配。
- 诊断。没有。verify 全部通过，不发射错误。

### 终止符 `>` 没有被消费

在正常的解析路径上，终止符 `>` 没有被任何 `parseXxx` 显式消费。`NorthStarTypes.cpp` 第 65–66 行的 `parseGreater()` 只在 `parseInteger` 失败的容错分支里执行，而本例中 `0` 解析成功，这个调用被跳过。`print`（第 83 行）却总是输出 `>`。

因此 `parse` 与 `print` 在终止符上不对称：按照代码的字面逻辑，合法的输入 `<2x3xf32, 0>` 解析之后会残留一个 `>`，可能阻塞外层操作的解析。这个现象可能来自教程实现的一处疏漏，常规的写法是在 `parseInteger` 之后补一个 `parseGreater()`；也可能由当前文件里没有体现的机制处理。

这是一个需要用实验检验的疑点。NorthStar 教程第 10 章（`NS-opt`）和第 11 章（lit/FileCheck 测试）阶段应当做这项检验：构造含有 `!ns.ns_tensor<2x3xf32, 0>` 的 IR，验证往返的完整性；如果解析报错，原因大概率在这里。MLIR 的 lit/FileCheck 测试框架（NorthStar 教程第 11 章）的作用也在这里，它能在 CI 里自动验证 parse 与 print 的互逆性。

## 小结

IR 有两种等价的形态：唯一化在 arena 中的内存对象，和 assembly 文本，二者由互逆的 `print` 与 `parse` 连接。`parse` 以封装了字符串、游标和 context 的 `AsmParser` 为输入，以指向 arena 中唯一化 storage 的值类为输出。完整的解析是三段接力：框架层剥离方言前缀，分派层由 `KeywordSwitch` 认领 mnemonic，体解析层逐 token 消费体。`parse` 是一个反序列化器，它同时完成递归下降的语法分析、语义校验和 IR 对象的构造，没有独立的 AST 阶段；它能这样做，是因为被解析的内容本来就是 IR 的序列化形态。教程实现对终止符 `>` 的处理在 `parse` 与 `print` 之间不对称，这一点应当用往返测试来验证。

## 参考文献

- [Aho 2006] Dragon Book，第 2–4 章（编译流水线分层：词法、语法、语义、IR 构造）、第 4.4 节（递归下降解析）。
- [Lattner 2020] Lattner et al. "MLIR"，assembly format 与 parse/print 的设计。
- LLVM IR 的 `.ll` 格式，序列化与反序列化的对比传统。
