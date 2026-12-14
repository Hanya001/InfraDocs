# Breakable PPT 的生成方法与数据来源

说明对象是同目录下的 `20261210_Breakable局部Inductor_精度对齐与端到端加速比.pptx`，共 27 页，画幅 13.33 × 7.5 英寸。本文说明这份 PPT 是怎么生成出来的，以及每一页用的是哪些数据。

## 1. 概要

- **生成方式**：初版由脚本从两份报告生成；之后在 WPS 里手工修改了内容和页面顺序；最后由脚本在手工修改后的文件上重新排版，并按新的复测报告增补页面。当前文件是最后一步的结果。
- **数据**：主体是四份 Breakable 报告（12-04、12-06、12-09、12-11），Breakable 机制部分参考 12-03 的调研报告；开关和默认值、CustomOp 的行为来自容器里的 vLLM 0.33.0 和 vllm-ascend 源码以及 12-11 的启动验证；各项数字的原始结果文件在 `server-results/` 下。

## 2. PPT 是怎么生成的

### 2.1 三个阶段

| 阶段 | 做了什么 | 用的工具 | 结果 |
|---|---|---|---|
| 一、脚本生成 | 按两份报告生成 28 页初版；表格里的数字由脚本按表头文字从报告的表格读取，不手工抄写 | `build_breakable_ppt_1210.py`，python-pptx | 28 页初版 |
| 二、手工修改 | 在 WPS 里删页、合并页、改文字和标题 | WPS | 26 页，内容以这一版为准 |
| 三、脚本重排和增补 | 不改文字，只调整位置、字号和表格布局，页脚总页数同步；之后按 12-11 的复测报告更新原因、新增一页结果，并按三个方面重写“技术潜力”页 | `relayout_user_deck.py`、`update_1213_split.py`、`update_1213_three_aspects.py` | 当前的 27 页 |

### 2.2 用到的脚本

脚本都在 `server-scripts/ppt_breakable_20261210/` 下，用 Python 3 和 python-pptx 运行。

| 脚本 | 作用 |
|---|---|
| `ppt_design.py`、`ppt_helpers.py` | 版式和绘图函数：颜色、字体、每页的页眉和页脚、表格、流程框、条形图、按加速比着色的格子、底部结论条 |
| `build_breakable_ppt_1210.py` | 阶段一的生成脚本，自成一体 |
| `inventory.py` | 把一份 pptx 的每一页、每个形状的文字、位置、字号导出成 JSON，用来比对两份稿子 |
| `relayout_user_deck.py` | 阶段三的重排：输入是手工修改后的文件副本和它的形状清单，调整布局，按用户提出的要求改三处文字，把第 14、15 页对调，并把口语化的表述改成书面说法 |
| `update_1213_split.py` | 按 12-11 的复测报告更新第 19 页的原因和结论条，新增第 20 页 |
| `update_1213_three_aspects.py` | 把“技术潜力”页按三个方面重写 |
| `update_1213_potential.py` | “技术潜力”页的中间版本，已被上一个脚本取代，不需要再运行 |
| `check_titles.py`、`check_layout.py`、`check_textfit.py` | 检查标题宽度、越界、文字溢出和重叠 |
| `check_numbers.py` | 把页面上的数字逐个到源报告里找一遍，找不到的只应是脚本算出来的和页脚的日期（只适用于阶段一的生成结果） |

运行顺序：

```text
inventory.py  <手工修改后的文件>  user.json
relayout_user_deck.py                     # 读 user_edit/user_edit_snapshot.pptx 和 user.json，写出重排后的文件
update_1213_split.py       <重排后的文件>  <输出>
update_1213_three_aspects.py <上一步的输出> <输出>
```

### 2.3 版式约定

- 白底，标题红色，页眉左侧是小标签（章节名），页脚是页码和数据来源，右下角是logo。
- 标题只写主题，结论放在页面底部的结论条里；页面顺序先叙述、后总结。
- 加速比按数值着色：更慢为红、无变化为白、更快为绿，格内写实际数值。
- 每页的演讲者备注写这一页数字在报告里的原值和出处，需要时还写前提和局限。

### 2.4 交付前的检查

1. 三个几何检查：标题宽度（按微软雅黑粗体度量再放宽 10%）、文字是否装得下（用真实字体度量）、形状之间有没有越界和重叠。
2. 用 LibreOffice 把全部页导出成图片，逐页看实际渲染的效果。几何检查通过不代表渲染没问题，折行、图例位置这类问题只有看图才能发现。
3. 阶段三重排时，把新文件和手工修改后的文件逐页按字符比对，确认除页码和明确要改的几处以外文字完全相同，演讲者备注也相同。

### 2.5 再修改这份 PPT 时要注意的

- 内容在阶段二被手工修改过，**不能用 `build_breakable_ppt_1210.py` 重新生成来代替当前文件**，否则手工修改会丢。需要再改时，在当前文件上用 python-pptx 做增量修改，或者直接在 WPS 里改。
- 文件在 WPS 里打开时无法覆盖，保存前要先关闭。
- 每页底部有一行“数据：……”，页面的内容变了，这一行要一起改。

## 3. 采用了哪些数据

### 3.1 来源一览

| 来源 | 内容 | 用在哪 |
|---|---|---|
| `tests/20261209_Breakable局部Inductor的精度对齐与端到端加速比.md` | 主数据源：两个融合点、对齐做法、Kimi-K3 和 Step-5 的精度、加速比、每个前向步里省了多少时间、kernel 级用时 | 第 7～8、10～19、21～25、27 页 |
| `tests/20261204_Breakable模型局部Inductor探索与性能验证.md` | 辅数据源：实验思路、各模型的候选点、选点标准、vLLM 接入 torch.compile 的三个方式、融合未对齐时的加速比、启动时间 | 第 2、5～9、12、14、16、22、26 页 |
| `tests/20261206_Breakable局部Inductor精度校验与误差来源.md` | 对齐前每条输入的精度结果（3.1.3 节） | 第 14 页左栏的逐条表 |
| `tests/20261211_Kimi-K3分开编译shared_expert与dense_MLP_预填充步与端到端性能.md` | shared expert 变慢的原因、分开编译后的 kernel 时间、整步时间、端到端加速比、精度 | 第 19～20 页，第 26 页 |
| `Info/20261203_vLLM_Breakable_CUDAGraph_调研报告.md` | Breakable 图的机制 | 第 2 页 |
| vLLM 0.33.0 源码（容器里安装的版本） | 开关和默认名单、断点装饰器、编译模式的取值、CustomOp 的分发逻辑、图捕获前的预热 | 第 3～7 页 |
| vllm-ascend 源码（提交 `821578517`） | 平台对 Breakable 的处理、加断点的 6 处函数、`simple_compile_backend` 的取值 | 第 3～7、26 页 |
| 2026-12-11 的启动验证 | 154 个模型目录各按四种设置构造引擎配置；Qwen3-0.6B 打开 Breakable 图后的回答比对 | 第 3 页，第 26 页 |
| 补丁和提交（`tests/patch/20261209_Breakable…/`） | 代码位置、分支和提交号 | 第 27 页 |

### 3.2 测试环境与代码版本

性能和精度的数字都在同一个环境里测得：机器 a5-28-alt，CANN 9.3.0-beta.1，torch 2.13.0 加 torch_npu 2.13.0.post1，triton-ascend 3.6.0.post2，vLLM 0.33.0，vllm-ascend 0.33.0。Kimi-K3-100B 用 TP=4，Step-5 用 TP=2。

| 仓库 | 分支 | 提交 |
|---|---|---|
| vllm-ascend（fork `Allen-C-Guan/vllm-ascend`） | `hanya/feature/inductor_breakable_1210` | `0dfaa54b` 装饰器和 Kimi-K3，`77e82a1` Step-5 接入 compile，`c41fb3c` Step-5 精度对齐 |
| torch_npu（GitCode 的 fork `AllenGuanC/pytorch`） | `hanya/feature/inductor_pointwise_parity_1210` | `e6bf9363` tanh，`af534c2a` sigmoid，`b18ddf7c` 除以标量，`846da88f` 组合测试 |

第 20 页的分开编译结果是临时改动下的测量（环境变量 `VLLM_ASCEND_LOCAL_INDUCTOR=split`），不在上面的分支里。

### 3.3 逐页的数据来源

页码是当前文件的页码。最后一列是每页页脚“数据：……”一行所写的内容。

| 页码 | 标题 | 数据来源 |
|---|---|---|
| 1 | Breakable 图下的局部 Inductor（封面） | 12-09 报告（主）、12-04 报告（辅） |
| 2 | Breakable 机制 | 12-03 调研报告（2、3 章）；12-04 报告（6.1 节） |
| 3 | 怎么启用 Breakable 图 | 容器里 vLLM 0.33.0 和 vllm-ascend（提交 821578517）的源码与启动日志；154 个模型目录的配置构造结果 |
| 4 | 断点是怎么标记的 | vLLM 源码 `vllm/compilation/breakable_cudagraph.py`；vllm-ascend 源码 |
| 5 | vLLM 接 torch.compile 的三个方式 | 12-04 报告（6.1 节）；vLLM 源码 `vllm/config/compilation.py` |
| 6 | CustomOp 和 forward_native 是什么 | vLLM 源码 `vllm/model_executor/custom_op.py`、`activation.py`；12-04 报告（6.1.2、6.1.4） |
| 7 | 局部 compile 接入 | 12-04 报告（实验思路、2.3 节的启动时间）；12-09 报告（2.3、3.2、4.2） |
| 8 | 选点标准 | 12-04 报告（1、2.5、3.5、5.2、6.2）；12-09 报告（1.1、3.5） |
| 9 | 各模型的候选点 | 12-04 报告（1 的实验结果一览、第 2～6 章） |
| 10 | 测试方法 | 12-09 报告（1.2、3.1、第 4 章开头、第 6 章） |
| 11 | Kimi-K3 的融合点：专家的激活函数 | 12-09 报告（1.1、2.1.2、3.5 节的形状） |
| 12 | Kimi 精度差异的来源 | 12-09 报告（2.1.2）；12-04 报告（7.3.3） |
| 13 | Kimi 的对齐做法 | 12-09 报告（2.1、2.2） |
| 14 | Kimi 精度：对齐前和对齐后 | 12-09 报告（3.1、3.2）；12-04 报告（7.3）；12-06 报告（3.1.3）；右栏逐条表取自 12-09 会话的 `compare_eager_vs_on.json` |
| 15 | 精确算法在 kernel 级的代价 | 12-09 报告（2.1.3） |
| 16 | Kimi 加速比：对齐前和对齐后 | 12-09 报告（1.3、3.3）；12-04 报告（2.3 融合未对齐的两轮） |
| 17 | Kimi 性能分析（一）：两处融合各贡献多少 | 12-09 报告（3.4） |
| 18 | Kimi 性能分析（二）：连续生成的一步 | 12-09 报告（3.5） |
| 19 | Kimi 性能分析（三）：新请求接入的一步 | 12-09 报告（3.5 预填充步 A）；12-11 报告（1.2 节） |
| 20 | Kimi 性能分析（四）：shared expert 与 dense MLP 分开编译 | 12-11 报告（第 3～6 章） |
| 21 | Step-5 的融合点：残差相加、RMSNorm、转回 bf16 | 12-09 报告（1.1、2.3、4.5） |
| 22 | Step-5 精度：对齐前和对齐后 | 12-09 报告（2.3、4.2、4.5）；12-04 报告（7.4.2、7.4.3） |
| 23 | RMSNorm 为什么没有按 Kimi 的方式对齐 | 12-09 报告（第 5 章） |
| 24 | Step-5 加速比：对齐前和对齐后 | 12-09 报告（1.3、4.3、4.5） |
| 25 | Step-5 性能分析：剩下的加速来自哪里 | 12-09 报告（4.4） |
| 26 | 技术潜力 | 12-04、12-09、12-11 三份报告；vllm-ascend 源码；每句话的出处在这一页的演讲者备注里 |
| 27 | 结论 | 12-09 报告（1.3） |

### 3.4 原始结果文件的位置

报告里的数字都由脚本从下面的原始文件重算过，PPT 只读报告，不直接读这些文件（第 14 页右栏的逐条表除外）。

| 内容 | 位置 |
|---|---|
| Kimi-K3 和 Step-5 的精度、加速比、逐步 profile、kernel 级用时、单元测试 | `server-results/breakable-precision-fix/20261208_tanh_decomp/`：`e2e_1209/`（12-09 会话）、`e2e_kimi_both_retest_1210/`、`e2e_kimi_sites_1210/`、`e2e_kimi_sites_profile_1210b/`（每个前向步的时间和各个 kernel）、`bench_shapes_1210/` |
| 对齐前每条输入的精度结果 | `server-results/breakable-local-inductor/20261206_precision/` |
| 12-04 的各模型探索 | `server-results/breakable-local-inductor/20261204_a5-28-alt/` |
| 分开编译的微基准、端到端和逐步 profile | `server-results/breakable-split-compile/20261211/` |
| Breakable 图默认值的探针和真实启动的日志 | `server-results/breakable_default_probe/20261211_probe_vllm033/` |
| 第 14 页右栏的逐条表 | `server-results/breakable-precision-fix/20261208_tanh_decomp/e2e_1209/e2e_kimi_cap64_1209_091529/precision/compare_eager_vs_on.json` |
