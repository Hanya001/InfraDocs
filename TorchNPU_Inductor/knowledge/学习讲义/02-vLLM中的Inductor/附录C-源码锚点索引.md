# 附录 C 源码锚点索引

本附录汇总本篇各章正文和各章末尾的源码锚点索引里出现的全部 `文件:行号` 引用，共 70 个文件、649 个锚点。行号以 vLLM 0.27.1 为准。vLLM 的路径相对于虚拟环境里的 `venv_vllm/lib/python3.11/site-packages/vllm/`；`torch/` 和 `depyf/` 开头的路径指向同一个虚拟环境里安装的相应软件包。

索引按章组织。每一节列出该章引用的全部锚点，按文件分组，同一文件内的行号按起始行从小到大排列；把左侧的文件路径和右侧的行号拼起来，就是一个 `文件:行号` 锚点。最后一节按文件列出引用它的章节，用来从一个源码文件反查它在哪些章里被用到。

升级 vLLM 之后，可以用这份索引批量校对各章的行号：

1. 逐个文件核对行号。行号仍然指向原来的代码，说明没有变化；行号偏移了，就用各章正文里锚点旁标注的符号名（类名或函数名）重新定位，然后更新正文和本索引。各章正文里的锚点写成 `路径:行号` 加符号名的形式，行号会随版本漂移，符号名可以用来重新定位。
2. 如果符号已经不存在，说明相应的机制发生了变化，回到引用它的章节，修订对应的叙述。

## 第 0 章（前言与阅读指南）

对应讲义文件 [00-前言与阅读指南.md](00-前言与阅读指南.md)。本章引用 1 个锚点，涉及 1 个文件。

| 文件 | 行号 |
|---|---|
| `vllm/v1/worker/gpu_worker.py` | `679` |

## 第 1 章

对应讲义文件 [01-为何推理服务需要torch-compile.md](01-为何推理服务需要torch-compile.md)。本章引用 27 个锚点，涉及 7 个文件。

| 文件 | 行号 |
|---|---|
| `vllm/config/compilation.py` | `607-638`、`630-632`、`1147-1155` |
| `vllm/config/vllm.py` | `104-116` |
| `vllm/forward_context.py` | `161-185` |
| `vllm/model_executor/layers/attention/attention.py` | `514-524`、`533-541` |
| `vllm/model_executor/models/llama.py` | `115-119`、`116`、`117`、`118`、`221-231`、`226`、`227`、`228`、`229`、`230`、`305-308`、`310-327`、`319`、`325`、`334-343` |
| `vllm/utils/torch_utils.py` | `901-913` |
| `vllm/v1/worker/gpu_model_runner.py` | `4166`、`4202`、`4271`、`4432-4456` |

## 第 2 章

对应讲义文件 [02-vLLM-V1引擎最小背景.md](02-vLLM-V1引擎最小背景.md)。本章引用 49 个锚点，涉及 8 个文件。

| 文件 | 行号 |
|---|---|
| `vllm/forward_context.py` | `132`、`148`、`149`、`199`、`260` |
| `vllm/v1/attention/backends/flash_attn.py` | `243-258`、`294-295` |
| `vllm/v1/core/sched/output.py` | `193`、`193-208`、`205`、`208` |
| `vllm/v1/core/sched/scheduler.py` | `439`、`439-459`、`441-450`、`459`、`483-485` |
| `vllm/v1/engine/async_llm.py` | `544`、`579`、`676` |
| `vllm/v1/engine/core.py` | `103`、`584`、`584-614`、`603-604`、`1008`、`1378`、`1420` |
| `vllm/v1/worker/gpu_input_batch.py` | `92` |
| `vllm/v1/worker/gpu_model_runner.py` | `764`、`1192`、`1217`、`1960`、`1960-2079`、`1981-1989`、`2019-2023`、`2023`、`2073-2079`、`2239`、`3545`、`3545-3690`、`3653`、`3879-3909`、`3932`、`3975-3990`、`4166`、`4432-4456`、`4433-4456`、`4484-4485`、`4553`、`6900` |

## 第 3 章

对应讲义文件 [03-编译栈全景架构.md](03-编译栈全景架构.md)。本章引用 62 个锚点，涉及 17 个文件。

| 文件 | 行号 |
|---|---|
| `vllm/compilation/backends.py` | `264`、`766`、`934`、`1020`、`1031-1079`、`1171`、`1179`、`1222`、`1279`、`1279-1289` |
| `vllm/compilation/codegen.py` | `131` |
| `vllm/compilation/compiler_interface.py` | `27`、`449` |
| `vllm/compilation/cuda_graph.py` | `145` |
| `vllm/compilation/decorators.py` | `118`、`331`、`390-395`、`502`、`570` |
| `vllm/compilation/monitor.py` | `62-84` |
| `vllm/compilation/piecewise_backend.py` | `86`、`189-190`、`190` |
| `vllm/compilation/wrapper.py` | `47`、`72-160`、`120-122`、`148`、`148-154`、`171`、`195` |
| `vllm/config/compilation.py` | `1062`、`1062-1104` |
| `vllm/model_executor/models/jamba.py` | `302` |
| `vllm/model_executor/models/llama.py` | `310`、`334-343` |
| `vllm/model_executor/models/olmoe.py` | `266` |
| `vllm/model_executor/models/qwen3_next.py` | `589` |
| `vllm/v1/cudagraph_dispatcher.py` | `15`、`326` |
| `vllm/v1/engine/core.py` | `584`、`584-614` |
| `vllm/v1/worker/gpu_model_runner.py` | `3977`、`4166`、`5303`、`5435-5445`、`5449-5478`、`5830`、`5943-5944`、`6077-6080`、`6145-6156`、`6156`、`6814`、`6829-6831`、`6876-6884`、`6900`、`6968` |
| `vllm/v1/worker/gpu_worker.py` | `435`、`679-718`、`686`、`686-708`、`706-708`、`713` |

## 第 4 章

对应讲义文件 [04-配置体系与优化级别.md](04-配置体系与优化级别.md)。本章引用 69 个锚点，涉及 9 个文件。

| 文件 | 行号 |
|---|---|
| `vllm/compilation/backends.py` | `1034` |
| `vllm/config/compilation.py` | `37`、`53`、`53-103`、`59-69`、`71-97`、`92-97`、`107`、`355`、`398`、`575`、`595`、`607`、`607-652`、`634-638`、`764-778`、`780-811`、`914-916`、`1106`、`1106-1131`、`1133`、`1133-1248`、`1157-1161`、`1368`、`1368-1516`、`1518`、`1518-1563`、`1565-1570` |
| `vllm/config/model.py` | `235` |
| `vllm/config/vllm.py` | `104`、`115-116`、`121-128`、`131`、`131-175`、`142`、`155-175`、`229-320`、`322`、`377`、`409`、`811-824`、`819-824`、`826-853`、`972`、`1193-1199`、`1201-1241`、`1270`、`1272-1276`、`1285-1292`、`1299-1300`、`1310-1321`、`1375-1422`、`1425-1432`、`1778`、`1778-1943`、`1945`、`1945-2053` |
| `vllm/engine/arg_utils.py` | `451-456`、`669`、`864`、`1537-1543`、`1598`、`1613` |
| `vllm/platforms/cpu.py` | `182` |
| `vllm/utils/argparse_utils.py` | `322-333`、`337-427` |
| `vllm/v1/attention/backend.py` | `606`、`606-620` |
| `vllm/v1/worker/gpu_worker.py` | `716-717` |

## 第 5 章

对应讲义文件 [05-Dynamo前端与一次捕获.md](05-Dynamo前端与一次捕获.md)。本章引用 53 个锚点，涉及 8 个文件。

| 文件 | 行号 |
|---|---|
| `vllm/compilation/backends.py` | `1240-1257` |
| `vllm/compilation/decorators.py` | `36`、`48`、`53`、`58`、`85-125`、`118`、`201-231`、`206`、`211-219`、`265-281`、`331`、`340-351`、`353-412`、`390-395`、`406`、`414-500`、`448-450`、`502`、`502-520`、`585-604`、`592`、`610-615`、`621-624`、`621-682`、`631-633`、`719` |
| `vllm/compilation/monitor.py` | `63`、`63-80` |
| `vllm/compilation/wrapper.py` | `26-44`、`47`、`72-160`、`83-103`、`105-125`、`127`、`148-154`、`156-159`、`171-201`、`206-208`、`210-264`、`273-290`、`293`、`293-346` |
| `vllm/config/compilation.py` | `334-351`、`339-342`、`349-351`、`355`、`355-394`、`368` |
| `vllm/envs.py` | `766-767` |
| `vllm/forward_context.py` | `196-209` |
| `vllm/model_executor/models/llama.py` | `334-343`、`400-407` |

## 第 6 章

对应讲义文件 [06-Piecewise切分.md](06-Piecewise切分.md)。本章引用 40 个锚点，涉及 4 个文件。

| 文件 | 行号 |
|---|---|
| `vllm/compilation/backends.py` | `406`、`414`、`437`、`479`、`482-483`、`553`、`562-576`、`570-576`、`578`、`578-591`、`599-608`、`602-608`、`610-625`、`627`、`633`、`633-684`、`687`、`693-696`、`730`、`742-772`、`766`、`1173-1177`、`1173-1179`、`1179`、`1181-1185`、`1202-1206`、`1202-1216`、`1208-1216`、`1222`、`1259`、`1280-1282`、`1280-1286` |
| `vllm/compilation/partition_rules.py` | `14`、`21-38`、`41` |
| `vllm/compilation/piecewise_backend.py` | `86`、`131-132` |
| `vllm/config/compilation.py` | `517`、`1133`、`1157-1161` |

## 第 7 章

对应讲义文件 [07-自定义算子边界与vllm-ir.md](07-自定义算子边界与vllm-ir.md)。本章引用 31 个锚点，涉及 13 个文件。

| 文件 | 行号 |
|---|---|
| `vllm/__init__.py` | `14` |
| `vllm/compilation/backends.py` | `934`、`939`、`1179` |
| `vllm/compilation/passes/inductor_pass.py` | `29-37` |
| `vllm/compilation/passes/ir/clone_elimination.py` | `72` |
| `vllm/compilation/passes/ir/inplace_functionalization.py` | `21` |
| `vllm/compilation/passes/ir/lowering_pass.py` | `25` |
| `vllm/compilation/passes/pass_manager.py` | `123-138` |
| `vllm/env_override.py` | `793-858` |
| `vllm/ir/op.py` | `21`、`155`、`219`、`327`、`481`、`514-539`、`542` |
| `vllm/ir/ops/layernorm.py` | `9`、`43` |
| `vllm/model_executor/layers/attention/attention.py` | `488`、`531`、`531-541`、`534-535`、`775`、`775-798`、`817-846`、`849-859`、`862-867` |
| `vllm/model_executor/layers/layernorm.py` | `88` |
| `vllm/utils/torch_utils.py` | `901`、`933-939` |

## 第 8 章

对应讲义文件 [08-VllmBackend总编排.md](08-VllmBackend总编排.md)。本章引用 53 个锚点，涉及 9 个文件。

| 文件 | 行号 |
|---|---|
| `vllm/compilation/backends.py` | `59-94`、`78-91`、`96`、`96-122`、`101-121`、`124`、`124-404`、`140`、`149-161`、`191`、`263-399`、`329-350`、`346`、`370-374`、`633-684`、`785`、`785-802`、`805`、`833-870`、`934-953`、`934-971`、`973`、`1020`、`1020-1339`、`1031-1079`、`1085-1101`、`1149-1164`、`1168`、`1171`、`1173-1179`、`1179`、`1201-1228`、`1222`、`1240-1272`、`1279-1289`、`1279-1305`、`1312-1326` |
| `vllm/compilation/caching.py` | `166` |
| `vllm/compilation/codegen.py` | `165` |
| `vllm/compilation/compiler_interface.py` | `27`、`27-114`、`193-207` |
| `vllm/compilation/counter.py` | `13-41`、`46-55`、`58` |
| `vllm/compilation/monitor.py` | `14`、`29`、`62-84`、`87-104`、`90-99` |
| `vllm/compilation/passes/pass_manager.py` | `91` |
| `vllm/compilation/piecewise_backend.py` | `189-190` |
| `vllm/platforms/interface.py` | `177` |

## 第 9 章

对应讲义文件 [09-逐range编译与Inductor对接.md](09-逐range编译与Inductor对接.md)。本章引用 43 个锚点，涉及 10 个文件。

| 文件 | 行号 |
|---|---|
| `vllm/compilation/backends.py` | `96`、`149-161`、`263-399`、`742-764`、`746-748`、`868`、`1222` |
| `vllm/compilation/compiler_interface.py` | `117-156`、`251-446`、`280-414`、`463-480`、`482-658`、`606-642`、`660-727`、`753-760`、`768-793`、`796-810` |
| `vllm/compilation/passes/inductor_pass.py` | `44` |
| `vllm/compilation/piecewise_backend.py` | `26`、`37-76`、`61-75`、`80`、`86`、`108-116`、`137-149`、`137-184`、`165-184`、`194-207`、`209-243`、`245-277`、`319-341`、`343-356`、`358-380` |
| `vllm/config/compilation.py` | `575`、`1106-1131`、`1565` |
| `vllm/config/utils.py` | `387` |
| `vllm/config/vllm.py` | `1945`、`1945-2053` |
| `vllm/envs.py` | `168`、`1899-1906` |
| `vllm/utils/jit_monitor.py` | `129` |
| `vllm/v1/worker/gpu_worker.py` | `827-830` |

## 第 10 章

对应讲义文件 [10-Pass流水线与算子融合.md](10-Pass流水线与算子融合.md)。本章引用 53 个锚点，涉及 20 个文件。

| 文件 | 行号 |
|---|---|
| `vllm/compilation/backends.py` | `150`、`150-154`、`865-867`、`934`、`955-969`、`971`、`1171` |
| `vllm/compilation/passes/fusion/act_quant_fusion.py` | `283` |
| `vllm/compilation/passes/fusion/add_rms_fusion.py` | `140`、`152` |
| `vllm/compilation/passes/fusion/allreduce_rms_fusion.py` | `992`、`1134` |
| `vllm/compilation/passes/fusion/attn_quant_fusion.py` | `362` |
| `vllm/compilation/passes/fusion/collective_fusion.py` | `900`、`976-983` |
| `vllm/compilation/passes/fusion/matcher_utils.py` | `52-83` |
| `vllm/compilation/passes/fusion/mla_attn_quant_fusion.py` | `574` |
| `vllm/compilation/passes/fusion/mla_rope_kvcache_cat_fusion.py` | `240` |
| `vllm/compilation/passes/fusion/qk_norm_rope_fusion.py` | `197` |
| `vllm/compilation/passes/fusion/qk_norm_rope_kvcache_fusion.py` | `415`、`488` |
| `vllm/compilation/passes/fusion/rms_quant_fusion.py` | `47-60`、`395`、`423-449`、`613`、`613-671` |
| `vllm/compilation/passes/fusion/rope_kvcache_fusion.py` | `412`、`461-465` |
| `vllm/compilation/passes/fusion/sequence_parallelism.py` | `498`、`592-618` |
| `vllm/compilation/passes/inductor_pass.py` | `29-54`、`57-97`、`72-79`、`110-111`、`133-146` |
| `vllm/compilation/passes/pass_manager.py` | `91`、`98-103`、`109-141`、`113-141`、`143-224`、`146-167`、`230-252` |
| `vllm/compilation/passes/utility/fix_functionalization.py` | `19`、`48-232` |
| `vllm/compilation/passes/utility/noop_elimination.py` | `18` |
| `vllm/compilation/passes/utility/post_cleanup.py` | `8` |
| `vllm/compilation/passes/vllm_inductor_pass.py` | `60-79`、`95-190`、`104`、`197-249`、`296-335`、`308-317`、`319-323` |

## 第 11 章

对应讲义文件 [11-代码生成与可序列化产物.md](11-代码生成与可序列化产物.md)。本章引用 67 个锚点，涉及 4 个文件。

| 文件 | 行号 |
|---|---|
| `vllm/compilation/backends.py` | `59-93`、`84-86`、`88-89`、`97-99`、`766`、`872`、`1275-1277`、`1279`、`1279-1289`、`1280-1282`、`1280-1286`、`1283-1286`、`1287-1289`、`1291-1294`、`1291-1305`、`1291-1339`、`1295-1305`、`1307-1317`、`1322-1326`、`1322-1339` |
| `vllm/compilation/caching.py` | `37`、`37-151`、`59-83`、`119-140`、`154-163`、`166-408`、`178-214`、`210-214`、`216-217`、`219-242`、`228-233`、`234-235`、`251-297`、`255-259`、`260-267`、`269-283`、`299-373`、`319-342`、`344-373`、`349-353`、`360-369`、`375-401`、`411-562`、`429-437`、`500-509`、`513-519`、`528-534`、`543-553` |
| `vllm/compilation/codegen.py` | `21-127`、`42-55`、`61-62`、`64-90`、`78-87`、`89`、`93-97`、`99-104`、`106-109`、`114-117`、`130-161`、`161`、`164-204`、`185-192`、`193-204`、`198-202`、`207-235`、`228-235` |
| `vllm/compilation/piecewise_backend.py` | `209-243` |

## 第 12 章

对应讲义文件 [12-CUDA-Graph与运行时分派.md](12-CUDA-Graph与运行时分派.md)。本章引用 79 个锚点，涉及 16 个文件。

| 文件 | 行号 |
|---|---|
| `vllm/compilation/backends.py` | `633`、`633-684`、`655-659` |
| `vllm/compilation/breakable_cudagraph.py` | `59-117`、`125-230`、`246` |
| `vllm/compilation/cuda_graph.py` | `32-37`、`40-124`、`127-135`、`138-142`、`145`、`161-167`、`170-176`、`200`、`207`、`211`、`233-256`、`233-263`、`265-344`、`303-332`、`304`、`325-332`、`346-361` |
| `vllm/compilation/decorators.py` | `724-780`、`729-737` |
| `vllm/compilation/monitor.py` | `87-105`、`90-99` |
| `vllm/compilation/partition_rules.py` | `41-74` |
| `vllm/config/compilation.py` | `53-103`、`607-659`、`1147-1155`、`1368` |
| `vllm/config/observability.py` | `56` |
| `vllm/config/vllm.py` | `1211-1241`、`1432` |
| `vllm/distributed/device_communicators/pynccl_allocator.py` | `63-65`、`169-198` |
| `vllm/engine/arg_utils.py` | `1438` |
| `vllm/forward_context.py` | `29-58`、`131`、`131-149`、`312-316` |
| `vllm/platforms/interface.py` | `1152`、`1152-1159` |
| `vllm/v1/cudagraph_dispatcher.py` | `15`、`23-24`、`72-109`、`82-91`、`111-130`、`132-156`、`166-233`、`235-324`、`326-350` |
| `vllm/v1/metrics/loggers.py` | `119-123` |
| `vllm/v1/worker/gpu_model_runner.py` | `2338-2340`、`3562-3564`、`3912-3930`、`3932`、`3932-4044`、`3983`、`4029-4036`、`4265-4299`、`4318`、`4378-4392`、`4401-4403`、`4432-4449`、`4432-4456`、`5449-5478`、`5463-5469`、`6538-6548`、`6558-6562`、`6814`、`6814-6918`、`6829-6831`、`6876-6885`、`6900`、`6920-6966`、`6968-7018`、`7115` |

## 第 13 章

对应讲义文件 [13-编译缓存与AOT.md](13-编译缓存与AOT.md)。本章引用 55 个锚点，涉及 8 个文件。

| 文件 | 行号 |
|---|---|
| `vllm/compilation/backends.py` | `163-214`、`176-178`、`215-222`、`223-261`、`280-297`、`369-397`、`370-373`、`1031-1055`、`1031-1057`、`1034`、`1058-1079`、`1063-1079`、`1066`、`1081-1101`、`1121-1134`、`1155-1158`、`1259-1272` |
| `vllm/compilation/caching.py` | `37-151`、`59-83`、`166`、`288-296`、`299-373`、`360-369`、`375-401`、`565-581` |
| `vllm/compilation/compiler_interface.py` | `170-190`、`193-207`、`289`、`390-414`、`399-413`、`416-446`、`431`、`463-480`、`472-480`、`500`、`645-654`、`660-727` |
| `vllm/compilation/counter.py` | `13-41` |
| `vllm/compilation/decorators.py` | `255-262`、`265-281`、`284-328`、`299`、`315-328`、`525-574`、`552-558`、`604-615`、`688-717`、`701-706` |
| `vllm/compilation/passes/inductor_pass.py` | `72-79` |
| `vllm/compilation/wrapper.py` | `232` |
| `vllm/envs.py` | `34`、`114`、`854`、`2131`、`2131-2261` |

## 第 14 章

对应讲义文件 [14-设计哲学总结.md](14-设计哲学总结.md)。本章引用 33 个锚点，涉及 18 个文件。

| 文件 | 行号 |
|---|---|
| `vllm/compilation/backends.py` | `96`、`114-121`、`329-350`、`667-683`、`675-683`、`934-971`、`1031-1079`、`1121-1134`、`1222` |
| `vllm/compilation/codegen.py` | `21-127` |
| `vllm/compilation/compiler_interface.py` | `251-446`、`463-480` |
| `vllm/compilation/monitor.py` | `62-84` |
| `vllm/compilation/passes/inductor_pass.py` | `72-79` |
| `vllm/compilation/passes/ir/clone_elimination.py` | `72` |
| `vllm/compilation/passes/utility/fix_functionalization.py` | `19` |
| `vllm/compilation/passes/vllm_inductor_pass.py` | `104`、`230-249` |
| `vllm/compilation/piecewise_backend.py` | `189-190`、`245-277` |
| `vllm/compilation/wrapper.py` | `120-122`、`148-154`、`273-290` |
| `vllm/config/compilation.py` | `1133` |
| `vllm/config/vllm.py` | `1285-1292` |
| `vllm/ir/op.py` | `327`、`415` |
| `vllm/model_executor/layers/attention/attention.py` | `849-859` |
| `vllm/model_executor/models/llama.py` | `334-343` |
| `vllm/platforms/interface.py` | `177`、`248` |
| `vllm/v1/cudagraph_dispatcher.py` | `72-109` |
| `vllm/v1/worker/gpu_model_runner.py` | `6900` |

## 第 15 章

对应讲义文件 [15-动手实践与调试.md](15-动手实践与调试.md)。本章引用 64 个锚点，涉及 19 个文件。

| 文件 | 行号 |
|---|---|
| `depyf/explain/enable_debugging.py` | `139-142` |
| `vllm/compilation/backends.py` | `280-297`、`369-397`、`973-1017`、`1027`、`1031-1057`、`1038-1041`、`1092-1097`、`1094-1097`、`1105-1112`、`1121-1134`、`1150-1164`、`1189-1191`、`1194-1199`、`1231-1234`、`1259-1272` |
| `vllm/compilation/codegen.py` | `185-192` |
| `vllm/compilation/compiler_interface.py` | `193-207`、`645-654` |
| `vllm/compilation/counter.py` | `13-41` |
| `vllm/compilation/cuda_graph.py` | `32-37`、`40-124`、`43-49`、`71-118`、`346-361` |
| `vllm/compilation/monitor.py` | `18-60`、`20`、`31-40`、`63-84`、`81-84`、`87-104`、`90-99`、`90-100` |
| `vllm/compilation/passes/fusion/rms_quant_fusion.py` | `118-138` |
| `vllm/compilation/passes/pass_manager.py` | `109-141`、`111-139`、`119`、`141` |
| `vllm/compilation/passes/vllm_inductor_pass.py` | `74-80`、`90-92`、`104`、`121-123`、`125-190` |
| `vllm/compilation/piecewise_backend.py` | `279-304` |
| `vllm/compilation/wrapper.py` | `192-197`、`210-264`、`232-248`、`250-264` |
| `vllm/config/compilation.py` | `461`、`461-463`、`495-507`、`918-935` |
| `vllm/config/observability.py` | `56` |
| `vllm/config/vllm.py` | `1193-1199`、`1425-1432`、`1682-1690`、`2117-2127` |
| `vllm/engine/arg_utils.py` | `1437-1440` |
| `vllm/envs.py` | `34`、`824` |
| `vllm/v1/worker/gpu_model_runner.py` | `6900`、`6911-6917`、`6913-6915` |
| `vllm/v1/worker/gpu_worker.py` | `716-717` |

## 按文件查引用它的章节

| 文件 | 引用它的章节 | 锚点数 |
|---|---|---|
| `depyf/explain/enable_debugging.py` | 15 | 1 |
| `vllm/__init__.py` | 7 | 1 |
| `vllm/compilation/backends.py` | 3、4、5、6、7、8、9、10、11、12、13、14、15 | 124 |
| `vllm/compilation/breakable_cudagraph.py` | 12 | 3 |
| `vllm/compilation/caching.py` | 8、11、13 | 31 |
| `vllm/compilation/codegen.py` | 3、8、11、14、15 | 20 |
| `vllm/compilation/compiler_interface.py` | 3、8、9、13、14、15 | 23 |
| `vllm/compilation/counter.py` | 8、13、15 | 3 |
| `vllm/compilation/cuda_graph.py` | 3、12、15 | 19 |
| `vllm/compilation/decorators.py` | 3、5、12、13 | 38 |
| `vllm/compilation/monitor.py` | 3、5、8、12、14、15 | 14 |
| `vllm/compilation/partition_rules.py` | 6、12 | 4 |
| `vllm/compilation/passes/fusion/act_quant_fusion.py` | 10 | 1 |
| `vllm/compilation/passes/fusion/add_rms_fusion.py` | 10 | 2 |
| `vllm/compilation/passes/fusion/allreduce_rms_fusion.py` | 10 | 2 |
| `vllm/compilation/passes/fusion/attn_quant_fusion.py` | 10 | 1 |
| `vllm/compilation/passes/fusion/collective_fusion.py` | 10 | 2 |
| `vllm/compilation/passes/fusion/matcher_utils.py` | 10 | 1 |
| `vllm/compilation/passes/fusion/mla_attn_quant_fusion.py` | 10 | 1 |
| `vllm/compilation/passes/fusion/mla_rope_kvcache_cat_fusion.py` | 10 | 1 |
| `vllm/compilation/passes/fusion/qk_norm_rope_fusion.py` | 10 | 1 |
| `vllm/compilation/passes/fusion/qk_norm_rope_kvcache_fusion.py` | 10 | 2 |
| `vllm/compilation/passes/fusion/rms_quant_fusion.py` | 10、15 | 6 |
| `vllm/compilation/passes/fusion/rope_kvcache_fusion.py` | 10 | 2 |
| `vllm/compilation/passes/fusion/sequence_parallelism.py` | 10 | 2 |
| `vllm/compilation/passes/inductor_pass.py` | 7、9、10、13、14 | 7 |
| `vllm/compilation/passes/ir/clone_elimination.py` | 7、14 | 1 |
| `vllm/compilation/passes/ir/inplace_functionalization.py` | 7 | 1 |
| `vllm/compilation/passes/ir/lowering_pass.py` | 7 | 1 |
| `vllm/compilation/passes/pass_manager.py` | 7、8、10、15 | 11 |
| `vllm/compilation/passes/utility/fix_functionalization.py` | 10、14 | 2 |
| `vllm/compilation/passes/utility/noop_elimination.py` | 10 | 1 |
| `vllm/compilation/passes/utility/post_cleanup.py` | 10 | 1 |
| `vllm/compilation/passes/vllm_inductor_pass.py` | 10、14、15 | 12 |
| `vllm/compilation/piecewise_backend.py` | 3、6、8、9、11、14、15 | 19 |
| `vllm/compilation/wrapper.py` | 3、5、13、14、15 | 22 |
| `vllm/config/compilation.py` | 1、3、4、5、6、9、12、14、15 | 44 |
| `vllm/config/model.py` | 4 | 1 |
| `vllm/config/observability.py` | 12、15 | 1 |
| `vllm/config/utils.py` | 9 | 1 |
| `vllm/config/vllm.py` | 1、4、9、12、14、15 | 33 |
| `vllm/distributed/device_communicators/pynccl_allocator.py` | 12 | 2 |
| `vllm/engine/arg_utils.py` | 4、12、15 | 8 |
| `vllm/env_override.py` | 7 | 1 |
| `vllm/envs.py` | 5、9、13、15 | 9 |
| `vllm/forward_context.py` | 1、2、5、12 | 11 |
| `vllm/ir/op.py` | 7、14 | 8 |
| `vllm/ir/ops/layernorm.py` | 7 | 2 |
| `vllm/model_executor/layers/attention/attention.py` | 1、7、14 | 11 |
| `vllm/model_executor/layers/layernorm.py` | 7 | 1 |
| `vllm/model_executor/models/jamba.py` | 3 | 1 |
| `vllm/model_executor/models/llama.py` | 1、3、5、14 | 17 |
| `vllm/model_executor/models/olmoe.py` | 3 | 1 |
| `vllm/model_executor/models/qwen3_next.py` | 3 | 1 |
| `vllm/platforms/cpu.py` | 4 | 1 |
| `vllm/platforms/interface.py` | 8、12、14 | 4 |
| `vllm/utils/argparse_utils.py` | 4 | 2 |
| `vllm/utils/jit_monitor.py` | 9 | 1 |
| `vllm/utils/torch_utils.py` | 1、7 | 3 |
| `vllm/v1/attention/backend.py` | 4 | 2 |
| `vllm/v1/attention/backends/flash_attn.py` | 2 | 2 |
| `vllm/v1/core/sched/output.py` | 2 | 4 |
| `vllm/v1/core/sched/scheduler.py` | 2 | 5 |
| `vllm/v1/cudagraph_dispatcher.py` | 3、12、14 | 10 |
| `vllm/v1/engine/async_llm.py` | 2 | 3 |
| `vllm/v1/engine/core.py` | 2、3 | 7 |
| `vllm/v1/metrics/loggers.py` | 12 | 1 |
| `vllm/v1/worker/gpu_input_batch.py` | 2 | 1 |
| `vllm/v1/worker/gpu_model_runner.py` | 1、2、3、12、14、15 | 58 |
| `vllm/v1/worker/gpu_worker.py` | 0、3、4、9、15 | 9 |
