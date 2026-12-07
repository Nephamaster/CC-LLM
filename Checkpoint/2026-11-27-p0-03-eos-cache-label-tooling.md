# P0-03 EOS/Cache/标签检查工具与P0-06样本冻结

> 服务器v0已返回，当前实测结论见 [结果分析](../experiment/p0_03_eos/analysis/v0/report.md) 与 [接续记录](2026-11-27-p0-03-results-analysis.md)。下文保留工具交付时的本地证据边界；真实运行收集已完成，完整根因和LoRA合并/发布验收仍未闭环。

基线 `master / 1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05`。用户授权实施EOS概率、Cache和训练标签检查，并保留五个后端分歧样本，要求最后提供操作清单。中断前只做了读取和方案梳理；恢复时工作区干净，无遗留P0-03进程或部分代码。本轮新增内容位于被Git忽略的experiment/及Checkpoint/，没有修改模型、训练/评估产品代码、环境、分支、暂存或提交。

## 当前交付与状态

- [P0-03工具和服务器操作说明](../experiment/p0_03_eos/README.md)：模型EOS/Cache探针、原训练args重建/历史encoded标签读取、真实collator审计、双解释器隔离编排和版本化输出。
- [本地结构/训练元数据审计](../experiment/p0_03_eos/local_inventory.json)：原始总指令池全量检查和已下载Shared训练args/单条Dev报告。不是实际编码标签或模型概率结论。
- [P0-06固定样本](../experiment/p0_06_backend/README.md)：5条完整共同前缀、下一Token、两路输出/配置与runtime来源，尚未运行P0-06。
- [CPU验证日志](../experiment/p0_03_eos/verification/checks.log)、[18条Tokenizer输入与边界复核](../experiment/p0_03_eos/verification/tokenizer_boundaries.json)。真实Base/Shared权重不在本地，服务器执行仍需用户操作；不把工具通过宣称为P0-03根因已闭环。

## 已执行的离线发现

Train总池105,989行、116,372个Assistant消息；Dev2,163行、2,470个Assistant消息。无非Assistant结尾、非字符串content、自带labels、嵌入ChatML边界或“魔龙令牌/𫟦”消息。此统计只覆盖本地总池，不覆盖服务器各模型实际过滤视图，不能证明结束符监督。

本地缺Base-INS原训练args、两份实际合并权重和历史最终encoded缓存。已下载Shared args的swift_version为4.6.0，而P0-01评估记录为4.6.1。Shared checkpoint-1000的保存时Dev仅1条，EOS/Prompt检查通过但生成未正常结束且重复；full_audit=false，Cache/Adapter效果为null。本轮没有重跑真实模型或全量训练标签。

P0-06固定来自Base A/v2 vs B/v0：GSM8K/19下标44（7941/1249）、CMRC/1下标29（100853/117975）、SQuAD/0下标2（576/20317）、/3下标97（807/862）、/6下标158（2337/304）。原输入、公共生成前缀相同，A/v2为greedy、engine/request seed42。A/v2与HF的不同GPU/依赖身份保存在provenance中，模型路径不替代权重内容身份。冻结脚本拒绝覆盖内容不同的已有输入。

## 诊断设计与证据边界

EOS探针对两模型九条Benchmark题分别检查参考末端和已审阅观察边界；此外使用原训练Dev前10条可用样本的真实EOS前缀。无Cache完整前向与从真实Prompt prefill后逐Token强制输入全部参考/观察续写比较，确实到达答案末端，而非旧cache_probe仅开头16 Token。记录raw LM-head全词表EOS logit/log-prob/prob/rank及Top20、marker首Token分布、最大/RMS误差、argmax和每步主干/各级音形Cache长度。无历史模型权重/源码内容身份时不倒填为同版本唯一根因。

自由生成Cache On/Off只跑GSM8K/0、CMRC/0、SQuAD/0三个代表题，原512/64/256预算和任务停止串不缩减，明确不是全部九题生成验收。PGCA_ENABLED若与保存配置不同会报错，不自动改模型开关；缺映射文件保留null，不虚构旧Token关联。

标签阶段优先定位对应INS根目录、指定checkpoint步数的唯一adapter完整args；不选择最新训练来替代，不默认为总指令池。读取原training model的Tokenizer，并与参与评估模型的vocab映射比较，再恢复保存模板/长度/截断/监督参数。用真实EncodePreprocessor与data_collator审计Assistant有效EOS、零loss scale、非Assistant监督泄漏、错误目标值、padding前后labels及最后一轮推理前缀。多轮按ChatML角色定位，不机械检查labels[-1]。

无encoded缓存时明确为当前环境下的重编码；提供历史encoded split/Arrow/JSONL时直接观察labels，输入来源是否确实用于历史训练仍单列。无messages的缓存不声称独立核对Prompt。版本匹配只作为版本证据，不当作源码内容完全相同；本阶段也没有完成LoRA合并前后/最终发布选优的全部P0-03验收。

编排默认训练解释器执行CPU标签阶段、评估解释器执行单GPU模型阶段。每阶段独立进程，blocked/failed/partial保留，其他独立阶段继续；中断终止当前子进程组并汇总已经保存的数据，未启动阶段显示not_run。新版本目录不覆盖旧结果，阶段complete只表示收集完成。

## 本地验证

15项定向检查全部通过，最后日志 `/tmp/cc-p003-checks-final-v2.log`（10.904秒）已复制到verification/checks.log。环境Python3.14.6、Torch2.15.0+cpu、Transformers5.22.2、ms-swift4.6.1；没有CUDA/真实1.7B模型验收。

覆盖真实小型HF与带非零PGCA投影的Shared/Hierarchical模型，Cache推进至教师强制参考末端和独立feature cache；真实模板/collator多轮标签、EOS后换行、零权重EOS、User监督泄漏、错目标标签、encoded证据边界；真实完整标签audit与模型probe函数输出；输入歧义、未启动阶段、blocked子进程退出；LM-head不可解码行保留数值证据。18条真实冻结Prompt IDs、生成文本及观察边界用本地Tokenizer资源检查通过，均为精确Token边界。Base Tokenizer来自此前下载到/tmp的官方资源，Shared来自本地旧模型目录；不是服务器实际Tokenizer文件内容身份验收，服务器工具仍会重新检查。

初轮fixture直接向Swift get_template传裸Tokenizer，缺少model_info，setUp失败、0项执行；随后改为真实get_model_processor加载本地小模型元数据，10项通过，再扩展到最终15项。失败日志保留 `/tmp/cc-p003-checks-v1.log`，没有修改真实模型、放松容差或跳过断言来消除失败。原始本地结构扫描完成一次，不把历史审计结果当作新执行。

源码AST、Shell语法、CLI help、冻结样本完整性、文档链接、git diff --check另行核对。所有Python调用使用-B/PYTHONDONTWRITEBYTECODE，不清理原有缓存。

## 需要用户操作

1. 手动同步两个新增experiment目录和当前仓库依赖代码到学校服务器；experiment被Git忽略，git pull不包含这些新增文件。不要改变BAAI Phase2-A。
2. 学校CC-LLM根目录执行 `GPU=1 bash experiment/p0_03_eos/run.sh`，GPU按空闲物理索引设置。训练解释器默认.venv/train，评估解释器默认.venv/evaluation；不同位置显式传--label-python和PYTHON_CMD，不自动换环境。
3. 下载终端输出的完整 `experiment/p0_03_eos/runs/vN/`，包含blocked/失败日志。缺少原args/视图/模型元数据时先回传明确缺口，不替换成其他模型/数据。若有当时encoded训练缓存，可通过--base-encoded-train/--shared-encoded-train指定；没有时保留重编码边界。

收到服务器结果后才能给出两模型EOS概率、Cache路径、真实标签的实测判断；再决定是否推进完整发布/合并一致性或P0-06同前缀后端比较，不直接决定重训。

结束时Git显示另有未跟踪 `paper/`，来源未核实，本轮未读取或修改；新增实验/Checkpoint材料仍被忽略，需手动同步，不自动修改.gitignore或暂存文件。
