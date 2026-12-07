# Benchmark 协议来源与项目自设行为计数

> 接续状态：SQuAD采样和seed/记录缺口已按用户授权在本地修复，实卡待验收，详见 [实施记录](2026-11-27-generation-policy-seed-recording-fix.md)。下文“1组执行偏离”的计数保留已发现问题的历史口径；CLUE/C³Bench协议与Dev门槛计数未因本次修复改变。

日期：2026-11-27。基线：`master / d5bcc588fcd33b1676d42a945732d92d01c4e0f0`。本次回答“哪些规则是项目自己再设定的”，不修改模型、训练、推理或评分实现；保留用户 `command.md` 修改及已有结果。

## 当前可以确认的数量

以12组命名 Benchmark 为分母：MMLU、CMMLU、ARC-Challenge、GSM8K、SQuAD v2、CLUE、CSCD-NS、LEMON、FCGEC、NaCGEC、C³Bench、Fùxì。CLUE九项合算一组，LEMON七域合算一组；验证/测试划分不重复算，不把P0诊断或Dev验收样本另算Benchmark。PPL不是一套固定题库，在此单列为标准NLL/PPL计算，不放入12组分母。

| 口径 | 已确认数量 | 名单/含义 |
|---|---:|---|
| 核心输入/候选/评分规则存在项目自主定义或内部重建 | 2组 | CLUE、C³Bench |
| 项目另设正式推理前的固定Dev准入门槛 | 6组 | CSCD-NS、LEMON、FCGEC、NaCGEC、C³Bench、Fùxì |
| 上述两类合并去重，含明确项目自设规则 | 7组 | 2+6−1；C³Bench同时属于两类 |
| 已确认执行偏离预期，但属于实现错误而非新评分协议 | 1组 | SQuAD的实际生成请求丢解码参数 |
| 再把该执行错误纳入需处理的名单，合并去重 | 8组 | 前述7组加SQuAD |

这几种数字不能互换。**若问“核心Benchmark评测协议有多少自主制定/重建”，答案是目前明确2组；若连额外准入规则也算“自己再设定的行为”，则明确7组。** SQuAD另计为1组实现偏差。数字表示已确认的集合，不等于其余每个预处理和评分细节都已经完成官方等价验证。

不将GPU、batch、缓存、随机种子设置、使用与训练一致的Chat Template、harness支持的few-shot组织方式以及常规生成预算，本身计为“自行发明Benchmark”。这些仍需记录并保证模型间可比；它们不自动构成新的题目、候选或评分定义。所有INS评测共用训练模板，因此不能把它当作某个特定Benchmark的原始论文协议已被完整复现。

## 两组核心自定义的直接证据

### CLUE：用了harness执行器，但九项任务定义由项目提供

`scripts/evaluation/lmeh/protocol.py::build_bundle` 对CLUE复制的是本仓库 `tasks/clue/`，不是从安装包取得对应任务定义。本地lm_eval 0.4.13安装包没有同名clue目录；该事实只用于确认当前来源，不声称任何版本harness均无CLUE支持。

直接可见的自主选择包括：

- TNEWS以 `news_story` 等英文类别代码作为候选，但中文Prompt不列出代码与中文语义对应关系。
- 其他分类任务的Prompt和标签verbalizer由本地函数定义；候选概率方法本身是通用方法，但这些具体输入/候选定义不能仅凭“通过harness运行”当作成熟框架已验收协议。
- CHID将多空文段逐空展开，当前空替换为“【待填成语】”、其他空替换为“【其他空缺】”，独立比较候选。
- CMRC的清理、NFKC规范化、混合分词和LCS F1由本地实现，没有直接调用官方评分脚本，尚未进行完整等价验证。
- CLUE五组汇总是本项目分组均值，阅读组混合C3 accuracy与CMRC F1；源码也注明不是官方CLUE总分。

据此计为一组项目自定义LLM协议。**这不代表九项全部错误，也不代表multiple-choice方法本身错误。** 需要P0-04/05逐项对齐成熟实现，而非把本地定义误称为harness原生协议。

主要代码：[CLUE构建](../scripts/evaluation/lmeh/protocol.py)、[Prompt/候选/评分](../scripts/evaluation/lmeh/tasks/clue/utils.py)。官方CLUE提供自己的任务和提交说明，见 [官方仓库](https://github.com/CLUEbenchmark/CLUE)。

### C³Bench：已有明确的内部重建标记

`ancient/metrics.py::c3_metrics` 明确返回 `official_code_equivalence=false` 和 `internal reconstruction`。自主补足的细节包括：NER按字符串实体集合计算micro F1、出处按书名分层前缀匹配、标点按位置/类型计数并要求正文字符保留。其含义可能影响分数，不能只因指标名称同为F1/accuracy就认定官方等价。

翻译使用常规SacreBLEU zh、分类accuracy本身也不是新发明；计入此组是因为整体协议含上述项目重建细节，不是声称五项都创造了新的指标。当前 [官方仓库README](https://github.com/SCUT-DLVCLab/C3bench) 只简述数据与论文，未提供本次能够直接完成等价核对的评分实现。

主要代码：[C³Bench评分](../scripts/evaluation/ancient/metrics.py)。

## 六组工程门槛：确为项目设置，但不是Benchmark评分公式

CSC、CGEC、古汉语正式 `all|infer` 前都会调用固定Dev验收。默认要求每任务正常停止及im_end结束率至少90%，截断/重复/异常率各不超过10%，并检查模板EOS监督、Adapter生效、Cache数值和生成状态。

这些阈值和“未过门槛不启动Benchmark”的流程由项目设置；它们不是CSCD-NS、LEMON、FCGEC、NaCGEC、C³Bench、Fùxì分别要求的正式评分规则。它们会影响能否开始正式推理，因此如果用户问的是所有额外行为，应单列而不能隐去。

它们没有在官方分数上额外乘系数或改写参考答案。`score`已有预测与只准备输入等路径不执行该推理前门槛。本次不判断门槛是否应保留，也不把历史“未授权自行加入”的责任归因于任何人；授权来源需另外核对历史请求。

主要代码：[调用门槛](../scripts/evaluation/common.sh)、[阈值](../scripts/train/downstream/dev_metrics.py)、[执行检查](../scripts/train/downstream/dev_check.py)。

## 其余任务应如何归类

| Benchmark | 当前主体来源/判定 | 本次不夸大的边界 |
|---|---|---|
| MMLU | 复用harness原始multiple-choice任务，原始参考实现也比较A/B/C/D概率 | Chat模板等运行选项要另标，不能说全部提示与原论文逐字一致 |
| CMMLU | 复用harness作者贡献的候选概率协议，替换CSV加载以适配依赖 | 数据加载适配不等于发明评分规则 |
| ARC-Challenge | 复用harness候选文本评分及acc_norm | 这是选定的LLM评测协议，不是ARC限定的唯一实现 |
| GSM8K | 复用harness Prompt、答案提取和评分；预算512 | 生成可靠性仍有问题，不等于评分协议是自创 |
| SQuAD v2 | 复用官方任务类/评分器，追加预算；实际解码字段传递有缺口 | 计为1组实现错误，不冒充主动设计的新评分规则 |
| CSCD-NS、LEMON | 主表为原始输出的常见句子级纠正P/R/F1，本地实现与分域汇总 | 辅助检测统计、清理、ChERRANT等额外结果需单列；官方脚本逐项等价尚未全验 |
| FCGEC | 主报字符级编辑F0.5，调用ChERRANT；保留多参考和EM | 操作还原、规范化、金标生成需继续做官方等价验证 |
| NaCGEC | THULAC+MaxMatch与ChERRANT的F0.5平均就是官方要求 | 不应把这个平均公式误算成项目发明；具体包装等价尚未全验 |
| Fùxì | 21项任务到metric映射与本地下载的上游evaluate.py完全相同；选择题提取、句子SacreBLEU zh、对联格式均有上游依据 | 裁判模型和Y/N解析、词牌重写实现、解码默认与预算等并非全部逐项等价，不能宣称完整官方复现 |

Fùxì本次用AST读取本地 `FUXI_TASKS` 与上游 `BenchmarkEvaluator.meta_table`：在 `lacc→judge, cacc→couplet, pacc→ci` 名称对应后，21项文件/任务/指标映射全部一致。在线核对上游utils：选择题正则及失败返回Z、句子SacreBLEU(tokenize=zh)、按分句字数检查对联，都有直接来源。因此不能把Fùxì仅因函数被移植到本地就整体算作自创协议。上游也有greedy分支；本项目统一greedy不同于其默认采样设置，需声明，但不是一种没有通用依据的新评测方式。

直接来源：[Fùxì上游evaluate.py](https://github.com/cubenlp/FuxiBench/blob/main/evaluate.py)、[上游utils.py](https://github.com/cubenlp/FuxiBench/blob/main/src/utils.py)、[NaCGEC官方评测规则](https://github.com/masr2000/NaCGEC#submission--evaluation)、[FCGEC官方介绍](https://github.com/xlxwalex/FCGEC#模型性能评测)。上游网页核对日期为本报告日期；线上最新文件与历史运行包的内容身份仍有区别。

## 验证与剩余工作

本次进行了当前源码只读核查、12组名单及集合计数、Fùxì的21项AST映射核对、官方主来源浏览。未执行模型推理、评分或官方等价回归。代码/数据/模型路径、最新结果缺失和采样审查的详细限制仍见 [全Benchmark采样审查](2026-11-27-all-benchmark-sampling-audit.md)。

此前先给“先统一SQuAD再补跑”的建议属于解决已观测解码问题；对于是否直接可作为论文正式协议，CLUE和C³Bench应先把上述自主规则处理清楚，再谈正式结果。其余任务不能仅凭本次没有发现新协议就标记全部验收通过。
