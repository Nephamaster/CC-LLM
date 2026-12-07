# P0-03：标签重编码未见缺陷，发布模型的EOS选择仍异常，Cache路径也未通过一致性

分析日期：2026-11-27。本地源码基线 `master / 1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05`。证据固定为学校服务器 [runs/v0](../../runs/v0/summary.md)，本次只做离线分析，没有重新加载真实权重、运行GPU或修改原始结果。分析前已有 `.gitignore`、`command.md` 修改，本次保留。

## 结论

**原训练视图在匹配ms-swift版本的环境中，经重新编码和真实collator，全量检查未发现EOS漏监督、错误目标值、非Assistant监督泄漏或训练/推理前缀错位。** Base训练视图109,533个Assistant结束符、Shared109,278个，均100%有效监督；各自Dev也全部通过。不是历史encoded缓存的直接读取，但相比只查源码/总池，已显著缩小“当前保存合同下系统性屏蔽EOS”的可能性。[1][2]

**当前两份合并INS模型在所测答案末端没有优先选择EOS，这个现象在Cache关闭后仍存在。** 每模型28个观察位置，分别用整段无Cache与prefill+逐Token Cache前向，两种路径均没有一次让im_end或endoftext成为argmax。实际原训练Dev前10条也如此，且在一条已完成的数学参考末端，Base最高分Token为“魔龙令牌”，Shared为“𫟦”。这说明异常片段是LM head实际偏好的普通Token，不能仅归因于生成后处理。[1][3]

**Cache不能判为完全正常。** 全词表数值比较仅Base 1/28、Shared 1/28通过当前BF16容差，且有4个位置改变argmax；主干与音形Cache长度均正常。Base SQuAD/0的HF Cache Off完整256 Token恰好等于此前vLLM输出，而Cache On等于此前HF输出，这是原后端分歧的重要路径线索。同时，Cache Off没有让任一代表题产生EOS，因此Cache差异不足以单独解释所有终止异常。[1][4]

**尚不能认定SFT训练失败或决定重训。** 当前直接证实的是发布模型在这些输入上的结束符分布和路径差异；原训练优化是否生效、LoRA合并/发布是否一致、推理环境变化，以及数据内容质量仍需分开判断。下一步优先比较“原训练基座/CPT+原INS adapter”和当前合并INS的logits/EOS/生成，再决定是否调查优化/选模或环境；保留本轮，不需原样重跑全部标签扫描。

## 收集完整性与环境

四阶段均complete：Base/Shared全量Train/Dev标签重建、各28个EOS/Cache点、各3题Cache On/Off自由生成。共56个位置、112份前向分布、6对/12条自由生成序列。完成只表示数据收集结束，不表示模型、Cache或完整P0-03验收通过。

| 用途 | 环境 |
|---|---|
| 标签 | Python3.12.9；Torch2.11.0+cu128；Transformers5.19.0；ms-swift4.6.0；CPU、CUDA_VISIBLE_DEVICES为空 |
| 概率/Cache | Python3.12.9；Torch2.14.0+cu130；Transformers5.20.2；ms-swift4.6.1；RTX A6000、物理GPU1、BF16 |

两份训练args记录的ms-swift均为4.6.0，与本次标签解释器一致。tokenizers均为0.23.3。模型阶段读取两份固定完整INS：Base `benchmark-checkpoint-1641`、Shared `benchmark-checkpoint-1000`。Shared实际为PGCA Shared，分支开启；不是BAAI正在训练的级联模型。模型载入没有记录unexpected checkpoint keys，生成配置包含各自im_end和endoftext。

服务器Git身份不可用；版本号相同不代表历史源码逐字相同，固定路径也不是权重内容身份。标签使用训练环境、概率使用评估环境，因此本轮没有检验同一权重在这两个推理环境中的数值一致性。

## 训练标签：全量重建通过，历史实际训练仍有边界

| 模型/输入 | 对话行数 | 有效监督Assistant EOS / 应有EOS | 有效next-token目标数 | 前缀错位/错值/泄漏/Collator变化 |
|---|---:|---:|---:|---|
| Base Train | 104,968 | 109,533 / 109,533 | 55,598,759 | 均0 |
| Base Dev | 2,134 | 2,255 / 2,255 | 1,151,795 | 均0 |
| Shared Train | 104,754 | 109,278 / 109,278 | 68,449,368 | 均0 |
| Shared Dev | 2,129 | 2,250 / 2,250 | 1,424,863 | 均0 |

分母是各实际视图内可用行的Assistant消息数，不是对话行数。EOS必须在正确Assistant位置、label等于自身、且loss scale有效；不是检查labels最后一位。原Tokenizer与参与评估模型的vocab映射均一致，两模型所有Train/Dev行均完成前缀检查，未发生Collator标签变化。

Base完整训练args定位到 `adapters/v0-20261125-151151/checkpoint-1641/args.json`，其视图为 `inputs/v0/{train,dev}.jsonl`，原训练模型位于学校数据盘Qwen3-1.7B-Base目录。Shared定位到 `adapters/v1-20261124-195245/checkpoint-1000/args.json`，使用 `inputs/v1` 和对应CPT/joint/checkpoint-1000。没有用本地总指令池替代这些视图。

**这仍是重编码证据。** 本轮没有传入历史encoded缓存；不能证明训练当时Trainer实际消费、loss应用、优化器更新和合并产物与重建结果完全相同。分母也不是选中checkpoint实际已经训练过的EOS数量。两个checkpoint训练进度不同；Tokenizer和长度过滤后有效目标数不同，不能由上表直接推断谁训练更多或哪项造成能力差异。[2]

标签存在EOS与当前权重会选择EOS是两件事。此结果支持降低“简单漏标/全局mask错误”的排查优先级，不能替代训练生效、选模或合并一致性检查。

## EOS分布：有具体末端证据，但不能把所有gold_end都当唯一合法停止点

每模型9个Benchmark参考末端、9个已观察片段边界、10个原Dev参考末端。以无Cache路径的im_end为例：

| 模型/位置 | 数量 | im_end概率范围 | 排名范围 | 两种EOS任一成为argmax |
|---|---:|---:|---:|---:|
| Base Benchmark参考末端 | 9 | 2.38e-4～4.09e-4 | 18～121 | 0/9 |
| Shared Benchmark参考末端 | 9 | 1.14e-4～5.09e-4 | 20～246 | 0/9 |
| Base原Dev参考末端 | 10 | 4.43e-14～4.11e-4 | 21～146,240 | 0/10 |
| Shared原Dev参考末端 | 10 | 1.64e-14～5.12e-4 | 20～149,720 | 0/10 |

以上概率为0～1数值，4e-4约为0.04%，不是0.0004%。rank为1+严格更高logit的Token数，并列最大值可能共享rank1，实际argmax另行记录。完整分组/Cache路径数值在audit.json。

Benchmark短参考可能省略句号，模型在gold_end先补标点不必然是错误。例如SQuAD“France”后首选句号有合理性。所以本结论同时依赖观察边界、真正带EOS监督的Dev末端和自由生成结果，不仅依赖短金标末尾的低EOS。

### 异常片段在完整参考末端也成为最高分Token

| 模型/位置，无Cache | im_end概率/排名 | 异常Token概率/排名 |
|---|---|---|
| Base GSM8K/0观察边界 | 0.04072%，第29 | 魔龙令牌：0.07608%，第1 |
| Shared GSM8K/0观察边界 | 0.05076%，第24 | 𫟦：0.07862%，第1 |
| Base Dev/4参考末端 | 0.04109%，第21 | 魔龙令牌：0.06169%，第1 |
| Shared Dev/4参考末端 | 0.05121%，第20 | 𫟦：0.07452%，第1 |

Dev/4的参考已经给出最终数字并以“I hope it is correct.”结束；服务器端点解码与本地总池同条内容一致。模型即使看到完整参考答案末端，仍偏向异常片段，说明症状不只发生在Benchmark Prompt或自由生成累积偏离之后。此处Base magic是单Token115984，Shared rare是单Token107046；多Token片段的首Token概率在其他记录中仍只按首Token解释。

Shared实测映射文件将𫟦对应到旧ID123531，Base魔龙令牌为115984，二者不同，也不是EOS旧ID。映射文件不支持“同一旧EOS行被映射成两种片段”的解释；**没有比较实际embedding/LM-head权重行，不能据此排除权重迁移或合并问题。**

### 一个必须单列的数据内容问题

Dev/3参考在未闭合LaTeX公式末尾的反斜线处结束；两个模型最高分Token均为 `]\n\n`，概率约0.72/0.75，而im_end极低。该服务器参考与本地总池第3条内容完全一致，且该行长度远低于4096，没有证据说明是本次探针裁短了答案。[5]

这说明**标签结构正确不等于参考内容完整**。不能把该条约1e-14的EOS概率当作一般完整回答的代表，或借此夸大模型停止失败程度。当前仅确认这一例，未估计全量残缺答案比例，也未证明它造成了整个模型的EOS问题。应在训练数据内容审计中保留该例。

## Cache：长度正确，数值一致性未过，不能当作已排除

| 模型 | 位置数 | 全词表isclose通过 | argmax相同 | 最大绝对误差 |
|---|---:|---:|---:|---:|
| Base | 28 | 1/28 | 25/28 | 0.46875 |
| Shared | 28 | 1/28 | 27/28 | 0.395996 |
| 合计 | 56 | 2/56 | 52/56 | 不合并不同模型误差为统一指标 |

阈值仍为BF16 atol=0.1、rtol=0.02，逐元素检查全词表；不能仅以max error是否超过0.1解释结果。所有prefill/逐Token Cache长度满足完整前缀长度，Shared独立feature cache也正确增长。长度正确不代表内容或数值等价，Base也大量失败，不能将现象仅归因于PGCA。

四个argmax改变的位置：Base GSM8K/19观察边界、Base GSM8K/40金标末端、Base SQuAD/0观察边界，及Shared Dev/4。保存的竞争Token在两路BF16结果中形成并列或相邻数值级竞争，例如Base SQuAD/0：

| Token | 无Cache logit | Cache logit |
|---|---:|---:|
| 576：` The` | 7.84375 | 7.8125 |
| 20317：` Norm` | 7.84375 | 7.875 |

无Cache两者并列，argmax选择ID576；Cache路径ID20317更高。这个现象可以解释该前缀为何分叉，但没有FP32/同内核参考，不能定性为哪个实现错误，也不能通过放宽容差标为通过。[1][3]

原HF冻结轨迹的九个观察边界，Cache路径两模型均9/9重放相同下一Token；无Cache为Base7/9、Shared9/9。这提供了当前原生Cache路径与旧HF记录的局部重放证据，不是完整权重身份证明。

## 自由生成：关闭Cache没有恢复EOS结束

三个代表题，各模型各做On/Off，共6对。预算均足够覆盖参考长度；不是全部九题的自由生成回归。

| 模型/样本 | Cache On / Off长度 | Token完全一致 | 停止情况 |
|---|---:|---|---|
| Base GSM8K/0 | 512 / 512 | 是 | 均length、重复、无EOS |
| Base CMRC/0 | 7 / 7 | 是 | 均换行截停，无关尾缀仍在、无EOS |
| Base SQuAD/0 | 256 / 256 | 否 | 均length、无EOS；重复标记不同 |
| Shared GSM8K/0 | 512 / 512 | 否 | 均length、重复、无EOS |
| Shared CMRC/0 | 64 / 64 | 是 | 均length、重复、无EOS |
| Shared SQuAD/0 | 256 / 113 | 否 | On为length；Off因换行停止，仍无EOS |

12条序列中9条length、3条字符串停止、0条EOS结束。Shared SQuAD Off的短停不能判作EOS恢复：它在长介绍后追加了新的无关汉字，再生成换行。

### Base SQuAD/0将P0-06的一例进一步联系到前向路径

本次该位置的 `prefix_ids+continuation_ids` 与P0-06冻结的共同前缀逐ID相同；无Cache argmax=576，Cache argmax=20317，正是原vLLM/HF的分歧Token。不仅首Token，本次无Cache生成的**完整256 Token与原vLLM A/v2完全一致**；Cache On完整输出与原HF B/v0完全一致。[1][4][6]

因此至少这一例不需要诉诸“不同Prompt”或“采样未统一”才能重现分叉，HF自身的Cache/整段前向路径切换已经能观察到相同结果。**不意味着vLLM内部关闭了Cache，也没有证明其他四例同根因。** 五例原始冻结材料保持不变，后续P0-06仍需同前缀logits与FP32/内核/同卡条件控制。

## 下一步：先区分权重发布与训练实效，保留Cache数值问题

1. 在同一评估环境、相同前缀上，对比“原训练基座/CPT + 本轮INS adapter”与现有合并INS。优先选Dev/4及GSM8K/0观察边界，比较EOS/异常Token logits、分布及生成，再做完整合并前后检查。若只有合并模型异常，优先修发布/合并；若两者一致，继续看原训练实效、选模及数据末端质量。
2. 对相同合并权重在原训练推理环境复核同前缀，或以FP32/同内核作数值对照。当前概率在评估环境5.20.2/Torch2.14测量，训练环境为5.19.0/Torch2.11，本轮未隔离环境变化。不要一边换权重一边换环境再做单因归因。
3. P0-06保留全部五例，本轮已取得SQuAD/0的直接关联证据。正式核心模型对照继续控制后端和推理协议；不能把本次数值不通过当作通过，也不能因长度正常就删除问题。
4. 内容审计保留Dev/3残缺参考，但未证明全量频率或因果影响。历史encoded缓存和真实训练消费/优化状态仍未直接读取，不能宣称“历史标签绝对没问题”。

本轮不建议重复全量扫描或直接重训，不需要把完整权重下载到本地。上述比较应在学校服务器使用已存在的原基座/CPT、对应INS adapter和合并模型执行，保留当前产物，待后续任务授权实施。

## 复核与来源

本地复核四个阶段状态、四份标签分母/覆盖率/零错误计数、56点概率与log-prob/logit归一化一致性、112份分布的Top-K、所有Cache长度、误差界、12条生成及停止事件、与P0-01/P0-06的逐Token身份。原始全词表logits未保存，因此isclose/RMS等全向量计算仍依据服务器worker，本地只核对统计及已存logit差异的边界，没有冒充重新执行GPU。

```bash
PYTHONDONTWRITEBYTECODE=1 python -B \
  experiment/p0_03_eos/analysis/v0/analyze.py
```

1. [核算audit.json](audit.json)、[复核脚本](analyze.py)。cohorts记录每组概率与排名，argmax_mismatches保留竞争值，generations保留旧结果身份比较。
2. [Base labels.json](../../runs/v0/base/labels/labels.json)、[Shared labels.json](../../runs/v0/shared/labels/labels.json)及各labels目录的samples/endpoints。全量原视图未下载，本地没有再次重编码104k行；统计来自服务器全量扫描报告。
3. [Base eos.jsonl](../../runs/v0/base/probe/eos.jsonl)、[Shared eos.jsonl](../../runs/v0/shared/probe/eos.jsonl)、[Base元数据](../../runs/v0/base/probe/model.json)、[Shared元数据](../../runs/v0/shared/probe/model.json)。
4. [Base Cache生成](../../runs/v0/base/probe/generation.jsonl)、[Shared Cache生成](../../runs/v0/shared/probe/generation.jsonl)。
5. [参考内容抽查](reference_content_review.json)：Dev/3与Dev/4的末端和本地总池对应，确认不是新采集时截断；没有据两条估计缺陷比例。
6. [P0-06冻结输入](../../../p0_06_backend/cases.jsonl)、[P0-01 Base-vLLM A/v2](../../../p0_01_generation/runs/v0/base/A/v2/generations.jsonl)、[Base-HF B/v0](../../../p0_01_generation/runs/v0/base/B/v0/generations.jsonl)。
