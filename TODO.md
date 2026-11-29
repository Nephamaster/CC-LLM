# **第二轮todo：CC-LLM 后续工作清单与实施优先级**

结合本轮 Base-INS、Shared-INS 的评测结果，以及此前关于指令微调、辅助任务和 Hierarchical-12L 的讨论，后续工作应分为五个阶段。

总体原则是：**先验证评测正确性，再定位能力退化的阶段，随后通过受控训练实验完成归因，最后开展模型架构优化。**

目前不建议直接重新进行大规模 CPT 或 General-SFT。

| 优先级 | 工作方向        | 核心目标                     |
| --- | ----------- | ------------------------ |
| P0  | 推理与评测正确性    | 确保当前实验结果可信               |
| P1  | 现有模型诊断      | 利用已有权重定位问题，避免重复训练        |
| P2  | 补充模型对照实验    | 分离 Char、CPT、PGCA、SFT 的影响 |
| P3  | 模型机制研究与架构优化 | 验证辅助任务及 Hierarchical-12L |
| P4  | 完整实验与论文结果   | 建立完整、可复现的研究证据链           |

# **P0：推理与评测正确性**

## **01. 定位生成异常的根因**

**目标：** 查明 GSM8K、CMRC2018、SQuAD v2 中大规模异常续写、重复输出和特殊字符生成的真实原因。

固定 Base-INS 和 Shared-INS 的实际评估 checkpoint，分别从三个 Benchmark 中选取代表性的异常样本，开展以下对照：

| 实验 | 推理框架                  | 输入协议                       |
| -- | --------------------- | -------------------------- |
| A  | lm-evaluation-harness | 当前 Benchmark Prompt        |
| B  | 原生 HF Generate        | 与 A 完全相同的 Prompt Token IDs |
| C  | ms-swift              | 与 A 相同的 Prompt Token IDs   |
| D  | ms-swift              | 普通指令对话格式                   |

记录完整 Prompt、原始生成 Token IDs、实际生效的 GenerationConfig、EOS ID、停止条件、生成长度和结束原因。

重点区分以下问题：

- 模型没有预测出结束符；
- 模型预测出结束符，但推理框架没有停止；
- 特定 Benchmark 的 Prompt 诱发异常续写；
- 不同推理框架的生成配置不一致；
- 模型本身的终止行为泛化不足。

**验收标准：** 将异常定位到具体的模型、模板、停止机制或推理实现，而不是仅凭生成结果认定 SFT 训练失败。

本项不需要重新训练模型。

## **02. 引入官方 Qwen3 指令模型作为评测正确性参考**

**目标：** 判断异常生成是否为 CC-LLM 训练路线特有的问题，还是当前评测框架存在共性问题。

引入官方 Qwen3-1.7B，使用非思考模式，在相同 Benchmark 样本上分别运行 Harness 和原生 HF 推理。

重点比较：

- GSM8K 的正常停止率与重复率；
- CMRC2018 的答案格式；
- SQuAD v2 的简短回答和不可回答判定；
- CLUE 的候选标签预测分布。

官方模型应使用其原生、正确的 Chat Template，不强制加载 CC-LLM 的训练模板。

该模型的主要作用是提供成熟指令模型的行为参考，而非作为严格受控的训练基线。

## **03. 核查 General-SFT 的实际训练与模型发布链路**

**目标：** 在不重新训练的前提下，确认本轮 Base-INS 和 Shared-INS 的指令微调过程是否正确。

检查本轮实际训练产物，而不是只检查当前仓库最新源码。

重点核查：

- 训练集编码后的 Assistant 监督标签；
- `<|im_end|>` 的有效监督覆盖率；
- 训练与推理 Assistant 前缀的一致性；
- General-SFT 的 Dev 生成验收结果；
- checkpoint 选优方式；
- LoRA 合并前后的 Logits 与生成一致性；
- 合并模型的 `generation_config.json`；
- 实际参与评估的模型是否为正确发布的 INS 模型。

同时进行 Teacher-Forcing 诊断，在参考答案末尾和实际异常续写开始前的位置，检查 EOS 概率、排名及 Top-K Token 分布。

特别检查 Base-INS 的 `魔龙令牌` 与 Shared-INS 的 `𫟦` 是否存在新旧词表映射上的关联。

**只有确认训练监督或模型权重存在问题后，才决定是否重新进行 General-SFT。**

2026-11-28本轮核查及约定收尾已完成：[验收结论](experiment/p0_03_closeout/analysis/v0/report.md)。发布权重内容和当前损失计入EOS核对通过；现有INS终止行为未通过，500步即复现，FP32也未恢复。特殊Token输出区分与冻结Embedding/LM head存在明确线索，精确权重/历史训练机制仍未知。停止自动追加诊断，不按原配置重训；后续修复与P0-06等任务分别立项。

后续明确授权的[EOS行/梯度专项](experiment/p0_03_token_rows/analysis/v0/report.md)已确认结构性根因：im_end与更小ID的im_start输出行完全相同且在原LoRA方案中冻结，主干LoRA无法使其原始logit分离。新增共享EOS行仅增加2048参数，初始输出不变并获得非零梯度；0次优化器更新，修复效果尚未验证。现已授权[Base小规模A/B修复验收](experiment/p0_03_eos_ab/README.md)，工具就绪、待学校执行，不原样全量重训。

Base A/B已执行并[分析](experiment/p0_03_eos_ab/analysis/v0/report.md)：同预算各100步，B正常停止14/16、末端EOS首选104/128，A均为0；方向有效但未达到预设门槛，仍有错误回答及2例循环。adapter值/FP32合并落盘通过，BF16验证存在训练后AMP与裸HF上下文混杂，需统一方法后复用现有adapter复评；不重训、不正式发布、不自动扩Shared。

按后续授权已完成AMP清理修复和学校[v1只读复评分析](experiment/p0_03_eos_ab/analysis/v1/report.md)：0次优化器更新，AMP重构/裸HF重载在实际模型上分别逐位一致，验证器问题闭环、roundtrip通过；48条新自由生成与v0逐Token相同，B仍14/16停止、104/128末端EOS，4项质量门槛失败。该轮收尾，无需再补精度实验；建议另行接入正式SFT训练/保存链路后开展完整修复版INS，当前B不正式发布、不自动续训或扩Shared。原run及失败记录保留。

2026-11-29按用户分步授权完成[正式General-SFT EOS接入](Checkpoint/2026-11-29-general-sft-eos-integration.md)：LoRA外仅增加一个输入/输出共享EOS行；保存逐值、恢复、FP32 safe_merge和发布dtype落盘重载检查接入，失败阻止正式指针更新。8项CPU小模型生命周期检查通过，包括PGCA级联、两进程DDP和专项LoRA-only兼容；真实1.7B/GPU及正式质量验收未执行。用户随后授权第二件导出Jinja对齐，见下一条；不自动训练。

第二件[General-SFT导出Jinja对齐](Checkpoint/2026-11-29-general-sft-jinja-export.md)已接入：只修改新导出副本，保留实际Swift训练协议；保存重载后核对完整渲染文本及固定案例/抽查Dev的各轮推理Prompt IDs，失败阻止正式指针更新。6项模板检查、9项EOS/导出生命周期回归通过；真实Base/Shared Tokenizer各18个正常/冻结Dev前缀逐ID一致。历史Assistant以换行开头时存在Swift分段与HF整段Tokenize差异，报告单列该限制；实际Dev前缀若不一致仍拒绝发布，不删换行或改训练。旧模型目录、Char/PGCA构建及CPT未改，真实模型外部生成质量未验收。

## **04. 调研并确定 CLUE 的正式 LLM 评测协议**

**目标：** 替换当前未经充分验证的自定义 CLUE 评测方式，尽可能复用成熟实现。

重点调研：

- CLUE 官方仓库、论文及提交规范；
- OpenCompass 中对应 CLUE 子任务的实现；
- 其他成熟 LLM 评测框架中的相关任务；
- CMRC2018 官方评分脚本。

逐项确定九个子任务的数据版本、数据划分、标签定义、Prompt、推理方式、答案提取及评分方法。

需要特别处理：

| 任务       | 当前疑点                |
| -------- | ------------------- |
| TNEWS    | 英文类别标签及严重固定类别预测     |
| IFLYTEK  | 大规模类别候选的定义与评分方式     |
| AFQMC    | 正负类别偏置              |
| CSL      | 两组模型全部预测同一类别        |
| WSC      | 指标提升可能主要来自标签偏置变化    |
| CHID     | 自定义逐空展开与原始成语填空协议的差异 |
| CMRC2018 | 自定义 F1 与官方实现的差异     |

不以提高 CC-LLM 分数为目标选择协议，也不自行创造缺少依据的评分规则。

如果成熟框架没有覆盖某个任务，才进行必要的适配，并明确记录其与官方协议的差异。

## **05. 完成 CLUE 评测代码整改与回归验证**

**目标：** 将第 04 项确定的协议真正落实到评测代码中。

优先保留现有 lm-evaluation-harness 基础设施，复用成熟的任务定义及评分实现，而非无必要地整体迁移评测框架。

使用小规模固定样本验证：

- 数据与官方标签映射正确；
- Prompt 构造正确；
- 候选答案及参考答案正确；
- Chat Template 正确；
- 评分结果与所复用实现一致。

同时增加类别预测分布、混淆矩阵、Macro-F1 等诊断指标，但不擅自替换 Benchmark 的正式指标。

完成后，用官方 Qwen3-1.7B、Base-INS、Shared-INS 重新评估 CLUE。

旧结果保留作为历史诊断记录，不与新协议结果混用。

## **06. 核查通用评测后端的一致性**

**目标：** 排除 Base/Char 使用 vLLM、PGCA 使用 HF 所造成的评测混杂因素。

分别对同一个模型使用可支持的不同后端，在固定输入上验证：

- 候选答案 Log-Likelihood；
- 候选答案排序；
- Greedy Generation；
- EOS 停止行为；
- 单样本与批量推理；
- Padding 及 KV Cache 行为。

如果无法建立不同后端之间的一致性，正式论文中的核心模型对照统一使用 HF 后端。

特别注意：PGCA 的独立音形 KV Cache 不能未经验证就交由 vLLM 处理。

## **07. 复核此前评测代码审查发现的问题**

**目标：** 确保此前发现的评测工程缺陷已经闭合，不因仓库后续迭代而遗漏。

| 检查项       | 验收要求                          |
| --------- | ----------------------------- |
| 预测结果复用    | 模型、数据、Adapter 和生成配置变化时不得复用旧预测 |
| Fùxì 裁判缓存 | 裁判结果与实际预测内容及裁判配置绑定            |
| NaCGEC    | Dev 本地评分，公开无标签 Test 仅提交       |
| FCGEC     | 保留官方 F0.5，F1 作为补充             |
| C³Bench   | 明确官方协议与自定义协议的区别               |
| 实验身份      | 固定源码、数据、模型、Tokenizer 和依赖版本    |
| 生成记录      | 保存真实停止原因、生成长度和原始预测            |

这些是此前已确定的整改事项，但不能假定当前版本仍未修复。应先核查最新源码，只处理尚未闭合的部分。

# **P1：利用现有模型进行低成本诊断**

这一阶段原则上不进行新的模型训练。

## **08. 开展 Shared-INS 的 PGCA On/Off 对照实验**

**目标：** 判断当前 Shared-INS 在实际推理中，PGCA 分支究竟提供了收益还是产生了干扰。

固定同一个 Shared-INS checkpoint，仅控制 PGCA 分支是否参与前向计算。

| 实验组 | 模型权重       | PGCA |
| --- | ---------- | ---- |
| A   | Shared-INS | On   |
| B   | Shared-INS | Off  |

优先评估 CMMLU、整改后的 CLUE、PPL/BPC，以及少量 CSC 样本。

重点观察：

- 关闭 PGCA 后，中文能力是否恢复；
- 不同学科对 PGCA 的依赖是否存在差异；
- PGCA 对正确答案条件概率的影响；
- PGCA 是否降低了部分样本的预测置信度。

如果关闭 PGCA 后 CMMLU 明显改善，说明当前音形分支在该任务上可能产生负面影响。

但这属于**推理时功能干预实验**，不能替代独立训练的 Char 对照组。

## **09. 开展各预训练阶段的通用能力评估**

**目标：** 判断 CMMLU 和 CLUE 的能力退化最早发生在哪个阶段。

利用所有能够获取的现有 checkpoint：

在每个阶段插入统一的能力评估，寻找首次出现明显退化的位置。

所有模型首先使用统一的原始补全评测协议：

```
apply_chat_template: false
fewshot_as_multiturn: false
```

重点评估 CMMLU、MMLU、CLUE 选择题及 PPL/BPC。

不要在比较 CPT 和 INS 时同时改变权重与 Prompt 格式，否则无法确定性能变化来自哪一项。

最终形成完整的能力变化曲线，定位词表迁移、Phase1、Phase2-A、Phase2-B 和 General-SFT 各自的影响。

## **10. 开展 General-SFT 前后的能力保持分析**

**目标：** 单独判断通用指令微调是否导致了知识或语言理解能力退化。

分别进行：

```
Base        vs Base-INS
Shared-CPT  vs Shared-INS
```

后续取得 Char 路线权重后，再补充对应比较。

采用两种评测口径：

- 相同原始补全协议：衡量 SFT 前后的基础能力变化；
- SFT 后的 Chat 协议：衡量实际指令执行能力。

如果保存了多个 General-SFT checkpoint，还应评估不同训练进度的 CMMLU 表现。

由此判断是否存在过度微调、中文知识遗忘或数据分布偏移。

## **11. 审查 Phase1、Phase2 与 General-SFT 的训练数据**

**目标：** 寻找可能造成中文能力退化的数据因素。

Phase1 重点检查新增汉字的训练覆盖率、频次分布及中低频汉字的语义适配情况。

Phase2 重点检查中文语料的领域分布、实际有效 Token 数、数据质量、繁简体比例、古汉语比例、长尾字符覆盖和数据重复情况。

General-SFT 重点检查 COIG-CQIA 与 Tulu 3 的实际混合比例、中英文监督 Token 比例，以及数学、代码、知识问答等任务的分布。

同时核查 CMMLU、CLUE 及其他 Benchmark 的数据污染情况。

这项工作主要提供归因线索。数据分布异常本身不等于已经证明它造成了模型能力退化。

# **P2：补充受控模型训练实验**

这是定位 CC-LLM 中文能力退化的核心训练阶段。

## **12. 训练 Char-INS**

**优先级：最高。**

从刚构建完成的 Char 模型直接进行 General-SFT，不执行 Phase1 和 Phase2。

```
Qwen3-Base → Char → General-SFT → Char-INS
```

与 Base-INS 使用相同的指令数据、训练轮次、模板及 checkpoint 选优协议。

核心比较：

\\[ \mathrm{Char\\!-\\!INS} \quad vs\quad \mathrm{Base\\!-\\!INS} \\]

目的是判断字符级 Tokenizer 重构及 Embedding/LM Head 迁移，是否已经引入中文能力退化。

该实验只需要额外执行一次 General-SFT，成本相对较低。

## **13. 训练 Char-ALIGN-INS**

**目标：** 验证 Phase1 是否能够恢复字符级词表改造造成的能力损失。

```
Qwen3-Base → Char → Phase1 → General-SFT
```

核心比较：

\\[ \mathrm{Char\\!-\\!ALIGN\\!-\\!INS} \quad vs\quad \mathrm{Char\\!-\\!INS} \\]

由于现有 PGCA-ALIGN 在 Phase1 中关闭并冻结了音形分支，可以优先尝试从其 checkpoint 提取标准 Char 主干，避免重复执行 Phase1。

但提取后的模型必须通过权重完整性、Tokenizer、Logits 等价性验证。

若无法保证等价，再独立训练 Char-ALIGN。

## **14. 训练 Char-ALIGN-CPT-INS**

**这是整个 CC-LLM 研究中最重要的架构对照实验之一。**

```
Qwen3-Base
    ↓
Char
    ↓
Phase1
    ↓
Phase2：纯 CLM
    ↓
General-SFT
    ↓
Char-CPT-INS
```

全程不引入 PGCA、因果音形编码器和音形辅助任务。

该实验能够回答两个问题：

| 比较对象                           | 研究问题                |
| ------------------------------ | ------------------- |
| Char-CPT-INS vs Char-ALIGN-INS | Phase2 是否造成能力退化     |
| Shared-INS vs Char-CPT-INS     | PGCA 及其训练方案是否提供额外收益 |

Char 与 Shared 应尽可能使用相同的预训练语料、样本顺序、有效监督预算和 General-SFT 数据。

由于现有 Phase2-A/B 与 Char-CPT 的优化过程不同，这组比较衡量的是完整音形增强方案的综合收益，后续仍需进一步消融。

## **15. 训练 Char-PGCA-INS**

**目标：** 判断 PGCA 是否必须经过专门的继续预训练才能发挥作用。

```
Qwen3-Base → Char → 初始 PGCA → General-SFT
```

不执行 Phase1、Phase2-A 和 Phase2-B。

核心比较：

\\[ \mathrm{Char\\!-\\!PGCA\\!-\\!INS} \quad vs\quad \mathrm{Char\\!-\\!INS} \\]

该实验研究直接通过 SFT 适配新增 PGCA 分支的可行性。

需要检查 PGCA 零初始化后的输出投影是否真正更新，以及音形分支中的可训练参数是否能够充分获得梯度。

这一项的诊断价值低于 Char-CPT-INS，但训练成本较低，可以根据 GPU 资源提前并行执行。

## **16. 训练 Base-CPT-INS**

**目标：** 排除额外继续预训练数据和训练预算所产生的混杂影响。

```
Qwen3-Base
    ↓
同源 Phase1/Phase2 语料的纯 CLM
    ↓
General-SFT
    ↓
Base-CPT-INS
```

保留原始 Qwen3 Tokenizer 与模型结构。

主要比较：

| 比较                           | 研究意义            |
| ---------------------------- | --------------- |
| Base-CPT-INS vs Base-INS     | 单纯增加 CPT 的收益或损失 |
| Char-CPT-INS vs Base-CPT-INS | 字符级改造的额外影响      |
| Shared-INS vs Base-CPT-INS   | 完整 CC-LLM 的综合效果 |

由于 Tokenizer 不同，应优先控制原始语料曝光量，同时报告实际 Token 数、训练步数和计算成本。

该实验成本较高，但对于论文中的因果归因非常重要。

## **17. 形成完整的模型对照矩阵**

最终退化归因实验矩阵

| 模型                    | Char | PGCA | P1 | P2 |
| --------------------- | ---- | ---- | -- | -- |
| Base-INS<br>已有模型      |      |      |    |    |
| Char-INS<br>待补充       |      |      |    |    |
| Char-ALIGN-INS<br>待补充 |      |      |    |    |
| Char-CPT-INS<br>待补充   |      |      |    |    |
| Char-PGCA-INS<br>待补充  |      |      |    |    |
| Shared-INS<br>已有模型    |      |      |    |    |
| Base-CPT-INS<br>待补充   |      |      |    |    |

所有模型均进行统一 General-SFT。P1、P2 分别表示 Phase1 和 Phase2；Base-CPT 的两个阶段使用对应语料进行标准 CLM，而不是字符级适配。

这七个模型构成当前最重要的能力退化归因矩阵。

训练完成后，优先执行 CMMLU、CLUE、MMLU 和 PPL/BPC，不必立即为每一个诊断模型运行全部专项任务。

# **P3：PGCA 机制研究与架构优化**

在确认评测体系可靠，并基本定位中文能力退化原因后，进入模型结构研究。

## **18. 评估现有音形辅助任务的实际价值**

**目标：** 判断字音和字形辅助损失是否真正帮助主干与 PGCA 学习，而不是主要训练了末端分类器。

首先利用现有模型开展梯度诊断，分别计算：

- CLM Loss 对主干和音形分支的梯度；
- Phonetic Loss 的梯度；
- Glyph Loss 的梯度；
- 实际加权辅助梯度与 CLM 梯度的范数比例；
- 不同任务梯度之间的余弦相似度。

梯度诊断完成后，执行独立训练消融：

| 实验组          | PGCA | 辅助任务 |
| ------------ | ---- | ---- |
| Shared-Aux   | 开启   | 开启   |
| Shared-NoAux | 开启   | 关闭   |

其他模型配置、数据和训练预算保持一致。

最终根据语言建模与下游任务收益判断辅助任务是否应继续保留，而不是根据辅助分类准确率判断。

## **19. 验证 PGCA Cross-Attention 的功能性贡献**

**目标：** 判断模型是否真正利用了音形信息，以及 Cross-Attention 的学习行为是否有效。

在固定 checkpoint 上开展：

| 实验                | 研究问题           |
| ----------------- | -------------- |
| Normal PGCA       | 正常功能基线         |
| PGCA Off          | 模型是否依赖音形分支     |
| Uniform Attention | 学习到的注意力分配是否有价值 |
| Phonetic Only     | 字音信息的独立贡献      |
| Glyph Only        | 字形信息的独立贡献      |

重点记录各层 PGCA 输出范数、候选注意力分布、音形模态权重及正确答案 NLL 变化。

需要区分训练后干预与独立训练消融，不能将推理时屏蔽某类特征直接解释为该类特征在训练中没有价值。

## **20. 验证 Hierarchical-12L 的工程实现**

**目标：** 确保已经提出的三级级联因果编码器改造能够正确训练和推理。

目标结构：

以 PGCA 位于第 9–16 层为例。三个四层编码器依次处理前一级的输出。

重点验收三个编码器的串联关系、Memory 路由、梯度传播、冻结策略、独立 KV Cache、旧模型兼容及 checkpoint 迁移前后的 Logits 一致性。

此前已经为 Codex 制定了完整改造提示词。本阶段首先核查实际实现状态并补齐验证，不默认需要重新改造。

## **21. 开展 Hierarchical-12L 架构对照实验**

**目标：** 判断不同深度的 PGCA 是否确实需要不同层次的音形 Memory。

| 模型               | 编码器       | Memory 使用方式   |
| ---------------- | --------- | ------------- |
| Shared-4L        | 单个四层编码器   | 所有 PGCA 使用 M1 |
| Shared-12L       | 三个四层编码器级联 | 所有 PGCA 使用 M3 |
| Hierarchical-12L | 三个四层编码器级联 | 分层使用 M1、M2、M3 |

其中最重要的比较是 Shared-12L 与 Hierarchical-12L，因为两者具有相同的编码器结构和参数量，主要区别是 Memory 路由策略。

优先从同一个已有 checkpoint 出发，通过恒等残差初始化开展短程继续训练对照。

同步记录模型参数量、训练吞吐、推理吞吐、峰值显存及 Cache 开销。

如果短程实验表现出稳定收益，再开展正式 CPT，不直接投入完整 10B Token 训练。

## **22. 开展 PGCA 插入位置消融**

**目标：** 判断 PGCA 集中分布在主干中间层是否合理。

在 PGCA 层数及其他配置相同的条件下，比较：

- 中间层集中插入；
- 浅、中、深层分散插入；
- 不同相对深度的连续区域插入。

这一实验应与 Hierarchical-12L 区分开来。

前者研究 PGCA 在主干中的位置，后者研究音形 Memory 的编码深度和消费方式。

不要同时修改多个变量，否则难以判断收益来源。

本项优先级低于辅助任务消融和 Hierarchical-12L 对照，可根据前述实验结果决定是否投入完整训练。

# **P4：正式实验与论文结果**

## **23. 确定最终模型架构与训练方案**

根据前面的退化归因、辅助任务消融和 Hierarchical-12L 实验，确定最终采用的：

- 字符级 Tokenizer 与迁移策略；
- PGCA 插入层位置及数量；
- 音形上下文编码器结构；
- 辅助任务及其损失权重；
- CPT 阶段划分；
- General-SFT 训练方案。

在架构确定前，不进行没有明确研究目的的大规模重复训练。

## **24. 完成正式通用能力评估**

对最终选定的 Base、Char、Shared、Hierarchical 等模型开展完整通用评估。

区分两个独立阶段：

| 阶段     | 评估协议                    |
| ------ | ----------------------- |
| CPT 模型 | 原始文本补全，关闭 Chat Template |
| INS 模型 | 与训练一致的 Chat Template    |

正式评估覆盖 PPL/BPC/BPB、MMLU、CMMLU、ARC-Challenge、GSM8K、SQuAD v2 和整改后的 CLUE。

生成式任务必须同时报告任务分数与生成可靠性指标。

## **25. 完成专项任务训练与评估**

从选定的各路线 INS 模型出发，使用统一数据及训练协议分别执行 CSC、CGEC、Ancient 专项 LoRA。

重点评估：

| 研究方向     | Benchmark     |
| -------- | ------------- |
| 中文拼写纠错   | CSCD-NS、LEMON |
| 中文语法纠错   | FCGEC、NaCGEC  |
| 古汉语理解与生成 | C³Bench、Fùxì  |

这是 CC-LLM 最核心的应用价值验证。

通用中文知识能力的变化需要关注，但最终仍要判断显式音形特征能否在直接相关的中文任务中产生稳定收益。

## **26. 完成实验统计、归档与论文分析**

统一整理：

- 模型结构与参数量；
- 数据构成及实际训练 Token；
- 各训练阶段的能力变化；
- 主实验结果；
- 架构与训练消融结果；
- PGCA 功能性诊断；
- 生成可靠性；
- 训练与推理成本；
- 统计显著性及不同随机种子的稳定性。

最终论文需要区分实际观测结果、机制分析证据与尚未验证的研究假设。

## 2026-11-11 实施进度（第一轮TODO）

| 任务 | 当前状态 |
| --- | --- |
| 1 General-SFT | 已新增独立入口，总入口已接入三条路线；LoRA → 完整模型合并。 |
| 2 指令数据 | COIG/Tulu 原始 JSONL 已放入约定的 raw 子目录，已适配嵌套 metadata；清洗、去重、混合及去污染代码已具备，尚未执行正式数据构建。 |
| 3 模板/EOS | 复用 Qwen3 非思考 Swift 模板；逐条检查各轮 Assistant EOS 和最后一轮 Prompt IDs；合并模型配置停止 Token。 |
| 4 生成验收 | 保存时轻量检查；最终按有限 Dev loss 排序并要求完整生成验收，合并后复验，无合格者不发布。 |
| 5 专项接续 | 新主线默认从 M-INS 完整权重开始，三项各训独立 LoRA；显式旧模型输入仍可用于单独对照。 |
| 6 Base/Instruct 协议 | 已显式区分；默认 Instruct，非思考模板，few-shot 固定为多轮，报告记录模式。 |
| 7 实际 Prompt/停止 | 每个 Instruct Prompt 核对 Token IDs，保留 Prompt 样例和停止配置；真实 Qwen Tokenizer + 小模型已跑通 harness 选择题和生成题。六套完整正式基准及 GPU/vLLM 尚未验收。 |
| 8 NaCGEC | 默认 Dev 评分/Test 提交导出；显式公开 Test gold 要与官方输入逐条匹配，旧隐式 gold 输入在推理/评分前拒绝。 |
| 9 CGEC 评分 | 主指标改为 F0.5；NaCGEC 双评分器平均。另修复 MaxMatch 金标编辑逆序造成漏计；官方完整排行榜等价性仍未证明。 |
| 10 C³Bench | 保持内部重建并明确非官方等价标记；官方仓库当前只提供数据/简短说明，NER/出处/标点等价性仍待证据。 |
| 11 专项生成 | 已按任务配置预算；CSC 主报完整原始输出，清理结果为补充；三项均报告停止/截断/重复率。 |

首轮规模已确定为约 15 万条高质量样本池（默认约 14.7 万训练、3000 验证），每 Epoch 完整输入预计 0.12–0.23B Token，训练 1–2 Epoch，默认 1。完整输入与 Assistant 有效监督 Token 分开统计，预计范围不作为硬门槛。

数据就绪后仍需完成：正式混合比例与质量抽检、全量去污染、三路共同可用样本和实际监督 token 对齐、真实规模 General-SFT/专项训练，以及 GPU/vLLM/全量 benchmark 验收。`SUPERVISED_TOKENS=0` 表示保留全部样本视图，Epoch 独立配置；可选监督预算按每 Epoch 生效，完整对话选择可能略超目标，报告保留超额及真实训练计数。

代码、数据目录和命令见 [General-SFT](scripts/train/instruction/README.md)。本轮核对与验证边界见 [实施记录](Checkpoint/2026-11-11-general-sft-and-evaluation.md)。
