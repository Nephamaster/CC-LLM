# P0-01：Base/Shared 生成异常分析

> 本报告固定保留首轮七组 v0 的历史分析。Base-A/v1 已补齐，当前有效结论见 [补跑分析 v1](../v1/report.md)，包括新发现的 SQuAD 解码策略不一致；下文的“Base-A 待补跑”等状态已被新版取代。

分析日期：2026-11-27。对象：[runs/v0](../../runs/v0/summary.md)。本地源码基线：`master / 575f782efef117d60447bf1623e870569227a65a`。

## 结论

**本轮将问题收窄为：这两份 INS 模型在已测 HF 生成路径上，没有在回答结束后选中 EOS，而是继续生成无关内容、重复片段或长解释。** 63 条已完成记录的原始生成 IDs 均不含 `im_end` 或 `endoftext`，实际 EOS 配置和停止条件却包含两者。因此，这些记录不属于“已经生成 EOS，但框架忽略了 EOS”。其中 53 条达到长度上限，另 10 条 CMRC 被换行停止串截住。[1]

相同输入下，Base 的原生 HF/Swift 为 9/9 条逐 Token 一致；Shared 的 Harness-HF/原生 HF/Swift 也为 9/9 条一致。普通对话输入下，两模型各 9/9 条仍无 EOS、全部达到长度上限。**换框架或去掉 Benchmark 外壳，都没有在本轮样本上恢复终止行为。** 这支持继续审查实际权重、General-SFT 与发布链路，但尚不能确认“SFT 标签错误”或“SFT 训练失败”，也未排除共同的 HF/Cache 路径问题。[1][2]

**P0-01 已获得主要机制证据，完整验收仍未闭环。** Base-A 的 vLLM 引擎因显存预留检查失败，0/9 条执行，缺少本轮 Base 同权重 HF/vLLM 对照。Base 三条 SQuAD 的历史特殊字符尾缀也未被本轮 HF 原样复现。后续应补齐 Base-A，并优先执行 P0-03 的答案末端 EOS、实际标签及合并一致性核查；P0-02 官方指令模型可并行提供行为参照。当前结果不足以决定重训。[1][3]

## 当前研究目标与两台服务器的关系

CC-LLM 的核心研究问题是：字符级中文语义表示结合显式音形信息，能否在中文拼写纠错、语法纠错和古汉语任务上提供稳定收益，同时保持通用能力。源码分为词表与 embedding 迁移、音形特征与 PGCA 模型、分阶段训练、General-SFT/专项 LoRA、通用及专项评估。`README.md` 给出当前执行入口，`pipeline.md` 给出研究方案；当前阶段优先级以 `TODO.md` 第二轮清单为准。[4]

本地已有 Base-INS/Shared-INS 的历史评估引出了两个独立问题：生成终止异常，以及中文多学科/分类任务的能力变化。P0-01 处理前者，不能单独解释后者。MMLU/CMMLU 等候选打分任务并不依赖自由生成答案，修复拖尾也不自动恢复候选排序能力。[5]

| 工作线 | 当前任务 | 本轮能说明什么 |
|---|---|---|
| 学校服务器 | 使用已有 Base-INS/Shared-INS 执行 TODO 中的探究实验 | 本报告分析下载的 P0-01 结果；GPU 记录为 RTX A6000、可见物理编号 0 |
| BAAI 服务器 | 级联模型 Hierarchical-12L 的 Phase2-A 训练 | 运行阶段来自用户本次说明；本次没有连接服务器或检查实时训练日志 |

P0-01 的 Shared 模型实际记录 `pgca_context_mode=shared`、`pgca_layers=[9,10,11,12,13,14,15,16,17]`，是旧 Shared 路线。当前新模型默认使用三个四层编码器串行级联、分层消费 Memory 的 Hierarchical 路线。**旧 Shared-INS 的异常不能当作 BAAI 正在训练的级联模型的效果结论。** 本次没有改变任何训练配置或运行状态。[2][4]

## 实验身份、覆盖与统计口径

固定完整合并模型位于学校服务器项目根目录下：

| 别名 | 模型目录 | 词表大小 | 实际 EOS IDs |
|---|---|---:|---|
| Base | `outputs/train/Qwen3-1.7B-Base-INS/benchmark-checkpoint-1641` | 151936 | `[151645,151643]` |
| Shared | `outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT-INS/benchmark-checkpoint-1000` | 154019 | `[153995,153993]` |

以上身份来自服务器 prepare 元数据。运行目录没有保存服务器 Git revision、完整模型权重或模型文件内容身份，本地 HEAD 只能作为此次源码解读基线，不能冒充服务器运行版本。实际加载的自定义模型还可能来自 checkpoint 内的代码，未与本地逐文件核对。[2]

服务器运行环境记录为 Python 3.12.9、Torch 2.14.0+cu130、CUDA 13.0、Transformers 5.20.2、ms-swift 4.6.1、lm_eval 0.4.13、vLLM 0.33.0、tokenizers 0.23.3。各生成组的 runtime 记录一致；vLLM 版本存在仅证明环境记录，Base-A 没有成功执行推理。保存的 generation_config 中 Transformers 版本是 5.19.0，不能据此当作本次运行版本。[2]

两模型都使用保存的 `cc_llm_instruction`，`enable_thinking=false`、`add_non_thinking_prefix=false`。本轮为单样本、BF16、SDPA、greedy、Cache On；预算沿用 GSM8K 512、CMRC 64、SQuAD 256。A/B/C 在每个模型内使用相同 Prompt IDs，D 使用同题普通对话。中文题的 Token 数在两模型间不同，不能跨 Tokenizer 直接比较数字 IDs。[1][2]

| 模型 | 组 | 完成 | 达到预算 | 输出 EOS | 换行截停 | 自动重复标记 |
|---|---|---:|---:|---:|---:|---:|
| Base | A：Harness/vLLM | 0/9，加载失败 | 未测 | 未测 | 未测 | 未测 |
| Base | B：原生 HF | 9/9 | 7/9 | 0/9 | 2/9 | 5/9 |
| Base | C：Swift，同 IDs | 9/9 | 7/9 | 0/9 | 2/9 | 5/9 |
| Base | D：Swift，普通对话 | 9/9 | 9/9 | 0/9 | 0/9 | 3/9 |
| Shared | A：Harness/HF | 9/9 | 7/9 | 0/9 | 2/9 | 4/9 |
| Shared | B：原生 HF | 9/9 | 7/9 | 0/9 | 2/9 | 4/9 |
| Shared | C：Swift，同 IDs | 9/9 | 7/9 | 0/9 | 2/9 | 4/9 |
| Shared | D：Swift，普通对话 | 9/9 | 9/9 | 0/9 | 0/9 | 1/9 |

分母是每模型/组固定的九条异常代表题，每任务三条；不是随机抽样或完整 Benchmark。63 条记录含重复框架对照，对应 36 个不同的“模型 × Prompt”组合，不能当作 63 个独立题目。53/63 的长度截断率及 0/63 的 EOS 出现率只描述本轮记录，不能外推全量任务。[1]

“自动重复标记”沿用原工具：尾部循环检测，或至少 32 Token 且重复 Token 四元组占比超过 50%。它会漏检；例如 Base-D `gsm8k/19` 末尾反复出现 `I hope it is correct`，记录仍为 false。因此 D 的标记减少不等于生成质量或终止能力恢复。[1]

## 框架与停止机制：已确认什么

### 相同输入的生成轨迹一致

| 配对 | 相同输入 IDs | 相同原始生成 IDs | 可支持的结论 |
|---|---:|---:|---|
| Base B/C | 9/9 | 9/9 | 本轮异常无需 Harness/vLLM 即可在 HF 中出现；Swift 包装没有改变这些轨迹 |
| Shared A/B | 9/9 | 9/9 | Harness 的 HF 包装没有引入这些异常 |
| Shared B/C | 9/9 | 9/9 | Swift 与原生 HF 在这些固定输入上生成一致 |
| 两模型 C/D | 各 0/9 | 各 0/9 | 改 Prompt 改变输出，但没有恢复 EOS 终止 |

这些是同一底层 Transformers 路径上的对照，不能替代 HF/vLLM、Cache On/Off、单样本/批量的独立验证，也不证明所有输入、硬件或依赖版本均一致。[1]

### EOS 列表正确，但本轮没有选中 EOS

所有完成记录的 `effective_generation_config.eos_token_id`、`EosTokenCriteria.eos_token_id` 和记录的两个特殊 Token ID 一致。生成原始 IDs 逐条扫描均无这两个 Token，未发现 EOS 后仍续写的轨迹。`min_length=0`、`min_new_tokens=null`，没有配置重复惩罚或强制 EOS。[1]

因此 `tokenizer.eos_token_id` 仅指向 endoftext，不构成本轮“漏掉 im_end 停止”的证据。这里确认的是 greedy 实际选出的 Token，不是 EOS 概率或排名；没有分布记录，不能把“未被选中”改写成“EOS 概率接近零”。[1][2]

10 条换行截停来自 Base B/C 的 `cmrc2018/0、4`，以及 Shared A/B/C 的 `cmrc2018/1、4`。它们均在末尾实际生成换行后触发字符串停止条件，且长度未达上限。例如 Base 原始文本为 `光荣和ω-force。魔龙令牌\n`，Shared 为 `「锣鼓点」。กระทรว\n`。这说明任务停止串在这些轨迹上有效，但没有证明模型学会了对话结束；停止前答案已被无关片段污染。[1]

### 配置字段不同不等于生成预算不同

Shared-A 的 `max_new_tokens=null`，通过 `max_length=Prompt长度+预算` 控制长度；B/C 使用 `max_new_tokens`。例如 `gsm8k/0` 的 Prompt 为 940 Token，A/B/C 实际 `MaxLengthCriteria.max_length` 均为 1452，对应 512 个新 Token。Swift 的早期配置显示 `max_length=20`，同样不能据此认定它只生成 20 Token：实际停止条件已按任务预算重算。[1]

B/C 还存在 `output_logits`、Base 的 `pad_token_id`、Swift 的 `stop_words` 扩展字段差异；字符串停止类分别为 `StopStringCriteria` 与 `StopWordsCriteria`，Harness 使用 `MultiTokenEOSCriteria`。完整差异保存在 [audit.json](audit.json) 的 `pairs`。本轮最终预算一致、生成 IDs 一致，没有支持“这些包装配置差异造成异常”的证据。[1]

## Prompt 与任务表现：改变了内容，没有恢复终止

### GSM8K：能算出答案与能正常结束是两件事

在 Benchmark Prompt 下，两模型三题都跑满 512 Token，并进入循环。`gsm8k/0` 两者均算到 18；Base 随后出现 `魔龙令牌` 并循环 `#### 18`，Shared 出现 `𫟦` 并循环多语言片段。`gsm8k/40` 两者均算到 8，Shared 随后循环 `iVar: 8`，而未提供 `####` strict 提取格式。[1]

`gsm8k/19` 参考答案为 6；Benchmark Prompt 下 Base 输出 4，Shared 输出 6。普通对话下 Base 输出 `\boxed{1.5}`，Shared 输出 `\boxed{6}`，之后仍追加无关内容。说明计算、答案格式、异常拖尾应分开判断；不能用一个抽取后的正确数字代表完整生成成功。[1][6]

普通对话组三题中，Base 每题都出现 `魔龙令牌`，Shared 每题都出现 `𫟦`。这直接限制了“只有 Benchmark 外壳才诱发这些片段”的解释。原始 IDs 中，Base 的该片段对应 Token 115984，Shared 对应 Token 107046，均不同于各自 EOS。上一轮本地映射审计还发现两者不是同一个旧词表行，但那是历史 Tokenizer/映射文件证据，不是本次对服务器权重行的复验。[1][7]

### CMRC：短输出有时来自换行截停

Base 的 `cmrc2018/0、4` 在 B/C 组只生成 7、6 Token，Shared 的 `cmrc2018/1、4` 只生成 20、8 Token。它们均无 EOS，终止依据为换行。不能把这些短输出当作模型自身结束正常。[1]

普通对话后，两模型三题均跑满 64 Token。内容从短抽取变成长解释或抄写文章，部分自动重复标记减少，但未解决多余内容。D 保留了文章和问题，并去掉简短回答要求、`答案：` 等任务外壳；这是一组 Prompt 整体干预，不能将变化归因于某个 ChatML 片段。C 与 D 本来都使用非思考 ChatML。[1][6]

### SQuAD：拖尾存在，但 Base 历史文本未被原样复现

本轮两模型 B/C/D 的三条 SQuAD 都跑满 256 Token。`squadv2/0` 在给出 France 后继续长篇介绍；`squadv2/3` 在给出 Rollo 后继续解释；不可回答的 `squadv2/6` 仍给出关于 France/Normandy 的回答，没有形成简短拒答。[1]

Base 历史 vLLM `squadv2/0` 为 `France.ใช้ง`，本轮 HF 为 `France. Normandy is a region in France...`；历史 `squadv2/6` 为 `Normandyเหตุการณ์`，本轮 HF 开始于 `France is a region of Europe...`。不能写成“所有历史异常已逐 Token 重现”。Base-A 未执行，历史批量与本次单样本也不同；这组差异只提供调查线索，不能单独证明 vLLM 错误。[1][6]

Shared 的三条 SQuAD 固定样本标记 `historical_available=false`，使用 Base 的题目与 Prompt 文本，并经 Shared 自己的 Tokenizer 编码。本轮首次获得这些输入的 Shared 生成轨迹，没有 Shared 历史 SQuAD 可供复现判断。P0-01 也未重新执行 SQuAD 拒答概率评分或完整任务评分，不能更新正式 F1。[6]

## 根因判断与剩余验收

| 假设 | 当前判断 | 仍需证据 |
|---|---|---|
| EOS 已生成但被框架忽略 | 本轮完成记录中未发生 | 其他后端、批量或其他样本不在此结论范围 |
| EOS 配置缺失 im_end | 本轮完成记录不支持 | Base-A 最终 SamplingParams 仍缺失 |
| Harness/Swift 包装特有错误 | 不是已复现异常的必要条件 | 底层 HF/Cache 仍是共同路径 |
| Benchmark Prompt 是唯一触发条件 | 普通对话也不终止且出现相同异常片段，不支持“唯一” | Prompt 对内容及重复模式的影响仍成立 |
| 旧 Shared/PGCA 独有问题 | Base 无 PGCA 也出现同类现象，不支持独有归因 | 两模型也可能存在不同原因，不能自动认定同一缺陷 |
| 模型在这些输入上的终止行为不足 | 本轮支持的行为层结论 | 不能外推全量输入或直接定位到某一训练阶段 |
| SFT 标签、LoRA 合并或权重问题 | 值得优先核查，尚未证明 | 实际训练产物与模型前向诊断 |
| Cache 或共同推理路径问题 | 尚未排除 | 无 Cache 完整前向、同前缀逐步 Cache 对照与自由生成 |

建议的最小接续顺序：

1. **补齐 Base-A 九条。** 使用空闲显卡保留原依赖、模型和固定输入，取得本轮同权重 vLLM/HF 证据。若与 HF 不同，分别核对最终 SamplingParams、Prompt、第一处分歧与停止事件，不能仅凭文本不同定性后端错误。
2. **优先推进 P0-03。** 对相同模型分别在真实参考答案末端、实际异常片段开始前记录 im_end/endoftext 的 logit、概率、排名和 Top-20。以同一 Token 前缀比较无 Cache 完整前向与逐步 Cache，区分权重分布与增量推理路径。跨 Tokenizer 比较前缀文本和各自编码，不复用数字 IDs。
3. **沿实际发布链路核查。** 使用当时的训练 args、实际编码/collator 后的 labels、Assistant EOS 有效监督率、完整 Dev 报告、候选选择结果与 LoRA 合并前后 logits。当前代码中的标签检查和合并 EOS 设置只是实现保障，不能代替本轮训练产物验证。[7][8]
4. **P0-02 可并行。** 官方 Qwen3 指令模型用原生非思考模板运行同题，作为成熟模型的行为参考。它的结果能帮助判断共性环境问题，不能作为只有一个训练变量不同的因果对照。

若无 Cache 的实际参考答案末端仍不偏向 EOS，训练/权重相关假设会获得更强支持；若只在 Cache On 或某后端改变，则先查相应推理实现。只有发现实际监督或权重问题后，才讨论是否重训。新增上述实验需要单独实施，本次未启动。

## Base-A 失败与重跑方式

日志明确为启动时空闲显存 **35.83/47.4 GiB**，低于 `gpu_memory_utilization=0.92` 要求的 **43.61 GiB**。引擎尚未完成初始化，不是九条样本的生成失败，也不是训练过程 OOM。没有证据说明占用显存的是哪个进程。[3]

在学校服务器项目根目录，先确认显卡空闲。若 GPU 1 满足预留要求，可以只重跑缺失组：

```bash
GPU=1 bash experiment/p0_01_generation/run.sh \
  --run-dir experiment/p0_01_generation/runs/v0 \
  --models base --groups A
```

`GPU=1` 是条件示例，实际按服务器空闲物理编号设置；下载结果本次使用的是 GPU 0。该命令会创建 `base/A/v1` 等新版本，不覆盖失败日志，随后自动重新汇总。本报告及核算脚本固定分析原始各组 `v0`，补跑后应另存新版分析，不能把新结果套入旧结论。本次未执行远端命令，也未降低显存预留配置。[8]

## 核算与证据

本次本地只执行离线分析，逐条检查全部 63 条完成记录：固定输入及案例唯一性、实际/预期 Prompt IDs、预算、最终 EOS 配置与停止对象、原始 IDs 中的 EOS、停止事件长度及末 Token、重复标记复算，并与下载的 `summary.csv` 对账。全部断言通过。没有加载真实模型、重新解码全部 Token、执行模型前向或重跑 GPU；原始 Token 文本对应关系依赖服务器记录。未修改模型、训练、推理或评分实现，未改写下载的 `runs/v0`。[1]

复算入口（仅标准库，从项目根目录执行）：

```bash
PYTHONDONTWRITEBYTECODE=1 python -B \
  experiment/p0_01_generation/analysis/v0/recompute.py \
  --output /tmp/cc-p0-01-recomputed.json
```

1. [离线核算 audit.json](audit.json)、[复算脚本](recompute.py)，直接来源为 [Base 各组原始记录](../../runs/v0/base/) 与 [Shared 各组原始记录](../../runs/v0/shared/)。`samples` 保留原 JSONL 路径及行号；`pairs` 保留全配置差异；`historical_text_comparison` 保留历史文本分歧。汇总原件为 [summary.csv](../../runs/v0/summary.csv)。
2. [实验身份](../../runs/v0/experiment.json)、[Base 模型/模板/运行环境](../../runs/v0/base/prepare/v0/model.json)、[Shared 模型/模板/运行环境](../../runs/v0/shared/prepare/v0/model.json)。
3. [Base-A worker.log](../../runs/v0/base/A/v0/worker.log) 和 [失败状态](../../runs/v0/base/A/v0/status.json)。
4. [当前 TODO](../../../../TODO.md)、[README](../../../../README.md)、[研究方案 pipeline](../../../../pipeline.md)、[级联实现](../../../../src/embedding/feature_memory.py)、[Memory 路由](../../../../src/modeling_qwen3_pgca.py)、[构建默认值](../../../../scripts/model_build/build_pgca.sh)。旧方案和历史 Checkpoint 中的默认参数不自动代表当前生效值，例如 pipeline 末尾仍写 Phase2-B warmup 3%，当前脚本默认为 1%；本次未扩展修改该历史说明。
5. [上一轮 Benchmark 分析](../../../../Checkpoint/2026-11-26-ins-benchmark-comparison.md)。本报告未重算其全量分数，引用只用于说明任务类型与研究背景。
6. [冻结的九条输入与历史响应](../../runs/v0/inputs/cases.jsonl)、[Base prepare](../../runs/v0/base/prepare/v0/cases.jsonl)、[Shared prepare](../../runs/v0/shared/prepare/v0/cases.jsonl)、[样本构建逻辑](../../build_cases.py)。
7. [此前 EOS/词表/发布链路审查](../../../../Checkpoint/2026-11-26-ins-eos-code-audit.md)。其中标签和映射扫描是历史执行证据，本次新增的是实际生成配置、Token 及停止事件复核，未重复该全量训练数据审计。
8. [P0-01 执行与观察](../../worker.py)、[记录实现](../../records.py)、[重试编排](../../run.py)、[训练标签检查](../../../../scripts/train/downstream/dev_check.py)、[合并及发布](../../../../scripts/train/instruction/finish.py)。本地源码用于解释机制，服务器对应文件版本尚未固定。
