# CSC 基线复现与评分记录

**快照日期为 2026 年 12 月 30 日。** 对应 [experiment-table.xlsx](experiment-table.xlsx) 的「主实验」和「消融实验」，主要指标为句级纠正 F1，单位为百分数。原论文数值与本地实测分列。下文的“重测”指保持已有权重，重新做推理和评分。三份校内编码器权重的训练过程未由本轮研究重新执行。

本轮有两项需要在论文里显式标注。**ReLM 是出现长句异常的公开权重直测，尚不能代表原论文性能。RagID 14B 使用作者检索资源的重测尚未完成。** 暂不以这两行支持方法优越性的结论。API 缺响应的单元格仅供参考。

## 1. 原论文与本地的差距

### 1.1 SIGHAN 系列

下表每格为“论文句级纠正 F1 → 本地修订版句级纠正 F1（差值，百分点）”。差值按本地减论文计算。原论文用 SIGHAN，本地用 rSIGHAN。年份相同不保证逐句参考相同。也不能把以下差值解释为一次受控复现实验的性能损失。

| 方法 | 2013 | 2014 | 2015 | 原文依据 |
|---|---:|---:|---:|---|
| PLOME | — → 57.50 | — → 55.56 | 77.20 → 64.32（−12.88） | [原文表 2](https://aclanthology.org/2021.acl-long.233.pdf#page=6) 的 PLOME-Finetune |
| ReaLiSe | 84.10 → 68.22（−15.88） | 68.10 → 59.51（−8.59） | 77.80 → 71.48（−6.32） | [原文表 3](https://aclanthology.org/2021.findings-acl.64.pdf#page=6) |
| SCOPE | 84.30 → 65.50（−18.80） | 70.10 → 59.78（−10.32） | 80.70 → 71.63（−9.07） | [原文表 3](https://aclanthology.org/2022.emnlp-main.287.pdf#page=7) |
| ReLM | — → 10.34 | — → 18.21 | — → 39.61 | [原文表 2](https://arxiv.org/pdf/2308.08796#page=5) 的 SIG 单列为 57.0，不能填入三个年份 |

- PLOME 在[表 3](https://aclanthology.org/2021.acl-long.233.pdf#page=7)另列 SIGHAN15 官方工具的句纠 F1 82.7。表 5 的 2013、2014 数字是字符级结果，不能填入句级栏。表 2 报告四次运行的平均值。本轮只测一份校内权重。
- ReaLiSe 和 SCOPE 的 2013 结果带有针对“的、地、得”的特殊处理。当前按本地修订参考评测，保留预测程序运行时的逻辑，不套用作者生成标签文件后的额外豁免。
- 对这三篇较早的论文，未找到能和本轮 LEMON-v2、CSCD-NS、ECSpell 三个完整测试集逐项同条件对照的原文结果。不能从后续论文的复现表借值并标成原作者成绩。

### 1.2 ReLM 的同名测试集

[ReLM 原文表 1、表 2 和实验设置](https://arxiv.org/pdf/2308.08796#page=5)区分分领域微调和零样本迁移。下表中“均值”为依据原文已显示的一位小数逐域等权算得，可能存在末位舍入差异。

| 集合 | 子域顺序 | 论文逐域句纠 F1 | 本地逐域句纠 F1 | 论文均值 → 本地均值 |
|---|---|---|---|---|
| LEMON | gam、enc、cot、mec、car、nov、new | 33.0、49.2、66.8、54.0、53.1、37.8、58.5 | 26.27、37.09、59.13、45.61、34.44、18.39、49.34 | 50.34 → 38.61（−11.73） |
| ECSpell | law、med、odw | 91.2、82.4、83.6 | 52.83、23.59、42.09 | 85.73 → 39.50（−46.23） |

- 论文描述的 LEMON 有 22,252 条。本地 LEMON-v2 有 21,731 条。论文的 51.2 是七域连同 SIG 的八项均值。七域均值按 (33.0 + 49.2 + 66.8 + 54.0 + 53.1 + 37.8 + 58.5) / 7 计算。
- 原文在 ECSpell 三个领域各微调 5,000 步。本轮三个领域都使用同一份预训练权重，没有领域微调。上述 46.23 点差距同时混有训练条件、推理行为和评分差异。
- 该文没有提供可对照本地 CSCD-NS 字符级纠正 F1 的同口径成绩。不能用论文的句级结果去比较本地字符级的 42.16。

### 1.3 总长 256 的历史对照与长句错位证据

在 CSCD-NS 5,000 条中，按统一字符级协议共有 2,528 个标注错误位置。模型提出 114,250 个位置修改，其中 925 个字符正确。精确率 0.81%，召回率 36.59%。按项目逐项舍入规则 F1 为 1.585，旧表保留两位显示 1.58。当前主表采用 §1.4 总长 128 的测试配置。

按实际参与 ReLM 的源 token 个数分组。此处按组直接合计计数，不能拿两行 F1 的算术平均代替全表。

| 范围 | 源 token 数 | 条数 | 完整答案与参考相同 | 提出修改位置 | 改对位置 | 字符纠正 F1 |
|---|---|---:|---:|---:|---:|---:|
| CSCD-NS | <64 | 2,925 | 1,264 | 2,317 | 856 | 43.886 |
| CSCD-NS | ≥64 | 2,075 | 0 | 111,933 | 69 | 0.123 |
| 四主集合计 | <64 | 26,750 | 14,410 | 14,398 | 7,174 | 47.655 |
| 四主集合计 | ≥64 | 4,643 | 1 | 242,061 | 311 | 0.253 |

CSCD-NS 长组里有 1,417 条输入和预测标签均不含未知词、解码后等长，仍然没有一句完整命中。这组不需要文本对齐，93,561 处修改中仅有 47 处正确。CSCD-NS 没有触发 126 个源 token 的截断。原始输出已有明显乱序与重复，例如 `cscd_test_000003` 和 `cscd_test_000004`。64 个源 token 对应重述序列长度 131，处于 512 个位置的容量内。具体训练长度分布还无法从公开权重确定。

**同句长度复查。** 从 CSCD-NS 开发集按原顺序选取前 32 条满足条件的正确句。每句至少 80 字，前 80 字逐字各编码为一个普通 token，不含未知词或被过滤的 ID 6。固定检查点、分词器、源句顺序和总长度 256，用每句的不同长度前缀分别做重述。下表统计预测 ID 与源 token ID 相同的比例。第二行指标固定观察相同的前 48 个位置，排除了不同长度组句子组成不同的影响。

| 输入 token 数 | 48 | 60 | 62 | 63 | 64 | 65 | 68 | 72 | 80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 全部位置保留率（%） | 94.08 | 94.17 | 94.20 | 93.70 | 89.84 | 59.52 | 56.66 | 41.49 | 1.60 |
| 固定前 48 位保留率（%） | 94.08 | 94.34 | 94.34 | 94.34 | 94.27 | 61.85 | 64.26 | 59.70 | 1.56 |

288 次预测均无输入或预测 UNK。保留率在解码和评分前已大幅下降。前缀未必形成完整句子，此实验仅用于定位异常，不计作纠正 F1。[同句实验](output/current/analysis/csc-sentence-1230/relm_prefix.py) · [逐长度统计](output/current/analysis/csc-sentence-1230/prefix-summary.csv) · [原始 ID](output/current/analysis/csc-sentence-1230/prefix-results.json)

**错位证据。** 四主集有 195 句恰好编码为 65 个源 token。观察第 24 至 29 位，1,170 个原始预测 ID 中只有 7 个与原位相同，1,123 个与源句的下一位相同。统一等价标点后，与下一位相同的有 1,157 个。同一段开发集 192 个预测位置中，原始 ID 与原位相同的有 0 个，与下一位相同的有 184 个。该窗口是观察输出后选择的，其他位置的偏移量还会变。不能把答案整体平移来计分。见[分段计数](output/current/analysis/csc-raw-review/relm/offsets.csv)、[分长度计数](output/current/analysis/csc-sentence-1230/relm-length.csv)和[复算脚本](output/current/analysis/csc-sentence-1230/relm_diagnosis.py)。

### 1.4 同一份 ReLM 权重在两种作者配置下的表现

[README 中的单句推理示例](https://github.com/gingasan/lemon#inference-for-relm)使用总长 256，默认转小写。这是历史对照。[作者测试命令](https://github.com/gingasan/lemon/blob/main/README.md#L186-L194)沿用 [run.py 的参数默认值](https://github.com/gingasan/lemon/blob/main/run.py#L551-L557)，总长 128，不转小写。主表采用后者，在学校机按 128 条一批重跑全部 31,393 条。两次均按作者处理器截断，不拼接、不补尾。前向时只用原句，参考留给离线统计。

下面每格为示例配置 → 测试命令配置，单位为百分数。两列项目指标均使用完整参考。作者的 token 句纠指标按[测试时的还原方式](https://github.com/gingasan/lemon/blob/main/run.py#L942-L1002)和[评分函数](https://github.com/gingasan/lemon/blob/main/run.py#L427-L460)单独复算，源、参考和输出均在截断范围内比较，跳过特殊 token，不做项目的等价标点折叠。仍然沿用本地四主集的划分。

| 集合 | 截断输入数 | 项目字符纠正 F1 | 项目句级纠正 F1 | 作者 token 句纠 F1 |
|---|---:|---:|---:|---:|
| LEMON-v2 | 94 → 1,464 | 22.551 → 51.361 | 38.829 → 38.611 | 46.223 → 50.600 |
| CSCD-NS | 0 → 2,124 | 1.585 → 42.156 | 17.190 → 17.048 | 3.314 → 3.458 |
| rSIGHAN | 15 → 964 | 14.174 → 46.704 | 23.172 → 22.719 | 3.446 → 3.633 |
| ECSpell | 1 → 260 | 11.281 → 60.660 | 39.793 → 39.503 | 15.828 → 16.767 |

两次有效输入 ID 序列相同的 25,608 条，掩码预测 ID 全部相同。CSCD-NS 上，短配置把候选修改位置从 114,250 个降到 2,724 个，命中从 925 个升到 1,107 个。字符协议忽略纯删除，因此截掉句尾不会产生等量的字符误改。2,124 条截断句里，1,274 条在字符对齐后看似完全未改，但没有一条完整答对。全体错句中整句改对数从 539 降到 536。两种配置同时改变长度与大小写处理，不据此将全部差异归因于单个参数。

作者配置和作者 token 评分在本地 LEMON-v2 上得到 50.60，接近原文七域的 50.34。测试数据版本有差异，不能据此声称精确复现了论文。另三项的作者 token 评分仅用于区分评分口径，不与主表混排。见[推理脚本](output/current/jobs/relm-command-1230/predict.py)、[两次输入配对](output/current/analysis/csc-raw-review/replay/input-pairs.csv)、[分项结果](output/current/analysis/csc-raw-review/replay/cli128-summary.json)与[复算脚本](output/current/analysis/csc-raw-review/replay/cli_compare.py)。

## 2. 共同的输入、输出及评分

### 2.1 数据和隔离

| 集合 | 原始目录下的文件名，省略 .jsonl | 条数 | 汇总 |
|---|---|---:|---|
| LEMON-v2 | car、cot、enc、gam、mec、new、nov | 3,245、993、3,271、393、1,942、5,887、6,000，共 21,731 | 七域等权 |
| CSCD-NS | cscd_test | 5,000 | 单集 |
| rSIGHAN | rSIGHAN13、rSIGHAN14、rSIGHAN15 | 1,000、1,062、1,100，共 3,162 | 三年等权 |
| ECSpell | law、med、odw | 各 500，共 1,500 | 三域等权 |

输入位于 `data/evaluation/csc/`。四个测试集共有 31,393 个样本 ID，14 个评分分组。测试文件按 ID、源句和参考逐条核对，同一句出现在多个 ID 时保留对应记录。生成只使用源句和协议指定的上下文。测试参考用于离线排除重合示例、验收数据和计算得分，不作为当前题的生成输入。测试文本参与过检索库和示例的排重，论文中须披露。

- 本地 rSIGHAN 与 [SIGHAN-REVISED](https://github.com/blcuicall/yacsc/tree/main/SIGHAN-REVISED) 有六行差异。2013 年为第 65、857、922 行，2014 年为第 25、855、899 行，2015 年一致。ECSpell 与[上游三个 test 文件](https://github.com/aopolin-lv/ECSpell)逐条一致。见[样本核对记录](output/current/records/2026-12-19-evaluation-expansion.md)。
- 迁移测试 YACSC +GE 和 −GE 各 2,550 条、FASPell-OCR 1,000 条，独立于主表。同一方法若有 37,493 条归档，须先按数据集筛选四主集。迁移区注明“历史”的数值没有完成本轮同协议重测。
- CSC 混合训练集与四主集按字面匹配的源句重合为 0。NFKC、去空白及等价标点处理后，LEMON-v2 和 CSCD-NS 分别有 2 和 4 个源句重合，完整句对分别有 2 和 3 个重合。不能据此声称所有模型训练语料均已彻底排重。见[交集统计](output/current/analysis/main-audit-1230/overlap_counts.csv)。

### 2.2 最终评分协议

协议名为 `native-sentence-cherrant-character-v3`。保留作者规定的推理、候选判别和文本还原。每个 ID 保留原始响应，并在可获得时记录 token ID、停止原因、原始标签及逐轮候选。评分时只读取最后答案。未回包单列缺失，成功返回的空答、截断、不等长和解析失败都保留。

1. **等价标点。** 对源句、参考和答案同时做一对一映射。全角逗号、句号和全角点、冒号、分号、问号、感叹号、圆括号、方括号、花括号转对应半角。中文弯引号和全角引号转同类直引号。原字母大小写、空白、数字、繁简体、顿号、破折号和省略号未作全局折叠。
2. **句级及 FPR。** 保留未投影的完整答案。按 [LEMON 的比较方式](https://github.com/gingasan/lemon/blob/main/run.py#L394-L457)，句检命中要求原句有错且模型作了修改。句纠命中要求有错且整句等于参考。P 的分母是全部修改句，R 的分母是全部错句。FPR 是正确句中被改动的比例，没有正确句时留空。非空原句上的空答算改动，不能命中。句级不忽略纯插入、纯删除或额外误改。
3. **字符级。** 等长时直接逐位置比较。不等长时依照 [C-LLM 的处理思路](https://aclanthology.org/2024.emnlp-main.340.pdf#page=6)，使用 ChERRANT 字符对齐、第一条最小代价路径，禁繁简转换，只应用等宽 S 操作，忽略其余编辑。对齐时去空白，替换按原偏移写回。采用[CSCD-NS 位置统计](https://github.com/nghuyong/cscd-ns/blob/master/evaluation/evaluate.py)，检测要求位置正确，纠正还要求目标字正确。P、R 以预测修改位置数和标注错字数为分母。P、R 按百分数保留三位再计算 F1。该投影是本项目的适配，存在漏计增删的限制。
4. **汇总。** 各分组先算 P、R、F1 和 FPR，再逐项做算术平均。F1 不由宏平均 P、R 反算。对照实验在各域内部按相同 ID 配对重采样 10,000 次，种子 42。K01、K05 在 LEMON-v2、CSCD-NS 的句纠差异另做 100,000 次双侧配对置换，四项共同作 Holm 校正。
5. **分析边界。** 不用参考答案选择候选、推断未知字符或补全模型未给出的文本。模型判读仅可用于独立的异常复核，不修改本节定义的自动得分。当前正式统计见[评分实现](scripts/evaluation/csc/metrics.py)、[分组及指令处理](scripts/acl2027/data.py)、[配对统计](scripts/acl2027/compare.py)。

**标注敏感性分析。** 主表使用数据集原参考。对 51 条疑似漏标或参考冲突的例子进行两次独立模型复核，19 条改法一致，32 条保留原参考。所有已归档方法在相同的 19 条上重新计分，预测保持不变。样本来自异常筛查，不能估计全库误标率，也不能把修订值当成官方成绩。见[逐条修订](output/current/analysis/csc-raw-review/reference/amendments.csv)和[分组对照](output/current/analysis/csc-raw-review/reference/summary.csv)。

## 3. 编码器及重述模型

2026 年 12 月 30 日在学校机 CPU 上以冻结权重重做四组推理，分别处理全部 31,393 条。PLOME、ReaLiSe、SCOPE 按源句长度排序推理。ReLM 按子集原顺序分批。均按 ID 复原。PLOME 用 TensorFlow 兼容模式，其他三组用 PyTorch 推理模式。最初四组推理（含 ReLM 的 256 对照）每组另外核对 40 个样本，包括最短和最长的句子，项目适配器与本轮调用作者处理函数的程序输出文本及预测 ID 一致。这项验证只核对推理接入，不能证明与论文训练权重相同。

### B01 · PLOME

- 使用校内已有的 `plome_csc_mix_no_lemon_gpu1_eval2000_default10e/training/best.ckpt`。按原句单字输入，使用拼音与笔画特征，取字符和发音融合分布的最大值标签。批量 50，总长 180，正文最多 178 个位置。标签占位只满足上游预处理接口，未将测试目标传入网络。25 条长输入发生截断，不做分块，也不向句级答案补回尾部。
- [作者代码](https://github.com/liushulinle/PLOME/blob/main/finetune_src/tagging_eval.py#L120-L144)按标签列表比较句子，其字符评分还会[跳过输入未知的位置](https://github.com/liushulinle/PLOME/blob/main/finetune_src/tagging_eval.py#L19-L28)。本项目统一保留全部样本与位置。每个 UNK 在比较时只占一个未知位，不能当成任何实际参考字，不按 U、N、K 三个字母对齐。预测标签中的真实字母序列 U、N、K 不受影响。
- 6,370 条含 16,476 个输出 UNK，其中 16,437 个在输入同一位置也未知。CSCD-NS 的 1,649 条此类样本未被剔除。该限制显著影响数字、英文字母和引号周边的成绩，应连同词表覆盖率报告。[本轮处理入口](scripts/acl2027/encoders.py)。

### B02 · ReaLiSe

- 使用校内 `realise2_iioSnail_csc_mix_90ab6ee5_fresh10e_gpu0_20260723/checkpoint-epoch-09` 随附的 ReaLiSeTokenizer、ReaLiseForCSC 和权重。文本及拼音序列进入含字形表征的模型，取各位置 logits 的最大值。批量 16，动态补齐，不主动截断。
- 按[作者的文本解码逻辑](https://github.com/DaDaMrX/ReaLiSe/blob/master/src/metric.py#L47-L64)去掉 WordPiece 前缀，预测未知词转为 U，按源词片宽度截短或用 x 补齐。取消本地对英文、数字和非汉字的保护。2,408 条含预测未知词，1,463 条最终长度不同。没有在本地 rSIGHAN13 评分时删去特定改字。

### B03 · SCOPE

- 使用校内 `csc_mix_retrain_full_fp16_b64` 下由 best CIC 指针指定的 `epoch=5-df=56.3320-cf=53.6229.ckpt`，加载时权重记录的 epoch 字段为 6。固定这一份 checkpoint，配套使用 FPT 资源。
- 按[作者的两遍 CIC](https://github.com/jiahaozhenbang/SCOPE/blob/main/finetune/train.py)单句推理。第一遍使用原句字音，第二遍基于候选重新编码。若重新编码长度不符则沿用原拼音，并继续第二遍。只接收第一遍改动位置及左右一个位置内的修改。对 rSIGHAN13 保留预测函数内针对“地”和“得”的处理。统一评分读文本，不调用额外的标签文件过滤。
- [文本还原](https://github.com/jiahaozhenbang/SCOPE/blob/main/metrics/metric.py#L47-L64)与 ReaLiSe 的 U、x 规则相同。相同 ID 也按词表解码，不再按原文恢复字母大小写。87 条含预测未知词，最后 23 条不等长。[本轮处理入口](scripts/acl2027/scope.py)。

### B04 · ReLM

- 使用 [ClaudeLiu/relm-m0.3-base](https://huggingface.co/ClaudeLiu/relm-m0.3-base) 的 AutoCSCReLM 权重和中文 BERT 词表。已与[作者发布的 relm-m0.3.bin](https://github.com/gingasan/lemon#inference-for-relm)逐项核对。204 个权重名称对应 202 个独立张量，另两项为共享参数。102,290,312 个浮点数均相同。学校机分词词表与 bert-base-chinese 的 21,128 个 ID 也逐项一致。这里确认的是公开权重数值与词表顺序，未复现论文各域的训练过程。见[权重核对](output/current/analysis/csc-raw-review/weights/weight-comparison.json)和[词表核对](output/current/analysis/csc-raw-review/weights/vocab-comparison.json)。
- 按作者测试默认值设置总长 128，关闭小写转换，正文按 tokenizer 切分后先截到 62 个 token，再过滤 ID 6。构造 `[CLS] X [SEP] [MASK]×n [SEP]`，n 只取自源序列。作者处理器要求的目标字段使用同一源句作占位。批量 128，按掩码位置取最高分词，按[作者解码方式](https://github.com/gingasan/lemon/blob/main/run.py#L858-L894)跳过特殊 token。4,812 个输入超过正文上限，9,210 条输出长度不同。只预测截断后的单次输入。主表不采用旧分块拼接或总长 256 的对照。[适配器](scripts/acl2027/relm.py)。
- 用于附录的结论应限定在当前权重和推理组合。主表使用完整参考和项目评分，逐域结果见[正式复算记录](output/current/analysis/csc-raw-review/replay/cli128/audit.csv)。长句对照见 §1.3–1.4。

## 4. 生成式纠错和约束解码

### B05 · CSRP

采用 [CSRP 论文](https://aclanthology.org/2026.acl-long.1733/)对应的 [twnlp/ChineseErrorCorrector4-4B](https://huggingface.co/twnlp/ChineseErrorCorrector4-4B) 发布权重。直接加载本地副本，没有继续训练。按模型卡的专业纠错范式，把错误类型和要求放入 system 消息，user 只给原句。该模型能处理广义语法错误，因此可能改写句子。没有再用规则限制其只改错别字。

使用 Hugging Face、BF16、左侧补齐、批量 16、贪心解码、单束、最多 512 个新 token、重复惩罚 1.1。保留生成全文 `raw_response`。有闭合思考标记时取最后一个 `</think>` 之后的正文并去除两端空白。仅有开启标记时记解析失败和空答。无思考标记时保留返回文本。不重试，不回填原文。31,393 条中有 53 条空答、5 条触顶，二者可以重合。完整 37,493 条归档中的 74 条空答包含迁移集，不能用于主集分母。见[提示、生成、取答案](scripts/acl2027/external.py)。

### B06 · C-LLM

按 [C-LLM 论文](https://aclanthology.org/2024.emnlp-main.340/)和[作者仓库](https://github.com/ktlKTL/C-LLM)实现本地 1.7B 路线。底座为 Qwen3-1.7B-Base，采用字符词表改造，改造后词表 135,295 行。单独执行 Tiger 继续预训练及 CSC，未插入 CC-LLM 的语义对齐、PGCA 或通用 INS。此前的 4B 部分结果、学校机不完整 Tiger 试验均未进入本行。

| 阶段 | 数据与训练 | 优化与选模 |
|---|---|---|
| CPT | BAAI 完整 Tiger，准备出 7,896,112 个训练片段和 2,742 个验证片段。长度 1,024，有效批量 64，30,000 步 | LR 1e-5，预热 1%，60 次有效验证，取最低验证损失 1.91604412，对应第 29,500 步。合并适配器并重载 |
| CSC | 本次 C-LLM 的纠错训练数据，缓存 352,018 条，长度 512，有效批量 32，10 轮、110,010 步 | LR 1e-4，预热 5%。四卡每卡 8 跑到 52,000 步，再以八卡每卡 4 续训。合并整段训练的最佳第 20,500 步，验证损失 0.01789758 |

两段均为 all-linear LoRA，rank 16、alpha 32、dropout 0.1、BF16、AdamW、线性调度、权重衰减 0、种子 42。生成按以下格式给原句，末尾保留空格，使用已合并的 CSC 模型，8 个推理进程，每批 8，贪心，最多 1,024 个新 token。无空答，1 条触顶。

```text
任务: 纠错文本
输入: {source}
输出:
```

[训练参数](output/current/jobs/baai-1225/cllm/scripts/train.py) · [原始输入缓存与批量调整](output/current/records/2026-12-26-baai.md) · [八卡续训与选模证据](output/current/records/2026-12-27-monitor.md)。C-LLM 和表中 Char-CPT 的预训练配方、数据和后训练步骤都不同，不构成单一变量的结构消融。

### B07 · C2EC

依据 [C2EC 论文](https://aclanthology.org/2025.acl-long.678/)使用 [simple-csc 的 LMCorrector](https://github.com/Jacob-Zhou/simple-csc/blob/main/lmcsc/corrector.py)，沿用本轮保存的版本 d6c502f。语言模型与提示模型均使用 Qwen3-1.7B-Base，BF16，无额外监督训练。采用 `configs/default_config.yaml` 的 CSC 配置，束宽 8，限制插删和标点插入。每条取首个返回候选。

保留作者的 OOV 占位符对齐还原和超过 128 字的原文尾部接回。这两个动作发生在取得库的最终答案之前。评分程序不再替它补字。四主集中 42 条最终文本不等长。原始记录没有逐条 EOS 结束事件，无法据此断言没有触顶。以[本地调用](output/current/transfers/raw-1229/main-baselines/overnight/c2ec.py)及[原始日志](output/current/transfers/raw-1229/main-baselines/overnight/logs/c2ec.log)为准。该行体现指定 Qwen3 底座上的约束解码，不等同于论文原底座的成绩。

## 5. 检索增强基线

### 共用条件和选型

RagID 与 RAIR 使用 Qwen3 指令模型，试过 1.7B、4B、8B、14B，主表固定为 Qwen3-14B。早期规模选择曾参考测试集分数。随后复算的 4B、8B、14B 开发集结果中，两种方法均以 14B 最高。该检查无法追溯性地证明规模只按开发集选择，也不覆盖缺失的同协议 1.7B 全量开发结果。报告四档底座和检索来源，不以单轮生成成本概括多轮方法。

14B 使用本地 vLLM，BF16、贪心、temperature 0、top_p 1、seed 42、最大上下文 8,192、最大并发序列 16，关闭思考。按 `<|im_end|>` 或 `<|endoftext|>` 停止。每 96 条划为一次外层调度组，引擎自行分批。各轮仅传原句、检索上下文和由模型自身产生的候选或反馈。保留每一步的输出、长度及接受状态。[历史多规模生成入口](output/current/jobs/csc-scale-1222-14b/fastgen.py) · [开发集复核记录](output/current/analysis/main-audit-1230/dev_selection.csv)。

### B08 · RagID，重测未完成

1. **语料。** 使用[作者发布包](https://github.com/ViTsing/RagID)中的 `dataset/vectorDatabaseDataset/mergeData58w.pkl`。按实际读入的 500,634 对记录计数。[原文附录 C](https://aclanthology.org/2025.coling-main.717.pdf#page=14)列有 CSCD-IME、SIGHAN、ECSpell、LEMON、MCSC、Wang271k 等，文件名中的 58w 不作为实际条数。
2. **防止直接检索测试答案。** 对原始记录和按作者长度规则截取后的记录做 NFKC 和去空白匹配。候选的源或目标只要命中本地任一开发或测试文本即剔除。共去掉 23,395 对，包括 LEMON-v2 21,731 对、ECSpell 572 对、FASPell 1,092 对。保留 477,239 对、465,950 个不同目标句，再次审查没有相同文本。此步骤只删候选库记录，测试题全保留。见[过滤报告](output/current/jobs/ragid-author-1230/pool-report.json)与[独立交集检查](output/current/jobs/ragid-author-1230/independent-overlap.json)。
3. **检索。** 用 BAAI/bge-large-zh-v1.5 编码候选正确句和测试源句，归一化后计算内积。相同目标只编码一次，回映到所有候选行。本地精确搜索与[作者使用的 Milvus HNSW 检索](https://github.com/ViTsing/RagID/blob/main/tools/vectorDatabaseTools.py)可能返回不同近邻。取前四例，按作者模板用固定正确句替换第四例，共三条动态示例和一条正确示例。
4. **生成和判别。** 同一模型提出修改和判别，生成上限分别为 512、160 个新 token。按[论文](https://aclanthology.org/2025.coling-main.717/)将当前原句绑定到判别请求，并把上一轮候选及反馈放入当前问题。此处修正上游示例循环遮蔽当前输入的问题。直接调用[作者两个原始解析函数](https://github.com/ViTsing/RagID/blob/main/tools/fileOperationTools.py)，不修正字段冒号或恢复被解析器截短的候选。首次通过即接受，最多五轮，全部失败则按[作者策略](https://github.com/ViTsing/RagID/blob/main/cscStrategy.py)返回输入。
5. **历史口径。** 旧 14B 曾使用 350,062 条本地训练对和兼容全角分隔符的字段解析。四主集 3,919 条至少一轮提案与原解析器不同。更换解析器或检索库会改变判别输入，必须重新推理。主表标“待复核”的数字仍是旧实验，不得作为作者库重测的结论。

[本地检索库构建](output/current/jobs/ragid-author-1230/pool.py) · [向量索引](output/current/jobs/ragid-author-1230/index.py) · [实际推理规则](scripts/acl2027/ragid.py) · [运行入口](output/current/jobs/ragid-author-1230/run.py)。

### B09 · RAIR

参考 [RAIR v2](https://arxiv.org/pdf/2504.18938) 第 3 节重建检索、长度反思和自适应切换。论文使用 GPT-4o 扩写与术语解释、微调 BGE-M3 和向量检索服务。本地没有直接采用原作者微调后的检索器，扩写和推理底座也有变化。

- ECSpell 使用 ReLM 仓库的三个领域训练集。6,688 对中排除与评测文本重合的 2,419 对及 1 对不等长样本，保留 4,268 对。其中 1,964 个错误对用于 BGE-M3 对比训练。负例 5 个，batch 8，2 轮、492 步，LR 1e-5，预热 10%，温度 0.2，种子 42。
- 候选库由训练正确句、相关背景扩写、出现在训练句中的 THUOCL 法律及医学术语解释组成。扩写模型为 Qwen3-1.7B。排重后共 7,043 条。ECSpell 先检索四段信息，另外三个测试集先直接纠错。切换到需要背景的模式时，根据当前源句生成最多 128 个新 token 的背景。
- 每次纠错最多生成 512 个新 token。答案不等长时反馈两个长度并请求重写。首次输出加至多四轮反思仍不等长时，切换有无检索，再最多生成五次。最终仍不等长则保留末轮原文。14B 四主集共 48,590 次纠错生成，1,878 条发生策略切换，最终 1,625 条不等长。背景生成另计。
- [检索器与语料构建](output/current/transfers/raw-1229/main-baselines/overnight/rair_fit.py) · [推理代码](output/current/jobs/csc-scale-1222/rair.py)。原文的拼写测试覆盖 ECSpell 与 LEMON，CSCD-NS 和 rSIGHAN 是本地扩展。

## 6. 提示对照、API 和本项目基线

### 6.1 固定 0-shot / 5-shot 协议

任务指令原文如下，句末有一个换行，再接待纠原句。

```text
请纠正下列句子中的错别字。只返回纠正后的完整句子，不添加解释，不增删字符。原句没有错别字时原样返回。
```

0-shot 使用一条 user 消息。5-shot 先放五对 user/assistant 消息，每个 user 都使用相同指令和示例原句，assistant 只给示例答案，最后放待测 user 消息。所有测试题使用同样的五例，顺序固定。无错句占两例，有错句分别覆盖同音、形近和多错。示例来自 `data/downstream/csc/csc_mix_dedup.jsonl`，以 1 为起始行号，候选和定稿都排除与开发、测试两侧文本规范化后重合的记录。

| 次序 | 训练行号 | 示例原句 | 示例答案 |
|---:|---:|---|---|
| 1 | 117 | 同时，又被捞起的八具尸体，已从潜水平台由小船载到北莫尔斯克 | 同原句 |
| 2 | 3 | 丈夫拒不承认家暴庭审一结束就打期子。 | 丈夫拒不承认家暴庭审一结束就打妻子。 |
| 3 | 4 | 报导并末说明事故发生的原因 | 报导并未说明事故发生的原因 |
| 4 | 454 | 大牛头人多次击打命中斯特鲁夫的头部。 | 同原句 |
| 5 | 6 | 还没街道上面正式实施的通知 | 还没接到上面正式实施的通知 |

表内“同原句”表示模型看到完整原句。第 1、3、5 对示例的输入与答案均去掉原训练样本的末尾句号，第 2、4 对保留，避免所有示例都以句号结束。未改动待测原句。B19 另有旧版全句号结果，仅供追溯。实际消息由 [examples 和 messages](scripts/acl2027/data.py)生成。

### 6.2 B10 / B11 · API

原四组 0/5-shot 归档通过 BAAI TokenHub 的 Chat Completions 接口生成。模型 ID 为 `deepseek-v4.1-flash-1214`、`glm-5.3-flash` 和 `kimi-k3.1-pro`。设 temperature 0、最多 1,024 个生成 token、非流式，请求关闭思考，DeepSeek 另请求 reasoning_effort 为 none。平台仍可能产生推理 token，不能声称全部模型均实际关闭思考。取消息正文，不把推理内容算作答案。每个模型、shot、样本 ID 至多发一次，合并已有试跑记录，网络失败不重发。成功回包但触顶且正文为空时记空答计分。缺失响应保留缺口，不能当作正确、错误或空答。见[任务账本和解析逻辑](output/current/jobs/tokenhub-csc-1229/run.py)。

| 模型与设置 | LEMON-v2 | CSCD-NS | rSIGHAN | ECSpell | 回包总数 | 空答 | 触顶 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek 0-shot | 21,731 | 4,999 | 3,162 | 1,490 | 31,382 | 773 | 812 |
| DeepSeek 5-shot | 21,725 | 5,000 | 3,150 | 1,500 | 31,375 | 158 | 171 |
| GLM 0-shot | 21,731 | 4,999 | 3,162 | 1,499 | 31,391 | 280 | 280 |
| GLM 5-shot | 21,731 | 5,000 | 3,161 | 1,500 | 31,392 | 112 | 113 |

原四组按全量名单发出，缺失记录见上表。空答与触顶可能重叠。原 GLM 是 GLM-5.3 Flash。Kimi K3.1 Pro 的 0-shot 已停止，保留 808 个回包。独立 Kimi Code 接口的小测没有混入 TokenHub 结果。

**主表的 DeepSeek 5-shot 使用 5,650 条抽样。** 以 42 为随机种子，LEMON-v2 每域 250 条，CSCD-NS 1,300 条，rSIGHAN13 全取 1,000 条，14、15 各 350 条，ECSpell 每域 300 条。每层先纳入此前 Kimi 已尝试的 ID，再从其余 ID 不放回抽取。CSCD-NS 有 1,290 条来自先前请求，10 条为本次新增。样本构成受已有试跑影响，不能视为一次简单随机抽样。DeepSeek 直接复用原始请求，rSIGHAN 缺 5 条，其余抽样集均有回包。主表其他行是完整测试集，不能把两者差值当成同题比较。

新 5-shot 区在主实验第 299 行起，DeepSeek V4.1 Flash、GLM-5.4、Kimi K3.1 Pro 和 GPT-6.2 Sol 使用相同示例及[抽样名单](output/current/results/kimi-sample-1230/plan.json)。各模型只对回包计分。GLM-5.4 与 Kimi K3.1 Pro 使用相同的 BAAI 参数，旧回包复用，已有失败不重发。Kimi 抽样从 0/5-shot 配对任务改为仅 5-shot，延续原来不为已失败的一侧单补另一侧的规则。GPT-6.2 Sol 调用 OpenAI Chat Completions，标准档，reasoning_effort 为 low，最多 1,024 个生成 token，未设 temperature，禁工具调用。5,650 条均正常结束。原题数量、已回包和共同题目分别见[抽样记录](output/current/analysis/api-sample-1230/subset.json)、[重算指标](output/current/analysis/api-sample-1230/subset.csv)及[早期四组共同 ID 分数](output/current/analysis/api-sample-1230/ds-glm-paired.csv)。

主实验第 299–334 行按每个模型实际回包统计句级纠正 F1。5,650 条名单里，DeepSeek 缺 5 条，Kimi 缺 15 条（其中 12 条未回包、3 条按前次配对策略未发）。GLM-5.4、GPT-6.2 Sol 回包完整。不把缺失记成空答。空答率和触顶率可重叠。

| 模型 | 回包 | 空答 | 触顶 | LEMON-v2 | CSCD-NS | rSIGHAN | ECSpell |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek V4.1 Flash | 5,645 | 48 | 51 | 60.31 | 70.24 | 57.93 | 80.01 |
| GLM-5.4 | 5,650 | 19 | 19 | 61.99 | 67.47 | 56.56 | 86.44 |
| Kimi K3.1 Pro | 5,635 | 22 | 23 | 66.23 | 73.14 | 66.95 | 89.40 |
| GPT-6.2 Sol | 5,650 | 0 | 0 | 66.76 | 73.02 | 66.57 | 85.79 |

[四个 API 的 5,630 条共同回包](output/current/analysis/api-sample-1230/table-four-paired.csv)可用于同题比较。与自训模型比较时，另用[包含原 GLM-5.3 Flash 和自训模型的 5,629 条同题结果](output/current/analysis/api-sample-1230/five-shot-paired.csv)。不同模型的实际思考、输出上限命中和训练来源均有差异，不能把分差都归因于参数规模。

### 6.3 B12 · Base-SFT 和 B13 · Ours

两组都经历通用指令微调、合并 INS、另建 CSC LoRA 和专项微调。**Base-SFT 的起点是 Qwen3-1.7B-Base 原始词表与架构**。它没有经过字符改造、额外 CPT 或 PGCA。Ours 的起点是 C06 的九层级联 PGCA 模型，Phase 1 取 checkpoint-1572，Phase 2 先按 6B 有效目标冻结主干更新分支，再按 4B 有效目标以统一低学习率联合训练。未启用字音、字形辅助损失。

- 两阶段都使用 ms-swift、BF16、all-linear LoRA，rank 16、alpha 32、dropout 0.05，AdamW，峰值 LR 1e-4，权重衰减 0，梯度裁剪 1.0，线性调度，预热 5%，训练和数据种子 42。按验证损失选模，常规保存与验证间隔均为 500 步。保留实际检查点及末步记录。
- INS 使用 COIG-CQIA 和 Tülu 3 成品数据，最多 4,096 token，1 轮，有效批量 128。按各自分词器编码并过滤超长会话。Base-SFT 使用 104,968 条训练和 2,134 条验证记录，约 71.02M 输入、55.60M 监督 token。Ours 为 104,754 和 2,129 条，约 84.77M 输入、68.45M 监督 token。两者共用来源与轮数，实际监督量不同。
- CSC 使用 `csc_mix_dedup.jsonl` 的 352,019 条记录和 `cscd_dev.jsonl` 的 5,000 条开发记录。训练 5 轮，最大长度 768，有效批量 64，完成 27,505 步。使用 `cc_llm_correction` 模板，user 为原句，assistant 为参考纠正句。以各自最低验证损失的适配器推理。

| 主表行名 | 代号 | INS 每卡批量 × 累积步数 | INS 合并步 | CSC 每卡批量 × 累积步数 | CSC 选用步 |
|---|---|---:|---:|---:|---:|
| Base-SFT | C01 / B12 | 2 × 16 | 821 | 8 × 2 | 10,500 |
| Ours | C06 / B13 | 1 × 16 | 819 | 8 × 1 | 11,000 |

C01 和 C06 的裸句评估只给待纠原句，仍套用训练时模板。使用 HF、贪心、KV cache，归档推理记录每批 16，最多生成 1,024 个新 token。C01 四主集有 2 条触顶，C06 有 3 条。两者均无空答。INS 阶段曾有自由生成未通过记录，不能用本轮 CSC 能够运行推断所有 INS 模型的终止和缓存验收均通过。

### 6.4 B14、B15、B18、B19

- Ours-0shot、Ours-5shot 复用 C06 的同一份 INS 合并模型及 CSC 第 11,000 步适配器，HF 单卡、每批 8、最多 1,024 个新 token。分别使用 §6.1 中 0 与 5 个例子。若返回以完整指令及换行开头，且实际最后一条消息与约定匹配，仅去掉开头一次。与原句完全相同的回答保留，不搜索正文、不改参考、不填空。保存原始输出、处理后的答案和命中标志。四主集分别命中 29,707、28 条，分别触顶 39、1 条。仅这两组使用该处理，须披露这种不对称性。
- B18、B19 使用官方 Qwen3-1.7B 指令模型，未训练本项目的 INS 或 CSC。单卡、HF、关闭思考、贪心、每批 16、上限 1,024 个新 token。与上述两组使用相同指令和示例顺序，按模型自身 chat template 编码。B19 正式比较使用 `qwen-five-mixed`。不对这些回答额外剥离指令。
- B16（ReLM + DISC）与 B20/B21（仅 INS 的提示对照）暂缓，B17（SimpleCSC 独立行）取消。B07 调用 simple-csc 仓库的 C2EC 代码，不等于额外评测了 B17。

### 6.5 阶段与结构对照

C02 是 Char 对齐 3,000 步后直接做 INS 和 CSC。C03 在此基础上做纯字符 CPT，使用第 51,444 步，无 PGCA。C04 从完整模型 Phase 1 第 1,572 步起跳过 CPT。C05 取 Phase 2 前 6B 冻结训练的第 30,867 步。上述各组都使用自己的 INS 和 CSC，CSC 选用第 11,000 步。C02 用校内 INS 合并副本配合 BAAI 训练的 CSC 适配器，核对过 310 个张量的形状和固定位置，未逐元素核对整份模型。参见[检查记录](output/current/records/2026-12-25-day.md)。

C02、C03 和 C06 不能解释为相同训练起点的单组件替换。独立重训的 A02、A03、M02、M03、L01 和 L03 另见[实验清单](docs/experiments/checklist.md)。消融按机器限时和验证损失提前转段，各自的有效训练目标数、父权重、停止原因必须另列。固定 C06 关闭分支或屏蔽输入的结果仅作推理诊断。

## 7. 本地实测结果与核对路径

下表为句级纠正 F1。表中数值来自项目原始输出按本协议复算，不引用外部论文分数填空。星号表示回包不全。

| 方法 | LEMON-v2 | CSCD-NS | rSIGHAN | ECSpell |
|---|---:|---:|---:|---:|
| PLOME | 30.11 | 36.18 | 59.12 | 64.88 |
| ReaLiSe | 30.66 | 47.96 | 66.40 | 61.64 |
| SCOPE | 39.22 | 56.08 | 65.64 | 76.18 |
| ReLM（总长 128） | 38.61 | 17.05 | 22.72 | 39.50 |
| CSRP | 19.13 | 56.63 | 45.67 | 42.03 |
| C-LLM 1.7B | 46.70 | 68.91 | 66.07 | 72.41 |
| C2EC | 59.76 | 67.81 | 63.28 | 87.98 |
| RagID 14B | 待复核 | 待复核 | 待复核 | 待复核 |
| RAIR 14B | 43.02 | 50.69 | 43.43 | 68.95 |
| DeepSeek 5-shot（抽样） | 60.31 | 70.24 | 57.93* | 80.01 |
| Base-SFT | 44.85 | 65.16 | 58.57 | 72.58 |
| Ours | 47.46 | 68.88 | 66.86 | 74.12 |
| Ours-5shot | 47.30 | 65.05 | 65.07 | 71.70 |

**本地证据。** `output/` 为实验归档，未随 Git 分发。复核时应一并保留对应文件。路径均相对项目根目录。

| 内容 | 文件或目录 |
|---|---|
| 四个编码器的实际生成程序、完整 token 标签、原始回答及每模型 40 例核对 | [predict.py](output/current/jobs/csc-authors-1230/predict.py)、[raw](output/current/jobs/csc-authors-1230/raw/)、[核对日志](output/current/jobs/csc-authors-1230/test-adapters.log) |
| ReLM 正式 128 与抽样 API | [ReLM 128](output/current/analysis/csc-raw-review/replay/cli128/)、[抽样 API](output/current/analysis/api-sample-1230/)。原 csc-sentence-1230/results/relm 和 ds5 分别留作旧 256 与全量记录 |
| 各模型原始推理输出 | [历史运行目录](output/current/results/)，按当前复算的 `metrics.json → metadata.inputs` 追溯，不能只取同名目录下的旧分数 |
| 本轮计分、分组统计、逐条预测 | [当前结果](output/current/analysis/csc-sentence-1230/results/)，各子目录下有 `metrics.json`、`audit.csv`、`subsets.csv`、`predictions.jsonl` |
| 版本切换影响及覆盖率 | [指标变化](output/current/analysis/csc-sentence-1230/changes.csv)、[覆盖率](output/current/analysis/csc-sentence-1230/coverage.csv) |
| 重新核对 | [原始记录读取](output/current/analysis/csc-sentence-1230/recalculate.py)、[独立计数](output/current/analysis/csc-sentence-1230/verify.py)、[配对检验](output/current/analysis/csc-sentence-1230/paired/)、[工作簿核验](output/current/analysis/csc-sentence-1230/cell_check.py) |
| 训练和推理配置 | [训练记录](output/models/train/)、[CSC 评估清单](output/current/evaluation/csc/)、[实验日志](output/current/records/) |

论文取数时，使用 `char_correction_f1` 与 `sentence_correction_f1` 区分两种指标。跨论文比较同时给出测试版本、是否经过领域微调、实际权重来源和评分协议。保留 ReLM 长句诊断、PLOME 未知标签处理、检索库重合排除和 API 缺响应记录。
