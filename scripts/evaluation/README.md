# 评估

完整入口：

```bash
bash scripts/evaluation/run.sh
```

所有任务使用 `.venv/evaluation`，数据位于 `data/evaluation/`，结果写入 `output/current/evaluation/`。子入口包括：

```text
ppl/run.sh       原始文本 PPL
lmeh/run.sh      MMLU、ARC-Challenge、SQuAD v2、GSM8K、CMMLU、CLUE
csc/run.sh       CSCD-NS、LEMON-v2、rSIGHAN、ECSpell、YACSC、FASPell-OCR
gaokao/run.sh    GAOKAO-Bench 客观题与主观题
cgec/run.sh      FCGEC 与 NaCGEC
ancient/run.sh   C³Bench 与 Fùxì
```

下游 LoRA 评估使用 `MODEL=完整基座` 和 `LORA=专项 adapter checkpoint`，正式新增路线从 Base-INS、Char-Align-CPT-INS、Char-PGCA-Align-CPT-INS 合并模型开始。总入口用 `MODEL_NAME` 区分路线，并读取 `output/models/train/<MODEL_NAME>-{CSC,CGEC,ACT}/next_stage_model.txt`；`TRAIN_ROOT` 可以更改训练根目录。`STAGE=prepare|infer|score|all` 可单独执行阶段，`RUN_DIR` 可接续指定版本。

本分支只提供HF正式评估，Base/Char/PGCA统一走同一后端。旧协议、vLLM补充实现、独立测试和研究记录保留在main。

专项默认BATCH_SIZE=32，可按显存调整；CLUE full-v3固定batch1。GPU通过CUDA_VISIBLE_DEVICES选择，一张卡运行一个HF进程；不使用torchrun或张量并行参数。

## 扩展评测

在仓库根目录设置 `MODEL_NAME` 为 INS 名称，`MODEL` 为带训练模板和 `args.json` 的合并 INS 目录，`CSC_LORA` 为对应 CSC 的 adapter checkpoint。总入口可从标准训练目录的指针读取模型和 adapter，非标准目录请显式传入。以下命令可分卡运行。

```bash
CUDA_VISIBLE_DEVICES=0 BENCHMARKS=csc CSC_DATASETS=all BATCH_SIZE=4 bash scripts/evaluation/run.sh
CUDA_VISIBLE_DEVICES=1 BENCHMARKS=cmmlu BATCH_SIZE=4 bash scripts/evaluation/run.sh
CUDA_VISIBLE_DEVICES=2 BENCHMARKS=gaokao BATCH_SIZE=4 bash scripts/evaluation/run.sh
```

CMMLU 沿用 LMEH 5-shot、67 个学科。选择 `lmeh` 已包含 CMMLU。仅对 CSC 使用专项 LoRA，直接运行 `csc/run.sh` 时传 `LORA="$CSC_LORA"`。

### CSC 测试集

`CSC_DATASETS=core` 是原来的 CSCD-NS 与 LEMON-v2。用 `extra` 单跑新增部分，用 `all` 全跑，也可列出 `sighan15,ecspell,faspell_ocr` 等组合。新增范围在模型结果目录下多一级选择名称，独立分配 vN。

| 选择值 | 条数 | 数据与取数口径 |
|---|---:|---|
| `cscd_ns`、`lemon_v2` | 5,000、21,731 | 原有测试集，LEMON 七域宏平均 |
| `sighan` 或 `sighan13`、`sighan14`、`sighan15` | 1,000、1,062、1,100 | 本地简体修订版，按 `rsighan13/14/15` 分开出分，未做繁简转换 |
| `ecspell` | 1,500 | [ECSpell](https://github.com/aopolin-lv/ECSpell) 的 law、med、odw 测试集，各 500 条，三域分别报告并取宏平均 |
| `yacsc` 或 `yacsc_with_ge`、`yacsc_no_ge` | 各 2,550 | [YACSC](https://github.com/blcuicall/yacsc) 同一批句子的保留语法错误版和已修语法版，分别只纠拼写，分开报告 |
| `faspell_ocr` | 1,000 | [FASPell](https://github.com/iqiyi/FASPell/blob/master/data/ocr_test_1000.txt) 的 OCR 测试集 |

所有集合沿用下文的 CSC 统一评分，跨集合比较取各自的 `table_metrics` 和 `sentence_table_metrics`。合计行数包含 YACSC 的两种视图，不能作为独立句数。rSIGHAN13、14 与 YACSC 仓库目前公开的 SIGHAN-REVISED 各有 3 行差异，实验按本地数据包标记，勿与原始繁体 SIGHAN 混报。

### GAOKAO-Bench

使用 [OpenLMLab 2010–2022 年题集](https://github.com/OpenLMLab/GAOKAO-Bench) 的 `Data/{Objective_Questions,Subjective_Questions}` 和 `Bench/*Prompt*.json`。默认 `SPLIT=all`，可选 `objective` 或 `subjective`。单轮用户消息只拼题型提示与题目，0-shot，贪心生成，每次最多 2,048 个新 token。英语改错的 26 题先改写再比较两篇文章，第二次输出保存在 `correction/`。

- 客观题 1,781 组、2,944 小题。按上游规则抽取答案，缺答导致选项数不符时整组零分，物理多选有部分分。按分值加权，得分率见 `metrics.json` 的 `table_metrics.objective`。
- 主观题 1,030 道。默认只生成并导出 `grading_template.jsonl`。复制到新文件，在每行 `correction_score` 数组填入一位或多位阅卷人的分数，按题取均值。也可单独指定带 Swift 训练参数的本地裁判模型，采用上游无细则阅卷提示，无法唯一解析总分或分数越界时保留待评。脚本不调用付费 API。
- 每题得分见 `scores.jsonl`。未评完时 `subjective.pending` 记录待评数，`table_metrics.subjective` 为 null。两部分同轮全部评完后，`exam_scores` 才给出文理科各 750 分制的换算结果。报告阅卷分时应注明人工或本地裁判及模型。

```bash
# 只跑客观题
CUDA_VISIBLE_DEVICES=2 SPLIT=objective bash scripts/evaluation/gaokao/run.sh

# 以下两种阅卷方式任选其一，RUN_DIR 指向包含主观题的本次版本目录
RUN_DIR=/path/to/gaokao/v0 STAGE=score GRADES=/path/to/grades.jsonl bash scripts/evaluation/gaokao/run.sh
CUDA_VISIBLE_DEVICES=2 RUN_DIR=/path/to/gaokao/v0 STAGE=judge \
JUDGE_MODEL=/path/to/local/merged bash scripts/evaluation/gaokao/run.sh
```

## CGEC 数据与主指标

默认 `BENCHMARKS=nacgec` 在总入口表示 Dev 本地评分，`nacgec_test` 表示 Test 提交导出。子入口默认 NaCGEC `SPLIT=dev`、FCGEC `SPLIT=valid`：

```bash
# 沿用 MODEL、LORA、MODEL_NAME、GPU 等配置。
DATASET=nacgec SPLIT=dev bash scripts/evaluation/cgec/run.sh
DATASET=nacgec SPLIT=test bash scripts/evaluation/cgec/run.sh
```

Dev 读取 `nacgec.dev.ref.para`；Test 默认只读 `nacgec.test.input`，按原顺序生成 `nacgec.test.output`，不调用本地评分器。NaCGEC 官方已于 2023 年公开 Test gold，因此“官方没有 Test 参考答案”不成立；确需复现公开 Test 指标时显式设置 `REFERENCE_FILE=/path/to/nacgec.test.ref.para`。旧的隐式 Test gold 输入会在推理/评分前被拒绝，需新建运行；已有历史成绩不因默认协议变化就自动变成错误成绩。[官方说明](https://github.com/masr2000/NaCGEC)

FCGEC 主报 ChERRANT F0.5，F1 为补充；NaCGEC 有标签评分主报 ChERRANT 与 MaxMatch F0.5 算术平均，并保留两个评分器的 P/R/F0.5。当前分词和金标编辑构建口径写入结果，不把本地实现直接宣称为已验证的排行榜等价实现。

## 专项生成可靠性

C³Bench 默认上限：分类32、出处128、NER256、标点512、翻译1024；其任务环境变量及全局 `MAX_NEW_TOKENS` 仍可覆盖。Fùxì 全部21项任务统一2048 token，不再区分选择题与生成题；旧 `CHOICE_MAX_NEW_TOKENS`、`GENERATION_MAX_NEW_TOKENS` 及较低全局上限不作用于 Fùxì。实际预算逐条记录。修改预算后必须新建推理运行，旧32/1024预测只能作历史结果，不能被标为2048运行。

Fùxì 正式评分、裁判和空回答统计统一使用 `predict_answer`：只从不可变 `predict_raw` 去掉开头完整的空 think 块及外侧空白，保留非空推理、额外解释、原文复现、重复和截断正文。字段 `normalization_actions` 记录版本与动作。`STAGE=all` 运行推理和自动评分，不请求裁判 API；显式执行 `STAGE=judge` 请求裁判。人工校准可选，本轮按用户决定跳过，需标明未经人工校准。默认裁判 `gpt-6.2-sol`、地址 `https://api.openai.com/v1`，可覆盖。具体步骤见 [Fùxì 评测](ancient/FUXI.md)。

三类专项评分的 `inference` 均记录停止、截断、重复率及分任务统计，分母为全部样本。停止原因未知时不计作正常停止。CSC 的空答与生成状态取自原始回答 `predict_raw`，见 `inference.empty_output_source`。

### CSC 已有预测补评分

CSC 推理只保存完整 `predict_raw`，不删除原样输入、前缀或额外行，不生成 `predict_clean`。评分只读取原始输出；历史文件中的清理字段直接忽略，不修复或维护。报告不再生成 `cleaned`、`datasets_cleaned` 或 `cleanup`。

原句、参考和模型完整回答先统一等价标点。字符级按 CSCD-NS 逐位置计分。只对不等长预测取 ChERRANT 首条对齐路径，保留等宽替换，忽略插入、删除和非等宽替换。句级按 LEMON 统计错句检测和整句纠正。句级检测、纠正及 FPR 都使用投影前的完整回答，增删导致不等长时不能算整句命中。所有已返回的样本都参与，包括空答。原始预测保存在 `predict_raw`，字符级视图保存在 `predict_character`。PLOME 用 `plome_labels` 确定每个位置，UNK 记作一个未知字符，不得从输入或参考补字。

ChERRANT 使用显式栈回溯，保持原 first/all 候选及操作顺序，长重复输出不截断、不丢样本，也不通过提高 Python 递归上限规避。若此前推理完成而评分退出，同步评分代码后指定原结果目录，只补评分：

```bash
PYTHON="$PWD/.venv/evaluation/bin/python" \
RUN_DIR=/absolute/path/to/existing/csc/run/v1 \
STAGE=score bash scripts/evaluation/csc/run.sh
```

这一步不加载模型、不执行Dev验收。独立回归及完整ChERRANT边界检查保留在main。

## 下游评估

CSC、CGEC、Ancient 的 `STAGE=all|infer` 直接加载模型和指定适配器。自动流程不额外生成 Dev 答案。可在[专项训练说明](../train/downstream/README.md)中查看独立诊断命令。

## 实验表取数

LMEH 每次运行额外写入 `table_metrics.json`；其他评估的 `metrics.json` 增加 `table_metrics` 字段，原始指标保留。缺失任务保持空值，不当作 0 分，也不会自动把估算写入实测报告。

| 表格 | 取数口径 |
| --- | --- |
| 通用 benchmark | MMLU/CMMLU：harness 汇总 acc；ARC-Challenge：acc_norm；GSM8K：strict-match exact_match；SQuAD v2：F1 除以 100。全部为 0–1。 |
| CLUE 五组 | 语义理解与推理：AFQMC/CMNLI/WSC2020 acc 等权；分类：TNEWS/IFLYTEK acc 等权；一致性：CSL acc；词语：CHID acc；阅读：C3 acc 与 CMRC2018 F1 等权。全部为 0–1，这是本表的分组汇总，不是官方 CLUE 总分。 |
| CSC | `table_metrics` 报告字符级纠正 P/R/F1，`sentence_table_metrics` 报告未投影的完整回答句级纠正 P/R/F1，均为百分数。明细见 `datasets_character` 与 `datasets`，LEMON 逐域计分后等权平均。原始生成诊断见 `inference` 与 `raw`。 |
| CGEC | `score` 为主指标：FCGEC ChERRANT F0.5，NaCGEC 双评分器 F0.5 平均。`table_metrics` 同时保留 P/R/F0.5/F1，0–100；F1 只作补充。默认 FCGEC valid、NaCGEC Dev；默认 Test 导出不填分。 |
| C³Bench | 分类 acc、一级出处检索 acc、NER 微平均 F1、标点 F1、中文 corpus BLEU，0–100。检索其他层级仍在 `tasks.retrieval.levels`；当前评分是明确记录的重建协议，未证明等价于官方实现。 |
| PPL | `domain_token_ppl` 按政务/影视/通用/游戏/科技/金融填六域；`avg_domain_token_ppl` 为六域算术平均，对应表内 AVERAGE。正式整体 PPL 仍按总 NLL/总目标数计算，不能与六域平均混淆。Base/Char tokenizer 不同，跨 tokenizer 比较还需查看 BPC/BPB。 |

正式新实验三条路线均先完成 General-SFT，再训练独立专项 LoRA；模型名保留 INS 后缀。旧的原基座直接专项微调结果属于不同训练协议，应单独标注。C³Bench 的 `official_code_equivalence=false`：NER、层级出处、标点仍为内部重建口径，未经等价核验不得作为已确认官方分数。

## 生效生成配置与预测复用

自由生成统一 greedy，实验 seed 为42。LMEH 为 vLLM 引擎及每个生成请求显式设置 seed；专项 Swift 设置 Torch RNG、vLLM 引擎与 RequestConfig 的 seed。候选概率打分、PPL、任务预算与停止串不因这项修复而修改。

LMEH 每轮保存 `generation_config.jsonl`，专项保存在 `predictions.generation.jsonl`。记录按真实 dispatch 分组，包含请求信息、关键生效配置和捕获状态；HF 在停止条件构造处观察，vLLM 在引擎默认值合入后观察。Swift 生成前的配置标为 `prepared`，与实际观察的 `effective` 分开。manifest/predictor 的 `generation_trace` 汇总只覆盖当前进程 dispatch，追加日志保留此前尝试；它不表示所有复用样本均在本次重新推理。

专项预测身份新增 `generation_protocol`。已有预测若没有该标识，或与当前协议不同，推理入口会要求新建运行，不覆盖旧预测或把旧 seed 结果标成新协议。使用 `STAGE=all` 新建正式运行，或先 `STAGE=prepare` 再接续 `infer`；纯评分旧结果不经过此推理检查，旧成绩仍按原协议解释。

后端默认切换后，专项还会在读取成功预测或retry journal前核对manifest的实际backend：不同或未记录时拒绝复用，即使旧预测已complete也不会改标HF。同backend的已有HF结果可继续复用。此处只补齐后端绑定，模型/数据/裁判缓存的完整身份审查仍属于P0-07，不将本次修改冒称为全部复用问题闭环。
