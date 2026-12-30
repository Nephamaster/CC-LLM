# ACL 2027 · Qwen3-1.7B 拼写纠错实验

在 CC-LLM 根目录运行。默认结果目录为 `output/current/`，阶段训练位于 `output/models/train/controls/`。显式设置 `ACL_OUT` 时，结果和阶段训练一起写入指定目录。保留原始训练产物、历史评测和 experiment-table.xlsx。已有完整训练环境无需重装。评估环境补齐导表与字形分析依赖。

```bash
.venv/evaluation/bin/python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple openpyxl Pillow fonttools
bash scripts/acl2027/run.sh selftest
```

训练和评估默认分别使用 `.venv/train/bin/python`、`.venv/evaluation/bin/python`。可通过 `TRAIN_PY`、`EVAL_PY` 指定绝对路径。脚本使用本地模型。两台服务器均需同步 scripts、src、data/evaluation/csc、data/downstream/csc。五样例和音形分析需要 `output/models/build/Qwen3-1.7B-Base-Char/features/char_features.json`，可通过 `FEATURES` 指向同一份词典。BAAI 还需 data/instruction/{train,dev}.jsonl、既有训练目录和 Char CPT 缓存报告。切勿把本地只有配置文件的目录覆盖到远程权重上。

## 正式消融实验

按 [独立重训说明](ablations/README.md) 执行。每个模型分别从共同对齐断点开始训练。固定权重的诊断分数单独归档。

```bash
bash scripts/acl2027/run.sh ablate A02
```

## 阶段对照 · BAAI

先检查训练输入。check 逐个报告输入状态，某一路缺失时仍检查其他路径。--compare 在 CPU 逐张量比较 Full-0 和 Full-6B 的主干、嵌入及已保存的输出头。绑定权重未单存 lm_head 时以共享嵌入为准。缺文件或权重不同会明确失败。

```bash
bash scripts/acl2027/run.sh check
bash scripts/acl2027/run.sh check --compare
```

| 路线 | 父权重 | 约束 |
|---|---|---|
| char-align | Char-Align/v0-20261209-155014/checkpoint-3000 | 原 Char 对齐 |
| char-cpt | Char-Align-CPT/v2-20261220-194255 | 从 checkpoint_selection.json 的 global_step 取满一轮的末步，读取原缓存 preparation_report.json 的 100 亿目标数 |
| full-0 | Char-PGCA-Align/v0-20261126-185535/checkpoint-1572 | 指令阶段开启分支，检查九层输出 LoRA 和实际残差 |
| full-6b | phase2_60_40/adaptation/v0-20261211-162718/checkpoint-30867 | 60 亿终点 |
| full-10b | phase2_60_40/joint/v3-20261216-213858/checkpoint-20578 | 100 亿终点，首个种子复用历史实测，第二种子重新后训练 |

使用 `TRAIN_ROOT` 更改训练根目录。单独搬迁时可指定 `CHAR_ALIGN_MODEL`、`FULL_0_MODEL`、`FULL_6B_MODEL`、`FULL_10B_MODEL`、`CHAR_RUN` 和 `CHAR_REPORT`。Full CPT 父权重需要同目录的 cc_llm_state.json、Python 实现和 tokenizer。保留 v2 的训练状态、完整末步权重、args.json、checkpoint_selection.json。旧 14500 步没有纳入等预算比较。

**Char-CPT 继续原有训练。** 它占满八卡时只运行 CPU 预检。以下冒烟应在卡释放后执行，使用独立路径。Full-0 跑 10 步 INS、合并、10 步 CSC 及小规模 Dev 分片推理。正式训练前先看 jobs 和 smoke 目录中的报告，特别是 branch_learning.json 的九层更新及残差。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
DEV_LIMIT=16 CSC_BATCH=2 bash scripts/acl2027/run.sh smoke
```

**阶段对照** 在 tmux 内启动。脚本默认要求 Char 已有结束记录。可设置 `WAIT_CHAR_HOURS=80` 等待，超时不抢卡。确认预训练已释放显存。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash scripts/acl2027/run.sh baai
```

INS 按验证损失选择适配器，合并并写出模型和模板后直接接 CSC。CSC 独立选模后直接评估。历史验收文件仅作历史记录，不作为新流程的输入。

- 前四卡 char-cpt 与后四卡 char-align 并行，各自从父权重独立进行 INS 和 CSC。其后八卡先 full-0，再 full-6b。每段均重建适配器。INS 一轮有效批量 128，CSC 五轮有效批量 64，默认 seed 42。评估按可见 GPU 分片，按 ID 恢复顺序，整组完整后评分。
- 同一路线同种子重跑会检查已有适配器及选优记录，未完成训练从有效训练检查点继续。中断恢复需原数据、卡数与优化器状态。若 INS 已训练但合并失败，重做合并，保留旧目录。异常路线的依赖跳过，独立任务继续。记录见 `output/current/jobs/*.json`、`*.log`。最终状态有失败会返回非零。
- 单独重跑某条路线可用 `CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/acl2027/run.sh train char-cpt`。只补评用 `bash scripts/acl2027/run.sh baai-eval`。A07 用 `SECOND_SEED=43 bash scripts/acl2027/run.sh seed2`，只重做 Char-CPT 和 Full-10B 后训练。
- 结果组织为 `output/models/train/controls/<route>/seed-<n>/complete.json` 以及 `output/current/results/<name>/{metrics.json,predictions.jsonl}`。已有评测按相同参数续跑，改动样本范围、硬件分片或提示时请用独立 ACL_OUT。不要让两个进程写同一结果名。

## B · 学校单卡

学校机先部署 C-LLM。两个仓库按同级目录放置，下面在 CLLM 根目录运行。旧模型、数据和程序环境路径都可以覆盖。沿用历史本地 4B 的训练配方，规模改成 1.7B，作为独立外部路线。它与 CC-LLM 内部 Char 的词表、语料、训练预算及提示不同。

```bash
cd ~/Lab/CLLM
CLLM_OUT="$PWD/../CC-LLM/output/models/baselines/cllm"
export CUDA_VISIBLE_DEVICES=0
export BASE_MODEL=/absolute/path/to/Qwen3-1.7B-Base
export TIGER=/absolute/path/to/tiger_pt_zh.jsonl
OUT="$CLLM_OUT" bash scripts/train.sh --smoke
OUT="$CLLM_OUT" bash scripts/train.sh
```

已有 `data/processed/cpt/tiger_pretrain_zh_{train,dev}.jsonl` 时不需要原始 Tiger 文件。数据必须是完整版本。一卡默认每卡 batch 2，CPT 30,000 步 LoRA，CSC 10 轮 LoRA，各自合并重载。OOM 可在首次正式运行前设置 TRAIN_BATCH_SIZE=1。本轮只跑完整路线，缺少正式语料时先准备数据。详情见同级 CLLM/README.md。

等训练释放单卡后，在 CC-LLM 根目录执行。先从 BAAI 同步以下两个完整目录，连带权重、Python 文件、args.json、词表、adapter_config.json 和 adapter_model.safetensors。保持模型和 adapter 的对应关系，确认只是跨机路径变化后再启用搬迁选项。

```bash
cd ~/Lab/CC-LLM
export CUDA_VISIBLE_DEVICES=0
export FULL_INS="$PWD/output/models/train/Qwen3-1.7B-Base-Char-PGCA-Align-CPT-INS/phase2_60_40/v0/merged"
export FULL_CSC="$PWD/output/models/train/Qwen3-1.7B-Base-Char-PGCA-Align-CPT-INS-CSC/phase2_60_40/v0-20261219-135416/checkpoint-11000"
export ALLOW_RELOCATED_MODEL=1
export CLLM17="$PWD/output/models/baselines/cllm/csc/merged"
export QWEN_INS=/absolute/path/to/official-Qwen3-1.7B
DEV_LIMIT=256 CSC_BATCH=8 bash scripts/acl2027/run.sh bench
```

检查 dev/full-bare/metrics.json 的吞吐、异常和停止情况。学校和 BAAI 同一权重同一 Dev 样本生成后可用下述对比。跨机输出有差异时检查精度、模板和环境，固定权重诊断始终优先使用学校同机复跑的 full-bare 对照。

```bash
bash scripts/acl2027/run.sh audit --dev output/current/dev/full-bare/predictions.jsonl \
  --reference /path/to/baai/dev/full-bare/predictions.jsonl
# 全量复跑完成后还可对照历史测试输出
bash scripts/acl2027/run.sh audit output/current/results/full-bare/predictions.jsonl \
  --reference output/current/results/full-10b/predictions.jsonl
```

在同一终端声明已有的外部资源。缺少的变量留空。先检查已有预测，再决定是否运行模型。示例中 B01–B10 串行，B11、B12 单独启动。

```bash
export CSRP=/absolute/path/to/ChineseErrorCorrector4-4B
export CLLM4_PREDICTIONS=/absolute/path/to/cllm4.jsonl
export RELM_PREDICTIONS=/absolute/path/to/relm.jsonl
export PLOME=/absolute/path/to/plome
export PLOME_PY=/absolute/path/to/tf-env/bin/python
export SCOPE=/absolute/path/to/scope
export SCOPE_PY=/absolute/path/to/scope-env/bin/python
export REALISE=/absolute/path/to/realise-weights
export REALISE_PY=/absolute/path/to/realise-env/bin/python
bash scripts/acl2027/run.sh school
bash scripts/acl2027/run.sh layers
```

- 分别执行可用 `external`、`diagnose`、`fewshot`。缺资源的外部模型跳过，运行错误记录在 jobs。学校队列先跑裸输入作为参照，失败时跳过相关干预。零例和五例共用同一条纠错指令。Qwen3 和 Full 共用相同的五组示例消息。可通过 CSC_DATASETS 缩小范围，例如 `cscd_ns,lemon_v2,sighan,ecspell`，跨机分析必须使用相同 ID 范围。
- 去音、去形在构造 M0 前清除对应输入字段和有效性，去音还移除各级缺音标记。static 关闭三级编码和特征 KV，所有层直接读取 M0。off 及 early、middle、late 分别在输出投影后关闭全部或 9–11、12–14、15–17 层的残差。模型在退出干预后恢复。分支关闭不能代替独立 Char。早中晚干预不代表重新插层训练。
- [CSRP 4B](https://huggingface.co/twnlp/ChineseErrorCorrector4-4B) 使用模型卡专业纠错指令、512 上限和 1.1 重复惩罚。保留 raw_response 和提取后的最终回答。未结束的思考块计解析失败，空回答留在分母。
- [PLOME](https://github.com/liushulinle/PLOME) 读取 TF 标签模型、特征表和 best.ckpt。保留 `plome_labels` 逐位置标签和完整输出串。UNK 记一个未知位置，不匹配任何具体字。不会把字面量 UNK 按三个位置送入对齐。截断时保留已预测的标签位置，句级仍按实际完整输出计分。
- [ReaLiSe](https://github.com/DaDaMrX/ReaLiSe/blob/master/src/metric.py) 使用本轮的本地权重包，目录应包含 `csc_model.py`、`csc_tokenizer.py`、配置、词表和 `pytorch_model.bin`。用作者文本解码方式还原整句。
- [ReLM](https://github.com/gingasan/lemon) 的 `AutoCSCReLM` 使用本地完整权重和匹配的中文 BERT 词表。训练时使用软提示的旧 `PTuningWrapper` 路径仍可显式设置 `RELM_REPO`、`RELM_STATE`、`RELM_PROMPT_LENGTH` 和 `RELM_APPLY_PROMPT`。
- [C2EC](https://github.com/Jacob-Zhou/simple-csc) 需自行安装官方 lmcsc 和相应依赖，配置 C2EC_MODEL、C2EC_CONFIG、C2EC_PY。选择上游禁插删的 CSC 配置，再执行 `bash scripts/acl2027/run.sh c2ec`。记录实际底座。第三方隔离环境还需能导入 tqdm。
- 已有预测优先。用 `bash scripts/acl2027/run.sh audit /path/to/results.jsonl` 检查覆盖。输入每行必须含 id、src、tgt、predict_raw，原始最终回答不剔除长度异常。可用 `bash scripts/acl2027/run.sh evaluate --name relm --predictions /path/to/results.jsonl --sets sighan --resources "版本及训练说明"` 单独复算完整测试集。未完成的集合不出分。外部模型权重与数据许可需自行取得。

### 检索基线

- [RagID](https://github.com/ViTsing/RagID) 的 `ragid.predictor(repo, generate, pool, neighbors)` 使用作者仓库的两个解析函数。检索四例，末例替换成作者的固定正确句。按论文将上一轮候选及反馈放入当前问题，判别使用当前原句，避免示例变量覆盖。最多五轮，未通过时返回原句。记录输入、候选、完整判别、反馈和最终状态。检索库只用经评测集隔离的候选，不能直接把含 LEMON 和 ECSpell 的整库交给模型。
- [RAIR](https://arxiv.org/abs/2504.18938) 按论文做本地复现。ECSpell 先从本地库取四条信息，其他任务先直接纠错。长度不匹配时按原句与回答的长度反馈重新生成，一组五次后切换策略，第二组结束仍不等长时保留末轮预测。使用本地微调的 BGE-M3 和本地扩写语料，记录实际生成模型。

### CSC 五例提示

按顺序从 `csc_mix_dedup.jsonl` 取第 117、3、4、454、6 行（从 1 开始），分别为正确句、同音错字、形近错字、正确句和多处错字。只在构造提示时同步去掉第 1、3、5 组原句与答案的末尾句号，第 2、4 组保留句号。示例处理前后都排除和 Dev、测试集原句或答案重合的文本。待纠句及模型回答保留原样。

旧版五组全带句号，保留其原始结果。重测用独立目录，例如 `ACL_OUT="$PWD/output/current/fewshot-mixed" bash scripts/acl2027/run.sh fewshot`，模型和适配器按上文设置。比较两种模型前核对各自 `protocol.json` 中的 `examples` 完全相同。

### SCOPE 双遍纠错

[SCOPE](https://github.com/jiahaozhenbang/SCOPE/blob/main/finetune/train.py) 的目录中应有 `FPT/`、`models/`、`datasets/` 和 `scope.ckpt`。逐句做两遍 CIC。第一遍结果重编码后若长度变化，第二遍仍用第一遍的拼音。仅在第一遍修改处及相邻位置接收第二遍修改。rSIGHAN13 沿用作者预测步骤的“地、得”处理。SCOPE 与 ReaLiSe 使用作者的文本还原方式，去掉词片前缀，未知词写 U，按源词宽截断或用 x 补齐。统一评分直接用还原后的文本。

```bash
EVAL_PY=/path/to/eval-env/bin/python SCOPE_PY=/path/to/scope-env/bin/python CUDA_VISIBLE_DEVICES=0 \
bash scripts/acl2027/run.sh evaluate --engine scope --name scope \
  --model /path/to/scope --batch 32
```

旧复现结果只作历史记录。新实验请设置独立的 `ACL_OUT`，保留原始预测和解码 ID。模型环境用 `SCOPE_PY` 等变量指定，评分环境用 `EVAL_PY` 指定。

### B14、B15 的回答后处理

仅对 `full-zero` 和 `full-five` 的模型回答执行。生成结束后，若开头逐字匹配 `PROMPT`（包括最后的换行），去掉一次。原样返回的源句保留。不会搜索正文、删除示例或补回原句。只复述指令的空答仍参与评分。等价标点规范化和字符级投影都在剥离之后执行。

`predictions.jsonl` 中的 `predict_raw` 保存原输出，`predict_scored` 保存剥离后的文本，`prompt_stripped` 记录是否命中。`metrics.json` 的 `prompt_processing` 记录规则、命中数和处理前后的空答、不等长数量。旧任务若有独立的 `postprocessed/` 完整结果，配对分析与导表优先读取该目录。裸句、Qwen3 提示对照及其他基线不使用这一规则。

### ReLM 长句重测

按 [LEMON 作者测试命令](https://github.com/gingasan/lemon/blob/main/README.md#L186-L194)和 [run.py 默认值](https://github.com/gingasan/lemon/blob/main/run.py#L551-L557)使用总长 128、最多 62 个源 token，关闭小写转换。源序列截断后过滤 ID 6，掩码数只由源序列决定。只拼接掩码处的预测，跳过特殊 token，保留实际截断记录。

```bash
unset RELM_STATE
export RELM=/absolute/path/to/relm-m0.3-base
CUDA_VISIBLE_DEVICES=0 bash scripts/acl2027/run.sh evaluate \
  --engine relm --model "$RELM" --name relm --batch 128
```

可先用 `--sets dev --limit 64` 检查推理入口。CPU 运行用 `CUDA_VISIBLE_DEVICES=-1`。

## C · 复算和汇总

ACL 评分和配对分析采用 `native-sentence-cherrant-character-v3`。先做约定的回答提取和等价标点统一。句级及 FPR 直接使用完整答案。字符级使用 `predict_character`，只在长度不同时用 ChERRANT 提取等宽替换。所有已回包样本参与，空答、不等长、触顶、缺失请求另计。复算读取 `predict_raw`，PLOME 还需逐位置标签。原始输出不覆盖。

将 BAAI 和学校的 output/current/results 各自的模型子目录同步到同一分析机，保留 output/current/jobs、output/models/train/controls 的日志、状态与选择记录。先单独备份冲突的同名目录。分析机需要 NotoSansCJK-Regular.ttc 和 NotoSerifCJK-Regular.ttc，默认路径 /usr/share/fonts/opentype/noto，NOTO_DIR 可覆盖。缺字体可先用 GLYPH=0，形似分析将缺失。

```bash
bash scripts/acl2027/run.sh reuse
bash scripts/acl2027/run.sh compare char-cpt full-10b
bash scripts/acl2027/run.sh analyze
```

reuse 读取旧的 output/current/evaluation/csc 中 Base 与 60/40 Full 的已归档预测并调用 analyze。第二条只在两款模型预测都齐备时执行。analyze 自动处理已有配对并导出独立 output/current/reports/experiment-table.generated.xlsx，export 可单独导表。完整实验表按原工作簿的指标和提纲末版六表组织，不改写原始 xlsx。只有实际结果出现在数据表内。Coverage 单独标明缺口。CPT 曲线使用本轮 60/40 的续训边界，C Training 的耗时是该次日志会话，不能当作断点前后合计。历史数据对不上同一训练预算时请分组解释。

句级 Det 判断是否修改错句，Cor 严格比较未投影的完整回答与参考。空答和纯增删在句级仍算修改。无正确句时 FPR 留空。LEMON 七域、ECSpell 三域及 rSIGHAN 三年等权。差值按 right 减 left，同域逐句配对重采样 10,000 次。A/B/C 分别表示仅一方改动、双方改动且至少一方不等长、双方改动且都等长。T/S/D/U 分别是带调读音相交、仅去调后相交、无共同音节、缺读音。形似分析仅在 D 内，以各测试集和字体的第 75 百分位为界。overcorrection.jsonl 记录正确句上的误改。

B10/B11 为可选、独立的 HTTPS Chat Completions 兼容入口。没有默认服务、密钥或自动付费任务。先确认测试数据可外发、模型 ID、服务商单价和预算。只在明确同意后于本机配置 API_URL、API_MODEL、CSC_API_KEY 和 ALLOW_PAID_CSC=yes，显式调用 evaluate --engine api --batch 1 --name api-zero --prompt zero 或 api-five / five。一个测试集全量组合最多 37,493 条请求，两种提示共 74,986 条，不含人工重试。调用前自行确认模型支持 temperature=0 和 max_completion_tokens。不要将密钥写入仓库或日志。
