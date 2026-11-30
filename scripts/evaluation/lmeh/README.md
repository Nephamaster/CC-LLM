# 通用 benchmark

```bash
MODEL=/path/to/merged-ins MODEL_NAME=Qwen3-Base-PGCA-CPT-INS \
EVAL_MODE=instruct BENCHMARK=all bash scripts/evaluation/lmeh/run.sh
```

可选任务：`mmlu`、`arc`、`squadv2`、`gsm8k`、`cmmlu`、`clue`。MMLU、CMMLU、GSM8K 使用 5-shot，其余使用 0-shot；ARC 仅运行 Challenge。

默认 `EVAL_MODE=instruct`：所有通用主结果使用训练后的 Chat 模型，通过模型保存的 `args.json` 恢复 Swift 非思考模板。Few-shot 固定为 user/assistant 多轮消息，不使用 tokenizer 的默认思考开关猜测格式。每个 Prompt 都核对渲染后的 Token IDs；前 32 个写入 `chat_prompts.jsonl`，harness 的逐样本结果另保留实际上下文。生成统一增加 im_end/endoftext 停止串，任务自身的停止串和生成上限继续保留；manifest 记录模式、消息组织和实际检查数量。

原始 Base/CPT 的补充对照显式设置 `EVAL_MODE=base`，此时 `apply_chat_template=false`、`fewshot_as_multiturn=false`；不能把这套结果与 Instruct 协议混为同一组。两种模式均保持相同题目、shot 数和随机种子。

任务数据和 SQuAD v2 评分器通过 `HF_ENDPOINT=https://hf-mirror.com` 获取，下载后复用 Hugging Face 缓存。除下述CLUE core-v2/full-v2明确固定数据快照外，旧任务按当前来源解析，不要求在项目数据包中保存通用 benchmark。GSM8K 最多生成 512 token，SQuAD v2 最多生成 256 token。

CMMLU 通过 HF 缓存获取官方 `cmmlu_v1_0_1.zip`，用内置 CSV 加载器直接读取各学科的 Dev/Test，不执行已被新版 datasets 移除支持的 `cmmlu.py`。保持 67 学科、Dev 5-shot、原提示与指标；忽略 CSV 索引列，并保持题目、四个选项和答案均为字符串。指令数据去污染也复用这套任务配置，无需降级 datasets 或更换数据集来源。

只检查任务数据能否通过镜像加载：

```bash
STAGE=check BENCHMARK=all bash scripts/evaluation/lmeh/run.sh
```

常用参数：

```bash
INFERENCE_BACKEND=hf|vllm|auto
TENSOR_PARALLEL_SIZE=4
BATCH_SIZE=32
MAX_LENGTH=8192
LIMIT=10                 # 仅冒烟
```

每次运行自动创建新的 `vN` 结果目录。

## CLUE：首批四任务整改（core-v2）

完整九任务实现已接入下述`full-v2`；core-v2保留作为首批四项独立回归入口。

`CLUE_PROFILE=core-v2` 是独立的TNEWS、CMNLI、CSL、CMRC2018四任务分组，尚不是完整九任务新协议。TNEWS/CMNLI/CSL使用固定来源的显式选项Gen，CMRC采用官方v5-special指标语义和上游“答案是”抽取；EM主报，F1补充。其余五项尚未迁移，旧九项只作为 `CLUE_PROFILE=legacy` 复现入口保留，终端和manifest会标明legacy的私有CMRC评分，不与新结果混合。

示例是以后手动执行的固定小样本检查，不是本轮已执行的真实模型验收：

```bash
# 官方模型：原生非思考Tokenizer模板，不要求训练args.json或Swift。
CUDA_VISIBLE_DEVICES=1 BENCHMARK=clue CLUE_PROFILE=core-v2 \
CHAT_TEMPLATE_SOURCE=native MODEL=/path/to/Qwen3-1.7B MODEL_NAME=Qwen3-1.7B \
LIMIT=8 bash scripts/evaluation/lmeh/run.sh

# CC-LLM INS：恢复实际保存的训练模板（默认training）。
CUDA_VISIBLE_DEVICES=1 BENCHMARK=clue CLUE_PROFILE=core-v2 \
MODEL=/path/to/Base-INS MODEL_NAME=Base-INS \
LIMIT=8 bash scripts/evaluation/lmeh/run.sh
```

本阶段要求单独选择 `BENCHMARK=clue` 和instruct模式；主后端统一HF、验收batch1。四项均0-shot、greedy/seed42/单beam/Cache On、128新Token上限，无换行截停或强制EOS。预算是项目工程选择，不是官方CLUE要求。源Prompt/映射/抽取出处见 [PROVENANCE](tasks/clue_core/PROVENANCE.md)，新数据固定为 `clue/clue@28178267a609dd08bdc703dd6c931dfc2c2f4431` 的完整validation；启动时核对行数与ClassLabel语义顺序，不换FewCLUE或静默丢题。`LIMIT=8`表示每项8条（共32条），仍标smoke_only，不能当作全量成绩。

CMRC按官方中英混合分词使用 `nltk.word_tokenize`。需提前在已授权的环境中备好官方 `punkt_tab` 数据（旧NLTK使用punkt），可设置 `NLTK_DATA` 为自己的私有资源目录；下载方式见 [NLTK数据安装说明](https://www.nltk.org/data.html)。若代理/网络策略阻断，按环境许可离线安装官方资源，不禁用安全检查或回退近似分词。缺资源会在加载模型前失败并保留未完成manifest。运行中记录NLTK版本和实际资源摘要，跨模型比较应保持这些一致。

新输出位于 `outputs/evaluation/clue_core_v2/<MODEL_NAME>/[RUN_NAME/]vN/`，保留任务/源码摘要、数据revision/feature顺序/fingerprint、实际模板来源及原生模板摘要、有效生成配置、Harness样例、逐任务结果。`table_metrics.json`不生成九项或官方CLUE总分；`diagnostics.json`只为三项分类保存固定标签空间上的分布、混淆矩阵和Macro-F1（无定义分母取0、invalid计入错误和原总分母）。正式Acc/EM不被Macro-F1替代；空答/非法字母不作默认类别回填。配置捕获不完整时core运行不会标完成。

core-v2只覆盖四项。其余五项现已接入独立full-v2，但官方/Base/Shared真实GPU或全量新成绩仍未产生。

本地回归（仅临时小模型和固定数据，数据下载被夹具替换，不证明完整官方数据运行通过）：

```bash
NLTK_DATA=/your/official/nltk_data PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /your/test/python -B -m scripts.evaluation.lmeh.test_clue_core
```

单卡 vLLM 评估需设置 `CUDA_VISIBLE_DEVICES=<索引> TENSOR_PARALLEL_SIZE=1`；HF 后端不使用该 TP 参数。

## CLUE：完整九任务（full-v2）

显式设置`BENCHMARK=clue CLUE_PROFILE=full-v2`。复用core四项定义，新增AFQMC、IFLYTEK、WSC、CHID、C3；统一HF/batch1，固定同一原CLUE revision，只读取validation文件。`full-v2`独立输出到`outputs/evaluation/clue_v2/`，不与legacy/core结果混用。

IFLYTEK显示119个原官方完整中文类别名称，strip外空白后精确匹配；WSC保留原指代文本与标注；C3保留原来的2/3/4选项，不补NULL。CHID每个Harness文档为一个原组，对所有空位×10个字母计算条件LL，再按官方baseline的组内greedy无复用分配；记录完整矩阵，总分用正确空位数/总空位数。`LIMIT=8`对CHID表示8个完整组。字母LL与短选项是明确记录的适配，不声称是官方强制规则。[来源](tasks/clue_v2/PROVENANCE_FULL.md)。

full运行校验九任务完整样例覆盖，额外输出`chid_predictions.jsonl`，包含组/空位ID、原段落、候选池、gold/pred及逐候选分数；七项分类诊断不含CMRC和CHID。只有逐任务分数，没有官方CLUE总分。

学校三模型小样本的单条运行命令和失败归档见[执行说明](../../../experiment/p0_05_clue_full/README.md)。不自动全量重评或训练。回归入口为`python -B -m scripts.evaluation.lmeh.test_clue_full`，使用与core相同的测试依赖及NLTK资源，覆盖core已有检查与新增分组/短选项行为；CPU夹具回归不代表真实GPU质量验收。

## 生成策略、seed 与配置记录

所有自由生成请求在共用后端入口明确使用 greedy、单返回序列。SQuAD 的实际 `construct_requests` 也显式设置 `do_sample=false, temperature=0`，不依赖 Python 任务的汇总配置。预算、任务停止串及候选 loglikelihood 评分保持各自协议。

实验 seed 统一为42：evaluator/few-shot 与 vLLM 引擎、生成请求分别显式设置。manifest 的 `seeds` 区分这些层次，`actual_model.engine_seed` 记录 harness 后端接收的引擎值。HF 的 RNG 由 evaluator 设置；不将 seed 作为不受支持的 HF generate 参数传入。

每轮新增 `generation_config.jsonl`，按真实生成 dispatch 追加关键生效参数。HF 在长度及停止条件解析后捕获；vLLM 在合入引擎默认值后捕获，并同时保留传入的采样参数。日志不复制 Prompt 或完整训练 args。`phase=dispatch_end` 的 `effective_config_observed` 说明本次是否实际捕获，异常只记录类型，钩子会恢复。

manifest 的 `generation_protocol` 标识解码协议，`generation_trace` 给出日志路径和本进程捕获覆盖。候选概率任务没有自由生成时，`generation_calls=0, all_calls_observed=null`；未捕获时不会用请求值冒充生效值。HF 最终温度字段为1但 `do_sample=false` 仍表示 greedy。
