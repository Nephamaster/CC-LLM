# Fùxì 评测

全部21个任务使用2048 token预算。正式选择题指标仍是官方提取器上的生成式Accuracy；条件似然另存为诊断，不混入正式分数。默认HF后端，批大小由 `BATCH_SIZE` 控制。

`predict_raw` 保留框架返回的完整文本；`predict_answer` 只移除外侧空白和开头一个完整的空 `<think>…</think>` 块，`normalization_actions` 记录 `fuxi-answer-v1` 及动作。非空思考、重复、解释、截断和原文复现全部保留。自动评分、裁判、正文空回答和正文重复统计都使用同一正文；健康报告另保留raw视图。框架返回文本不等同于逐token原始输出，不能凭空think断言模型主动生成了思考。

## 1. 新预算推理

从项目根目录执行，填写已训练模型和ACT Adapter：

```bash
CUDA_VISIBLE_DEVICES=0 \
MODEL=/absolute/path/to/INS/merged \
LORA=/absolute/path/to/ACT/checkpoint \
MODEL_NAME=本次ACT模型名 \
DATASET=fuxi FEWSHOT=0 BATCH_SIZE=4 \
RUN_NAME=fuxi-2048-v1 \
bash scripts/evaluation/ancient/run.sh
```

`all` 只运行准备、Dev验收、推理和自动评分，不调用裁判API。质量未通过的诊断运行可显式设置 `DEV_CHECK_MODE=report`，报告会保留该状态，不能称为正式验收通过。

新推理记录prompt及生成token IDs、输入长度、终止token和EOS观测。Swift返回的IDs已删除pad；pad与EOS相同时，缺少明确EOS不能直接判为“没生成EOS”，会记录unknown。生成trace另存模型返回的完整序列（可能含batch padding）、实际生成调用参数；能捕获时还保存解析后的停止条件。用报告中的source区分生成边界参数、解析后的条件和请求配置，未观测不会伪造。

Fùxì续跑会比较模型/Adapter路径、相关文件大小与修改时间、配置值、模板、batch及生成协议，并直接比对输入、参考与Prompt内容。不使用哈希或依赖锁；文件元信息不能证明权重逐位不变。旧32/1024运行拒绝混入新2048推理。纯规范化补评分可以复用旧raw，但保留其历史生成预算。

## 2. 旧预测补评分

不加载模型、不重新生成，原始预测保持不变：

```bash
PYTHON="$PWD/.venv/evaluation/bin/python"
SOURCE=/absolute/path/to/old/fuxi/run/vN
OUT="$("$PYTHON" -B -m scripts.evaluation.runs "$PWD/output/current/validation/fuxi_rescore")"
"$PYTHON" -B -m scripts.evaluation.ancient.score \
  --input "$SOURCE/input.jsonl" --predictions "$SOURCE/predictions.jsonl" \
  --output "$OUT/metrics.json"
```

输出 `predictions_answer.jsonl`、`metrics.json`，记录规范化、预算、raw/answer健康度及评分实现。BLEU为中文分字的sentence SacreBLEU算术平均；对联/词牌只评句式和字数，不评完整文学质量。未裁判任务保持pending，不计算不完整的综合分。

## 3. 可选的裁判校准

本轮用户已选择跳过人工标注，可直接执行第4节全量裁判，不要求填写review.csv。结果应记录“未经人工校准”；以下工具保留作可选研究用途，不是运行门槛。

先导出两模型同题、按任务分层、盲化的样本：

```bash
.venv/evaluation/bin/python -B -m scripts.evaluation.ancient.calibration export \
  --predictions /path/to/base/predictions.jsonl \
  --predictions /path/to/pgca/predictions.jsonl \
  --output "$PWD/output/current/validation/fuxi_calibration" --per-task 15
```

新版本目录内的 `review.csv` 每任务每模型15条，两模型共300条。只填写 `human_verdict`（Y/N）与notes；不修改题目、参考、预测和ID。`sources.json`保存盲化来源，API裁判Prompt不包含模型身份。

应对本次要正式报告的预测运行抽样。若先用旧预算答案校准接口/rubric，新2048答案产生后需重新抽取并复核；旧答案的判决不能当新答案判决复用。

默认模型按项目要求为 `gpt-6.2-sol`，接口为OpenAI Chat Completions。模型可用性须在实际账号上验证，不会自动替换成其他模型。通过环境变量或CLI覆盖：

```bash
export JUDGE_MODEL=gpt-6.2-sol
export JUDGE_BASE_URL=https://api.openai.com/v1
read -r -s -p 'OpenAI API Key: ' JUDGE_API_KEY
export JUDGE_API_KEY
CALIBRATION=/path/to/calibration/vN
.venv/evaluation/bin/python -B -m scripts.evaluation.ancient.judge \
  --predictions "$CALIBRATION/judge_inputs.jsonl" \
  --output "$CALIBRATION/judgments.jsonl" \
  --judge-model "$JUDGE_MODEL" --base-url "$JUDGE_BASE_URL"
.venv/evaluation/bin/python -B -m scripts.evaluation.ancient.calibration check \
  --directory "$CALIBRATION" --judgments "$CALIBRATION/judgments.jsonl"
```

也接受 `OPENAI_API_KEY`。请求默认只发送 `max_completion_tokens=1024`，不预设temperature，避免模型不支持该参数；需要时显式设置 `JUDGE_TEMPERATURE`。支持Structured Outputs的模型可显式设置 `JUDGE_STRUCTURED_OUTPUT=true`；不支持时会保留API错误，不会静默回退。纯文本必须精确返回Y/N；拒答、非法格式、长度截断和传输错误均为pending，不作为N。

默认4并发、每分钟60请求、最多3次重试、120秒超时；分别可用 `JUDGE_WORKERS`、`JUDGE_REQUESTS_PER_MINUTE`、`JUDGE_RETRIES`、`JUDGE_TIMEOUT` 覆盖。重试仅用于限流/服务端错误/网络错误；请求参数错误、认证失败或模型不存在会停止并明确报错。续跑只补失败项，直接绑定正文、instruction、输入、参考、rubric及模型参数，不按ID盲目复用。密钥不写入产物。

## 4. 全量裁判与汇总

对两模型分别执行。选择跳过人工校准时，保留该状态说明，不能声称已验证人机判分一致性：

```bash
DATASET=fuxi RUN_DIR=/absolute/path/to/current/fuxi/run/vN \
STAGE=judge bash scripts/evaluation/ancient/run.sh
DATASET=fuxi RUN_DIR=/absolute/path/to/current/fuxi/run/vN \
STAGE=score bash scripts/evaluation/ancient/run.sh
```

每模型10项任务共4503条需裁判，两模型9006条有效判决，另有校准和重试请求。Prompt包含原始instruction、task input、参考及统一规范化正文；开放创作不要求与参考逐字一致。此结果标注为“Fùxì + 指定OpenAI Judge协议”，不是上游专用裁判模型的原始LACC。

## 5. 条件似然诊断

使用同一个完整INS模型与ACT Adapter、同一训练模板，分别计算A/B/C/D的条件对数似然。单token选项复用一次前向，多token选项累加逐token对数概率，不计EOS、不作长度归一化；不生成答案。

```bash
CUDA_VISIBLE_DEVICES=0 .venv/evaluation/bin/python -B \
  -m scripts.evaluation.ancient.choice_diagnostic \
  --input /path/to/fuxi/input.jsonl \
  --model /path/to/INS/merged --adapter /path/to/ACT/checkpoint \
  --output "$PWD/output/current/validation/fuxi_choice_likelihood"
```

默认覆盖三个选择题任务，`--limit`仅供小规模连通性检查。新版本目录保存模板、候选token IDs、逐题prompt IDs、分数和任务准确率。这是诊断协议，不能覆盖生成式正式指标。
