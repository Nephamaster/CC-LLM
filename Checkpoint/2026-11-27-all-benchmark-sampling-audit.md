# 全 Benchmark 采样策略审查

> 接续状态：用户随后授权的 SQuAD/共用生成策略、引擎seed和配置记录三项已完成本地修复，20项定向检查通过，真实服务器验收待执行。见 [实施记录](2026-11-27-generation-policy-seed-recording-fix.md)。下文保留修复前审查事实和证据，不将旧运行改标为新配置。

日期：2026-11-27。基线：`master / d5bcc588fcd33b1676d42a945732d92d01c4e0f0`。本次按用户要求检查全部评测入口、任务定义及本地可用结果；只做分析和文档记录，未修改评测实现、训练配置或原始输出，未执行远端推理、训练或裁判请求。保留 `command.md` 已有修改。

## 结论

**本仓库当前模型对照应统一全部自由生成 Benchmark 的有效解码策略，不能只修 SQuAD 的一处请求。** 统一应落实到实际推理入口并记录最终参数；任务自己的 Prompt、预算与停止串仍按既定协议保留。MMLU、CMMLU、ARC 和 CLUE 八个选择题任务使用候选概率打分，PPL 使用参考文本条件概率，均不属于自由生成采样。[1][2]

本次未发现其他已证实的非预期采样案例。**现有最终参数记录直接证实的是 Base-A 的三条 SQuAD：vLLM temperature=1，而 HF/Swift 为 greedy。** GSM8K、CMRC 的实际请求明确指定 `do_sample=false, temperature=0`；CSC、CGEC、C³Bench、Fùxì 共用的 Swift 入口明确传 `temperature=0`。后四类专项本地没有正式结果，当前只能确认源码和同版本配置转换，不能宣称已验收其服务器最终参数。[1][3]

此外确认两项共用边界：**LMEH 的 HF/vLLM 包装没有统一约束全部生成请求；记录的 seed=42 也没有显式传入 vLLM 引擎。** 因此建议以统一生成策略、后端参数转换和运行记录为一个修正范围，而非假定“每个 YAML 都写好了就不会再发生”。本次未实施修正。

## 检查范围和证据深度

对 `scripts/evaluation` 的全部正式入口及其调用链进行检查，包含总入口、PPL、LMEH 六个任务族及 CLUE 九个子任务、CSC、FCGEC/NaCGEC、C³Bench/Fùxì、外部裁判；补充检查 SFT 固定 Dev 生成与 P0-01 A/B/C/D。没有把第三方评分器当成生成器。

本地正式结果按模型和任务族选择最新数字版本，排除 smoke，不拿旧版本补最新缺失文件。共选中 12 个模型/任务族运行，其中 11 个 manifest 标记完成，Shared-SQuAD 未完成；核对 271 份任务配置，其中 266 份为 multiple_choice、5 份为 generate_until。完整扫描 267 个逐题 JSONL 文件，解析 129,866 条完整记录、3,734 个生成请求记录项，另记 6 个无法解析的尾行。[1]

这里的任务配置和记录会跨模型重复，记录行也可能受 filter 组织影响；上述数字表示扫描覆盖量，不是独立题目或实际 GPU 调用数。历史结果通常只有请求参数，没有最终 SamplingParams/GenerationConfig；最终参数验证另外依赖 P0-01 的 72 条记录。模型版本、后端、样本规模及证据层次分别保留，不能用源码声明替代运行事实。

## 全部任务的检查结果

| Benchmark / 路径 | 当前执行方式与参数 | 本地证据 | 当前判断 |
|---|---|---|---|
| PPL 六域 | 参考文本前向计算 NLL，不调用 generate | 当前 `ppl/metrics.py` 的完整路径 | 不采样，无需设置生成 temperature |
| MMLU，57 学科 | multiple_choice，候选 loglikelihood | 两模型最新配置及各 57 个逐题文件 | 不受此次自由生成采样问题直接影响 |
| CMMLU，67 学科 | multiple_choice，候选 loglikelihood | 两模型各 67 配置及逐题文件 | 同上 |
| ARC-Challenge | multiple_choice，候选 loglikelihood | 两模型配置与逐题文件 | 同上 |
| CLUE：AFQMC、TNEWS、IFLYTEK、CMNLI、WSC2020、CSL、CHID、C3 | 八项均 multiple_choice | 两模型最新全部配置；部分 Shared 逐题文件缺失/截断 | 不采样；本结论不代表其 Prompt/评分协议已通过 P0-04/05 |
| GSM8K | generation_kwargs 明确 false/0，预算 512 | Base 89、Shared 169 条完整请求；P0-01 实际配置 | 已明确 greedy，未发现 SQuAD 式缺省 |
| CLUE-CMRC2018 | QA 模板明确 false/0，预算 64 | Base 3219、Shared 131 条完整请求；P0-01 实际配置 | 已明确 greedy，未发现 SQuAD 式缺省 |
| SQuAD v2 | 自定义 Python 请求：生成 + unanswerable 的 loglikelihood；生成请求只补预算 256 | Base 126 条完整历史请求均缺解码字段；Shared 正式结果未完成；P0-01 最终参数 | 已确认配置问题。该任务的 loglikelihood 部分本身不采样 |
| CSC：CSCD-NS、LEMON 七域 | 通过共用 `TrainingTemplatePredictor`，RequestConfig temperature=0 | 当前入口；本地无专项正式结果 | 源码明确关闭随机采样，最终运行参数未验收 |
| FCGEC valid/test、NaCGEC dev/test | 同一 Swift 入口，temperature=0；提交导出也走相同推理 | 当前入口；本地无专项正式结果 | 同上，数据划分和评分/提交差异不改变此解码路径 |
| C³Bench 五项 | 分类、出处、NER、标点、翻译全部走 Swift temperature=0 | 当前子任务映射和共用入口 | 源码明确；分类任务在这里是生成答案，与 CLUE-C3 候选打分不同 |
| Fùxì 21 项 | 选择题、问答、翻译/解释、诗词/对联等全部走 Swift temperature=0 | 当前 21 项映射和共用入口 | 源码明确；其选择题也是先生成再提取，不等同 LMEH multiple_choice |
| Fùxì 外部裁判 | HTTP 请求显式 temperature=0、max_tokens=1024 | 裁判源码；本次未请求接口 | 请求参数已明确；单独作为裁判配置记录 |
| SFT 固定 Dev 验收 | RequestConfig temperature=0，之后转换为 HF GenerationConfig | 当前代码 + 同版本 Swift 配置函数检查 | 无同类缺省；不代表已通过模型生成质量验收 |
| P0-01 B/C/D、Shared-A | B 显式 do_sample=false；C/D 温度0；Shared-A 的 HF 路径实际 false | 原有真实 GPU 配置记录 | greedy 已被记录验证 |
| P0-01 Base-A | GSM8K/CMRC 温度0；SQuAD 温度1 | 九条实际最终 SamplingParams | 三条 SQuAD 确认未满足统一 greedy 目标 |

LMEH 的 vLLM loglikelihood 实现为获取 prompt logprobs 创建 `temperature=0, max_tokens=1` 的内部请求，用于候选概率计算；这不是按自由生成答案评分，不能把这些内部调用与 SQuAD 的随机续写混为一类。[2]

## 明确问题一：SQuAD 汇总配置不能代表实际请求

Base 的正式 `results.json` 中，SQuAD 的 `configs.squadv2.generation_kwargs` 写有：

```json
{"do_sample": false, "temperature": 0.0, "until": ["\n\n"], "max_gen_toks": 256}
```

但其 126 条本地完整逐题记录的实际 `arguments` 全部是：

```json
{"until": ["\n", "<|im_end|>", "<|endoftext|>"], "max_gen_toks": 256}
```

其中不仅 do_sample/temperature 缺失，任务停止串也来自真实 `construct_requests` 的换行，而非汇总配置中的双换行。这不是让本次审查去修改停止协议，而是说明必须以实际请求判定生效配置。[1]

调用链为 `BudgetedSQuAD2.construct_requests` → 上游 SQuAD2 自定义构造生成请求 → 项目仅追加预算 → chat_stops 追加特殊停止串 → HF/vLLM 后端。上游 Python 任务没有使用那份通用 generation_kwargs 来构造生成请求，所以不能只检查 `results.configs`、task.config 或 YAML。[2]

同版本 lm_eval 0.4.13 的缺省参数转换路径已在 [Base-A 补跑分析](../experiment/p0_01_generation/analysis/v1/report.md) 和 [参数探测记录](../experiment/p0_01_generation/analysis/v1/normalization_probe.json) 中复核：缺省分支产生 do_sample=false，却未写回 temperature=0；vLLM 随后移除 do_sample。本轮捕获的有效温度为 1，HF 为 greedy。历史正式运行缺少最终 SamplingParams，不能将该温度直接倒填为历史全部 11,873 题的实测值；可以确认历史请求走相同缺省条件，历史分数应保留为旧协议结果，不能当作已经验证的统一 greedy 结果。

## 共用问题二：当前没有统一的请求级生成策略

`StrictHFLM.generate_until` 和 `StrictVLLM.generate_until` 都只添加停止串并检查上下文长度，随后把任务参数交给上游。当前 GSM8K/CMRC 没有掉进同一问题，是因为任务请求本身明确传了 false/0；不是因为共用入口已经建立了统一策略。[2]

SQuAD 可直接复现这一缺口。未来替换任务定义或升级依赖时，若新请求缺省解码参数，也会重新依赖后端默认值。这是代码路径存在的共用缺口，不是已经观测到其他任务在采样。正式整改范围应覆盖两个共用 generation 入口和 P0-01 A 组的真实请求，而不能仅更新文档或 SQuAD 的汇总配置。

候选 loglikelihood、PPL 及任务指标计算不需要为统一采样而改变。LMEH 的 `EVAL_MODE=base/instruct` 使用同一后端包装，因此二者都应按生成请求落实策略；Prompt 模式不是该缺省问题的修正点。

## 共用问题三：seed 和最终配置记录不完整

LMEH manifest 记录 seed=42，`simple_evaluate` 也给 Python、NumPy、Torch、few-shot 传42。但 `build_vllm_backend` 没有显式传引擎 seed；本地同版本 lm_eval 的 VLLM 构造器默认 seed=1234，P0-01 捕获的实际 vLLM seed 也为1234、per-request seed=null。[2][3]

因此不能将 manifest 的42解释成“所有后端引擎均已使用42”。对于 greedy，单独改变 seed 通常不改变 Token 选择规则；它不是已发现两条 greedy 分歧的根因证据。但只要允许或意外进入采样，真实引擎 seed 就是实验身份的一部分，应明确区分并记录。

LMEH 正式结果未保存每条最终 SamplingParams/GenerationConfig，故无法用历史记录全量核对最终参数。下游 identity 虽写 `decoder=greedy`，也没有保存完整的后端最终配置。当前 P0-01 已能捕获这些字段，可作为完善正式记录的参考。判定统一时应核对有效行为：HF 最终 `temperature=1` 且 `do_sample=false` 仍是 greedy，不能只以字段字面是否都为0判断。

## Swift 共用路径检查

所有专项都由 `TrainingTemplatePredictor.__call__` 创建 `RequestConfig(max_tokens=budget, temperature=0, stream=False)`，没有按 Benchmark 分叉选择其他温度。P0-01 C/D 和 SFT Dev 也显式传0。[2]

本地现有 ms-swift 4.6.1 的两条转换路径均检查过：TransformersEngine 将温度0转换为 `do_sample=false`；VllmEngine 直接把请求温度0放入 SamplingParams。RequestConfig 的 num_beams 默认1、n默认1。不能因为 HF 最终把 temperature 字段改回1，就断定它进入了采样。[4]

实际执行本地 `prepare_generation_config` 两次：分别让模型默认 do_sample=true/temperature=0.8，以及 do_sample=false/temperature=1，再传入同一个 temperature=0 请求，二者最终均为 `do_sample=false, num_beams=1, temperature=1, top_p=1, top_k=50`。该检查使用 Python 3.14、ms-swift 4.6.1、Transformers 5.22.2、Torch 2.15.0+cpu，验证的是配置转换，没有加载模型、运行 GPU 或复测服务器专项后端。

其他参数如 repetition_penalty 仍可继承模型配置，本地专项又没有最终配置记录。当前没有发现其跨模型不一致的实测证据；如果后续要声明“完整生成协议统一”，应明确约定这些字段，并保存最终值，而非只写一个 greedy 标签。

## 建议的统一口径与最小修正范围

本次提出下列范围供后续实施，未修改实现：

1. **统一自由生成的有效行为。** 当前模型对照使用 greedy、单返回序列；HF 为 do_sample=false、num_beams=1，vLLM 为 temperature=0。在真实请求送入两个 LMEH 后端时落实，不依赖 task.config 或模型默认值。专项 Swift 的温度0逻辑可以保留，并纳入同一口径校验。
2. **明确协议字段。** 记录实际预算、EOS、任务停止串、Cache、重复惩罚、输出序列数等；不为统一采样而统一所有任务的长度或停止串。不同 Tokenizer 使用各自正确 EOS IDs，不强行统一数字 ID。当前 GSM8K512、CMRC64、SQuAD256及专项预算仍各有任务含义。
3. **统一并准确记录随机种子。** 保留当前42的实验约定，显式传给实际引擎；同时记录 evaluator seed、引擎 seed、request seed，避免一个字段代表多层设置。
4. **让运行记录能证明策略。** 记录最终有效配置、实际停止原因和原始 Token，至少按同配置任务组保存代表记录并标明覆盖范围。新解码策略应进入实验身份与预测复用检查；保留旧结果，不能用整改后的策略标签重标旧预测。
5. **用小范围验收确认后再重跑。** 先以固定输入验证 SQuAD 缺省请求也会在两个后端落为 greedy；同时回归 GSM8K、CMRC，证明现有明确参数未被破坏。候选概率任务和 PPL 不改变。补齐后再决定哪些正式任务需要重跑，而不是先重跑全部 Benchmark。

当前确定需要重新建立受控比较的是 Base-SQuAD；已经存在的两条 Base greedy 分歧仍归 P0-06，模型不终止的训练/权重归因仍归 P0-03。此次采样审查不能代替 CLUE 协议整改，也不能据此把 CMMLU 的候选排序退化归因于随机采样。

## 覆盖限制、验证和接续

- Shared-SQuAD 最新正式运行无完成结果；Shared-CLUE 最新缺 AFQMC、TNEWS、CHID、C3 逐题文件，CMNLI/CMRC/IFLYTEK 存在无法解析末行。两模型 GSM8K 与 Base-SQuAD 逐题文件也有截断。这些只限制本地可核对范围，不能据此断定服务器原始文件损坏。未用旧版本填充。
- 初次离线扫描遇到截断 UTF-8 导致解码中断；扫描器已改为逐行读取二进制，在解析处分别记录 Unicode/JSON 错误，完整重跑后得到上述129,866条和6个坏行。没有修改、补写或忽略未记录的输入行。
- 标准库扫描读取全部选中的267文件、271份配置和72份P0最终参数；Swift配置转换两种输入检查通过。未执行模型推理、正式评分、云端请求或远端训练。当前源码检查与本地函数执行不冒充服务器完整验收。

复算：

```bash
PYTHONDONTWRITEBYTECODE=1 python -B \
  experiment/p0_01_generation/analysis/v1/all_benchmark_sampling_audit.py \
  --output /tmp/cc-all-benchmark-sampling-audit.json
```

主证据与代码：

1. [全量扫描核算 JSON](../experiment/p0_01_generation/analysis/v1/all_benchmark_sampling_audit.json)、[扫描脚本](../experiment/p0_01_generation/analysis/v1/all_benchmark_sampling_audit.py)。`runs` 保存每运行、任务配置、文件完整行数/错误行/请求变体；`p0_effective_config_records` 保存72条的最终解码方式和原文件行号；`generation_source_calls` 保存入口参数位置。
2. [总入口](../scripts/evaluation/run.sh)、[LMEH 后端](../scripts/evaluation/lmeh/backend.py)、[任务构建](../scripts/evaluation/lmeh/protocol.py)、[SQuAD 请求](../scripts/evaluation/lmeh/squad.py)、[CMRC QA 定义](../scripts/evaluation/lmeh/tasks/clue/_qa_template_yaml)、[专项共用推理](../scripts/evaluation/inference.py)、[PPL 前向评分](../scripts/evaluation/ppl/metrics.py)、[古汉语任务映射](../scripts/evaluation/ancient/prepare.py)、[外部裁判](../scripts/evaluation/ancient/judge.py)。
3. [P0-01 最终参数核算](../experiment/p0_01_generation/analysis/v1/audit.json)、[Base-A 原记录](../experiment/p0_01_generation/runs/v0/base/A/v1/generations.jsonl)、[LMEH evaluator seed 设置](../scripts/evaluation/lmeh/run.py)。
4. 本地包源码在 `/tmp/cc-p0-01-20261126-env/lib/python3.14/site-packages/`：`lm_eval/models/vllm_causallms.py`、`huggingface.py`、`utils.py`；`swift/infer_engine/utils.py`、`transformers_engine.py`、`vllm_engine.py`、`protocol.py`。版本与服务器0.4.13/4.6.1一致，包文件内容身份未核对；上述 CPU 配置检查仅用于解释转换，实际 GPU 依据仍是P0记录。
