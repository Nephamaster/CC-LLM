# P0-02：官方模型两条生成路径一致，CLUE固定标签不能单独归因CC-LLM

分析日期：2026-11-30。学校下载包 [v0.tar.gz](../../runs/v0.tar.gz) 的prepare/A/B均complete，18条生成和48条分类记录齐全，0次训练更新。原包及原始记录保留，本轮只进行本地独立审计和内容分析。

**官方Qwen3-1.7B在本轮Harness-HF与原生HF下，9/9题输入和生成Token IDs完全相同；每组8/9题输出EOS，另一题由请求中的换行停止串截停，0/9重复、0/9预算截断。** 这不支持“当前HF/Harness路径对所有模型都有相同的不终止故障”。它也不完成HF/vLLM或批量/Cache的一致性验收，那仍属于P0-06。

**当前CLUE协议下，官方模型也出现TNEWS全选news_story、CMNLI全选中立、CSL全选是。** 因此不能把此前CC-LLM的固定类别预测直接当作其权重损坏或PGCA负作用的证据。该现象提示应优先审查Prompt、候选标签和评分方式是否适合任务；它本身不能证明协议一定错误，更不能证明PGCA一定无问题。

**本轮可以完成P0-02，下一步应进入P0-04的CLUE协议调研与确认。** 不需要再次补跑官方参考，也没有依据把当前现象直接转化为大规模重训决定。

## 1. 对照身份和范围

- 九题沿用P0-01的题目、few-shot消息、原任务停止串和GSM8K512/CMRC64/SQuAD256预算；从原消息重新应用官方原生 `enable_thinking=False` 模板，含空think前缀，没有套CC-LLM模板或额外加拒答提示。
- A/B依次在同一A6000物理GPU1运行；BF16、SDPA、单样本、greedy、seed42、Cache On，EOS集合均为151645/151643，单beam/单返回，无强制EOS或额外重复惩罚。真实有效配置、上下文IDs和停止事件均已核对。
- Harness记录temperature=0.6、native为0.0，但双方do_sample=false，均为greedy；Harness按总max_length控制预算，native使用max_new_tokens。最终MaxLengthCriteria总长度逐题等于Prompt长度+既定预算，没有把字段表示差异当成真实采样或预算不一致。
- 六类CLUE各8条，共48条/1144个候选；是按原记录顺序取的定向小样本，非均衡或代表性抽样。Shared只在4个任务有同题记录，共32/48可用，另外两项不以旧版本补齐。
- 学校实际依赖：Python3.12.9、Torch2.14.0+cu130、Transformers5.20.2、lm_eval0.4.13、Swift4.6.1、vLLM0.33.0、Accelerate1.15.0、PEFT0.20.0。Swift/vLLM虽然安装，但未参与此次推理路径。三进程运行时记录一致，加载类为Qwen3ForCausalLM，未报告unexpected keys。

原生模板及4份模型/Tokenizer配置摘要与本地官方Tokenizer快照一致；11份工具/公共调用者源码摘要与当前本地文件一致，冻结输入摘要一致。远端Git身份和下载commit不可用，未计算完整权重哈希，因此不声称做了逐权重的官方来源认证。[模型元数据](../../runs/v0/model.json)、[实验配置](../../runs/v0/experiment.json)。

## 2. 生成停止正常，不代表每题内容或答案格式正确

每题A/B原始IDs相同，以下只列一份结果；两条路径是同9个问题的重复观察，不能算18道独立题。[九题内容复核](manual_review.json)。

| 样本 | 新Token数 | 结束方式 | 内容/格式观察 |
|---|---:|---|---|
| GSM8K/0 | 104 | im_end | 18，与参考一致，含#### 18 |
| GSM8K/19 | 198 | im_end | 错答2 mph，参考6 mph；未扣除已用2小时 |
| GSM8K/40 | 117 | im_end | 关键数字8正确，但没有####格式 |
| CMRC/0 | 5 | im_end | 光荣和ω-force，与给定参考一致 |
| CMRC/1 | 10 | im_end | 任天堂游戏谜之村雨城改编，包含关键信息但比参考“村雨城”长 |
| CMRC/4 | 15 | im_end | 包含锣鼓点，但输出整句 |
| SQuAD/0 | 10 | im_end | 包含France，输出带Markdown的整句 |
| SQuAD/3 | 88 | im_end | 包含Rollo，但继续给出长解释 |
| SQuAD/6 | 44 | 换行停止，无EOS | 指出France并非region，随后尝试重解释问题，在冒号后被截停 |

GSM8K/19全程允许12/4=3小时，已用2小时，剩余6英里只剩1小时，答案应为6 mph。模型却把剩余路程也分配了3小时。这个例子清楚区分“能正常结束”和“算对”。GSM8K/40虽数字正确，但不能把它等同于既有strict提取格式通过。本轮未重新计算正式任务分数，也不制造九题统一准确率。

SQuAD/6给定参考为unanswerable。模型先指出问题前提不成立，随后输出“could be interpreted as:”并换行，触发已有的任务停止串。不能据此认定已完成当前SQuAD不可回答判定；本轮没有计算no_answer_probability或EM/F1。它同时说明换行停止规则可能截断多段答案，这应在协议审查中保留，不能误说成EOS未被推理引擎处理。

该题A/B的processed_text不同，但只是Harness移除了末尾换行，native解码保留了换行；44个生成IDs及原始文本完全一致。其余8题processed_text也一致。A的字符串停止事件为MultiTokenEOSCriteria，B为StopStringCriteria，是各自原生实现，不是两条不同的生成轨迹。

与P0-01中旧Base/Shared多路径均无返回EOS的定向观察相比，官方模型在相同题目/预算下能输出EOS，支持旧INS存在自身终止能力问题。由于官方后训练、权重和模板不同，这不是严格单变量权重消融；EOS结构性原因仍以此前直接权重行及A/B干预证据为准。

## 3. CLUE：官方也发生固定标签，不能继续只沿模型损坏解释

下表“与金标一致”仅为本次每任务固定8条的原始候选argmax对照，不是正式Benchmark成绩，不跨任务求总分。

| 任务 | 官方预测分布 | 官方与金标一致 | 原Base同8题 | 原Shared同题 |
|---|---|---:|---:|---:|
| AFQMC | 不同7、相同1 | 7/8 | 3/8 | 缺失 |
| CMNLI | 中立8 | 2/8 | 4/8 | 5/8 |
| WSC2020 | 是7、否1 | 5/8 | 4/8 | 5/8 |
| TNEWS | news_story 8 | 0/8 | 0/8（全news_car） | 缺失 |
| IFLYTEK | 视频4、公共交通3、工具1 | 1/8 | 1/8 | 1/8 |
| CSL | 是8 | 4/8 | 4/8（全是） | 4/8（全是） |

已独立核对：48条记录的文档/当前源码Prompt/候选定义/标签索引一致，1144个实际context+continuation IDs与官方Tokenizer整段编码一致，分数有限，预测均为实际最大分数，没有发现本轮记录层面的候选丢失、索引错位或固定默认类别。未在本地重算这些GPU前向损失；这也不是对官方任务标签语义的独立验收。

应优先带入P0-04的具体问题：

1. **TNEWS的回答空间没有在Prompt中说明。** 当前只问“判断下面新闻标题的类别”，候选却是news_story/news_culture等英文代码。官方模型8条都偏向news_story，胜出loglikelihood差为3.45–8.02；不能把这当成已证明的中文新闻分类能力结论。需要查成熟LLM协议如何表达类别和评分。
2. **CMNLI的关系标签未在Prompt中定义。** 只问两个句子的关系，再对中立/蕴含/矛盾打分。官方全中立，候选差0.83–2.96；中立continuation为3 Token，另外两类为2 Token，所以不能仅用“总LL偏爱更短候选”解释这个结果。语义理解、标签表达与校准问题仍需分开核查。
3. **CSL的提问语义与数据标签可能存在张力。** 例如CSL/2金标为“否”，关键词“单核、脑卒中、递呈”均可直接在摘要找到，而当前问法是“是否都真实属于该论文摘要”。模型答“是”有表面依据；这不证明数据标签错，应先依据官方任务定义核查改写Prompt是否准确表达原任务。8条“是/否”候选胜出差为15.37–20.38，也不是数值并列后的简单取首项。
4. **IFLYTEK仍差，但只凭8题不能定位原因。** 119个候选下仅1条与金标一致，需审查标签定义、提示信息、候选表达及评分方式；不据此直接认定模型丢失全部相关知识。

候选差指原始序列loglikelihood第一名减第二名，不是概率或答案置信度。上面是需要核查的协议线索，不是未经研究就替换标签、加校准、改归一化或改成生成评分的授权。

## 4. 下一步与收尾

**P0-02本轮固定样本参考已完成，无需再下载或补跑同一批。** 它同时给出两个有效结论：本轮官方模型的HF/Harness生成路径一致且能正常终止；当前CLUE固定标签现象并非只出现在CC-LLM上。

下一步先做 **P0-04：逐任务确认官方定义与成熟LLM评测协议，并与当前实现逐项对照**。重点从TNEWS、CMNLI、CSL、IFLYTEK入手，同时覆盖原清单九项，形成数据版本、标签、Prompt、打分/提取与官方指标的明确依据。确认之后再进入P0-05代码整改与回归，不根据这48条结果临时选更高分的规则。

P0-06五个vLLM/HF分歧、真实修复版INS的GPU生命周期/训练质量验收仍未完成；本轮不启动它们、不修改BAAI训练，也不改变已有EOS/Jinja修复结论。旧INS结果继续作为诊断历史，不与后续新协议成绩混用。

## 独立审计与限制

- [audit.json](audit.json)、[脚本](analyze.py)：57条原生模板/输入、18条生成、9对逐ID相同、1144候选编码、48个argmax/标签映射/计数及源码/模型元数据摘要独立核对通过。[人工复核](manual_review.json)覆盖9题。
- [原始A生成](../../runs/v0/A/generations.jsonl)、[原始B生成](../../runs/v0/B/generations.jsonl)、[CLUE原始分数与编码](../../runs/v0/A/labels.jsonl)、[冻结输入](../../runs/v0/inputs/cases.jsonl)。
- 原包SHA256：`b59b942aefc22758bc0fe31551e909946f7772a83c691833664ca43f207e011f`。本地master/ca0493ee5f127cc396d36d5150ea224928b9f28d，保留原TODO改动；无远端执行、Git提交或真实权重前向。

复核命令：`PYTHONDONTWRITEBYTECODE=1 /tmp/cc-p002-env/bin/python -B -m experiment.p0_02_official.analysis.v0.analyze --tokenizer /本地官方Tokenizer目录`。默认使用准备阶段已下载且元数据摘要匹配的/tmp/cc-p002-official-tokenizer；本地依赖只用于Tokenizer/JSON复算，不把本地版本当学校版本。未重新运行服务器生成、计算正式Benchmark全量分数或证明模型权重逐Tensor来自官方仓库。
