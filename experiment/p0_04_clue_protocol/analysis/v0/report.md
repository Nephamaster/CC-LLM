# CLUE协议核查：保留原始任务，复用有出处的LLM适配，先修已确认的评分差异

日期：2026-11-30。本地基线master/ca0493ee5f127cc396d36d5150ea224928b9f28d，保留原TODO进度改动。本轮不改 `scripts/` / `src/` 生产代码、不运行模型、不修改历史预测或启动学校/BAAI任务。

**结论一：不存在一个由CLUE官方统一指定的“LLM必须用候选loglikelihood/必须用某个Chat Prompt”的协议。** 官方定义数据、任务语义、标签和提交/评分；其原始baseline是任务微调的分类/阅读理解模型。LLM零样本Prompt、选项表达和生成/打分方式需要另选可复现来源，不能把项目自己的选择写成官方要求。[CLUE论文](https://aclanthology.org/2020.coling-main.419/)、[官方baseline](https://github.com/CLUEbenchmark/CLUE/tree/9e61ddd3659ddb57ed82b4d0ba0a8613dfb55a2e/baselines)。

**结论二：当前CLUE存在确定的CMRC评分不等价，以及需要明确版本的任务/Prompt适配。** 不是看到官方模型也低分就推定代码错：CMRC有可执行反例；TNEWS/CMNLI/CSL则主要是当前LLM表达与成熟参考不同、任务解释有歧义，尚不能把每个固定标签结果都归为同一根因。

**决定：保留原始CLUE公开验证集和现有Harness基础设施，建立 `cc-llm-clue9-public-dev-v2`。** 指令模型主评测采用有出处的零样本显式选项/生成协议；CHID保留十候选题组并使用有明确来源的组内解码。旧候选LL结果保留历史诊断，不混入新成绩。完整可审阅定义见 [protocol_decision.json](../../protocol_decision.json) 和 [prompt_specification.json](../../prompt_specification.json)；本轮只确定方案，实际代码整改属于P0-05。

## 1. 先明确四种“相同”不能混淆

1. **官方任务相同，不表示LLM Prompt唯一。** 原官方分类器输出标签ID，不要求把news_story当成语言模型的文本答案；官方也没有指定当前的原始候选序列总loglikelihood为唯一评分法。
2. **OpenCompass有同名任务，不表示使用原CLUE数据。** 本次固定源码中，TNEWS/CSL/WSC/CHID的配置在 `FewCLUE_*` 下；FewCLUE官方明确说明部分任务做了新标注。只借其Prompt、标签表达和抽取方式，不把 `dev_few_all.json/test_public.json` 换成当前项目的CLUE验证集。[FewCLUE说明](https://github.com/CLUEbenchmark/FewCLUE/blob/62a02c6f31cf32814cfe522f78ef088228840f8d/README.md)。
3. **原ChID论文、CLUE版CHID、FewCLUE版CHID不是一个可互换配置。** 原论文/FewCLUE是七候选设置；CLUE论文及实际发布数据为十候选。CLUE验证集是3218题组/23011空，不能拿七选项单空loader直接复现。[原论文](https://aclanthology.org/P19-1075/)、[CLUE任务说明](https://github.com/CLUEbenchmark/CLUE/blob/9e61ddd3659ddb57ed82b4d0ba0a8613dfb55a2e/README.md#9chid-成语阅读理解填空-chinese-idiom-dataset-for-cloze-test)。
4. **当前项目九任务不是当前官方榜单总分。** 官方已用OCNLI替代CMNLI；本项目为了连续归因继续保留CMNLI，但明确标为历史九任务公开Dev对照。新结果主报逐任务Acc及CMRC EM，不命名为官方CLUE总分。[官方CMNLI说明](https://github.com/CLUEbenchmark/CLUE/blob/9e61ddd3659ddb57ed82b4d0ba0a8613dfb55a2e/README.md#--4cmnli-语言推理任务-chinese-multi-genre-nli-该任务在排行榜中被中文原版ocnli替代)。

## 2. 来源基线与数据口径

本次读取官方仓库、任务/评估脚本、OpenCompass当前默认别名所指配置及其loader/postprocessor，并冻结到来源快照；不是凭名字猜实现，也没有跑新Prompt选最高分。

| 来源 | 固定基线 | 用途 |
|---|---|---|
| CLUE官方 | `9e61ddd3659ddb57ed82b4d0ba0a8613dfb55a2e` | 原任务、标签、baseline解码/指标及提交格式 |
| OpenCompass | `4f3812d4a1fb7ab80ab1f91e04494881400a165b` | 默认零样本Gen、备选PPL实现、reader与答案抽取 |
| CMRC2018原仓库 | `c0eb1b6ba219847457e6af3180da722bbeb656af` | v5-special指标语义和官方提交边界 |
| HF clue/clue | `28178267a609dd08bdc703dd6c931dfc2c2f4431` | 当前项目所用Parquet schema、ClassLabel顺序和公开validation |
| FewCLUE/pCLUE | 固定提交见来源清单 | 区分数据变体；仅借用有出处的提示学习范式 |

[来源manifest](../../sources/manifest.json)包含逐文件固定链接，[audit](audit.json)包含文本摘要；官方数据下载URL、archive摘要、标签文件及验证结果在 [official_data](../../sources/official_data/archive_inventory.json)。当前安装的lm_eval0.4.13没有可直接继承的CLUE任务包，仓库 `build_bundle('clue')` 复制的是本项目私有定义；保留Harness不等于这些Prompt自动取得Harness官方协议身份。

全部主评测使用 `clue/clue` 的公开 `validation`，不使用无gold Test本地评分，不用FewCLUE替换。CMNLI另有原始官方Dev12426行，其中185行标签为 `-`；去除后12241行与当前HF validation的句子和语义标签全部一致，已下载两端数据逐行核对，不是简单因行数不同就判断版本错误。[CMNLI等价核查](../../sources/official_data/cmnli_equivalence.json)。

旧正式manifest未记录解析后的Hub提交（dataset_kwargs为null）；本文的HF SHA是新协议拟冻结的来源，不倒推为所有旧运行的实际数据revision。行数一致不等于历史数据逐字一致；已完成的CMNLI等价证明只针对本次明确取得的两个来源。

## 3. 九任务决定总表

以下是本项目采用的、明确有版本的LLM参考方案，不冒称官方唯一方式。源配置的Prompt文本/中文verbalizer和字母顺序不为提高当前模型分数而改写；数据路径、标签桥接及不兼容的原任务结构明确适配。

| 任务/公开Dev总体 | 原任务与主指标 | 决定采用的推理/抽取 | 来源与必要适配 |
|---|---|---|---|
| AFQMC，4316对 | 金融问句语义一致；Acc | 显示A不完全一致/B完全一致，生成字母；来源first-capital抽取 | `CLUE_afqmc_gen_901306`，原CLUE全Dev；0→A、1→B |
| TNEWS，10000条 | 15类新闻；Acc | 显示中文类别A–O，生成字母，不再把隐藏英文代码当主文本答案 | `FewCLUE_tnews_gen_b90e4a`及TNewsDatasetV2映射；仅借Prompt，保留原CLUE数据 |
| IFLYTEK，2599条 | 119类APP描述；Acc | 完整列出官方119中文类别，生成一个原始类别名，外层空白strip后精确匹配 | 所查OpenCompass树没有直接IFLYTEK配置/loader；以pCLUE显式中文answer_choices范式作必要适配，使用原官方label_des，不借短别名/新数据 |
| CMNLI，12241有效对 | 蕴含/矛盾/中立；Acc | 默认 `gen_1abf97` 的A蕴含/B矛盾/C无关，生成字母 | CMNLIDatasetV2按语义桥接；HF0中立→C、1蕴含→A、2矛盾→B；不换OCNLI |
| CLUEWSC2020，304条 | 指代消解；Acc | 显示A是/B否，生成字母，保留span信息 | `FewCLUE_cluewsc_gen_c68933`，原CLUEWSC2020；HF0true→A、1false→B |
| CSL，3000条 | 是否均为论文真实/核心关键词；Acc | 复用明确解释摘要/关键词要求的A否/B是Prompt，生成字母 | `FewCLUE_csl_gen_28b223`；0→A、1→B；原数据/标签不改 |
| CMRC2018，3219问题 | 抽取式阅读理解；EM主、官方F1补充 | `gen_1bd3c8` 要求“答案是”前缀，按其cmrc_postprocess抽取后交官方指标；保留完整答案 | 复用官方v5-special算法的Python3兼容实现，不使用当前私有NFKC/全空白/标点泛化清理或子序列F1 |
| CHID，3218组/23011空 | 十候选成语填空；按空数计算Acc | 显式十选项A–J；每空候选字母LL构成矩阵，再复用官方baseline默认greedy去重解码 | 原题组、空缺ID、共享候选池保留；七候选Prompt仅作为格式来源，LLM打分桥接为单列必要适配，不称官方要求LL |
| C3，3816问题 | 原2–4选项多选阅读理解；Acc | `CLUE_C3_gen_8c358f`显式选项+生成字母；只允许实际选项字母 | 原选项/顺序不动；3181题四选项原样用源Prompt，465题三选项/170题两选项按实际数展开，不照搬loader的[NULL]补齐 |

所有字母任务复用源 `first_capital_postprocess`：取第一个大写字符；空/无效字母记错并统计invalid率，不自动回退LL、近似匹配标签或按gold纠正输出。它也有局限，例如“The answer is B”会先抽到T；本报告选择可复现来源而不是承诺该抽取最优。若将来改用更宽松的 `first_option` 等抽取，必须另记协议版本，不能因Dev分数更高就静默换。[抽取源码](https://github.com/open-compass/opencompass/blob/4f3812d4a1fb7ab80ab1f91e04494881400a165b/opencompass/utils/text_postprocessors.py)。

### TNEWS：ID正确不代表语言模型表达已经合理

当前15个英文label_desc与官方标签文件顺序一致，**不是发现了类别ID错位**。问题是Prompt只问新闻类别，却没有说明要在news_story等英文代码中选；这是一种项目verbalizer选择，不是官方硬性规定。

选定的成熟Gen配置提供中文选项，且顺序与旧候选表完全不同：如官方102/news_entertainment（HF旧index2）应映射为 **G**，不是C；100/news_story应为N、107/news_car为J。不能把原ClassLabel整数直接转换成A+index。15项全映射已在 [audit.json](audit.json) 中生成并核对。[上游Prompt](https://github.com/open-compass/opencompass/blob/4f3812d4a1fb7ab80ab1f91e04494881400a165b/opencompass/configs/datasets/FewCLUE_tnews/FewCLUE_tnews_gen_b90e4a.py)。

中文选项中的“投资资讯”“环球不含中国类别新闻”等措辞来自所选上游配置，不是CLUE官方类别描述的逐字规范；本轮不自行润色或按当前8题表现挑选同义词。官方ID/label_desc仍为最终gold身份。

### CMNLI：保留方向和语义，不照搬整数编码

当前HF顺序 `[neutral, entailment, contradiction]` 与仓库 `[中立, 蕴含, 矛盾]`对应正确，不应反转旧gold。官方baseline内部类别顺序、HF整数顺序和所选Gen的ABC顺序各不相同。应按语义映射，保留sentence1作为前提、sentence2作为假设，过滤原始 `-` 标签并计数。

OpenCompass同时提供 `gen_51e956` 的“对/错/可能”版本和多个PPL版本，这证明不存在强制单一verbalizer。本方案采用固定提交下默认别名指向的 `gen_1abf97`，C“无关”是该来源的neutral verbalizer，不宣称它是官方唯一译法；不跑多个版本后挑最好成绩。[默认配置](https://github.com/open-compass/opencompass/blob/4f3812d4a1fb7ab80ab1f91e04494881400a165b/opencompass/configs/datasets/CLUE_cmnli/CLUE_cmnli_gen_1abf97.py)、[reader映射](https://github.com/open-compass/opencompass/blob/4f3812d4a1fb7ab80ab1f91e04494881400a165b/opencompass/datasets/cmnli.py)。

### CSL：伪关键词也可以出现在摘要中

官方论文明确指出伪关键词本来就从摘要中产生，任务是判断它们能否作为论文原始/概括核心内容的关键词，不是做字串包含测试。因此P0-02中CSL/2的几个词均出现在摘要，并不能推翻其否定gold。当前“是否都真实属于该论文摘要”容易产生出现即成立的歧义。

改用上游明确解释关键词用途、再问是否匹配摘要且符合要求的Prompt，A否/B是；原有0否/1是映射保持。源规则来自FewCLUE，迁移到原CLUE需明确数据身份，不能据此声称修完后偏置必然消失。[CLUE论文CSL定义](https://aclanthology.org/2020.coling-main.419/)、[选定上游Prompt](https://github.com/open-compass/opencompass/blob/4f3812d4a1fb7ab80ab1f91e04494881400a165b/opencompass/configs/datasets/FewCLUE_csl/FewCLUE_csl_gen_28b223.py)。

### IFLYTEK：119个现有名称正确，Prompt/推理另作明确适配

下载官方发布包的labels.json后，119个ID、中文label_des和当前 `IFLYTEK_CHOICES`逐项完全一致，名称也都唯一。这部分保留，不无故重建类别表。必要适配只是把完整类别空间告诉模型，以固定Prompt生成一个原始名称，精确映射回0–118；不以pCLUE短别名替换，避免别名重复或语义合并。

这是本项目声明的适配，不声称直接复现了不存在的OpenCompass原CLUE IFLYTEK配置。[官方标签文件证据](../../sources/official_data/iflytek_labels.jsonl)、[pCLUE提示式选项范式](https://github.com/CLUEbenchmark/pCLUE/blob/302aefc8abe78ec1cce7324670c2d949150fcdc8/README.md)。

## 4. 两个需要独立修正的工程点

### 4.1 CMRC当前指标确实不等价

将官方CLUE仓库Python3版CMRC v5-special函数与当前utils直接对照执行，得到以下反例（0–1单位）：

| 预测 / 参考 | 当前 | 官方算法 |
|---|---:|---:|
| 78.1 / 781 | EM=1 | EM=0 |
| 北 京 / 北京 | EM=1 | EM=0 |
| Ａ / A | EM=1 | EM=0 |
| 甲丙乙 / 甲乙 | F1=0.8 | F1=0.4 |
| 答案：北京+换行更多 / 北京，直接交原始输出 | 私有cleanup后EM=1 | 原始输出EM=0 |

原因分别是当前扩大了标点删除范围、删除内部空格、加入NFKC、使用最长公共子序列，以及在指标前自行剥前缀/截首行。官方v5的 `find_lcs` 实际求最长公共**连续**Token片段；名字相同不能推定算法相同。中英混合分词还依赖NLTK而非当前自写连续字符buffer。

新协议应区分“Prompt明确要求的答案抽取”和“指标归一化”：复用选定CMRC Prompt的 `cmrc_postprocess`，然后按官方normalize/连续片段F1评分；不得把私有宽松清理偷偷放进官方metric。保留所有reference、取每题多参考最大值，未回答题计0且留在总分母。内部0–1/展示百分数只转换一次。CLUE主指标是EM，F1补充；当前项目阅读组把C3 Acc与CMRC F1平均只能继续作为明确命名的历史项目分组，不能当官方总分。[官方算法Python3版](https://github.com/CLUEbenchmark/CLUE/blob/9e61ddd3659ddb57ed82b4d0ba0a8613dfb55a2e/baselines/models_pytorch/mrc_pytorch/preprocess/cmrc2018_evaluate.py)、[OpenCompass当前CMRC evaluator](https://github.com/open-compass/opencompass/blob/4f3812d4a1fb7ab80ab1f91e04494881400a165b/opencompass/datasets/cmrc.py)。

最后一个反例比较的是原始预测与私有cleanup的区别，不表示官方禁止所有答案抽取；所选上游自己也有明确前缀抽取。评分输入必须随协议固定。本轮没有据这些合成反例估算旧CMRC分数的偏差，也没有重算整套成绩。

### 4.2 CHID逐空独立与官方默认组内greedy不是同一推理算法

核对HF完整Dev：3218组、23011空，每组10候选，gold在组内无重复，答案ID/文字与候选均匹配。当前处理把每空拆开并抹去其他空身份，丢失重组所需信息；仅有展开后的23011条acc不能声称复现了官方默认组内推理。

官方baseline的 `get_final_predictions(g=True)` 按原组聚合，再greedy选择尚未占用的候选/空。源码也提供独立argmax路径，**所以不能说benchmark强制所有模型使用greedy或loglikelihood**。本方案选择默认greedy作为有出处的主对照，独立解码可保留消融；不换成Hungarian后仍冒称相同源码算法。

可执行矩阵反例：两空分数 `[[10,9],[10,8]]`，独立输出候选 `[0,0]`，官方默认greedy输出 `[0,1]`。后者并非真正最大和分配（另一个合法分配得分还可能更高），因此报告不照抄其注释夸成全局最优。LLM候选字母LL作为矩阵分数是必要的模型适配，需与默认decoder来源分开命名/记录。[官方实现](https://github.com/CLUEbenchmark/CLUE/blob/9e61ddd3659ddb57ed82b4d0ba0a8613dfb55a2e/baselines/models_pytorch/mrc_pytorch/preprocess/CHID_preprocess.py)。

主指标是所有空的正确数/总空数，不能对大小不同题组的acc直接求平均：例如1空组全对、3空组全错，应为1/4，不是(1+0)/2。生成/请求组织可以调整，但原group/blank/candidate身份、总空数和这个分母必须保留。

## 5. 运行参数及与上游不一致之处都明示

- **数据：** 原CLUE公开validation，固定HF快照；不把FewCLUE或当前官方1.1隐藏Test混进来。CMNLI保留，OCNLI不悄悄加入/替换。
- **模型输入：** 官方模型原生非思考模板，CC-LLM INS按实际训练模板恢复。任务User正文按选定来源/适配固定；不要求官方模型存在CC-LLM args.json，不再次套一层ChatML。
- **推理：** 在P0-06前所有主对照统一HF，验收batch1；greedy、seed42、单beam、Cache On。Gen预算128新Token为本项目预先声明的工程参数，不是CLUE/OpenCompass强制值；不根据Dev得分调预算，变更则新结果身份。保留EOS和既有im_end/endoftext停止，不额外按换行/句号/输出字母截停，不强制EOS或屏蔽Token。
- **覆盖：** 不按当前模型答对与否筛数据；不默默截长文或扔溢出题。实际模型上下文不能覆盖时，该任务标为覆盖未完成，先解决资源/配置后再称全量成绩；参考长于预算也要单列覆盖而非改gold。
- **结果：** 原始预测、抽取结果、invalid率、预测/金标分布、混淆矩阵与Macro-F1为诊断；官方Acc/EM及官方F1不被自造综合分替换。历史raw-LL结果和新Gen结果不同协议，不直接做提升量归因。

以上字段均在决策JSON中；上游未规定的运行选择明确标为工程选择，IFLYTEK/原CLUE CHID/C3短选项的数据适配明确标为项目适配。旧8题/任务诊断没有用于筛选新模板或挑最高分方法。

## 6. 官方提交规范核查与本轮边界

本轮只确定公开Dev评测，不制作隐藏Test提交或声称官方排名。官方示例包已实际读取并记录[URL、摘要和样例](../../sources/official_data/submission_examples.json)，[提交说明](../../sources/official_data/submission_readme.md)指出1.0/1.1的TNEWS、WSC、CHID、C3文件名不同：不能只改文件名却继续使用另一版Test。

- 分类按输入Test行顺序输出JSONL，label必须还原官方ID/字符串（TNEWS100等、IFLYTEK0–118、CMNLI语义字符串、WSC true/false、二分类0/1），不是内部ABC。
- CMRC是原question ID→答案文本的JSON对象；CHID是原 `#idiom...#`→0–9候选索引的JSON对象；C3具体示例为JSONL的id/整数选项索引。
- 官方总说明泛称阅读理解为整体JSON，但C3具体示例是JSONL，存在历史文档不一致；应按目标版本的具体任务示例核验，不用总说明猜所有格式。这不影响本轮公开Dev指标决策。
- CMRC原作者明确说明CLUE Test只是其独立子集，不能据CLUE测试成绩宣称完成原CMRC完整隐藏Test官方认证。[作者说明](https://github.com/ymcui/cmrc2018/blob/c0eb1b6ba219847457e6af3180da722bbeb656af/README.md)。

## 7. P0-05的具体整改范围与验收

1. 保留Harness runner，加入新版本task profile与来源/数据/标签摘要，隔离legacy定义、旧缓存和历史审计依赖；不整体搬OpenCompass或改变其他Benchmark。
2. 修正CMRC官方指标实现和主指标，先以本报告反例、多参考/空预测/英语数字标点作等价回归；不先跑模型碰运气。
3. 优先接入TNEWS、CMNLI、CSL的固定Gen Prompt、语义标签桥接及来源抽取；再补AFQMC、WSC和IFLYTEK/C3必要适配。标签表已经正确的地方不反转/重建。
4. CHID以原组组织请求/记录分数，复用所选默认greedy和按空加权聚合；验证3218组/23011空覆盖、原空ID/候选映射及重复候选处理，禁止无声明换Hungarian或平均组acc。
5. 官方模型native模板入口与CC训练模板入口明确分开，保留真实Prompt IDs、有效配置、原始Token和停止原因；加入invalid/分布诊断而不修改主分数。
6. 先做固定回归和三模型小样本，再另行安排全量重评；P0-04本轮没有授权执行这些代码改动、模型运行或重训。

**P0-04调研与方案确定已完成；P0-05尚未实施。** 本轮无需学校服务器操作。不能保证新协议会提高分数，目标是任务含义、指标和评估来源清楚、可审计。

## 支持材料与验证局限

- [audit.py](audit.py)/[audit.json](audit.json)：固定来源、15类TNEWS桥接、119类官方IFLYTEK一致性、NLI/WSC语义顺序、CMRC五个反例、CHID源码decoder反例及不等长题组分母。
- [CMNLI全量有效Dev等价](../../sources/official_data/cmnli_equivalence.json)：12241对文本/语义标签逐项相等；[CHID/C3完整Dev结构](../../sources/official_data/chid_c3_structure.json)：3218组/23011空/无重复gold，C3的2/3/4选项总体分别170/465/3181。
- [协议JSON](../../protocol_decision.json)记录主方案、来源、所有必要适配和工程参数；[精确Prompt JSON](../../prompt_specification.json)供逐字审阅。source快照是研究材料，未作为runtime vendored代码接入。

所有核查为读源码、数据元信息/标签/部分公开数据全量结构和合成指标/解码反例，没有模型推理、没有重跑真实分数。复核使用本地既有/tmp CPU依赖；来源版本和本地生产基线已写入记录，不以“某框架有同名任务”代替任务、数据与指标等价证明。
