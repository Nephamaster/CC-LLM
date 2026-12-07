# P0-04 CLUE协议核查与方案确定

授权：用户要求P0-04，优先TNEWS/CMNLI/CSL，再决定代码整改。仅研究、来源/标签/数据核对、可执行合成反例、协议文档，不改scripts/src生产代码、不跑模型/新成绩、不动学校或BAAI。基线master/ca0493ee5f127cc396d36d5150ea224928b9f28d，开始时TODO.md已有未提交进度改动，保留；无add/commit/push。

主交付：[报告](../experiment/p0_04_clue_protocol/analysis/v0/report.md)、[协议JSON](../experiment/p0_04_clue_protocol/protocol_decision.json)、[精确Prompt](../experiment/p0_04_clue_protocol/prompt_specification.json)、[audit](../experiment/p0_04_clue_protocol/analysis/v0/audit.json)。46份源文件固定提交/URL见[sources/manifest](../experiment/p0_04_clue_protocol/sources/manifest.json)，用于研究审阅，未接入runtime。

结论：CLUE没有统一的LLM Prompt/候选LL强制规定。当前CMRC指标确实不等价；TNEWS等现有标签映射多数正确，应改变的是无明确选项的LLM表达而非随意反转gold。OpenCompass的TNEWS/CSL/WSC/CHID默认配置属于FewCLUE，不能替换原CLUE数据并宣称完全等价。项目九项保留CMNLI（官方已用OCNLI替代），主报公开Dev逐任务指标，不伪称当前官方CLUE总分。

来源：CLUE9e61ddd、OpenCompass4f3812d、CMRC2018c0eb1b6、FewCLUE62a02c6、pCLUE302aefc、HF clue/clue28178267。通过GitHub插件读取固定源码；HF插件仅有摘要，数据schema/原始发布包另查HF元数据和官方GCS公开文件。下载只用于研究，无模型权重。官方提交示例包也实读：C3具体JSONL与其阅读理解总说明的整体JSON表述不一致，应按目标版本具体示例核验；本轮不提交榜单。

已验证：
- TNEWS官方15个ID/label_desc、HF索引与OC A..O桥接完整核对，例102娱乐旧index2→G，不可按A+index直接映射。
- IFLYTEK官方labels.json的119个中文名/ID与现有表全部相同且唯一，保留。
- CMNLI原官方Dev12426中185条label='-'，其余12241对文本与语义标签和HF完整validation逐行相同。HF neutral/entailment/contradiction→OC C/A/B；WSC true/false→A/B。
- CSL论文明确伪关键词可来自摘要，任务是关键词能否概括/作为真实关键词，不能以出现就判真。
- CMRC源码实际对照：78.1/781、北 京/北京、全角A/ASCII A、私有剥前缀的EM现为1而官方0；甲丙乙/甲乙当前F1=.8、官方连续片段F1=.4。无模型、无英文NLTK资源下载；反例不代表已估算历史成绩偏差。
- CHID完整Dev3218组/23011空、全部十候选、组内gold无重复、candidate_id/text结构无错误；C3原选项2/3/4分别170/465/3181，上游[NULL]补齐不直接沿用。
- 官方CHID源码g=True为组内greedy，非Hungarian/全局最优；也有独立argmax路径，不将默认greedy冒称benchmark强制规则。按空计分，不能平均不等长组acc。

选定版本化方案cc-llm-clue9-public-dev-v2：保留Harness，全原CLUE validation，零样本、同HF主后端；优先TNEWS/CMNLI/CSL默认Gen来源，补其余任务；IFLYTEK明确119中文名适配，C3保留原2–4选项，CHID原组分数矩阵+所选官方默认greedy、按空加权；CMRC官方EM主/F1补充。精确来源、数据桥接、必要项目适配及工程128Token/greedy/seed42在JSON分开声明，未把它们说成官方规定，未按P0-02分数挑模板。

验证通过：analysis/v0/audit.py核对46份来源、语义映射、119类标签、固定数据结构及执行上述评分/decoder反例。首次写JSON遇NumPy int64，已显式转Python int；未改证明断言或任何生产metric。

本轮P0-04研究与方案完成，P0-05仍待授权实施。下一步范围：来源等价回归→CMRC指标→前三任务Gen映射→其他必要适配/CHID聚合→官方/Base/Shared固定样例→另行安排全量，旧定义/结果/审计保留。当前无需用户GPU/服务器操作。

收尾检查：九任务协议JSON（8项Gen、1项矩阵/组解码）、精确Prompt JSON、audit/来源manifest均可解析；audit脚本AST、68个本地文档链接、git diff --check通过，研究目录无新增__pycache__。复制并核对了ca0493ee的两份未修改生产基线（旧utils/protocol），audit读取该快照，后续整改不会重写本次反例证据。旧数据manifest无Hub SHA，本轮固定的数据快照不倒推为所有历史运行版本。
