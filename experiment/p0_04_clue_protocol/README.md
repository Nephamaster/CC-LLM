# P0-04：CLUE正式评测协议调研与决策

本轮仅完成来源核查、差异复现和P0-05实施方案，不修改生产评测代码、不运行模型或新成绩。

**后续实施状态：** P0-05已完成九任务代码接入与固定回归，当前待学校三模型真实小样本，见[执行说明](../p0_05_clue_full/README.md)。本目录决策/分析保留研究阶段原始快照。

- [结论与九任务对照报告](analysis/v0/report.md)
- [版本化协议决策](protocol_decision.json)
- [精确Prompt及必要适配说明](prompt_specification.json)
- [来源清单与固定提交](sources/manifest.json)
- [可执行核查](analysis/v0/audit.py)与[结果](analysis/v0/audit.json)

本项目保留含CMNLI的历史九任务，使用原始CLUE公开validation；不替换为FewCLUE重标注数据，也不冒充当前官方榜单。参考OpenCompass的默认零样本Gen配置，数据读取和少数原任务结构不匹配处单列适配。官方任务定义与指标、框架Prompt/解码选择、项目运行参数分别记录，不把候选LL或生成式回答说成CLUE强制要求。

主要确认：TNEWS官方ID/label_desc与中文选项映射需要显式转换；CMNLI应按语义标签而非整数顺序搬运；CSL判断原始/核心关键词而非仅检查词是否出现；CMRC当前EM/F1与官方不等价；CHID原CLUE为十候选题组、FewCLUE为七候选单空；C3有2/3选项题，不能直接采用上游[NULL]补齐。

本轮生产整改尚未实施。建议审阅报告后进入P0-05，先做来源等价的固定样例回归，再另行安排三个模型的新协议重评；本轮无需学校GPU操作。

复核命令（只需现有CPU环境的NumPy、PyYAML、datasets、NLTK；不加载模型）：

```bash
PYTHONDONTWRITEBYTECODE=1 /你的环境/python -B \
  -m experiment.p0_04_clue_protocol.analysis.v0.audit
```

source下是研究用来源文本/数据模式快照，尚未接入runtime或作为生产vendored代码。所有来源和复现结果以2026-11-30记录及SHA为准。
