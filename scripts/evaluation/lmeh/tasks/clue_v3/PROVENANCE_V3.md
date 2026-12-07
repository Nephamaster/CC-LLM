# CLUE full-v3

本目录自包含九任务正式配置、Prompt/映射/抽取、CMRC官方式评分和CHID分组实现。任务名为clue_v3_*，协议标识cc-llm-clue9-public-dev-v3。

- 使用原始CLUE公开validation，不替换FewCLUE，不混入测试答案。
- TNEWS保留15类映射，IFLYTEK保留119个官方类别名称，NLI保留neutral/entailment/contradiction映射。
- 零样本、HF、batch1、greedy/seed42；CMNLI生成上限512，其余生成任务128，CHID使用十候选条件似然及组内greedy，不做Hungarian替换。
- C3保留原2–4选项，CHID按全部空位加权；CMRC采用官方混合分词与最长连续匹配F1，主报EM、补充F1，不删除多参考。
- 该九项研究协议保留CMNLI，不能宣称当前官方CLUE榜单总分。

数据和任务来源：CLUEbenchmark/CLUE、CLUE CMRC2018、haonan-li/cmmlu；具体定义由本目录和protocol.py说明。历史协议、来源审查和诊断实验保留在main，master不提供历史版本执行入口。
