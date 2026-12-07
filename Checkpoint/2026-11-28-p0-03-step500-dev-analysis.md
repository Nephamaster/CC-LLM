# P0-03：checkpoint500旧Dev报告与样本补证

本地 `master / 1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05`，保留 `.gitignore`、`command.md` 既有修改。本轮只分析新下载的两个500步report/samples及已存在最终旧样本，无远端/GPU/训练/产品代码操作。

主记录：[analysis/v3/report.md](../experiment/p0_03_merge/analysis/v3/report.md)，附标准库复核脚本及audit。v3是分析版本，无新GPU run。

- Base500：报告completed/integrity=true、quality/passed=false；512输出/1481参考，无EOS、达到预算，repetition=false，重复4gram210/509=41.26%。不能把旧日志passed=false具体化成已重复或EOS必坏。
- Shared500：512输出/2190参考，无EOS、达到预算，repetition=true，289/509=56.78%；原始文本确有条目循环，早于Shared的1000评估点和1295中断。
- 相同题目的Base1641和Shared1000重复计数分别307/509=60.31%、407/509=79.96%；两模型内部该指标升高、总Dev loss降低同时存在，但不能以单例推断全量退化或过拟合。
- 四条messages/reference完全相同，只1道独立Dev题；每保存点1条，非10条。原始IDs无两个EOS，四条magic/rare标记计数均0。全部参考超512预算，无500步末端logits，不能确定两个异常标记或弱EOS出现时间。
- 之前请求的500报告/样本已齐，不继续要求补传整run。下一步完整参考末端source/500/current adapter的EOS/正文损失及Train/Dev对照，先规划区分已见Train与原视图样本的限制，不能把准备视图直接当500步已见数据。本轮未实现该下一阶段工具。

`PYTHONDONTWRITEBYTECODE=1 python -B experiment/p0_03_merge/analysis/v3/analyze.py` 通过：四样本身份、配置/报告门槛、原始IDs/EOS、4gram独立复算与标记计数。报告链接和索引同步更新；原始数据、v0/v1/v2历史audit不改写。P0-03具体EOS机制仍未闭环，未决定重训/补训，BAAI级联训练未操作。
