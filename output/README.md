# 实验产物入口

**[实验进度总表](current/reports/experiment-status.xlsx)**　按编号维护执行状态和复核结果。实验分数在单独的自动汇总工作簿中，重新导表不会覆盖进度。

这里按模块管理产物。实验定义见[清单](../docs/experiments/checklist.md)，决策与分工见[状态表](../docs/experiments/status.md)。[根目录工作簿](../experiment-table.xlsx)是正式主表和消融表。自动导表与历史审计另存。

| 查什么 | 位置 |
|---|---|
| 实验运行、训练版本及选模 | [models/train](models/train/) |
| 构建得到的词表、模型配置、基座和外部模型 | [models/build](models/build/)、[models/baselines](models/baselines/) |
| 原始评估运行 | [current/evaluation](current/evaluation/) 下按任务和模型查找 |
| 可配对的逐句 CSC 记录与当时的指标 | [current/results](current/results/) 下按方法查找 |
| 逐句配对分析、导表 | [current/analysis](current/analysis/)、[current/reports](current/reports/) |
| 开发集核验、旧 PPL 来源、评分审计 | [current/validation](current/validation/)、current/dev |
| 研究记录、任务日志 | [current/records](current/records/)、[current/logs](current/logs/) |
| 学校机状态、汇总、协议与回传 | [状态](current/transfers/school/status.json)、[汇总](current/transfers/school/summary.csv)、[协议](current/transfers/school/protocol.md)、[回传目录](current/transfers/school/) |
| 暂不参与当前取数的版本和数据 | [history](history/) 下按 train、evaluation、validation、experiments、archives 等归档 |
| 原位置到新位置 | [migration.tsv](current/records/migration.tsv)，按原路径前缀查找，保留其余路径 |

本地是下载的实验记录。未下载完整权重，不能直接用本地模型目录训练。完整 checkpoint、LoRA、合并权重和训练状态在服务器。不要向服务器覆盖上传这些本地副本。原始报告里的绝对路径、旧书签及数据行不会随文件夹改名而改写。

历史对照包括旧版 Char v1 及其后训练、旧配比 PGCA、Shared、早期六层试验、古汉语、语法纠错和暂不使用的通用基准。原始生成与当前统一评分记录分开保存。当前协议和证据入口见[基线复现记录](../BASELINE_REPRODUCTION.md)。

学校和 BAAI 的项目根目录均提供 output/，其 current/records/locations.tsv 列出链接到的原始位置。在共享服务器上不要通过链接删除真实数据。外部服务器未接入。

## 当前取数入口

| 内容 | 位置 |
|---|---|
| 干预和阶段结果、配对检验 | [句级统一复算](current/analysis/csc-sentence-1230/) |
| ReLM 正式配置与参考复核 | [总长 128](current/analysis/csc-raw-review/replay/cli128/) · [标注敏感性](current/analysis/csc-raw-review/reference/) |
| API 5-shot 抽样 | [各自回包](current/analysis/api-sample-1230/subset.csv) · [四组同题](current/analysis/api-sample-1230/table-four-paired.csv) |
| 合作方交付包 | [partner 交付](current/exports/partner-20261223/) |
| BAAI 实验记录 | [逐文件索引](current/transfers/baai-rescue-1230/records/initial/index.tsv) · [独有运行文件](current/records/baai/) |
| 学校权重归档 | 学校项目的 `output/models/baai-archive-1230/` · [已核对回执](current/transfers/baai-rescue-1230/receipts/) |
| 本地旧路径 | [原始迁移](current/records/migration.tsv) · [目录整理](current/records/layout-1230.tsv) |

## 进度汇报规则

先确认各服务器任务记录和更新时间。运行中写“等待 ×× 结果”，附进度与完成后的下一项。没有在跑任务时直接写下一项。不能访问或未收到合作者反馈时标明待确认，不按旧快照推测已完成。

已下载的[学校十组完整包](current/transfers/school/school-csc-20261222.tar.gz)对应[导入清单](current/records/school-import.tsv)。[当前汇总工作簿](current/reports/experiment-table.generated.xlsx)沿用已有评分口径，供核查。以前的汇总表、提前下载的预览包均转入 history。
