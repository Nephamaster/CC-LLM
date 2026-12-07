# P0-03：训练环境复验与完整logits独立复算

本地 `master / 1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05`，保留 `.gitignore` / `command.md` 原改动。仅分析已下载数据，未执行GPU/训练/远端操作，未改产品代码、模型或环境。

主记录：[analysis/v1/report.md](../experiment/p0_03_merge/analysis/v1/report.md)，附NumPy复算脚本和audit.json。v0原报告保留并追加后续入口；v0/v1原始运行结果未改写。

## 新证据

- v1确用 `.venv/train/bin/python`，Python3.12.9/Torch2.11+cu128/Transformers5.19/Swift4.6.0/PEFT0.20；v0为evaluation Torch2.14+cu130/Transformers5.20.2/Swift4.6.1。均A6000物理GPU1，BF16/SDPA/seed42/Cache Off，冻结前缀、模型路径、preflight一致。
- 两轮16份logits.pt均下载齐，之前8份缺失已解除。共32完整向量，跨环境16对、每环境2,447,640元素**位模式完全相同**；两环境8对64 Token续写IDs完全相同（每环境512新Token）。EOS/Top-K与weight比较报告相同；generation config差异仅版本号及缺失/null表示，无实际生成控制差异。
- v1八阶段全部complete，未合并adapter仍选择魔龙令牌/𫟦；8生成均无EOS、全部长度上限。source/adapter行为差异复现。adapter/published仍3/4对续写相同、Shared GSM8K第10新Token分叉107046/62001。
- 同环境合并差异未消失：196/268 Tensor不同、最大0.001953125；非source的12组全词表isclose每轮都false。差异只在LoRA相关矩阵，Embedding/绑定head与新鲜参考一致。不能把历史差异原因确认为舍入或标为一致通过。

## 判断与后续

本次受控HF/Cache Off前缀下，“仅评估环境升级导致异常”不成立；发布合并也不是症状必要条件。这里是当前训练环境的eval前向，不是历史训练态前向/损失/反向传播重现；不能排除共同项目前向问题或宣布SFT训练已损坏。

无需再原样重跑GPU。下一步补两个INS原run的完整logging、args/sft_report、保存checkpoint的trainer_state、实际Dev原始生成与报告、如存在的instruction_selection及合并后验收。Base完整记录仍无，Shared日志只到140步、旧Dev仅1条且失败。先恢复训练/选优事实，再决定已有checkpoint阶段对照；暂不重训、不触碰BAAI级联训练。

## 本地验证与变更

Python3.14.6/NumPy2.5.3，`PYTHONDONTWRITEBYTECODE=1 python -B -m experiment.p0_03_merge.analysis.v1.analyze` 通过：复用原JSON审计，独立读取32向量、验证选定Token原logit/rank及全词表归一化、重算32组向量统计、16对跨环境位模式、8对生成IDs/控制配置。未安装Torch、未加载真实模型权重；读取Torch ZIP中的float32与受限元数据，不执行任意pickle全局。

analysis/v0/analyze.py仅抽出可复用audit函数，默认原入口/输出不变，旧audit.json不重写。README/实验索引切换最新入口；忽略目录内新增记录未提交。
