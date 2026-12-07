# P0-01 下载结果分析与接续

> Base-A/v1 已补齐，本记录下方保留首轮状态。当前有效结论见 [补跑接续记录](2026-11-27-p0-01-base-a-retry-analysis.md) 和 [分析 v1](../experiment/p0_01_generation/analysis/v1/report.md)。

本地基线：`master / 575f782efef117d60447bf1623e870569227a65a`。保留用户已有的 `command.md` 修改和整个下载结果目录，未改产品代码、训练配置、分支或提交状态。

主报告及证据集中在既有实验目录：

- [P0-01 分析报告](../experiment/p0_01_generation/analysis/v0/report.md)
- [逐条核算](../experiment/p0_01_generation/analysis/v0/audit.json)
- [离线复算脚本](../experiment/p0_01_generation/analysis/v0/recompute.py)
- [服务器原始汇总](../experiment/p0_01_generation/runs/v0/summary.md)

用户本次明确：学校服务器用于 TODO 探究实验，BAAI 服务器正在训练级联模型 Phase2-A。本次只分析学校服务器下载记录，没有检查或变更两台机器的实时运行。

## 已确认

7/8 生成组完成，共 63 条记录；Base-A 因启动空闲显存 35.83 GiB 低于 0.92 预留要求的 43.61 GiB 而失败，0/9 条执行。其余完成记录均没有输出 im_end/endoftext，实际 EOS 配置与 EosTokenCriteria 均包含这两个结束符。53 条长度截断，10 条 CMRC 换行截停，不存在本轮已输出 EOS 却继续生成的记录。

Base B/C 以及 Shared A/B/C 均在九题上原始生成 IDs 一致。两模型 D 组普通对话各 9/9 条无 EOS、达到预算，GSM8K 仍出现相应异常片段。Prompt 改变内容和自动重复标记，没有恢复终止。不能认定 SFT 标签错误、Cache 无误或 vLLM/HF 一致。

历史 SQuAD 的 Base 三条文本与本轮 HF 不同，特殊字符尾缀没有原样复现；Shared 历史 SQuAD 不可用，本轮三条是新增观测。历史/本轮以及单样本/批量不能混为一次受控比较。当前 Shared 实际为 `context_mode=shared`、PGCA 层 9–17，不是 BAAI 的级联模型。

## 验证与剩余工作

标准库离线脚本对 63 条记录做输入身份、EOS、预算、停止事件、重复规则与 CSV 对账，断言均通过。未重新加载模型或执行 GPU。服务器 Git revision、checkpoint 内自定义代码和完整模型内容身份没有记录；本地 HEAD 不能代替远端版本。

P0-01 已有机制结论，但 Base-A 和唯一根因验收仍缺证据。建议先在空闲 GPU 只重跑 Base-A 九条，同时优先推进 P0-03 的参考答案末端/异常开始前 EOS 概率、Cache On/Off、实际训练 labels 与 LoRA 合并一致性；P0-02 官方指令模型可并行。没有授权或启动新的训练/评估。本轮分析固定各组 v0；后续 v1 应新建分析版本，保留旧证据。
