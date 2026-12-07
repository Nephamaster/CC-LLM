# P0-01 Base-A 补跑分析

本地基线 `master / d5bcc588fcd33b1676d42a945732d92d01c4e0f0`。用户已在学校服务器补跑并下载 Base-A/v1。本次只分析、更新文档，保留 `command.md` 原有修改、旧失败组、旧报告及下载原件，不修改训练/推理/评分代码，不连接或改变 BAAI 的级联模型训练。

主报告：[experiment/p0_01_generation/analysis/v1/report.md](../experiment/p0_01_generation/analysis/v1/report.md)。该目录保存 72 条核算 audit.json、复算脚本及 normalization_probe.json；旧分析 v0 保留并标记已被新状态取代。

## 新发现

Base-A/v1 完成 9/9：四条长度截断，五条换行停止，无返回 EOS。八组共 72 条：57 条长度截断、15 条换行停止、无返回 EOS。下载的根 summary 仍为旧 63 条、all_cells_completed=false，已经单独记录为过期，未覆盖原件。

Base-A 的 GSM8K/CMRC 六题实际 greedy，四题与 HF 完全相同；GSM8K/19 从新 Token 下标 44（7941 vs 1249）、CMRC/1 从下标 29（100853 vs 117975）分歧，仍都重复并达到预算。没有分歧处 logits，不能断言具体数值/Cache 原因。

关键新证据：Base-A SQuAD 三题有效 temperature=1、top_p=1、top_k=0，与 HF/Swift greedy 不同。冻结 SQuAD 请求缺少 do_sample/temperature。当前同版本 lm_eval 0.4.13 normalize_gen_kwargs 对全缺省分支只新增 do_sample=false，没有写入 temperature=0，vLLM 适配器又移除 do_sample；隔离函数执行重现了参数缺省路径。vLLM 运行记录确认 SamplingParams 和合入 defaults 后仍为 temperature=1。本地包版本相同不代表服务器源码逐字相同；实际配置差异由运行记录直接证明。

实际 vLLM engine seed=1234，per-request seed=null，不能把工具外层 seed=42 当作 vLLM seed。SQuAD 三题分别生成 4、8、9 Token，均先有无关字符再换行，并非正常 EOS 结束。历史异常形态恢复，历史原文没有逐字复现；不能倒填历史最终采样配置。

## 验证与接续

离线脚本对72条身份、预算、EOS、停止及重复复核通过，共54对相邻组比较；旧CSV的63条内容单独通过对账。链接和git diff --check通过。未加载模型或执行GPU，未修改产品代码、提交或推送。

执行完整性已补齐；受控 SQuAD 对照和根因验收仍缺。建议最小修改诊断 A 请求，显式统一 greedy 后只重跑 Base-A 九题，保留现有采样版本。当前 CLI 无按单题过滤，不能声称已有可直接只跑三题的参数。不要原样再次重跑当前命令并期待策略自动改变。两条 greedy 分歧留给 P0-06；EOS 概率、Cache On/Off、实际 labels 与 LoRA 合并归因留给 P0-03。仅据当前结果不决定重训。
