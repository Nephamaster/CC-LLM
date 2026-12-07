# CSC 清理与递归评分修复

用户授权一起修复上轮确认的原样输出误删、本轮确认的ChERRANT递归溢出。当前master工作区，保留此前FP32验收改动和用户的训练实验.xlsx；不更改模型、训练数据、预测原件或质量阈值。

## 实现

- `scripts/evaluation/csc/metrics.py` 的 clean_prediction 不再删除匹配输入句的前缀；“输出：”等字面前缀若属于原句也保留。推理调用显式传入src。
- 每次评分从 predict_raw 和 src 重建补充清理视图，故旧预测也可直接 STAGE=score；原预测文件和原始主分不变。报告新增cleanup重算/变化计数，现有predictions_cherrant.jsonl保留校正后的clean与原始raw。
- `vendor/cherrant/modules/alignment.py` 使用显式栈完成DFS，反向压栈保持原first/all策略的候选次序和操作次序。无长度裁剪、样本跳过或递归上限调整。
- ChERRANT异常提示改为查看真实堆栈并复用预测补评分，不再无依据建议重装环境。
- 更新根README和评估README的补评分说明。

## 验证

`PYTHONDONTWRITEBYTECODE=1 env/bin/python -B -m unittest scripts.evaluation.csc.test_metrics -v`：10项通过、1项完整ChERRANT集成因本地缺numpy/torch/opencc/pypinyin而跳过。通过项覆盖真实inference入口存储原样答案（注入预测器，无模型）、旧文件只读重评分、raw主分不变、字面标签前缀、first/all候选次序及M/S/D/I/T操作、2048步插入/删除、1200步等长路径。

用更新后的实际evaluate_files读取26731条现有预测（未执行ChERRANT）：从raw恢复16705条clean，输入文件逐字节未变，两个数据集的所有原始主表指标与此前复算完全一致。CSCD-NS纠正F1=68.40253342716396，LEMON宏平均纠正F1=47.65178031800897。记录为 `experiment/downstream_validation/analysis/csc_rescore_local.json`，明确标注本地缺拼音与ChERRANT集成，不冒充正式完整metrics.json。

源文件语法检查、git diff --check通过。本地未跑完整ChERRANT链路或服务器完整评分；需在服务器评估环境先执行同一测试命令，再对原v1目录运行STAGE=score。无须重训或重推理。

## ACT边界

未篡改两条乱码，也未降低原质量门槛。C3/Fuxi若先进行诊断评估，可显式选择DEV_CHECK_MODE=report保留质量失败记录继续获取分数；完整性失败仍阻断。这不是模型质量问题已修复的声明。
