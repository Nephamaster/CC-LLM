# 下游评估 v1 状态与剩余失败

范围：读取本地下载的级联 `Char-PGCA-Align-CPT-INS` 本轮下游 `downstream-full/v1` 产物、Dev报告及 `logs/downstream-20261206-151640`。未修改产品代码或正式结果，未运行模型。保留此前未提交的FP32验证器改动及用户的训练实验.xlsx。

## 已验证状态

| 任务 | 状态 |
|---|---|
| CSC | v1 Dev完整性/质量均通过，FP32 Cache最大误差5.72e-5。26731条正式预测齐全、IDs顺序及error检查通过，manifest complete=true、errors=0。没有metrics.json，失败位于推理之后的评分/后处理阶段。 |
| C3 / Fuxi | 两份v1 Dev报告完整性均通过、各通道FP32 Cache通过；quality=false，punctuate异常2/10=20%超过10%。30条均正常结束，无重复/截断，仍未进入正式推理。 |
| FCGEC Valid | status=scored，2000条，主指标ChERRANT F0.5=40.05。 |
| FCGEC Test | status=exported_unlabeled_test，3000条，已导出提交文件，无本地Test分数。 |
| NaCGEC Dev | status=scored，500条，双评分器F0.5平均48.05882978723404。 |
| NaCGEC Test | status=scored，5869条，显式Test参考口径，双评分器F0.5平均50.36910078273355。 |

## CSC 已确认的清理错误

`scripts/evaluation/inference.py` 对CSC调用 `clean_prediction(raw, user_content)`；`csc/metrics.py` 在 raw.startswith(prompt) 时删除整个prompt。CSC允许原样返回输入；这些未修改输出被误当作回显剥离。

本轮26731条中，raw空串0条，raw与src完全相同16705条，恰好这16705条clean均为空串。原始raw与ID均保留，因此无需重推理即可修正清理并补评分。主表使用predict_raw，额外ChERRANT调整使用predict_clean；不能将该清理错误直接等同于主表F1错误，更不能仅凭此断言它就是本次评分异常的直接触发点。

首次核查时本地csc_test.log只有v0旧记录；用户随后补同步v1完整日志，直接异常已确认如下。

## CSC 评分退出的直接原因（补齐日志后）

最新日志确认Dev验收通过、26731条推理完成且errors=0，进入ChERRANT评分后在7972/26731进度发生 `RecursionError: maximum recursion depth exceeded`。调用链为annotator → alignment.get_cheapest_align_seq → _dfs，977次重复插入分支后超过默认栈深，外层仅包装为 `ChERRANT failed`。不是缺包、环境安装失败、GPU OOM或Cache再次失败。

该进度后的第7973条是 `car_002973`（从0计数index7972），原句20字，预测1024字，循环“兢”并因length终止。后续 `new_001812` 也生成1024字循环。递归对齐必须处理这些长错误输出，不能删除样本或截断预测以换取评分成功。清理空串问题仍是独立已确认缺陷，不将其当作这次RecursionError的直接原因。

本地提取当前vendor原始_dfs，在纯插入路径上进行隔离复现：64步完成、1024步出现RecursionError（默认recursion_limit=1000）。记录为 `experiment/downstream_validation/analysis/cherrant_recursion_reproduction.json`。这是原函数的受控路径复现，未执行完整ChERRANT依赖链或真实样本完整对齐。

补同步的C3与Fuxi日志仍在v1 Dev质量验收退出；与已下载report一致，完整性通过而punctuate异常率20%未过，未发现新运行时异常。

## 可恢复的原始主指标

从26731条已完成预测，用当前metrics.py中的原始指标函数离线复算（仅省略进度条包装，不执行可选拼音/ChERRANT后处理）：

- CSCD-NS句子级纠正F1=68.40253342716396。
- LEMON七领域等权宏平均句子级纠正F1=47.65178031800897。

记录位于 `experiment/downstream_validation/analysis/csc_raw_partial.json`。这是原始输出主指标复算，不将缺失的正式metrics.json或ChERRANT补充指标视作已完成。预测中26729条stop、2条length。

## 建议的后续范围

修正CSC把原样返回误删的清理行为，对现有预测恢复clean字段；将ChERRANT first对齐路径改为保持相同操作顺序的非递归回溯，避免长预测耗尽Python调用栈，再只补评分，保留原始文件和清理前后证据。ACT若要先收集任务实测结果，可显式选择report模式继续，但保留质量失败标记，不吞乱码或改评分答案。当前核查没有修改产品代码。

## 后续修复已实施

用户授权后，上述CSC清理和ChERRANT回溯已修复；first/all候选顺序保留。评分自动从raw重建clean，不改旧预测原件，支持对原v1直接补评分。10项本地检查通过、1项ChERRANT集成因本地依赖缺失跳过；26731条旧预测的补充清理重算恢复16705行，原始主表指标未变。服务器完整评分待执行，详见 `2026-12-07-csc-scoring-fixes.md`。
