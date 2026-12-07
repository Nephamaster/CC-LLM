# 级联模型下游评估前置验收失败

## 范围与证据

仅离线读取 `outputs/evaluation/logs/downstream-20261206-151640/` 七个任务日志，以及已同步的 CSC、FCGEC Valid/Test、Fuxi 的 `downstream-full/v0/dev_check/v0/{report.json,samples.jsonl}`。NaCGEC Dev/Test、C3 的详细报告未同步，不能独立核对其具体数值。核对当前 `scripts/evaluation/common.sh`、`scripts/train/downstream/dev_check.py`、`dev_metrics.py`；未修改产品代码、阈值或重跑模型。

七个日志均以 `dev-check passed=False full=True` 结束，均在正式 Benchmark 推理前退出。部分 CGEC 输入已准备；没有本轮正式预测或评分结果。

## 已验证的失败原因

| 专项 | Adapter | Dev 生成健康 | 阻断项 |
|---|---|---|---|
| CSC | v1-20261204-105508/checkpoint-11000 | 10/10 正常 im_end 结束；无截断、重复、异常 | Cache 数值对照 |
| CGEC（FCGEC 两报告相同） | v0-20261206-004008/checkpoint-1500 | 10/10 正常 im_end 结束；无截断、重复、异常 | Cache 数值对照 |
| ACT（Fuxi 报告） | v0-20261206-120021/checkpoint-1500 | c2m、m2c、punctuate 各 10 条均正常 im_end 结束；无截断或重复 | Cache 数值对照；punctuate 两条含 U+FFFD |

CSC、CGEC 的 EOS 监督、Prompt 对齐和 Adapter 生效均通过。其 Cache On/Off 自由生成 tokens 完全相同，参考续写 argmax 一致率 100%，但 BF16 logits 未通过 `isclose(atol=0.1, rtol=0.02).all()`，最大误差分别 0.4375、0.4140625。不能仅凭此断言 Cache 实现错误或模型训练失败。

ACT 三通道 Cache 最大误差分别 0.375、0.5、0.4375，均未通过数值判据；各级 Cache 长度正确。c2m 参考续写 17 个检查位置中 16 个 argmax 相同（94.12%），自由生成有差异但健康状态一致；其他两通道 argmax 与自由生成 tokens 一致。现有数据不能将实际答案差异单纯视为数值无害，也未确定其根因。

punctuate 的 index 1203、1207 输出在参考的“歔欷”“僶俛”位置出现 `��`，异常率 2/10=20%，超过 10% 门槛。已确认输入和参考不含 U+FFFD；异常存在于保存的输出 JSON 文本，并非仅终端显示问题。

## 下一步边界

优先复核 Cache 判据在 BF16 下的适用性，使用相同前缀的精度对照与错误位置记录；不能直接扩大容差追认通过。ACT 另需定位稀有汉字对应的 Token 输出与分词路径。已有样本全部能正常停止，不支持据此要求增加训练 Epoch；健康通过也不代表正式纠错/翻译准确率通过。

`DEV_CHECK_MODE=report` 只放宽质量门槛；`integrity_passed=false`（包括 Cache 失败）仍返回非零，不能用该参数绕过本次共同阻断项。保留现有报告，未授权更改验收策略。

## 定位工作实施

用户授权进行下一步。新增 `experiment/downstream_validation/` 只读工具与结果记录（该目录被 Git 忽略，需单独同步）。本地以 checkpoint 的 ByteLevel 解码规则精确复现全部50条输出，定位两条异常为 ID 242/222、114/249 的孤立 UTF-8 后续字节；四个正确汉字均可通过实际单字 BPE 合并得到单 Token。不存在这些字未入词表的证据，未修改词表或屏蔽 Token。

详见 `experiment/downstream_validation/analysis.md` 和 `runs/v1/tokenizer_audit.json`。准备了真实前缀 BF16/FP32 × PGCA On/Off、整段 Cache 对照、稀有字候选概率记录脚本，未更改正式 Cache 门槛。四项纯 Python 辅助测试、50条重建核对、单字 BPE 路径核对及语法检查通过。本地缺少完整权重及 Torch 环境，实卡部分待用户在服务器执行 README 命令；不宣称已修复 Cache 或完成正式评估。

## 服务器对照已回传

ACT/CSC/CGEC 分别为 `experiment/downstream_validation/runs/v2、v3、v4`，三份 complete=true、errors=[]。5个通道各1条前缀 × 两种PGCA状态 × 两种精度共20组，FP32的10组原数值检查全部通过，BF16的10组全部失败；整段Cache开关在20组中均逐位相同。共同问题指向低精度整段/增量数值差异，不支持将本次阻断直接归因PGCA缓存错位；证据仅限所测前缀，不证明所有BF16差异无害。

稀有字在FP32、Cache Off、正确参考前缀下仍存在字节候选胜过完整字的情况，例如“歔”完整字26.38%、错误ID242为35.64%，“僶”完整字21.86%、错误ID114为34.56%。不是换FP32验收即可修复的乱码。各阶段何时引入该偏好尚未定位。

新汇总写入 `experiment/downstream_validation/analysis/` 的两份CSV及results_summary.json，正文更新于analysis.md。修正诊断工具逐位置用topk代替argmax的并列记录错误；旧原始报告保留，本次数值通过/失败摘要不受影响。四项本地测试通过、两项Torch回归因依赖缺失跳过，未在本地重跑权重。未更改正式验收策略；建议FP32检查数值完整性，BF16保留独立诊断和生成健康检查，ACT乱码仍作为真实质量问题保留。

## 后续已实施

用户授权后，正式完整验收已改为独立FP32数值对照，原精度生成和诊断保留；停止/异常门槛未变。12项本地流程测试通过；既有实卡报告的决策回放显示CSC/CGEC通过、ACT仍因乱码质量未通过。新入口实卡闭环待服务器执行，详见 `2026-12-06-fp32-cache-acceptance.md`。
