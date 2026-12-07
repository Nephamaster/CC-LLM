# 下游失败定位：实卡对照结果

## 当前结论

服务器对照已经完成：ACT 对应 `runs/v2/ancient/cache_probe.json`，CSC 对应 `runs/v3/csc/cache_probe.json`，CGEC 对应 `runs/v4/cgec/cache_probe.json`。三份均 complete=true、errors=[]，无训练更新。

共同的 Cache 验收失败在这批前缀上来自低精度整段/增量数值差异：关闭 TF32 后，BF16 在 PGCA On/Off 下仍全部失败；同一权重以 FP32 计算则全部通过。没有发现这些样本存在只在开启 PGCA 时出现的高精度 Cache 错位。这个结论限于5个通道各1条固定前缀，不是全量模型数值证明。

ACT 的稀有字异常是独立问题：完整前缀、Cache Off、FP32 下，错误字节候选仍能超过正确汉字；关闭 PGCA 也不能消除其中的偏好。不能指望提高 Cache 验证精度就修复乱码，也不能据此断言重训若干 Epoch 必然解决。

## 实卡数值对照

本次是5个通道 × PGCA 两种状态 × 两种计算精度，共20组；不是20个独立 Dev 样本。BF16 的10组原数值判据全部失败，FP32 的10组全部通过。部署架构 PGCA On 的结果如下：

| 通道 | BF16 最大 logits 差 | FP32 最大 logits 差 | FP32 原数值判据 |
|---|---:|---:|---|
| CSC | 0.375 | 5.72e-5 | 通过 |
| CGEC | 0.3125 | 6.87e-5 | 通过 |
| 古译今 | 0.375 | 8.39e-5 | 通过 |
| 今译古 | 0.5625 | 4.77e-5 | 通过 |
| 标点恢复 | 0.375 | 8.77e-5 | 通过 |

三项的 PGCA Off 对照也全部是 BF16 失败、FP32 通过。全部20组整段 Cache Off/On logits 完全相同，差异集中在整段与增量执行方式之间。FP32 在所有组的 argmax 一致率均为100%。运行环境是报告实际记录的 Torch 2.6.0+cu124、SDPA、无 autocast；原环境 TF32=true，本次对照显式关闭。BF16 基座约19.08亿参数，LoRA约2231万参数保留FP32；高精度对照重新加载为全FP32，不把已舍入的LoRA再升精度冒充独立重载。

不能说低精度差异全部无害：ACT 原检查在古译今组的 argmax 一致率为16/17；部分对照的概率差最大达0.1382。相同前缀的参考一致性不等于自由生成轨迹逐Token相同，也不证明哪种计算路径生成的答案正确。

## 稀有字候选概率

下面为 PGCA On、FP32、正确参考前缀、Cache Off 的教师强制结果：

| 位置 | 正确汉字概率 | 更强的字节候选概率 | 说明 |
|---|---:|---:|---|
| index1203 歔 | 26.38% | ID242：35.64% | 孤立0x94超过完整字 |
| index1203 欷 | 28.02% | ID115：28.62% | 孤立0xB7略高于完整字 |
| index1207 僶 | 21.86% | ID114：34.56% | 孤立0xB6超过完整字 |
| index1207 俛 | 36.78% | ID249：32.20% | 正确参考前缀下完整字领先 |

最后一字在原错误生成前缀下反过来：完整“俛”26.62%，孤立字节ID249为64.42%，支持前面错误改变后续分布的解释。这个结果不是原增量 Cache 轨迹的精确复现；只是固定这些已保存前缀后进行完整前缀计算。仍不能定位这些偏好是在词表初始化、CPT、INS还是ACT引入。

Cache 的结构数值验收应与 BF16 部署差异分开：FP32 做数值完整性对照，保留 BF16 诊断及生成健康检查，而非直接扩大容差。用户后续授权后，这一精度分离已落实到完整 Dev 验收入口；质量阈值未改，新入口实卡闭环仍待执行。CSC、CGEC 当前没有据此重训的必要；ACT 的两条乱码仍作为真实质量失败，不能因 Cache 通过便追认全部验收通过。

用现有服务器报告离线回放新汇总判定，CSC/CGEC通过，ACT完整性通过但质量及总验收仍失败；比例和原始样本未修改。结果保存于 `analysis/fp32_gate_replay.json`。这不是一次新的权重前向，也不代表正式 Benchmark 已经完成。

机器可读汇总：`analysis/cache_summary.csv`、`analysis/rare_token_scores.csv`、`analysis/results_summary.json`。原始三个服务器报告未修改。

## 诊断记录的一处修正及限制

旧 `distribution_difference` 用 topk(2) 的第一个索引记录逐位置 Top-1，而原 Cache 检查用 argmax。并列时二者可能选择不同索引（[PyTorch 文档](https://docs.pytorch.org/docs/stable/generated/torch.topk.html) 明确说明 topk 的并列索引不保证稳定）。ACT 两个 BF16 组的旧逐位置记录因此与原 argmax 摘要不一致，不能用它们精确定位哪一个标点发生差异。

已将诊断记录改为显式 argmax，并另记并列数。原始 numeric passed、max/rms/probability error 与原 argmax_agreement 不受影响，本次结论使用这些原摘要；不篡改已下载记录，也不为这个记录问题要求重跑整个实卡对照。新增两项针对并列/非并列记录的 Torch 回归检查；本地缺少 Torch，尚未执行，语法检查通过。

## 已确认

证据为本轮级联 CSC、FCGEC Valid、Fuxi 的固定 Dev 输出，以及 INS `v2/merged/tokenizer.json`。本地离线程序不依赖 Torch，不读取模型权重。

- 50 条输出的生成 IDs 全部按 checkpoint 的 ByteLevel 规则重建，结果与保存的 raw 字符串逐字一致。
- index 1203 的错误片段对应 ID 242、222，即孤立字节 0x94、0x80。
- index 1207 对应 ID 114、249，即孤立字节 0xB6、0x9B。
- 这些都是 UTF-8 后续字节，缺少合法前导序列，解码时变为 U+FFFD。输入和参考没有 U+FFFD，因此不是日志或传输显示造成的替换。
- 歔/欷/僶/俛 的单字 ID 分别为 145082/145065/141281/141115。根据实际 BPE 合并顺序对四字分别进行单字 ByteLevel BPE 运算，也得到相同 ID；不只检查了词表中是否存在字符串。它仍不是全量 tokenizer 或全部语境分词审计。

这排除了这两条错误由“对应汉字未入词表”或“保存日志错误解码”造成的解释。尚不能断言是训练不足、Cache 引起还是在生成前缀下的概率偏好；不修改词表、不屏蔽字节 Token、不清理输出掩盖错误。

## 对照方法与此前准备

`probe.py` 复用原 `cache_probe`，在每通道原始固定样本上重新加载 BF16/FP32 权重，比较 PGCA On/Off；另比较整段 Cache Off/On，记录逐位置候选间隔、概率差和 Cache 长度。ACT 再对两条乱码的正确参考前缀、原生成前缀记录正确字和错误字节 ID 的排名/概率。

FP32 控制禁用 TF32。每个进程是独立诊断进程，设置不修改原训练参数或模型文件。不运行正式 Benchmark，不更改通过判据；报告 complete 只表示采集完成。服务器实际前向结果现已下载并在本文上部分析；本地仍未加载完整权重。

## 本地验证

`env/bin/python -B -m unittest experiment.downstream_validation.test_token_audit experiment.downstream_validation.test_probe -v` 四项无依赖测试通过、两项 Torch 测试因本地环境缺依赖跳过。`probe --offline` 已执行，另核对 50 条精确重建、4 条单字 BPE 路径与2条异常病例。实卡证据来自用户服务器运行，本地仅执行报告汇总、数据核对与语法检查。

原始结果：`runs/v0/tokenizer_audit.json`；补充单字 BPE 后结果：`runs/v1/tokenizer_audit.json`。保留两者，不覆盖旧记录。

## 下游实际评估后续（2026-12-07）

新版完整验收已在服务器v1执行，CSC/CGEC通过；ACT完整性通过，质量仍因两条标点乱码失败。CSC另完成26731条推理，却在ChERRANT为1024字循环预测递归对齐时退出。

用户授权后已修复递归回溯与误删原样返回的清理逻辑。`analysis/csc_rescore_local.json` 用现有全部预测验证新清理视图，恢复16705行，原始主表指标与 `csc_raw_partial.json` 完全一致，原文件未改。尚未在服务器执行新版完整ChERRANT评分。此处不将ACT乱码标记为修复，也不将仅导出提交文件的FCGEC Test标记为已有本地成绩。
