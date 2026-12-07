# 下游验收失败定位

只读分析 2026-12-06 的级联 CSC、CGEC、ACT 失败样本。不训练、不保存模型、不改验收阈值或正式指针，不运行完整 Benchmark。路径固定在 `token_audit.py` 的 `MODEL/REPORTS`，对应这一次失败记录；不要将其他模型或轮次混入。

**实卡对照已完成，当前无需重跑。** ACT/CSC/CGEC 分别位于 runs/v2、v3、v4；5个固定前缀的20组对照中，BF16均未通过原数值判据，FP32均通过。稀有字的错误字节偏好在FP32下仍存在。[最新分析](analysis.md)包含适用边界、逐位置记录修正和后续建议。以下命令保留供复现，不表示需要再次执行。

## 本地已完成

`runs/v1/tokenizer_audit.json`（保留初版 v0）：按 checkpoint 的 ByteLevel 解码规则重建了全部 50 条输出，与保存的 raw 全部一致。两条 ACT 标点输出含孤立的 UTF-8 后续字节；输入和参考没有替换符。四个对应汉字都有单 Token，独立执行其 ByteLevel BPE 合并也能得到相同单字 ID。因此目前定位到模型生成了字节碎片，不能据此认定 tokenizer 文件损坏，也没有证据要求重建词表。细节见 [本地结论](analysis.md)。

## 服务器只读对照

本目录被 Git 忽略，需要手动同步源码文件，保留服务器已有 `runs/`。需要实际完整 INS 权重、三项 Adapter 和原本的失败报告及 samples；本地只下载了配置与日志，且本地 Python 无 Torch 环境，无法完成真实权重前向。

在服务器项目根目录执行，可并行使用三个空闲 GPU：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/evaluation/bin/python -B \
  -m experiment.downstream_validation.probe --task csc &
CUDA_VISIBLE_DEVICES=1 .venv/evaluation/bin/python -B \
  -m experiment.downstream_validation.probe --task cgec &
CUDA_VISIBLE_DEVICES=2 .venv/evaluation/bin/python -B \
  -m experiment.downstream_validation.probe --task ancient &
wait
```

每个进程独立分配 `experiment/downstream_validation/runs/vN/`，打印确切目录，不打包或覆盖旧记录。每个任务分别重新加载 BF16、FP32 模型，比较 PGCA On/Off。固定同一真实模板和同一参考续写；记录逐位置 Top-1、Top-2 margin、概率误差、中心化误差，以及整段 Cache Off/On 对照。保持原 `isclose` 判据，不因为 BF16 失败而自动放宽；FP32 对照显式关闭 TF32。只运行每通道一条短参考续写，无自由生成。

ACT 还在两条乱码样本的正确参考前缀与原生成前缀下，对照正确汉字 Token、实际错误字节 Token 的概率和排名。这些额外 logits 是完整前缀、Cache Off 的教师强制结果，不能直接冒充原增量生成轨迹的复现。

将终端打印的新 `runs/vN/` 小目录下载回来即可，包含 `tokenizer_audit.json` 和对应任务的 `cache_probe.json`，不含模型权重。`complete=true` 只表示对照收集完成，绝不表示模型通过了正式验收。

## 判断边界

- FP32 On/Off 都通过，而 BF16 都失败：支持低精度数值路径差异，需要据数值证据设计验收策略。
- FP32 Off 通过、On 失败：优先追查音形分支；不能凭此直接归因某层或某算子。
- FP32 Off 也失败：继续追查共有主干、比较方法或运行环境。
- 正确汉字在参考前缀下排名低：支持权重对稀有字预测不足；若完整前缀预测正确但原轨迹错误，仍需在相同增量前缀复现后定位。

本地辅助检查：

```bash
env/bin/python -B -m unittest experiment.downstream_validation.test_token_audit -v
env/bin/python -B -m experiment.downstream_validation.probe --offline
```
