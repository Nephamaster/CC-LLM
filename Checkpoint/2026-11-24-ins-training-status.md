# Shared INS 训练初期状态

依据 `outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT-INS/adapters/v1-20261124-195245/` 的 args.json、sft_report.json、logging.jsonl。当前日志到 140/1637 步，约 8.55% Epoch，累计 Assistant 监督目标 5,810,510，已耗时 1 小时 26 分。

输入是本轮 B checkpoint-1000。实际使用 2 卡、每卡 batch 2、累积 16，有效 batch 64，与先前命令示例的每卡 1 / 有效 32 有区别。长度 4096、BF16、SDPA、梯度检查点开启，LoRA rank 16 / alpha 32 / dropout 0.05，学习率 1e-4，训练 1 Epoch，warmup 5% 对应约 82 步。日志确认已过 warmup。

报告记录 20,549,632 个可训练参数，536 个参数张量全部为 LoRA，覆盖主干、9 层 PGCA、Shared 四层上下文编码器和特征投影，没有可训练辅助头。PGCA 开启，Assistant-only 监督，辅助损失关闭。

训练 loss 与梯度均有限。10–40 步日志 loss 算术平均 1.35099，50–80 为 1.28927，90–110 为 1.20091，120–140 回升到 1.29828，跨区间样本不同，不能单凭回升认定过拟合。梯度范数最大 0.35365，后期约 0.11–0.14。仅有第 0 步验证 loss 1.37785959、Token 准确率 68.123863%、有效目标 1,424,863；尚无训练后的验证或生成验收文件。

显存指标为峰值 reserved 46.39 GiB，接近用户此前提供的 A6000 容量，当前日志未见 OOM。近段训练约 35 秒/更新步，剩余训练约 15 小时，另有验证/保存/生成验收耗时。当前建议继续，等第 500 步验证与 checkpoint 生成检查再判断质量。sft_report 证明训练配置与参数范围，尚不能证明回答质量或 EOS 终止行为。

## 11 月 25 日 checkpoint-1000

新增保存时 Dev 报告 `checkpoint-1000/dev_check/v0/report.json`。轻量检查仅生成 1 条 instruction Dev，未停止、未生成 im_end、达到生成预算并命中重复检测，因此 quality_passed=false。EOS 标签监督和训练/推理 Prompt 对齐通过。full_audit=false，Cache 与 Adapter 效果均未检查，报告中的 adapter.passed=true 在此模式下不能证明实际 Adapter 效果。该目录未下载 samples.jsonl，无法判断具体重复内容或归因模型、生成预算、Cache 路径。

当前 LMEH 入口仅加载完整模型，未提供 LoRA 参数。用户要直接评估该 checkpoint，可调用现有 instruction.finish.merge_model 将指定 CPT + INS Adapter 导出到独立目录，再用 EVAL_MODE=instruct、HF 后端评估。此导出不经过完整选优验收，生成异常应随结果说明。完整 finish 流程另有多样本 Cache/Adapter/生成验收。当前本地缺少实际权重，未执行合并或 benchmark 推理。
