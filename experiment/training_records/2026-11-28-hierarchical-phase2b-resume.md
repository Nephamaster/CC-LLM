# Hierarchical Phase2-B OOM 后恢复

用户在 BAAI 八卡 40 GiB 服务器训练，输出根为 outputs/train/Qwen3-1.7B-Base-Char-PGCA-Align-CPT。核对 joint/v0-20261127-181722 的 args.json、logging.jsonl、checkpoint-4000/trainer_state.json、cc_llm_state.json 和 joint/phase2b-a3opf2q_.log。

训练最后记录到 4230 步，最新下载的保存状态是 checkpoint-4000，计划总步数 25466。原参数为八卡、每卡 train/eval batch 1、梯度累积 32、长度 4096、BF16、梯度检查点开启，主干目标学习率 1e-5、warmup 1%、seed/data_seed 42、辅助任务关闭。save_only_model=false。B 缓存为 outputs/cache/Qwen3-1.7B-Base-Char-PGCA-Align/phase2_4096_joint/{train_b,val}。

OOM 出现在 rank1 反向传播，申请 2.35 GiB，设备剩余 2.08 GiB。进程占用 37.31 GiB，其中 PyTorch allocated 29.80 GiB、reserved but unallocated 5.87 GiB。日志 memory(GiB) 为峰值 reserved，500/1000/2000/3000/4000 步分别约 36.59/37.07/37.07/37.07/37.59，不能据此确认持续内存泄漏。

恢复从服务器原 checkpoint-4000 开始，MODEL 和 RESUME_FROM_CHECKPOINT 都指向该目录，OUT 为原 joint 根目录，按原八卡 batch、梯度累积、长度和预算执行直接 phase2_b.sh，沿用原 v0。4000 后未保存的进度会重做。原元数据设置保存完整状态，但本地没有优化器等权重文件，未验证服务器 optimizer/scheduler/RNG 文件完整性。

命令加入 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True，尝试缓解可变分配带来的碎片。该设置不改变 batch 或 Token 预算，不能保证不再 OOM。尚未在服务器执行恢复；若同一数据附近再次 OOM，应进一步分析瞬时峰值/分配，而非直接认定通过重复重启就能稳定完成。

## 11 月 29 日续训日志复核

新日志到 8060/25466 步，约 31.65%。4000 步的恢复后验证 loss 1.84791271、准确率 0.59929529 与恢复前完全相同。4010–4230 的 23 个重复日志窗口，其有效 Token 数全部一致，学习率无差异，clm_loss 最大差约 6.32e-5，支持模型、数据进度和学习率调度衔接正常。

验证 loss 在 4000/5000/6000/7000/8000 步分别为 1.84791271/1.84521366/1.84332210/1.84189875/1.84086071，仍持续下降，8000 步 Token 准确率为 60.048058%。近 1000 步训练全局梯度范数约 0.463–0.594，C1/C2/C3 梯度均非零，辅助头梯度为零。学习率到 8060 步为 6.9e-6，与原线性调度一致。

续训段的日志峰值 reserved memory 从 4500 到 8060 一直为 34.86 GiB。相较恢复前最高记录 37.59 GiB 更低，尚不能仅凭此归因 allocator 配置，也不能代表所有 rank 的实时显存。当前支持继续原配置，未看到验证恶化或持续显存上升的新迹象。

结构化记录见同目录 2026-11-29-hierarchical-phase2b-status.json、2026-11-29-hierarchical-phase2b-validation.csv。验证表保留恢复前后两个 4000 步记录并标注 segment，训练窗口统计使用重跑后的记录避免重复计数。未执行额外模型前向或修改训练代码。
