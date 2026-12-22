# 继续预训练

阶段顺序：

```bash
bash scripts/train/cpt/phase1.sh
bash scripts/train/cpt/phase2_a.sh
bash scripts/train/cpt/phase2_b.sh
```

每个脚本顶部直接列出该阶段全部训练参数。Phase1 训练主干并冻结 PGCA；Phase2-A 只训练音形分支，Phase2-B 进行全参数低学习率联合训练。Phase2 默认纯CLM，不启用辅助损失，辅助头冻结且不进入优化器。

Phase2固定使用有效监督Token的60:40：`T=min(PHASE2_TOKENS, available)`，预算0表示全部；`T_A=T*3//5`，`T_B=T-T_A`。10B对应6B+4B，数据不足时按实际可用量缩放，不按样本数或step拆分。有效目标定义为`labels[1:] != -100`，不含dummy/padding和忽略位置。A使用`[0,T_A)`，B使用`[T_A,T)`；切在一条序列中时上下文可以重叠，监督位置不重叠。A默认LR为`5e-5`；B全部有效可训练参数统一使用`PHASE2_B_LR=5e-6`，不再提供独立分支学习率。

单阶段脚本的 `MODEL_NAME` 是输入模型名称。Phase1例如传`B-Char-PGCA`，输出`B-Char-PGCA-Align`；Phase2-A/B沿用同一个输入名，输出`B-Char-PGCA-Align-CPT/phase2_60_40/{adaptation,joint}`，与历史1:99阶段目录隔离，不删除历史checkpoint。Char CPT仍直接追加`-CPT`，保持100%全参CLM。总入口使用构建模型名，自动完成阶段名称衔接。

Phase2-A/B的`ENABLE_AUXILIARY_TASKS`默认false；此时不执行辅助头前向或辅助监督统计，不累计辅助warmup Token。辅助代码及显式true入口保留，但不是本轮标准训练。PGCA、Feature Embedding、C1/C2/C3按阶段规则训练，无需重建模型。

```bash
ENABLE_AUXILIARY_TASKS=false bash scripts/train/cpt/phase2_a.sh
ENABLE_AUXILIARY_TASKS=false bash scripts/train/cpt/phase2_b.sh
```

也可在 `scripts/train/run.sh` 前设置相同环境变量。Phase1、Char CPT 保持辅助任务关闭，INS/下游策略不变。关闭开关不同于把辅助权重设为 0；每个 checkpoint 的 cc_llm_state.json 记录实际开关状态。更改开关会改变可训练参数/优化器分组，切换实验时用 MODEL 从完整权重开始新运行，不直接 resume 另一开关状态的优化器。

`pgca_aux_enabled` 表示模型结构是否包含辅助头，新开关控制本次训练是否使用它们。false 不删除现有辅助头；原本不含辅助头的完整 PGCA 模型也可在 false 下训练。

Char 对照路线：`MODEL_VARIANT=char MODEL_NAME=B-Char PHASE1_MODEL=/path/to/B-Char STAGES=phase1,cpt bash scripts/train/run.sh`。Phase1 使用相同语料训练标准 Char 主干；随后 `char.sh` 自动读取 Char-Align 指针，以同一 Phase2 共享池进行全参数 CLM，默认监督上限 10B，不划分只训练分支的 A 段，也不启用辅助任务。`CPT_MODEL` 可覆盖 Char 的 Phase2 输入。标准 Qwen3 不能使用 PGCA 专属的多任务 loss，因此复用插件中的 CLM 分支与既有零目标过滤、token 归一化、检查点发布逻辑。

数据预处理默认 `DATASET_NUM_PROC=4`，编码单批默认 `ENCODING_BATCH_SIZE=32` 篇文档。两者都能在命令前覆盖；编码单批与 GPU 训练 batch 无关。长文档先编码再切分，一批可能扩展为许多训练片段，因此不沿用 Swift 的 1000 篇编码批次。减少单批文档数用于控制中间结果内存，不保证对所有机器都提速；并发应根据实际 CPU、内存和磁盘吞吐选择，不是越大越好。

`DATASET_NUM_PROC=1` 时，CPT 插件将编码预处理的 `num_proc` 转为 `None`，让编码在当前进程执行，避免额外的进程池数据传递。编码启动时会显示实际进程数和编码单批文档数。原生预处理缓存默认复用（包括 Phase2-A）；这些设置不改变样本内容、切分长度或训练 Token 预算。

默认数据：

```text
data/pretrain/phase1/{train,validation}
data/pretrain/phase2/{train,validation}
```

数据包中的 `train/*.tar.xz` 必须先按根目录 README 给出的命令原地解压；训练脚本不会自动解压或删除压缩包。训练缓存写入 `output/current/cache/<MODEL_NAME>/`，不同模型名称默认使用不同缓存。A/B 使用同一数据、token 预算、长度和随机种子，保证监督区间不重叠。

Phase1、Char CPT 默认每卡 batch 8、累积 4。PGCA-A 默认每卡 batch 8、累积 1。PGCA-B 默认每卡 batch 1、目标有效 batch 256，按实际进程数向上取整计算梯度累积步数。两卡累积 128，八卡累积 32，显式传入 `GRAD_ACCUMULATION` 可覆盖。PGCA-B 的 warmup 默认 1%，总更新步数由单遍训练数据量和有效 batch 决定。GPU 用 `CUDA_VISIBLE_DEVICES` 选择，数据预处理进程数默认 4。

A的prepared目录为`phase2_<长度>_60_40_adaptation`，B为`phase2_<长度>_60_40_joint`，两者默认继续共享既有`phase2_<长度>.raw`，不用重建成品语料或重新编码。显式指定CACHE_DIR时仍默认使用其对应.raw；可用RAW_CACHE明确指定共享池。prepared报告记录schema、数据文件元信息、seed、长度、实际监督区间和领域统计（原编码没有来源字段时注明unavailable），另存Tokenizer语义内容快照，不计算代码/模型哈希。协议、源数据、Tokenizer、预算不一致时拒绝错误复用并要求新目录。GPU数或每卡batch变化仍可自动重建物理视图，旧60:40视图保留为.previous-*，逻辑监督区间不变。

标准A/B入口不再读取绝对`ADAPTATION_TOKENS`；检测到该旧变量会提示unset，避免环境残留切回历史协议。绝对预算仅在数据准备工具显式`--partition legacy-absolute --adaptation-tokens N`时可用，不作为新Phase2训练入口。

原生编码导出和后续准备可分开恢复：`.raw/train`、`.raw/val`完成时直接复用；准备在临时目录完成后发布，未完成目录保留为.incomplete-*。自动重建失败时保留原缓存，60:40协议成功后也保留旧物理视图。原生导出不完整时提示具体split并保留原文件；可指定新RAW_CACHE。长度、seed或预算变化仍需对应新目录。

参数仍在阶段脚本顶部，单机默认自动通信端口。A发布实际最终checkpoint，B从该权重开始新的优化器/调度器；同阶段resume单独恢复optimizer、scheduler和RNG，不复用A的优化器到B。`optimizer_groups.json`记录实际覆盖的参数及初始LR；`cc_llm_state.json`保存每checkpoint的累计有效目标、真实样本与阶段/分区/训练契约。计数排除dummy和eval，resume沿用历史计数，不把已跳过的数据重复累计。跨阶段、跨分区或缺失优化器状态的resume会报错。A要求原训练配置，B另支持下述缩卡恢复。

完整监督预算到达时强制保存终点。`next_stage_model.txt`仍可指向B的有限Dev最佳checkpoint，`budget_endpoint_model.txt`单独指向完整40%结束时的checkpoint；`checkpoint_selection.json`明确两者路径及各自累计Token，不把早期最佳模型标成10B终点。`phase2_training_report.json`记录计划/实际Token、样本、step、参数组、运行时间和设备。未完整消耗阶段预算时保留checkpoint及partial报告，不发布完成指针；此时可同阶段resume。CPT逻辑根目录同步发布B的最佳/终点指针，旧指针目标记录在新运行的selection报告中，旧模型文件不删除。

B需要同时保留最佳和终点，`SAVE_TOTAL_LIMIT=1`会提前报错；使用至少2（默认3），或0表示不轮转限制。

CPT支持MAX_STEPS（默认-1，单遍）与SAVE_ONLY_MODEL（默认false）。Phase2使用MAX_STEPS提前结束会记录partial，不能作为阶段完成；小规模完整验收应使用小数据/小PHASE2_TOKENS。SAVE_ONLY_MODEL=true的checkpoint不能恢复优化器。独立集中冒烟流程保留在main。

断点恢复：

```bash
RESUME_FROM_CHECKPOINT=/path/to/checkpoint-N bash scripts/train/cpt/phase2_b.sh
```

Phase2-B 默认在原版本目录续跑。加 `RESUME_NEW_VERSION=true` 时，仍从指定断点恢复优化器、调度器和全局步数，Swift 在同一个 `joint/` 下自动创建下一版本。若已有 `v0-时间戳`，新日志和后续 checkpoint 写入 `v1-时间戳`。新版本的保存轮转仅作用于新目录。原版本若仍持有最佳模型，选优指针可以继续指向它，完整预算终点则指向新版本。

Phase2-B 单机 DDP 可以从 8 卡 × 每卡 1 × 累积 16，恢复到 4 卡 × 每卡 1 × 累积 32。保留原始训练缓存及其补齐行、每卡 batch、有效 batch、随机种子和单遍采样设置。不要重新准备四卡缓存。恢复时只使用 B 自己的完整 checkpoint，无需再查 A 的指针。新保存和验证间隔按全局 step 生效。

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 NPROC_PER_NODE=4 \
MODEL_VARIANT=pgca MODEL_NAME=B-Char-PGCA STAGES=phase2_b \
TRAIN_BATCH_SIZE=1 GRAD_ACCUMULATION=32 EVAL_BATCH_SIZE=1 \
SAVE_STEPS=1000 EVAL_STEPS=1000 ENABLE_AUXILIARY_TASKS=false \
RESUME_FROM_CHECKPOINT=/path/to/phase2_60_40/joint/vN/checkpoint-3500 \
bash scripts/train/run.sh
```

在日志中核对 `[phase2b/resume]` 的 step、有效 batch、跳过的全局样本槽数和保存周期。缩卡按保留的逻辑 rank 恢复 RNG，浮点归约顺序及随机流分配会改变，不保证权重逐位相同。
