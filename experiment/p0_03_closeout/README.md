# P0-03 单批次收尾

把剩余三项合在一次运行：训练阶段/EOS、实际Swift损失核对、FP32合并参考。复用已完成的标签、环境与BF16合并结果，不再全量扫描、切换环境或自动追加实验。

**学校v0已完成并分析：[收尾结论](analysis/v0/report.md)。** 发布权重与FP32合并参考一致、损失确实计入EOS，但adapter在500步及以后仍不正常结束。当前模型生成验收未通过；精确机制保留未知，本轮停止追加诊断。下面命令保留供复现，不需再次执行。

## 学校服务器操作

1. 同步整个 `experiment/p0_03_closeout/`。依赖原有 `p0_03_eos`、`p0_03_merge`（含inputs）、`p0_01_generation`及当前scripts；这些已经用于前几轮。`experiment/`被Git忽略，仅git pull不会同步新增工具。
2. 学校仓库根目录执行：

   ```bash
   GPU=1 bash experiment/p0_03_closeout/run.sh
   ```

   默认 `.venv/train/bin/python`。使用空闲物理GPU编号；不修改服务器依赖、原训练参数和权重，不执行训练、反向传播或模型导出。
3. 只下载最后打印的 `experiment/p0_03_closeout/runs/vN.tar.gz`。自动包含原始记录、完整小范围logits、失败日志及汇总，避免SFTP忽略pt。缺文件或部分失败也会打包并继续其余可独立运行项；进程异常被硬杀时可能来不及打包，保留整个对应vN目录。

## 固定范围

| 项目 | 范围 |
|---|---|
| Base BF16状态 | source、adapter500/1000/1500/1641 |
| Shared BF16状态 | source、adapter500/1000 |
| 固定数据 | 每模型原Train视图10条、Dev视图10条；只检查前100行以取得所需行数 |
| 已知坏参考 | 排除之前证实不完整的Dev/3；Dev/4完整前缀必须与旧冻结IDs相同 |
| 参考保留 | 使用完整编码参考，无截断；其他参考的语义完整性不自动视为已证明 |
| 正文/EOS | 所有状态分别汇总受监督正文与所有Assistant im_end的NLL；每例保存最后Assistant EOS前的分布/排名 |
| 有界续写 | 每状态仅首条Train与Dev/4，最多64新Token；合计至多16次、1024新Token |
| 实际损失 | 仅当前Base1641、Shared1000；真实Swift Trainer，两条不等长参考组成同批次，比较原labels/屏蔽EOS与直接逐TokenCE |
| FP32推理 | 仅当前两个adapter的上述2前缀，共4个点；无额外自由生成，与同批BF16向量对照 |
| CPU合并 | 仅当前两个adapter；FP32加载原模型、safe_merge后逐Tensor按published存储dtype比较，不保存新模型 |

最多8个BF16状态、2个FP32小对照、2个CPU合并任务，顺序独立进程，一次一个模型。缺失的中间checkpoint记录blocked，不替换成其他run。最终CPU合并不依赖样本准备成功。

每例EOS统计来自完整参考的因果前向；仅上述两条诊断点另做EOS之前的独立前缀前向，保留两种计算路径差异。保存的完整向量与续写使用同一独立前缀，不把可能的数值/因果实现差异隐藏成同一路径。

训练参数来自两个已固定run，不按“最新”目录选取；原基座外部路径不猜测。Tokenizer、固定Dev/4前缀、原adapter的声明基座及加载值均检查。仅对记录的unpacked/default-loss方案重建；不兼容损失设置保留unsupported而不静默套公式。

## 结果与判读

`runs/vN/summary.md`列所有阶段与正文/EOS NLL，`summary.json`汇总收集状态、损失检查、精度和权重比较。每模型的spec/preflight/samples冻结身份与输入；每阶段保存model/status/worker.log，评分阶段另有scores、metrics、两条生成及两份完整末端logit向量。当前adapter另有loss_check，CPU阶段有published_tensors。

数值一致与收集完成分别记录：`all_collected`不是模型验收通过；`matches_manual`是当前单设备eval损失与直接CE的比较（atol/rtol均1e-5），不是历史训练正确的证明。FP32合并的`all_equal_after_storage_cast`可核查发布值，但不能据一次匹配补造历史导出来源。不同dtype的`values_and_dtypes_equal=false`也不能直接判坏。

Train样本只确认属于原训练视图，早期checkpoint是否已消费仍记unknown，不重建/猜测历史shuffle。source同样接收INS风格固定输入，其结果不是原生协议的完整能力分数。此批不扩展P0-06 Cache/HF/vLLM验收，不评估官方模型，不触碰BAAI侧级联训练。

**停止条件：** 本批完成后，结合已有证据给出通过/失败/未知清单及训练动作是否有依据。未知项保留，不自动追加GPU实验、索取零散文件或启动重训。

## 本地检查

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 \
  /tmp/cc-p003-closeout-env/bin/python -B -m experiment.p0_03_closeout.checks
```

小型真实Qwen3、非零LoRA、实际PGCA和Swift Trainer损失路径检查；覆盖不等长padding/因果错位、EOS屏蔽、固定样本与前缀身份、FP32合并、原基座身份拒绝、缺失/失败归档。真实1.7B权重/GPU结果仍需学校执行；本地临时CPU测试环境不修改项目或学校环境。

最终7项检查通过（9.672秒），两CLI帮助和shell语法检查通过。[验证日志](verification/checks.log)。
