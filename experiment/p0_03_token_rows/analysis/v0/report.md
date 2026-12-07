# 已确认的结构性根因：相同的ChatML输出行被LoRA方案冻结

分析日期：2026-11-28。本次六阶段全部complete：2个CPU行审计、4个梯度版本，共8次backward，优化器更新0次、模型导出0次。原始 [v0.tar.gz](../../runs/v0.tar.gz) 和 [解包记录](../../runs/v0/summary.md)保留。本地只复核数据，未启动训练或修改产品代码。

**此前的第一嫌疑现在已被直接权重证据确认：两模型的im_end与im_start输出权重逐元素完全相同、无独立bias，且原SFT方案将这些行冻结。只改变主干LoRA无法让二者的原始logit分离。** 在当前普通贪心解码、没有对这些Token另加抑制/偏置的条件下，ID更小的im_start会在同分时先于im_end，因而监督目标im_end无法被单独选中。

**这是本轮SFT方案与现有基座ChatML初始化状态不匹配的确定障碍，不再只是两个前缀上的投影巧合。** 但它不等于所有终止符都不可能输出，不包办魔龙令牌/𫟦具体何时胜出或全部中文能力退化。新增可训练EOS行的梯度可达性已验证；尚未做一次参数更新，所以修复成功、Dev泛化和正式训练方案仍未验收。

## 1. 权重行直接证据

| 项目 | Base source / Base-INS | Shared-CPT / Shared-INS |
|---|---|---|
| im_start ID | 151644 | 153994 |
| im_end ID | 151645 | 153995 |
| 输出行维度 | 2048 | 2048 |
| im_start与im_end最大绝对差 / L2差 | 0 / 0 | 0 / 0 |
| 独立输出bias | 无 | 无 |
| 实际输入/输出base矩阵共享 | 是 | 是 |
| 原LoRA下base矩阵requires_grad | false | false |
| 指定候选内与EOS完全同权重的行数，含EOS | 94 | 23 |
| source到INS所查行变化 | 无 | 无 |

CPU直接切片读取safetensors选定行；模型运行时又确认实际base矩阵共享存储、输出头为无bias的Linear。不是仅凭config的tie_word_embeddings推测绑定，也不是拿cosine接近1替代逐元素相等。[1][2]

Base前轮FP32发现95个同logit候选，这次其中94个才是完全相同权重行；ID151843相对EOS的最大/L2差为2.384185791015625e-7（2^-22），虽在先前两个上下文投影同分，权重并不相同。这验证了之前保留“同logit不等于同权重”这个限制的必要性。94/23是本次指定候选内的已确认数量，不冒充全词表重复行扫描。

该状态在手上的原Base目录中就存在，并非PGCA或INS合并才引入。Shared当前new2old映射23/23项与特殊Token语义对应的Base ID一致；Shared-CPT行相对原Base行有约3.50e-5最大、3.93e-5 L2的微小变化，但Shared这些行彼此仍完全相同。因此不能写成Shared逐位保留原Base行，也不能据当前映射文件证明历史构建具体步骤。当前原Base目录是否逐字节等同官方仓库原件未做来源核验。

## 2. 为什么这构成训练方案的硬约束

记输出行w_end、w_start，任意隐藏状态为h。已确认无独立bias且两行相等，因此：

```text
w_end = w_start
z_end = h · w_end = h · w_start = z_start
```

原LoRA能够改变h，不能改变这两行之间的等式。若有其他Token分数更高，EOS不是最大值；若这组达到最大值，更小ID的同分候选会被优先取出。PyTorch 2.11的argmax明确在多个最大值间返回首个索引。[PyTorch 2.11文档](https://docs.pytorch.org/docs/2.11/generated/torch.argmax.html)

既有closeout的当前adapter生成配置为greedy、单beam，无suppress_tokens/begin_suppress_tokens/bad_words_ids/sequence_bias，无强制EOS，repetition_penalty=1、no_repeat_ngram_size=0。因此本次不能依靠“实际解码可能屏蔽了im_start”回避该约束；检查的是本项目已用路径，而非所有可能的logits处理器。

在不另改logits的普通softmax下，若至少K个行相同，则p(im_end)≤1/K、其EOS交叉熵≥lnK。本次已确认行集合给出：

| 模型 | 概率上界 | EOS NLL下界 |
|---|---:|---:|
| Base，K至少94 | 1.0638% | 4.5433 |
| Shared，K至少23 | 4.3478% | 3.1355 |

这是模型约束的数学界限，不是实际测得概率，也不是全部当前EOS loss都由重复行贡献。实际EOS概率约0.04–0.05%、NLL约7.6–7.8，离该上界仍远。LoRA仍能通过h改善这组相对其他Token的分数，所以之前EOS loss会下降、梯度也非零；它无法独立抬高组内的im_end。

**约束针对受监督的im_end。** 原生endoftext是另一条不同输出行，不能据此声称模型永远不可能通过任何结束符或字符串停止。输入Embedding也因绑定而包含相同行，但位置和周围角色文本仍有信息，不能夸大成模型完全无法理解消息边界。

## 3. EOS监督有梯度，受限的是可调整的参数

对同一冻结Train/1（530输入Token、501个有效目标，其中EOS1个），原LoRA的full_sft和eos_only均产生有限、非零LoRA梯度；冻结的Embedding/head参数grad为None。说明不是EOS loss没算进去或整个LoRA梯度链断开，而是不能直接优化EOS独立输出行。[2]

新增版本严格保持原LoRA全部权重、原训练mask及辅助头冻结，只增加一个2048元素的EOS参数，并在输入/输出之间共享。

| 项目 | Base | Shared |
|---|---:|---:|
| 原LoRA可训练元素 | 17,432,576 | 20,549,632 |
| EOS版本可训练元素 | 17,434,624 | 20,551,680 |
| 新增EOS参数量 | 2048 | 2048 |
| 原/新版本初始Train/1和Dev/4完整logits | 逐位完全相同 | 逐位完全相同 |
| 完整SFT损失下EOS参数梯度L2 | 0.32231 | 0.29625 |
| EOS-only损失下EOS参数梯度L2 | 150.73546 | 141.86753 |

两版本不仅彼此初始相同，也与前轮closeout对应adapter的两份BF16完整向量逐位一致；本次并未换起点、随机重置旧LoRA或通过新初始化先改输出。原/新版本完整SFT损失分别都为Base1.10184956、Shared1.12691998，EOS-only分别都为7.81675959、7.59416962。

EOS参数共享输入/输出两条路径，因此其总梯度不能冒称纯输出梯度。hook按实际dL/dlogit及head输入核算的EOS-only输出行贡献L2，Base约150.70260、Shared约141.86920，均非零，且EOS与im_start期望的输出行梯度明显不同；原方案正好没有这项独立自由度。

完整SFT平均分母501、EOS-only平均分母1，不用二者范数比推断EOS应上调多少倍。Shared每组268个LoRA参数中196个非零，单条样本不足以验收每个PGCA支路，也不据其余零梯度自动认定新缺陷。所有8次反向均有限，实际可训练mask和参数值、核心base行未变。

## 4. 本次已经证明与尚未证明

**已证明：** 指定原source及INS中的相同行、无bias、运行时绑定、原SFT冻结；由此形成raw greedy im_end选择约束。EOS监督可传到主干LoRA；保持绑定的新EOS行参数从同一函数起点收到非零梯度，具备打破行相等的可训练通道。

**未证明：** 新参数训练后一定恢复停止、不会过早结束、能够泛化到独立Dev或恢复其他任务能力；也未重放历史DDP/优化器行为。本次一次优化器更新都没有，不能把“有梯度”写成“已经修复”。魔龙令牌/𫟦与EOS不是相同输出行，哪一个异常Token胜出还取决于h和其他输出行，本次不把每个异常词归为同一Token映射错误。

## 5. 明确的下一步

现在已有依据进入**小规模修复A/B**，无需再为这个结构约束重复做生成异常排查。优先Base一条路线，用相同起点、数据、顺序、seed和固定预算，只比较原LoRA与原LoRA+可训练EOS行，保持既有模板/标签/Benchmark协议；不先改EOS目标、全量解冻Embedding、强制EOS或任意屏蔽Token。

验收同时要求：更新后EOS确实与im_start输出行分离；独立Dev完整答案能正常结束；正文途中不提前结束、答案内容不明显退化；保存/重载/合并保留新Token参数且推理一致。通过这些条件后再决定完整General-SFT或现有adapter修复训练，不能把原配置继续训练/简单加EOS权重当作解除结构约束的方法。

本轮仅完成分析，不实施上述训练或产品修复。无需为本次专项再补文件/重跑。BAAI侧级联训练仍独立；相同基座特殊Token与SFT冻结配置若被其后续INS沿用，应在进入该阶段前修正，但本次没有验收或操作那条训练线。

## 证据与复核

- [1] [Base行审计](../../runs/v0/base/rows/rows.json)、[Shared行审计](../../runs/v0/shared/rows/rows.json)。权重在学校CPU直接切片比较，本地核对报告及方法，不冒称本地重读原始完整权重。
- [2] [Base原LoRA梯度](../../runs/v0/base/original/gradients.json)、[Base EOS行梯度](../../runs/v0/base/eos_row/gradients.json)、[Shared原LoRA梯度](../../runs/v0/shared/original/gradients.json)、[Shared EOS行梯度](../../runs/v0/shared/eos_row/gradients.json)，同目录model.json记录运行时绑定、原adapter键/值核对及训练mask。
- [3] [本地audit.json](audit.json)、[复核脚本](analyze.py)。独立解码8份末端向量、4组原/新及旧baseline逐位一致；核对6阶段、8反向、有限性、501/1分母、+2048参数量、候选行数94/23、source/INS一致、当前mapping23项和0次优化器更新。
- [4] [此前收尾结论](../../../p0_03_closeout/analysis/v0/report.md)。其中“尚未读取实际权重行”的限制已被本专项补齐，其他历史/生成边界保留。

实际环境：Python3.12.9、Torch2.11.0+cu128、Transformers5.19.0、Swift4.6.0、PEFT0.20.0，A6000物理GPU1，BF16/SDPA/seed42、无Cache、非重入检查点。服务器Git身份null。本地分析基线master/1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05；原始数据/压缩包未修改，无新GPU或训练执行。

复核命令：`PYTHONDONTWRITEBYTECODE=1 python -B -m experiment.p0_03_token_rows.analysis.v0.analyze`。所有实现的身份、梯度计数、约束及独立向量断言通过。
