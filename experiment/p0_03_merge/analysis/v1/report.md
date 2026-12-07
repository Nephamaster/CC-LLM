# P0-03：训练与评估环境得到完全相同的异常结果

分析日期：2026-11-28。本地基线 `master / 1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05`。本轮分析学校服务器新增 [v1](../../runs/v1/summary.md) 以及补齐完整 logits 的 [v0](../../runs/v0/summary.md)，原始结果保留。

> 后续已取得两个原始run记录，见[训练进度与选模分析](../v2/report.md)。Base完成1641步/1epoch，Shared中断于1295但实际评估1000步/0.611epoch，保存时轻量Dev失败提示亦已核对。下文末尾“Base记录缺失/Shared日志只到140步”及整run补传事项是本轮分析当时状态，现由v2替代，不需重复补传整个run。

**换回当前训练环境后，异常没有变化：16对完整logit向量逐元素位模式相同，8对有界续写逐Token相同。** 这使“仅因评估环境升级而产生弱EOS/异常标记”的解释在本次受控条件下不成立。INS adapter在当前训练环境的HF推理中，同样在答案末端选择魔龙令牌/𫟦，并继续生成到上限。

**下一步应核查真实训练进度、checkpoint选择和Dev生成验收，不必原样重跑本实验，也不足以直接决定重训。** 原训练环境中的推理不等于重现历史训练前向、损失计算或反向传播；两个环境复用的项目前向路径也可能存在共同问题。现有证据把症状定位到“原模型加载INS adapter之后的行为变化”，尚未确定是哪一步训练/选模或共同推理机制导致它。

## 1. 本轮控制与证据完整性

| 项目 | v0：评估环境 | v1：当前训练环境 |
|---|---|---|
| 解释器 | `.venv/evaluation/bin/python` | `.venv/train/bin/python` |
| Python | 3.12.9 | 3.12.9 |
| Torch | 2.14.0+cu130 | 2.11.0+cu128 |
| Transformers | 5.20.2 | 5.19.0 |
| ms-swift | 4.6.1 | 4.6.0 |
| PEFT | 0.20.0 | 0.20.0 |
| GPU | A6000，物理GPU1 | A6000，物理GPU1 |
| 计算设置 | BF16 / SDPA / seed42 / Cache Off | 相同 |

两轮均使用Base/Shared各Dev/4和GSM8K/0两个固定完整前缀，分别运行source、adapter、remerged、published，共每轮8阶段。冻结输入、模型/adapter/published路径和preflight一致，八阶段model元数据除runtime外一致；没有把新checkpoint或新前缀混入环境对照。两轮服务器Git身份均为null，版本和路径记录不替代历史环境源码快照或权重内容身份。[1][2]

本轮已收到两轮全部16份 `logits.pt`，每文件2向量，共32向量。上一轮“缺少8份pt、只能引用服务器完整向量统计”的限制已解除。没有在本地加载1.7B模型或重跑GPU；本地独立复核的是服务器保存的float32展开logits，其原计算精度仍为BF16。[2]

## 2. 环境差异没有改变本次完整向量或续写

| 对比 | 本地复核结果 | 分母与范围 |
|---|---|---|
| v0 vs v1 完整logits | 16/16对位模式相同，最大差0 | 2模型×4形态×2前缀，每环境2,447,640个元素 |
| v0 vs v1 EOS/Top-K记录 | 全部相同 | 每环境16份下一Token分布 |
| v0 vs v1 生成IDs | 8/8对完全相同 | 2模型×2生成形态×2前缀，每环境512新Token |
| v0 vs v1 权重比较报告 | Base/Shared均相同 | 当前新鲜合并与published的逐Tensor差异报告 |
| 每轮服务器内部logit对照 | 本地32组复算与服务器一致 | 每轮16组、两轮32组，重复相同证据，不是32个独立随机样本 |

生成记录中config序列化差异只涉及Transformers版本号（以及缺失字段与显式null的表示）；greedy、Cache Off、两个EOS、预算、beam等实际控制参数相同。不能将config记录字节不同误解为本次采样行为不同。[2]

本轮比较的是同一原生HF探针在两环境的完整前缀前向和64 Token续写，不是Harness/vLLM对照，也不是训练态attention/损失/反向传播。因此不能据此宣布全部后端和Cache路径一致，更不能关闭先前P0-06的五个分歧样本。[3]

## 3. 未合并adapter的异常在训练环境再次确认

下表仅列未合并adapter，EOS是受监督的 `<|im_end|>`；概率乘100显示为百分比。

| 模型 / 前缀 | EOS概率 | EOS排名 | argmax |
|---|---:|---:|---|
| Base Dev/4 | 0.04108% | 21 | 魔龙令牌，ID115984 |
| Base GSM8K/0 | 0.04070% | 30 | 魔龙令牌，ID115984 |
| Shared Dev/4 | 0.05110% | 22 | 𫟦，ID107046 |
| Shared GSM8K/0 | 0.05082% | 22 | 𫟦，ID107046 |

Dev/4完整参考末端，原source的首选是 `<|endoftext|>`，Base62.38%、Shared69.04%；加载INS adapter后首选变为异常标记。本轮完整向量复算确认这不是Top-K摘要造成的错觉。但原source同样接收INS风格固定前缀，GSM8K原source并非EOS首选，不能以此推导“SFT使所有任务全面退化”。[1][2]

v1的adapter/published共8条续写均没有两个EOS ID，全部触发MaxLengthCriteria，到64新Token结束。Base两对以及Shared Dev/4共3/4对adapter/published的生成IDs相同；Shared GSM8K仍在第10个新Token分叉，adapter ID107046、published ID62001。这个差异在两个环境中原样复现；不能称adapter/published完全等价，也不能说重新合并即可修复异常。[2]

## 4. 合并差异仍存在，但不是EOS症状的必要条件

两轮新鲜合并参考的权重差异报告相同：

- Base：196个不同Tensor、24,296,360 / 1,720,574,976个不同元素，1.4121%；
- Shared：268个不同Tensor、32,603,006 / 1,884,813,402个不同元素，1.7298%；
- 最大权重绝对差均0.001953125；无缺失/额外/dtype不符；差异键分别对应全部Base LoRA目标和Shared训练报告中的LoRA目标；Embedding及绑定LM head与新鲜参考一致。

本地从完整向量独立复算了两轮的max/RMS/去常数偏移RMS、argmax、TV和原isclose判定。每轮排除source后12组形态间对照，argmax均相同，但全词表isclose仍全部false（atol0.1/rtol0.02）；adapter/published的TV仍约0.000560–0.002273。没有通过调大容差消除差异。[2]

原adapter加载核对通过，adapter未合并时已出现弱EOS、异常标记与无终止续写。因此发布差异不是这些症状发生的必要条件。两环境得到相同新鲜合并参考也并不证明它复现了历史实际导出的计算路径；历史dtype、算术顺序/设备等证据仍不足，不能把全部权重差异确认为舍入，更不能宣称其无行为影响。[1][2]

## 5. P0-03当前验收与下一步

| 项目 | 当前结论 |
|---|---|
| EOS已经生成但框架未停止 | 本轮不支持；8条生成都未选中EOS |
| 当前评估环境升级是唯一原因 | 本次固定前缀、HF/BF16/SDPA/Cache Off条件下不支持；换回当前训练环境结果完全相同 |
| 合并/发布是异常发生的必要条件 | 不支持；未合并adapter已复现症状 |
| adapter加载失败或完全未生效 | 本轮加载值核对及source/adapter对照不支持 |
| 导出时Embedding/绑定LM head被另行换错 | 本轮与新鲜参考一致，未发现该证据；更早词表迁移另论 |
| 全部合并数值/生成一致性 | 未通过，差异成因未完全确定 |
| 历史训练实际消费正确labels并充分学到终止 | 未证实；先前原视图重编码检查不是历史训练消费证明 |
| checkpoint经过完整Dev生成与发布选优 | 记录不足，不能声称通过 |
| P0-03整体 | 尚未闭环 |

**当前需要补的是已有训练记录，不是再跑同一组GPU实验。** 两个原始INS run分别是：

```text
outputs/train/Qwen3-1.7B-Base-INS/adapters/v0-20261125-151151/
outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT-INS/adapters/v1-20261124-195245/
```

优先回传这两个run已有的：

1. run级和实际评估checkpoint级 `args.json`、`sft_report.json`、完整 `logging.jsonl`；
2. 保存checkpoint的 `trainer_state.json`，至少包括本轮1641/1000，以及任何用于选优的其他checkpoint；
3. 已有 `dev_check/*/report.json` 及对应原始生成记录；
4. 若执行过正式finish，相关 `instruction_selection.json`、候选验收和merged_check报告；若从未产生，明确缺失，无须补造。

这些是已有JSON/日志，无需下载整份权重或训练数据；参数文件如含凭据应先去除。本地目前仍没有Base完整训练记录；Shared logging只到step140，也没有trainer_state或instruction_selection。Shared旧轻量Dev报告 `full_audit=false, passed=false`、实际组内仅1条，不能当作完整10条生成验收，更不能用当前finish.py的门禁实现代替过去执行证据。[3][4]

拿到记录后，先核对实际训练步数/epoch、eval_loss与所选checkpoint、EOS/停止验收是否参与选优，再决定是否需要用已有早中晚checkpoint做小规模阶段定位。这样才能区分“从训练早期即异常”“随训练进度出现”“选错/提前导出的checkpoint”等解释。现阶段不改BAAI侧另一条级联训练线，也不直接启动General-SFT重训。

## 复核方法与证据

- [1] [v1运行汇总](../../runs/v1/summary.md)、[v0运行汇总](../../runs/v0/summary.md)及各阶段原始model/eos/generation/weight记录。
- [2] [独立复算audit.json](audit.json)、[分析脚本](analyze.py)。本地Python3.14.6、NumPy2.5.3 CPU读取保存的FloatStorage，以受限pickle元数据解码和ZIP原始float32字节读取避免依赖本地Torch；未执行任意pickle导入。跨环境比较包含float32位模式，内部统计用float64独立重算，与服务器Torch双精度统计在1e-10相对/1e-12绝对误差内一致。所记录Token的log-prob与独立float64重算最大误差1.1703e-5，属于记录的FP32 log-softmax与复算精度区别，不改变rank/argmax。
- [3] [v0分析](../v0/report.md)、[EOS/Cache/训练标签分析](../../../p0_03_eos/analysis/v0/report.md)。v0下载缺口已补齐，历史报告仍保留当时证据状态。
- [4] [Shared旧Dev报告](../../../../outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT-INS/adapters/v1-20261124-195245/checkpoint-1000/dev_check/v0/report.json)。未把旧记录当作本轮新执行。

复算命令：

```bash
PYTHONDONTWRITEBYTECODE=1 python -B -m experiment.p0_03_merge.analysis.v1.analyze
```

复核全部通过；输入模型原始权重未在本地重读，服务器历史训练过程未重放。两轮相同输出是本次选定条件的证据，不代表所有输入、精度、attention实现和Cache路径都相同。
