# P0-03：原始训练记录确认进度差异与生成验收缺口

分析日期：2026-11-28。基线 `master / 1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05`。本轮只分析新下载的两个原始INS run、Dev样本及训练日志；报告版本v2不表示又运行了一轮GPU实验。原数据、权重和此前v0/v1结果保留。

> 后续：[两个500步Dev补证分析](../v3/report.md)已完成。Base500自动重复标志false，Shared500已有可见循环；四条旧输出均不含两种异常标记。下文请求的两份500报告/样本已齐，不需再次下载；其他早期报告缺口保留为历史状态，不阻止下一阶段。

**Base确实完成了1个epoch；Shared run在1295步收到SIGINT中断，而本轮实际评估的是1000步、约0.611 epoch的已保存权重。两者不是相同SFT训练完成度的受控对照。** 不应把Shared这份权重描述为完成1 epoch后的最终INS，也不能把它当作1295步的权重。

**两条路线从500步起已有轻量Dev检查失败记录。Base最终选择1641步的依据明确是最低有限eval_loss，不是生成质量通过。** Shared的1000步是已记录保存点评估中的最低loss，但该run没有正常完成后的选模指针/报告。本地没有两者通过正式完整生成门禁的记录；当前benchmark-checkpoint可以继续用于诊断，不能据此宣布完成正式INS生成验收。

这些事实解释了“为何已有生成检查失败的权重仍进入评估”及实际训练完成度，但**尚未解释为何EOS弱、为何出现魔龙令牌/𫟦**。Shared中断不是两模型共同异常的充分解释，Base完整训练后同样异常；500步的失败日志也不能单独证明同一种异常从训练早期便已出现。

## 1. 实际训练和评估checkpoint

| 项目 | Base-INS | Shared-INS |
|---|---:|---:|
| 原run | `v0-20261125-151151` | `v1-20261124-195245` |
| 配置epochs | 1 | 1 |
| 计划总步数 | 1641 | 1637 |
| run最后记录global_step | 1641 | 1295 |
| 实际评估的adapter步数 | 1641 | 1000 |
| 该checkpoint的epoch | 1.000 | 0.61094 |
| 原run状态 | 正常退出，exit_code=0 | SIGINT / KeyboardInterrupt，exit_code=1 |
| 本地checkpoint选择记录 | `checkpoint_selection.json`及指针均在 | 未找到该run的选择报告/指针 |

两者实际args均为SDPA、BF16、LoRA r16/alpha32/dropout0.05、学习率1e-4、linear调度/warmup0.05、每卡batch2、两卡、累积16，全局batch64；eval/save每500步。模板为`cc_llm_instruction`，assistant-only/default loss，packing关闭，modules_to_save空，PGCA辅助头不参与SFT有效可训练集合。不是按当前脚本默认值猜测实际参数。[1][2]

Base有效训练104,968行，准备的一epoch监督Token为55,598,759；run完成日志计数正好55,598,759。checkpoint状态最后一条训练计数停在1640步55,594,051，最后1步的差额由run结束日志补齐，不能误读成少训练4708 Token。[1][3]

Shared有效训练104,754行，准备的一epoch监督Token为68,449,368。实际评估的checkpoint-1000状态及日志在1000步记录41,849,159，即准备预算的61.1389%；epoch0.61094与Token预算占比不应混用。run在1290步最后一个周期日志已累计53,923,281，终止汇总global_step为1295；没有1295步的监督Token计数或对应保存权重，不能把这些更新算到checkpoint-1000上。[1][3]

训练计数、样本量、验证Token计数能与原视图报告对应，这加强“确有训练和有效监督计数”的证据；仍不是每个历史梯度所用labels值的快照。

## 2. 数值选优依据现在可以还原

下面均为各自固定Dev上的teacher-forced eval_loss，不能把两模型不同Tokenizer、不同保留视图的数值直接横比成能力差距。[1]

| 步数 | Base epoch | Base eval_loss | Shared epoch | Shared eval_loss |
|---|---:|---:|---:|---:|
| 0，训练前评估 | 0 | 1.522492 | 0 | 1.377860 |
| 500 | 0.30485 | 1.385630 | 0.30547 | 1.174793 |
| 1000 | 0.60971 | 1.379623 | 0.61094 | 1.165054 |
| 1500 | 0.91456 | 1.376747 | — | — |
| 1641 | 1.00000 | 1.376522 | — | — |

Base `trainer_state` 的best_global_step=1641，`checkpoint_selection.json` 写明`selection=best, reason=finite best metric, metric=eval_loss`，5次评估均有效，`next_stage_model.txt`也指向1641。不是选错了最低loss的checkpoint，而是该选择条件不证明生成质量。[1]

Shared checkpoint-1000的`best_global_step=1000, best_metric=1.16505396`与step0/500/1000三次评估一致；终止摘要的last/best checkpoint也都指向1000。最后保存点和中断时刻不同，并不矛盾。本地没有1500或完整epoch终点评估记录，不能把1000称为完整计划内的最终最优点。[1][2]

所有Base Dev评估的有效监督Token均1,151,795，Shared均1,424,863，与各自dev.report一致。损失有限且下降是已证实事实，不能等同于EOS已学会或自由生成可用：平均损失覆盖全部受监督Token，没有单独报告EOS损失和生成停止率。

## 3. 保存时Dev失败不是新出现的现象

训练终端日志给出以下保存回调结果，均为`passed=False, full=False`：[2]

| 模型 | 保存点 | 已下载的详细报告 |
|---|---|---|
| Base | 500、1000、1500、1641 | 1641有report及samples；其余3个本地缺失 |
| Shared实际v1 run | 500、1000 | 1000有report及samples；500本地缺失 |

这6条日志能确认检查失败，不能恢复缺失报告的具体失败项，也不能推断500步就已经出现相同异常Token。当前有详细证据的两个样本均是Dev index0、相同参考内容：[4]

| 项目 | Base checkpoint1641 | Shared checkpoint1000 |
|---|---:|---:|
| 实际样本数 | 1 | 1 |
| 请求预算 / 实际生成 | 512 / 512 Token | 512 / 512 Token |
| 参考答案长度 | 1481 Token | 2190 Token |
| EOS出现 | 无 | 无 |
| 重复检测 | true，重复4gram比例0.6031 | true，重复4gram比例0.7996 |
| EOS监督 / Prompt对齐 | true / true | true / true |
| full_audit | false | false |
| Cache / adapter效果完整检查 | 未执行，null | 未执行，null |

**两个参考都超过512预算，不能仅凭这两条“无EOS/截断”判定训练失败。** Shared明显循环同一片段，Base也反复重复说明；这些支持该次生成检查不合格，但样本量和预算不足以估计总体停止率。settings中的`samples=10`是完整检查配置，实际保存回调只用了`save_samples=1`，不能写成10条全失败。

当前EOS机制判断仍主要依赖此前Dev/4完整参考末端探针、短答案异常边界及多后端生成证据：未合并adapter和published在两环境中都不选EOS。那些结果不受这条旧长参考的512预算不足影响。[5]

## 4. 两层“选模/发布”不能混为一谈

训练回调中的轻量检查用于保存时记录健康状态；当前源码`on_save → saved_checkpoint_check`保存报告，并不据此取消checkpoint或中止训练。训练结束的低层`publish_checkpoint`选择有限且目标计数有效的best metric，写adapter指针；它本身不读取生成检查是否passed。Base历史日志呈现了完全一致的流程：四次轻量检查失败后仍按`finite best metric`选出1641。[1][2][6]

这与General-SFT的完整finish阶段不同。当前`finish.py`会按loss排序候选、执行完整生成/adapter/cache验收、合并后复验，再写完整模型指针。本地此次未找到两路线的`instruction_selection.json`、候选完整验收或merged_check通过报告；不能把`checkpoint_selection.json`当作`instruction_selection.json`，也不能以当前源码存在finish就认定历史运行已执行它。Shared run更是中断退出；此前的手动诊断合并记录仍是本轮benchmark导出的上下文。[6][7]

这里确认的是**本轮评测权重没有已提供的完整生成验收通过证据**，不是据此宣布最新代码有新缺陷或未经授权修复发布流程。

## 5. 独立的旧OOM尝试

Shared另有`instruction-5tpqczsz.log`，对应较早的`v0-20261124-193418`，每卡batch4、两卡累积16，计划819步，初次验证后训练前向触发CUDA OOM（申请8.68 GiB）。它不是实际使用checkpoint1000的v1 run。实际v1的每卡batch为2、计划1637步，终止证据是signal2/KeyboardInterrupt，不能把旧OOM归因到它的1295步中断，也不能从SIGINT推断是谁发起。[2]

## 6. 本轮闭合的事项与下一步

已补齐原训练进度、有效监督计数、已记录Dev loss序列和Base低层选模依据，不能再沿用此前“Base记录缺失、Shared只有140步日志”的状态。当前可见问题包括：

- 两个被评估INS的SFT完成度不相同；当前对照不构成严格相同预算的PGCA效果归因。
- 生成质量失败在训练保存时已有提示，却不能从最低eval_loss推导完整生成验收通过。
- 原始训练/评估环境差异和合并不是异常发生的必要条件；尚未确定EOS弱的训练机制或共同推理原因。

**先补两份已知曾生成的500步轻量报告和样本即可，不需要再下载整个run或重跑GPU：**

```text
outputs/train/Qwen3-1.7B-Base-INS/adapters/v0-20261125-151151/
  checkpoint-500/dev_check/v0/{report.json,samples.jsonl}
outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT-INS/adapters/v1-20261124-195245/
  checkpoint-500/dev_check/v0/{report.json,samples.jsonl}
```

这些路径在当时终端日志中出现，本地缺失不等于服务器现在仍保留；若已清理，记录缺失即可，不需重造历史报告。有了样本先看500步失败是否只是长参考预算、是否已有循环或异常标记。

下一项有判别力的GPU诊断应是**只比较原source、早期500步adapter和当前被评估adapter**，使用同一组完整Train/Dev参考末端，分开记录EOS概率/损失与正文损失，区分早期即未学会、后期退化和Train/Dev泛化差异。现有结果尚未执行这个阶段对照，本轮没有新增GPU工具或启动训练。也不应因为Shared未满1 epoch就立即补训：Base满epoch仍异常，先定位再决定训练动作。

## 证据与复核

- [1] 原run：[Base](../../../../outputs/train/Qwen3-1.7B-Base-INS/adapters/v0-20261125-151151/)、[Shared](../../../../outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT-INS/adapters/v1-20261124-195245/)，含args、logging、trainer_state、sft_report及Base selection/pointer。
- [2] [Base完整终端日志](../../../../outputs/train/Qwen3-1.7B-Base-INS/adapters/instruction-od0n9552.log)、[Shared实际v1日志](../../../../outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT-INS/adapters/instruction-dhupc0tn.log)、[Shared较早OOM尝试](../../../../outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT-INS/adapters/instruction-5tpqczsz.log)。audit保留原始LF物理行号，避免回车进度条改变行号。
- [3] [Base视图计数](../../../../outputs/train/Qwen3-1.7B-Base-INS/inputs/v0/train.report.json)、[Shared视图计数](../../../../outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT-INS/inputs/v1/train.report.json)。这是准备预算，实际已消费计数来自对应历史logging。
- [4] [Base旧Dev报告](../../../../outputs/train/Qwen3-1.7B-Base-INS/adapters/v0-20261125-151151/checkpoint-1641/dev_check/v0/report.json)、[Shared旧Dev报告](../../../../outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT-INS/adapters/v1-20261124-195245/checkpoint-1000/dev_check/v0/report.json)，同目录samples.jsonl逐ID核对无两个EOS。
- [5] [两环境完整向量复验](../v1/report.md)、[此前EOS/标签检查](../../../p0_03_eos/analysis/v0/report.md)。这些是此前执行，本次只结合结论。
- [6] 当前源码：[保存回调](../../../../scripts/train/downstream/plugin.py)、[轻量Dev](../../../../scripts/train/downstream/dev_check.py)、[低层选模](../../../../scripts/train/runtime.py)、[完整finish](../../../../scripts/train/instruction/finish.py)。源码解释组件职责，不替代历史执行记录。
- [7] [此前发布链路审计](../../../../Checkpoint/2026-11-26-ins-eos-code-audit.md)，保留诊断导出的历史上下文。
- [本次audit](audit.json)及[复核脚本](analyze.py)：仅标准库、CPU。核对checkpoint/终止步数差异、loss最优点、训练参数、日志/状态/Dev监督数对应关系、6条历史失败提示、2条旧样本的预算/原始ID/EOS，以及旧OOM尝试分离，断言全部通过。

复核命令：`PYTHONDONTWRITEBYTECODE=1 python -B experiment/p0_03_merge/analysis/v2/analyze.py`。没有重跑训练、读取完整权重或新增产品修复；P0-03具体EOS根因仍未闭环。
