# P0-03：500步Dev补证确认重复问题，仍不能确定EOS异常起点

分析日期：2026-11-28。本地基线 `master / 1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05`。本轮分析新下载的两个checkpoint-500轻量Dev报告/样本，并与已评估Base1641、Shared1000的旧Dev样本对照；没有运行新GPU实验。

**Shared在500步已有明显重复生成；Base500步的自动重复标志为false，其检查失败由未停止/达到预算引起。** 两模型早晚4条输出都没有魔龙令牌或𫟦，不能用这批文件确定这些异常标记的出现时间。四条记录实际上来自同一道长Dev题，参考长度都超过512预算，也不能仅凭截断断言500步已经没学会EOS。

**这次要求的500步记录已齐，无需继续为同一问题补下载整批训练资料。** 下一步应在完整参考末端比较早期adapter和当前adapter的EOS分布，并区分Train/Dev；现有旧轻量报告不能替代这个检查。

## 1. 500步具体为什么失败

四份报告均completed/integrity_passed=true，quality_passed/passed=false，full_audit=false。EOS监督和训练Prompt对齐检查通过，Cache/adapter效果完整检查为null。虽然settings.samples=10，每个保存点实际只生成save_samples=1条。[1][2]

| 模型 / 保存点 | 参考长度 / 预算 | EOS | 自动重复标志 | 重复4gram出现数 / 总数 | 占比 |
|---|---:|---|---|---:|---:|
| Base500 | 1481 / 512 | 无 | false | 210 / 509 | 41.26% |
| Base1641 | 1481 / 512 | 无 | true | 307 / 509 | 60.31% |
| Shared500 | 2190 / 512 | 无 | true | 289 / 509 | 56.78% |
| Shared1000 | 2190 / 512 | 无 | true | 407 / 509 | 79.96% |

每条实际生成都是512 Token；4gram总数为512−3=509，“重复出现数”是总出现数减不同4gram个数，即同一4gram首次出现不计重复。占比均从原始Token IDs独立复算。它不是错误Token比例，也不能把不同Tokenizer的两个模型占比直接当成架构优劣分数。[3]

Base500的stopped_rate/im_end_rate为0、hit_limit_rate为1，所以即使repetition=false也不符合现有门槛。其输出反复使用相似的条目句式，标志false不等于内容质量合格；按当前指标未超过0.5的4gram重复阈值。Shared500从数个条目开始反复写相同准备步骤，参考中的后续内容没有得到展开，循环是实际可见现象，不能完全归因于答案过长。[1][3]

同一道题、相同消息/参考内容，在两模型内部后续保存点的重复指标均高于500步，而各自总体Dev loss继续下降。这说明该例的生成重复指标与总loss改善可以同时存在；**不能凭一例宣布全量生成随训练退化、过拟合，或确定最优训练步数。**

## 2. 这批旧样本不能回答什么

- 四条均为Dev index0，消息和参考内容逐项相同，独立题目只有1道；不是4道题，也不是完整10条验收。
- 原始IDs均无im_end/endoftext，但参考1481/2190 Token均明显超过512预算。没有完整参考末端分布，不能把“预算内没生成结束符”直接解释成“EOS训练失效”。
- 四条原始输出的魔龙令牌/𫟦计数均0，也没有500步的完整下一Token logits。无法判定两个异常标记是在500步前还是之后出现；在这条长答案中未看到标记，也不推翻此前其他前缀的已测异常。
- 未有相同题目step0的自由生成对照，不能单独据此断定Shared所有重复都由这500步SFT首次引入。
- Cache On是这批旧样本的共同设置，不是此前Cache Off固定前缀探针；不能混作同一测量。

此前完整Dev/4末端与异常边界的探针，已在两个环境、未合并adapter/已发布形态中复现弱EOS和异常标记。那部分证据继续有效，本轮补证不改变它，只补充早期旧Dev检查失败的具体含义。[4]

## 3. 下一步应测完整参考末端，避免重复长答案截断实验

已有下载证据足够进入下一项受控诊断。建议只加载原source、500步adapter、当前已评估adapter（Base1641/Shared1000），不再运行全部合并形态或更换环境：

1. 沿用已冻结的完整Dev/4答案末端，直接比较EOS概率、排名、异常标记概率；不要重新生成不同前缀后横比。
2. 从实际原训练视图选少量完整Train参考，和Dev分组检查末端EOS以及正文损失；确认Train样本已处于对应checkpoint消费范围，若顺序无法还原则明确这一限制。
3. 使用受控的末端有界续写检查EOS是否真正被选中。完整教师强制参考末端消除“尚未回答完、预算已耗尽”的混杂。

若500步和当前adapter均在完整末端异常，优先检查早期训练实效或共同前向路径；若500步正常而当前异常，再定位训练进度变化；若Train末端正常而Dev异常，再检查泛化和数据分布。这里是预先规定的解释方向，不是现有结果已经证明的机制。

本轮仅完成分析和记录，未新增该阶段GPU工具、未修改训练/评估逻辑，也不支持据此直接重训或补训Shared。BAAI侧级联训练属于另一条路线。

## 证据与本地验证

- [1] [Base500报告](../../../../outputs/train/Qwen3-1.7B-Base-INS/adapters/v0-20261125-151151/checkpoint-500/dev_check/v0/report.json)、[对应原始样本](../../../../outputs/train/Qwen3-1.7B-Base-INS/adapters/v0-20261125-151151/checkpoint-500/dev_check/v0/samples.jsonl)。
- [2] [Shared500报告](../../../../outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT-INS/adapters/v1-20261124-195245/checkpoint-500/dev_check/v0/report.json)、[对应原始样本](../../../../outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT-INS/adapters/v1-20261124-195245/checkpoint-500/dev_check/v0/samples.jsonl)。后续保存点原件和完整训练进度见[v2分析](../v2/report.md)。
- [3] [audit.json](audit.json)、[复核脚本](analyze.py)。标准库CPU核对4份报告/样本、消息与参考身份、词表结束ID和原始输出、509个4gram的独立计数、门槛失败项及总体loss方向；断言全部通过。未重跑历史模型。
- [4] [训练/评估环境完整向量对照](../v1/report.md)、[EOS/Cache/标签分析](../../../p0_03_eos/analysis/v0/report.md)。

复核命令：`PYTHONDONTWRITEBYTECODE=1 python -B experiment/p0_03_merge/analysis/v3/analyze.py`。P0-03的具体EOS根因仍未闭环，本次500步文件补传事项已完成。
