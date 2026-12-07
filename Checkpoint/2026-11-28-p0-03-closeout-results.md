# P0-03约定收尾批次完成

基线 `master / 1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05`，保留 `.gitignore` / `command.md` 既有改动。只分析用户下载的closeout/runs/v0.tar.gz。验证所有tar成员为v0下常规目录/文件且无上级路径后解到不存在的v0目录，原包保留；不执行GPU、训练、环境或模型修改。

主交付：[closeout analysis/v0/report.md](../experiment/p0_03_closeout/analysis/v0/report.md)，含NumPy独立审计脚本及audit.json。12阶段complete，164评分记录、20完整向量、16生成齐。

## 决定与已证实事实

- 本轮核查/收尾完成，**现有INS生成验收不通过**；精确机制未知保留，不自动继续要文件/跑实验/训练。
- 两份published与源模型FP32加载+原adapter safe_merge后转published dtype逐Tensor值完全一致：Base310/Shared448 Tensor，0差，缺/多键0；此前BF16参考差异已有精度路径解释。values_and_dtypes_equal=false仅参考/保存dtype不同。历史命令/环境来源仍非独立证明。
- 真实Swift单设备eval损失原labels/屏蔽EOS均与直接CE匹配；同batch1047正文+2EOS，Base .650156→.636484、Shared .663452→.650225。EOS确有计入，不证明历史DDP反向每次正确。
- 六个adapter保存点×20参考末端=120次两个结束Token均非argmax，非120道独立题。12条adapter末端续写全64Token且无EOS；4条source对照均首Token原生endoftext停止。Base500 Dev4已生成魔龙令牌，Shared500 Train1已生成𫟦，症状不晚于500步；Train早期实际消费身份unknown。
- EOS NLL从source约25降到SFT8–10，不能说完全未学EOS，但不足以形成可靠终止。FP32四个同前缀点概率接近/argmax相同，未救回EOS；全词表isclose仍不通过，不写精度完全相同。precision只有2样本，不能和20样本body均值直接横比。
- FP32已保存两个上下文：Base同一95个、Shared同一23个Token与im_end logit完全相同，都含im_start；训练报告Embedding/lm_head未训练、配置绑定。优先机制假设是特殊Token输出区分受限，但未读实际行，不从两次内积断言权重行相同或全局不可能学习。
- BF16大量并列（当前Base2233、Shared约1767），strict rank和topk并列顺序易误读。Base500 Dev4 topk[0]文字不是首索引argmax，但raw argmax115984与生成魔龙令牌一致。分析用向量argmax与原始IDs，非topk[0]文字。

## 收尾边界

不原样重训、不直接补训Shared；如后续单独授权SFT修复，先审视特殊Token输出可训练范围和独立EOS/生成门禁。P0-06 Cache与五个后端分歧、CLUE/官方模型另案，不继续塞入本批。BAAI级联训练未操作，也不据旧INS断定其失败。

## 验证及变更

`PYTHONDONTWRITEBYTECODE=1 python -B -m experiment.p0_03_closeout.analysis.v0.analyze` 通过：20向量3,055,384元素独立解码、4组精度对照复算、164记录加权/标签计数、120 adapter端点、16生成772实际新Token、EOS屏蔽关系、FP32并列集合、逐Tensor报告对应。

初审把CUDA CE与CPU log-softmax差异按临时2e-5绝对界限校验，8条超界；核查最大差2.8611e-5，相对约3e-6。改用worker已约定标量loss容差atol/rtol均1e-5并记录最大误差，不修改原worker/logit判定。完整序列logits及原始3.6B模型权重本地未重新计算。

新增分析与本Checkpoint、更新TODO P0-03验收状态和相关实验索引。原始run/压缩包、旧报告均保留，未提交。Todo表述核查完成/模型不通过/机制未知，不把未知抹成成功。
