# EOS行/梯度专项：关键结构性根因确认

本地master/1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05，保留.gitignore/TODO.md/command.md既有改动。分析新下载p0_03_token_rows/runs/v0.tar.gz；确认46项全为v0内常规文件/目录，无上级路径后解到新目录，原包保留。不操作远端/GPU/优化器或产品修复。

主交付：[analysis/v0/report.md](../experiment/p0_03_token_rows/analysis/v0/report.md)，附NumPy审计脚本与audit.json。六阶段齐全，8次反向，0优化器更新/模型导出。

## 已证事实及数学含义

- Base im_start151644/im_end151645、Shared153994/153995，2048维输出行各自逐元素相同，无bias。原source和INS已查行不变；运行时输入/输出实际共享矩阵，原SFT这部分requires_grad=false/gradNone。仅改h的LoRA不能打破两行等式；当前plain greedy在同分时先取更小ID，im_end受到确定的选择约束。查过已有生成配置，无相关抑制/偏置/惩罚改写。
- Base95个FP32同logit候选中94个才是同权重；151843差2^-22，说明以前不从投影直接断权重相同是正确边界。Shared23个都相同。候选内数量非全词表扫描；至少K行相同给出pEOS≤1/K、EOS NLL≥lnK，Base1.0638%/4.5433，Shared4.3478%/3.1355（理论界，不是实测概率或原因贡献）。
- 原Base目录已含该状态。Shared当前mapping23项与原Base语义对应，CPT行相对原Base微变max3.50e-5/L2 3.93e-5，但23行互相依旧完全相等。不能写Shared逐位复制原Base或追认历史具体构建步骤，也未校验原Base与官方原件内容身份。
- 原LoRA EOS-only有非零主干梯度，未发生整个梯度链断开；但EOS行不能独立优化。新增共享EOS行仅+2048参数，起始4组完整向量与原版/旧closeout全部逐位相同。fullSFT新行grad L2 Base.322306/Shared.296249，EOS-only150.735459/141.867532，全有限。保持绑定、base冻结、trainable mask及全部可训练参数/核心base行数值未变。
- 新行总梯度有输入+输出两路径，额外head hook输出链式贡献非零，不冒称combined梯度纯输出。501 vs1 mean分母不可直接比贡献。Shared196/268非零只代表本单条样本，不能验收PGCA所有支路。

## 决定与边界

从“可疑”升级为已确认的SFT训练设计障碍：监督im_end，却冻结了与更小ID同权重的输出行。直接解释im_end难以被贪心独立选出，不等于endoftext也不可能停止，不解释所有异常词/中文能力变化。输入等向量也不意味着周边角色文字和位置完全无信息。

已有依据下一步进行Base小规模A/B（原LoRA vs+EOS行可训练），检查独立Dev正常结束/正文不早停、实际行分离及保存-重载-合并一致。未授权执行优化器训练，本轮不擅自启动；无需继续补本专项资料。BAAI训练未操作，后续INS若沿用相同约束需在该阶段前修正，非宣称当前Phase2训练失败。

## 本地复核与交付

`PYTHONDONTWRITEBYTECODE=1 python -B -m experiment.p0_03_token_rows.analysis.v0.analyze` 全部断言通过。CPU独立读取8向量、4原/新对照、旧closeout baseline位模式一致；核对6阶段、8 backward有限性/归一化目标数、原键392/542、可训练元素差2048、94/23行报告与0更新。原权重行/原始大梯度在学校测量，本地未重读或复算全部实际梯度。

核对PyTorch 2.11官方argmax文档的first-max规则，报告附来源。TODO和实验索引更新专项结论，closeout历史报告只加后续证据提示，不重写原结论形成过程。新增分析在ignored实验目录，未提交。
