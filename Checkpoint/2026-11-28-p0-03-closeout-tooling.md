# P0-03：单批次收尾工具

授权：用户要求把此前明确的三项收尾检查一次实现，并避免冗余。基线 `master / 1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05`，保留原 `.gitignore` / `command.md` 改动；不切分支、不提交、不改训练/正式评测代码、原权重或学校环境。

交付：[experiment/p0_03_closeout/README.md](../experiment/p0_03_closeout/README.md)。学校根目录 `GPU=1 bash experiment/p0_03_closeout/run.sh`，默认train解释器；下载自动生成的单一runs/vN.tar.gz，包含pt与失败日志，无需额外逐个收集。

## 固定范围与复用

- 复用原spec、路径预检、template/编码/collator、标签规则、LoRA加载值验证、生成观察器、全词表比较、逐Tensor权重比较和带中断清理的launch。新增core/worker/run三个职责文件和薄shell入口。
- 最多8个BF16状态：Base source+500/1000/1500/1641，Shared source+500/1000。每模型原视图各10Train/10Dev，冻结完整编码，前100行内选取；明确跳过已知不完整Dev/3，Dev/4与旧冻结前缀逐ID核对。早期Train消费身份unknown，不假定看过。
- 全状态独立统计正文与全部Assistant EOS NLL，保存最后Assistant末端分布。仅首Train/Dev4各最多64续写，共至多1024新Token；仅这两个点保存完整logit向量。
- 两诊断点另做真正EOS前缀前向，与完整参考内部的末端logits对照；保存向量及续写共用该独立前缀。避免默认PGCA/全序列与前缀路径理论上应相同而丢失潜在实现/数值差异；不扩展成新的Cache扫描。
- 仅当前1641/1000调用真实Swift Trainer的单设备eval损失路径；同批两条不等长参考分别原labels/屏蔽EOS，直接shifted CE分解比较，不构造模拟Trainer、不执行训练/反向。仅对应两个点额外FP32推理，无额外生成。
- CPU只补两模型FP32 safe_merge与published存储dtype逐Tensor对照，无保存权重。缺中间checkpoint单独blocked，缺样本不阻断独立CPU合并。所有项目固定，不依结果动态追加任务。
- summary区分收集状态和数值/质量验收，归档包含失败/not_run记录。正常异常退出/中断走finally，硬杀可能来不及归档；原vN保留可下载。

## 验证与限制

临时CPU环境 `/tmp/cc-p003-closeout-env`，Python3.14.6/Torch2.15.0+cpu/Transformers5.19.0/ms-swift4.6.0/PEFT0.20.0；Swift/TF/PEFT对齐学校版本，Python/Torch/设备不冒充学校CUDA环境。无本地1.7B完整权重，不声称实卡验收。

初期测试fixture把run路径命名成TestCase.run，导致测试启动失败，已改为adapter_run；修复后4项通过，加入PGCA真实损失与完整失败归档后6项通过。最终检查还覆盖异源adapter拒绝及CPU merge不依赖样本；最终日志见新目录verification/checks.log。所有Python执行使用-B/PYTHONDONTWRITEBYTECODE，无清理既有缓存。

最终7项全部通过，9.672秒；日志 `/tmp/cc-p003-closeout-checks-final-v3.log` 已复制为 [verification/checks.log](../experiment/p0_03_closeout/verification/checks.log)。包括独立前缀向量与生成首Token对应关系、真实PGCA损失与EOS屏蔽，不等长同批padding。两CLI帮助、bash -n、AST/链接/空白及git diff --check通过，新目录无__pycache__。已核对本地两run的损失相关原始参数符合支持分支。

EOS loss核对只证明当前重建的单设备eval计算，没有历史DDP反向或历史数据顺序快照；语义完整性只明确排除已验证Dev/3，不对其他文本盲目承诺。FP32历史合并匹配与否都保留原始比较，不自动定性训练坏或导出坏。收尾结果未知可保留，不自动重训或延长调查。

新增目录被experiment忽略，需手动SFTP同步，不能只git pull。BAAI级联Phase2-A不在本次操作范围。尚未提交。
