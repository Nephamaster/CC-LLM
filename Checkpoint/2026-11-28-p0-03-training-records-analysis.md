# P0-03：两个原始INS run记录分析

基线 `master / 1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05`，保留原 `.gitignore` / `command.md` 修改。只分析新增下载的历史训练资料，不操作远端/GPU/训练，不改产品代码、模型和环境。

主交付：[analysis/v2/report.md](../experiment/p0_03_merge/analysis/v2/report.md)，附标准库analyze.py/audit.json。v2是分析版本，不是新的GPU run。原始训练文件和先前分析保留。

## 新确认事实

- Base run v0-20261125-151151正常完成1641/1641、epoch1、exit0。历史run累计监督55,598,759与准备视图精确一致；checkpoint状态最后训练计数在1640步55,594,051，不误作1641实际少训。Dev loss从1.522492降至1.376522，best1641；checkpoint_selection理由finite best metric，adapter pointer匹配。
- Shared实际v1-20261124-195245计划1637，终止摘要global_step1295；终端signal2/KeyboardInterrupt、exit1。实际评估checkpoint1000是epoch0.6109435，历史计数41,849,159/准备68,449,368=61.1389%。最近周期计数1290步53,923,281不能算到checkpoint1000；未保存1295权重/该时刻计数证据。Dev0/500/1000 loss1.377860/1.174793/1.165054，best1000，低层selection/pointer本地无。
- 两run同全局batch64，eval/save500，SDPA/BF16、r16/alpha32/dropout.05、lr1e-4、warmup.05、1epoch。SFT实际完成度不同，不能当相同预算架构归因。
- 训练终端有6条轻量Dev失败：Base500/1000/1500/1641，Shared500/1000。详细文件目前只最终被评估两个点，各1条Dev index0，512预算/512输出、无EOS、重复；参考1481/2190Token都超预算，不能单凭这条的截断/EOS缺失判训练坏，更不能写10样本全失败。Cache/adapter完整检查null。
- Base明确按有限最低eval_loss选1641，并非生成验收通过。当前on_save只记录、低层publish只选有限loss；二者不是完整finish门禁。两路线本地没有instruction_selection/merged_check通过证据；不以当前源码实现证明历史执行过finish。
- 较早Shared instruction-5tpqczsz.log是另一个v0-20261124-193418（batch/GPU4、819步计划）的OOM，不能混入实际v1（batch/GPU2、1637计划）的中断归因。

## 结论与剩余

训练进度与数值选模事实已补齐；此前Base记录缺失/Shared只140步状态已被本批证据替代。记录证明生成健康检查失败提示并未构成这次诊断权重使用前的完整通过验收，但不证明EOS异常的具体训练机制。Shared未满epoch也不能解释Base完整训练后的共同症状；不直接补训或重训。

最小补证是两个checkpoint500/dev_check/v0的report和samples（当时日志生成、本地尚缺；服务器可能已清理）。再决定早期500adapter与当前adapter、Train/Dev完整答案末端的EOS/正文损失分离诊断。本轮没有实现该下一阶段工具。BAAI级联训练保持独立，不以本轮旧INS结论验收。

## 验证

`PYTHONDONTWRITEBYTECODE=1 python -B experiment/p0_03_merge/analysis/v2/analyze.py` 全部断言通过；复算参数/步数/loss最佳点/状态与logging/预算与有效监督对应、6条历史失败提示、2条原始生成IDs无EOS及预算限制、独立旧OOM。日志物理行号用bytes解码后按LF分行，避免Python universal newline把回车进度条扩成伪行号。

只新增分析与Checkpoint、更新最新索引及旧报告后续提示；原始文件和audit历史不改写。尚未提交。
