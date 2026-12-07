# P0-03 学校服务器结果分析

基线 `master / 1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05`。工作区已有 `.gitignore` 和 `command.md` 改动，本次未触碰。只分析下载的 `experiment/p0_03_eos/runs/v0`，不改原始结果、权重、产品代码或远端运行。

主报告：[analysis/v0/report.md](../experiment/p0_03_eos/analysis/v0/report.md)。同目录保存标准库复核脚本、audit.json与两条Dev参考内容抽查记录。实验索引和工具README已更新，不再显示等待本轮执行；旧工具验证和五例冻结原件保留。

## 当前确定事实

- 四阶段均complete。原Train/Dev视图在训练环境ms-swift4.6.0、Transformers5.19.0、Torch2.11+cu128中重编码与真实collator检查，Base Train109,533、Shared109,278个Assistant EOS全部有效监督，Dev各2255/2250也全部有效。104,968/104,754条训练对话的Prompt对齐及错误标签、非Assistant监督泄漏、collator变化均未发现问题。仍非历史encoded缓存/训练实际消费证明；版本同号也不是源码内容身份。
- 模型在评估环境ms-swift4.6.1、Transformers5.20.2、Torch2.14+cu130、RTX A6000 GPU1 BF16执行。各28个前缀，两路径均没有EOS成为argmax；真实Dev/4末端Base选魔龙令牌、Shared选𫟦，EOS分别rank21/20。原训练环境与评估环境推理同权重尚未对照。
- 56点全词表Cache数值只有2点满足atol0.1/rtol0.02，argmax52/56相同；主干/Shared feature Cache长度全部正确。四个argmax差异位置的竞争logit存在并列/相邻值，不能判哪个实现正确，不能调大容差消问题。
- 三题各模型On/Off共12条，无EOS，9条length/3条字符串停。关闭Cache仍未恢复EOS；Shared SQuAD Off113 Token只因换行截停。不能把Cache完全排除，但它不是观察到弱EOS的必要条件。
- Base SQuAD/0的HF无Cache完整256 Token与先前vLLM A/v2逐ID一致，Cache On与HF B/v0一致。相同前缀已与P0-06冻结输入核对，NoCache/Cache argmax576/20317正好匹配原分歧。不能推成vLLM内部无Cache或五题同根因。
- Dev/3末尾公式未闭合、停在反斜线，两个模型优先补`]`。服务器参考与本地总池同条内容一致（2447字符，12个LaTeX display open/11个close），不是新探针截断。只确认该例，不估计全量残缺率或其因果贡献；不能用这条极低EOS概率夸大所有完整答案问题。

## 验证与限制

复核56点/112分布概率-log-prob-logit归一化、所有Cache长度、已保存logit差异界、四份全量标签计数和12条生成/停止事件，及P0-01/P0-06逐ID比较，断言全部通过。完整向量isclose/RMS依据服务器worker，未保存原向量，不能宣称本地重算GPU数值。完整原训练视图未下载，本地也未再编码全量。服务器Git身份为null；固定模型路径不替代权重内容身份。

本轮能降低简单EOS漏标/全局mask错误的优先级，不能宣称历史训练绝对正确或SFT失败。完整P0-03仍缺原基座/CPT+原INS adapter与当前合并模型的一致性、训练实效/发布选模检查；还应控制推理环境和Cache数值路径。无需原样重复本轮，也不据此直接重训。后续在学校侧比较现存权重即可，不要求下载整份权重。
