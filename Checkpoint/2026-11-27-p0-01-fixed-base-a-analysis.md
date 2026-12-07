# P0-01 修复后 Base-A/v2

本地 `master / 1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05`，分析前Git工作区干净。用户说明已补跑，本地确认下载完整A/v2。主报告及逐条核算位于 [analysis/v2](../experiment/p0_01_generation/analysis/v2/report.md)，A/v0失败、A/v1采样与其他组原件均保留，本次无产品代码/远端操作。

九题均已greedy，实际engine seed和有效SamplingParams.seed都为42；EOS/预算/停止串不变。SQuAD从A/v1采样的4/8/9 Token转为三条均256 Token，仍无EOS。其余六条生成IDs与A/v1完全一致。Base-A/v2与原HF-B/C为4/9一致、5/9不同，首处分歧下标依次为GSM8K/19=44、CMRC/1=29、SQuAD/0=2、/3=97、/6=158。

选择A/v2加其他七组v0后，共72条greedy：60长度截断、12换行截停、返回IDs均无EOS，自动重复标记32条。72条、54对相邻组、9对修复前后参数检查及独立汇总对账完成，未重新加载模型或推理。原根summary仍63条/all_cells_completed=false，为过期汇总，未覆盖。

配置修复已有Base-vLLM实卡证据；P0最终参数记录完整。正式新generation_config.jsonl记录器本轮未运行，不能一并宣称GPU通过。服务器Git/模型文件内容身份未记录，HF旧对照在GPU0、A两次在GPU1，均A6000且依赖版本一致，不能仅凭不同轨迹断言具体数值/Cache原因。

无需原样反复补跑A。下一步为P0-03答案末端EOS概率/排名、Cache On/Off、真实labels及合并检查；五条分歧留给P0-06同前缀logits比较。模型终止/根因和正式全量分数仍未验收，不依据这批样本决定重训。
