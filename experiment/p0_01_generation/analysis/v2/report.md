# Base-A/v2：采样与 seed 修复已生效，终止异常仍然存在

分析日期：2026-11-27。本地基线 `master / 1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05`，该提交为此前三项修复。记录选择：`runs/v0/base/A/v2` 加其余七组原有v0；A/v1保留作修复前对照，不混入当前72条统计。

## 结论

**Base-vLLM的参数整改通过本轮实卡检查：九题全部完成，实际有效temperature均为0，engine seed和request seed均为42。** 三条SQuAD已从采样切换为greedy；预算、EOS集合、停止串、模型路径及实际输入IDs与原对照保持一致。[1][2]

**整改没有恢复模型终止行为。** Base-A/v2九条返回IDs均无EOS，7条长度截断、2条被换行截停。SQuAD三条从修复前4/8/9 Token的短回答，变为全部256 Token长续写，均未产生EOS。旧短回答含无关字符并依赖换行截停，不能把其更短视为更好，也不能将新结果理解为修复引入了模型不终止。[1][2]

**消除采样混杂后，多后端仍未完全一致。** Base-A与原HF-B/C九题Prompt IDs完全相同，生成IDs为4题相同、5题不同；五题首处分歧位置明确列在下文。当前可以关闭“Base-A未执行”“SQuAD仍在采样”“vLLM仍用默认seed1234”的缺口，不能关闭EOS根因和P0-06后端一致性验收，更不能据此决定重训。

## 参数修复的实卡证据

服务器记录：Python3.12.9、Torch2.14.0+cu130、CUDA13.0、Transformers5.20.2、ms-swift4.6.1、lm_eval0.4.13、vLLM0.33.0、tokenizers0.23.3。A/v1和A/v2都使用物理GPU1、NVIDIA RTX A6000，两轮runtime完全一致；HF-B/C原运行使用GPU0。服务器Git revision和模型文件内容身份未记录，本地提交号不是远端版本证明。[2]

| 检查项 | A/v1 修复前 | A/v2 修复后 |
|---|---|---|
| 实际输入IDs | 与HF相同 | 九题仍与A/v1及HF相同 |
| GSM8K/CMRC temperature | 0 | 0 |
| SQuAD temperature | 1 | **0，三题均已greedy** |
| vLLM engine seed | 1234 | **42，九题均确认** |
| 有效SamplingParams.seed | null | **42，九题均确认** |
| EOS | all_stop_token_ids=[151643,151645] | 不变，ignore_eos=false、min_tokens=0 |
| 预算 | GSM8K512、CMRC64、SQuAD256 | 不变 |
| 任务停止串 | 原任务串加im_end/endoftext | 不变 |
| 最终参数捕获 | 九题complete且观察到引擎默认值合入 | 九题同样完整捕获 |

有效参数来自 `SamplingParams.update_from_generation_config` 实际调用完成后的快照，不只是请求或保存的generation_config声明。逐字段比较，A/v1→A/v2的SamplingParams仅改变seed，以及SQuAD的temperature；记录的其他SamplingParams字段一致。请求前的seed也已显式为42。[1]

P0-01本轮沿用已有的详细 `generations.jsonl` 观察器，没有单独生成正式LMEH的新 `generation_config.jsonl`。因此本轮证明Base-vLLM的greedy/seed修复与P0有效参数记录完整，**不自动证明正式LMEH/专项Swift新记录器已完成GPU验收**；后者目前仍是此前本地CPU/API检查证据。

## 与修复前的变化：原greedy六题不变，SQuAD三题改变

A/v2的三条GSM8K和三条CMRC，原始生成IDs全部与A/v1完全一致。种子更改后，这六条轨迹未变化；不能再用seed未对齐解释它们现有的HF分歧。[1]

| SQuAD样本 | A/v1 | A/v2 | HF-B |
|---|---|---|---|
| /0 | 4 Token，`France.เนื้อหา`后换行 | 256 Token，France后介绍Normans并继续/重复文章内容 | 256 Token，France后介绍Normandy |
| /3 | 8 Token，`The answer is Rollo.จริง`后换行 | 256 Token，Rollo后持续解释并重复 | 256 Token，后半段续写不同 |
| /6 | 9 Token，关于France/Normans的回答后换行 | 256 Token，关于France/Europe的长回答，未生成拒答 | 256 Token，后半段续写不同 |

SQuAD切换为greedy并改seed后，历史短尾缀形态变为长续写。两项参数一起改变，未做独立消融，不能给三题输出变化分别分配因果贡献；也不能将此样本变化推广为整套SQuAD的质量或分数变化。本次未重算正式EM/F1或no_answer_probability。

## 现在可以比较的 Base-vLLM / HF greedy 差异

Base-A/v2与Base-B/v0（C与B相同）实际Prompt IDs九题均相同，预算和EOS一致，均为单样本greedy；不是修复前SQuAD的采样/greedy混合对照。HF最终temperature字段为1但do_sample=false，仍是greedy。

| 样本 | A/v2 / B生成长度 | IDs一致 | 首处分歧下标，从0计 | A / B该位置Token ID |
|---|---:|---|---:|---|
| GSM8K/0 | 512 / 512 | 是 | 无 | 无 |
| GSM8K/19 | 512 / 512 | 否 | 44 | 7941 / 1249 |
| GSM8K/40 | 512 / 512 | 是 | 无 | 无 |
| CMRC/0 | 7 / 7 | 是 | 无 | 无 |
| CMRC/1 | 64 / 64 | 否 | 29 | 100853 / 117975 |
| CMRC/4 | 6 / 6 | 是 | 无 | 无 |
| SQuAD/0 | 256 / 256 | 否 | 2 | 576 / 20317 |
| SQuAD/3 | 256 / 256 | 否 | 97 | 807 / 862 |
| SQuAD/6 | 256 / 256 | 否 | 158 | 2337 / 304 |

GSM8K/19仍输出错误答案4并循环“4席执行”，HF也输出4但循环形式不同；CMRC/1仍答非所问并重复“具有战士的气质”。修复采样与seed未解决这些现象。SQuAD/0在很早的位置分歧，/3和/6则有较长共同前缀，不能一概称为“只是后处理不同”。

当前没有同一前缀的两路logits、Top-K概率间隔、Cache Off或统一内核对照。不同物理卡、后端数值路径、模型加载内容等也未全部控制。因此不能仅凭这些分歧断言vLLM错误、Cache错误、BF16近似并列或HF正确。应把这五题留给P0-06，在首处分歧前的相同Token前缀上前向比较。

## 最新八组汇总与完成边界

| 模型/组 | 完成 | 长度截断 | 换行截停 | 返回IDs含EOS | 自动重复标记 |
|---|---:|---:|---:|---:|---:|
| Base-A/v2 | 9/9 | 7/9 | 2/9 | 0/9 | 6/9 |
| Base-B/v0 | 9/9 | 7/9 | 2/9 | 0/9 | 5/9 |
| Base-C/v0 | 9/9 | 7/9 | 2/9 | 0/9 | 5/9 |
| Base-D/v0 | 9/9 | 9/9 | 0/9 | 0/9 | 3/9 |
| Shared-A/v0 | 9/9 | 7/9 | 2/9 | 0/9 | 4/9 |
| Shared-B/v0 | 9/9 | 7/9 | 2/9 | 0/9 | 4/9 |
| Shared-C/v0 | 9/9 | 7/9 | 2/9 | 0/9 | 4/9 |
| Shared-D/v0 | 9/9 | 9/9 | 0/9 | 0/9 | 1/9 |
| 合计 | 72/72 | **60/72** | **12/72** | **0/72** | 32/72 |

当前选择的72条都是greedy；它们仍是九个定向选题跨框架/模型的重复观测，不是72道独立随机题。自动重复标记存在漏检，不以该标记代替人工质量或停止原因判定。vLLM原始IDs指RequestOutput返回值，结合本次length/换行原生停止原因解释，没有把后处理后的文本当作完整采样轨迹。

原根目录summary仍是63条旧汇总，all_cells_completed=false；本报告基于最新实际组文件重算，原件不覆盖。此缺口只影响汇总展示，不影响九条新JSONL的完整性验证。

下一步无需原样重复Base-A。可优先推进P0-03：参考答案末端和异常开始前的EOS概率/排名、Cache On/Off、实际训练labels与LoRA合并一致性；五条跨后端分歧作为P0-06固定样本保留。核心正式对照在后端一致性建立前应使用一致的推理路径。当前仍没有证据支持直接重训或给BAAI正在训练的级联模型下效果结论。

## 核算与证据

本次只分析下载记录，未运行远端或模型前向。标准库脚本对72条案例、Prompt IDs、预算、EOS集合、真实停止状态、重复标记和54对相邻组比较做复核；新增九组A/v1→A/v2对照验证输入及非目标参数保持。全部断言通过。保留旧A/v0、A/v1、其他七组及全部旧报告。[1]

```bash
PYTHONDONTWRITEBYTECODE=1 python -B \
  experiment/p0_01_generation/analysis/v2/recompute.py \
  --output /tmp/cc-p0-01-fixed-a-v2-audit.json
```

1. [核算audit.json](audit.json)、[复算脚本](recompute.py)：`cells/samples/pairs`给出当前72条，`retry_comparisons`给出修复前后参数，`downloaded_summary`记录旧汇总状态。原文件/行号保留在samples中。
2. [Base-A/v2原始记录](../../runs/v0/base/A/v2/generations.jsonl)、[完成状态](../../runs/v0/base/A/v2/status.json)、[运行环境](../../runs/v0/base/A/v2/runtime.json)、[worker日志](../../runs/v0/base/A/v2/worker.log)、[修复前A/v1](../../runs/v0/base/A/v1/generations.jsonl)、[HF-B对照](../../runs/v0/base/B/v0/generations.jsonl)。
3. [修复前分析](../v1/report.md)、[实施记录及本地验证](../../../../Checkpoint/2026-11-27-generation-policy-seed-recording-fix.md)。本地提交版本与服务器实际源码内容的对应关系未额外固定，不用提交名替代此次有效参数实测。
