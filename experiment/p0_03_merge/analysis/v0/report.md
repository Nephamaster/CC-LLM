# P0-03：未合并 adapter 已复现异常，发布差异不是唯一解释

分析日期：2026-11-27。本地分析基线 `master / 1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05`；服务器未记录 Git 身份。分析固定下载目录 [runs/v0](../../runs/v0)，不改原始结果、模型、训练参数或运行环境。

> 2026-11-28后续：[训练环境复验与完整logits独立复算](../v1/report.md)已完成。此前缺失的8份pt现已补齐；两环境16对完整向量位模式一致、8对续写IDs一致。下文保留本轮最初分析时的证据状态，补传/环境重跑事项已完成，不需再次执行。

**原模型加载本轮 INS adapter、尚未合并时，就在两个固定前缀上选择异常标记，并在续写中不输出 EOS。当前合并／发布差异不能单独解释这些症状。** Base 两条 adapter/published 续写均逐 Token 一致；Shared 一条一致，另一条从第10个新 Token 开始分叉，两边仍然无 EOS、达到64 Token上限。

**合并一致性不能标记通过。** 原 adapter 加载核对通过，但当前 BF16 新鲜合并与已发布权重存在真实差异；非 source 形态的全词表 logits 比较均未通过原容差。差异集中于 LoRA 修改层，Embedding/绑定 LM head 与新鲜参考一致，未发现缺权重或额外权重。历史合并的计算 dtype、内核和环境未完整复现，不能把差异直接定性为错误导出，也不能宣称差异没有影响。

## 1. 本次证据范围

两模型各2个固定前缀、4种权重形态，共8阶段全部 complete：

- `source`：原 Base / Shared-CPT；
- `adapter`：同一原模型加载指定原 INS adapter，未合并；
- `remerged`：本次 PEFT CPU safe_merge 的内存参考；
- `published`：实际参与此前评估的完整 INS。

每模型使用真实 Dev/4 的完整参考末端及 GSM8K/0 异常片段前的位置。Base 长度806/1038，Shared806/1034；各模型四形态前缀 IDs 完全相同。Base/Shared的Tokenizer不同，不能混用Token ID。这里是定向异常样本诊断，不能用4个前缀估计总体异常率，也不是完整 Benchmark 重测。

运行环境：Python3.12.9、Torch2.14.0+cu130、Transformers5.20.2、ms-swift4.6.1、PEFT0.20.0，RTX A6000，`CUDA_VISIBLE_DEVICES=1`。八阶段元数据相同；BF16、SDPA、seed42、Cache Off。重合并时原模型BF16、adapter加载FP32；RoPE非持久缓冲保持FP32，未出现此前工具开发时整体cast造成的缓冲降精度问题。Shared全程 PGCA On、shared 模式。[1]

本地下载包含全部 JSON/JSONL/日志，却缺8份 `logits.pt`。`.vscode/sftp.json` 的 ignore 包含 `*.pt`，可以解释自动同步为何漏掉这些文件；不能据此确认服务器现存文件状态。故本文全词表 logit max/RMS/TV/isclose 引用服务器 summary；本地只复核选定Token算术、输入/生成IDs、配置、汇总对应关系及权重差异报告，未独立重算完整向量或读取真实模型权重。[2]

## 2. 未合并时已经出现弱 EOS 和异常标记

下表 EOS 指训练监督的 `<|im_end|>`；概率乘100显示为百分比，排名是严格大于该 logit 的Token数加1。

| 模型 / 固定前缀 | 未合并 adapter 的 EOS 概率 / 排名 | 已发布 INS 的 EOS 概率 / 排名 | 两者首选Token |
|---|---:|---:|---|
| Base Dev/4 | 0.04108% / 21 | 0.04109% / 21 | 魔龙令牌，ID115984 |
| Base GSM8K/0 | 0.04070% / 30 | 0.04072% / 29 | 魔龙令牌，ID115984 |
| Shared Dev/4 | 0.05110% / 22 | 0.05121% / 20 | 𫟦，ID107046 |
| Shared GSM8K/0 | 0.05082% / 22 | 0.05076% / 24 | 𫟦，ID107046 |

本次新鲜合并也在四个前缀选择相同异常标记；其EOS排名分别18、19、22、22。所有这些EOS都未成为argmax。[1][2]

Dev/4完整参考末端，未加载INS adapter的原模型首选其原生结束符 `<|endoftext|>`：Base概率62.38%，Shared69.04%。加载adapter后首选变为上述异常Token，两模型 source/adapter 分布 TV 分别0.99931/0.99905，远大于adapter/published差异。它支持“在当前评估路径中，INS adapter 引入了此处的分布变化”，不能扩展为“SFT全面降低能力”：原模型此处也接收了INS风格固定前缀，并未进行各自原生协议的全任务评测。GSM8K异常边界的原模型同样不是EOS首选，不能写成原模型四个点都健康。[1][2]

两个异常标记在各模型中不是EOS；Shared的“魔龙令牌”是多Token，相关记录只跟踪首Token。此前已核查Shared的𫟦来自旧ID123531，与Base魔龙令牌115984不同；本轮没有重新执行完整词表映射审计。[3]

## 3. 续写证据：3/4对逐ID一致，8/8条均未生成EOS

这里只从完整固定前缀继续64新Token，adapter/published两形态才做生成；source/remerged没有自由生成记录。全部8条有效配置为greedy、single beam/return、Cache Off，包含正确的两个EOS ID，输入IDs与冻结前缀逐项相符。生成中两个结束ID均未出现，均由MaxLengthCriteria停止，不属于“生成了EOS却没有停”。[1][2]

| 模型 / 前缀 | adapter与published生成IDs | 观察到的行为 |
|---|---|---|
| Base Dev/4 | 64/64完全相同 | 魔龙令牌与参考答案末句重复 |
| Base GSM8K/0 | 64/64完全相同 | 魔龙令牌及 `#### 18` 循环 |
| Shared Dev/4 | 64/64完全相同 | 𫟦后继续数字、感谢和多语言片段 |
| Shared GSM8K/0 | 前9个相同，第10个不同 | adapter重复𫟦/多语言片段，published转入 `iVar` 循环 |

Shared GSM8K首处分歧0-based索引9，adapter ID107046，published ID62001；未保存该分歧位置两路logits，不能给出“近似并列”或某种内核导致分叉的确定解释。这不是P0-06先前保留的HF/vLLM五例，不能替换其原始证据。[2]

## 4. adapter加载正确，重合并与published并非完全相等

Base原adapter392个键全部加载且与磁盘值按保存dtype一致，196个LoRA B均非零。Shared542个键全部加载且值一致，271个B中268个非零。加载源模型及新鲜合并内存重载均无missing/mismatched/unexpected/error记录；这些证据降低“adapter漏加载/未生效”的优先级，不单独证明训练有效或历史训练正确。[1]

| 项目 | Base | Shared |
|---|---:|---:|
| 比较的序列化Tensor | 310 | 448 |
| 不同Tensor | 196 | 268 |
| 不同元素 / 比较元素 | 24,296,360 / 1,720,574,976 | 32,603,006 / 1,884,813,402 |
| 不同元素占比 | 1.4121% | 1.7298% |
| 最大权重绝对差 | 0.001953125 | 0.001953125 |
| 从逐Tensor RMS加权复算的全体RMS | 9.9430e-6 | 1.0519e-5 |
| 缺失 / 额外 / dtype差异 | 0 / 0 / 0 | 0 / 0 / 0 |

不同元素占比的分母包含全部已比较的序列化元素，省略的tied LM-head别名不重复计算；RMS按每个Tensor元素数加权平方后求根，没有把各层RMS直接平均。[2][4]

Base差异键恰好为28层×7个LoRA目标矩阵。Shared差异键与此前下载 `sft_report.json` 的268个训练LoRA B对应矩阵集合完全相同；这仅核对目标集合，不替代原adapter权重验证。其余114/180个已比较Tensor一致，包括Embedding；LM head是其绑定别名，省略有依据。由于本轮adapter未保存Embedding/LM head修改，现有证据不支持“INS导出把这些权重行另行换错”解释，仍不能验收更早阶段的词表迁移正确性。[1][2][4]

adapter/published的完整分布TV范围0.000560–0.002273，最大logit绝对差0.262207–0.3125；四个前缀argmax相同。adapter/remerged与remerged/published的四点argmax也都相同，但这12组全词表比较 `numeric_close` 全为false（atol0.1、rtol0.02），不能标记数值一致性通过。误差形态与合并浮点舍入假设相容，**原发布具体的merge dtype/运行环境尚未重现，无法确认全部差异都由舍入引起**。Shared实际存在生成分叉，也不能称差异无行为影响。[2]

## 5. 配置、发布身份与剩余缺口

source/published词表和相同IDs的解码核对通过，adapter声明的源路径与本轮源路径一致，无显式路径替换。Shared附带9个Python文件逐字节一致；其保存config仅use_cache false/true不同，本轮前向和generate显式控制Off。Base保存config差异是dtype字段命名、显式28层full_attention、pad ID、RoPE旧字段到新字段的序列化形式；未发现词表大小、模型宽度/层数变化，但本次没有单独做配置规范化后的数值等价实验。生成配置包含各自im_end/endoftext，实际调用也确认生效。[1]

**P0-03整体仍未完成。** 原训练与本次评估环境不同：此前标签重编码使用训练环境Torch2.11+cu128/Transformers5.19/ms-swift4.6.0；模型探针使用本次上述评估环境。当前结论是这份adapter在评估环境已复现症状，不能直接跳到历史训练产物必然损坏。

此前本地Shared checkpoint-1000轻量Dev报告为 `completed=true, full_audit=false, passed=false, integrity_passed=true, quality_passed=false`；实际生成组只有1条，停止率0、重复率1，不能当作10条完整验收。当前文件仍无正式完整选优报告；Shared下载logging只到step140，也无法还原step1000全程，Base完整训练产物同样未下载。历史诊断导出不等于经过完整候选选优和合并后质量门禁。后续仍需实际trainer_state/eval_loss、完整Dev生成验收与选模记录，不能以当前仓库finish.py的实现代替历史执行证明。[3][5]

## 6. 建议顺序与需要操作

1. **补传已有8份logits，不重跑v0。** SFTP忽略pt，可在学校仓库根目录把它们装进archive再下载：

   ```bash
   tar -czf experiment/p0_03_merge/runs/v0-logits.tar.gz \
     -C experiment/p0_03_merge/runs/v0 \
     base/{source,adapter,remerged,published}/logits.pt \
     shared/{source,adapter,remerged,published}/logits.pt
   ```

   下载 `experiment/p0_03_merge/runs/v0-logits.tar.gz`，保留原目录和文件。此操作用于补齐本地独立复算证据，不改变当前已有JSON/生成结论。

2. **在原训练环境做同前缀、同卡对照。** 现有工具支持指定解释器，不升级依赖、不改模型。学校根目录执行：

   ```bash
   PYTHON_CMD="$PWD/.venv/train/bin/python" GPU=1 \
     bash experiment/p0_03_merge/run.sh
   ```

   它会新建下一个vN，不覆盖v0。四形态的含义和Cache Off/64 Token设置保持一致；回传完整新目录（pt仍需另打包）。已有两环境记录并不保证当前train环境完全等于历史训练快照，需以新记录的版本为准；若缺依赖/加载失败，保留日志回传，不为跑通而升级环境。这个对照检查环境依赖，不替代训练历史和选模检查。

3. **随后补齐真实训练/选模证据。** 优先两份INS实际run的args、trainer_state/logging、sft_report、已有dev_check和instruction_selection/合并后验收报告；仅回传已存在文件，缺失本身保留为缺口。若训练环境中adapter同样异常，重点转向训练实效、checkpoint进度/选优及真实Dev生成质量；若训练环境正常，优先定位环境差异。尚不建议重新General-SFT或修改BAAI侧级联训练。

## 证据与本地复核

- [1] [原始v0](../../runs/v0/summary.md)，各模型preflight、四形态model/eos、adapter/published generation记录。
- [2] [audit.json](audit.json)、[标准库复核脚本](analyze.py)。运行 `PYTHONDONTWRITEBYTECODE=1 python -B experiment/p0_03_merge/analysis/v0/analyze.py`；8阶段、16分布、8生成、4对生成关系及权重报告对应关系断言通过。无GPU执行，无原始完整向量本地重算。
- [3] [上一轮EOS/Cache/标签分析](../../../p0_03_eos/analysis/v0/report.md)，历史词表映射、完整参考内容及原训练视图重编码边界保留。
- [4] [Base权重报告](../../runs/v0/base/remerged/published_tensors.json)、[Shared权重报告](../../runs/v0/shared/remerged/published_tensors.json)。统计据服务器逐Tensor比较结果，本地复算聚合，不代表本地重读模型权重。
- [5] [历史发布/Dev链路核查](../../../../Checkpoint/2026-11-26-ins-eos-code-audit.md)、[Shared轻量Dev原报告](../../../../outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT-INS/adapters/v1-20261124-195245/checkpoint-1000/dev_check/v0/report.json)。这些是既有证据，不是本轮重新训练/验收。
