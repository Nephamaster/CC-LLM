# P0-01 补齐 Base-A：终止异常仍在，SQuAD 暴露解码协议不一致

> 本报告保留Base-A/v1采样对照。修复后的Base-A/v2已返回，greedy与seed42已确认，当前有效分析见 [v2报告](../v2/report.md)。

分析日期：2026-11-27。本地源码基线：`master / d5bcc588fcd33b1676d42a945732d92d01c4e0f0`。本报告接续并更新 [首轮分析](../v0/report.md)，使用 `runs/v0/base/A/v1` 与其余七组原来的 `v0`，保留所有原始记录和旧分析。

> 后续已完成 [全 Benchmark 采样策略审查](../../../../Checkpoint/2026-11-27-all-benchmark-sampling-audit.md)：应在共用入口统一全部自由生成策略；SQuAD 的汇总配置与实际请求不一致，其他任务的覆盖与证据边界见该报告。本轮仍未修改推理实现。

## 结论

**Base-A 已成功补齐，8/8 组共 72 条记录完成；此前“缺少 Base-vLLM 结果”的执行缺口已关闭，但完整受控对照和训练根因验收仍未完成。** 新增 Base-A 九条的返回生成 IDs 中均无 EOS：四条达到预算，五条因换行停止。包括新记录在内，72 条共 57 条长度截断、15 条换行截停，未出现已观测到 EOS 却继续生成的案例。vLLM 的短输出也带无关尾缀，不能当作模型恢复正常结束。[1][2]

**本轮确认了一项具体评测配置问题：Base-A 三条 SQuAD 实际是 `temperature=1.0`、`top_p=1.0`、`top_k=0` 的采样；HF/Swift 对应组是 greedy。** 所以“同 Prompt 但 SQuAD 输出差异很大”目前混入了解码策略差异，不能直接归因于 vLLM/HF 数值实现。此前文档将全部组概括为 greedy，需要据此修正。[2][3]

GSM8K/CMRC 六条 Base-A 都是 greedy，其中 **4/6 与 HF 原始生成 IDs 完全一致，2/6 在生成中发生分歧，但两条均仍重复并达到预算**。这进一步说明异常不只存在于 HF/Swift；也说明目前不能宣称多后端完全一致。最小接续是先明确统一 SQuAD 的 greedy 配置并补做对照，再按 P0-03 核查实际模型的 EOS 分布、Cache、训练标签与合并链路。本轮不足以决定重训。[1][2]

## 新增结果与比较基线

补跑实际使用学校服务器物理 GPU 1，硬件仍是 NVIDIA RTX A6000；其他七组使用 GPU 0。两轮记录的 Python 3.12.9、Torch 2.14.0+cu130、CUDA 13.0、Transformers 5.20.2、ms-swift 4.6.1、lm_eval 0.4.13、vLLM 0.33.0、tokenizers 0.23.3 一致。[2]

Base 模型路径仍为学校服务器项目下的 `outputs/train/Qwen3-1.7B-Base-INS/benchmark-checkpoint-1641`。A/B 九题实际 Prompt IDs 全部相同，且均与同一 prepare 快照一致。模型文件内容身份和服务器 Git revision 未记录，无法独立证明同一路径期间未被修改；本报告依据固定模型路径、准备元数据和实际生成配置比较，不把本地 HEAD 当作服务器版本。[1][2]

下载目录中的 `summary.json` 仍为 `all_cells_completed=false`，`summary.csv` 仍只有 63 条，尚未包含 `base/A/v1`。不能用这个旧汇总判断本次补跑失败。新版 [audit.json](audit.json) 从明确选定的八组原始 JSONL 重算 72 条；旧总汇总保持原样，不推测是服务器未更新还是同步未覆盖。[1]

| 组 | 选用版本 | 完成 | 长度截断 | 换行截停 | 返回 IDs 含 EOS | 自动重复标记 |
|---|---|---:|---:|---:|---:|---:|
| Base-A / Harness-vLLM | v1 | 9/9 | 4/9 | 5/9 | 0/9 | 4/9 |
| Base-B / 原生 HF | v0 | 9/9 | 7/9 | 2/9 | 0/9 | 5/9 |
| Base-C / Swift，同 IDs | v0 | 9/9 | 7/9 | 2/9 | 0/9 | 5/9 |
| Base-D / Swift，普通对话 | v0 | 9/9 | 9/9 | 0/9 | 0/9 | 3/9 |
| Shared-A / Harness-HF | v0 | 9/9 | 7/9 | 2/9 | 0/9 | 4/9 |
| Shared-B / 原生 HF | v0 | 9/9 | 7/9 | 2/9 | 0/9 | 4/9 |
| Shared-C / Swift，同 IDs | v0 | 9/9 | 7/9 | 2/9 | 0/9 | 4/9 |
| Shared-D / Swift，普通对话 | v0 | 9/9 | 9/9 | 0/9 | 0/9 | 1/9 |
| 合计 | 八组 | 72/72 | 57/72 | 15/72 | 0/72 | 30/72 |

分母是九个定向选出的代表题在多模型/框架下的重复观测，不是 72 个独立题目，也不是完整任务异常率。69 条是 greedy，Base-A 的三条 SQuAD 是采样；这些输出不能合并解释为“72 次 greedy 均不终止”。自动重复标记是启发式，false 不代表没有可见重复。两模型 D 组各 9/9 条仍无 EOS、达到预算的结论不变。[1]

## Base-A 与 HF：四题相同，两题 greedy 分歧，三题配置不相同

下表比较同一题 Base-A/v1 与 Base-B/v0；Base-B/C 九题原始生成 IDs 一致，因此同样适用于 A/C。[1]

| 样本 | A 的实际解码 | A / B 生成 Token 数 | 原始 IDs 一致 | 首处分歧位置，从 0 计 | A 的停止依据 |
|---|---|---:|---|---:|---|
| GSM8K/0 | greedy | 512 / 512 | 是 | 无 | length |
| GSM8K/19 | greedy | 512 / 512 | 否 | 44 | length |
| GSM8K/40 | greedy | 512 / 512 | 是 | 无 | length |
| CMRC/0 | greedy | 7 / 7 | 是 | 无 | stop，换行 |
| CMRC/1 | greedy | 64 / 64 | 否 | 29 | length |
| CMRC/4 | greedy | 6 / 6 | 是 | 无 | stop，换行 |
| SQuAD/0 | 采样，temperature=1 | 4 / 256 | 否 | 2 | stop，换行 |
| SQuAD/3 | 采样，temperature=1 | 8 / 256 | 否 | 0 | stop，换行 |
| SQuAD/6 | 采样，temperature=1 | 9 / 256 | 否 | 5 | stop，换行 |

### 相同轨迹直接证明异常也发生在 vLLM

GSM8K/0 和 /40 在 vLLM 与 HF 中都给出相同答案，之后生成 `魔龙令牌`，循环 `#### 18` 或 `#### 8`，并跑满 512 Token。两条 CMRC 相同轨迹分别为 `光荣和ω-force。魔龙令牌\n` 与 `锣鼓点。魔龙令牌\n`。四题不仅异常形态相同，原始返回 IDs 也完全一致。因此不能将这类异常仅归因于 HF 或 Swift 包装。[1][2]

CMRC 的 vLLM `processed_text` 去掉了停止换行，HF-B 的 `processed_text` 保留换行；这是后处理差异。原始 IDs 中换行仍可见，不能因最终文本少一个换行就判定生成轨迹不同。[1]

### 两条 greedy 分歧未恢复正确答案或终止

GSM8K/19 从第 44 个新 Token 分歧：A 的 ID 为 7941，B 为 1249。A 最后仍输出错误答案 4，并循环 `#### 4席执行`；B 也输出 4，但进入另一种拖尾。参考答案为 6。两者均到 512 Token，无 EOS。[1][2]

CMRC/1 从第 29 个新 Token 分歧：A 的 ID 为 100853，B 为 117975。两者均先答 `光荣和ω-force`，随后重复“具有战士的气质”，最后到 64 Token。参考包含“村雨城”，两条都存在答非所问。[1][2]

这两题不能用 SQuAD 的采样混杂解释。当前仅知道相同 Prompt、greedy、相同预算/EOS 下轨迹有差异；未记录首处分歧位置两路完整 logits、排名差距或 Cache Off 对照，不能直接断言是 BF16 近似并列、注意力内核、Cache 或模型加载错误。两轮也使用不同物理卡。后端完全一致性尚未验收，应在 P0-06 保留这两个案例。[1]

## SQuAD：已确认解码策略不同，不能归因于纯后端差异

### 实际有效配置优先于文档和 checkpoint 默认值

三条 SQuAD 的冻结请求只包含 `until` 和 `max_gen_toks`，没有 `do_sample`、`temperature`。Base-A 捕获的实际引擎参数如下：[2][3]

| 字段 | Base-A / vLLM | Base-B、C 与 Shared-A/B/C |
|---|---|---|
| 解码方式 | temperature=1.0，采样 | do_sample=false，greedy |
| top_p / top_k | 1.0 / 0 | 1.0 / 50；greedy 下不参与采样选择 |
| max_tokens / 实际预算 | 256 | 256 |
| EOS IDs | all_stop_token_ids=[151643,151645] | Base=[151645,151643]；Shared 使用自己的两个 EOS |
| ignore_eos / 最短生成限制 | false / min_tokens=0 | 已包含两个 EOS，min_length=0 |
| 停止串 | 换行、im_end、endoftext | 相同文本停止串 |
| A 的 per-request seed | null | 不由该字段控制 |
| A 的引擎 seed | 1234 | 工具外层 Torch seed=42；不能据此认定 vLLM 也用 42 |

vLLM `generation_defaults` 虽记录 checkpoint 的 `do_sample=false`，但合入默认值之后捕获的 `effective_sampling.temperature` 仍为 1.0。**不能用模型保存的 greedy 配置覆盖本次真实 SamplingParams 的事实。** 本轮逐条记录正好揭示了这项不一致。[2]

### 可以定位到参数未显式传递的代码路径

本地实验 `worker.py` 的 A 组原样传历史 generation 参数；B 显式设置 `config.do_sample=False`，C/D 显式传 `temperature=0`。项目 `BudgetedSQuAD2.construct_requests` 只补充预算，`StrictVLLM` 只补停止串和长度检查，没有为缺省请求显式指定 greedy。[3]

本地临时环境里现存的 **lm_eval 0.4.13** 源码可重现以下参数转换。它与服务器记录的版本号相同，但没有服务器包文件身份，故属于同版本源码复核，不冒充逐字核对服务器包。[4]

1. `normalize_gen_kwargs` 收到没有 `do_sample/temperature` 的参数时，在局部变量中把 temperature 视为 0，并新增 `do_sample=False`；该分支却没有把 `temperature=0` 写回字典。
2. vLLM 适配器 `modify_gen_kwargs` 随后移除 `do_sample`。
3. 传到 `SamplingParams` 的请求不再包含明确的解码方式。运行记录显示构造后的 temperature 为 1.0，合入 generation defaults 后也没有变为 0。

对该实际函数做隔离执行，结果为：

| 原始请求的解码字段 | normalize 后，再移除 do_sample | 与本轮观察的关系 |
|---|---|---|
| 两者都缺省 | 没有 temperature 字段 | SQuAD 走此分支，实际温度为 1 |
| do_sample=false | temperature=0.0 | 显式指定可保留 greedy 温度 |
| do_sample=false、temperature=0 | temperature=0.0 | GSM8K/CMRC 的冻结参数包含这两项，实际为 greedy |

这里定位的是**缺省请求没有保证实际 greedy 的评测协议问题**。它解释了当前对照为何不等价，但还不能证明某个特殊字符、低分或 EOS 缺失由采样单独造成。HF/Swift 在 greedy 下也存在严重拖尾，这部分事实没有被该发现推翻。[1][4]

### 三条 SQuAD 的短回答仍然异常

| 样本 | Base-A 原始文本 | Base-HF 行为 | 可支持的判断 |
|---|---|---|---|
| SQuAD/0 | `France.เนื้อหา\n` | France 后长篇续写，256 Token | A 含无关尾缀，靠换行截停，不是 EOS 结束 |
| SQuAD/3 | `The answer is Rollo.จริง\n` | Rollo 后长解释，256 Token | 两路都没有形成干净的短答案 |
| SQuAD/6 | `France is a region of NormansK\n` | 关于 France/Europe 的长回答 | 对不可回答问题仍作答，不能因短就判通过 |

本次在 vLLM 中重新观察到了 SQuAD 的“短答案后无关字符，再换行停止”的历史异常形态，但三题均未逐字重现历史文本。原历史输出分别含 `ใช้ง`、额外解释/全角数字、`เหตุการณ์` 等片段。它们采用采样还是其他实际参数，历史样本没有保存最终 SamplingParams；不能将本轮 temperature=1 直接倒填为历史运行已验证配置。请求缺省和同版本代码为调查线索，历史精确生成机制仍有记录缺口。[2][3]

## 终止机制：新增 vLLM 证据支持什么

Base-A 全部九条捕获到了引擎合入默认值后的采样参数：`all_stop_token_ids=[151643,151645]`，`ignore_eos=false`，`min_tokens=0`，任务停止串也保留。四条 `finish_reason=length`，另外五条明确为 `finish_reason=stop, stop_reason="\n"`。返回 IDs 均没有两个 EOS，且未出现任何将停止原因标为 EOS 的结果。[1][2]

这里的 vLLM 原始 IDs 指 `RequestOutput` 返回的 Token IDs，并非对每步采样器的独立 hook；所以解释应结合其原生停止原因。五条换行停止前均已出现换行，四条长度截断则尚未触发停止。当前记录不支持“EOS 已被生成但生成器没停”，也不支持“vLLM 只配置了 endoftext、漏掉 im_end”。

结合原有 HF/Swift 和普通对话组，当前可以确认：

- 在这些固定输入和已测配置下，终止/输出可靠性问题同时存在于不同生成路径，不能只归咎于 Swift 或 Harness。
- Prompt 会改变答案内容和尾部模式，去掉 Benchmark 外壳并未在原有 D 组恢复 EOS。
- Base 无 PGCA 也有同类异常，不能仅依据这批结果归因于 PGCA；Shared 和 Base 的具体原因仍可能不同。
- 未输出 EOS 只说明实际选择轨迹，不能推出 EOS 概率接近零、训练标签必错或合并权重损坏。要定位这些原因，仍需要实际模型前向与训练产物。[1][5]

## 验收状态与下一步

| 验收项 | 本轮状态 |
|---|---|
| Base-A 重试成功、九条记录完整 | 已完成，旧失败 v0 保留 |
| 八组实际 Prompt、Token、停止配置记录齐备 | 已完成，72 条离线核对通过 |
| Base-B/C、Shared-A/B/C 同输入轨迹一致 | 已验证，各九题一致 |
| Base-A/B 全部是相同 greedy 策略 | 未通过，SQuAD 三题策略不同 |
| Base 多后端 greedy 生成完全一致 | 未通过，六题中两题有分歧；SQuAD 尚不能这样比较 |
| 已确认训练或权重唯一根因 | 尚未确认，P0-03 证据仍缺 |
| 正式 Benchmark 分数重新验收 | 未执行；本轮没有更新任何全量得分 |

建议顺序如下，均为接续建议，本次未修改推理代码或启动远端实验：

1. **先明确统一 SQuAD 的解码策略。** 最小作用点是 A 组送入 Harness 前的请求参数，对诊断对照显式指定 `do_sample=false, temperature=0.0`，保留题目、Prompt、模型、停止串和预算。历史复现与受控 greedy 对照要明确区分，保留当前采样证据。当前 CLI 按组执行，因此代码明确之后只需重跑 Base-A 九题，B/C/D 无需随之重跑；原样重跑现有命令不能保证消除该配置问题。
2. **保留两条 greedy 分歧到 P0-06。** 在相同前缀上比较两路 logits、Top-K 和概率间隔，再区分数值误差、Cache 或其他执行差异。当前两题终止状态相同，不能仅凭后段文字不同定性实现错误。正式核心对照在跨后端一致性建立前优先使用同一 HF 路径。
3. **继续 P0-03 的 EOS/训练发布链路诊断。** 在真实参考答案末端、异常片段开始前测 im_end/endoftext 的概率和排名，做同前缀 Cache On/Off，核对实际编码标签、Dev 生成验收和 LoRA 合并前后 logits。当前已排除若干简单解释，但没有足够证据支持重训。[5]

以上仍针对学校服务器的旧 Base-INS/Shared-INS。BAAI 级联模型 Phase2-A 是另一条训练线，本次没有检查或改变其运行状态，也不以旧 Shared 的表现验收级联模型。

## 核算与证据

本次只执行本地离线读取和参数函数隔离复核，没有加载真实模型、重新解码模型 Token、运行 GPU 或改变远端服务。新版核算脚本明确固定 Base-A/v1 与其他组 v0，检查 72 条的案例完整性、模型内 Prompt IDs、预算、EOS 集合、实际解码方式、停止事件、重复规则，以及 54 对相邻组比较；下载的旧 CSV 单独按其 63 条内容核对并标记过期。模型路径相同不替代权重内容身份，源码和依赖版本限制见上文。[1]

复算入口，从项目根目录执行：

```bash
PYTHONDONTWRITEBYTECODE=1 python -B \
  experiment/p0_01_generation/analysis/v1/recompute.py \
  --output /tmp/cc-p0-01-analysis-v1.json
```

1. [逐条核算 audit.json](audit.json) 与 [复算脚本](recompute.py)。`cells` 给出选用版本和计数，`samples` 给出原文件/行号、解码方式与停止依据，`pairs` 给出首次分歧及配置差异，`historical_text_comparison` 给出历史文本比较，`downloaded_summary` 标记旧汇总。
2. [新增 Base-A 原始记录](../../runs/v0/base/A/v1/generations.jsonl)、[运行环境](../../runs/v0/base/A/v1/runtime.json)、[完成状态](../../runs/v0/base/A/v1/status.json)、[worker.log](../../runs/v0/base/A/v1/worker.log)、[原生 HF 对照](../../runs/v0/base/B/v0/generations.jsonl)。逐样本顺序为 GSM8K 三题、CMRC 三题、SQuAD 三题；SQuAD 对应 JSONL 第 7–9 行。
3. [冻结请求和历史响应](../../runs/v0/base/prepare/v0/cases.jsonl)、[A/B/C/D 执行路径](../../worker.py)、[Base 后端构建](../../../../scripts/evaluation/lmeh/backend.py)、[SQuAD 请求包装](../../../../scripts/evaluation/lmeh/squad.py)、[采样参数观察](../../records.py)。
4. 本地同版本包文件：`/tmp/cc-p0-01-20261126-env/lib/python3.14/site-packages/lm_eval/models/utils.py:657` 的 `normalize_gen_kwargs`，以及同目录 `vllm_causallms.py:786` 的 `modify_gen_kwargs`。通过 AST 提取实际函数隔离执行，验证缺省和显式 greedy 三种输入；[探测记录](normalization_probe.json) 保存版本、源码位置、输入与输出。该本地环境 Python/Transformers 与服务器不同，探测仅证明参数函数行为，不是模型/服务器推理复测。
5. [首轮报告](../v0/report.md)、[历史 EOS 审查](../../../../Checkpoint/2026-11-26-ins-eos-code-audit.md)、[当前 TODO](../../../../TODO.md)。历史扫描和正式分数未在本轮重新执行或改写。
