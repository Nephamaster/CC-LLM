# Base/Shared 不终止生成：训练标签、停止配置与异常 Token 审查

工作区基线为 master `41f9da2`。本次针对用户给出的四个核查方向做源码审查、现有产物核对、成品数据结构全量扫描和 Token 映射复核。模型实现、训练和评估代码未修改。

## 结论

当前未找到已经证实的“General-SFT 系统性屏蔽 Assistant 结束符”或“停止列表完全缺少 im_end”的错误。源码对这两项已有保障，本轮正式评估的 manifest 也记录了 im_end/endoftext 停止串。Tokenizer 的 EOT 元数据仍指向 endoftext，不能单凭这一字段判断实际生成器只使用 endoftext 停止。

更具体的实测结果是，Base 输出中的“魔龙令牌”在官方 Base Tokenizer 下编码为单 Token 115984；Shared 的 `𫟦` 编码为新 Token 107046，new2old 映射到原始 Token 123531。二者既不是同一个原始 Token，也不是 im_end/endoftext。当前 Token 映射文件没有支持“同一错误原始 EOS 行被映射成不同词”的证据。

现有证据仍不能确认回答结束时模型究竟预测了什么。缺少用于评估的两份完整模型权重、实际 generation_config 和服务器最终编码的训练缓存，尚未进行模型级 EOS 概率/排名、Base 同权重 HF-vLLM、Shared Cache On/Off 实验。

## 1. General-SFT 实际训练目标

实际训练路径为 instruction/run.sh → instruction/budget.py → downstream/common.sh → Swift sft，使用 cc_llm_instruction、use_chat_template=true、loss_scale=default、enable_thinking=false。

cc_llm_instruction 继承 qwen3_nothinking 的 ChatML 元信息，末尾 suffix 为 `<|im_end|>\n`。Swift 的 default loss scale 对 RESPONSE 和 SUFFIX 都分配有效监督；_encode_context_list 将正 loss 权重片段的 Token IDs 放入 labels，其他片段设为 -100。PGCA forward 对 labels[:,1:] 与 logits[:,:-1] 计算 CLM，位于序列内部的 im_end 会进入 next-token loss。

因此不要机械地检查 labels[-1] 是否等于 im_end。模板在 im_end 后还可能有换行，应定位 Assistant 对应的 im_end Token 位置，再检查该位置的 label。

项目的 encoded_case 检查真实编码序列，要求最后一个 im_end 的 label 等于自身 ID，且受监督 im_end 的数量与 Assistant 消息数量一致，同时要求完整训练编码的 Prompt 前缀与推理编码一致。budget.py 对每个保留样本调用这一检查，失败直接报错。

超长样本在预算视图准备时整条排除并计数，输出的是完整对话。此流程不通过截断 Assistant 尾部来凑 Token 预算。训练 args 中的 truncation_strategy=delete 与 strict=true 配合，预处理阶段处理超长样本。当前未找到主动移除 Assistant 结束符的源码分支。

以上是静态链路和已有检查的含义，不等于本次重新读取了服务器最终 labels。budget 视图保存的是 messages JSONL，并未保存逐条最终 input_ids/labels。Swift 训练时会再次编码并经过 collator。现有本地训练记录也没有完整编码标签快照，因此完整训练标签的实际审计仍需在部署环境使用实际模型 Tokenizer、模板和最终训练入口执行。

关键代码位置：

- scripts/train/instruction/budget.py:16–47，实际模板编码、长度排除、EOS/Prompt 检查。
- scripts/train/downstream/dev_check.py:63–85，encoded_case。
- scripts/train/downstream/plugin.py，模板注册和辅助损失关闭。
- scripts/train/downstream/common.sh，实际 Swift 参数及 all-linear LoRA。
- src/modeling_qwen3_pgca.py:681，next-token shift。
- 本地相邻 ms-swift 源码 swift/template/templates/utils.py:13、swift/loss_scale/base.py:114、swift/template/base.py:1214，ChatML suffix 和 labels 构造。

相邻源码仅作实现审查参考，不自动视作服务器安装包的相同版本。本轮 benchmark results 记录 Transformers 5.20.2。

## 2. 成品数据结构全量扫描

扫描本地 data/instruction/train.jsonl 与 dev.jsonl，结果如下。

| 项目 | Train | Dev |
|---|---:|---:|
| 对话行数 | 105,989 | 2,163 |
| Assistant 消息数 | 116,372 | 2,470 |
| 多轮对话行数 | 2,530 | 57 |
| 非 Assistant 结尾的对话 | 0 | 0 |
| 非字符串 content | 0 | 0 |
| 非 system/user/assistant 角色 | 0 | 0 |
| 连续同角色 user/assistant | 0 | 0 |
| 消息 content 中嵌入 im_start/im_end/endoftext | 0 | 0 |
| 行或消息显式包含 loss/loss_scale 字段 | 0 | 0 |
| 行中自带 input_ids/labels | 0 | 0 |
| 包含“魔龙令牌”或 `𫟦` | 0 | 0 |

这次扫描没有发现原始消息已经带错误控制边界，或通过自带 loss_scale 屏蔽 Assistant 的现象。原始 messages 不包含 im_end 是正常的，结束符由训练模板添加。检查范围是本地成品数据，未逐字核对服务器源文件和训练缓存。

扫描脚本和统计在 `/tmp/cc-eos-audit-20261126/audit_data.py`、`data_structure.json`。

## 3. EOS、EOT 与推理停止配置

需要区分三处字段。

| 位置 | 含义与当前实现 |
|---|---|
| tokenizer.eos_token_id / LMEH eot_token_id | LMEH 从 Tokenizer 读取，当前仍是 endoftext 的 ID |
| model.generation_config.eos_token_id | 项目 merge_model 会明确写入 im_end 与 endoftext 两种 ID |
| 每个请求的 until/stop 及 stopping criteria | Instruct 模式 chat_stops 额外加入 im_end/endoftext 字符串 |

例如 Shared 的 Tokenizer eos 为 153993，而正常合并代码预期生成配置为 `[153995,153993]`。Tokenizer EOS 保持 153993 不会自动取消生成配置和请求停止串。

本轮 GSM8K、CLUE、MMLU、CMMLU manifest 的 chat_protocol 均记录停止串 `["<|im_end|>","<|endoftext|>"]`，且有实际 Prompt 检查计数。CMRC 和 SQuAD 的任务 YAML 虽主要使用换行停止，Instruct 包装仍会额外加入两个结束符。

项目 StrictHFLM 会清除 checkpoint 层的 max_new_tokens，防止覆盖任务限制。Shared 本轮 manifest 中 checkpoint_max_new_tokens_ignored 为 null，与手动合并时清除该值一致。GSM8K 与 SQuAD 的任务生成预算分别为 512 和 256。

截图中的 EOT 表格准确描述了 Tokenizer 字段，但若据此推断“实际评估只认 endoftext”，证据不足。本地没有本轮 benchmark-checkpoint-1000/1641 目录中的 generation_config.json，因此目前只确认源码预期与 manifest 的停止串记录，未独立复核实际调用 model.generate/SamplingParams 的最终有效参数。

HF 路径还存在需要运行时核查的细节。本地 LMEH 源码中的字符串停止条件按批次跟踪已遇到停止串的样本，最终解码又默认跳过特殊 Token 并做停止串清理。因此 samples 中没有 im_end，不能证明生成过程中没有出现过 im_end，也无法只凭清理后的字符串推断具体结束原因。合并模型的 EOS-ID 停止通常另提供逐样本保护，实际是否同时生效仍需记录最终生成参数与原始 Token IDs。

关键代码：instruction/finish.py:44–80，设置并保存生成配置；evaluation/lmeh/chat.py:72，追加请求停止串；evaluation/lmeh/backend.py:10，清理全局生成预算；evaluation/lmeh/run.py，实际后端和模板安装。

## 4. 异常 Token 是否映射到同一原始行

以本地 Shared 构建 Tokenizer/new2old，结合官方 Qwen/Qwen3-1.7B-Base 的 tokenizer.json 与 tokenizer_config.json 复核。官方元数据通过 HF 镜像下载到 /tmp，未下载模型权重。

| 字符串 | Base 编码 IDs | Shared 编码 IDs | Shared 对应原始 IDs |
|---|---|---|---|
| 魔龙令牌 | `[115984]` | `[99402,99125,99332,99003]` | `[99827,99465,99738,99327]` |
| 𫟦 | `[123531]` | `[107046]` | `[123531]` |
| im_start | `[151644]` | `[153994]` | `[151644]` |
| im_end | `[151645]` | `[153995]` | `[151645]` |
| endoftext | `[151643]` | `[153993]` | `[151643]` |

两种异常片段对应不同的原始语义 Token，不是同一个原始 ID。Shared 的 im_end/endoftext 映射均正确。对全部 134,414 条复制映射，将 Base tokenizer_config 中声明的追加 Token 一并纳入后，Token 原始拼写不匹配数量为 0。

源码 SemanticEmbeddingMigrator._build_new_weights 对每个复制 Token 同时迁移 input embedding 与 LM head 行，并调用 _sync_special_token_ids 同步配置。未发现只迁移输入 embedding、漏迁移输出行的代码。

该结论检查了映射文件、Token 编解码和迁移算法。没有实际模型权重，尚不能验证服务器那份权重的每行数值，也不能排除实际评估用了不同 Tokenizer/权重组合。上述映射不支持同一旧行错位假设，但不回答两个异常 Token 为什么在回答结束后变得高概率。

Token 编解码实测环境为临时 Python 3.14 + tokenizers 0.23.3。临时依赖只放在 /tmp/cc-eos-audit-20261126/env，未修改项目环境。

## 5. 已有 Dev-check 能证明什么

Shared INS checkpoint-1000 的本地报告 completed=true、full_audit=false、integrity_passed=true、quality_passed=false。该次轻量检查只有一条 Dev，EOS 标签监督与 Prompt 对齐通过，生成命中重复检测且没有正常停止。

Cache 和 Adapter 效果在这次报告里均为 null，不能从 integrity_passed 推导出它们已经验收。已有完整 dev_check 实现能够执行 Cache 数值比较、Cache On/Off 生成和 Adapter 禁用对照，但本地尚未提供本轮完整检查报告。

另一个流程事实是，本轮评估使用了此前提供的手动 merge_model 导出命令。这个函数会保存正确的 EOS 生成配置，但不执行 finish 的完整候选选优、生成检查和合并后复查。因此已有轻量 Dev 失败的 checkpoint 仍可被手动导出并评估。它适合作为诊断导出，不能据此声称模型通过正式生成验收。

## 6. 下一项最有判别力的实验

需要使用实际用于 benchmark 的两份合并模型，以保存的 Swift 模板重新编码同一组真实 Dev，逐条找到最后一轮受监督 im_end 的位置。在该位置之前的全部 Token 上前向，也就是输入 Prompt 加真实参考答案、尚未输入 im_end 时，记录下一 Token 分布。

每条至少记录模型路径、实际模板/训练参数、im_end 的输入 ID 与 label、答案末端上下文、im_end/endoftext 的概率与排名、Top-20 的 Token ID/logit/概率/解码文本、异常片段的编码 IDs 和 new2old 对应。多 Token 片段需要区分首 Token 概率与完整片段条件概率，不能将某个首 Token 的概率叫作整句话概率。

现有 cache_probe 对参考答案前 cache_steps 个 Token 做 teacher forcing，默认 16，通常不会走到长答案末尾。因此它不能替代上述答案末端 EOS 概率审计。

判读需要保留实际运行路径：

- 真实答案末端 im_end 概率低、排名靠后，无 Cache 的完整前向也如此，支持进一步调查权重和 EOS 学习。
- 逐步生成确实输出正确 im_end ID 后仍继续，优先检查实际生成器的 EOS/停止参数、批处理和后处理。
- 同权重 HF 正常结束而 vLLM 重复，或同模型 Cache Off 正常但 On 重复，优先调查相应推理路径。
- 无 Cache 和 Cache、HF 与 vLLM 都有相同的低 EOS 概率，训练相关假设才获得更强支持，但仍要先核对最终 labels。

本地当前没有模型权重，也没有服务器最终训练编码的 input_ids/labels，没有执行上述模型前向。分析到这里不能合理宣称已找到不终止的唯一根因，也不支持仅凭这些截图决定重训。
