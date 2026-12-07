# INS v3 合并前验收分析

证据：`outputs/train/Qwen3-1.7B-Base-Char-PGCA-Align-CPT-INS/v3/` 的 `instruction_selection.json`，两个 candidate 的 `report.json`、`samples.jsonl`；核对当前 `scripts/train/instruction/finish.py`、`scripts/train/downstream/dev_check.py`。仅离线读取报告和源码，未运行模型或修改验收逻辑。

## 已确认

- 本次检查 `completed=true`，此前缺少 generation_config 模块的报错没有再次出现。
- checkpoint-819 / 500 的 Dev loss 分别为 1.195435 / 1.199249；两者完整验收均未通过。`finish()` 在所有候选失败时、调用 `merge_model()` 前退出，因此 v3 没有合并权重与根目录发布指针。
- 每个候选检查 10 条；819 正常停止 4 条、触及长度上限 6 条、重复 3 条；500 对应为 5、5、3 条。要求停止率至少 90%，截断和重复率各不超过 10%，均未满足。
- 检查最大生成 512 tokens；每组 5 条参考答案超过预算（546、756、1123、1783、2190 tokens）。参考在预算内的 5 条中，819 停止 4 条，500 停止 5 条。不能把全部截断等同于 EOS 学习失败。
- 仍有明确重复：两个候选 index 8、9 都出现循环扩写；819 的 index 7 参考仅 457 tokens，也重复并触及 512 上限。
- 检查样本的结束符监督、训练/推理 prompt 对齐、Adapter 生效、EOS 行加载均通过；不等于所有训练样本和权重没有其他问题。
- Cache teacher-forcing 对照 max_abs_error 为 0.34375 / 0.3125，未通过当前 isclose(atol=0.1, rtol=0.02) 判据。对照覆盖 16 个续写 token，报告 argmax_agreement=1.0；主干和三个特征 cache 长度均正确。首条自由生成 Cache On/Off 的重复标记不同，导致 health_match=false；两者都触及 512 上限。现有结果不足以确定 cache 实现错误或其造成全部生成问题。

## 后续建议（未执行）

优先分开检查生成预算影响、实际重复与 Cache 数值差异：选用短答案固定样本，并为长答案给予足够预算；固定相同输入进行 FP32 / BF16 Cache 对照。保持当前验收结果，不自动放宽阈值，不将未验收模型标记为正式发布，也不据这 10 条直接要求重训。

## 流程修改（用户确认后实施）

`finish.py` 改为选择有限 Dev loss 最低的已保存 checkpoint，先合并，再对完整模型执行验收；不再创建合并前的 candidate_checks。合并后立即打印完整模型路径，验收失败保留 `vN/merged/` 和失败报告，正式指针仅在成功时更新。EOS/模板合并完整性检查保持原样。同步根 README、指令训练 README、command.md、pipeline.md。

验证：本地 `env/bin/python -B -m unittest scripts.train.instruction.test_finish -v` 四项流程测试通过，覆盖顺序、选模、验收失败保留模型和原指针、合并失败不启动验收、无有限 loss 拒绝合并；使用模拟合并和验收，未执行真实权重合并或 GPU 验收。

## 服务器合并后 v2 报告复核

用户另行下载的 `outputs/train/Qwen3-1.7B-Base-Char-PGCA-Align-CPT-INS/v2/` 已执行新流程，选中 checkpoint-819 并导出 `merged/`。`eos_merge_check.json`、`chat_template_check.json` 均 passed=true。两条参考末端 FP32 合并 logits 最大误差 1.91e-5、2.67e-5，均通过；BF16 保存前后重载对照 logits 完全相同。EOS 行保留和绑定检查通过；17 项模板检查通过，但已声明的历史 Assistant 换行分词边界差异仍在，不能称为全部训练 IDs 一致。

合并后固定 10 条的停止率 40%、截断率 60%、重复率 40%、异常率 0%；5 条参考超预算，另外 5 条中停止 4 条。相同消息对照合并前 v3 的 checkpoint-819：10 条的停止状态均未改变，原重复 index 7、8、9 仍重复，新增 index 0 重复。BF16 合并后的自由生成与未合并 Adapter 不保证逐 token 相同；当前证据不支持声称合并使输出完全等价或完全排除精度影响。

Cache 对照最大误差 0.3125、RMS 0.05797，当前数值判据失败；16-token 参考续写范围内 argmax 一致率 100%，主干与三个特征 Cache 长度均正确。这次 Cache On/Off 的生成健康判定一致（均重复并触及 512 上限），与合并前 probe 的 health_match=false 不同。仍不足以确定数值差异来自实现错误，但首条样本的重复不依赖开启 Cache。

本次仅离线复核服务器生成的报告和输出，未重跑权重；模型在服务器保留，本地同步目录不包含权重文件。
