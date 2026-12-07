# 实验记录

按 TODO.md 的任务编号组织代码、固定输入、运行原始记录和分析结论。

**后续实验产物约定：** 每次运行保留完整`runs/vN/`目录及成功/失败记录，不自动压缩或打包run目录；同步/下载该目录即可。当前两套P0-05入口已移除自动打包，新实验和后续复用入口按此约定实施。已有压缩包、历史来源快照与完成任务记录保留。

| 任务 | 目录 | 当前状态 |
|---|---|---|
| P0-01 生成异常定位 | [p0_01_generation](p0_01_generation/README.md) | Base-A/v2 实卡确认 greedy 与 engine/request seed=42；最新72条均无EOS，Base与HF仍有5/9题轨迹分歧，根因待查。[最新分析](p0_01_generation/analysis/v2/report.md) |
| P0-02 官方Qwen3行为参考 | [p0_02_official](p0_02_official/README.md) | 学校v0与分析完成；9/9配对生成IDs一致，8/9 EOS、1/9换行停止，0重复/预算截断。官方同样出现TNEWS/CMNLI/CSL固定标签，下一步P0-04；不重复补跑。[分析](p0_02_official/analysis/v0/report.md) |
| P0-04 CLUE协议确认 | [p0_04_clue_protocol](p0_04_clue_protocol/README.md) | 九任务来源/标签/数据与协议方案已确定，确认CMRC指标不等价、FewCLUE不可冒充原CLUE；IFLYTEK/CHID/C3适配单列。本项为研究，代码进度见P0-05。[报告](p0_04_clue_protocol/analysis/v0/report.md) |
| P0-05 CLUE首批四项接入 | [p0_05_clue_core](p0_05_clue_core/README.md) | CMRC官方指标与TNEWS/CMNLI/CSL协议已接入core-v2，8项固定回归及4项共享回归通过。保留首批证据，完整九项后续进度见下一条。 |
| P0-05 CLUE完整九项接入 | [p0_05_clue_full](p0_05_clue_full/README.md) | 历史v3三模型小样本/216单元复算完成；抽取来源与14个固定边界核查完成，19项回归通过。用户改用级联，余下GPU/短选项/全量待级联训练完成，旧Shared仅历史记录。[边界与当前范围](p0_05_clue_full/analysis/extraction_boundary/report.md) |
| P0-05 官方CMNLI预算/停止 | [p0_05_cmnli_budget](p0_05_cmnli_budget/README.md) | 学校v0完成并独立复核：128档8/8截断，512档8/8自然EOS、7/8有效选项、4/8正确；8对raw前缀/配置一致。诊断保留，后续正式预算接入见下文；只保留目录不自动打包。[分析](p0_05_cmnli_budget/analysis/v0/report.md) |

CMNLI预算诊断后的正式接入已完成：`CLUE_PROFILE=full-v3`仅将CMNLI改为512，旧full-v2保留128；[实施与18项回归/数据验证](../Checkpoint/2026-11-30-p0-05-cmnli512-protocol.md)。诊断原始run不改写，first-capital边界仍单列。
| P0-03 EOS/Cache/训练标签 | [p0_03_eos](p0_03_eos/README.md) | 学校v0四阶段完成；原视图重编码EOS100%，无Cache仍低EOS，Cache数值2/56通过，根因未闭环。[分析报告](p0_03_eos/analysis/v0/report.md) |
| P0-03 LoRA合并/发布对照 | [p0_03_merge](p0_03_merge/README.md) | 两环境logits一致；原run与500步旧Dev补证齐。Shared500已循环，Base500重复标志false；旧样本均长参考超预算，不能确定弱EOS/异常标记起点。待完整参考末端阶段诊断。[最新分析](p0_03_merge/analysis/v3/report.md) |
| P0-03 单批次收尾 | [p0_03_closeout](p0_03_closeout/README.md) | 12阶段收尾完成。发布权重与FP32参考一致、EOS计入损失；500步及以后终止行为未通过，FP32不恢复。特殊Token同logit与冻结输出层为机制线索，未知保留，不追加实验。[结论](p0_03_closeout/analysis/v0/report.md) |
| EOS输出行/梯度专项（另行授权） | [p0_03_token_rows](p0_03_token_rows/README.md) | 六阶段完成，确认im_end/im_start输出行相同且冻结的结构性约束；原LoRA有EOS梯度但不能打破等式，新共享EOS行梯度可达。0次更新，修复效果待小规模A/B。[分析](p0_03_token_rows/analysis/v0/report.md) |
| Base EOS小规模A/B修复（另行授权） | [p0_03_eos_ab](p0_03_eos_ab/README.md) | v1只读复评完成，实际AMP/裸HF向量逐位对齐，roundtrip通过；48条生成与旧版逐Token相同，B仍停止14/16、末端104/128，4项质量门槛失败。本轮收尾，不再补精度对照、不自动训练或发布。[最新分析](p0_03_eos_ab/analysis/v1/report.md) |
| P0-06 后端一致性五例 | [p0_06_backend](p0_06_backend/README.md) | 学校v1五例/20向量复核完成，decode选择5/5不同；HF主评测、auto别名和显式vLLM补充策略已落地，32项回归通过。完整候选LL/批量等仍待验收。[策略实施](../Checkpoint/2026-11-30-p0-06-hf-primary.md) |

每次实验写入对应目录下的 runs/vN。重跑单个对照组会创建该组的新版本，保留旧输入和输出。依赖版本按实际环境记录，不做全局版本锁定；身份记录范围以各任务README为准，P0-02记录工具/配置摘要及权重stat，未计算整份权重哈希。
