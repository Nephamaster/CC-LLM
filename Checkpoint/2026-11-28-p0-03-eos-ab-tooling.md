# Base EOS小规模A/B修复验证实施

用户在确定结构性根因后授权“开始下一步”，范围为Base小规模实际训练、终止/早停/内容保持、保存-重载-合并一致性。基线master/1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05；保留.gitignore/TODO.md/command.md既有改动。只新增实验，不修改正式训练回调/模板/模型源码，不碰BAAI、旧权重或指针，不提交。

入口：[experiment/p0_03_eos_ab/README.md](../experiment/p0_03_eos_ab/README.md)。学校 `GPU=1 bash experiment/p0_03_eos_ab/run.sh`，默认train解释器，读取token_rows/runs/v0确定Base1641起点。每组100次更新，真实训练仅在用户学校执行；本地仅合成小模型CPU测试。

## 已固定协议

- A原LoRA、B同LoRA+2048共享EOS行，从同一1641状态初始化，无旧optimizer；严格旧LoRA加载值、原sft_report训练mask、初始锚点对照，原base行冻结。
- 原Train1024条、Dev128条完整短例≤1024，Dev排除已诊断1–11及跨split相同编码；固定seed42排列100×8×1=800次曝光。不是1024例完整epoch，不宣称Dev从未用于历史选择。
- 实际Swift Trainer.train，新AdamW lr1e-4/decay0/clip1、5步warmup后linear，BF16/SDPA/非重入检查点；无自动评估选优/中途checkpoint。collator逐样本核对IDs/labels，根模型前向hook核对每个实际microbatch顺序/目标数，防止A/B失去可比性。
- A初始/A最终/B最终同128参考正文/EOS评分及开头/中段EOS；16同短参考≤256，从真实Prompt自由生成512，Cache On，全局无强制/屏蔽EOS。teacher-force Cache Off。保留raw配对问题/参考/输出，自动门槛不是语义正确性。
- 预设终止≥.9，负位置EOS≤.05、空答0、length/repeat/abnormal≤.1、正文NLL比初始/A不增>.1、EOS行分离与roundtrip通过。未通过不自动调参/加步数/扩Shared；人工语义验收独立pending。
- 新adapter存各run/A|B/adapter，不进tar；逐键值精确核对保存再BF16重载。FP32 source+新adapter合并前后数值、EOS值/绑定及生成对照；临时完整FP32模型落盘重载后删除，仅一个约7GB临时文件集，训练前要求约8GB余量（按源权重2×+1GiB算）。0正式发布/旧指针变更。

## 本地调试与验证

临时CPU环境沿用 /tmp/cc-p003-closeout-env，Python3.14.6/Torch2.15+cpu/TF5.19/Swift4.6.0/PEFT0.20.0，不修改项目或学校依赖。测试通过真实小型Qwen3/LoRA每组2步、两组exact相同曝光、B行分离、原源文件/adapter字节不变及完整保存重载merge生成一致性；不是1.7B修复或100步实卡验收。

初版实际Trainer.train暴露底层native模型缺少Swift model_meta属性（只给PEFT外层赋过），导致GC准备失败。已将template的model_meta/model_info同时赋给outer和get_base_model，与Swift加载语义对齐；未降低测试要求或改库。初失败日志 /tmp/cc-p003-eos-ab-checks-v1.log保留；修正后3项全链通过47.398秒，再补collator/负早停/磁盘不足等共5项通过。

最终再校验特殊Token ID固定及forced token ID=0也被拒绝，最终完整日志将复制到新目录verification/checks.log。Python全程-B/PYTHONDONTWRITEBYTECODE，未清理既有缓存。旧launch在Python3.14测试中有ResourceWarning，属于复用helper的stdout关闭提示，不影响本固定4子进程完成；本次不扩展修改该helper。

最终5项全部通过（45.235秒），`/tmp/cc-p003-eos-ab-checks-final-v3.log` 已复制到 [verification/checks.log](../experiment/p0_03_eos_ab/verification/checks.log)。最终版本包含实际collator标签/顺序/计数检查、两次更新源文件不变、A/B新行控制与完整FP32临时checkpoint重载生成一致、always-EOS拒绝和磁盘不足无训练。两CLI帮助、bash -n、AST/链接/空白及git diff --check通过，新目录无__pycache__。

源码复用现有load_probe_model、template/collator、causal CE、generation观察器和launch；没有新训练框架/安装器。目录被experiment忽略，需手动SFTP同步。权重留学校，回传单一runs/vN.tar.gz，失败也保留。正式SFT回调仍保持原LoRA-only约束，若小规模修复通过再另行集成，不宣称已有正式流程兼容。
