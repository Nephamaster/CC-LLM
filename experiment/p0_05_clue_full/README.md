# P0-05：完整九任务接入与学校小样本回归

**最新安排：** 用户不再训练Shared，正式GPU/全量复评等待级联模型训练完成后再进行；旧Shared仅保留历史记录，当前不补跑、不转入P0-06。已完成[抽取来源与固定边界核查](analysis/extraction_boundary/report.md)，19项本地回归通过，源规则的姓名/歧义局限保留。

**学校v3三模型九任务真实GPU小样本已完成：[分析](analysis/v3/report.md)、[复算证据](analysis/v3/audit.json)。** 本轮评分/诊断与保存结果一致，但生成质量仍未通过；该轮128预算下官方CMNLI8/8未输出有效选项，Base/Shared IFLYTEK均8/8整段非法，重复/外语尾巴持续。其后的预算诊断及正式新版本接入已完成，见下文；不重复整轮v3或立即全量。

后续[官方CMNLI同8题128/512预算诊断](../p0_05_cmnli_budget/analysis/v0/report.md)也已完成：128档全截断，512档全部自然EOS；诊断阶段没有修改正式协议，之后的预算接入见下一段，抽取器保持不变，无需重复v3或该对照。

其后已接入正式`CLUE_PROFILE=full-v3`（CMNLI512、其他任务不变），见[实施记录](../../Checkpoint/2026-11-30-p0-05-cmnli512-protocol.md)。本目录run.py仍固定full-v2历史冒烟入口，不会静默升级或重命名旧结果；未来新版本用[公共正式入口](../../scripts/evaluation/lmeh/README.md)显式选择full-v3。

历史阻塞见[v0数据划分](analysis/v0/report.md)、[v1资源权限](analysis/v1/report.md)、[v2模型路径](analysis/v2/report.md)，均已在v3越过。full-v2使用P0-04决定的协议，不以Dev得分挑模板；旧legacy和首批core-v2继续保留，三种结果分目录。

## 学校复现命令（v3已完成，保留复现用途）

1. 将本地修改后的 `scripts/evaluation/` 和整个 `experiment/p0_05_clue_full/` 同步到学校仓库，包含 `resources/`。后者被Git忽略，单靠git pull不会同步。不要覆盖学校模型或已有runs。
2. 在学校仓库根目录，用以前正式评测的三份完整权重执行下面一条命令。官方为Qwen3-1.7B（不是Base）；Base-INS/Shared-INS用原来那份已合并INS模型。无需等待BAAI当前训练产物，也不改动BAAI训练。

```bash
GPU=1 bash experiment/p0_05_clue_full/run.sh \
  --official-model /你的目录/Qwen3-1.7B \
  --base-model /你的目录/Base-INS \
  --shared-model /你的目录/Shared-INS
```

3. 完成或失败后，同步最后打印的 `experiment/p0_05_clue_full/runs/vN/` 完整目录到本地，再分析。已取消自动打包，已有历史压缩包保留；当前v3已完成，无需重复该轮。

默认学校已有 `.venv/evaluation/bin/python`，可用`PYTHON_CMD=/你的环境/python`显式替换。现有环境需包含HF/Transformers/Harness、NLTK以及恢复CC-LLM训练模板所需的Swift；脚本不安装或升级依赖。`GPU=1`可改成学校的空闲卡，三个模型按顺序各用一张卡。

默认每项前8条；CHID为前8个完整组，包含这些组的所有空位和十候选打分。每模型有64条自由生成及8组CHID，属于链路与协议冒烟，不能作为代表性正式成绩。数据预检会读取完整原validation以核对规模/标签/结构，只下载validation文件，不下载训练或Test划分。

NLTK的四个官方英文Punkt表文件已随`resources/nltk_data/`提供。默认在每轮新run内准备通过冻结SHA256校验的私有副本，目录0700/文件0600，避免SFTP共享目录权限使NLTK拒绝读取；不改变共享源目录权限。来源和固定zip摘要见[资源来源](resources/nltk-source.json)。现代NLTK使用`punkt_tab`；旧punkt版本仍明确报缺失，不切换评分分词器。显式`NLTK_DATA`仍优先使用，需符合NLTK原权限要求；用默认副本前先`unset NLTK_DATA`。metric-check在数据/模型之前检查，记录实际版本与文件摘要。

## 实现与证据

- [范围、设计与检查记录](../../Checkpoint/2026-11-30-p0-05-clue-full.md)
- [协议来源与必要适配](../../scripts/evaluation/lmeh/tasks/clue_v2/PROVENANCE_FULL.md)
- [固定回归日志](verification/checks.log)、[归档生命周期检查](verification/launcher-checks.log)、[共享生成策略回归](verification/shared-regression.log)、[本地环境](verification/environment.json)
- [datasets 4.8.4兼容修复与最新15项回归](analysis/v0/report.md)
- [NLTK目录权限修复与3项实际权限/归档检查](analysis/v1/report.md)
- [真实完整validation与官方Tokenizer检查](verification/real-data-and-tokenizer.json)、[完整数据加载日志](verification/data-check.log)
- [学校v3三模型实际结果分析](analysis/v3/report.md)、[216个单元复算脚本](analysis/v3/audit.py)、[审计](analysis/v3/audit.json)
- [独立期望夹具](../../scripts/evaluation/lmeh/fixtures/clue_full_reference.json)、[按冻结来源重建期望](build_reference.py)

原实施14项生产回归含8项core与6项full检查，另1项归档生命周期检查通过；兼容修复增加1项直接Parquet读取/特征保留/快照约束回归，最新15项结果见上述错误分析。真实Harness/HF CPU BF16合成小模型完成九任务生成/候选打分，生产测试不依赖被Git忽略的experiment目录。另对真实完整validation的42713条doc核对gold和源Prompt（CHID含23011个空位）；C3四选项逐字核对，635条短选项按已声明适配回归；官方Tokenizer的121条固定Prompt渲染/IDs/8192预算通过，未加载权重。

每轮创建新vN，保留资源预检、私有分词资源、数据预检、三个模型日志、实际依赖、每模型manifest、有效生成配置、Prompt/样例、七项分类诊断和CHID全部分数矩阵。失败立即停止后续模型并保留目录，不自动压缩；日志中的complete只表示流程完成，不表示EOS、类别偏置或模型质量通过。现有INS仍可能暴露先前已发现的EOS问题。

三模型真实GPU小样本链路已通过；质量、C3短选项真实GPU（v3八题均四选项）和完整新协议全量评测仍待验收。P0-05整体继续标部分完成；本阶段不修改训练、模型、其他Benchmark协议或旧结果。
