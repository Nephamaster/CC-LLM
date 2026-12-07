# 模型名称按构建和训练经历累积

用户要求更新 command.md，并最小调整受影响的代码。基线为 master / 41f9da2，保留用户原有 TODO.md、command.md 参数编辑及 experiment/，未提交。

现有默认构建实际先做 Char，再引入 PGCA，因此默认目录从 `<B>-PGCA` 改为 `<B>-Char-PGCA`。单独 PGCA 构建辅助脚本在输入目录名后追加 `-PGCA`；完成名称指针从实际输出目录名取得。`-PGCA` 的独立命名保留，不新增原词表 PGCA 架构路线。

每个阶段保留历史并追加其阶段名。Phase1 输出 `M-Align`，CPT 输出 `M-Align-CPT`，INS 输出 `M-Align-CPT-INS`。单阶段脚本的 MODEL_NAME 为该阶段输入模型的规范名，Phase2-A/B 共同沿用 CPT 输入名 `M-Align`，两个子阶段仍写入同一 CPT 根目录的 adaptation/joint。总训练入口的 MODEL_NAME 为构建模型名，内部传递阶段输入名。仅 phase1,instruction 时输出 `M-Align-INS`；显式输入名 `M-CPT` 接 INS 保留为 `M-CPT-INS`。

同步修改总入口、直接 CPT、INS 默认名称、下游输出、评估默认名称、集中冒烟预测路径和当前 README。command.md 增加构建/阶段命名链，导出 PGCA_NAME/ALIGN_NAME/CPT_NAME/INS_NAME，并更新阶段变量和指针位置。保留用户改过的 Phase2-A batch 2、eval batch 2、累积 4、预处理进程 32，以及 B 的进程 32 等参数。

已存在的 models、outputs、历史实验记录和 P0-01 固定模型路径没有搬迁或改写。接旧 Phase1 时用旧指针取得 checkpoint，通过 MODEL/ALIGN_OUT 显式衔接；command.md 已补例。恢复旧运行时 OUT 和实际缓存路径仍需指向原目录。

验证使用 /tmp/cc-naming-20261127/check.py，日志 check-complete.log。通过总入口七条路线、真实单阶段 Shell 的参数/输出路径、默认名称推导、A/B 自动读上阶段指针、构建默认与自定义输出指针、冒烟名称和单独 PGCA 构建名称检查。测试用桩代替模型构建和训练，只验证路径与参数传递。所有受影响 Shell、command.md/README 的 Bash 代码块与 smoke Python AST 检查通过，git diff --check 通过。未执行模型训练或 GPU 测试。
