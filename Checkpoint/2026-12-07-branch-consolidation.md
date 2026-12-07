# master / main 收束与研究内容迁移

用户确认：master仅保留正式HF + CLUE full-v3流程；vLLM补充、旧CLUE、Shared升级、独立测试和冒烟转main。主流程内必要的构建验证、Dev验收仍保留。忽略目录中的研究源码、文档及小型必要配置也纳入main；数据、权重、环境、outputs、Token和大型结果包不提交。本地提交与合并，不推送，当前checkout保持master，不建立新worktree。

起点：master工作区干净，master相对main包含15个后续提交，main保留此前研究迁移提交。先保全最新master与main研究文件，再清理master。使用独立临时Git index构建main的合并树，避免切换分支覆盖本地被忽略文件。

处理中的范围：保留src、scripts/environment、model_build、train、evaluation及其必要资源/requirements和README；研究TODO、方法文档、tests/fixtures、集中smoke及升级工具进入main。旧CLUE公共实现将直接收拢到full-v3，保持任务名称、Prompt/抽取、预算和评分语义。

## 实施结果

- main首先本地合并最新master，并保留既有研究树。新增/刷新389份研究源码、文档、小型配置/夹具及论文必要图资源，恢复20份在master被删除的历史记录；数据、模型、环境、原始运行包、编译论文输出和Token文件未提交。重叠研究文档做三方合并，不覆盖main独有修改。
- master本地提交 `43e4055`，跟踪文件194→140：移出59个非主线文件，新增5个full-v3必要公共实现。当前根目录跟踪内容仅.gitignore、README、requirements、scripts、src；物理存在的被忽略研究/数据目录不搬动。
- 评估只保留HF，删除vLLM构建/调用及其CUDA wheel组合选择；评估安装器改用已有Torch-last选择逻辑，Python3.12和国内镜像、驱动渠道自动选择保持。
- CLUE只保留full-v3，展开9项配置并收拢公共实现；任务名、数据选择、Prompt、标签、答案抽取、预算及评分保持。去掉代码/资源摘要等独立研究采集，不依赖旧CLUE目录；原始预测、生成配置与正常指标产物保留。
- 必要模型/词表校验、EOS/LoRA/生成/FP32 Cache验收保留；Shared等通用加载结构不破坏既有checkpoint加载，独立构建/升级与研究入口只在main。构建后独立数值验证显式FP32，不改变保存模型精度。
- Embedding旧迁移包装器移出后，两处实际导入改为canonical实现，迁移数学及权重算法不变。未改训练学习率、batch、预算或停止/异常质量阈值。
- README重写为标准全流程说明，清除已迁出的入口链接；保留环境/成品数据/压缩包解压/模型路径/三路线训练/参数/续训/评估/补评分说明。未新建common/facade安装器。

## 验证

- 9个CLUE YAML完全展开后，与清理前full-v3配置逐项相等。保留的Prompt/映射/抽取/CHID/评分函数AST与原实现相同。
- 对本地Base/级联12份已完成通用Benchmark结果，新的table_metrics逐字典复算一致。
- Python3.12语法与项目内导入目标、23个Shell入口语法、全部保留Markdown文件链接通过。
- 已保存在main的测试从临时源码快照加载，对精简master运行28项：27通过，1项完整ChERRANT集成因本地缺依赖跳过；覆盖CSC预测/补评分、长对齐、FP32验收生命周期、合并发布、HF生成记录与复用。
- main保全源码快照另跑CSC/验收/合并23项：22通过，同一ChERRANT集成跳过。真实权重、GPU、完整benchmark和依赖安装没有重新执行，不把源码检查当作实卡验收。

最终main整合master提交历史，同时保留研究扩展；当前checkout保持master，不推送远端。main分支的.gitignore改为仅排除运行/大型产物和环境，允许研究源码、文档与必要论文资源继续维护。
