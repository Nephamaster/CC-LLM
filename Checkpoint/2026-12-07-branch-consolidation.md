# master / main 收束与研究内容迁移

用户确认：master仅保留正式HF + CLUE full-v3流程；vLLM补充、旧CLUE、Shared升级、独立测试和冒烟转main。主流程内必要的构建验证、Dev验收仍保留。忽略目录中的研究源码、文档及小型必要配置也纳入main；数据、权重、环境、outputs、Token和大型结果包不提交。本地提交与合并，不推送，当前checkout保持master，不建立新worktree。

起点：master工作区干净，master相对main包含15个后续提交，main保留此前研究迁移提交。先保全最新master与main研究文件，再清理master。使用独立临时Git index构建main的合并树，避免切换分支覆盖本地被忽略文件。

处理中的范围：保留src、scripts/environment、model_build、train、evaluation及其必要资源/requirements和README；研究TODO、方法文档、tests/fixtures、集中smoke及升级工具进入main。旧CLUE公共实现将直接收拢到full-v3，保持任务名称、Prompt/抽取、预算和评分语义。

本记录将在完成后补充实际提交、文件统计、验证与未验证边界。
