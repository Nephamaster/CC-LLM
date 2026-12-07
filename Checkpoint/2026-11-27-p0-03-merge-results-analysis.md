# P0-03 LoRA合并/发布对照：学校v0分析

基线 `master / 1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05`；保留原有 `.gitignore`、`command.md` 改动。本轮只分析已下载结果，不训练、不修改产品代码/权重/环境、不访问远端。服务器Git身份缺失，不能用本地HEAD替代。

主记录：[analysis/v0/report.md](../experiment/p0_03_merge/analysis/v0/report.md)，附标准库analyze.py与audit.json。原始runs/v0不改写。

## 已证实

- 两模型×四形态8阶段complete，固定2前缀，BF16/SDPA/seed42/Cache Off；评估环境Python3.12.9 Torch2.14+cu130 Transformers5.20.2 Swift4.6.1 PEFT0.20，A6000物理GPU1。
- 原adapter392/542键全部正确加载；LoRA B非零196/196、268/271。未合并adapter在Dev/4、GSM8K/0两点即选魔龙令牌/𫟦，EOS非argmax；新鲜合并/已发布亦然。Dev/4原source首选endoftext62.38%/69.04%，不能外推完整能力或GSM8Ksource正常。
- adapter/published各2次64 Token续写，共8条无EOS、全预算。3/4对生成IDs完全一致；Shared GSM8K第10新Token分叉，107046/62001。不是先前P0-06后端五例，不替换其原件。
- 新鲜BF16合并vs published的权重非完全相等：Base196张量/24,296,360元素、Shared268张量/32,603,006元素，最大差均0.001953125；无缺/多/dtype差异。差异键恰对应LoRA目标/训练报告；Embedding和绑定LM-head与新鲜参考一致。未验证历史合并舍入路径，不能写合并通过、错误导出或差异无害。
- 四个前缀三INS形态argmax一致，但12组完整logit对照均未过旧isclose容差。adapter/pub TV约0.00056–0.00227；这个完整向量统计依据服务器summary。

## 缺口与下一步

- 下载漏全部8份logits.pt；SFTP忽略*.pt。JSON/原始IDs与权重比较报告可分析，但本地不能独立重算全词表向量。报告给出8份pt打包下载命令，不需要重跑v0。
- 原训练环境与评估环境不同，推荐现工具 `PYTHON_CMD="$PWD/.venv/train/bin/python" GPU=1 bash experiment/p0_03_merge/run.sh` 新建版本控制环境因素；只用现有依赖，不升级跑通。再核对真实trainer_state/完整Dev/选模与发布门禁记录。
- 旧Shared轻量Dev失败/full_audit=false实际只1条；本地Shared logging只到step140，Base训练报告缺失，不能据以还原最终训练。当前仓库finish实现不是历史执行证明。
- 本轮支持合并/发布差异不是症状唯一必要解释，尚未证明训练损坏，完整P0-03未闭环。BAAI级联Phase2-A属另一训练线，本轮未操作。

## 本地验证

`PYTHONDONTWRITEBYTECODE=1 python -B experiment/p0_03_merge/analysis/v0/analyze.py` 通过：8阶段元数据/输入身份、16分布选定Token概率归一化算术、8条生成输入/配置/EOS/停止、4对逐ID一致性及Shared首分歧、权重报告集合及加权聚合。完整logit向量、实际权重未在本地复算，不冒充GPU验收。README和实验索引同步当前分析入口；所有新增产物位于Git忽略目录，尚未提交。
