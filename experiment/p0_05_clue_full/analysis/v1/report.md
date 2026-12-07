# 学校v1：NLTK资源目录权限导致模型前预检失败

**数据加载修复已生效；本次仍没有模型预测结果。** [summary](../../runs/v1/summary.json)显示data-check返回0，official返回1。失败发生在CMRC分词资源预检、加载模型之前；Base-INS和Shared-INS未启动。

## 根因与证据

[official.log](../../runs/v1/official.log)中的NLTK3.10.4明确拒绝读取仓库`resources/nltk_data`和默认`~/nltk_data`，原因是目录对其他账号可写或属主不符合其要求。随后`punkt_tab`查找失败，CMRC预检退出。日志没有权限数值或文件stat，不能进一步确定属主与写权限中的哪一项触发，也不能据此认定资源文件缺失。

这是启动器直接把同步目录作为NLTK可信数据根的环境适配遗漏。标准NLTK检查在此正常生效；不是v0的train/test划分异常复发。学校依赖与v0相同，见[environment](../../runs/v1/environment.json)。

## 修复

仅修改实验启动器。默认每次运行将随附的四个英文Punkt纯文本文件复制到本次新建`runs/vN/nltk_data/`，逐文件校验冻结SHA256；新run和资源目录设0700、文件0600，保持共享源目录权限。NLTK照常执行原权限检查和官方分词，没有下载、近似fallback或关闭检查。只复制四个已知文件，不提取或执行资源代码。

新增metric-check阶段，在数据预检、模型加载之前检查真实NLTK分词和资源摘要，日志与资源副本一并归档；准备失败也保存summary/error和压缩包。显式`NLTK_DATA`仍优先使用，若设置为旧共享目录会继续按原规则被拒绝；使用本次默认修复路径前先`unset NLTK_DATA`。

## 验证

本地NLTK3.10.4在启用原权限检查的条件下，实际复现0777目录/0666文件被拒绝，再验证私有副本读取成功；检查复制前后的SHA、0700/0600权限、源目录未被修改。另验证资源内容变更立即失败并归档、阶段失败阻止后续模型。3项测试6.461秒通过：[日志](../../verification/nltk_permissions/checks.log)、[环境](../../verification/nltk_permissions/environment.json)。

这是本地POSIX/CPU资源与归档验证，不等于学校GPU三模型已通过。之前的datasets4.8.4修复保留，模型/Prompt/评分/生成参数未改；v0/v1原始记录保留。本轮未提交，基线master/822d17d，工作区包含上轮未提交的兼容修复。

## 你下一步

同步最新`experiment/p0_05_clue_full/run.py`到学校。执行`unset NLTK_DATA`后，用原三模型命令重跑，下载新的runs/vN.tar.gz（通常v2）。无需更改共享目录权限、安装资源或升级依赖。
