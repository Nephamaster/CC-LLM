# 学校v0：数据预检失败及兼容修复

**结论：三个模型尚未启动，本次没有评测成绩。** `data-check`加载AFQMC时，datasets 4.8.4读取了包含train/test/validation的仓库元数据；实际按配置只构建validation，因此在4316条数据生成后抛出`ExpectedMoreSplitsError: {'test', 'train'}`。这是新增单划分加载路径的兼容性遗漏，不是标签映射或模型推理失败。

## 证据与影响

- [学校summary](../../runs/v0/summary.json)只有data-check/returncode=1；[日志](../../runs/v0/data-check.log)显示最终异常栈位于`datasets.builder.verify_splits`。
- [学校环境](../../runs/v0/environment.json)：Python3.12.9、datasets4.8.4、lm_eval0.4.13、Transformers5.20.2、Torch2.14.0+cu130、Swift4.6.1、NLTK3.10.4。
- 日志还有HF镜像对`dataset_infos.json`的429限流及重试，这是前置下载延迟；最终终止原因是划分校验。未发生GPU推理，尚不能判断三模型的新协议表现。
- 原始v0记录保持不变。此前本地完整数据测试使用datasets5.2.0，未覆盖学校这一版本的元数据行为；本次在隔离目录安装4.8.4后，原加载调用复现了完全相同的划分异常：[本地复现](../../verification/compat_datasets484/before.log)。

## 修复

full-v2改为从原`clue/clue@28178267a609dd08bdc703dd6c931dfc2c2f4431`读取每任务唯一的validation Parquet，交给通用Parquet加载器。保留文件自带的ClassLabel特征、标准构建校验以及项目的行数/语义顺序/CHID组与空位/C3选项数守卫；没有关闭verification或下载额外train/test。HF固定commit原始文件缓存优先复用，减少重复元数据访问；缺文件仍需正常下载，不保证外部限流消失。manifest新增加载器源码摘要。

只改full-v2加载器接线和相关回归，Prompt、数据版本、评分、生成配置、模型和legacy/core定义均保持。基线为master/822d17d，修复尚未提交。

## 验证边界

- datasets4.8.4：真实九任务完整validation预检通过，[日志](../../verification/compat_datasets484/data-check-4.8.4.log)；15项生产回归通过10.297秒，[日志](../../verification/compat_datasets484/checks-4.8.4.log)。含真实Harness/HF CPU BF16小模型九任务生成与CHID候选打分，数据夹具不代替实际权重验收。
- datasets5.2.0的同组数据预检和回归结果、依赖与数据一致性记录见[兼容验证环境](../../verification/compat_datasets484/environment.json)。
- 本地使用Python3.14.6/CPU Torch/Transformers5.19，并非学校环境完整复刻；学校GPU三模型仍须重跑。

## 用户下一步

将最新`scripts/evaluation/lmeh/`同步到学校，沿用之前三模型路径和原命令重跑。无需改模型、升级依赖或删除缓存。成功或失败后下载新`experiment/p0_05_clue_full/runs/vN.tar.gz`；现有v0保留，下次通常为v1。
