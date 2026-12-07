# A/B精度上下文修复与只读复评入口

授权：用户要求实施上轮分析提出的AMP验证器修复，并复用学校已保存A/B权重复评，不重新训练。基线master/1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05，保留.gitignore/TODO.md/command.md既有改动；原run v0、模型和adapter不覆盖，无提交或BAAI操作。

交付：[A/B README](../experiment/p0_03_eos_ab/README.md)。学校使用reevaluate.sh，明确默认source-run为eos_ab/runs/v0，生成下一个runs/vN及单一tar.gz。原run.sh仍是训练入口，不能当本次复评命令。同步工具代码时保留学校runs/，那里有未下载的训练权重。

## 实现

- evaluate.py增加precision_state/bare_eval：检测外层/base的_original_forward及环境CPU/CUDA autocast；主要评估拒绝任何残留包装或autocast。低层anchors保留显式AMP诊断能力。
- train.py在Trainer.train后用accelerator.unwrap_model(... keep_fp32_wrapper=False)，记录eval_precision.json，再计算保存前logits、评分与生成。before/A/B裸HF上下文一致；verify.py也记录/检查裸上下文。
- 抽出纯candidate_gates供训练和复评共用，数值容差和12项原门槛不变，不改v0原始failed判定。
- 新reassess.py/reevaluate.sh：3个顺序子进程加载初始1641、已训A/B；全部冻结参数，重新计算相同128条Dev与同16题自由生成，0更新/0新adapter/0整模型导出。不扫描原Train，不采新样本，不重复已过的FP32临时整模型导出，不需要约8GB临时模型空间。
- A/B读取旧训练对象锚点并在加载对象上显式BF16 autocast重构AMP参照，另存裸前向、旧裸重载参照及原生锚点生成对照。旧run无eval_precision时按已知legacy AMP路径检查，保留两种对照，不择数值更小者追认；新版有declared bare元数据则按bare检查。
- 主要评分/所有新自由生成在显式AMP诊断上下文退出后经过bare_eval再次守卫；运行时记录实际Accelerate版本/包装状态/matmul精度，补齐旧证据缺口。
- 旧FP32合并/落盘结果明确以reused_from/rerun_this_time=false标注；结合新BF16对齐和原生锚点控制得出复评分项，不声称重新导出。语义验收/正式发布不自动升级。
- 新输出仅含薄冻结Dev/锚点、配置/指标/向量/新生成；optimizer_steps=0，保留原训练settings只作历史协议与门槛。缺原件会blocked/failed并打包，无训练fallback。

## 验证

沿用临时CPU环境 /tmp/cc-p003-closeout-env（Py3.14.6/Torch2.15cpu/TF5.19/Swift4.6/PEFT.20/Accelerate1.16），不修改学校依赖。最终6项检查通过75.937秒：

- 原A/B小模型各2步实际训练→清AMP→保存→重载，锚点从旧仅容差通过提升为逐位相同；断言清理前真实AMP存在，清理后outer/base均无。
- ambient autocast与未清理包装均被guard拒绝，正式unwrap可清理。
- 用同一已训小adapter构造legacy AMP锚点，删除仅fixture的新版精度标记，真实只读3子进程复评兼容旧格式；显式AMP精确重构，所有主要指标裸HF、optimizer0。
- 新v1无adapter/整模型，旧v0全部文件字节不变，源模型/原adapter不变；新自由生成而非复用旧输出。
- 原磁盘不足、缺输入、always-EOS拒绝等回归通过。
- 只读主入口/worker的CLI帮助、两个shell语法、8个模块AST、交付文档链接与git diff --check通过；本包无新增__pycache__。

最终日志：[verification/reassessment-checks.log](../experiment/p0_03_eos_ab/verification/reassessment-checks.log)。全程-B/PYTHONDONTWRITEBYTECODE，未清理既有缓存。CPU只验证方法和流程，不宣称学校1.7B复评数值已通过；v0质量门槛失败仍成立，复评不自动加步/调参/扩Shared。
