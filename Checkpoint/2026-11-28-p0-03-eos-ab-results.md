# Base EOS A/B：方向有效，验收未过；AMP验证器问题

本地master/1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05，保留.gitignore/TODO.md/command.md既有修改。分析下载的eos_ab/runs/v0.tar.gz，确认76项均为v0内常规文件/目录且无上级路径后解到新目录，原包保留。未重跑学校训练或修改实际模型/运行代码。

主报告：[analysis/v0/report.md](../experiment/p0_03_eos_ab/analysis/v0/report.md)，附audit、16例manual_review、CPU AMP复现代码/JSON。原summary失败门槛保留。

## 结果

- A/B同100更新、800次同序同标签曝光、235184目标，初始bit一致；A17,432,576参数，B+2048。Train1024从1315行筛出，Dev128排前11+43长例。
- 初始/A/B末端EOS首选0/128、0/128、104/128；自由停止0/16、0/16、14/16；截断16/16、16/16、2/16；重复12/16、14/16、2/16。负参考前缀0/254，空答0/16。B EOS NLL.93637突破旧ln94=4.543约束，A8.48594，支持干预有效。
- B有效EOS与im_start分离L2 .1396393，max .0040283，A仍0。正文NLL A1.357299/B1.358084，差.000785不是全面内容保持证明；初始1.354494与最终teacher上下文不同，不做纯训练归因。
- 两自由失败dev26成语/42僧伽罗语仍错误循环；正确参考末端EOS已rank1，概率.94093/.94553，剩余不等于未解除行约束，也不能说加步就好。
- 16例人工全部读过。停止但有参考不符/不答：19 ABCDvsABC；20初始是、A/B否（共有续训变化）；23问题回声；27三版均额外33.6舍入34；32三版洲名错。31/35数学30/100保持，44 no保持，去除尾缀；不造全任务统一准确率。拒绝样本不复制不适当请求详情。

## 保存与AMP问题

- adapter A392/B393键值精确一致，B EOS状态保留；FP32 merge4组通过1e-4，native磁盘重载4组bit一致，8组锚点生成比较exact，EOS值/绑定保留。
- roundtrip总False由4组BF16训练对象vs裸HF数值失败驱动（max .25–.34375），argmax及生成相同，不等于保存损坏。
- 本版train.py在Trainer.train后直接evaluate/anchors，未清理Accelerate AMP forward包装；verify为裸HF。PEFT.generate经base_model路径，不等同该外层forward比较。
- 本地合成CPU真实Swift两步复现：wrapped-vs-bare差.0009765625，wrapped==bare显式BF16autocast，unwrap keep_fp32_wrapper=False后==bare reload，均bit一致。Py3.14.6/Torch2.15cpu/Accelerate1.16/TF5.19/Swift4.6/PEFT.20。
- 学校包没Accelerate版本/包装标志，不声称逐项误差百分百由本地复现证明；实现缺陷已确认。需统一推理上下文并复评已有A/B，**不用重训100步、不用重做已通过FP32导出**。分析阶段未改运行代码。

## 决定与验证

B部分有效但未过预设90%末端/自由停止、10% length/repeat及roundtrip总门槛，不正式发布，不改门槛追认。下一步先修验证器/只评估复核，再明确训练动作，不自动加步/调参/扩Shared。

PYTHONDONTWRITEBYTECODE=1 python -B -m experiment.p0_03_eos_ab.analysis.v0.analyze通过：800同序235184预算、384记录/48生成与损失聚合、24向量独立精度统计、4组FP32磁盘bit一致、4组BF16失败原样保留、8组生成对应。

AMP复现为临时合成模型2步CPU，不保存用户原权重；源码/API与局部模型观测支持方法缺陷。原CPU小模型数值容差没显式检查包装，需后续补回归，不能松容差修。原始run、压缩包、旧报告保留，未正式发布、实际模型续训、提交或操作BAAI。
