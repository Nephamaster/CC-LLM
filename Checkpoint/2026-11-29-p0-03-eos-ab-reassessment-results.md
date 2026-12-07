# 学校EOS A/B v1只读复评分析完成

用户要求分析新下载结果。范围仅解包、分析、文档；未改训练工具或正式训练代码，未启动模型推理/训练，不涉及BAAI Phase2-A。

基线：本地master/1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05；保留.gitignore/TODO.md/command.md既有dirty，无add/commit/push。学校Git身份不可用。

输入：experiment/p0_03_eos_ab/runs/v1.tar.gz，SHA256 7bc2603ea9eec71f654fc4b4fb657337a8085e847f7a3ec5e2d717f42ba66a2a。先校验所有归档成员仅在v1、无链接、无同名旧目录，再以data filter解包；v0和原包保留。

结论与证据：[当前报告](../experiment/p0_03_eos_ab/analysis/v1/report.md)、[audit](../experiment/p0_03_eos_ab/analysis/v1/audit.json)、[脚本](../experiment/p0_03_eos_ab/analysis/v1/analyze.py)。

- before/A/B complete，0更新、0新adapter、0整模型导出；冻结输入/标签/settings/生成样本与v0相同。主要前向和生成outer/base AMP及ambient autocast均false，三组全部参数冻结。
- 实际1.7B上：新裸HF对旧裸HF 6对锚点、新显式AMP对旧训练后4对锚点均逐位一致。跨精度4对仍不close。旧差异确认为AMP上下文，非本次检查到的保存丢失；原v0失败保留，v1 roundtrip通过。FP32检查复用原记录，未重导。
- 同128 Dev / 16主自由题，所有48条新生成IDs、文本、Prompt与v0一致，旧16例人工复核仍适用。B EOS104/128、停止14/16、截断/重复均2/16；参考非末端EOS0/254、空答0/16。12项门槛8过4未过，不发布B。
- 裸HF正文NLL before1.354493731、A1.356889080、B1.357852317；B比初始+.003358586、比A+.000963237。EOS NLL B.938185380，原94同行约束已解除。
- 两失败仍dev/26、42，各512 Token；正确参考末端EOS概率.942289/.946087，rank1，支持剩余内容/偏离参考后的终止泛化问题，精确训练成因未知。

验证：本地临时CPU环境执行 `PYTHONDONTWRITEBYTECODE=1 /tmp/cc-p003-closeout-env/bin/python -B -m experiment.p0_03_eos_ab.analysis.v1.analyze`，独立重算384评分加权损失/计数、48生成、14向量对和12门槛，通过。使用下载向量而非实际权重前向；adapter权重一致性以学校记录为据。本轮不重跑6项工具测试，运行工具无变化。全程-B，不生成/清理旧cache。

交付检查：分析脚本AST、6份相关文档的57个本地链接、git diff --check通过，实验包无新增__pycache__。依据原始precision_checks纠正报告中的A跨精度最大差，train/1=.25、dev/4=.34375；不将不同锚点值混用。

学校复评环境实测Py3.12.9/Torch2.11.0+cu128/TF5.19.0/Swift4.6.0/PEFT.20/Accelerate1.15，A6000物理GPU1。旧Accelerate版本未记录，不倒推。

决定：本轮可以收尾，无需用户再补精度对照或原始包。建议下一授权阶段将共享EOS行训练、统一评估、保存/合并保留接入正式General-SFT，再明确完整Base INS训练起点/预算/独立验收；当前100步救援不等价于完整SFT。未自动追加步数、调参、扩Shared或修改BAAI路线。
