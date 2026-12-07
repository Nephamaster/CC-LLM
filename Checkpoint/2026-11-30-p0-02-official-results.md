# P0-02学校v0分析完成

用户已下载v0.tar.gz并要求分析。本轮只解包/审计/内容复核/文档更新，不改评估运行代码、不执行模型前向或服务器命令。基线master/ca0493ee5f127cc396d36d5150ea224928b9f28d；保留原TODO.md dirty，无add/commit/push。

归档仅含v0普通文件/目录，使用tar data filter解包到不存在的新v0，保留原包。SHA256 b59b942aefc22758bc0fe31551e909946f7772a83c691833664ca43f207e011f。

主报告：[analysis/v0/report.md](../experiment/p0_02_official/analysis/v0/report.md)；[独立复核](../experiment/p0_02_official/analysis/v0/analyze.py)、[audit](../experiment/p0_02_official/analysis/v0/audit.json)、[九题内容复核](../experiment/p0_02_official/analysis/v0/manual_review.json)。

- prepare/A/B全部complete；18生成/48分类记录完整。相同9题每组8 EOS、1换行停止、0预算截断/重复；配对原始生成IDs全部相同。SQuAD/6 processed_text差异仅Harness去掉末尾换行；raw IDs/text相同，不是后端分叉。
- 官方仍有内容问题：GSM8K/19错2 vs金标6；/40数值8正确但无####；CMRC1/4及SQuAD0/3过长；SQuAD6指出错误前提后转为重解释，在冒号后被换行截停，未据此宣称no-answer通过。未跑正式EM/F1或统一九题准确率。
- CLUE当前协议固定8条/任务，与金标同标签计数：AFQMC7、CMNLI2、WSC5、TNEWS0、IFLYTEK1、CSL4。官方TNEWS全news_story、CMNLI全中立、CSL全是。此现象不能单归因CC-LLM权重/PGCA，需先查协议；不是据低分直接宣判协议错误。Shared只32/48可用，不作不同总体合并比较。
- TNEWS Prompt未列英文候选含义；CMNLI未定义关系标签；CSL/2金标否但给定关键词均出现在摘要，与“是否真实属于”表述可能有语义张力。带入P0-04查官方定义，不自行改标签或为了分数改规则。CMNLI中立Token更长也胜出，不简单归因短标签；TNEWS/CSL分差明确非并列。
- 独立复算通过：57条官方原生渲染/IDs、1144候选联合编码、48个当前源码Prompt/候选/标签/argmax与分布、18个实际配置/停止/原始解码、9对生成IDs。11份工具/公共代码摘要与本地相同；四份配置/Tokenizer摘要与准备阶段官方快照相同。

学校实测Py3.12.9/Torch2.14+cu130/TF5.20.2/Swift4.6.1/lm_eval0.4.13/vLLM.33/Accelerate1.15/PEFT.20、A6000物理GPU1；三阶段一致。仅Harness-HF/native参与；学校Git和下载commit不可用、未做全权重哈希。不能借此关闭P0-06 vLLM一致性。

复核：`PYTHONDONTWRITEBYTECODE=1 /tmp/cc-p002-env/bin/python -B -m experiment.p0_02_official.analysis.v0.analyze --tokenizer /tmp/cc-p002-official-tokenizer`。只本地Tokenizer/JSON计算，无权重/损失重演，未重新跑工具单测或学校模型。

决定：P0-02标已完成（本轮固定参考），不要求用户再次补跑。下一步P0-04确认九项CLUE的官方/成熟LLM协议与当前实现差异，形成有出处的方案后再P0-05；修复版INS实卡质量与P0-06仍待完成，本轮不启动。BAAI路线未操作。

交付检查：分析脚本AST、6份相关文档57个本地链接、9题复核覆盖、26个TODO主任务保留及git diff --check通过，p0_02_official无新增__pycache__。本轮Git可见改动仍仅TODO.md（包含原先未提交的进度标注），其余记录按既有experiment/Checkpoint忽略规则保存。
