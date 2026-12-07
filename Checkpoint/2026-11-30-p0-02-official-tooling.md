# P0-02官方Qwen3-1.7B行为参考工具

> 后续学校v0已执行并[分析完成](2026-11-30-p0-02-official-results.md)。本页保留工具准备阶段证据；无需再按“待执行”重复补跑。

授权：用户接受上一轮建议后要求开始下一步。本轮准备运行工具和本地验证，不启动学校/BAAI任务或正式训练。用户不需要提供模型路径，学校运行时用--model自行传入。

基线master/ca0493ee5f127cc396d36d5150ea224928b9f28d；保留本轮开始已有的TODO.md状态标注改动；不换分支、不add/commit/push。experiment目录被Git忽略，工具需单独同步，保留学校runs/和模型。

交付目录：experiment/p0_02_official。冻结P0-01的9道题，保留原题、few-shot消息、任务停止串及512/64/256预算，重新按官方原生enable_thinking=False渲染；不将历史ChatML包进另一个User，不加载CC-LLM训练模板。另冻结原Base CLUE正式v0的六类分类任务各前8条，共48条/1144候选；Shared仅取指定v1同题同标签，32/48可用，不回退旧记录。CLUE仅分布诊断，协议整改仍属于P0-04/05。

独立prepare/A/B进程顺序运行：prepare记录原生Tokenizer/配置/权重stat；A为Harness-HF九题生成+CLUE候选LL；B为同IDs原生HF九题生成。两组greedy、seed42、BF16/SDPA/Cache On、batch1。HFTrace记录原始生成IDs和真实配置/停止事件，并强制核对greedy/Cache/EOS集合/beam/预算。模型元数据摘要与权重stat在进程间检查，Git版本和实际工具/公共调用者源码摘要也记录。无训练、无正式Benchmark结果或模型指针更新。

官方Qwen3-1.7B的结构、配置EOS及原生非思考前缀用于拒绝误传Base/Char/PGCA/adapter；这不是整份权重内容认证。全权重哈希未计算，来源由用户提供本地模型及可读取的HF下载commit记录限定。runner不自动下载/更换模型或安装服务器依赖。

## 本地验证

原/tmp临时环境已不存在，重建独立/tmp/cc-p002-env（未改项目/学校环境）：Py3.14.6、Torch2.15.0+cpu、Transformers5.19.0、lm_eval0.4.13、datasets5.2.0、Accelerate1.16.0、PEFT0.22.0。仅CPU HF推理，不需要Swift/vLLM。初次只安装lm_eval核心缺accelerate，随后安装其hf extra；未因此改运行工具的依赖契约。

小模型真实Harness-HF/native推理、EOS停止、候选打分、相同输入/生成IDs、模型文件不变、错尺寸/Base-like EOS拒绝、元数据改变拒绝、失败归档等检查通过。初次负例误patch共享json.loads而干扰Tokenizer解析，改为隔离目录实际修改错误EOS，未放宽生产检查。tiny结构签名只在测试准备函数中替换，生产CLI没有绕过正式模型检查的参数。模型自然偏向EOS，无forced_eos来伪造停止。

官方真实Tokenizer/配置独立下载于/tmp（无模型权重），commit70d244cc86ccca08cf5af4e1e306ecf908b1ad5e；57个原生模板Prompt与文本重编码IDs全部相同，最长1012 Token，低于本轮8192上下文边界。[验证结果](../experiment/p0_02_official/verification/official-tokenizer.json)。此检查不证明真实1.7B模型生成或GPU已通过。

最终6项检查通过17.599秒：[测试日志](../experiment/p0_02_official/verification/checks.log)、[实际依赖](../experiment/p0_02_official/verification/environment.json)。其中Harness/native与候选LL使用真实CPU模型和框架；1.7B身份签名仅在toy准备夹具中替换，不是官方权重验收。缺失模型负例真实运行worker子进程，确认prepare失败、A/B阻断且归档，不隐式换模型或回退。

主/worker CLI帮助、shell语法、所有新增Python AST、57条固定输入/1144候选计数、冻结输入SHA256及本地链接、git diff --check通过；实验包和相关公共评估目录无新增__pycache__。冻结输入SHA256为7e09f2437ef0475f928f4f6fd30a67accb4493f7ae75144b9b051f910bc622f1；原case/正式评估记录不修改。

学校运行命令见[README](../experiment/p0_02_official/README.md)；只需同步工具、通过--model传官方模型路径运行、下载单个新vN.tar.gz。用户已说明路径自行传参，不需提供给助手。本轮P0-02为“工具准备完成，实际学校结果待执行/分析”，不是任务验收完成。
