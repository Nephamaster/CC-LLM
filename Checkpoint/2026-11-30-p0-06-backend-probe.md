# P0-06首批：五个Base分歧点的同卡数值对照

## 目标与授权

用户明确继续推进P0-06。仅固定五个P0-01来源样本，用同一Base完整权重/Tokenizer、同一卡和共同前缀比较HF/vLLM数值与选择。P0-05真实验收仍等待级联模型，不训练/评估旧Shared，不启动全量Benchmark，不自动打包。master/822d17d及已有dirty修复保留，不换分支/add/commit/push。

## 实现范围

新增experiment/p0_06_backend的run.sh/run.py/common.py/worker.py/checks.py，保留cases/provenance字节不变，输入SHA为2cc4c1ed13760807aff8e4b4353b0f19d06c9ef7a941d4945a48c022b1a747ef。prepare→hf→vllm→verify独立顺序进程，同一可见GPU，避免双后端同时驻留。准备/结束各算完整权重SHA，中间各模型阶段检查metadata摘要/权重stat；旧P0-01未记录权重SHA，不将当前身份追认历史身份。

HF每例三路：完整共同前缀Cache Off、相同完整前缀Cache On、原Prompt预填充后逐个强制输入共同生成前缀并Cache On；记录每步cache长度及完整raw LM-head向量、FP32全词表softmax/Top20、两个历史分歧候选分数和间隔。

vLLM每例两查询：完整共同前缀只取一个greedy Token和全词表raw logits；从原Prompt自然greedy到分歧点，取两个历史候选分数并记录实际前缀。后者只有共同前缀复现时才与HF固定端点比较，提前分歧不强行算误差。不采用强制输出trace replay，因为0.33文档要求V2 runner等额外执行路径，不静默切换内核/模型执行器。

已查vLLM0.33官方SamplingParams/LLM/ModelConfig/Sampler源，4份固定tag文件和SHA保存在sources/vllm-0.33.0。目标版本0.33.0与学校记录一致，使用raw_logits模式：返回字段虽名logprob，按raw logit解析；完整向量独立FP32 log_softmax，短decode只取tracked raw logits/间隔，不伪造其归一化概率。max_logprobs=-1仅单步full词表查询，避免沿335步保存全词表。

显式关跨请求prefix caching隔离相互污染，不是关序列内KV cache；greedy/seed42/无惩罚/ignore_eos=True、无字符串停止仅用于固定长度数值查询（最多159Token/例），不是完整生成或EOS行为复现。保留安装版本默认attention/图执行/显存比例，后者可显式参数指定，未强制eager或改CUDA上限。

结果完整性与数值相同分开：summary complete仅收集/身份完备，保留完整向量和分数；无依据选择容差宣布后端等价。记录GPU选择/UUID、实际engine核心配置与阶段依赖；不输出完整可能含凭据的配置/args.json。只保留runs/vN目录。

## 当前验证进度

本地仅CPU：真实小Qwen3三路HF cache前向；vLLM通过明确API替身检查参数、raw_logits解释、缺候选/缺全词表拒绝和前缀不对齐排除。另测固定输入破坏、权重同stat字节篡改/新增权重文件、模型/Tokenizer与0.33版本守卫、失败阻止后续阶段且保留目录。7项最终8.186秒通过；日志见verification/checks.log、environment.json。真实vLLM/学校GPU仍需用户运行，不将API替身结果冒称真实引擎已通过。

资料查询曾遇404的v1/engine/processor.py与旧示例路径，已改用0.33官方正确API和generate/trace_replay示例核实，没有据404添加版本fallback。首次apply_patch格式错误未应用代码，已重发正确补丁。随后补存第5份engine/arg_utils.py，核对实际LLM参数确由EngineArgs支持；只作版本API依据，不导入vendored源码替换学校包。

README、模型完整子目录命令与TODO状态已更新，CLI --help、AST、shell语法及git diff --check通过。初始6项测试通过8.399秒，增加prepare版本/身份守卫及权重inventory核对后最终7项通过，未出现测试失败。原cases/provenance SHA仍分别为2cc4c1ed…/a2b71830…，未重写冻结来源。未修改生产评测、训练或级联代码；学校只同步整个实验目录，单卡依次跑四阶段，下载结果目录即可，不自动压缩。

额外静态核对vLLM0.33的SamplingParams和EngineArgs源码：本工具全部采样/引擎额外字段均存在，记录verification/api-contract.json。这个检查只证明固定源API字段一致，不代替已安装真实包/编译内核的运行验收。

## 学校v0失败分析与续跑（同基线，既有dirty保留）

用户下载不完整任务：prepare/HF=complete，vLLM构造引擎时FlashInfer sampling JIT抛FileNotFoundError('ninja')，verify未执行，无当前vLLM分数。新run.sh缺旧P0-01已有的解释器bin PATH是明确遗漏，不能凭日志断言包未装或NVCC已齐。_sample_random是dummy预热，不是五例请求改成随机采样。完整根因见experiment/p0_06_backend/analysis/v0/report.md。

本地只审计HF JSON：完整前缀Off/On的Top20/tracked及归一化记录5/5相同；与逐Token路径4/5 argmax变化；逐Token5/5匹配历史HF。不能宣布KV内容错误或跨后端等价。安全只读SFTP的ignore字段确认*.pt被忽略，本地五个raw文件没下载；未修改含连接信息的配置。

修复仅实验工具：run.sh与子进程环境加入sys.executable的bin；新增environment预检Ninja可执行及实际FlashInfer get_sampling_module构建/加载，在大模型前暴露编译缺项，不自动改依赖或切换采样器。--resume-from在新run中验证旧HF覆盖、权重完整SHA、GPU选择、HF包版本/关键源码及向量元信息，再无损重用HF数据，仅执行environment/vLLM/verify。旧run不改写/移动，缺源向量或身份变化拒绝复用。

新raw数组用FP32 .npy、allow_pickle=False；读取兼容旧pt的weights_only=True。保存的是分数向量，不是模型、不打包run；当前SFTP会包含npy。已测旧pt→npy逐值相同、源JSON不变、缺源拒绝、续跑阶段/PATH及原数值/API守卫，共10项8.342秒通过。Ninja/FlashInfer/vLLM在本地仍用API替身，真实CUDA编译/引擎待学校。

用户只需同步run.sh/run.py/common.py/worker.py四文件，保留学校原v0及hf/*.pt，同GPU=1运行--resume-from experiment/p0_06_backend/runs/v0，通常生成v1新目录；模型路径从identity取，无需重跑HF。若预检确认缺包才安装Ninja，不升级原Torch/vLLM；CUDA缺项根据environment日志处理，不盲改CUDA_HOME。全程无训练/BAAI操作，不删除缓存或原始产物。

## 学校v1完整数据分析（本轮仅分析，不改实现）

environment/vLLM/verify实际成功；prepare/HF由v0复用。Ninja在venv/bin可见、FlashInfer0.7.2.post1构建通过；报告NVCC12.8/Torch构建CUDA13各按实际记录，没有据此归因。两路GPU UUID均83b5ef5f-9b55-cdb7-d3dc-24f0b203c46d，当前模型SHA学校前后检查成功（a3b6c431…），本地未下载3.4GB模型，不能声称本地重验权重。

本地NumPy独立复核全部10个npy、20条151936维向量：输入/score/Top20/严格rank/argmax/同分数均与记录一致，所有有限且在BF16网格。HF完整Off/On五对向量bit相同；HF full/inc 4/5变选择，vLLM prefill/decode 3/5变选择。五例vLLM自然短生成的共同前缀均对齐，最后选择5/5匹配历史vLLM；HF增量5/5匹配历史HF，两后端decode选择0/5相同。两候选gap仅0..2个BF16刻度，分数已变，不能只说不同tie-break。

独立FP64归一化与保存FP32字段最大差5.424e-6是复算精度差记录，不用容差追认后端等价。vLLM decode只取tracked和选中token，无全词表向量，不伪造其概率/完整排名。源数据/原run未改写，分析在experiment/p0_06_backend/analysis/v1，未执行新模型。

当前可确认本配置下两后端不可互换；不定位具体Attention/GEMM/Graph/Cache bug，不判断HF更正确，也不将5个预选反例当全量差异率。建议后续统一通用主评测HF、vLLM保留显式补充（CLUE已HF，其他auto仍分流）；此轮未改路由。五例收集已完成，候选LL/排序/批量/Padding/其他模型与全EOS一致性仍未验收，P0-06整体部分完成。P0-05继续等用户级联权重，不补跑旧Shared或训练。
