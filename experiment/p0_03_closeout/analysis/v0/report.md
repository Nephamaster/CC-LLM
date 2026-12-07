# P0-03收尾：发布与损失核对通过，INS终止行为未通过

分析日期：2026-11-28。本轮约定的收尾检查已完成，12/12阶段complete，无需再下载文件或补跑这批实验。保留原始 [v0.tar.gz](../../runs/v0.tar.gz) 和解出的 [v0](../../runs/v0/summary.md)；本地仅分析，未运行新模型、修改训练或启动重训。

> 后续另行授权的[EOS权重行/梯度专项](../../../p0_03_token_rows/analysis/v0/report.md)已完成：直接确认im_end/im_start行相同且被冻结，形成结构性选择约束；新增共享EOS行参数梯度可达。下文“实际权重行是否相同未知”是本轮当时的证据状态，现已补齐；训练修复效果仍未验证。

**可以确定：两份发布模型的权重内容与FP32合并参考一致，重建的Swift损失也确实计入EOS；生成异常在500步未合并adapter上已经出现，FP32推理下仍存在。** 目前问题应归为本轮SFT产物的终止行为不合格，不再优先归因于漏配EOS、发布错权重、简单漏标/漏算EOS或仅评估环境变化。

**尚不能确定：为什么这套SFT没有使EOS成为稳定首选。** 已保存向量中发现“im_end与im_start等特殊Token的FP32 logit完全相同、而Embedding/LM head未训练”的明确结构线索，但没有直接读取相应权重行，不能把推测写成已证根因。本轮到此收尾，未知项明确保留，不自动追加实验。

## 1. 通过、失败与未知

| 检查项 | 结论 | 证据范围 |
|---|---|---|
| 收尾收集完整性 | 通过 | 12阶段、164评分记录、20完整末端向量、16续写齐全 |
| 发布权重内容 | 通过 | 两模型与原source+原adapter的FP32 safe_merge参考转发布存储dtype后，逐Tensor值相等，无缺/多键 |
| 当前Swift损失是否计入EOS | 通过 | 原标签与屏蔽EOS两种实际Trainer损失，均与直接shifted CE一致 |
| EOS成为贪心首选 | 未通过 | 6个adapter保存点×每模型20参考末端，共120次检查，两个结束ID均未成为argmax |
| 末端有界续写正常结束 | adapter未通过 | 12条adapter续写全部64 Token、无EOS；4条source对照都在首Token输出endoftext停止 |
| 问题仅由BF16造成 | 本次4个对照点不支持 | FP32与BF16首选Token一致，EOS概率接近，均未恢复EOS首选；全词表isclose仍为false |
| 问题只在后期/只在Dev出现 | 本次样本不支持 | 500步已异常，原Train视图参考末端也异常；早期实际消费身份仍unknown |
| 历史每个batch/梯度正确 | 未证实 | 本次是重建的单设备eval损失，不重放历史DDP反向或数据顺序 |
| 特殊Token权重行是否相同 | 未证实、有直接输出线索 | FP32两个前缀中固定95/23个Token与EOS logit相同，权重行未直接读取 |

“核查完成”与“模型验收通过”分开：本轮核查结束，当前Base-INS/Shared-INS不能标作已通过完整生成验收的正式INS。历史Benchmark结果保留诊断用途；不能把所有CMMLU/CLUE候选打分退化都解释成EOS问题，也不能据共同异常归咎PGCA架构。

## 2. 500步已出现症状，并非EOS完全没有被学习

固定原Train/Dev视图各10条，排除先前确认不完整的Dev/3；Dev/4前缀与此前冻结IDs完全相同。Base训练集正文目标4808、EOS10，Dev正文5633、EOS10；Shared分别6437/10与7486/10。以下EOS NLL按这10个EOS目标的总NLL/目标数计算，不对句子均值再平均。[1][2]

| 模型/状态 | Train EOS NLL | Dev EOS NLL | 20个末端中im_end或endoftext成为首选 |
|---|---:|---:|---:|
| Base原source | 24.8915 | 24.9964 | 15/20，均为原生endoftext |
| Base500 | 8.7325 | 9.7000 | 0/20 |
| Base1000 | 8.8242 | 9.7241 | 0/20 |
| Base1500 | 8.7582 | 9.6370 | 0/20 |
| Base1641 | 8.6720 | 9.6056 | 0/20 |
| Shared原source | 24.9841 | 25.8341 | 14/20，均为原生endoftext |
| Shared500 | 8.2728 | 9.2806 | 0/20 |
| Shared1000 | 8.4523 | 9.4348 | 0/20 |

EOS NLL从约25降到8–10，表明im_end概率有显著提高，不能说“完全没学EOS”。但提高后仍不足以被贪心选择，原来的endoftext首选也在这些adapter末端消失。500之后未观察到终止能力恢复，不能据此认定换成500步就能解决。

这120次是同批参考跨checkpoint的重复测量，不是120个独立随机样本；前10条定向视图也不是全量质量率。Train只确认原视图成员身份，尤其500步是否已见这些样本仍未知，因此不能据此宣布Train过拟合或准确定位0–500步内的起始步数。原source也使用同一INS风格输入，非各自原生协议的完整能力评测。

旧长Dev index0的500步输出没有两种标记，曾不足以判断起点。本次使用完整参考末端，Base500的Dev/4实际首选并生成“魔龙令牌”，Shared500的Train/1实际首选并生成“𫟦”；所以现在可以把症状确认到**不晚于保存的500步**，不再重复旧长答案截断实验。[2]

## 3. 损失计算确实包含EOS，平均loss不足以验收终止行为

当前Base1641和Shared1000，真实Swift Trainer对同一批Train/1、Dev/4计算eval loss；两例共1047个正文目标、2个EOS目标，改变EOS标签时正文NLL不变。[3]

| 当前模型 | 原labels Swift loss | 屏蔽EOS后Swift loss | 与直接逐TokenCE |
|---|---:|---:|---|
| Base1641 | 0.650156 | 0.636484 | 两者均一致 |
| Shared1000 | 0.663452 | 0.650225 | 两者均一致 |

按各自有效目标数还原的loss总和差，与两个EOS的NLL总和相符：Base约15.61445，Shared约15.17588。这不是单看labels中有EOS，而是当前实际损失路径中EOS项确实影响了数值。不能再优先沿“EOS全部被mask或损失函数完全忽略EOS”解释。

这批中EOS仅2/1049个目标，整体loss有限/下降不能替代终止质量。该计数也不是已证“低占比造成全部问题”的因果贡献率。检查采用原loss相关设置、无label smoothing/自定义loss/DFT/channel loss/logits裁剪，单设备eval前向；不证明历史训练态dropout、梯度、优化器和DDP归约逐次均正确。

## 4. 发布权重差异已由FP32参考消解

| 模型 | 比较序列化Tensor | 比较元素 | 转发布dtype后不同Tensor / 最大差 |
|---|---:|---:|---:|
| Base | 310 | 1,720,574,976 | 0 / 0 |
| Shared | 448 | 1,884,813,402 | 0 / 0 |

均无missing/unexpected键，省略的lm_head是Embedding绑定别名。`all_equal_after_storage_cast=true`；`values_and_dtypes_equal=false`是参考FP32与发布存储dtype不同，不是仍有数值不一致。[4]

因此，在当前原source/adapter内容与比较路径下，published不是“未知来源的另一份权重”，其存储值能由FP32合并参考完整复现。此前BF16新鲜合并出现196/268个不同Tensor，应结合此参考理解为合并精度路径差异，不能继续拿它当错误导出的证据。这里复现的是当前值，不补造历史实际使用哪条导出命令/环境的来源证明。

## 5. FP32不恢复EOS；BF16的排名受大量并列影响

FP32只检查同一Train/1与Dev/4，不是完整10+10评分。服务器summary把precision两例与BF16二十例同表显示，**不能把它们的正文/EOS均值直接横比成精度收益**。下面逐同前缀比较：[5]

| 当前adapter / 前缀 | BF16 EOS概率 | FP32 EOS概率 | 两者首选 |
|---|---:|---:|---|
| Base Train/1 | 0.04024% | 0.04017% | 具有战士，ID117975 |
| Base Dev/4 | 0.04108% | 0.04108% | 魔龙令牌，ID115984 |
| Shared Train/1 | 0.05017% | 0.05027% | 𫟦，ID107046 |
| Shared Dev/4 | 0.05110% | 0.05123% | 𫟦，ID107046 |

这4组BF16/FP32全词表isclose均false，但argmax相同、EOS概率接近；不能写成精度数值完全一致，也没有FP32恢复终止的证据。FP32只测下一Token/损失，不冒称执行了新的FP32自由生成。

BF16下EOS logit与很多Token并列。例如Base当前两点各有2233个Token等于EOS logit；FP32缩小到95个。Base Dev/4严格rank从21变成2155，概率却仍约0.04108%，所以不能用rank变大夸大EOS概率变化。topk对并列值的排序也未必把首索引argmax放第一：Base500 Dev/4的top_k第一文字是另一个并列Token，但原始argmax ID与实际生成都是115984。本文以完整向量argmax和原始生成ID判定，不误用top_k[0]的文字。[2][5]

两条诊断点的“完整参考内部EOS位置”与“只输入EOS前缀”的比较，BF16/F32共20组均通过原各dtype容差、argmax相同。本批没有发现这两种路径足以解释当前症状的差异；它不是对所有PGCA因果性、Cache或后端的全局证明。

## 6. 具体机制线索：特殊Token输出区分与冻结的输出层

完整FP32向量中，Base两个前缀的EOS等logit集合完全相同，都是95个Token；Shared两个前缀也有同一23个。两组都包含im_start、im_end及多个工具/视觉特殊Token。它不是只在BF16粗量化中出现的并列。[2]

原SFT报告显示Embedding/lm_head均不在可训练参数集合中，modules_to_save为空；config保存tie_word_embeddings=true。发布权重与原source加LoRA参考一致，支持这些行没有在INS导出时被额外替换。[4][6]

**已观测事实是输出logit在这些前缀上完全相同；“这些权重行本来相同且被一起冻结”仍是优先机制假设，不能从两个内积观测反推出行向量必然相同。** 如果后续修复任务查实EOS与更小ID的im_start输出行相同且保持冻结，则仅通过主干LoRA抬高这组分数，不能让greedy单独选择im_end；这将是可具体修复的约束。当前不据此宣布全局不可学习，不擅自修改特殊Token/Embedding/LM head训练范围。

## 7. 收尾决定

1. **本轮P0-03核查和收尾结束；模型生成验收不通过，精确机制保留未知。** 不再自动追加诊断、索取文件或重复原实验。你现在无需操作。
2. **不建议按原配置重训General-SFT，也不建议仅补齐Shared剩余步数。** 500步已有症状，Base完整epoch也不合格；当前没有证据证明这样可以解决。
3. 后续如单独授权SFT修复，应优先围绕特殊Token输出区分/可训练范围及独立EOS、生成验收选模设计小规模验证；具体修改与训练不属于本次已执行内容。总Dev loss不能单独作为通过门槛。
4. 既有Cache数值不一致、五个HF/vLLM分歧保留到独立P0-06；CLUE协议与官方Qwen参考也仍是各自任务，不再临时加入P0-03。BAAI侧级联训练不受本轮旧INS结论直接验收。

## 证据与独立复核

- [1] [原始summary](../../runs/v0/summary.md)、各模型samples/spec/preflight；真实环境Python3.12.9、Torch2.11.0+cu128、Transformers5.19.0、Swift4.6.0、PEFT0.20.0、RTX A6000物理GPU1，BF16/SDPA/seed42/Cache Off。服务器Git身份null。
- [2] [audit.json](audit.json)、[复核脚本](analyze.py)。本地NumPy独立解码20个FloatStorage向量，共3,055,384个元素；重算4组精度指标、EOS/特殊Token并列、原始生成身份与停止。160份BF16加4份FP32评分记录独立核对计数/加权聚合，单EOS NLL与CPU记录log-prob最大差2.8611e-5，符合原标量loss容差1e-5+1e-5×绝对值；未改变worker的logit容差。
- [3] [Base loss_check](../../runs/v0/base/step-1641/loss_check.json)、[Shared loss_check](../../runs/v0/shared/step-1000/loss_check.json)。完整序列logits没有下载，本地核对已保存CE计数/聚合及屏蔽关系，不冒称重算全序列模型前向。
- [4] [Base FP32 merge](../../runs/v0/base/merge-fp32/published_tensors.json)、[Shared FP32 merge](../../runs/v0/shared/merge-fp32/published_tensors.json)。逐权重值对照在学校执行，本地复核报告，未重读3.6B权重元素。
- [5] [Base精度对照](../../runs/v0/base/precision-fp32/precision_comparison.json)、[Shared精度对照](../../runs/v0/shared/precision-fp32/precision_comparison.json)及对应完整logits.pt。
- [6] [Base SFT可训练集合](../../../../outputs/train/Qwen3-1.7B-Base-INS/adapters/v0-20261125-151151/sft_report.json)、[Shared集合](../../../../outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT-INS/adapters/v1-20261124-195245/sft_report.json)；历史训练进度与轻量Dev边界见[原run分析](../../../p0_03_merge/analysis/v2/report.md)。

复核：`PYTHONDONTWRITEBYTECODE=1 python -B -m experiment.p0_03_closeout.analysis.v0.analyze`。所有实现的完整性、计数、身份、概率、精度和停止断言通过；原始压缩包/运行文件未改写，资料核查通过不等同于模型质量通过。
