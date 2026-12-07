# P0-06：五个Base后端分歧点的同卡数值对照

**学校v1已完成：[分析](analysis/v1/report.md)、[独立原始向量审计](analysis/v1/audit.json)。** 同卡/当前权重身份/五个共同前缀通过核对，但两后端逐Token选择仍5/5不同；HF完整Cache Off/On向量五例bit相同，不能将整个差异归于Cache布尔开关。当前五例收集可收尾，未建立完整后端等价性；建议主结果统一HF，剩余LL/批量等单列。下方命令保留修复与复现用途，当前不用重复本组生成。

其后用户已决定并完成[HF主后端策略](../../Checkpoint/2026-11-30-p0-06-hf-primary.md)：默认与auto均HF，显式vLLM为补充，旧实验入口仍保留复现。本目录的数值探针直接测两后端，不因正式默认改变而删掉vLLM路径；无需再跑五例确认同一结论。

**v0历史失败与续跑方式：** prepare/HF已完成，vLLM初始化因FlashInfer找不到`ninja`而失败。[分析与修复](analysis/v0/report.md)。PATH、模型前编译预检和续跑已在v1实际通过，原v0保留。下面复现命令要求同步`run.sh/run.py/common.py/worker.py`四个更新文件并保留学校v0/hf/*.pt：

```bash
GPU=1 bash experiment/p0_06_backend/run.sh \
  --resume-from experiment/p0_06_backend/runs/v0
```

该命令从原identity读取模型路径；同GPU/权重SHA/包版本/关键forward代码及向量检查通过后，在新vN保留HF旧结果，**不重复HF前向**，只执行environment、vLLM、verify。新向量为可直接同步的无pickle原始FP32`.npy`，兼容读取旧`.pt`，不会改SFTP配置或覆盖旧run。缺原向量或身份变化则拒绝复用。[修复检查](verification/resume/checks.log)。

当前按用户授权推进这一项；P0-05的GPU/全量继续等待级联权重。这里只用同一旧Base作后端数值载体，不训练、不做模型质量排名、不加载Shared/级联模型。产物只保留run目录，不自动打包。

## 学校执行

首次运行时同步整个`experiment/p0_06_backend/`工具和原冻结`cases.jsonl`/`provenance.json`；该目录被Git忽略，不能只git pull。复用此前学校已有`experiment/p0_01_generation/records.py`、`worker.py`及公共`load_model`/`dev_check.forward`，不需要再下载Benchmark数据或模型。续跑按上面的四文件同步，不把本地缺pt的不完整v0覆盖到学校。

在学校仓库根目录执行：

```bash
GPU=1 bash experiment/p0_06_backend/run.sh \
  --model /mnt/disk4t/heyuxuan/work/CC-LLM/outputs/train/Qwen3-1.7B-Base-INS/benchmark-checkpoint-1641
```

`GPU`替换为空闲卡；默认`.venv/evaluation/bin/python`，可显式`PYTHON_CMD=/你的环境/python`。必须传完整checkpoint子目录，不是训练父目录。脚本针对学校记录的vLLM0.33.0，版本不符先失败留档，不自动安装/升级或换API。准备阶段核对Base的架构/词表/EOS配置和Tokenizer能否逐ID还原五条原Prompt。

冷启动按environment→prepare→HF→vLLM→verify分进程顺序运行，同一卡上不同时驻留两个后端。environment先查Ninja可执行和已安装FlashInfer采样模块构建/加载，缺依赖早于模型加载失败，不自动安装或切换采样后端。开始与结束读取完整权重做SHA256，中间核对元数据/文件stat；这两次磁盘读取是身份验证成本，不会把历史缺失的权重哈希补认为已知。vLLM保留安装版本默认attention/图执行和显存比例，可按需显式传`--gpu-memory-utilization`，没有自动降配置重试。

结束或失败后，同步末尾打印的整个`experiment/p0_06_backend/runs/vN/`目录到本地，再分析；不生成tar/zip，也不需要下载权重。

## 实际测量

每个样本使用同一个固定的“Prompt + 首处分歧前共同Token前缀”：

1. HF完整前缀、Cache Off；HF相同完整前缀、Cache On；HF先预填原Prompt，再逐Token强制输入共同前缀、Cache On。检查每一步KV长度，并保存三路完整LM-head向量。
2. vLLM完整共同前缀，只查询一个greedy下一Token和完整raw logits。这是prefill路径，不能直接叫作历史decode复现。
3. vLLM从原Prompt自然greedy到历史分歧位置，只返回两个历史候选与实际选中Token的分数。最多159个Token/例，合计335个，加五个单步查询共340个；不是新的全量生成质量实验。

第3路不是teacher-forcing：若实际共同前缀已提前改变，记录不对齐并排除其与HF固定端点的分数差比较，绝不把不同上下文混比。完整前缀的第2路仍有独立的固定条件分数。当前没有启用需要额外runner切换的强制trace replay。

全部数值查询用greedy/seed42/单请求、无惩罚；显式忽略EOS和字符串提前终止以完成固定长度查询，不改变EOS分数，也不据此验收EOS停止行为。显式关闭的是**跨请求prefix caching**来隔离请求，不是关闭序列内的KV decode cache。其他引擎优化保留安装版本默认，实际配置写入engine.json；该受控设置不冒称与历史未完整记录的所有引擎设置一致。

vLLM用`raw_logits`，不是默认logprob解释。虽然返回对象字段仍叫`logprob`，工具将它作为原始logit：完整向量用FP32全词表log_softmax生成概率/Top20/严格排名；短decode只有tracked原始分数与间隔，不伪造其归一化概率。缺任一候选或完整词表会明确失败。[0.33 ModelConfig原始分数模式](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/config/model.py)、[SamplingParams接口](https://docs.vllm.ai/en/v0.33.0/api/vllm/sampling_params/)。固定版本来源和SHA见[sources](sources/vllm-0.33.0/manifest.json)。

## 结果与验收边界

`summary.md/json`并列给五例的各路选择、旧分歧两Token分数/排名/间隔、全词表logprob最大/RMS差及有限支持是否一致。`hf/*.npy`、`vllm/*.npy`保留原始FP32向量，scores.jsonl保留顺序、输入IDs、cache长度、实际生成前缀和tracked分数；identity.json是当前权重哈希，runtime/engine记录实际依赖、GPU选择/可取得的UUID和执行设置。旧pt由兼容读取器以weights_only方式读取；npy使用allow_pickle=False且不压缩run。

`complete`仅表示阶段/记录与身份检查齐全，**不表示后端分数相同**。不为确认一致而放宽容差，不把prefill等价扩展到decode等价。无法重现历史Token时先看当前分数及身份/路径差异；历史P0-01缺少权重内容哈希，不能证明当前权重与当时字节相同。

本轮不涵盖完整候选LL排序、批量/Padding、PGCA或级联Cache、全套EOS与全量Benchmark的后端验收。只完成五例收集后再按证据决定下一步。

本地检查：

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /你的测试环境/python -B -m experiment.p0_06_backend.checks
```

测试中只在测试内部替换官方尺寸约束和vLLM接口；生产CLI没有小模型绕过选项。实际HF小模型与vLLM替身证明的范围不同，不能当真实双后端通过。[日志](verification/checks.log)、[环境](verification/environment.json)、[实施记录](../../Checkpoint/2026-11-30-p0-06-backend-probe.md)。

v0修复后10项检查8.342秒通过，覆盖旧pt无损转存、源记录不变、缺向量拒绝、续跑仅三阶段/PATH、Ninja与模块构建预检及原数值接口守卫；真实CUDA构建仍待学校执行。[最新日志](verification/resume/checks.log)、[修复范围](verification/resume/environment.json)。

## 已冻结的历史样本

> P0-03新证据：Base SQuAD/0在相同冻结前缀上，HF无Cache/Cache的argmax分别为576/20317，恰与原vLLM/HF分歧相同；无Cache生成的完整256 Token也与原vLLM一致。这是路径关联线索，不表示vLLM内部关闭Cache，也不说明其他四例同根因。见 [P0-03报告](../p0_03_eos/analysis/v0/report.md)。

来源是P0-01 Base-vLLM A/v2与原生HF B/v0。两边都为greedy、输入IDs相同；A/v2 engine/request seed=42。保留两次运行的GPU/依赖差异，不把相同模型路径当作权重内容身份。

| 样本 | 首处分歧下标，从0计 | vLLM Token | HF Token |
|---|---:|---:|---:|
| GSM8K/19 | 44 | 7941 | 1249 |
| CMRC2018/1 | 29 | 100853 | 117975 |
| SQuAD v2/0 | 2 | 576 | 20317 |
| SQuAD v2/3 | 97 | 807 | 862 |
| SQuAD v2/6 | 158 | 2337 | 304 |

[cases.jsonl](cases.jsonl) 包含完整Prompt及IDs、共同生成前缀、`teacher_forced_prefix_ids`、两路下一Token、原始生成IDs、有效配置和源文件行号。[provenance.json](provenance.json) 保留依赖/GPU、模型元数据和vLLM模型参数。

后续应将同一份 `teacher_forced_prefix_ids` 分别送入HF/vLLM前向，比较全词表或Top-K logits和两个分歧Token的概率差，避免先各自生成后再对不同上下文打分。此前运行使用不同物理卡；正式对照应记录同卡/数值路径、Cache、Padding/批量等条件。

冻结脚本为 [P0-03 build_inputs.py](../p0_03_eos/build_inputs.py)，明确取A/v2和B/v0，不自动换用最新版本；若冻结文件内容不同会拒绝覆盖。更换模型、Tokenizer或来源应显式另存新版本，不改写这五例。
