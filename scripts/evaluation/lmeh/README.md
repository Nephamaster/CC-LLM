# 通用Benchmark（HF）

使用已安装的lm-evaluation-harness，不依赖其源码checkout或editable安装。评估器与任务配置均由本仓库管理，默认通过HF镜像获取数据。

```bash
CUDA_VISIBLE_DEVICES=0 \
MODEL=/absolute/path/to/merged-ins-model MODEL_NAME=模型名称 \
BENCHMARK=all BATCH_SIZE=1 \
bash scripts/evaluation/lmeh/run.sh
```

## 任务与协议

| BENCHMARK | 范围 | Few-shot | 主指标 |
|---|---|---:|---|
| mmlu | 57学科 | 5 | accuracy |
| arc | 仅ARC-Challenge | 0 | acc_norm |
| gsm8k | Test | 5 | strict-match exact match |
| squadv2 | Validation | 0 | F1，table_metrics归一化到0..1 |
| cmmlu | 67学科 | 5 | accuracy |
| clue | full-v3九任务公开Dev | 0 | 逐任务acc/CMRC EM；另存CMRC F1 |

CLUE固定batch1，任务名clue_v3_*，输出目录clue_v3。full-v3配置与公共实现已自包含，不依赖旧协议目录；Prompt、答案抽取、CMNLI 512 Token预算、其余生成任务128预算、CHID十候选组内greedy匹配及评分语义保持原正式协议。原始CLUE validation不换成FewCLUE，启动时核对各任务行数、标签与分组结构。不是当前官方CLUE总榜协议，也不提供伪造总分。

只运行单项时可替换BENCHMARK；多个用逗号分隔。包含CLUE时使用instruct模式及batch1，其他任务单独运行可增大batch。默认读取模型保存的Swift非思考训练模板，核对Prompt IDs。原始Base/CPT对照可用EVAL_MODE=base，但不与指令模型的Chat协议成绩混填；CLUE full-v3需要指令模型。

所有生成greedy、seed42，保留KV Cache；不通过修改重复惩罚或清理异常输出追认模型效果。上下文不足时拒绝截断题目或few-shot，可调整MAX_LENGTH。

## 环境与资源

```bash
bash scripts/environment/evaluation.sh
```

默认解释器.venv/evaluation/bin/python；HF_ENDPOINT默认为https://hf-mirror.com，HF_TOKEN通过环境变量传入。无需手工离线下载通用数据；CMMLU使用官方ZIP的CSV内容，避免执行旧数据脚本。

CMRC官方中英混合分词需要NLTK punkt_tab（旧NLTK为punkt）。可在有网络的机器准备官方包，上传后解压：

```bash
mkdir -p .venv/evaluation/nltk_data/tokenizers
unzip -o punkt_tab.zip -d .venv/evaluation/nltk_data/tokenizers
export NLTK_DATA="$PWD/.venv/evaluation/nltk_data"
```

缺少资源会在加载模型前失败，不改用近似分词。

## 阶段与产物

STAGE=inspect只检查任务配置，STAGE=check加载并核对数据，STAGE=run执行完整评估。LIMIT只用于有限样本排查，不能作为全量成绩。

结果位于output/current/evaluation/<任务>/<MODEL_NAME>/[RUN_NAME/]vN，重复运行自动递增版本。保存manifest、results、table_metrics、逐题samples和实际generation_config；Chat模式另存少量渲染Prompt作模板核对，CHID保存按空预测。模型分数以samples/results为准，不能仅凭chat_prompts样本推断全量表现。

独立回归、旧CLUE协议、native模板对照和vLLM补充评估保留在main。
