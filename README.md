# CC-LLM

`master` 运行标准实验：词表与模型构建 → 语义对齐 → CPT → 指令微调 → 下游微调与评估。提供 Base、Char、级联 PGCA 三条路线，评估统一使用 Hugging Face；CLUE只使用完整九任务full-v3。

| 目的 | 入口 |
|---|---|
| 运行实验 | [两机实验入口](scripts/acl2027/README.md) · [结构消融](scripts/acl2027/ablations/README.md) |
| 查结果 | [正式实验表](experiment-table.xlsx) · [基线复现与评分](BASELINE_REPRODUCTION.md) |
| 查计划 | [实验清单](docs/experiments/checklist.md) · [GPU 排程](docs/experiments/gpu-plan.md) · [实验编号与历史状态](docs/experiments/status.md) |
| 查产物 | [产物目录](output/README.md) · [本地进度表](output/current/reports/experiment-status.xlsx) |
| 查设计 | [结构图](docs/figures/) · [早期讨论](docs/history/gpt_history.md) |

`src/` 是模型实现，`scripts/` 按环境、构建、训练、评估和研究实验划分，`requirements/` 存放依赖清单。本地的 `data/`、`output/` 和 `paper/` 分别存放成品数据、实验产物和论文工作文件。研究工具、数据处理和 vLLM 补充后端在 `main`。

所有命令在仓库根目录执行。以下以Qwen3-4B-Base为例，其他受支持的Qwen3规模只需更换路径与名称；维度及默认PGCA层位从模型配置推导。当前训练使用普通DDP，每卡保存完整副本，没有预设ZeRO/FSDP，大模型需实际核对单卡显存。

## 1. 环境

需要Linux x86_64、NVIDIA驱动和Python 3.12：

```bash
export PYTHON_BIN=/absolute/path/to/python3.12
bash scripts/environment/train.sh
bash scripts/environment/evaluation.sh
```

也可让脚本查找PATH中的 `python3.12`。输出为 `.venv/train` 和 `.venv/evaluation`，不取决于当前Conda环境；不需要editable安装ms-swift/lm-evaluation-harness，也不需要它们的源码目录。

- 普通包默认使用清华PyPI镜像，Torch wheel使用南京大学CUDA镜像，Torch最后安装。
- 默认根据 `nvidia-smi` 的驱动能力和源中可用渠道选择CUDA构建，不依赖nvcc，没有固定CUDA上限。
- 可显式覆盖，例如 `TORCH_CHANNEL=cu128 bash scripts/environment/evaluation.sh`，渠道需受驱动支持。
- 离线安装设置 `WHEELHOUSE=/absolute/path/to/wheels`，提供匹配Python/平台/CUDA的完整依赖；CPU安装显式设 `ALLOW_CPU=1`。
- HF默认使用 `HF_ENDPOINT=https://hf-mirror.com`；令牌通过环境变量 `HF_TOKEN` 提供，不写入脚本或Git。

## 2. 数据与Base模型

将成品数据包解压为根目录的 `data/`：

```text
data/
├── model_build/
│   ├── hanzi/{tghz2013.txt,common_traditional.txt,structure.tsv}
│   └── unihan/Unihan.zip
├── pretrain/
│   ├── phase1/{train,validation}/*.jsonl
│   └── phase2/{train,validation}/*.jsonl
├── instruction/{train,dev}.jsonl
├── downstream/
│   ├── csc/{csc_mix_dedup,cscd_dev}.jsonl
│   ├── cgec/{train,validation}.jsonl
│   └── ancient/{train,dev}.jsonl 及同名 .metadata.jsonl
└── evaluation/
    ├── ppl/*.jsonl
    ├── csc/{cscd_test,car,cot,enc,gam,mec,new,nov}.jsonl
    ├── csc/{rSIGHAN13,rSIGHAN14,rSIGHAN15,law,med,odw}.jsonl
    ├── csc/{yacsc_with_ge,yacsc_no_ge,faspell_ocr}.jsonl
    ├── gaokao/{Data,Bench}/
    ├── cgec/{FCGEC,NaCGEC}/
    └── ancient/{c3bench,FuxiBench}/
```

Unihan可用已解压文件替代zip。LMEH 的六项通用测试通过 HF 镜像获取并缓存。扩展 CSC 和 GAOKAO-Bench 使用本地数据，仅在选择对应任务时需要。

预训练目录有 `.tar.xz` 时，**训练前必须解压到同目录**：

```bash
find data/pretrain -type f -name '*.tar.xz' -print0 |
while IFS= read -r -d '' archive; do
  tar -xJf "$archive" -C "$(dirname "$archive")"
done
```

指定本地完整Base权重（包含config、Tokenizer和权重）：

```bash
export BASE_MODEL=/absolute/path/to/Qwen3-4B-Base
export BASE_MODEL_NAME="$(basename "$BASE_MODEL")"
```

`data/`、新生成的 `output/` 产物、环境和令牌不提交。

## 3. 词表与模型构建

```bash
BASE_MODEL="$BASE_MODEL" BASE_MODEL_NAME="$BASE_MODEL_NAME" \
bash scripts/model_build/run.sh
```

依次构建单汉字语义词表、音形词表/索引，迁移Embedding/LM head，再加入PGCA。产物为 `output/models/build/<B>-Char` 与 `output/models/build/<B>-Char-PGCA`。

默认三个参数独立、各四层的因果特征编码器串行级联。路由边界为实际PGCA首层、首尾均值向下取整、末层。此入口只提供当前级联方案，历史Shared构建/升级在main。

`CHAR_MODEL`、`PGCA_MODEL`、`MODEL_ROOT` 可改输出位置，`PGCA_LAYERS` 可改插入层。允许复用输出目录。必要校验仍执行，报告在模型目录；PGCA数值校验独立使用FP32，不改变保存精度。详见[模型构建](scripts/model_build/README.md)。

## 4. 训练

### 完整级联路线

修改卡号为当前机器的可用编号：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
MODEL_VARIANT=pgca MODEL_NAME="${BASE_MODEL_NAME}-Char-PGCA" \
PHASE1_MODEL="$PWD/output/models/build/${BASE_MODEL_NAME}-Char-PGCA" \
ENABLE_AUXILIARY_TASKS=false \
bash scripts/train/run.sh
```

执行Phase1 → Phase2-A → Phase2-B → INS → CSC → CGEC → ACT：

- Phase1语义对齐；Phase2以实际有效监督Token固定60:40：A仅分支训练（LR 5e-5），B全参统一低学习率（LR 5e-6）。总上限10B，数据不足按实际量缩放；默认纯CLM、辅助头冻结。
- INS训练通用指令LoRA和共享EOS行，按有限Dev loss选checkpoint，合并后直接发布完整 INS。
- CSC/CGEC/ACT从同一INS独立训练专项LoRA，不互相串接Adapter，音形辅助损失关闭。

### Base与Char路线

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
MODEL_VARIANT=base MODEL_NAME="$BASE_MODEL_NAME" BASE_MODEL="$BASE_MODEL" \
bash scripts/train/run.sh
```

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
MODEL_VARIANT=char MODEL_NAME="${BASE_MODEL_NAME}-Char" \
PHASE1_MODEL="$PWD/output/models/build/${BASE_MODEL_NAME}-Char" \
bash scripts/train/run.sh
```

Base执行INS和三项专项微调；Char执行Phase1、Char全参数CPT、INS和三项专项微调。

### 单阶段与参数

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
MODEL_VARIANT=pgca MODEL_NAME="${BASE_MODEL_NAME}-Char-PGCA" \
STAGES=phase2_a,phase2_b bash scripts/train/run.sh
```

参数在各阶段 `.sh` 顶部，命令前同名环境变量覆盖默认值。不要把所有阶段的长度等参数全局设为同一值。

| 参数 | 用途 |
|---|---|
| CUDA_VISIBLE_DEVICES | 物理卡号；NPROC_PER_NODE默认按卡数推导 |
| TRAIN_BATCH_SIZE / GRAD_ACCUMULATION | 每卡batch与累积；有效batch=卡数×每卡batch×累积 |
| MAX_LENGTH / LEARNING_RATE | 当前阶段长度与学习率 |
| NUM_TRAIN_EPOCHS | INS、下游的Epoch数 |
| DATASET_NUM_PROC | CPU数据并发，不是GPU数或batch |
| LOAD_FROM_CACHE_FILE | ms-swift原生数据缓存 |
| RESUME_FROM_CHECKPOINT | 原训练checkpoint；恢复时应保持模型/数据和训练配置一致 |

通信端口默认自动选，可用 `MASTER_PORT` 覆盖。训练自动创建 `vN-日期`，完成指针为阶段目录下的 `next_stage_model.txt`。总入口可跳过已完成阶段，重新训练可用 `FORCE=true` 或新 `TRAIN_ROOT`。

名称按实际阶段追加：`<B>-Char-PGCA-Align-CPT-INS`，专项再加 `-CSC/-CGEC/-ACT`；Base为 `<B>-INS`，Char为 `<B>-Char-Align-CPT-INS`。新Phase2阶段目录为`<B>-Char-PGCA-Align-CPT/phase2_60_40/{adaptation,joint}`，缓存与历史1:99分开；默认复用既有.raw编码。最佳模型指针与完整预算终点指针分别为`next_stage_model.txt`、`budget_endpoint_model.txt`，详见CPT说明。

详细入口：[CPT](scripts/train/cpt/README.md)、[INS](scripts/train/instruction/README.md)、[下游](scripts/train/downstream/README.md)。

## 5. 评估

CLUE/CMRC需要官方NLTK punkt_tab资源。不能联网的机器可上传 `punkt_tab.zip` 后执行：

```bash
mkdir -p .venv/evaluation/nltk_data/tokenizers
unzip -o punkt_tab.zip -d .venv/evaluation/nltk_data/tokenizers
export NLTK_DATA="$PWD/.venv/evaluation/nltk_data"
```

完整评估读取INS模型指针和三项Adapter：

```bash
CUDA_VISIBLE_DEVICES=0 \
MODEL_NAME="${BASE_MODEL_NAME}-Char-PGCA-Align-CPT-INS" \
bash scripts/evaluation/run.sh
```

覆盖PPL、六项通用Benchmark、CSC、CGEC、C³Bench、Fùxì。Base/Char只需换成对应INS名称。路径不在默认目录或INS未发布指针时，显式设置 `MODEL=/absolute/path/to/merged`。专项评估使用完整INS+专项LoRA，无需先合并专项Adapter。

选择大类：

```bash
CUDA_VISIBLE_DEVICES=0 MODEL_NAME="${BASE_MODEL_NAME}-Char-PGCA-Align-CPT-INS" \
BENCHMARKS=ppl,lmeh bash scripts/evaluation/run.sh
```

可另外选择 `cmmlu,gaokao,csc,fcgec_valid,fcgec_test,nacgec,nacgec_test,ancient_c3,ancient_fuxi`，用逗号分隔。

在一张卡上顺序跑 CMMLU、GAOKAO-Bench 和全部 CSC 测试集。两项通用评估用合并后的 INS，只有 CSC 加载专项 LoRA。

```bash
CUDA_VISIBLE_DEVICES=0 MODEL_NAME="${BASE_MODEL_NAME}-Char-PGCA-Align-CPT-INS" \
MODEL=/absolute/path/to/merged CSC_LORA=/absolute/path/to/csc/checkpoint-N \
BENCHMARKS=cmmlu,gaokao,csc CSC_DATASETS=all BATCH_SIZE=4 \
bash scripts/evaluation/run.sh
```

原 CSC 默认范围不变。只增测 rSIGHAN、ECSpell、YACSC 和 FASPell-OCR 用 `BENCHMARKS=csc CSC_DATASETS=extra`。GAOKAO-Bench 客观题自动评分，主观题单独阅卷，见[扩展评测说明](scripts/evaluation/README.md#扩展评测)。

独立通用任务：

```bash
CUDA_VISIBLE_DEVICES=0 \
MODEL=/absolute/path/to/merged MODEL_NAME=模型名称 \
BENCHMARK=mmlu BATCH_SIZE=1 bash scripts/evaluation/lmeh/run.sh
```

`BENCHMARK=all|mmlu|arc|squadv2|gsm8k|cmmlu|clue`。CLUE默认full-v3、0-shot、batch1；MMLU/CMMLU/GSM8K为5-shot，其余0-shot；ARC仅Challenge。CLUE逐任务报告，不伪称官方总分。可在不同卡分别启动单项HF进程，不通过torchrun/accelerate，也不提供张量并行参数。

FCGEC无标签Test只导出提交；NaCGEC Test默认只导出，显式提供公开参考才本地评分。Fùxì全部任务统一2048 token，自动评分与裁判统一去除开头空think协议块；默认不调用裁判API，显式执行judge，未裁判项保持待完成。人工校准可选；跳过时标明未经人工校准。裁判默认`gpt-6.2-sol`，模型及API地址可覆盖，见[Fùxì说明](scripts/evaluation/ancient/FUXI.md)。完整数据与指标说明见[评估](scripts/evaluation/README.md)。

### 合并与补评分

INS 训练按开发集损失选模，合并 LoRA 和 EOS 行，完整写出模型、分词器和对话模板后发布 `next_stage_model.txt`。专项微调和评估直接读取相应模型。自动流程不做逐断点生成、合并前后 logits 比较、落盘重载或评估前 Dev 验收。

已有预测可用原评估目录单独评分。

```bash
PYTHON="$PWD/.venv/evaluation/bin/python" \
RUN_DIR=/absolute/path/to/existing/csc/result/vN \
STAGE=score bash scripts/evaluation/csc/run.sh
```

CSC 保留原始回答。统一等价标点后，句级纠正严格比较完整答案，FPR 统计原本正确却被修改的句子。只有字符级对不等长预测使用 ChERRANT 等宽替换投影。PLOME 每个 UNK 只占一格，不补回原字。

## 6. 实验产物与进度

所有新产物统一写入 `output/`。按用途查找，不按年份、会议或机器重复建实验目录。

| 目录 | 用途 |
|---|---|
| `output/current/evaluation/<任务>/<模型>/` | 原始评测运行，按协议、运行名和版本分组 |
| `output/current/results/<方法>/` | 统一评分后的逐条预测与指标 |
| `output/current/analysis/`、`reports/` | 配对分析和导出的表格 |
| `output/current/validation/`、`dev/` | 评分审查、口径待核的 PPL 和开发集检查 |
| `output/current/records/`、`jobs/`、`logs/` | 实验记录、排程状态与任务日志 |
| `output/current/cache/`、`transfers/` | 可复用缓存和服务器回传包 |
| `output/models/build/<模型>/` | 词表、构建后的模型、Tokenizer 和校验报告 |
| `output/models/train/<模型>/` | 训练版本、检查点、LoRA、合并模型、日志和完成指针，阶段对照按 `controls/<路线>/seed-<种子>/` 保存 |
| `output/models/baselines/` | 外部基线权重及其训练目录 |
| `output/history/` | 历史轮次、暂不使用的任务、旧诊断及归档包。默认不参与当期取数 |

同一训练版本保留权重、优化器、训练状态、选择记录及相对链接。不要单独移动权重文件。手工指定的输入、输出和恢复目录仍优先。服务器在跑任务的统一入口可使用相对链接，查看 `output/current/records/locations.tsv` 确认实际位置。同步到本地时只取需要的结果，避免把不含权重的本地记录覆盖到服务器。

进度按学校、BAAI、外部服务器分别汇报。在跑时写“等待具体任务结果”，附进度、检查时间和结束后的下一步。空闲时写下一项操作。未收到外部进度时明确标为待确认。

通用评估保存results、table_metrics和samples；专项保存输入、原始预测、生成配置、Dev报告和metrics。PPL包含六领域及总体PPL/BPC/BPB；跨Tokenizer不要仅用Token PPL判断收益，应同时看BPC/BPB。

未完成、无参考和待裁判指标不填0；训练和验证 loss不代替任务分数。重跑使用新版本目录，纯补评分显式指定原RUN_DIR。
