# 级联 PGCA 主线：八卡 40 GiB 从零执行

本轮按当前 Qwen3-1.7B-Base 实验规模编写。若换更大基座，八张卡的普通 DDP 仍要求每卡放下完整模型及其训练状态，不能用八卡总显存判断可运行性。命令以项目当前 master 入口为准，只完成 PGCA 主线，模型构建会同时产出 Char。服务器完整权重、训练和 GPU 显存尚未在本地验证。

Phase2-A/B 都关闭辅助任务，沿用用户当前偏好。两阶段音形分支均参与 CLM。三个上下文编码器采用默认 hierarchical 构建，名称使用 `<B>-PGCA`。

## 1. 定位仓库与基座

所有步骤保持在同一个终端、项目根目录执行。将前两项改为新机器的绝对路径。

```bash
cd /absolute/path/to/CC-LLM
export PROJECT_ROOT="$PWD"
export BASE_MODEL=/absolute/path/to/Qwen3-1.7B-Base
export BASE_MODEL_NAME=Qwen3-1.7B-Base
export PGCA_NAME="${BASE_MODEL_NAME}-PGCA"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_ENDPOINT=https://hf-mirror.com
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export PYTHONDONTWRITEBYTECODE=1
nvidia-smi
```

需要认证时，当前终端输入一次 HF Token，后续子进程继承。

```bash
read -rsp "HF Token: " HF_TOKEN
echo
export HF_TOKEN
```

## 2. Python 与两套环境

机器已有 Python 3.12 时执行：

```bash
export PYTHON_BIN="$(command -v python3.12)"
bash scripts/environment/train.sh
bash scripts/environment/evaluation.sh
```

如果没有 Python 3.12、但已有 Conda，用以下命令先准备解释器，再执行上面的两个环境脚本。

```bash
conda create -n cc-python312 python=3.12 -y \
  --override-channels \
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
conda activate cc-python312
export PYTHON_BIN="$(command -v python)"
```

训练和评估依次使用 `.venv/train`、`.venv/evaluation`。环境脚本根据实际驱动选择兼容的 Torch/CUDA 渠道。

```bash
.venv/evaluation/bin/python -m pip install ninja \
  -i https://pypi.tuna.tsinghua.edu.cn/simple
export PATH="$PROJECT_ROOT/.venv/evaluation/bin:$PATH"

.venv/train/bin/python -B -c \
'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())'
.venv/evaluation/bin/python -B -c \
'import torch, lm_eval; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())'
```

## 3. 数据包与预训练分片

还需完整成品数据包，包括构建资源、Phase1/2、instruction、downstream 和 evaluation。以下假定外层 tar 包中已有 `data/`，替换实际文件名后执行；若已经放好 data 可跳过外层解压。

```bash
tar -tf /absolute/path/to/dataset.tar.xz | head -20
tar -xf /absolute/path/to/dataset.tar.xz -C "$PROJECT_ROOT"
```

`.tar.zst` 同样可用 `tar -xf`，系统需有 zstd 解压工具。Zip 包使用 `unzip /absolute/path/to/dataset.zip -d "$PROJECT_ROOT"`。若包内直接是 model_build/pretrain 等目录，应解压到 `$PROJECT_ROOT/data`，避免 data/data。

预训练分片原地解压，保留压缩包。

```bash
set -euo pipefail
find data/pretrain -type f -path '*/train/*.tar.xz' -print0 |
while IFS= read -r -d '' archive; do
  jsonl="${archive%.tar.xz}.jsonl"
  [[ -s "$jsonl" ]] && continue
  temporary="${jsonl}.tmp"
  tar -xJOf "$archive" "$(basename "$jsonl")" > "$temporary"
  mv -- "$temporary" "$jsonl"
done
```

预期训练路径为 `data/pretrain/phase{1,2}/{train,validation}/*.jsonl`、`data/instruction/{train,dev}.jsonl`、`data/downstream/csc/`、`data/downstream/cgec/`、`data/downstream/ancient/`。模型构建资源在 `data/model_build/{hanzi,unihan}/`，本地评测在 `data/evaluation/`。六项通用 benchmark 可运行时通过 HF 镜像获取。

## 4. 构建默认级联模型

```bash
BASE_MODEL="$BASE_MODEL" BASE_MODEL_NAME="$BASE_MODEL_NAME" \
bash scripts/model_build/run.sh
```

默认输出 `models/<B>-Char` 和 `models/<B>-PGCA`。PGCA 为三组独立四层编码器串行级联，边界为实际 PGCA 首索引、首尾均值向下取整、尾索引。完整 1.7B 模型当前默认 PGCA 索引 9–17，边界为 9、13、17。

当前构建校验器仍在 CPU 上按模型保存精度执行。此前 CPU BF16 的 cache 对照出现过误差 0.5、而 FP32 通过的情况。若本次再次仅 cache.passed=false，应保留报告做 FP32 对照，勿直接重建权重或放宽容差。此问题尚未改成构建默认 FP32。

## 5. 集中冒烟

```bash
CUDA_VISIBLE_DEVICES=0,1,2 \
bash scripts/smoke/run.sh "$BASE_MODEL"
```

查看最新 `outputs/smoke/vN/summary.md`。该入口检查 Base、Char、PGCA，使用独立模型和少步数据。Fuxi 无裁判时可以有 pending，需要与 failed 区分。后面的正式训练使用八卡，单卡短序列冒烟不能证明正式长序列显存一定够。

## 6. 正式 Phase1

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
NPROC_PER_NODE=8 \
MODEL_VARIANT=pgca \
MODEL_NAME="$PGCA_NAME" \
MODEL="$PROJECT_ROOT/models/$PGCA_NAME" \
TRAIN_BATCH_SIZE=1 EVAL_BATCH_SIZE=1 GRAD_ACCUMULATION=32 \
DATASET_NUM_PROC=4 ENCODING_BATCH_SIZE=32 \
MAX_LENGTH=2048 PHASE1_TOKENS=1000000000 \
WARMUP_RATIO=0.03 MAX_STEPS=-1 RESUME_FROM_CHECKPOINT= \
bash scripts/train/cpt/phase1.sh
```

有效 batch 256，训练主干、冻结音形分支。结束时发布 `outputs/train/<PGCA_NAME>-ALIGN/next_stage_model.txt`。

## 7. Phase1 后 PPL

```bash
ALIGN_MODEL="$(cat "$PROJECT_ROOT/outputs/train/${PGCA_NAME}-ALIGN/next_stage_model.txt")"

CUDA_VISIBLE_DEVICES=0 MODEL="$BASE_MODEL" MODEL_NAME="$BASE_MODEL_NAME" \
RUN_NAME=before-cpt bash scripts/evaluation/ppl/run.sh

CUDA_VISIBLE_DEVICES=0 MODEL="$PROJECT_ROOT/models/${BASE_MODEL_NAME}-Char" \
MODEL_NAME="${BASE_MODEL_NAME}-Char" RUN_NAME=before-cpt \
bash scripts/evaluation/ppl/run.sh

CUDA_VISIBLE_DEVICES=0 MODEL="$ALIGN_MODEL" MODEL_NAME="${PGCA_NAME}-ALIGN" \
RUN_NAME=after-phase1 bash scripts/evaluation/ppl/run.sh
```

不同 Tokenizer 同时看 BPC/BPB，避免只用 Token PPL 比较。

## 8. Phase2-A

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
NPROC_PER_NODE=8 MODEL_NAME="$PGCA_NAME" \
TRAIN_BATCH_SIZE=1 EVAL_BATCH_SIZE=1 GRAD_ACCUMULATION=8 \
DATASET_NUM_PROC=4 ENCODING_BATCH_SIZE=32 \
MAX_LENGTH=4096 PHASE2_TOKENS=10000000000 ADAPTATION_TOKENS=100000000 \
PHASE2_A_LR=5e-5 WARMUP_RATIO=0.03 \
ENABLE_AUXILIARY_TASKS=false MAX_STEPS=-1 RESUME_FROM_CHECKPOINT= \
bash scripts/train/cpt/phase2_a.sh
```

有效 batch 64，默认读取刚完成的 ALIGN 指针，训练音形分支。首次导出完整 Phase2 原始编码，随后按目标区间准备 A/B 视图。

## 9. Phase2-B

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
NPROC_PER_NODE=8 MODEL_NAME="$PGCA_NAME" \
TRAIN_BATCH_SIZE=1 EVAL_BATCH_SIZE=1 GRAD_ACCUMULATION=32 \
DATASET_NUM_PROC=4 ENCODING_BATCH_SIZE=32 \
MAX_LENGTH=4096 PHASE2_TOKENS=10000000000 ADAPTATION_TOKENS=100000000 \
PHASE2_B_LR=1e-5 PHASE2_B_BRANCH_LR=3e-5 WARMUP_RATIO=0.01 \
ENABLE_AUXILIARY_TASKS=false MAX_STEPS=-1 RESUME_FROM_CHECKPOINT= \
bash scripts/train/cpt/phase2_b.sh
```

有效 batch 256，自动读取 A 的结果，联合训练主干及分支，复用 A/B 的原始编码。更新步数按实际剩余数据单遍计算，预计与同量旧数据的 25,466 步接近，不能仅根据名称保证精确相同。

## 10. 通用指令微调

```bash
CPT_MODEL="$(cat "$PROJECT_ROOT/outputs/train/${PGCA_NAME}-CPT/next_stage_model.txt")"

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
NPROC_PER_NODE=8 MODEL="$CPT_MODEL" MODEL_NAME="${PGCA_NAME}-CPT" \
TRAIN_BATCH_SIZE=1 EVAL_BATCH_SIZE=1 GRAD_ACCUMULATION=16 \
DATASET_NUM_PROC=4 MAX_LENGTH=4096 \
LEARNING_RATE=1e-4 NUM_TRAIN_EPOCHS=1 WARMUP_RATIO=0.05 \
LORA_RANK=16 LORA_ALPHA=32 LORA_DROPOUT=0.05 \
MAX_STEPS=-1 RESUME_FROM_CHECKPOINT= \
bash scripts/train/instruction/run.sh
```

有效 batch 128。完成保存、Dev 生成验收、选优和合并后发布完整 INS 模型。若没有通过的候选，脚本不发布，需检查 candidate_checks/merged_check 的报告。

## 11. 三项下游 LoRA

```bash
INS_NAME="${PGCA_NAME}-CPT-INS"
INS_MODEL="$(cat "$PROJECT_ROOT/outputs/train/$INS_NAME/next_stage_model.txt")"
```

三项任务顺序执行，各自从同一个 INS 模型开始。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
NPROC_PER_NODE=8 MODEL="$INS_MODEL" MODEL_NAME="$INS_NAME" \
TRAIN_BATCH_SIZE=1 EVAL_BATCH_SIZE=1 GRAD_ACCUMULATION=8 \
DATASET_NUM_PROC=4 MAX_LENGTH=768 \
LEARNING_RATE=1e-4 NUM_TRAIN_EPOCHS=5 WARMUP_RATIO=0.05 \
MAX_STEPS=-1 RESUME_FROM_CHECKPOINT= \
bash scripts/train/downstream/csc.sh

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
NPROC_PER_NODE=8 MODEL="$INS_MODEL" MODEL_NAME="$INS_NAME" \
TRAIN_BATCH_SIZE=1 EVAL_BATCH_SIZE=1 GRAD_ACCUMULATION=8 \
DATASET_NUM_PROC=4 MAX_LENGTH=768 \
LEARNING_RATE=1e-4 NUM_TRAIN_EPOCHS=5 WARMUP_RATIO=0.05 \
MAX_STEPS=-1 RESUME_FROM_CHECKPOINT= \
bash scripts/train/downstream/cgec.sh

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
NPROC_PER_NODE=8 MODEL="$INS_MODEL" MODEL_NAME="$INS_NAME" \
TRAIN_BATCH_SIZE=1 EVAL_BATCH_SIZE=1 GRAD_ACCUMULATION=8 \
DATASET_NUM_PROC=4 MAX_LENGTH=2048 \
LEARNING_RATE=1e-4 NUM_TRAIN_EPOCHS=5 WARMUP_RATIO=0.05 \
MAX_STEPS=-1 RESUME_FROM_CHECKPOINT= \
bash scripts/train/downstream/ancient.sh
```

三项有效 batch 均为 64，辅助任务关闭，主干和 PGCA 的线性层通过 LoRA 更新。分别发布 `<INS_NAME>-CSC`、`<INS_NAME>-CGEC`、`<INS_NAME>-ACT` 的 Adapter 指针。

## 12. 六项通用 Benchmark

模型为验收后合并的 INS。当前 PGCA 路线使用 HF，每张卡独立评估一个任务，以下六项并行。先确认训练进程已退出。

```bash
pids=()
for spec in '0 mmlu' '1 arc' '2 gsm8k' '3 squadv2' '4 cmmlu' '5 clue'; do
  read -r gpu benchmark <<< "$spec"
  CUDA_VISIBLE_DEVICES="$gpu" \
  MODEL="$INS_MODEL" MODEL_NAME="$INS_NAME" \
  EVAL_MODE=instruct INFERENCE_BACKEND=hf BENCHMARK="$benchmark" \
  BATCH_SIZE=1 MAX_LENGTH=8192 LIMIT= RUN_NAME=full \
  bash scripts/evaluation/lmeh/run.sh &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
[[ "$failed" == 0 ]]
```

MMLU/CMMLU/GSM8K 默认 5-shot，其余 0-shot。完整结果见 `outputs/evaluation/<任务>/<INS_NAME>/.../full/vN/`。

## 13. 下游正式评估

统一入口会读取各下游训练指针，运行 CSC、CGEC 的验证/测试提交，以及 C3Bench/Fuxi。

```bash
CUDA_VISIBLE_DEVICES=0 \
MODEL="$INS_MODEL" MODEL_NAME="$INS_NAME" \
INFERENCE_BACKEND=hf BATCH_SIZE=1 \
BENCHMARKS=csc,fcgec_valid,fcgec_test,nacgec,nacgec_test,ancient_c3,ancient_fuxi \
RUN_NAME=full \
bash scripts/evaluation/run.sh
```

此入口按任务顺序执行，并在正式下游推理前执行完整 Dev/Adapter/Cache 验收。Fuxi 的裁判部分需要 JUDGE_MODEL、JUDGE_BASE_URL 及服务凭证，未配置时相应指标为 pending。没有标签的测试集只产出提交文件。

## 阶段参数摘要

| 阶段 | 卡数 | 每卡 batch | 梯度累积 | 有效 batch | 长度 | Epoch/预算 |
|---|---:|---:|---:|---:|---:|---|
| Phase1 | 8 | 1 | 32 | 256 | 2048 | 上限 1B 监督目标，单遍 |
| Phase2-A | 8 | 1 | 8 | 64 | 4096 | 0.1B 监督目标 |
| Phase2-B | 8 | 1 | 32 | 256 | 4096 | A+B 上限 10B，单遍 |
| INS | 8 | 1 | 16 | 128 | 4096 | 1 Epoch |
| CSC | 8 | 1 | 8 | 64 | 768 | 5 Epoch |
| CGEC | 8 | 1 | 8 | 64 | 768 | 5 Epoch |
| ACT | 8 | 1 | 8 | 64 | 2048 | 5 Epoch |

参数用于降低单卡 batch，并保持明确的有效 batch。尚未在新机器执行长序列正式多卡验证。每阶段应先确认训练/验证 loss 有限、显存可容纳；CPT Cache 路径依赖模型名称和长度，参数应沿用对应阶段实际值。

重新打开终端后需恢复 PROJECT_ROOT、BASE_MODEL、BASE_MODEL_NAME、PGCA_NAME，再从对应已完成指针获取 ALIGN_MODEL/CPT_MODEL/INS_MODEL。中断恢复应使用该阶段 RESUME_FROM_CHECKPOINT 与原参数；进入下一阶段使用 MODEL 或阶段指针。
