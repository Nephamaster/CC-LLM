# CC-LLM（main：研究与数据处理）

本分支 `main` 保存研究开发内容：数据处理、验证、诊断、消融、历史协议、论文源码及正式实验代码。只运行从词表构建到下游评估的标准实验，请使用 `master`；master仅提供HF与CLUE full-v3主流程。

研究代码位于 `experiment/`，研究记录位于 `Checkpoint/`、`checkpoint/`、`agent/`，论文源码及必要图资源位于 `paper/`。模型、完整数据、运行结果、外部证据包和环境仍需本地提供，不随源码提交。

CC-LLM 在 Qwen3 Base 上构建单汉字语义词表，并加入音形特征、因果上下文编码器和 PGCA 分支。本仓库包含模型构建、继续预训练、下游 LoRA 微调与评估入口；数据和模型权重单独准备。

`master` 用于使用成品数据运行正常实验；`main` 用于数据处理、诊断、消融及探索，并同步正常实验代码。原始指令数据的清洗、去污染入口仅在 main 的 `scripts/data_factory/instruction/` 中维护。

| 路线 | 正式训练顺序 | 下游产物 |
| --- | --- | --- |
| Base | 原基座 → General-SFT → 三项专项 LoRA | `B-INS-{CSC,CGEC,ACT}` |
| Char | 字符模型 → Phase1 → Char CPT → General-SFT → 三项专项 LoRA | `B-Char-Align-CPT-INS-{CSC,CGEC,ACT}` |
| PGCA | 完整模型 → Phase1 → Phase2-A → Phase2-B → General-SFT → 三项专项 LoRA | `B-Char-PGCA-Align-CPT-INS-{CSC,CGEC,ACT}` |

`B` 为原基座名称。构建从模型配置推导隐藏维度、注意力头维度和 PGCA 层位置，不绑定参数规模；其他架构需要单独适配。以下以 Qwen3-4B-Base 为例，完成后更换模型变量即可进行 Qwen3-8B-Base 或其他 Qwen3 Base 实验。

名称累计实际经历的步骤。构建的 `-Char`、`-Char-PGCA`、`-PGCA` 分别表示字符改造、字符改造后加入 PGCA、原词表上加入 PGCA 的命名。当前默认入口构建 `-Char-PGCA`。训练依次追加 `-Align`、`-CPT`、`-INS`，例如 `B-Char-PGCA-Align-CPT-INS`；仅对齐后做指令微调则为 `B-Char-PGCA-Align-INS`。

所有命令均在仓库根目录执行。按下列编号顺序操作；环境和数据准备一次，模型相关步骤按规模分别执行。`pipeline.md` 描述研究方法，实际执行以本文与 `scripts/` 为准。

## 1. 配置环境

需要 Linux x86_64、NVIDIA GPU/驱动和 Python 3.12。先检查机器：

```bash
nvidia-smi
python3.12 --version
```

如果已有 Python 3.12：

```bash
export PYTHON_BIN="$(command -v python3.12)"
```

如果没有 Python 3.12，但机器已有 Conda，可以使用清华社区镜像准备解释器：

```bash
conda create -n cc-python312 python=3.12 -y \
  --override-channels \
  -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
conda activate cc-python312
export PYTHON_BIN="$(command -v python)"
```

Conda 在此仅提供解释器。训练、评估仍各使用一个项目虚拟环境。解释器位于其他位置时，也可直接设置 `PYTHON_BIN=/absolute/path/to/python3.12`。

配置国内端点并安装：

```bash
export HF_ENDPOINT=https://hf-mirror.com
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export TORCH_INDEX_BASE=https://mirrors.nju.edu.cn/pytorch/whl

bash scripts/environment/train.sh
bash scripts/environment/evaluation.sh
```

两个脚本独立运行，各自只创建或更新对应环境。训练环境已完成、只需重建评估环境时，只执行第二条。两者均读取 `nvidia-smi` 显示的驱动 CUDA 能力，再从配置的 Torch 源动态选择不高于该能力的最高可用渠道；不再设置 cu128/cu130 上限或固定分档。离线时从 WHEELHOUSE 中的 Torch wheel 获取渠道。需要手动指定已知兼容渠道时：

```bash
TORCH_CHANNEL=cu130 bash scripts/environment/evaluation.sh
```

| 项目 | 位置 / 行为 |
| --- | --- |
| 训练环境 | `.venv/train`：模型构建、CPT、LoRA |
| 评估环境 | `.venv/evaluation`：PPL、LMEH、vLLM、下游评分 |
| CUDA 构建渠道 | 根据驱动能力与包源实际渠道动态选择；每条命令均可用 TORCH_CHANNEL 显式覆盖 |
| 在线依赖安装 | 训练入口选择目标 CUDA 的 Torch；评估入口先筛选 vLLM CUDA 构建，再匹配 Torch；其余依赖走清华源 |
| 完成检查 | `pip check`、关键模块导入及 CUDA 张量测试 |

环境脚本不固定具体包版本、不生成依赖锁或 Torch 约束文件，不调用 Git 命令。训练入口查询目标 CUDA 渠道中支持当前 Python/平台的 Torch，按从新到旧的候选，用指定 wheel 与 requirements 预解析，依赖冲突时尝试下一候选。网络或构建错误直接报告，不当作版本冲突处理。

这里依据的是驱动支持能力，不是系统 `nvcc` Toolkit 版本。驱动显示 13.1 而源只有 cu130、cu132 时，自动选择 cu130；若源提供 cu131，也会纳入选择。源中没有受支持渠道时明确报错，不使用写死的默认渠道。选定渠道后，仍需通过对应 Torch/vLLM wheel 的可用性和兼容检查。

评估入口先从普通包源检查支持当前 Python/平台的 vLLM wheel：使用 `+cuXXX` 构建标签，或读取包内 `vllm/envs.py` 声明的默认 CUDA 基线，筛选与目标渠道一致的构建；再读取其 Torch 依赖，选择配套的 Torch，以及它要求的 torchvision、torchaudio。CUDA 源仅提供这些 Torch 系列 wheel，其他依赖和 vLLM 仍使用清华源。未知 CUDA 构建不会被假定为兼容。

在线优先用 HTTP Range 读取 wheel 元数据，避免完整下载不匹配的 vLLM；源不支持 Range 时需先下载该候选以读取。构建和版本依赖匹配后，才下载选中组合并进行 requirements 预解析。离线从 WHEELHOUSE 读取相同信息，不访问网络。

找到可解组合后，安装 requirements 时显式携带选中的 wheel，防止普通源替换成其他 Torch 或 vLLM 构建；最后再单独安装同一个 Torch wheel 收尾。联合安装阶段 pip 可能提前安装 Torch，最后一步不强制重复重装。保留 pip check、关键模块导入及 CUDA 检查，不全局升级已有依赖。已配置好的环境不需要为每个模型重复安装。

如果目标渠道没有构建信息明确、且与 requirements 兼容的候选，脚本会在安装应用包之前停止。离线 WHEELHOUSE 需包含配套的 vLLM、Torch 系列 wheel 及其他依赖。旧版默认 wheel 若没有可识别的 CUDA 声明，会被跳过；可以提供官方带 CUDA 标签的替代构建。脚本不会自动编译源码或从 GitHub 获取替代包。筛选与依赖解析不能替代最终导入检查，实际模型推理仍需冒烟验证。

例如 [vLLM 0.26.0 默认构建](https://github.com/vllm-project/vllm/blob/v0.26.0/docker/Dockerfile)使用 CUDA 13.0：目标为 cu128 时，脚本会跳过它，寻找可确认是 cu128 的其他构建；源中没有则明确失败，不继续安装这个 CUDA 13 包。两套环境不要求使用同一 CUDA 渠道，安装这些预编译包无需修改系统 nvcc。

安装完成后可查看实际环境：

```bash
.venv/train/bin/python -c \
'import torch, transformers, swift; print(torch.__version__, torch.version.cuda, transformers.__version__, torch.cuda.is_available())'

.venv/evaluation/bin/python -c \
'import torch, lm_eval; from vllm import LLM; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

后续脚本会使用对应环境，不需要反复 activate。不要用系统 Python 替代上述解释器。已有 `.venv` 如果使用其他 Python 版本，先移到备份位置，再重新创建。

包依赖与导入检查通过后，仍需用第 5 步验证实际模型路径。vLLM 预编译 wheel 与 Torch/CUDA 的二进制构建也需匹配，见 [vLLM 安装说明](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)。

如果国内镜像也无法访问，在可联网机器准备与目标 Linux、Python、CUDA 相匹配的完整 wheel 目录，再执行：

```bash
WHEELHOUSE=/absolute/path/to/wheels bash scripts/environment/train.sh
WHEELHOUSE=/absolute/path/to/wheels bash scripts/environment/evaluation.sh
```

离线模式使用 `--no-index`，不会访问包索引。通用 benchmark 的数据也需要已有缓存，或在运行时能够访问 HF 镜像。

## 2. 放置数据并解压

先查看外层压缩包内容，确定是否自带 `data/` 目录：

```bash
# tar 包
tar -tf /absolute/path/to/data.tar.xz | head -20
# zip 包
unzip -l /absolute/path/to/data.zip | head -25
```

包内已有 `data/` 时解压到仓库根目录；包内直接是 `model_build/`、`pretrain/` 等目录时，解压到仓库的 `data/`。按实际格式选择一个命令：

```bash
# 包内已有 data/；tar 会识别常见压缩格式。
tar -xf /absolute/path/to/data.tar.xz -C .
# 或者
unzip /absolute/path/to/data.zip -d .
```

避免形成 `data/data/`。最终目录应为：

```text
data/
├── model_build/
│   ├── hanzi/
│   │   ├── tghz2013.txt
│   │   ├── common_traditional.txt
│   │   ├── structure.tsv
│   │   └── rare_high_freq.txt          # 可选
│   └── unihan/
│       ├── Unihan.zip                  # zip 或解压后的 Unihan 文本至少有一种
│       └── Unihan_*.txt
├── pretrain/
│   ├── phase1/
│   │   ├── train/*.tar.xz
│   │   └── validation/*.jsonl
│   └── phase2/
│       ├── train/*.tar.xz
│       └── validation/*.jsonl
├── instruction/
│   ├── train.jsonl
│   └── dev.jsonl
├── downstream/
│   ├── csc/{csc_mix_dedup,cscd_dev}.jsonl
│   ├── cgec/{train,validation}.jsonl
│   └── ancient/
│       ├── train.jsonl
│       ├── train.metadata.jsonl
│       ├── dev.jsonl
│       └── dev.metadata.jsonl
└── evaluation/
    ├── ppl/*.jsonl
    ├── csc/*.jsonl
    ├── cgec/{FCGEC,NaCGEC}/...
    └── ancient/{c3bench,FuxiBench}/...
```

旧数据包若解压为 `data/finetune/`，在目标 `data/downstream/` 尚不存在时先执行一次：

```bash
mv -- data/finetune data/downstream
```

预训练分片还需在训练前原地解压。每个 tar.xz 内为同名 JSONL，执行：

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

该命令保留压缩包，仅在成功解压后发布 JSONL。重复执行会跳过已有的非空 JSONL。正式训练只读取 `train/*.jsonl`；集中冒烟也可以从未解压的训练分片读取少量记录。

数据包不需要 manifest，也不需要重新运行语料生产流程。MMLU、ARC-Challenge、GSM8K、SQuAD v2、CMMLU、CLUE 由 LMEH 通过 HF 镜像获取并复用缓存，不要求放在数据包中，不固定数据 revision。

## 3. 选择本轮基座与 GPU

在同一个终端设置本轮变量。修改下面两项即可换模型或权重位置：

```bash
B=Qwen3-4B-Base
BASE="$PWD/models/$B"

# 按机器实际可用索引修改，下面是四卡示例。
export CUDA_VISIBLE_DEVICES=0,1,2,3
export HF_ENDPOINT=https://hf-mirror.com
```

如果基座已在其他目录，直接设置 `BASE=/absolute/path/to/model`。它应是完整 Hugging Face 模型目录，包含配置、tokenizer 和全部权重分片。`B` 是用于命名产物的名称，`BASE` 才是加载路径。

尚未准备基座时，可下载对应官方模型：

```bash
.venv/train/bin/hf download "Qwen/$B" --local-dir "$BASE"
```

`hf download` 使用上面配置的 HF 镜像；已有完整模型时跳过。这里准备的是 Base 权重，不用 Instruct、量化权重或 LoRA adapter 代替。

## 4. 构建正式 Char 与 PGCA

```bash
BASE_MODEL="$BASE" BASE_MODEL_NAME="$B" \
bash scripts/model_build/run.sh
```

依次执行词表/特征索引构建、语义 embedding 与 LM head 迁移、音形 embedding、PGCA 构建及校验。生成：

```text
models/<B>-Char/
models/<B>-Char-PGCA/
```

维度和层号从所选 Base 配置推导。模型构建允许输出目录已经存在，会覆盖同名构建产物；训练依赖这些模型时不要再次向同一路径构建。

构建会更新 `models/model_name.txt` 与 `models/next_stage_model.txt`。它们只指向最近一次构建，多个规模的实验应像下文一样显式传入模型名称和路径。`MODEL_ROOT` 可整体更改构建输出与指针位置。

上述默认命令构建的是 **Hierarchical-12L**：三个四层编码器串行级联，仍使用主线名称 `models/<B>-Char-PGCA/`，无需额外指定 CONTEXT_MODE 或 PGCA_MODEL。三级边界自动取实际 PGCA 首层、首尾索引均值向下取整、末层。

旧 Shared-4L 仅作显式对照，另指定模型路径：

```bash
BASE_MODEL="$BASE" BASE_MODEL_NAME="$B" \
CONTEXT_MODE=shared PGCA_MODEL="$PWD/models/${B}-Char-PGCA-Shared-4L" \
bash scripts/model_build/run.sh
```

Shared 对照训练也应使用独立的 MODEL_NAME，并让 PHASE1_MODEL 指向该目录，避免混用两种结构的训练产物。旧 checkpoint 仍按其保存的结构加载；缺少新字段时按 Shared 解释，不自动增加编码器。显式升级使用 `src.pgca.upgrade_context`，不会擅自改变源 PGCA 层位。完整命令、初始化和 Cache/训练测试结果见 [Hierarchical-12L 工程报告](Checkpoint/architecture/Hierarchical-12L-implementation.md)。

## 5. 集中冒烟

```bash
bash scripts/smoke/run.sh "$BASE"
```

检查 `outputs/smoke/vN/summary.md` 与 `summary.json`。三条路线各占一张可见 GPU 并行，卡不足时排队；每条路线内部串行。冒烟独立构建 Char/PGCA，产物放在本轮目录，不使用正式训练产物，也不覆盖正式模型指针。

默认每阶段训练 2 步、每个领域/任务评估少量样本。必测失败会标记 `failed`，依赖项标记 `blocked`，并给出日志位置。Fuxi 未配置裁判时为 `pending`，核心项目通过后的总体状态为 `partial`，退出码仍为 0。完整说明见 [集中冒烟](scripts/smoke/README.md)。

冒烟是单卡、batch 1、短序列验证，不代表正式 batch、长序列、多卡 DDP 或模型效果已经验收。先按机器资源确定正式参数。当前脚本没有启用 ZeRO/FSDP；普通数据并行不会把各 GPU 显存合成一个大模型空间。不能把多卡总显存直接当作单卡可用容量。

## 6. 三条路线的正式训练

数据包中的 `data/instruction/train.jsonl`、`dev.jsonl` 已是指令成品，解压到项目根目录后直接用于训练和冒烟，无需再执行清洗、去重或去污染。格式与训练参数见 [General-SFT](scripts/train/instruction/README.md)。需要重新构建该数据集时，使用 main 分支的数据处理入口。

以下三个入口均包含 General-SFT、合并、生成验收及 CSC/CGEC/Ancient 专项 LoRA。按顺序执行，避免争用 GPU。

```bash
# Base：General-SFT → 合并为 B-INS → 三项专项 LoRA。
MODEL_VARIANT=base MODEL_NAME="$B" BASE_MODEL="$BASE" \
bash scripts/train/run.sh

# Char：Phase1 → Char CPT → General-SFT → 三项专项 LoRA。
MODEL_VARIANT=char MODEL_NAME="${B}-Char" \
PHASE1_MODEL="$PWD/models/${B}-Char" \
bash scripts/train/run.sh

# PGCA：Phase1 → Phase2-A → Phase2-B → General-SFT → 三项专项 LoRA。
MODEL_VARIANT=pgca MODEL_NAME="${B}-Char-PGCA" \
PHASE1_MODEL="$PWD/models/${B}-Char-PGCA" \
bash scripts/train/run.sh
```

默认更新范围与配置入口：

| 阶段 | 更新范围 | 参数文件 |
| --- | --- | --- |
| Char Phase1 | 主干 | `scripts/train/cpt/phase1.sh`，`MODEL_VARIANT=char` |
| PGCA Phase1 | 主干，冻结 PGCA 与辅助头 | `scripts/train/cpt/phase1.sh` |
| Char CPT | 主干全参数 CLM | `scripts/train/cpt/char.sh` |
| PGCA-A | 音形分支与辅助头，冻结主干 | `scripts/train/cpt/phase2_a.sh` |
| PGCA-B | 主干、分支和辅助头联合训练 | `scripts/train/cpt/phase2_b.sh` |
| General-SFT | 主干及 PGCA 的 LoRA，关闭辅助损失；先合并后验收 | `scripts/train/instruction/run.sh` |
| CSC/CGEC/Ancient | 主干及 PGCA 线性层的 LoRA，关闭辅助损失 | `scripts/train/downstream/{common,csc,cgec,ancient}.sh` |

阶段参数放在各脚本顶部，同名环境变量优先。正式默认 batch 如下，8 卡数值不代表固定使用 8 个进程：

| 阶段 | 每卡 batch | 梯度累积 | 8 卡有效 batch |
| --- | ---: | ---: | ---: |
| Phase1 / Char CPT | 8 | 4 | 256 |
| PGCA-A | 8 | 1 | 64 |
| PGCA-B | 1 | 32（按卡数自动调整） | 256 |
| General-SFT | 2 | 8 | 128 |
| CSC / CGEC | 8 | 1 | 64 |
| Ancient | 2 | 4 | 64 |

有效 batch = 实际 GPU 数 × `TRAIN_BATCH_SIZE` × `GRAD_ACCUMULATION`。Phase2-B 默认以 `TARGET_EFFECTIVE_BATCH=256` 自动计算梯度累积步数，除不尽时向上取整，显式设置 `GRAD_ACCUMULATION` 优先。两卡每卡 batch 1 时默认累积 128 步。Phase2-B 默认 warmup 为 1%，按完整数据训练一遍。其他阶段修改卡数时可按公式调整梯度累积。显存是否容纳还需实卡验证，不因模型能成功加载就视为可以训练。

选择非连续显卡也可以：

```bash
CUDA_VISIBLE_DEVICES=1,3 \
MODEL_VARIANT=pgca MODEL_NAME="${B}-Char-PGCA" \
STAGES=phase2_b \
bash scripts/train/run.sh
```

默认按可见卡数推导 `NPROC_PER_NODE`；手动指定时应与选卡数一致。需要覆盖参数时可在阶段命令前加 `TRAIN_BATCH_SIZE=1 GRAD_ACCUMULATION=... DATASET_NUM_PROC=1`，或修改对应脚本顶部。不要把本轮实验的参数改动当作不影响比较的透明优化。

CPT 数据预处理默认 4 进程，每个编码批次 32 篇文档，可用 `DATASET_NUM_PROC`、`ENCODING_BATCH_SIZE` 分别调整。后者用于控制长文档切分时的中间结果内存，与 GPU 训练 batch 无关。编码启动时会打印实际设置；增加进程不保证更快，尤其在内存或磁盘受限时。Phase2-A 默认也复用原生预处理缓存。

训练日志在启动时打印的 `.log` 文件中。每个版本目录包含 `checkpoint_selection.json`，记录 best/last、选择原因、验证指标及有效目标统计。Phase2-A 选择 last，其他阶段优先选择具有有限指标的 best，否则记录回退到 last。出现 NaN 时应检查选优报告，不能把正常退出当作验证通过。

下游 LoRA 每次保存 checkpoint，还会自动执行每任务 1 条固定 Dev 自由生成，检查结束符监督及生成健康状况，写入 `checkpoint-N/dev_check/vN/`。失败保留报告并继续训练，不改变原有 loss 选模。正式评估前会对选中的模型再做完整验收，见下一节。

General-SFT 首轮目标为约 15 万条清洗后样本（默认约 14.7 万训练、3000 验证），单 Epoch 完整输入预计 0.12–0.23B Token；默认训练 1 Epoch，设置 `NUM_TRAIN_EPOCHS=2` 可训练两遍。输入量与 Assistant 监督量分开统计，估计范围不设为硬门槛，`SUPERVISED_TOKENS=0` 默认保留全部样本视图。

General-SFT 按有限 Dev loss 选择最佳 checkpoint，先合并为完整模型，再执行完整生成验收。失败保留 `outputs/train/M-INS/vN/merged/` 和报告；成功才发布 `outputs/train/M-INS/next_stage_model.txt`，专项训练从该完整权重出发。三路实际 Token 量以 Tokenizer 报告及训练日志核对，不把相同配置值当作实际监督量已经相等。

## 7. 三条路线的正式评估

vLLM 正式默认 batch 32、TP 4，需要至少四张可见卡。卡数少时显式降低 TP；PGCA 默认 HF，TP 参数不会为 HF 自动启用四卡张量并行。

```bash
# 本例 CUDA_VISIBLE_DEVICES 是四卡。
export TENSOR_PARALLEL_SIZE=4

MODEL_NAME="${B}-INS" \
bash scripts/evaluation/run.sh

MODEL_NAME="${B}-Char-Align-CPT-INS" \
bash scripts/evaluation/run.sh

MODEL_NAME="${B}-Char-PGCA-Align-CPT-INS" \
bash scripts/evaluation/run.sh
```

入口读取合并 INS 模型和三项专项 adapter 指针。LMEH 默认 `EVAL_MODE=instruct`，通过保存的 Swift 非思考模板组织 few-shot 多轮消息，并核对 Prompt IDs；原始 Base/CPT 对照显式使用 `EVAL_MODE=base`，不能与 Chat 协议结果混填。每条路线覆盖：

| 项目 | 数据 / 协议 |
| --- | --- |
| PPL | 六个中文领域，原始文本 |
| LMEH | MMLU、CMMLU、GSM8K 为 5-shot；ARC-Challenge、SQuAD v2、CLUE 为 0-shot |
| CSC | CSCD-NS、LEMON 七域，句子级纠正 P/R/F1 |
| CGEC | FCGEC valid 主报 F0.5；NaCGEC Dev 主报双评分器 F0.5 平均；默认两项 Test 只导出提交文件 |
| Ancient | C³Bench 五任务、Fuxi 21 任务 |

如需完成 Fuxi 模型裁判项，在执行对应评估前配置可用接口：

```bash
export JUDGE_MODEL=your-judge-model
export JUDGE_BASE_URL=http://127.0.0.1:8000/v1
# 接口需要鉴权时再设置 JUDGE_API_KEY。
```

未配置裁判的任务保留 pending，不填零分；普通评分不会自动调用未指定的裁判服务。GSM8K/SQuAD v2 的生成预算分别是 512/256；本地 `MAX_NEW_TOKENS` 不覆盖这些 LMEH 预算。

CSC、CGEC、Ancient 的正式推理会先自动重新加载基座和 adapter，按真实训练模板执行固定 Dev 验收：每任务 10 条，ACT 三任务共 30 条。每任务正常停止率及 `<|im_end|>` 结束率均须至少 90%，截断、重复、异常率各不超过 10%；同时检查结束符 label、LoRA 实际生效与 Cache 生成状态。Cache 数值完整性使用释放原模型后的独立 FP32 重载对照，BF16 等原精度差异保留为诊断，正式生成精度不变。失败会阻止该项下游 benchmark 推理，报告写入本轮 `dev_check/vN/{report.json,samples.jsonl}`。PPL/LMEH 不受此 SFT 门槛影响。

采样量和阈值可通过 `DEV_CHECK_*` 配置，完整说明和独立验收命令见 [固定 Dev 生成验收](scripts/train/downstream/README.md#固定-dev-生成验收)。迁移数据后如原 Dev 路径失效，设置 `DEV_CHECK_DEV`。集中冒烟只报告生成质量，正式评估默认启用硬门槛。

评估结果位于 `outputs/evaluation/<任务>/<模型>/.../vN/`，重复执行自动新建版本。LMEH 的 `table_metrics.json`、其他评估 `metrics.json` 中的 `table_metrics` 可用于实验表；取数定义见 [评估说明](scripts/evaluation/README.md)。只读取完整运行的结果，不把冒烟分数作为正式实验结果。

## 8. 补齐 Phase1 后 PPL，切换下一个规模

统一评估读取 INS 模型。若比较未指令微调的原始 Base/CPT 或 Phase1 后 PPL，请显式用 PPL 子入口；它始终读取原始文本，不添加 ChatML：

```bash
MODEL="$BASE" MODEL_NAME="$B" bash scripts/evaluation/ppl/run.sh

MODEL="$PWD/models/${B}-Char" MODEL_NAME="${B}-Char" \
bash scripts/evaluation/ppl/run.sh

IFS= read -r ALIGN_MODEL < "outputs/train/${B}-Char-PGCA-Align/next_stage_model.txt"
MODEL="$ALIGN_MODEL" MODEL_NAME="${B}-Char-PGCA-Align" \
bash scripts/evaluation/ppl/run.sh
```

这两条分别使用未训练的 Char 与完成 Phase1 的 PGCA。Base/Char tokenizer 不同，token PPL 不能直接横向解释为优劣，应同时查看 BPC/BPB；六域算术平均与按总 NLL/总目标数计算的整体 PPL 也需区分。

完成一个规模后，重新设置变量并从第 3 步继续：

```bash
B=Qwen3-8B-Base
BASE="$PWD/models/$B"
```

环境和数据不需要重复准备。不同规模/路线各使用自己的名称、权重和缓存，后续不要依赖最近一次构建的全局指针。

## 继续、重跑与指定检查点

| 目的 | 操作 |
| --- | --- |
| 只运行某些阶段 | `STAGES=phase1`、`STAGES=phase2_a,phase2_b`、`STAGES=csc,cgec,ancient` 等 |
| 跳过已完成阶段 | 不显式指定该阶段输入，不设置 FORCE；有效完成指针存在时会跳过 |
| 完整重跑选中阶段 | `FORCE=true`；新训练版本，保留训练缓存 |
| 从保存的训练状态恢复 | 单阶段脚本设置 `RESUME_FROM_CHECKPOINT`；不是重跑总入口 |

第一次执行三路训练的命令显式指定了初始输入，因此原样再次执行会启动新版本，并重跑其依赖阶段。中断后不要用这一方式冒充断点恢复。

总入口的输入变量：

| 路线 / 阶段 | 输入变量 | 未指定时 |
| --- | --- | --- |
| Base General-SFT | `BASE_MODEL` / `INSTRUCTION_MODEL` | `models/<MODEL_NAME>` |
| PGCA Phase1 | `PHASE1_MODEL` | 最近一次构建指针 |
| Char Phase1 | `PHASE1_MODEL` | `models/<MODEL_NAME>` |
| Char CPT | `CPT_MODEL` | 该 Char 的 ALIGN 指针 |
| PGCA-A | `PHASE2_A_MODEL` | 该 PGCA 的 ALIGN 指针 |
| PGCA-B | `PHASE2_B_MODEL` | 该 PGCA 的 adaptation 指针 |
| Char/PGCA General-SFT | `INSTRUCTION_MODEL` | 该路线的 CPT 指针 |
| CSC / CGEC / Ancient | `CSC_MODEL` / `CGEC_MODEL` / `ANCIENT_MODEL` | 该路线的合并 INS 指针 |

例如跳过已完成的 PGCA Phase1，接着运行 A/B：

```bash
MODEL_VARIANT=pgca MODEL_NAME="${B}-Char-PGCA" \
STAGES=phase2_a,phase2_b bash scripts/train/run.sh
```

指定某个完整 INS 模型做 CSC：

```bash
MODEL_VARIANT=pgca MODEL_NAME="${B}-Char-PGCA" \
CSC_MODEL=/absolute/path/to/ins/vN/merged \
STAGES=csc bash scripts/train/run.sh
```

恢复 PGCA-B 的同一次训练：

```bash
MODEL_NAME="${B}-Char-PGCA-Align" \
MODEL=/absolute/path/to/joint/vN/checkpoint-N \
RESUME_FROM_CHECKPOINT=/absolute/path/to/joint/vN/checkpoint-N \
bash scripts/train/cpt/phase2_b.sh
```

恢复 CSC LoRA 时，脚本可从 adapter 配置读取原基座：

```bash
MODEL_NAME="${B}-Char-PGCA-Align-CPT-INS" \
RESUME_FROM_CHECKPOINT=/absolute/path/to/CSC/vN/checkpoint-N \
bash scripts/train/downstream/csc.sh
```

恢复需保持原 GPU 数、batch、数据、预算、长度、种子和缓存，并使用原 `OUT`。自定义 `TRAIN_ROOT` 或 `OUT` 时恢复命令也要带上；checkpoint 必须属于该输出目录。正式训练默认保存优化器状态，冒烟的 model-only checkpoint 不用于此类恢复。

## 缓存与输出位置

| 产物 | 默认位置 |
| --- | --- |
| 模型源码、词表、权重 | `models/<B>-Char`、`models/<B>-Char-PGCA` |
| Char 训练 | `outputs/train/<B>-Char-Align`、`outputs/train/<B>-Char-Align-CPT` |
| PGCA 训练 | `outputs/train/<B>-Char-PGCA-Align`、`outputs/train/<B>-Char-PGCA-Align-CPT/{adaptation,joint}` |
| General-SFT 与合并 | `outputs/train/<输入模型名称>-INS/{adapters,inputs,vN/merged}` |
| 下游 adapter | `outputs/train/<输入模型名称>-{CSC,CGEC,ACT}` |
| 缓存 | `outputs/cache/<模型名称>/` |
| 评估 | `outputs/evaluation/` |

`TRAIN_ROOT` 可整体修改训练根目录，评估时需传同一个值以读取指针。单阶段可通过 `OUT` 修改输出目录；模型名称与检查点路径分开填写，不能将 `checkpoint-N` 当成模型名称。

PGCA-A/B 共用 `phase2_<长度>.raw` 原始编码，分别使用 `phase2_<长度>_adaptation` 和 `phase2_<长度>_joint` prepared 视图。只改变卡数或每卡 batch 时，脚本自动复用原始编码、重建视图的末尾补齐，无需手动删除缓存或更换目录；配置一致时直接复用。重建失败会保留已有视图。

显式指定 `CACHE_DIR` 时默认 RAW 为它后面的 `.raw`，需要复用其他原始缓存时应显式设置 `RAW_CACHE`。长度、种子或 Token 预算变化仍需使用对应的新 prepared 目录。如果更换 tokenizer、输入数据或切分长度，应重新导出原始编码，不能只换 prepared 路径。

## 常见意外与处理

| 现象 | 处理 |
| --- | --- |
| 找不到 Python 3.12 / 实际是 3.9 | 回到第 1 步准备解释器，设置 PYTHON_BIN。已有错误版本的 .venv 先移到备份位置，再安装。 |
| nvidia-smi 失败 / CUDA 不可用 | 先检查驱动、容器 GPU 挂载和可见设备，再安装 Python 包；CPU 安装不能替代 GPU 实验。 |
| 依赖解析失败，Torch/vLLM 无可用组合 | 核对驱动与 CUDA 源。使用完整匹配的 wheelhouse，或由管理员升级驱动后重建环境；不要用 --no-deps 绕过依赖。 |
| undefined symbol / vLLM 扩展导入失败 | 检查实际 Torch/CUDA 与 vLLM wheel 的二进制兼容性；使用匹配的 vLLM wheel，不能只看 pip check 是否通过。 |
| 模块缺失 / PreTrainedConfig 等导入失败 | 确认使用项目 .venv 解释器；检查实际安装包与代码 API。旧环境不会因重跑而自动全局升级，需修复不兼容包后重新执行导入检查。 |
| DNS、连接镜像超时 | 检查国内端点连通性；环境脚本已隔离额外包索引。模型与数据下载重试同一目录，或准备离线 wheel/数据缓存。 |
| 训练提示没有 JSONL | 完成外层数据解压及预训练分片解压，排除 data/data 嵌套。损坏的包先重新取得。 |
| 构建校验失败 | 查看 Char/PGCA 输出中的 reports；确认原基座、汉字资源、词表/embedding/特殊 token 映射。修正原因后重建，不绕过校验继续训练。 |
| CUDA OOM | 区分训练或推理；先减对应的 TRAIN_BATCH_SIZE、EVAL_BATCH_SIZE 或 BATCH_SIZE。训练需按目标有效 batch 调整梯度累积；卡数/batch 改变时自动重建缓存视图。模型状态本身仍装不下时需分片训练适配，当前没有可直接生效的 ZeRO/FSDP 开关。 |
| Map 阶段退出 / Killed | 查看实际阶段 .log 的退出码、信号和容器 OOM 增量。CPT 可同时降低 DATASET_NUM_PROC 和 ENCODING_BATCH_SIZE，控制并发与单批中间结果；单进程编码会在当前进程执行。不能仅凭进度条判断是内存还是崩溃。 |
| 修改卡数/batch 后重新准备缓存 | 正常行为：自动复用 RAW_CACHE 重建 prepared 视图，不重新编码。若仍提示 geometry mismatch，请同步最新的 prepare_data.py。 |
| raw cache incomplete | 保留原目录，用 RAW_CACHE 指向一个新的导出位置重试；完整 raw 的准备失败可直接重试。 |
| address already in use | 默认端口自动分配；需要手动指定时换 MASTER_PORT。不要终止不属于本任务的进程。 |
| device ordinal / TP 卡数错误 | 检查 CUDA_VISIBLE_DEVICES、NPROC_PER_NODE、TENSOR_PARALLEL_SIZE。进程内 cuda:0 是可见列表中的第一张卡。单卡 vLLM 设置 TP=1；HF 不使用该 TP。 |
| checkpoint 指针缺失 | 确认上游阶段成功、MODEL_NAME 与 TRAIN_ROOT 一致。需要从已有结果继续时显式传对应阶段的输入变量。 |
| 验证 loss 为 NaN | 查看有效监督数、标签切分与 logits 是否有限；无效监督和数值问题分开定位。检查选优报告，不能依赖无效 eval_loss 选 best。 |
| 生成持续重复、全部 length 结束 / Dev 验收失败 | 先看本轮 `dev_check/vN/report.json` 与 `samples.jsonl`，区分 EOS 监督、adapter、Cache 和生成质量失败。检查参考是否超过预算；不能只增大生成上限解决模型重复。 |
| CSC 推理完成但评分退出 | 保留已有预测，修复评分问题后以 `RUN_DIR=原结果目录 STAGE=score` 重跑 `scripts/evaluation/csc/run.sh`。评分自动从 raw 重建清理视图，无须重新推理；长输出按原样计入评分。 |
| 评估缺 args.json / 插件路径失效 | 使用对应 SFT adapter，保留其训练参数及可访问的插件源码。迁移后修正插件路径，不能用猜测模板替代。 |
| FCGEC test 没有分数 | 公开 test 无本地 gold，只导出提交文件；本地评分用 valid。 |
| Fuxi 结果 pending | 补充裁判接口后对原 RUN_DIR 执行 judge，再执行 score；不需要重新训练。 |
| 重复运行出现新 vN | 这是新版本输出。若要继续同一次训练，使用 resume；继续已有评估，使用 RUN_DIR 和 infer/score。 |

数据读取、缓存和训练会在阶段日志中分开计时。日志中的 `container_oom_kill_delta` 是容器范围计数，不是对某个进程的单独归因。

继续已有的 CSC 推理与评分示例：

```bash
MODEL=/absolute/path/to/base-or-cpt \
LORA=/absolute/path/to/CSC/adapter-checkpoint \
RUN_DIR=/absolute/path/to/evaluation/vN STAGE=infer \
bash scripts/evaluation/csc/run.sh

RUN_DIR=/absolute/path/to/evaluation/vN STAGE=score \
bash scripts/evaluation/csc/run.sh
```

保持原模型、adapter、输入与生成设置。CGEC 同时保留原 DATASET/SPLIT；古汉语保留 DATASET/FEWSHOT。为已有 Fuxi 预测补裁判后需重新评分：

```bash
RUN_DIR=/absolute/path/to/fuxi/vN DATASET=fuxi STAGE=judge \
bash scripts/evaluation/ancient/run.sh

RUN_DIR=/absolute/path/to/fuxi/vN DATASET=fuxi STAGE=score \
bash scripts/evaluation/ancient/run.sh
```

上述 judge 命令需已配置 JUDGE_MODEL/JUDGE_BASE_URL。实际通过需以完整预测、评分文件和对应检查点记录为准，不能只凭目录存在或命令退出码判断模型效果。

## 代码目录

```text
src/                         词表、embedding、Qwen3-PGCA 模型
scripts/environment/         两套环境的安装入口
scripts/model_build/         Char 与 PGCA 构建
scripts/smoke/               集中小规模全流程
scripts/train/               三路正式训练与检查点衔接
scripts/evaluation/          通用和下游评估
requirements/                不固定版本的普通包依赖
```

本仓库不包含完整语料生产或所有研究消融脚本。安装/入口检查与少步冒烟不等于已经完成目标机器上的完整模型训练和正式评测。

## main 的研究与数据处理入口

本分支同步 master 的正常实验实现，并保留原 main 已跟踪的数据构建、诊断、验证、消融资料与历史测试。旧研究入口按其各自文档使用，历史测试和脚本没有在本轮整体重构；正常训练和评估以本 README 的新入口为准。

指令数据清洗与去污染：

```bash
.venv/train/bin/python -m pip install pyahocorasick -i https://pypi.tuna.tsinghua.edu.cn/simple
.venv/train/bin/python -B -m scripts.data_factory.instruction.prepare
```

原始文件、混合配置及成品发布见 [指令数据准备](scripts/data_factory/instruction/README.md)。只有最终的 data/instruction/train.jsonl、dev.jsonl 需要随正式数据包发布；不用把 raw、prepared 或机器路径指针打进数据包。
