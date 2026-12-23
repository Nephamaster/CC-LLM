# CC-LLM · 合作方实验

**首次接手请先读 [HANDOFF.md](HANDOFF.md)**，其中有 AI 提示词、解包、GPU 冒烟、故障定位和正式启动步骤。

本分支只运行 **稠密 Qwen3 Base 的完整级联 PGCA 路线**。请在同一台 Linux 多卡机器上完成构建、训练和评测。使用成品数据，所有命令从仓库根目录执行。

| 评测 | 读取的权重 | 结果 |
|---|---|---|
| 六域 PPL | 原始 Base、刚构建的 Char-PGCA、Phase 1 对齐检查点 | 两个改造模型均关闭 PGCA，比较语言建模能力恢复 |
| CMMLU、GAOKAO 客观题 | Phase 2 预算末步经过 INS 微调和合并的完整模型 | CMMLU 5-shot 准确率、GAOKAO 客观题得分率 |
| CSC 四主集及迁移集 | **同一份合并 INS 模型 + 在它上面训练且由开发集选出的 CSC LoRA** | 逐句预测、字符级与句级指标、FPR |

## 1. 准备

需要 Python 3.12（含 venv）、Linux x86_64、支持 BF16 的 NVIDIA GPU、适配的驱动和足够的主机内存、磁盘空间。训练使用 ms-swift 和 PyTorch，评估使用 HF。无需安装其他源码仓库。仅加载可信的本地模型目录。

**先检查模型实际架构。** 配置应为 `model_type=qwen3`，使用非量化 Base 权重。可换用同架构的 4B、8B、14B。不要将 Instruct、AWQ、MoE 或其他代际改名后使用。27B 须先核实配置，当前不支持 `qwen3_5`、`qwen3_5_text` 等异构模型。若不符合，请先反馈模型 ID 与 config.json，不要开始长训。

把成品包解压为以下目录，权重、数据和环境均单独提供。

```text
data/
├── model_build/
│   ├── hanzi/{tghz2013.txt,common_traditional.txt,structure.tsv}
│   └── unihan/Unihan.zip 或解压后的 Unihan_*.txt
├── pretrain/
│   ├── phase1/{train,validation}/*.jsonl
│   └── phase2/{train,validation}/*.jsonl
├── instruction/{train,dev}.jsonl
├── downstream/csc/{csc_mix_dedup,cscd_dev}.jsonl
└── evaluation/
    ├── cmmlu/cmmlu_v1_0_1.zip
    ├── ppl/zh_{government,movie,general,game,tech,finance}.jsonl
    ├── csc/{cscd_test,car,cot,enc,gam,mec,new,nov}.jsonl
    ├── csc/{rSIGHAN13,rSIGHAN14,rSIGHAN15,law,med,odw}.jsonl
    ├── csc/{yacsc_with_ge,yacsc_no_ge,faspell_ocr}.jsonl
    └── gaokao/{Data/Objective_Questions, Bench/Obj_Prompt.json}
```

若预训练数据仍为 `.tar.xz`，**正式训练前解压**。冒烟可直接读取压缩分片。保留原压缩包。

具体解压和分片核对命令见 [执行卡第 3 节](HANDOFF.md#3-正式实验)。

## 2. 快速运行

以下以 4 张卡为例。将模型路径和 GPU 编号换成实际值。每个规模使用独立名称。新终端需重新设置变量。

```bash
export PYTHON_BIN="$(command -v python3.12)"
export BASE_MODEL=/absolute/path/to/Qwen3-4B-Base
export BASE_MODEL_NAME="$(basename "$BASE_MODEL")"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export SHARDING=zero2
export TRAIN_BATCH_SIZE=1
export EVAL_BATCH_SIZE=1
export DEV_CHECK_MODE=required
export HF_ENDPOINT=https://hf-mirror.com

nvidia-smi
df -h .
bash run.sh env
bash run.sh smoke
# 确认冒烟通过、完整解压数据、获得正式训练授权后另行执行
# bash run.sh all
```

`all` 依次构建、训练、评估。训练使用指定的全部卡，评估默认用第一张可见卡。可另设 `EVAL_GPU=3`。建议在 tmux 内运行。分开执行时使用下列入口。

| 命令 | 工作 |
|---|---|
| `bash run.sh env` | 创建 .venv/train 和 .venv/evaluation |
| `bash run.sh smoke` | 独立 GPU 全流程短跑，写入 output/smoke/vN，包含一次 Phase 1 断点恢复 |
| `bash run.sh build` | 构建词表、迁移嵌入、加入级联 PGCA、校验 |
| `bash run.sh train` | Phase 1 → Phase 2-A → Phase 2-B → INS → CSC |
| `CUDA_VISIBLE_DEVICES=0 bash run.sh eval` | 三组 PPL、CMMLU、GAOKAO 客观题、CSC |

环境脚本从驱动能力和镜像可用渠道选择 Torch，普通包使用清华源，Torch 使用南大镜像。可用 `TORCH_CHANNEL` 指定已确认兼容的渠道，用 `WHEELHOUSE` 指向完整离线 wheel 目录。增补包自带 `data/evaluation/cmmlu/cmmlu_v1_0_1.zip`。保持 ZIP 原样，冒烟和正式评测均可直接离线读取。显式设置 `CMMLU_ZIP` 可覆盖路径。仅当未指定且缺少本地 ZIP 时才从 HF 镜像下载。长训前建议先确认 67 个学科都能加载。

```bash
STAGE=check bash scripts/evaluation/cmmlu/run.sh
```

## 3. 训练和资源

默认取中间三分之一层注入 PGCA，按首层、首尾均值下取整、末层接入三级因果编码器。回传实际层号。Phase 1 关闭分支，Phase 2 使用普通文本 CLM，关闭辅助损失。两个阶段按移位后有效目标计数，数据不足时使用实际量。

| 阶段 | 输入和训练范围 | 长度 | 峰值学习率 | 目标全局批量 |
|---|---|---:|---:|---:|
| Phase 1 | 构建模型，对齐主干，最多 10 亿目标 | 2048 | 1e-5 | 512 |
| Phase 2-A | 对齐选优权重，冻结主干与词嵌入，训练分支，前 60% | 4096 | 5e-5 | 128 |
| Phase 2-B | A 末步，主干和分支全参统一低学习率，后 40% | 4096 | 5e-6 | 128 |
| INS | B 预算末步，rank-16 LoRA 和结束符行，1 轮 | 4096 | 1e-4 | 128 |
| CSC | 合并 INS，重新初始化 rank-16 LoRA，5 轮 | 768 | 1e-4 | 64 |

Phase 2 合计最多 100 亿有效目标。A、B 使用相同语料、长度和数据种子，训练区间不重叠。进入 INS 时使用 B 的 `budget_endpoint_model.txt`，并保存验证最佳的 `next_stage_model.txt`。对于未绑定输入嵌入和输出头的底座，INS 分别训练两行，合并后仍保持独立。CSC 按开发集最低有限损失选模。

- 默认预训练使用 DeepSpeed ZeRO-2。实测显存不足时在**新运行**中设 `SHARDING=zero3`，同时分片参数、梯度和优化器状态。能放下单卡副本时可设置 `SHARDING=ddp`。INS 和 CSC 使用 LoRA DDP。卡数由可见列表推导。
- 从每卡 1 条开始。全局批量等于卡数 × 单卡批量 × 梯度累积。默认累积步数向上取整，非整除时以日志中的实际全局批量为准。可单阶段显式传 `GRAD_ACCUMULATION`。改卡数或数据配方时使用新实验名，勿混用训练缓存或断点。
- 80 GB 是单卡容量。能否运行与卡数、峰值激活、序列长度和优化器有关。ZeRO 不覆盖单进程评估、词表迁移和 CPU 合并。FP32 缓存核验默认使用 CPU。需预留 CPU 内存和存储，尤其是每阶段保留的完整 checkpoint、ZeRO 分片及编码缓存。
- 首次在新机器上请用相同卡数和分片模式、独立模型名及小份数据跑通一次保存、恢复、合并和评估，确认峰值显存。不要将冒烟模型用于正式成绩。不要把 `MAX_STEPS` 当作 Phase 2 的 token 预算；小试应同时调小 `PHASE1_TOKENS` 和 `PHASE2_TOKENS`，使 A、B 均到达各自预算终点。

### 分阶段和恢复

```bash
STAGES=phase1 bash run.sh train
STAGES=phase2_a,phase2_b bash run.sh train
STAGES=instruction bash run.sh train
STAGES=csc bash run.sh train

# 只对中断的阶段传入断点，使用与原运行相同的卡数、精度、批量和分片设置
STAGES=phase2_b RESUME_FROM_CHECKPOINT=/absolute/path/to/checkpoint-N bash run.sh train
bash run.sh train
```

只设置 `STAGES` 时按固定依赖顺序运行。总入口复用有完成指针的阶段；无指针的中断任务需明确指定断点，否则会新建训练版本。不要清理尚未完成的优化器、调度器、随机数和 DeepSpeed 分片。新实验用独立的 `BASE_MODEL_NAME` 和构建目录。

INS 先合并再验收。若运行时已完成合并但生成检查未通过，查看 `instruction_selection.json`、`merged_check/`、`eos_merge_check.json`。不要把仅保留的 merged 目录当作正式完成。默认 `DEV_CHECK_MODE=required`；`report` 仅用于诊断，会保留质量告警，完整性错误仍阻止继续。

## 4. 评估与回传

可以在不同终端分别启动，每个终端重新设置同一个 BASE_MODEL 和 BASE_MODEL_NAME。PPL 在 Phase 1 完成后即可执行；通用测试等 INS 合并完成；CSC 必须等 CSC 适配器发布。

```bash
CUDA_VISIBLE_DEVICES=0 BENCHMARKS=ppl bash run.sh eval
CUDA_VISIBLE_DEVICES=1 BENCHMARKS=cmmlu bash run.sh eval
CUDA_VISIBLE_DEVICES=2 BENCHMARKS=gaokao bash run.sh eval
CUDA_VISIBLE_DEVICES=3 BENCHMARKS=csc bash run.sh eval
```

默认评估单卡、batch 1，可单独增大 `BATCH_SIZE`。PPL 使用窗口 2048、步长 1024，原文逐文档计分，报告六域均值及 BPB。CMMLU 67 科 5-shot，GAOKAO 只计客观题。CSC 默认包含 CSCD-NS、LEMON-v2、rSIGHAN 三年、ECSpell、YACSC 两种条件及 FASPell OCR。只跑主表可设 `CSC_DATASETS=cscd_ns,lemon_v2,sighan,ecspell`。

CSC 对原句、参考、预测做等价标点统一。标点增删或不同语义的标点仍计错。句级整句匹配；字级仅对不等长预测做 ChERRANT 替换投影，保留全部记录。FPR 分母为零时为 NA。保留未经处理的预测，避免跨评分版本直接比较。详见[评分依赖](scripts/evaluation/THIRD_PARTY.md)。

```bash
# 推理中断时明确指定原运行目录，复用成功样本，再单独计分
CUDA_VISIBLE_DEVICES=0 BENCHMARKS=csc STAGE=infer RUN_DIR=/absolute/path/to/vN bash run.sh eval
CUDA_VISIBLE_DEVICES=0 BENCHMARKS=csc STAGE=score RUN_DIR=/absolute/path/to/vN bash run.sh eval
```

| 目录 | 请保留或回传 |
|---|---|
| `output/models/build/` | 模型配置、词表与校验报告、pgca_migration_report.json |
| `output/models/train/` | 每个阶段的 logging.jsonl、训练参数、选模和预算报告、合并与 Dev 验收记录 |
| `output/current/cache/` | 各阶段 preparation_report.json，原缓存留在训练机 |
| `output/current/evaluation/` | 各运行目录的 metrics、manifest、逐条预测和 CMMLU samples |

回传时附 GPU 型号、卡数、驱动、峰值显存和实际训练耗时。先检查脱敏，移除凭据、个人路径和无权分发的原始语料。模型、适配器、优化器及大型缓存单独留存，按双方约定交接。
