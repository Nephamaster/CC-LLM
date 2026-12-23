# CC-LLM 大规模模型实验执行指南

适用单机、多张支持 BF16 的 NVIDIA GPU。只跑稠密 Qwen3 Base 的级联 PGCA 主线，每个规模独立运行。当前支持的合作范围是 4B、8B、14B。请勿将 Qwen3.5、MoE、量化或 Instruct 模型当作 Base。

建议按 **4B → 8B → 14B** 依次执行。每个规模都先安装环境、跑 GPU 冒烟、反馈结果，确认后再正式训练和评估。人工执行从第 1 节开始，无需 AI。

## 开始前确认的信息

| 必填项 | 示例 |
|---|---|
| 交付目录和新工作目录 | /mnt/delivery 和 /mnt/work/cc-4b |
| 完整本地 Base 目录，含分片、config 和 tokenizer | /mnt/models/Qwen3-4B-Base |
| 获准使用的空闲 GPU 编号 | 0,1,2,3,4,5,6,7 |
| 目标与授权 | 只跑冒烟，或冒烟通过后启动正式实验 |
| 存储配额、可用时段、结果交接位置 | 由机器所有者提供 |

下段可直接复制给 AI，先替换方括号。

> 请在 [交付目录] 检查所有交付包，按 HANDOFF.md 和 README.md 在 [空工作目录] 执行。Base 路径为 [绝对路径]，只使用 [GPU 编号]，目标为 [仅冒烟 / 冒烟通过后正式实验]，可用存储和时间为 [配额与时段]。先核对模型、GPU 占用和依赖，使用独立 tmux。按包内容合并数据，保留原始文件。执行环境安装和 GPU 冒烟，检查 summary.json 和各阶段日志。失败时先报告第一个失败的步骤、原始异常、证据路径和最小修复建议，禁止跳过阶段、修改正式协议或覆盖旧结果。若获准正式运行，确认所有预训练分片完整解压后从干净的正式输出目录开始。CSC 只能在 INS 合并并完成 CSC 训练后评测。返回运行目录、对应权重、分阶段状态、警告、指标文件路径和未验证项。不得把冒烟分数作为正式结果，不得对外上传数据、模型或密钥。

## 1. 清点与解包

先用 tar -tf 检查归档清单，zstd 包使用 tar --zstd -tf。按内容判断用途，包数可以变化。只使用可信归档，遇到绝对路径、上级路径、同路径不同内容或多个代码版本，先停下核对。只将同一交付版本解到新目录。

| 归档内容 | 放置方式 |
|---|---|
| run.sh、scripts、requirements、src | 解到项目根目录，确认 run.sh 就在根目录 |
| data/model_build、pretrain、instruction、downstream、evaluation | 保留 data/ 这一层，解到同一项目根目录 |
| GAOKAO、YACSC、FASPell、CMMLU 等增补 | 解到项目根目录。仅当主包已包含全部增补内容时才可省略 |
| 增补包内的 `data/evaluation/cmmlu/cmmlu_v1_0_1.zip` | 保持 ZIP 原样，冒烟和正式评估均自动读取，无需另行下载或配置 |
| 可选的模型或离线 wheels | 放到单独位置，分别设置 BASE_MODEL 或 WHEELHOUSE |

当前交付包的示例在全新 Bash 会话执行。不同规模请换工作目录和模型路径。未分配的卡不能使用。

```bash
tmux new -s partner-4b
# 在 tmux 内继续
set -eo pipefail
D=/mnt/delivery
WORK=/mnt/work/cc-4b
mkdir "$WORK"
cd "$WORK"
tar -xzf "$D/CC-LLM-partner.tar.gz"
tar --zstd -xf "$D/CC-LLM-data.tar.zst"
tar -xzf "$D/CC-LLM-eval-supplement.tar.gz"  # 当前增补包
ls run.sh data/{model_build,pretrain,instruction,downstream/csc,evaluation}
```

## 2. 环境和 GPU 冒烟

### 2.1 检查机器

需要 Linux x86_64、Python 3.12（带 venv）、GNU tar、xz、zstd、tmux、nvidia-smi。先在目标作业环境中执行以下命令。

```bash
nvidia-smi
free -h
df -h .
python3.12 --version
```

记录显卡型号、驱动、获准使用的空闲卡号、每卡剩余显存、CPU 可用内存及实际磁盘配额。共享盘的 `df` 不能代表个人配额。短训练也会保存完整权重和优化器分片，多个断点可能占用数百 GiB，14B 应按 TiB 级预估。若资源不确定，先把上述输出和作业配额发给项目负责人。

### 2.2 选择预训练分片策略

**ZeRO-2 是脚本默认值，不是硬件要求。** 根据模型规模、可用卡数和每卡剩余显存选一项，冒烟与正式训练用同一配置。

| SHARDING | 每卡保留的训练状态 | 适用条件 |
|---|---|---|
| `ddp` | 完整参数、梯度和优化器状态 | 单卡能容纳完整副本及激活时使用。增加卡数不会分摊这些副本 |
| `zero2` | 完整参数，梯度和优化器状态跨卡分片 | 单卡放得下模型参数，需要分摊其他训练状态时优先试 |
| `zero3` | 参数、梯度和优化器状态都跨卡分片 | ZeRO-2 显存不足时尝试，可能增加通信开销 |

下表按同一台机器上空闲的 **80 GB 显卡** 给出首次尝试建议，尚未逐项实卡验证。激活、临时张量和新增音形参数也占显存，短样本通过不保证正式长度能放下。

| 可用 GPU | Qwen3-4B-Base | Qwen3-8B-Base | Qwen3-14B-Base |
|---|---|---|---|
| 2 × 80 GB | `zero2` | `zero3`，可能仍不足 | 暂不建议 |
| 4 × 80 GB | `zero2` | `zero2` | `zero3` |
| 8 × 80 GB | `zero2` | `zero2` | `zero3` |

分片只作用于 Phase1、Phase2-A、Phase2-B。INS 和 CSC 使用 LoRA DDP，评估默认使用第一张可见卡。若这几步显存不足，调整预训练分片无法解决。

### 2.3 配置环境变量

以下以 4B、8 张空闲卡为例。替换模型路径、卡号和 `SHARDING`。新终端重新进入项目根目录并执行本段。请在干净的 Bash 会话中运行，避免继承旧实验的路径、预算或断点。

```bash
export PYTHON_BIN="$(command -v python3.12)"
export BASE_MODEL=/mnt/models/Qwen3-4B-Base
export BASE_MODEL_NAME="$(basename "$BASE_MODEL")"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SHARDING=zero2
export TRAIN_BATCH_SIZE=1
export EVAL_BATCH_SIZE=1
export DEV_CHECK_MODE=required
export HF_ENDPOINT=https://hf-mirror.com
# 离线安装依赖时另设 WHEELHOUSE，指向完整的本地 wheel 目录
test -s "$BASE_MODEL/config.json"
```

`TRAIN_BATCH_SIZE` 和 `EVAL_BATCH_SIZE` 分别是每卡训练和验证批量，建议从 1 开始。正式训练默认按目标全局批量、卡数和每卡训练批量自动向上取整计算梯度累积步数，保留 `GRAD_ACCUMULATION` 未设置即可。

### 2.4 安装环境

```bash
set -o pipefail
bash run.sh env 2>&1 | tee "environment-$(date +%Y%m%d-%H%M%S).log"
```

脚本会创建 `.venv/train` 和 `.venv/evaluation`，根据驱动能力和镜像可用渠道选择 PyTorch。两套环境均安装成功后再继续。

### 2.5 执行 GPU 冒烟

```bash
bash run.sh smoke
```

**请将本次 summary.json 发给项目负责人。** 未获正式运行授权时，等确认后再执行第 3 节。若失败，一并提供失败步骤的日志和 logs/error.log。

同一项目根目录再次运行冒烟会新建 output/smoke/vN。启动即打印 summary.json 的绝对路径。可以在另一终端查看最新阶段和日志。重新连接 tmux 用 tmux attach -t partner-4b。

```bash
cd /mnt/work/cc-4b
S=$(ls -dt output/smoke/v*/ | head -n 1)
cat "$S/summary.json"
ls -lt "$S/logs"
```

| 步骤 | 检查范围 |
|---|---|
| hardware、train_gpu、evaluation_gpu | 卡可见性、BF16 矩阵运算、版本和训练分片依赖 |
| sample、cmmlu_data | 读取小样本和 67 科 CMMLU。允许直接读未展开的预训练 tar.xz |
| build | 实际 Base → Char → 三级 PGCA，权重重载及 Cache 校验 |
| phase1、resume | 训练一步，保存优化器和随机状态，再从同一断点恢复到第 2 步 |
| phase2_a、phase2_b | 在短样本上按有效目标实行 60:40，分别跑到预算结束 |
| instruction、csc | 各一步，INS 先合并与检查，再训练独立 CSC LoRA |
| eval_ppl、eval_cmmlu、eval_gaokao、eval_csc | 首卡串行跑三模型六域 PPL、每科一题、每份客观卷一组、每份 CSC 文件一条 |

冒烟每卡 batch 1，梯度累积 1，关闭 warmup，Dev 与生成题最多生成 32 个 token。只在冒烟子进程内启用 Dev report 模式。质量未达标列入 quality_warnings，完整性错误仍失败。短样本无法验证正式长度峰值、长训稳定性或模型质量。

- status 为 failed 时看 steps 中失败项的 log 和 logs/error.log。running 长期不更新时检查 tmux、进程和磁盘，强制终止可能来不及更新状态。先查第一处异常，再看分布式汇总。修复后从原项目重新跑 smoke。
- OOM 时先确认实际空闲显存和出错阶段。预训练可改用 SHARDING=zero3 后重新冒烟。该选项不分片 INS、CSC 和单卡推理。CPU 进程被杀需检查内存配额。CMMLU 失败先核对增补包的解压位置。禁止自动降级为 CPU 或跳过验证。
- status 为 passed 时检查质量告警及输出路径。保留 summary.json、logs、各阶段报告，确认磁盘余量。冒烟代码快照、权重和缓存都在本次 vN 内。不要从 vN 目录启动正式训练。

## 3. 正式实验

只在获准正式运行时执行。回到项目根目录，确认当前 shell 的模型、卡号和分片设置与通过的冒烟一致。新终端重新 export。下面按本次交付的 6 + 58 个分片核对。每个压缩分片只解压至同目录，若已有同名文件先核实是否完整，勿覆盖。

```bash
set -eo pipefail
for folder in data/pretrain/{phase1,phase2}/train; do
    for file in "$folder"/*.tar.xz; do
        [[ -f "$file" ]] || continue
        target="${file%.tar.xz}.jsonl"
        if [[ -e "$target" ]]; then
            tar -xJOf "$file" -- "$(basename "$target")" | cmp - "$target"
        else
            tar -xJkf "$file" -C "$folder" -- "$(basename "$target")"
        fi
        test -s "$target"
    done
done
test "$(find data/pretrain/phase1/train -maxdepth 1 -name '*.jsonl' -size +0c | wc -l)" -eq 6
test "$(find data/pretrain/phase2/train -maxdepth 1 -name '*.jsonl' -size +0c | wc -l)" -eq 58
```

确认上面两项计数检查都成功，再启动正式实验。若 shell 已退出，请重新进入项目根目录并执行第 2.3 节。

```bash
set -o pipefail
bash run.sh all 2>&1 | tee "formal-$(date +%Y%m%d-%H%M%S).log"
```

### 3.1 正式执行顺序

| 阶段 | 使用的模型和执行内容 |
|---|---|
| 构建 | 原始 Base → 字符词表与嵌入迁移 → 三级级联 PGCA |
| Phase1 | 关闭音形分支，训练主干完成语义对齐 |
| Phase2-A | 从 Phase1 选优权重开始，前 60% 有效监督目标仅训练音形分支 |
| Phase2-B | 从 A 末步开始，后 40% 有效监督目标全参统一低学习率训练，关闭辅助任务 |
| INS | 使用 B 的预算末步做指令微调，合并 LoRA 并检查完整模型 |
| CSC | 使用合并后的 INS，重新初始化并训练独立的纠错 LoRA |
| 评估 | 按下表加载对应权重，默认在第一张可见卡上依次执行 |

| 评测 | 对应权重 |
|---|---|
| 六域 PPL | 原始 Base、刚构建的 Char-PGCA、Phase1 对齐后的模型。后两者关闭 PGCA |
| CMMLU、GAOKAO 客观题 | 合并后的 INS 完整模型 |
| CSC 全部测试集 | 同一份 INS 完整模型加上已训练并选优的 CSC LoRA，不能只用 INS |

## 4. 异常处理

| 现象 | 处理方式 |
|---|---|
| 预训练 CUDA OOM | 确认空闲显存、卡号和每卡 batch 是否为 1。若 ZeRO-2 不足，可在项目根目录执行 `export SHARDING=zero3` 后重新跑 `bash run.sh smoke`。正式训练已开始时先保留断点并反馈，勿直接换分片策略恢复旧断点 |
| INS、CSC 或评估 OOM | 记录具体阶段、模型规模、序列长度和显存占用，确认单卡能放下模型，反馈后再调整 |
| 进程突然退出或 CPU 内存不足 | 检查 `free -h`、容器内存上限及 OOM 记录。若发生在预处理，可尝试 `export DATASET_NUM_PROC=1` |
| 磁盘不足 | 暂停任务，检查配额与输出目录，勿自行删除训练断点 |
| 环境安装失败 | 提供 environment 日志、驱动信息、Python 版本和首处报错 |
| CMMLU 加载失败 | 确认增补包已解压且未误设 `CMMLU_ZIP`。仅当 ZIP 放在其他位置时设置该变量。用 `HF_HUB_OFFLINE=1 STAGE=check bash scripts/evaluation/cmmlu/run.sh` 复查 67 科、11,582 道测试题 |
| 正式训练中断 | 保留完整 checkpoint、优化器、随机状态和缓存，按 README 的分阶段恢复说明操作。保持卡数、批量和分片策略一致，直接重跑 all 不保证续上中断步 |
| 正式 Dev 检查失败或验证损失为 NaN | 暂停并保留模型、报告和训练日志，反馈后再决定。不要切换到 report 模式绕过正式验收 |
| 评估异常 | 保留对应模型路径、原始预测、运行目录和报错。先核对 INS 与 CSC 适配器是否配对，按 README 分项恢复 |

## 5. 结果交接

每完成一个规模，反馈 GPU 型号与卡数、分片策略、训练耗时、峰值显存、完成情况及异常。只从正式 `output/current/evaluation/` 取数。

- 提供 `environment-*.log`、`formal-*.log`、冒烟摘要和必要的故障日志。
- 从 `output/models/build/`、`output/models/train/`、`output/current/cache/` 整理模型配置、训练日志、选模、预算、合并和 Dev 验收报告。
- 保留正式评估的指标、逐条预测、CMMLU samples 和对应权重路径。模型权重、适配器、优化器及大型缓存先保留在服务器，等确认交接范围后再传输。
- 回传前脱敏，移除凭据、个人路径及未获授权的语料。不要自行修改架构、学习率、训练预算、轮次或评测协议。
