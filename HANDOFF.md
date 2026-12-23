# 合作方执行卡

适用单机、多张支持 BF16 的 NVIDIA GPU。只跑稠密 Qwen3 Base 的级联 PGCA 主线，每个规模独立运行。当前支持的合作范围是 4B、8B、14B。请勿将 Qwen3.5、MoE、量化或 Instruct 模型当作 Base。

## 交给执行者的信息

| 必填项 | 示例 |
|---|---|
| 交付目录和新工作目录 | /mnt/delivery 和 /mnt/work/cc-4b |
| 完整本地 Base 目录，含分片、config 和 tokenizer | /mnt/models/Qwen3-4B-Base |
| 获准使用的空闲 GPU 编号 | 0,1,2,3 |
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
| GAOKAO、YACSC、FASPell 等增补 | 若主包已包含则无需重复解压。最终路径以 README 数据树为准 |
| 可选的 cmmlu_v1_0_1.zip | 保留 ZIP，环境变量 CMMLU_ZIP 指向绝对路径。未指定时需要联网访问 HF 镜像 |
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
tar --zstd -xf "$D/CC-LLM-full-data.tar.zst"
tar -xzf "$D/CC-LLM-eval-supplement.tar.gz"  # 当前增补包
ls run.sh data/{model_build,pretrain,instruction,downstream/csc,evaluation}
```

## 2. 环境和 GPU 冒烟

需要 Linux、Python 3.12（带 venv）、GNU tar、xz、zstd、tmux、nvidia-smi。提前确认驱动、卡数、CPU 内存与实际磁盘配额。短训练也会保存完整权重和优化器分片，多个完整断点可能占用数百 GiB，14B 应按 TiB 级预估并核对实际可用配额。共享盘的 df 不能代表个人配额。单卡 80 GiB 不能保证整条链路可运行。

```bash
export PYTHON_BIN="$(command -v python3.12)"
export BASE_MODEL=/mnt/models/Qwen3-4B-Base
export BASE_MODEL_NAME="$(basename "$BASE_MODEL")"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export SHARDING=zero2
export HF_ENDPOINT=https://hf-mirror.com
# 离线时另外指定 WHEELHOUSE 和 CMMLU_ZIP 的绝对路径
nvidia-smi
free -h
df -h .
bash run.sh env 2>&1 | tee environment.log
bash run.sh smoke
```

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
- OOM 时先确认实际空闲显存和出错阶段。预训练可改用 SHARDING=zero3 后重新冒烟。该选项不分片 INS、CSC 和单卡推理。CPU 进程被杀需检查内存配额。CMMLU 失败先核对 ZIP 或网络。禁止自动降级为 CPU 或跳过验证。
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
export DEV_CHECK_MODE=required TRAIN_BATCH_SIZE=1 EVAL_BATCH_SIZE=1
bash run.sh all 2>&1 | tee "formal-$(date +%Y%m%d-%H%M%S).log"
```

正式评测范围、断点续跑和交接清单见 README.md。只从正式 output/current/evaluation 取数。回传前检查日志中的样本、路径和凭据，避免外传未获授权的内容。
