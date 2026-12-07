# EOS输出行与梯度专项

用户在P0-03收尾后明确授权的新专项：验证EOS相关输出行是否相同且被冻结，并核对EOS监督的梯度去向。仅做CPU行审计和单批次反向传播，**优化器更新0次、模型导出0次，不启动小规模A/B或全量重训**。

**学校v0六阶段已完成：[结果分析](analysis/v0/report.md)。** 已确认相同且冻结的im_end/im_start输出行构成结构性选择约束；新增共享EOS行梯度可达、初始函数不变。训练修复仍未执行/验收，以下命令仅供复现，无需再次运行。

## 学校服务器操作

1. 同步整个 `experiment/p0_03_token_rows/`。复用现有 `p0_03_closeout`、`p0_03_eos`、`p0_03_merge`、`p0_01_generation`及scripts；不改这些工具的运行逻辑。experiment目录被Git忽略，单独git pull不包含新增文件。
2. 在学校仓库根目录，选空闲卡执行：

   ```bash
   GPU=1 bash experiment/p0_03_token_rows/run.sh
   ```

   默认 `.venv/train/bin/python`，读取已有 `experiment/p0_03_closeout/runs/v0` 的spec、冻结样本和FP32向量，不扫描/重编码训练集。若当时运行版本不同，显式加 `--closeout-run experiment/p0_03_closeout/runs/实际版本`，不自动选择最新。
3. 下载终端最后打印的 `experiment/p0_03_token_rows/runs/vN.tar.gz`。包含所有报告、初始logits及失败日志，不用下载权重。缺失/失败会记录并继续其他任务；硬杀可能来不及归档，原vN目录仍保留。

## 固定检查

| 阶段 | 范围 |
|---|---|
| CPU权重行审计 | Base原source/INS、Shared-CPT/INS；仅读取上轮95/23个同logit候选及im_start/im_end/endoftext、异常标记首Token行 |
| 来源对照 | Shared特殊Token按语义对应原Base行；当前new2old文件若存在则核对，不冒充历史构建来源证明 |
| 原LoRA梯度 | 严格加载当前Base1641、Shared1000的原adapter，按原sft_report恢复可训练参数集合，包括保持辅助头冻结 |
| 新EOS行梯度 | 原LoRA完全相同，额外初始化1个EOS行参数；PEFT将该参数共享到输入Embedding和输出head，base矩阵仍冻结 |
| 每版损失 | 同一条固定Train/1，分别完整SFT和EOS-only，各前向/反向1次；重置seed42、非重入梯度检查点、无Cache |
| 初始函数核对 | 两版本在Train/1、Dev/4的EOS前缀上先做eval前向，保存完整logits，检查新增参数初始化没有改变起点 |
| 不更新检查 | 反向后检查全部可训练参数和选定base行仍与初始值相同，无optimizer/训练循环/save_pretrained |

共2个CPU行任务、4个梯度任务，最多8次backward；顺序独立进程，一次一个GPU模型。Dev/4只用于初始eval对照，不参与backward。model.train仅启用训练态前向/dropout，未调用Trainer.train；这里计算梯度，不产生新训练权重。

CPU通过safetensors切片读取候选行，不加载完整模型；支持单文件/索引分片，单文件优先。检查实际行数值、max/L2差、norm/cosine、输出bias、source/INS行一致性；lm_head省略时只在config声明绑定时使用Embedding别名。实际运行时另检查base矩阵共享地址以及新增EOS参数共享对象，不能仅凭tie_word_embeddings字段宣称绑定。

旧adapter没有新增Token行状态。工具先从原Embedding值初始化新参数，再加载并逐项核对旧LoRA全部键和值，不让随机初始化或漏载进入对照。PEFT可能提示ensure_weight_tying未在LoRA target_modules中找到绑定层；程序仍会检查Token行参数的实际共享关系，未绑定直接失败。

## 输出与解释

`summary.md/json`汇总三阶段状态与初始logits比较。每模型：

- `spec.json/samples.json`：来源、候选ID、两条既有冻结输入和原loss设置。
- `rows/rows.json`：source/INS行相等集合、EOS与更小ID同分行的raw argmax约束、Base来源对照。只检查指定候选，非全词表重复行普查。
- `original|eos_row/model.json`：原adapter值验证、原可训练集合、实际绑定/参数dtype/元素数。
- `original|eos_row/gradients.json`：完整SFT/EOS-only两组梯度范数、非有限项、冻结矩阵grad状态、参数未更新证据。
- `initial_logits.pt`：仅两个前缀向量，无模型权重或原始大梯度导出。

新增EOS参数同时接收输入Embedding路径和输出head路径的梯度。工具另在head前向/反向hook中记录EOS监督位置的隐藏状态及logit导数，用链式法则核算EOS/im_start输出行贡献，避免把合并梯度全归因于输出层。EOS-only覆盖全部有效损失位置；full_sft记录的是其中EOS位置的贡献。

full_sft与EOS-only各按自身有效目标数取平均，未作历史DDP/累积/裁剪重放，不能用两者范数比直接推算历史贡献或EOS应加权多少。单条Train参考也不证明所有PGCA支路梯度充分，更不证明新EOS行能够在未见Dev上学会终止。

行相同且冻结、梯度可达、训练修复成功是三个不同结论。此次最多验证前两项；无自动A/B训练、权重更新、环境升级或BAAI操作。

## 本地验证

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 \
  /tmp/cc-p003-closeout-env/bin/python -B -m experiment.p0_03_token_rows.checks
```

真实小型Qwen3/非零LoRA/PGCA、实际Swift backward和PEFT绑定Token参数；包含三阶段子进程入口到归档全链、精确/近似行区分、分片缺失及单文件优先、参数不更新。CPU验证不等于学校1.7B权重/实卡验收。

最终6项检查通过（36.889秒），两CLI帮助与bash语法检查通过。[验证日志](verification/checks.log)。
