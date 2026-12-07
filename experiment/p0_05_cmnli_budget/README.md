# 官方CMNLI：128/512 Token与实际停止原因

**学校v0已完成：[分析](analysis/v0/report.md)、[独立审计](analysis/v0/audit.json)。** 128档8/8长度截断；512档8/8自然EOS、7/8有效选项、4/8正确。两档原始Token前缀和非预算配置相同，128档复现v3。这组对照可收尾，以下命令保留诊断复现用途；后续正式版本接入见下一段。

**后续实施：** 已新增正式`full-v3`协议，仅CMNLI预算512，抽取器保持；[实施与验证](../../Checkpoint/2026-11-30-p0-05-cmnli512-protocol.md)、[正式入口说明](../../scripts/evaluation/lmeh/README.md)。本目录的固定128/512诊断和原始结论保留，不改写为新正式九任务成绩。

只做已确定的下一步：官方Qwen3-1.7B，同v3的8题，比较128/512新Token预算。题目、gold、User消息、原生非思考模板、seed42和first-capital抽取器固定；HF/BF16/SDPA/batch1/Cache On。只加载一次模型、共16次生成，无训练，不运行Base/Shared或全量评测，不修改正式CLUE协议。

## 学校执行

同步整个`experiment/p0_05_cmnli_budget/`，包含`cases.jsonl`、`inputs.json`；该目录被Git忽略，不能只git pull。冻结输入已包含v3原题、Prompt文本/IDs及128档输出，学校无需再下载数据集、v3全包或NLTK资源。复用此前学校已有的`experiment/p0_01_generation/`、`experiment/p0_02_official/worker.py`和仓库公共评测模块。

在学校仓库根目录执行，路径沿用v3官方模型，也可以自行传其他本地完整官方目录：

```bash
GPU=1 bash experiment/p0_05_cmnli_budget/run.sh \
  --model /mnt/disk4t/heyuxuan/data/models/Qwen/Qwen3-1.7B
```

默认`.venv/evaluation/bin/python`；需要时显式设置`PYTHON_CMD=/你的环境/python`。不安装或升级学校依赖。输入必须逐ID匹配v3；官方模型形状/EOS/模板不匹配、权重缺失或512档超上下文，会明确失败。不会改模板、截题、强制EOS、临时改抽取或退回其他模型。

成功或失败后只保留并打印`experiment/p0_05_cmnli_budget/runs/vN/`，不再自动打包。需要新结果时同步整个目录到本地；现有历史压缩包保留。不需要下载模型或重新运行三模型v3。

## 读取结果

- `budget128/generations.jsonl`、`budget512/generations.jsonl`：原始输出Token IDs/未清理文本、Harness处理文本、有效生成配置、实际EOS/长度上限/停止串事件、Prompt IDs检查。
- `summary.json`：两档有效选项及正确数、各停止事件计数、配对Token前缀/非预算配置是否相同、128档是否复现v3、512档是否从invalid转为有效选项。
- `model.json`、`runtime.json`、`experiment.json`：模型配置/Tokenizer摘要、权重stat（非完整权重哈希）、实际依赖、工具与输入摘要；`worker.log`保留失败。

`complete`表示16条记录收集完整；`all_pairs_controlled`表示8对Prompt IDs、生成前缀和非预算配置均一致。若未形成受控配对，入口返回非零，但仍保留目录供分析。`baseline_128_text_matches`应为8；不一致先查环境/模型来源，不能直接归因预算。EOS与长度事件可能同一步触发，统计可以重叠，`budget_only`只计算仅长度事件的样例。

本轮只诊断当前128预算是否让模型尚未输出选项；即便512分数更高，也不自行把它选为正式预算或据此宣称语义能力提升。

## 本地验证

7项原检查覆盖实际合成小型HF在两档预算下的自然EOS/长度停止与原始Token前缀、固定八题、输入不符提前拒绝、正式模型形状守卫及失败产物保留。移除自动打包后另跑了[5项定向检查](verification/no_auto_archive/checks.log)，验证目录保留且不生成压缩包。测试中的小模型只在测试内替换官方尺寸守卫，生产CLI没有绕过选项。

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /你的测试环境/python -B -m experiment.p0_05_cmnli_budget.checks
```

[原检查日志](verification/checks.log)、[环境与范围](verification/environment.json)、[真实官方Tokenizer核查](verification/official-tokenizer.json)、[实施记录](../../Checkpoint/2026-11-30-p0-05-cmnli-budget.md)。学校本次真实1.7B/GPU结果与本地小模型检查分开记录，见上述v0报告。
