# P0-02：官方Qwen3-1.7B行为参考

**学校v0已完成：[结果分析](analysis/v0/report.md)。** 两路径9/9生成IDs相同，每组8题EOS/1题换行停止，无重复或预算截断；官方也出现CLUE固定标签现象。P0-02本轮收尾，无须重复执行；下面命令保留复现用途。

本任务只推理，不训练或修改模型，不运行全量Benchmark。使用官方 **Qwen/Qwen3-1.7B**，不是Qwen3-1.7B-Base，也不读取CC-LLM的args.json/Swift训练模板。

## 学校服务器执行

同步 `experiment/p0_02_official/` 工具与冻结的 `cases.jsonl`，以及已经使用的仓库公共评估工具；保留学校现有模型和 `experiment/**/runs/`。experiment被Git忽略，不能只依赖git pull。无须把正式Benchmark原始数据再次下载到服务器。

在学校仓库根目录执行，自己传入官方完整模型目录：

```bash
GPU=1 bash experiment/p0_02_official/run.sh \
  --model /你的模型目录/Qwen3-1.7B
```

默认 `.venv/evaluation/bin/python`；如使用其他已具备Transformers、Torch、lm-evaluation-harness及HF依赖的环境，显式传 `PYTHON_CMD=/路径/python`。不需要Swift/vLLM参与本任务，也不自动安装或更改学校依赖。

如果还没有官方模型，可先使用该环境已有的HF下载命令（将目录替换为实际位置）：

```bash
.venv/evaluation/bin/hf download Qwen/Qwen3-1.7B \
  --local-dir /你的模型目录/Qwen3-1.7B
```

运行阶段只读本地模型，不会自动下载其他模型、退回Base或改用CC-LLM模板。配置、官方非思考前缀和完整权重缺失会明确失败。失败也归档，下载末尾打印的唯一 `experiment/p0_02_official/runs/vN.tar.gz` 即可；不需要下载模型权重。

## 固定对照

| 阶段 | 工作 |
|---|---|
| prepare | 原生HF Tokenizer非思考渲染、检查文本/IDs一致、上下文预算和模型元数据 |
| A | Harness-HF跑9题生成，再对48条CLUE分类样本做当前协议候选loglikelihood |
| B | 原生HF `generate` 重跑同9题，使用与A完全相同的冻结Prompt IDs |

三个阶段是独立进程，顺序使用同一张卡。A/B均单样本、BF16/SDPA、Cache On、greedy、seed42。显式覆盖官方保存的采样开关以保持本次受控对照，不添加重复惩罚、强制EOS、Token屏蔽或新的拒答提示；这是与本项目评估一致的诊断配置，不宣称是官方模型的最佳采样配置。

真实生效的greedy、Cache、EOS集合、单beam/单返回及生成预算均在 `model.generate` 边界检查。EOS概率或模型质量不因“工具执行完成”而自动判定通过。HF和Harness使用各自原生停止条件；记录原始Token和触发事件，框架处理后的文本差异另列。

### 九条生成题

复用P0-01的GSM8K 0/19/40、CMRC2018 0/1/4、SQuAD v2 0/3/6。保留原题目、few-shot消息内容、任务停止串和512/64/256 Token预算；只用官方原生 `apply_chat_template(enable_thinking=False)` 重新渲染，保留其空think非思考前缀。不把已经带ChatML的旧文本包进另一个User消息。

这不是和旧Base/Shared严格同Prompt IDs的权重消融，因为官方训练/模板不同。它提供成熟指令模型行为参考。保存完整答案供后续人工核对，不自行创造九题统一准确率；SQuAD不可回答样本需要看实际回答，不能仅凭正常停止判正确。

### CLUE标签分布诊断

AFQMC、CMNLI、WSC2020、TNEWS、IFLYTEK、CSL各取原Base正式v0记录中最先8条完整none-filter样本，共48条、1144个候选请求；不是均衡抽样，也不是代表性测试集。保留原问题、标签映射与候选顺序，用官方模板重渲染，按当前仓库原始候选loglikelihood选最大值，不改为生成标签或额外归一化。

记录所有候选分数及Harness实际context/continuation编码，公共context去重保存；summary对照官方预测、金标、原Base与可取得的Shared同题预测计数。Shared只读取指定v1中同题同标签记录，当前32/48条可用，缺失明确标记，不回退旧版本。不同输入模板和模型路线的差异不能独立归因PGCA。

CHID/C3候选随题变化，不在本次固定类别分布中；CMRC2018已包含于9题生成。这一诊断不更改任何CLUE任务定义、正式评分或正式结果；协议合法性仍由P0-04/05调研和回归解决。

## 产物与身份

`runs/vN/` 包含冻结输入、官方模型原生渲染/IDs、配置和Tokenizer/Jinja摘要、权重文件列表/大小/mtime、可取得的HF下载commit、每阶段实际依赖、加载情况、原始生成/停止事件、全部候选分数、summary及失败日志。metadata与权重stat在阶段间核对，变化就失败；未计算整份模型权重哈希，结构/EOS/模板检查不能替代完整来源证明。

每次执行分配新vN，不覆盖旧结果。缺失模型、依赖、上下文超限或配置观察失败不自动降低要求/换后端。原始输出和本轮分布只用于诊断，不写入正式Benchmark目录、不发布INS模型。

## 本地验证

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /你的测试环境/python -B -m experiment.p0_02_official.checks
```

使用无强制EOS的临时小型Qwen3真实执行Harness-HF/native生成、EOS停止观察及候选打分；生产1.7B结构检查仅在夹具准备时显式替换为tiny尺寸，不给生产CLI添加绕过选项。另检查ChatML恢复不套娃、Base错误EOS/错误尺寸拒绝、元数据变更、失败归档与不回退。

本地临时环境为Python3.14.6、Torch2.15cpu、Transformers5.19.0、lm_eval0.4.13；学校继续使用现有环境并记录实际版本。已另下载官方Tokenizer/配置（无权重），57条输入原生模板/文本IDs往返一致，最长Prompt1012 Token，见 [官方Tokenizer验证](verification/official-tokenizer.json)。这些检查不证明实际官方1.7B生成质量或学校GPU路径通过。

最终6项本地检查通过（17.599秒）：[日志](verification/checks.log)、[依赖记录](verification/environment.json)。

官方参考：[模型说明与非思考模式](https://huggingface.co/Qwen/Qwen3-1.7B#switching-between-thinking-and-non-thinking-mode)、[官方配置](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/config.json)。本地Tokenizer核查版本见verification记录，运行时以用户提供的本地权重及元数据为准。
