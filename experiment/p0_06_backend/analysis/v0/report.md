# P0-06 v0未完成：Ninja命令不可见，HF结果可保留

**prepare和HF五例已完成；vLLM在构造引擎时退出，尚无vLLM样本分数，verify未执行。** 根因是FlashInfer采样模块JIT启动`ninja`时抛`FileNotFoundError`，外层才包装成Engine core initialization failed。原始[v0 summary](../../runs/v0/summary.json)及[worker.log](../../runs/v0/vllm/worker.log)保留。

## 根因与范围

异常路径为`LLM.__init__ → determine_available_memory → profile_run → _dummy_sampler_run → flashinfer.sampling.get_sampling_module → run_ninja → subprocess.run('ninja')`。这里的`_sample_random`属于引擎初始化的dummy预热，五例的实际SamplingParams尚未构造，不能据此认定本实验greedy失效；也没有证据把此次失败归为OOM或模型权重错误。

新P0-06入口通过绝对路径启动评测Python，却漏了旧P0-01入口已有的“把Python环境bin加入PATH”。这是明确的启动脚本遗漏。日志没有证明Ninja包未安装，只证明子进程找不到可执行命令；也未证明NVCC等其余JIT依赖齐全。[FlashInfer安装说明](https://docs.flashinfer.ai/installation.html)区分JIT与匹配版本预编译组件，本次不自动安装、升级或下载其他内核包，也不更换采样后端绕过错误。

## 当前HF记录已经说明什么

[HF scores](../../runs/v0/hf/scores.jsonl)中的五例输入IDs与冻结共同前缀相同，完整前缀Cache Off/On的记录（含Top20、tracked分数、排名和归一化统计）5/5相同；完整前缀与逐Token Cache路径则有4/5的argmax变化。

下表间隔均为`logit(历史vLLM Token) - logit(历史HF Token)`，不是模型准确率。

| 样本 | 历史vLLM/HF Token | 当前HF完整前缀（Off/On） | 当前HF逐Token Cache | 完整/逐Token间隔 |
|---|---|---:|---:|---|
| GSM8K/19 | 7941 / 1249 | 1249 | 1249 | 0 / 0 |
| CMRC/1 | 100853 / 117975 | 100853 | 117975 | +0.125 / -0.0625 |
| SQuAD/0 | 576 / 20317 | 576 | 20317 | 0 / -0.0625 |
| SQuAD/3 | 807 / 862 | 807 | 862 | 0 / -0.25 |
| SQuAD/6 | 2337 / 304 | 2337 | 304 | +0.25 / 0 |

逐Token HF的选择5/5复现历史HF；完整前缀HF的选择4/5与历史vLLM Token相同。部分分数是BF16输出下的精确同分，不能一概称为强弱概率差。证据更指向“完整prefill与逐Token执行路径差异”值得核查，而非仅`use_cache`布尔开关。**当前vLLM没有分数，尚不能作跨后端结论或认定KV内容错误。** [只读审计](audit.json)、[脚本](audit.py)。

## 下载缺项与存储修复

本地下载缺HF的0.pt..4.pt。已只读取SFTP配置的ignore字段，发现`*.pt`被忽略；连接/凭据设置未修改。HF阶段成功时这些文件已写在学校原run中，当前本地不能据JSON重建全词表误差。

后续分数向量改用原始FP32 `.npy`（不是run压缩包、无pickle、无损数值），避免当前忽略规则漏传；读取器兼容旧`.pt`。`--resume-from`在新vN中核对旧prepare/HF完成状态、共同前缀、权重完整SHA、同GPU选择、Torch/Transformers/Tokenizer版本及关键forward源码，再将旧向量无损转存到新run。学校旧v0不改写、不移动，旧失败日志保留；缺源向量或身份变化时拒绝复用，不偷偷补造或重复HF。

## 启动与续跑修复

1. Shell和子进程环境均加入当前解释器bin路径。
2. 新environment阶段先验证Ninja可执行，并调用已安装FlashInfer的实际sampling-module构建/加载，编译问题在模型加载前暴露；记录版本/命令路径和失败，不自动改依赖或引擎参数。
3. 续跑仅执行environment、vLLM、verify，重用已成功的prepare/HF。依旧同一卡、完整权重SHA结束核对、不打包目录。

本地验证包含真实CPU HF、旧pt→npy逐值相等、旧源记录不变、缺向量拒绝及续跑阶段/PATH控制；Ninja/FlashInfer和vLLM由API替身验证，真实CUDA编译和vLLM仍待学校执行。最终检查记录见[修复环境](../../verification/resume/environment.json)和[日志](../../verification/resume/checks.log)，不将本地替身当真实引擎通过。

## 你下一步

只同步本任务更新的`run.sh`、`run.py`、`common.py`、`worker.py`到学校，保留学校原`runs/v0`及其hf/*.pt。仓库根目录执行：

```bash
GPU=1 bash experiment/p0_06_backend/run.sh \
  --resume-from experiment/p0_06_backend/runs/v0
```

模型路径从原identity读取，必须仍为原文件；GPU=1沿用v0。无需重跑HF，也不用重传本地不完整的v0目录。新结果通常为`runs/v1/`，下载完整新目录（包括.npy）即可。

若environment明确提示Ninja包不存在，才在原评测环境中用已有包管理器安装Ninja，例如已使用uv时执行`uv pip install --python .venv/evaluation/bin/python ninja`，不升级Torch/vLLM/FlashInfer。若是CUDA工具链编译错误，先保留environment日志确认具体缺项，不盲目改CUDA_HOME或切换采样后端。
