# P0-03 LoRA合并／发布对照工具

基线 `master / 1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05`。用户授权开始做固定前缀的合并前后比较。本轮只新增 `experiment/p0_03_merge/` 和接续文档，保留已有 `.gitignore`、`command.md` 修改，不修改训练、发布或推理产品代码、旧结果、环境、分支、暂存/提交。

主交付：[工具与学校服务器命令](../experiment/p0_03_merge/README.md)。输入从P0-03 runs/v0冻结Base/Shared各Dev/4与GSM8K/0观察边界，同一模型四形态用相同完整前缀，默认同评估解释器、BF16、SDPA、Cache Off、seed42。路径来自实际训练args定位，不选择最新adapter；外部原基座不猜测重定位，覆盖显式记录。

## 四形态与观察

source原权重用于验证adapter实际影响；adapter为原Base/CPT+指定INS LoRA；remerged在CPU内存中safe_merge作为当前运行时的舍入参考；published为现有完整INS。四形态各独立进程顺序加载，一次一个GPU模型，无模型导出或文件覆盖。

完整raw logits保存为小型CPU tensor文件，EOS/marker首Token/Top20保存JSONL。比较4组形态对、max/RMS/centered RMS、argmax与TV距离。adapter/published额外做末端64 Token有界续写，统一published GenerationConfig和原固定停止串，记录真正底层generate的生效配置。不是重新跑全Benchmark。

adapter加载后与原PEFT保存状态逐key/值核对，不允许缺失或错值被默认初始化掩盖，另记非零LoRA B。新鲜合并与published文件逐tensor比较，支持tied aliases、storage cast和safetensors单文件/索引分片，dtype差异单列；损坏索引不能变成“格式不支持”。preflight保存Tokenizer映射/解码、原训练args摘要、原/发布完整模型config差异及bundled Python一致性，不复制完整训练args或凭路径宣布权重身份。

## 重要失败与修正

最初FP32四形态通过；扩展BF16时，明明新鲜合并和published序列化参数完全一致，logits却不完全相同。隔离确认是**本工具开发路径**直接 `.to(bfloat16)` 把非持久RoPE inv_freq/original_inv_freq也降为BF16，正常HF磁盘加载则保持FP32。该错误不是用户原发布或P0-03既有结果的证据。

已改为调用原模型类HF from_pretrained(None, config, state_dict=内存合并状态, dtype, device_map)重载，检查缺键/形状/错误，遵循正常loader的参数和非持久buffer布局。隔离实验中直接cast不等、HF内存重载与磁盘logits逐元素完全相同、max error0；没有放宽strict equality断言。实际float buffer dtype写入model.json。

失败日志 `/tmp/cc-p003-merge-checks-final-v2.log`、`...final-v3.log` 保留；早期FP328项通过日志 `/tmp/cc-p003-merge-checks-v1.log`。修复后当前日志在verification/checks.log。不能据该开发期假差异解释既有服务器Cache数值问题。

## 验证与范围

最终9项检查通过，7.909秒，日志 `/tmp/cc-p003-merge-checks-final-v4.log` 已复制到verification：FP32/BF16两轮真实小型Qwen3+非零LoRA四形态，fresh/published完整tensor及raw logits严格一致；非零PGCA LoRA与合并、BF16内存重载保留FP32 RoPE；PEFT真实generate配置捕获；缺key/错值拒绝；tensor别名、dtype转换、差值、分片/缺分片、单文件优先；常数logit偏移和缺失状态/外部路径保护。环境Python3.14.6、Torch2.15.0+cpu、Transformers5.22.2、PEFT0.20.0，不是学校CUDA验收。

AST、Shell语法、CLI help、冻结输入与P0-03原点一致性、文档链接和git diff --check另行核对。Python均-B/PYTHONDONTWRITEBYTECODE，不清理原有缓存。所有代码/输入位于被Git忽略的experiment目录，需要手动同步。

## 用户接续

学校同步 `experiment/p0_03_merge/`（含inputs），保持此前p0_03_eos、p0_01_generation和scripts可用，根目录执行：

```bash
GPU=1 bash experiment/p0_03_merge/run.sh
```

GPU按空闲物理编号。默认读取此前记录的原Base/CPT、adapter与published，不下载或替换模型；缺原件明确blocked并继续另一模型。下载完整 `experiment/p0_03_merge/runs/vN/`，包括logits.pt、tensor比较和失败日志，权重留在服务器。当前不能宣称真实模型合并一致或训练失败；先依据新结果区分发布、舍入、训练实效/选模，避免直接重训。
