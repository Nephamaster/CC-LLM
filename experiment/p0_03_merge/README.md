# P0-03：LoRA合并／发布一致性对照

学校服务器v0/v1、原始训练记录及500步Dev补证已分析：[最新500步分析](analysis/v3/report.md)、[训练/选模](analysis/v2/report.md)、[两环境完整向量](analysis/v1/report.md)。两环境logits一致，未合并adapter均复现异常；Base1epoch、Shared评估1000步/0.611epoch。Shared500已循环，Base500重复标志false；旧长参考均超预算，不能由截断确定EOS失效时点。此次补传已齐，下一步为完整参考末端的早期/当前adapter及Train/Dev诊断，具体EOS根因未闭环。

后续约定的收尾已结束，见[最终核查结论](../p0_03_closeout/analysis/v0/report.md)：FP32合并参考完整复现published存储值，500步完整参考末端已复现症状。此前BF16差异不再视为错误发布证据；不继续执行上述下一步或索取资料，机制未知明确保留。

## 复现实验（v0/v1已完成，无需原样再跑）

1. 手动同步整个 `experiment/p0_03_merge/` 到学校服务器，包含inputs。依赖原有 `p0_03_eos`、`p0_01_generation` 的工具与当前scripts；这些已经用于前一轮。`experiment/`被Git忽略，单独git pull不包含新增工具。
2. 在学校CC-LLM根目录，选空闲物理显卡执行：

   ```bash
   GPU=1 bash experiment/p0_03_merge/run.sh
   ```

   默认 `.venv/evaluation/bin/python`、BF16、SDPA、Cache Off。整个实验使用同一解释器、dtype、设备与Cache设置，权重形态在独立进程中顺序加载，一次仅一个GPU模型。新鲜合并在CPU内存进行，额外使用CPU内存和映射文件；不训练、不导出/覆盖模型、不修改原训练args和生成配置。
3. 下载终端打印的完整 `experiment/p0_03_merge/runs/vN/`，含 `logits.pt`、preflight、tensor比较和失败日志。不需要下载整份模型或adapter权重。

## 固定身份与前缀

输入来自已经返回的P0-03 v0。Dev/4使用参考答案完整末端，避免把已发现的Dev/3残缺公式作为首个主要判别样本；GSM8K/0使用此前异常Token开始前的位置。完整input_ids已冻结，本轮不重新生成答案后再取不同前缀。

| 模型 | 原训练模型 | INS adapter |
|---|---|---|
| Base | `/mnt/disk4t/heyuxuan/data/models/Qwen/Qwen3-1.7B-Base` | `outputs/train/Qwen3-1.7B-Base-INS/adapters/v0-20261125-151151/checkpoint-1641` |
| Shared | `outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT/joint/v0-20261123-155511/checkpoint-1000` | `outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT-INS/adapters/v1-20261124-195245/checkpoint-1000` |

对应published仍为 `Base-INS/benchmark-checkpoint-1641`、`Shared-CPT-INS/benchmark-checkpoint-1000`，均位于各自 `outputs/train/模型名/`。这些是上轮完整训练args报告定位的固定路径，不取“最新adapter”代替；合并历史本身尚未独立证明。

[inputs/base.json](inputs/base.json)、[inputs/shared.json](inputs/shared.json) 保留路径、训练参数摘要、两条前缀及上一轮分布。Base两前缀长度为806、1038 Token，Shared为806、1034。两模型内部四形态使用完全相同IDs；不把Base/Shared不同词表的数字ID横向混用。

若路径已搬迁，显式指定，例如：

```bash
GPU=1 bash experiment/p0_03_merge/run.sh --models base \
  --base-source /实际原始基座目录 \
  --base-adapter /实际原INS-adapter-checkpoint \
  --base-published /实际完整合并INS目录
```

Shared对应 `--shared-source/--shared-adapter/--shared-published`。工具只自动重定位已知旧CC-LLM项目内部路径，不猜测外部原基座位置；显式覆盖保留在本轮inputs/path_resolution，不当作权重内容身份已证明。

预检查要求原基座/CPT、原adapter、published完整文件可访问，Tokenizer vocab和相同IDs解码一致，记录adapter声明基座、原训练args摘要、源/发布config差异及附带Python代码差异。缺失会明确blocked，另一模型继续。不要用另一个同名模型或checkpoint替代缺失原件；先回传状态定位证据缺口。

## 四种权重形态

| 形态 | 操作 | 用途 |
|---|---|---|
| source | 原Base/CPT，不加载INS adapter | 基线，观察adapter是否实际改变输出 |
| adapter | 同一原模型+指定INS adapter，未合并 | 主对照之一 |
| remerged | 同一原模型+同一adapter，CPU内存中新鲜合并 | 合并舍入校准与published tensor对照 |
| published | 当前参与评测的完整合并INS | 主对照之二 |

加载adapter后，用PEFT标准状态字典与本地adapter权重逐项比对，缺key、额外key、形状/值不符会报错，避免缺失模块被默认初始化却仍当作正确加载。记录LoRA B非零张量数，不以“非零”单独证明这些前缀有实际收益。

新鲜合并使用当前PEFT的CPU safe_merge，合并时dtype默认auto，并保存实际源dtype。它是本次参考，不冒充历史发布环境逐字复现；原发布的训练环境和本次评估环境不同。模型用于推理时通过HF从内存state_dict重新加载，与published遵循相同dtype/设备布局，不直接对整个模型做 `.to(bfloat16)`，以保留标准FP32 RoPE缓冲。

## 记录与判读

- 每个形态、每个前缀保存完整float32展开的原始LM-head logits（原计算仍按所选dtype），以及EOS、marker首Token、Top20概率/排名。
- 同环境比较source/adapter、adapter/published、adapter/remerged、remerged/published。记录最大/RMS/去常数偏移RMS、argmax和概率总变差距离。统一现有dtype容差，但不以一次isclose或Token不同自动判错。
- CPU新鲜合并与published safetensors逐Tensor比较，支持索引分片、tied权重省略别名、保存dtype转换。单文件和索引并存时遵循HF单文件优先规则。保存raw dtype差异，`all_equal_after_storage_cast`与值/类型完全相同分开；真实损坏/缺分片不会被当作不支持格式而忽略。
- 仅adapter与published做生成：从同一个**完整教师强制前缀末端继续64个新Token**，沿用published生成配置与固定停止串，显式greedy、单beam/返回、seed42、Cache设置一致。这是末端有界续写，不是原Benchmark全题512 Token重跑。捕获PeftModel内部真正执行generate的原模型配置，不能仅记录外层声明。

结果文件：

```text
runs/vN/
├── experiment.json、inputs/{base,shared}.json
├── base|shared/
│   ├── preflight.json
│   ├── source|adapter|remerged|published/
│   │   ├── status.json、worker.log、model.json
│   │   ├── logits.pt、eos.jsonl
│   │   └── generation.jsonl              仅adapter/published
│   └── remerged/published_tensors.json
└── summary.{json,md}
```

`complete/all_forms_collected`只表示收集完成，不是合并/训练正确。BF16下未合并适配器与合并权重存在运算/舍入差异的可能，应结合adapter-vs-remerged参考、serialized Tensor、源/发布config和代码差异判读。不同历史merge dtype/库版本也可能导致新鲜参考不同，不能只用“与当前重新合并不完全一样”定性错误发布。

若published与同源新鲜合并值/配置一致，而adapter的分布同样EOS弱，才有更强依据转向训练实效/选模/数据；若权重或输出显著不同，先核对来源、合并设置和发布链路，不直接重训。

## 可选控制

- `--models base` 或 `shared`：只运行该模型的四形态。
- `--dtype float32`：统一改计算dtype，另建版本；显存需求增加，不保证所有机器都适合。
- `--merge-dtype bfloat16|float32`：显式改变新鲜合并时原模型加载dtype，另建参考；默认auto记录实际值。
- `--cache`：统一改为Cache On，另建版本。权重对照的单点仍是完整前缀prefill，不是P0-03旧探针的“Prompt+逐Token参考”路径；不能把二者当作同一Cache测量。
- `--generation-tokens N` 或 `--skip-generation`：显式改变末端续写范围；输入/日志保存本轮选择。

先跑默认Cache Off，控制当前权重比较的变量。源码不会主动更换环境、升级PEFT或生成新权重目录，停止/失败产物仍保留。

## 本地验证

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
/tmp/cc-p0-01-20261126-env/bin/python -B -m experiment.p0_03_merge.checks
```

9项检查通过，含FP32/BF16四形态真实CPU LoRA往返、PGCA LoRA/合并与HF内存重载、真实PeftModel生成配置捕获、adapter缺key/错值拒绝、Tensor tied别名/保存dtype/改坏权重/分片索引/单文件优先级、分布常数平移和未启动阶段/路径身份保护。日志：[verification/checks.log](verification/checks.log)。

上述9项是工具方法与CPU验证；真实模型学校v0/v1结果及完整logits本地独立复算另见[最新分析](analysis/v1/report.md)，本地未加载1.7B训练权重。原P0-03的15项检查和服务器56点结果没有被改写。
