# P0-03：EOS 概率、Cache 与训练标签检查

学校服务器 `runs/v0` 四个阶段已完成。原训练视图在匹配ms-swift版本的环境中重编码，EOS监督覆盖率均100%；真实模型在所测末端仍不优先选择EOS，关闭Cache也未恢复EOS结束。Cache数值仅2/56位置通过当前容差。完整证据及限制见 [v0分析报告](analysis/v0/report.md)，收集完成不等于完整P0-03根因验收通过。

接续的 [LoRA合并/发布对照](../p0_03_merge/README.md)及[单批次收尾](../p0_03_closeout/analysis/v0/report.md)均已完成学校执行与分析：发布权重与FP32合并参考一致、EOS计入当前损失，但INS终止行为不合格，500步及FP32下仍复现。本轮不自动追加实验，精确机制未知保留；原Cache数值与五例后端分歧继续归P0-06。

## 本轮检查内容

- 两模型各九条固定Benchmark题：在参考答案末尾、已观察到的异常片段或首句边界，记录im_end/endoftext的原始logit、log probability、概率、严格排名和Top-20。多Token异常片段明确记录为首Token概率，不冒充整段概率。
- 相同完整前缀：无Cache整段前向，与先prefill真实Prompt再逐Token输入完整参考/观察续写的Cache路径比较。检查点在答案末端，不局限于答案开头16 Token；记录全词表数值误差、argmax及主干/音形各级Cache长度。
- 自由生成Cache On/Off：固定GSM8K/0、CMRC/0、SQuAD/0三个代表题，保留原512/64/256预算和任务停止串。结果记录原始Token、真实停止事件及重复特征；不是九题全量Cache生成验收。
- 标签：读取实际adapter的完整训练args，原训练模型Tokenizer、模板及原Train/Dev输入，用真实Swift EncodePreprocessor和data_collator检查每轮Assistant EOS、有效loss scale、Assistant-only区域、错误标签值、padding标签变化及训练/推理Prompt对齐。
- Dev：从上述实际Dev提取前10条有效样本的最后一轮参考答案EOS前缀，进行同样的EOS/Cache诊断。Prompt不对齐时只测真实训练末端全前缀，明确不声称做了增量重放。

原始训练args若只有预算视图的messages而无历史encoded cache，标签报告会明确为“按保存参数、当前安装环境重新编码”，不会当作历史最终labels。提供当时的单一Dataset split/Arrow/JSONL编码缓存时可直接读取labels，再经过当前真实collator；其历史使用身份仍需来源证据。缓存没有messages时，不声称检查了训练/推理Prompt对齐。

## 本地已确认的证据

[local_inventory.json](local_inventory.json) 是当前本地文件的全量结构扫描：总指令池Train105,989条/116,372条Assistant消息，Dev2,163条/2,470条Assistant消息；未发现控制边界、两种异常片段、自带labels、非字符串内容或非Assistant结尾。**这些是总池，不是服务器原模型过滤后的训练视图，更不是编码标签证明。**

本地Shared checkpoint-1000保存时的Dev检查仅1条，EOS监督和Prompt对齐通过，但生成重复且未正常结束；full_audit=false，Cache/Adapter效果未检查。保存的SFT args写ms-swift4.6.0，P0-01评估为4.6.1，因此工具分别使用训练/评估解释器并记录版本是否一致，不自动升级环境。

## 本轮复现方式（v0已完成，无需原样重复）

下列操作保留用于复现和后续显式新版本收集；当前先阅读上述报告，下一项应区分LoRA合并/发布、训练实效和数值路径，不必再原样扫描一遍标签。

1. 在学校服务器同步当前仓库代码，尤其是整个 `experiment/p0_03_eos/`、`experiment/p0_06_backend/`。依赖原有 `experiment/p0_01_generation/{records,worker}.py` 和当前 `scripts/`。`experiment/` 被Git忽略，单独git pull不会取得这些新增实验文件。无需上传本地模型或改变BAAI训练。
2. 在学校服务器项目根目录，用空闲显卡执行（下例物理GPU1）：

   ```bash
   GPU=1 bash experiment/p0_03_eos/run.sh
   ```

   默认GPU阶段用 `.venv/evaluation/bin/python`，标签阶段用 `.venv/train/bin/python`，标签子进程不使用GPU。按模型和阶段顺序启动独立进程，前一模型进程退出后再加载下一模型。它不训练、不合并权重、不改环境、不写模型/数据目录。
3. 下载终端打印的完整 `experiment/p0_03_eos/runs/vN/`，包含失败/blocked日志，不只下载summary。无需模型权重。收到后继续分析EOS、Cache与标签之间的证据。
4. 如存在当时的encoded训练缓存，可在首次运行加入 `--base-encoded-train /实际缓存split目录或文件 --shared-encoded-train /实际缓存split目录或文件`；没有则先按默认执行，保留“重编码”证据边界。

模型默认与P0-01相同：

```text
outputs/train/Qwen3-1.7B-Base-INS/benchmark-checkpoint-1641
outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT-INS/benchmark-checkpoint-1000
```

实际训练args默认在对应INS根目录的adapters下，按checkpoint-1641/1000查找唯一候选。不取“最新训练版本”冒充原始训练。多候选、缺失原训练模型元数据/视图/解释器会明确blocked，独立的Benchmark EOS/Cache阶段继续。不要为跑通而替换成另一份CPT权重或总指令池。

若解释器位置不同，显式设置：

```bash
GPU=1 PYTHON_CMD=/实际评估解释器/python \
bash experiment/p0_03_eos/run.sh --label-python /实际训练解释器/python
```

如果原训练args定位有歧义，指定真实文件，例如Shared已有路径：

```bash
GPU=1 bash experiment/p0_03_eos/run.sh --models shared \
  --shared-training-args outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT-INS/adapters/v1-20261124-195245/args.json
```

Base对应 `--base-training-args`。缺失或有歧义时，先把blocked状态与完整日志回传，不修改原args来掩盖缺失证据。

## 输出与运行范围

每次新建版本，保留已有输入和结果：

```text
runs/vN/
├── experiment.json                 实际解释器、模型、源码HEAD/dirty、运行范围
├── inputs/{base,shared}.jsonl       本次冻结输入
├── base|shared/
│   ├── labels/
│   │   ├── status.json、worker.log
│   │   ├── labels.json             全量统计、版本、源文件、证据类型
│   │   ├── train-*.samples.jsonl    前10条与至多20条失败详情
│   │   └── dev-*.endpoints.jsonl   真实Dev参考末端
│   └── probe/
│       ├── status.json、worker.log、model.json
│       ├── eos.jsonl               全词表EOS分布/排名、Cache末端对照
│       └── generation.jsonl        三题原预算Cache自由生成对照
└── summary.{json,md}
```

`state=complete`只表示所选阶段收集完成，不表示标签、Cache数值、模型质量或根因验收通过。查看labels坏行数、EOS覆盖率、`numeric_close`/`argmax_same`及自由生成结果。summary保留blocked/partial/not_run，不用其他阶段的成功掩盖缺失。

全量标签扫描每1000条打印进度，Cache Off自由生成会更慢，不自动缩短预算。`--label-limit 32 --skip-generation`可作小范围环境检查，但该轮明确不是全量标签或自由生成验收。`--models base|shared`只跑选定模型；`--stages labels|probe`只收集选定阶段并创建新版本，probe单跑不会静默借用另一轮Dev。需要完整本轮证据时使用默认两阶段。

所有概率来自原始LM head，不施加温度/重复惩罚；严格rank=1+logit更高的Token数，完整词表包含LM head中可能超出Tokenizer可解码范围的行。此类行保留数值与decode_error，不丢掉概率证据。BF16/FP16/FP32的数值容差分别沿用当前Dev检查，不通过放宽容差消除差异；数值接近也不自动代表argmax或生成一致。

`PGCA_ENABLED`若与保存的评估模型不一致，探针明确报错，不悄悄切模型开关。没有历史标签、版本/源码不一致、原训练输入不可访问、缺少Dev等限制单独记录。完整P0-03中的LoRA合并前后和发布选优链路尚未完成，本轮不把这些项目标为已验收。

## 本地验证

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
/tmp/cc-p0-01-20261126-env/bin/python -B -m experiment.p0_03_eos.checks
```

15项检查通过，覆盖实际CPU HF、非零投影的Shared/Hierarchical PGCA、完整教师强制末端、loss scale为0/错误标签/User泄漏负例、真实模板/collator、多轮与前缀对齐、编码缓存证据边界、真实探针写盘和blocked生命周期。日志在 [verification/checks.log](verification/checks.log)。不代表真实1.7B权重或学校CUDA验收。

[Tokenizer边界核对](verification/tokenizer_boundaries.json) 覆盖两模型18条Prompt/轨迹与所选边界，使用本地可用Tokenizer资源，无模型前向。[P0-06五例](../p0_06_backend/README.md) 已单独冻结，本轮没有运行HF/vLLM同前缀logits比较。
