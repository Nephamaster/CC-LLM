# 下游专项训练（Downstream）

CSC、CGEC 和古汉语均使用 ms-swift all-linear LoRA，PGCA 分支参与 LoRA，字音/字形辅助损失关闭。

```bash
bash scripts/train/downstream/csc.sh
bash scripts/train/downstream/cgec.sh
bash scripts/train/downstream/ancient.sh
```

CSC 默认每 1,000 次参数更新验证并保存一次，改用 `SAVE_STEPS=500` 可同时调整两个间隔。单独指定 `EVAL_STEPS` 可调整验证频率。限时消融还会在首次安全存档和结束前保存。

数据分别位于 `data/downstream/{csc,cgec,ancient}`。CSC 默认读取 `csc_mix_dedup.jsonl` 和 `cscd_dev.jsonl`；其余任务使用各目录下的 train/validation 或 train/dev。任务脚本顶部直接设置长度、学习率和 epoch；GPU、batch、LoRA 和优化器公共参数位于 `common.sh` 顶部。

正式新增路线默认读取合并后的 INS 指针，分别训练独立专项 Adapter。General-SFT 参见 [指令微调](../instruction/README.md)。显式固定完整输入权重时同时传入名称：

```bash
MODEL=/path/to/merged-ins-model MODEL_NAME=Qwen3-Base-Char-PGCA-Align-CPT-INS \
bash scripts/train/downstream/csc.sh
```

产物是 LoRA adapter，并在任务输出根目录发布 `next_stage_model.txt`。

训练元数据统一写入 `sft_report.json`，General-SFT 同样使用该报告名。已有 checkpoint 保留原权重和历史报告；读取时支持旧报告名，并将已知的旧插件路径及 `data/finetune/` Dev 路径定位到当前目录。其他自定义数据位置仍可通过 `DEV_CHECK_DEV` 指定。

正式微调默认按epoch训练并保存优化器状态。设置SAVE_ONLY_MODEL=true会失去完整断点恢复所需的优化器状态。

单机训练默认通过 torchrun 自动分配通信端口；指定端口时在原命令前加 `MASTER_PORT=23457`。启动时打印模型、输出路径、world size、每卡 batch、梯度累积及有效 batch，并显示阶段日志文件路径。

每个版本目录的 `checkpoint_selection.json` 说明最终选择 best 还是 last。验证日志增加有效监督 token 总数；没有可用的有限 best 指标时，会明确记录回退到最后检查点的原因。原有 LoRA、辅助损失与数据编码并发设置保持原值。

## 可选诊断

训练期间仅按开发集损失选模。保存断点时不额外生成答案。正式评估直接加载已选适配器。需要单独排查 EOS、重复输出或 KV cache 时，可以手动运行诊断。

```bash
CUDA_VISIBLE_DEVICES=0 .venv/evaluation/bin/python -B -m scripts.train.downstream.dev_check \
  --task ancient --model /path/to/full-model --adapter /path/to/adapter-checkpoint \
  --output output/current/evaluation/dev_check
```

CSC/CGEC 将 `--task` 改为 `csc`/`cgec`。迁移训练目录后若原 Dev 路径不可用，加 `--dev /path/to/dev.jsonl`；古汉语 Dev 需自带 `channel` 或保留同目录同名 `.metadata.jsonl`。
