# 通用指令微调（General-SFT）

主线是 Base → INS、Char-Align-CPT → INS、Char-PGCA-Align-CPT → INS，随后各自独立训练 CSC、CGEC、ACT Adapter。使用 all-linear LoRA 加一个可训练共享 EOS 行，PGCA 分支也参与，辅助损失关闭；先合并为完整 M-INS，验收通过后再进行专项 LoRA。

## 成品数据

数据包解压到项目根目录，结构为：

```text
data/instruction/
├── train.jsonl
└── dev.jsonl
```

两个文件已完成原始数据清洗、去重和去污染，每行包含 messages（role/content），支持合法多轮并以 Assistant 回答结束；来源等附加字段可保留。训练和集中冒烟默认直接读取这两个文件，无需原始数据、prepared 目录或 latest.txt。INSTRUCTION_DATA 可指定其他成品目录，TRAIN、DEV 可分别覆盖文件。

原始 COIG-CQIA/Tulu 3 的数据处理代码只在 main 分支 scripts/data_factory/instruction/ 维护；master 保留指令阶段的训练、模型编码、监督 Token 统计、验收与合并。

## 训练前处理

budget.py 使用实际模型 Tokenizer 和训练模板，排除超长完整对话、核对 Assistant/EOS 监督及训练/推理 Prompt IDs，并记录完整输入与有效监督 Token。这是每个模型训练时必要的处理，不会修改成品数据。样本数和 Token 量以数据包及本次报告为准，不假定必然达到原先 15 万条或 0.12–0.23B 的规划目标。

## 独立训练

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
MODEL=/absolute/path/to/full-model MODEL_NAME=Qwen3-Base-Char-PGCA-Align-CPT \
TRAIN_BATCH_SIZE=2 GRAD_ACCUMULATION=8 \
bash scripts/train/instruction/run.sh
```

Base 用原基座路径/名称；Char 用 Char-Align-CPT；默认 PGCA 用 Char-PGCA-Align-CPT。只完成 Align 或 CPT 时，显式传入实际输入名称，例如 `MODEL_NAME=B-Char-Align` 输出 `B-Char-Align-INS`，`MODEL_NAME=B-CPT` 输出 `B-CPT-INS`。参数在 `run.sh` 顶部，同名环境变量优先；LoRA/优化器等共用 `downstream/common.sh`。默认长度 4096、学习率 1e-4、1 Epoch；训练两遍时在同一命令前加 `NUM_TRAIN_EPOCHS=2`。

`SUPERVISED_TOKENS=0` 表示不按监督 Token 裁样本视图，Epoch 独立由 `NUM_TRAIN_EPOCHS` 控制。可选的正数预算按实际模板 `labels[1:] != -100` 选择每 Epoch 的完整对话，达到目标后保留最后一条完整对话，不再强制覆盖 Epoch。不会截断答案或屏蔽 EOS 来凑整数，因此实际值可能超过目标。

`inputs/vN/train.report.json` 分别记录每 Epoch 的 `input_tokens`（完整输入）和 `supervised_tokens`（有效监督），以及超额、超长排除数量；两遍的计划量按这两个计数各乘 2。训练日志中的 `train_supervised_tokens` 另记跨卡、跨 Epoch 的实际监督量，提前停止或分布式补齐也不能用准备量冒充实际训练量。0.12–0.23B 的输入规划不写入 `SUPERVISED_TOKENS`。

三条路线共用同一清洗池、Dev 和目标预算；Tokenizer 及长度过滤会影响实际保留量。数据就绪后必须比较三份报告，确定共同可用样本和正式预算。当前不声称已经实现严格相等的实际监督 token，也不为了凑数引入部分答案监督。

## 模板、选模和产物

`cc_llm_instruction` 使用 Swift `qwen3_nothinking` 的直接答案 ChatML，仅监督 Assistant 回答及每轮 `<|im_end|>`。每条保留的 Train/Dev 对话会核对 EOS label 和最后一轮训练/推理 Prompt IDs；过长对话完整排除并计数。

General-SFT入口自动选择 `cc_llm_instruction_lora` tuner，在创建优化器/DDP前通过实际Tokenizer解析 `<|im_end|>`，使用PEFT `trainable_token_indices` 和 `ensure_weight_tying` 加入一个输入/输出共享行。当前1.7B模型额外增加2048个参数，按原行值初始化，不解冻整张Embedding或LM head；训练开始时核对该参数只出现于优化器一次、其他非LoRA参数仍冻结，并写入 `sft_report.json.eos_training`。CSC、CGEC、ACT继续使用原LoRA-only配置。

每次checkpoint保存后逐键值核对adapter文件与内存，并写出 `eos_training.json`，记录EOS ID、参数形状、共享关系、行值摘要和保存核对结果。新checkpoint支持完整断点恢复；旧LoRA-only或缺少该记录的checkpoint不能直接作为修复版General-SFT断点或正式候选，不会自动添参数后混用旧optimizer。已有历史adapter的一般读取和评估接口仍可使用。

每次保存继续执行轻量固定 Dev 检查。训练结束后，在保留的 checkpoint 中选择有限 Dev loss 最低者，直接合并；不再通过合并前的生成验收筛选 Adapter。合并完成后打印完整模型路径，再对该完整模型执行生成、EOS 和 Cache 验收。失败时保留 `vN/merged/` 和报告，但不更新正式 `next_stage_model.txt`。默认门槛和 `DEV_CHECK_*` 配置见 [固定 Dev 验收](../downstream/README.md#固定-dev-生成验收)。

完整验收的生成保持模型原精度；Cache 数值检查在释放模型后独立以 FP32 重载完成，原精度数值差异作为诊断保留。FP32 数值、Cache 生成健康或生成质量未通过，仍不更新正式指针；每次保存的轻量检查不增加这次 FP32 重载。

选中后以FP32进行 `safe_merge`，在同一裸HF上下文对照最多两个固定Dev参考末端的完整logits，并核对EOS行值和输入输出绑定；再转回源模型存储dtype，保存完整模型并独立重载，重复行值/绑定和同精度logits检查。结果写入 `eos_merge_check.json`。任一完整性检查失败都阻止正式指针更新，`DEV_CHECK_MODE=report`不能绕过EOS完整性；通过后仍执行原有合并模型生成验收。FP32合并在CPU进行，需要容纳完整FP32权重和合并操作的内存，不额外导出临时FP32整模型。

产物：

```text
outputs/train/M-INS/
├── inputs/vN/                  # 本轮完整对话视图及真实标签计数
├── adapters/vN-日期/           # LoRA checkpoint、每次保存检查
├── vN/
│   ├── instruction_selection.json
│   ├── eos_merge_check.json      # EOS保留、FP32合并与发布dtype落盘重载检查
│   ├── chat_template_check.json  # 原生HF Jinja与保存的Swift协议对照
│   ├── merged_check/
│   └── merged/                 # 完整模型、Tokenizer、EOS 配置及模板参数
└── next_stage_model.txt         # 仅在合并和验收成功后指向 merged/
```

合并的 `generation_config.json` 配置 im_end/endoftext 停止，不继承 checkpoint 的全局 `max_new_tokens`。`DEV_CHECK_MODE=report` 仅供隔离冒烟/排障，报告明确标注 `smoke_only`，不能当作正式生成验收通过。

导出时根据实际保存的 `cc_llm_instruction` Swift协议生成 `chat_template.jinja`，替换发布副本继承的混合思考模板。原生HF默认直接从 `<|im_start|>assistant\n` 接答案，不追加空think块；默认System文本嵌入模板，显式System或空System按训练协议覆盖，消息内容、空白和字面think标记保留。源模型目录和训练模板不改。当前导出支持已核查的纯文本System/User/Assistant对话，不静默套用未验证的工具schema或多模态模板。

保存后独立重载Tokenizer，检查词表和Jinja一致，并以7个固定案例及最多10条本轮Dev对话逐轮比较Swift/HF推理Prompt IDs、完整渲染文本，写入 `chat_template_check.json`。模板结构不受支持、落盘不一致或实际Dev前缀不一致都阻止正式指针更新，report模式也不能绕过。

**分词边界限制：** Swift会在训练loss边界分段Tokenize；历史Assistant答案以换行开头时，HF整段Tokenize可能合并相邻换行。因此相同文本不保证所有输入都逐Token一致，原生Jinja不替代Swift训练labels构造。报告单列完整训练IDs是否相同及该边界案例，不删换行或改训练编码来追认通过；若实际抽查Dev推理前缀遇到不一致则拒绝发布。当前核查不等于全量对话或外部后端质量验收。

## 本地生命周期检查

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/train/bin/python -B -m scripts.train.instruction.test_eos

PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/train/bin/python -B -m scripts.train.instruction.test_template_export
```

使用临时小型Qwen3进行真实Swift训练、保存、恢复、完整模型合并重载和两进程CPU DDP；另检查PGCA级联分支与辅助头冻结、EOS损坏/缺失拒绝、失败不更新正式指针，以及专项训练继续LoRA-only。模板测试检查原生保存重载、默认System自包含、空白保留、协议漂移拒绝和真实BPE换行边界的失败守卫。源模型Jinja保持不变，只有发布副本对齐；它验证代码生命周期，不证明真实1.7B模型或正式生成质量通过。

## 接续专项训练与评测

总训练入口默认已经包含 instruction：

```bash
MODEL_VARIANT=pgca MODEL_NAME=Qwen3-Base-Char-PGCA \
STAGES=instruction,csc,cgec,ancient bash scripts/train/run.sh
```

默认从该模型的 CPT 指针开始；专项 Adapter 分别写入 `M-INS-{CSC,CGEC,ACT}`。只运行专项脚本时使用 `MODEL_NAME=M-INS`，或显式指定 `MODEL=合并后的完整模型`。

通用正式结果使用 INS 模型：

```bash
MODEL_NAME=Qwen3-Base-Char-PGCA-Align-CPT-INS \
EVAL_MODE=instruct bash scripts/evaluation/run.sh
```

原始 Base/CPT 的辅助对照通过 LMEH 的 `EVAL_MODE=base` 单独运行；不要与 Instruct 协议混填同一组结果。
