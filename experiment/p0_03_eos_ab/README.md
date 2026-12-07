# Base-INS EOS小规模A/B修复验证

用户授权进入实际小规模训练。A、B都从已诊断的Base-INS checkpoint-1641开始，加载相同原Base与LoRA；A维持原LoRA训练范围，B只额外增加2048个共享EOS行参数。原模型、原adapter及正式训练代码不改，所有新权重位于本目录的新runs/vN。

**学校v1只读复评已完成：[最新分析](analysis/v1/report.md)。** 实际模型上显式AMP逐位复现旧训练后锚点，裸HF逐位复现旧裸重载，验证器问题闭环。48条新自由生成与v0逐Token相同，B仍为14/16停止、104/128末端EOS首选；roundtrip通过，4项质量门槛仍失败。原[v0分析](analysis/v0/report.md)及失败记录保留，不发布当前B、不自动追加训练。下列命令仅供复现，本轮无需再执行。

## 已完成的只读复评操作（仅供复现）

AMP清理已修复，新增独立只读入口。同步本目录的工具代码，**保留学校现有runs/，不要同步删除其中的A/B adapter权重**。然后在学校仓库根目录执行：

```bash
GPU=1 bash experiment/p0_03_eos_ab/reevaluate.sh
```

默认加载原训练结果 `experiment/p0_03_eos_ab/runs/v0`，结果保存到下一个空闲vN，不覆盖旧数据。若原A/B训练版本不同，显式加 `--source-run experiment/p0_03_eos_ab/runs/实际版本`；不要指向只读复评的新版本，它不保存adapter。

此次初始模型/A/B分别在统一裸HF上下文重新评分同128条Dev，并重新生成同16条输出；不训练、不重采样、不保存新adapter、不再导出FP32整模型，因此无需之前约8GB临时模型空间。需要原Base、原adapter1641、已保存A/B adapter及旧run/data和验证记录仍在学校。

只下载最后打印的新 `runs/vN.tar.gz`。`experiment.json`明确optimizer_steps=0；`model.json`记录实际Accelerate版本、AMP标记和环境；A/B的precision_checks.json分开保存旧参照与显式AMP、当前裸HF/旧裸重载、锚点生成及复用的FP32结果。当前旧门槛不改，数值修正不自动代表B可正式发布。

旧结果未记录精度上下文的版本按已知legacy AMP路径重构锚点；新版若已声明bare_hf，则按bare参照检查。不会选哪个比较更容易过；两套原始对照都保留。显式autocast仅限两个诊断锚点，主要评分和所有新生成均拒绝AMP包装/环境autocast。

未来确实要启动新A/B训练时，train.py会先清除训练后的混合精度包装再评估，并保存eval_precision.json；本次不要使用下面的run.sh训练命令。

## 原A/B训练协议（已完成，仅供复现）

1. 同步整个 `experiment/p0_03_eos_ab/`。复用原有token_rows/closeout/eos/merge/generation工具及scripts，旧工具本次无需修改。experiment被Git忽略，git pull不包含新增目录。
2. 学校仓库根目录执行，GPU编号换成空闲卡：

   ```bash
   GPU=1 bash experiment/p0_03_eos_ab/run.sh
   ```

   默认 `.venv/train/bin/python`，明确读取已完成的 `experiment/p0_03_token_rows/runs/v0`；如该实验版本不同，显式加 `--mechanism-run experiment/p0_03_token_rows/runs/实际版本`，不取最新。要求原Train/Dev视图和原权重仍在学校。
3. 下载最后打印的 `experiment/p0_03_eos_ab/runs/vN.tar.gz`。A/B新adapter留在学校的各自 `adapter/` 下，**不在压缩包中**；结果包包含配置、冻结数据/顺序、训练日志、原始配对输出和验证向量。

**这次会进行真实参数更新：每组100步，顺序执行，不同时占两张卡。** 训练前检查磁盘：FP32整模型落盘验证需要约8GB临时空闲空间（按源权重大小计算）；仅一个临时整模型存在，验证结束后清理。新adapter合计约140MB保留，原模型不覆盖。空间不足/缺原件会在训练前blocked并打包；执行失败也回传完整包，不自行升级环境或追加训练。

## 固定协议

| 项目 | 设置 |
|---|---|
| 起点 | 原Base + Base-INS adapter1641，继续训练；不恢复旧optimizer |
| 唯一干预 | B新增1个可训练EOS行，输入/输出参数保持共享；A无该参数 |
| 数据 | 原Train视图1024条、原Dev128条，完整编码≤1024 Token，无截断 |
| Dev隔离 | 排除以前诊断过的前11行、与本次Train的相同编码；不用于这次继续训练 |
| 顺序/预算 | seed42固定排列；100步×累积8×microbatch1=800次样本曝光，两组实际输入与collator标签逐批核对 |
| 优化 | 新AdamW，lr1e-4、weight_decay0、clip1，前5步warmup后linear；相同BF16/SDPA/非重入检查点 |
| 保存 | 禁用自动中间checkpoint/按loss选优，只保存固定100步最终adapter，逐键值验证保存完整性 |
| 前后评估 | A初始、A最终、B最终，各对同一128条Dev计算正文/EOS NLL、末端EOS首选率 |
| 早停诊断 | 每条Dev参考的答案开头/中间非终止位置检查EOS argmax；重复位置不重复计数 |
| 自由生成 | 同一16条Dev短参考（≤256 Token），从真实用户Prompt生成，greedy、Cache On、预算512，无强制EOS/Token屏蔽 |
| 一致性锚点 | 既有Train/1与Dev/4完整参考末端；用于初始函数、adapter重载及FP32合并/落盘一致性 |

准备1024条不等于本次全都训练完：默认固定计划只使用其中800个排列位置。样本按原视图中首先可用的短例选取（最多扫描20000行），不是全量随机代表样本；保持编码完整不等于已人工确认每份参考语义完整。Dev原本用于历史SFT验证，因此是本次继续训练的holdout，不宣称从未用于任何模型选择的盲测集。

训练不使用EOS加权或重采样，不更改模板/标签/词表/Benchmark协议。B的共享行同时影响输入Embedding与输出head，本实验检验这一干预整体，不宣称隔离了纯输出侧效应。

## 预设自动检查与语义复核

门槛在运行前固定，不根据结果调整：B末端EOS首选率≥0.9，16条自由生成im_end正常停止率≥0.9；非终止位置EOS首选率≤0.05；第一Token直接EOS空答率为0；长度截断/重复/异常各≤0.1；Dev正文NLL相对初始和A最终各不增加超过0.1。另要求EOS有效行已与im_start分离、初始函数匹配和重载/合并验证通过。

这些是小规模修复诊断门槛，非Benchmark正式评分。参考开头/中间的EOS检查衡量对当前参考的条件一致性，不代替逐题语义评判；原始16条配对输出与问题/参考全部保存，**人工内容复核始终待分析**，不能以总停止率或NLL单独宣称修复成功。

教师强制评分Cache Off，自由生成Cache On，所有阶段各自相同；未扩展P0-06后端/Cache全局验收。最多48条主自由生成、24576新Token，另有少量锚点64 Token续写一致性检查（最多1024新Token），不运行全量Benchmark。

## 保存、重载和合并验证

训练后保存原LoRA及B的EOS参数，保存文件与内存逐键值核对。独立子进程重载adapter，检查BF16锚点logits和64 Token续写；再用FP32源模型+同一adapter，核对safe_merge前后logits、EOS行值和绑定。

FP32完整合并模型只落盘到本run内的临时目录，重载后再检查logits/生成、EOS值及绑定，随后清理该自建临时目录。这样避免把正常BF16合并舍入当成丢失EOS参数。FP32数值容差atol/rtol各1e-4，BF16沿用既有0.1/0.02；生成IDs是否完全一致另列严格项，不自动放宽。

临时合并模型和adapter权重都不进入归档，`*_logits.pt`/FP32验证向量保留。学校adapter可供后续明确授权的修复接续，本实验不正式发布整模型、不改现有next_stage_model指针或训练回调。

## 输出与停止条件

`data.json`冻结样本/完整编码/计划，A/B各有exposure/train_log/row_trace/training、before/after评分与自由输出；verify目录存值一致性和完整向量。summary区分执行完成、自动检查与待人工语义复核。

只执行这一固定预算。失败或未达到门槛不自动加步数、调学习率、扩展Shared或启动正式General-SFT。下一步依据结果决定，而不是把自动门槛当正式发布批准。

## 本地验证

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /tmp/cc-p003-closeout-env/bin/python -B -m experiment.p0_03_eos_ab.checks
```

真实小型Qwen3+非零LoRA，A/B各2步实际optimizer更新的完整子进程链；验证B行分离、A保持冻结、两组曝光完全一致、原模型/adapter文件不变、保存/重载/合并后生成和值一致，以及磁盘不足/缺输入不训练、“总是EOS”不能通过。CPU小模型不证明学校1.7B训练结果或修复效果。

原训练入口5项检查通过（45.235秒）：[原验证日志](verification/checks.log)。本轮精度修复及只读复评6项检查通过（75.937秒）：[复评验证日志](verification/reassessment-checks.log)。新增检查覆盖残留AMP拒绝、训练后清理、legacy AMP参照重构，以及三个独立子进程只读复评；旧run逐文件字节不变，新run无adapter或整模型。学校1.7B复评尚待执行。
