# EOS输出行与梯度专项实施

用户在closeout结项后明确要求深挖，并授权实施下一步“权重行审计+梯度核查”。这不是原收尾自动追加实验。基线 `master / 1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05`，保留 .gitignore / TODO.md / command.md既有改动，不切分支、不提交、不改变产品训练代码/原权重或学校依赖。

交付：[p0_03_token_rows/README.md](../experiment/p0_03_token_rows/README.md)。学校根目录 `GPU=1 bash experiment/p0_03_token_rows/run.sh`；默认train解释器，显式读取先前closeout/runs/v0，不取最新。自动归档单一runs/vN.tar.gz，包含失败日志与初始logits。

## 范围与约束

- 2个CPU行审计：safetensors只读取原FP32等logit候选95/23组及核心对照Token，不加载整模型；读source/INS行、bias、max/L2/norm/cosine、绑定别名与source→INS差异。Shared按特殊Token语义对照原Base行，并核对当前new2old文件（非历史来源证明）。
- 4个梯度子进程：Base1641/Shared1000，各original/eos_row；按实际sft_report严格恢复原LoRA训练mask，辅助头保持冻结。新增EOS参数从原行初始化，仅1行；PEFT保持输入/输出共享同一Token参数，base矩阵仍冻结。
- 每版只用冻结Train/1，对full_sft/eos_only各1次原Swift Trainer前向与backward，共最多8次。seed42，BF16、SDPA、Cache Off、非重入梯度检查点。Dev/4只作初始eval，不用于backward。未调用Trainer.train/optimizer，未更新或保存模型。
- 验证完整原LoRA键/值、初始两前缀函数、base存储共享与EOS参数共享对象；反向后全部trainables和核心base行不变。梯度报告保留有限性/None/零/非零，分组LoRA_A/B/EOS行。
- tied EOS行梯度含输入与输出两路径；head hook另由隐藏状态与dL/dlogit核算EOS监督位置输出贡献。EOS-only为全部损失位置，full为子集；不把combined grad冒称纯输出梯度，也不把不同mean分母范数比当历史贡献。
- 原始linear输出相同行+bias有更小ID别名构成raw argmax约束；生成后处理/学习效果另论。不自动启动小规模A/B或重训，BAAI训练独立。

## 开发中验证发现与修正

直接给旧adapter加载带trainable_token_indices的新config时，PEFT0.20在set_peft_model_state_dict查找旧checkpoint不存在的Token状态而KeyError。已改为get_peft_model初始化EOS行、补齐该新行初始化状态，再装入全部原LoRA并逐项验证；没有忽略旧权重或将新参数误称原checkpoint内容。首轮5测试1错误日志 `/tmp/cc-p003-token-rows-checks-v1.log` 保留；修正后5项通过（10.707秒）。

加入真实子进程入口全链后6项通过（36.948秒）；最终又检查Trainer设置后的mask保持和非有限梯度显式记录，最终日志将保存到新目录verification/checks.log。

最终6项全部通过（36.889秒），日志 `/tmp/cc-p003-token-rows-checks-final-v2.log` 已复制为 [verification/checks.log](../experiment/p0_03_token_rows/verification/checks.log)。最终版本包含真实三阶段子进程到tar归档全链、不更新参数、原/新EOS行初始函数完全一致、真实PGCA+Swift梯度，及mask/finite显式核对。两CLI帮助、bash -n、AST/链接/空白与git diff --check通过，新目录无__pycache__。

临时CPU环境 `/tmp/cc-p003-closeout-env`：Python3.14.6、Torch2.15+cpu、TF5.19、Swift4.6.0、PEFT0.20.0；版本/设备不冒充学校Torch2.11 CUDA。真实1.7B行身份与梯度仍待学校执行。本次无临时包安装到项目或学校环境，全部Python使用-B/PYTHONDONTWRITEBYTECODE，不清理既有缓存。

新增目录被experiment忽略，需手动SFTP同步。原运行结果、closeout结论和已存在TODO状态不改写；新专项状态单独列实验索引。尚未提交。
