# General-SFT共享EOS行接入：第一件已完成，待用户审阅

授权：用户要求先实施EOS行训练、保存、恢复与合并检查；完成后停下供其审阅。第二件导出Jinja对齐未授权当前执行，不改模板或其导出内容，不启动真实INS或BAAI训练。

基线master/1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05；保留.gitignore/TODO.md/command.md既有dirty；无分支切换、add/commit/push。

实现策略：General-SFT独选ms-swift tuner扩展，在optimizer/DDP建立前加入PEFT trainable_token_indices=[实际im_end_id]和ensure_weight_tying=True。共享回调只为instruction放行这一个参数并核对optimizer成员；其他下游仍LoRA-only。每次checkpoint逐键值比对保存文件并记录EOS契约；恢复拒绝旧LoRA-only。正式finish候选显式要求该契约，不改变一般历史adapter读取。最终合并先FP32 safe_merge对照，再恢复源存储dtype、导出并独立重载，检查EOS值/绑定及同精度锚点，失败不更新正式指针。Jinja原样保存。

验证环境：沿用/tmp/cc-p003-closeout-env，CPU Py3.14.6/Torch2.15/Swift4.6/PEFT.20/Accelerate1.16/TF5.19；学校依赖未修改。新增实际Swift CLI小模型训练/恢复、完整合并重载、损坏拒绝、发布指针与两进程Gloo检查，最终结果见下方。

首次检查未进入训练：测试复用test_hierarchical夹具引入缺失pytest。已改为自包含小Tokenizer，未安装额外依赖；失败原因和后续验证结果保留本任务记录。

## 已验证及修正

- 7项CPU生命周期检查通过57.212秒：真实Swift CLI两步训练、checkpoint逐值核对、BF16模型合并与完整落盘重载、从未结束预算的checkpoint恢复optimizer、EOS缺失/损坏/绑定破坏拒绝、合并失败保持旧正式指针、两进程Gloo、CSC LoRA-only。早期两个测试错误已纠正：测试目录变量遮蔽unittest.run；完成线性衰减后lr=0不能要求继续更新，恢复测试改用checkpoint-1。PEFT输出Token适配器代理共享输入对象，改为真正破坏底层绑定以验证拒绝。
- PGCA级联定向检查通过30.243秒：真实三阶段/每阶段四层context encoder小模型，含辅助头；实际Swift训练、C1/C2/C3及PGCA LoRA参与、辅助头冻结、EOS保存和完整合并重载通过。初次夹具漏use_pgca=True已补；不修改PGCA架构配置。
- 合并精度验证额外发现：整模型.to(BF16)把不落盘的RoPE inv_freq缓冲区也变成BF16，而重载会重新构造FP32缓冲区。数值容差当时通过但并非逐位相同；新增cast_for_export仅在转换权重时保留原非持久浮点缓冲区，重载对照现逐位相同。未放宽既有容差、未修改src模型或CPT代码。此处理属于同精度合并/重载检查，不是第二阶段Jinja修改。
- 最终8项全套通过79.188秒，包括实际Dev-check的report模式不能绕过缺失EOS契约，以及ambient AMP拒绝。[最终日志](2026-11-29-general-sft-eos-verification.log)。测试明确核对Jinja未被改写；未修改实际模型目录或正式训练数据。

## 交付

- [eos.py](../scripts/train/instruction/eos.py)：General-SFT专用tuner、共享行/优化范围契约、保存逐值核对、恢复完整性；[integrity.py](../scripts/train/instruction/integrity.py)：裸HF精度守卫、固定参考末端、合并/落盘logits及EOS行检查、导出dtype处理。
- [common.sh](../scripts/train/downstream/common.sh)仅instruction选择新tuner；[plugin.py](../scripts/train/downstream/plugin.py)注册插件、放行唯一EOS参数并核对其optimizer成员；其他下游仍LoRA-only。
- [finish.py](../scripts/train/instruction/finish.py)候选显式要求EOS契约，FP32 safe_merge及源存储dtype独立重载检查，失败不更新正式指针；[dev_check.py](../scripts/train/downstream/dev_check.py)增加仅显式启用的--require-eos-contract，保留历史一般读取接口。
- [README](../scripts/train/instruction/README.md)说明参数范围、记录/恢复兼容、合并精度与检查成本；[test_eos.py](../scripts/train/instruction/test_eos.py)可重复本地生命周期检查。

验收边界：代码接入和小模型生命周期已验证，未在学校Py3.12/Torch2.11 GPU或真实1.7B上运行，也未进行正式生成质量验收。未声称修复版INS已训练或质量通过；现有B实验checkpoint仍保持原未通过结论。

发布指针负例使用注入的合并异常、mock候选质量检查，仅证明失败路径保留旧指针；实际EOS保存/重载/合并及缺失契约拒绝由其他真实小模型/CLI检查覆盖，不将mock称为正式质量验收。补充AST（6模块）、文档本地链接（10个）、两shell语法和git diff --check均通过，scripts/train、scripts/model_build、src无新增__pycache__。

当前停在用户指定的第一件。第二件“保留训练模板并对齐导出Jinja”待用户审阅后再开展；当前导出模板不一致仍保留为明确未解决项。无训练启动、部署或Git提交。

后续状态：用户随后授权的[第二件Jinja导出对齐](2026-11-29-general-sft-jinja-export.md)已完成代码与验证；第一件由用户提交为eace860。旧测试“Jinja保持原样”指当时阶段边界，当前测试改为“源Jinja保持原样、发布副本对齐”。本页保留第一件当时的检查结果与授权边界。
