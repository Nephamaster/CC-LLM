# 独立 FP32 Cache 数值验收

## 范围与实现

用户根据实卡对照结果授权实施下一步。修改当前工作区的 `scripts/train/downstream/dev_check.py`，不改模型、Adapter、训练参数或异常率/停止率门槛。

完整验收先用原模型精度完成固定 Dev 生成、EOS、Prompt、LoRA 和 Cache 健康对照。冻结每通道第一条的同一前缀与参考 Token，释放原模型与模板，再独立重新加载同一权重与 Adapter 为 FP32；关闭 TF32/autocast，执行原 Cache 数值及长度检查。默认 FP32 容差仍为 1e-4/1e-4，不直接扩大 BF16 容差。独立副本的浮点参数若非 FP32，按失败处理。

报告的 `probes[].cache` 作为 FP32 数值验收结果，`cache_deployment` 保留原精度诊断；`generation_dtype/cache_numeric_dtype/cache_numeric_tf32` 明示精度。原精度生成健康不一致、FP32 数值/长度失败、异常输出等仍会阻断。FP32阶段异常保留已经生成的样本和诊断，并写入cache_numeric_error。训练保存时的轻量检查不额外加载模型。General-SFT合并后完整验收复用同一入口。

同步更新根 README、pipeline、评估 README、下游 README 和指令训练 README。

## 验证与边界

- `PYTHONDONTWRITEBYTECODE=1 env/bin/python -B -m unittest scripts.train.downstream.test_dev_check scripts.train.instruction.test_finish -v`：12项通过。新增8项以模拟加载和真实决策逻辑验证精度分离、释放原副本后加载、TF32恢复、异常保留报告、缺失/失败数值结果继续阻断、原质量失败不被覆盖，以及轻量保存检查不增加加载。另4项覆盖调用者选模合并/发布流程。
- 已有服务器实卡报告的离线决策回放：CSC、CGEC转为通过；ACT数值完整性通过，但保留punctuate两条异常，质量与总验收仍失败。每组输入的质量比例未改，FP32原始容差均为1e-4。记录位于 `experiment/downstream_validation/analysis/fp32_gate_replay.json`。
- 语法检查和 git diff --check通过。用户已有未跟踪的训练实验.xlsx未改动。
- 本地无Torch和完整权重，上述测试不代表新入口已实卡闭环。此前真实FP32对照是该策略的依据；需用户同步dev_check.py后重新运行原评估命令验证新流程。无需重新训练或合并模型。

本轮没有修复ACT稀有字的预测分布问题，也没有将ACT未通过标记为通过。
