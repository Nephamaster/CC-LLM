# SQuAD 采样、引擎 seed 与生效配置记录修复

> 实卡接续：学校Base-A/v2九题已确认temperature=0、engine/request seed=42、最终参数完整捕获；终止异常与5/9题跨后端分歧仍在。见 [修复后分析](../experiment/p0_01_generation/analysis/v2/report.md)。本轮使用P0专用观察器，正式LMEH/专项新记录器的GPU路径仍未另行验收；下文保留原实施时的本地验证记录。

基线：`master / d5bcc588fcd33b1676d42a945732d92d01c4e0f0`。用户明确授权三项实施。保留 `command.md` 已有修改、全部历史实验和分析；未切分支、暂存、提交或推送，没有改变远端运行。

## 实施结果

1. `BudgetedSQuAD2.construct_requests` 对真实生成请求显式加入 `do_sample=false, temperature=0`，仍保留预算256、原Prompt/停止串和第二个unanswerable loglikelihood请求。两个harness生成入口共用明确的greedy策略：HF单beam/单返回序列，vLLM单返回序列；分别转换后端专用字段，避免冻结请求跨后端复用时将vLLM的seed/n传入HF。任务预算和候选评分未改。
2. `build_vllm_backend` 默认显式传引擎seed42，生成请求也传42。它同时覆盖正式LMEH和P0-01 A。专项Swift显式设置Torch RNG42、VllmEngine seed42和RequestConfig seed42；HF不接受的seed字段不会被传到model.generate。manifest区分evaluator、fewshot、engine、request的seed。
3. 新增 `scripts/evaluation/generation_config.py`，在真实后端调用边界记录关键有效配置。HF于 `_get_stopping_criteria` 处捕获已解析的长度、EOS和停止条件；vLLM于 `SamplingParams.update_from_generation_config` 调用完成后捕获。Swift `_prepare_generation_config` 的结果单独标prepared，不能冒充effective。日志记录dispatch ID、关键配置、请求信息、观察状态及异常类型，不复制Prompt/训练args。钩子在正常或异常退出时恢复；harness候选loglikelihood不计为自由生成dispatch。

LMEH输出为本轮 `generation_config.jsonl`，专项输出为 `predictions.generation.jsonl`。manifest/predictor保存 `generation_protocol` 和 `generation_trace`；覆盖摘要仅指当前进程dispatch。没有自由生成时覆盖为null，捕获不到时明确false，不用声明值推断生效值。P0-01仍保留原来的更详细Token/停止事件记录，修复后通过其已有观察验证新配置即可。

专项预测身份新增 `greedy-seed42-v1`。旧预测缺少该标识或与新协议不同会拒绝推理复用，并要求新RUN_DIR，旧文件保留。同一协议已完成预测仍可复用；纯score不受此推理入口检查。这项兼容变化用于避免配置改变后把旧seed结果重标为新结果，没有扩展修改其他身份判断。

## 验证

最终执行：

```bash
PYTHONDONTWRITEBYTECODE=1 /tmp/cc-p0-01-20261126-env/bin/python -B \
  -m unittest scripts.evaluation.test_generation_config experiment.p0_01_generation.checks -v
```

**20项全部通过**，13项新增检查与7项既有P0检查，耗时11.544秒。最终日志 `/tmp/cc-generation-config-final-checks-v2.log`；此前19项通过日志 `/tmp/cc-generation-config-final-checks.log` 保留。环境为Python3.14.6、Torch2.15.0+cpu、Transformers5.22.2、ms-swift4.6.1、lm_eval0.4.13，不是学校服务器的Python3.12/GPU组合。

覆盖真实上游SQuAD请求构造、HF/vLLM字段转换与长度拒绝、引擎/request seed传递、真实小型HF生成前后Token一致及最终max_length捕获、真实Swift-HF小模型生成与配置落盘、vLLM合入EOS默认值后捕获、跳过候选评分、未知观察、异常恢复、中断时manifest保留最新观察覆盖、旧预测拒绝与同协议复用。vLLM使用隔离API替身检查，没有真实vLLM包或GPU执行，不能称vLLM实卡通过。

初轮新增测试有一项fixture缺config.json导致加载身份失败；补齐fixture后，下一轮暴露Swift惰性导入在替换VllmEngine时触发不存在的vLLM包，已改为在模块字典中隔离替身。两者均为测试设置问题，日志分别保留于 `/tmp/cc-generation-config-checks.log`、`/tmp/cc-generation-config-checks-v2.log`。真实CPU路径与最终全量定向检查随后通过，没有通过跳过或降低断言解决。

文档链接、修改/新增Python AST和git diff --check另行核对。所有Python命令使用 `PYTHONDONTWRITEBYTECODE=1`、`-B`，不清理既有缓存。

## 实卡接续与限制

本地未加载学校的Base/Shared真实检查点，未修改训练、CLUE/C³Bench评分、固定Dev阈值、任务Prompt、预算或停止串。20项本地检查不证明真实模型已经正常终止，也不证明两条历史greedy分歧消失。

在学校服务器同步当前 `scripts/evaluation/` 和实验代码后，只补跑Base-A：

```bash
GPU=1 bash experiment/p0_01_generation/run.sh \
  --run-dir experiment/p0_01_generation/runs/v0 \
  --models base --groups A
```

GPU编号按空闲物理卡设置。会生成A/v2等新版本，沿用冻结输入，保留采样A/v1与失败A/v0。核对SQuAD三题实际temperature=0、greedy，engine seed=42、request seed=42，EOS/停止串/预算不变，并继续观察生成异常。完整目录返回后再更新分析版本；原样解释旧结果不重标配置。

正式LMEH新运行可直接观察 `generation_config.jsonl` 与manifest；专项新运行观察 `predictions.generation.jsonl`。若 `all_calls_observed=false`，保留日志并核查服务器实际依赖API，不将该轮标为生效配置捕获完整。
