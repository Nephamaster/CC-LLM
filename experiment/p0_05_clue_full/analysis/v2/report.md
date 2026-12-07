# 学校v2：官方模型已完成，Base-INS模型路径未指向完整权重

**本次整轮失败的直接原因是Base-INS传入了训练父目录，该层没有可用的config.json。官方九任务小样本已经完整完成，应保留；Shared未启动。** 本轮按用户要求仅分析，不修改评测代码、启动器或学校环境。

## 阶段与错误

[summary](../../runs/v2/summary.json)记录：

| 阶段 | 返回码 | 当前结论 |
|---|---:|---|
| metric-check | 0 | v1资源权限修复生效 |
| data-check | 0 | v0单划分加载修复生效，九任务数据预检通过 |
| official | 0 | 实际GPU九任务小样本完成，产物可保留 |
| Base-INS | 1 | 在模型目录校验处退出，没有进入模型加载/推理 |
| Shared-INS | 未执行 | 上一步失败，顺序启动器停止 |

[Base-INS.log](../../runs/v2/Base-INS.log)最后一行是：

```text
ValueError: not a local full HF checkpoint (config.json required):
/mnt/disk4t/heyuxuan/work/CC-LLM/outputs/train/Qwen3-1.7B-Base-INS
```

调用点为`run.main → checkpoint_identity`。源码检查要求路径为目录且该层存在config.json，随后才检查是否为完整权重而非adapter。当前失败尚未到后续检查，不能据此推断权重损坏、Swift模板错误、EOS异常或OOM。

## 为什么现在才暴露

实验启动器只提前检查三个参数的`is_dir()`；训练父目录本身存在，因此通过了这层检查。真正的完整checkpoint检查在各模型子进程启动时执行，Base排在official之后，所以官方约216秒的评测结束后才报错。

父目录选择不符合评测入口要求；启动器的前置校验也不充分，未在耗时模型步骤之前发现这个参数问题。当前三个模型按顺序执行，一路失败停止后续；并没有自动尝试父目录下的模型、改用其他checkpoint或丢失官方已完成结果。

## 历史中实际用过的完整目录

[P0-01原始experiment.json](../../../p0_01_generation/runs/v0/experiment.json)及相应base/shared的prepare/model.json记录的是：

```text
Base:
/mnt/disk4t/heyuxuan/work/CC-LLM/outputs/train/Qwen3-1.7B-Base-INS/benchmark-checkpoint-1641

Shared:
/mnt/disk4t/heyuxuan/work/CC-LLM/outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT-INS/benchmark-checkpoint-1000
```

因此Base当前参数比历史完整路径少了`benchmark-checkpoint-1641`这一层。以上是本轮已重新读取的历史实跑记录，不是对学校当前文件系统的远程核验；当前子目录是否仍在、config/权重/args.json是否齐全仍需在学校确认。Shared本次未执行，其实际传参未列入已执行阶段summary，不能断言Shared也传错；只能给出应核对的历史路径。

## 官方结果完整性及局限

[official manifest](../../runs/v2/results/clue_v2/official/v0/manifest.json)为complete=true，真实BF16/HF，limit=8，原生非思考模板；121个Prompt文本与IDs核对，64/64次自由生成配置均被观测。九个samples文件各8条，CHID包含8个完整组、57个空位和570个候选分数，逐组矩阵齐全。主结果见[table_metrics](../../runs/v2/results/clue_v2/official/v0/table_metrics.json)。

| 任务 | 本轮主分 | 分母/补充 |
|---|---:|---|
| AFQMC | 6/8 | 全部预测A，8题不代表整体类别分布 |
| TNEWS | 7/8 | 预测分布覆盖6类 |
| IFLYTEK | 2/8 | 2条invalid |
| CMNLI | 0/8 | 8条均未抽取出有效A/B/C |
| WSC | 6/8 | A/B各4条 |
| CSL | 4/8 | 1条invalid，其余7条均B |
| CMRC2018 | EM 2/8 | 官方F1均值0.803919 |
| CHID | 7/57 | 按空位计分，非8组准确率平均 |
| C3 | 7/8 | 仅前8题 |

这些是固定冒烟样例结果，不是全量成绩、三模型对照或质量验收。CMNLI输出全部为较长分析，未产出可提取的选项，且多条文本在句中结束；这支持“答案尚未在当前预算内输出”的怀疑，但现有记录没有逐条原始输出Token/停止原因，不能将所有样例都确认成预算截断，更不能把0/8解读为8条语义判断全错。此问题应和本次模型路径错误分开处理，不按这8题擅自调Prompt、预算或抽取器。

official.log末尾还出现`fatal: not a git repository`。同版本Harness的Git版本采集会调用git并捕获失败；结果中的git_hash为null，official返回码为0且manifest完成。这条信息影响版本记录，不是本次Base进程退出原因，也不构成丢弃已有官方结果的依据。

## 建议后续范围（尚未实施）

1. 核对Base/Shared完整权重子目录及config、Tokenizer、args.json，修正参数。不要改写或补造父目录的config来绕过检查。
2. 如修启动器，优先补三路完整checkpoint前置检查；保留已有官方结果，只补Base/Shared两路，避免再次运行官方。当前全三模型入口没有按阶段跳过参数，直接原样重跑会再跑官方。
3. 对三模型新协议完成情况与官方CMNLI的invalid/预算现象分别验收；完成进程不等于生成质量通过。

目前只保存本分析及Checkpoint，无新模型执行，无生产代码改动。基线master/822d17d及此前未提交的v0修复；v1私有资源启动器同样保留。
