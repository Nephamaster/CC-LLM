# General-SFT导出Jinja对齐：实现与验证完成

用户已审阅第一件后授权“现在开始jinja”。本轮只保留Swift训练协议并对齐新General-SFT导出的Tokenizer/Jinja；不改已有模型目录、Char/PGCA构建或CPT，不启动真实INS训练。当前基线master/eace860dfa70a2799805fdf5e5e63ce4e50b02c6，工作区起始干净；该提交已包含前轮EOS实现，由用户完成，非本轮提交。无add/commit/push。

实现：新增可读chat_template.jinja与template_export.py。在finish保存processor的位置依据实际保存的cc_llm_instruction/Swift结构、默认System及停止词生成便携模板；重新加载Tokenizer后对比词表、Jinja和Swift渲染/编码，失败阻止正式模型指针更新。训练模板、标签、EOS参数/合并链路保持原协议。原Tokenizer对象和源文件保留原Jinja，只修改新导出副本。

原生模板支持现有纯文本对话、初始System/空System抑制默认值、多轮、相邻同角色合并、原文空白与字面think标记；工具schema和多模态未作为本轮已训练协议支持，不静默套用原Qwen工具格式。默认System（包括由txt解析的内容）嵌入导出模板，不要求HF使用者访问训练时文件。enable_thinking不会给固定直接答案协议额外添加空块。

## 已确认边界

实际Base1641 Tokenizer编码探针发现：Swift按loss边界分段Tokenize。历史Assistant以一个或多个换行开头时，HF整段Tokenize可能把header末尾换行与正文换行合并；原文完全相同，full training IDs和后续history prompt IDs仍可能不同。普通答案、前后空格、字面think及结束标记样例IDs相同。结果在本轮真实Base Tokenizer探针实测，不能声称“纯Jinja保证所有输入逐Token一致”。

本轮保留原文和训练编码，不修改BPE、训练分段或删换行。导出门槛为固定正常案例及最多10条真实Dev对话的各轮推理Prompt IDs严格一致、完整文本一致；完整训练IDs另列记录，不混为硬性HF训练标签复现。换行边界作为单列已知限制展示；若真实Dev推理前缀遇到不一致则阻止发布，不自动放宽。HF模板供推理使用，不替代Swift的训练label构造。仍需保持该限制随交付可见。

## 验证

沿用本地临时CPU环境/tmp/cc-p003-closeout-env，Py3.14.6/Torch2.15cpu/Swift4.6/PEFT.20/TF5.19；不改变学校依赖。新增无模型权重的模板检查及EOS合并/发布失败回归；读取已下载Base/Shared Tokenizer离线检查真实BPE，无真实模型前向。全程PYTHONDONTWRITEBYTECODE=1与-B。

阶段结果：5项独立模板检查通过8.923秒。初次验证误将Transformers5.19默认返回的BatchEncoding与list比较，已显式return_dict=False，未放宽比较标准。

真实Base1641/Shared1000 Tokenizer：各7固定案例+10条冻结Base短Dev对话，共每模型18个生成Prompt逐ID相同、17份完整文本相同。相同消息在两份真实Tokenizer及各自保存的Swift协议下检查，不冒称两份历史Dev视图全量重放。[详细结果](2026-11-29-general-sft-jinja-real-tokenizers.json)。已知换行边界在两模型上均复现（文本相同，第二轮Prompt IDs不同），限制保留。

首轮9项生命周期回归8过1失败：新加的独立Jinja失败注入提前暴露finish进程未注册cc_llm_instruction（旧测试预先import插件掩盖）。在integrity.points中显式注册原插件，使独立进程与训练进程初始化一致；未改变模板定义。最终9项通过82.146秒：[生命周期日志](2026-11-29-general-sft-jinja-lifecycle.log)。包含真实小模型Base/PGCA级联合并落盘、完整EOS训练/恢复/保存及两进程Gloo，并核对Jinja失败时旧指针不变。失败注入的候选质量检查mock仅用于指针守卫，不声称正式质量通过。

最终6项独立模板检查通过9.112秒：[模板日志](2026-11-29-general-sft-jinja-template-checks.log)。覆盖保存重载、源文件/内存Tokenizer不变、默认System文件内容自包含和空System覆盖、字面think/空白保留、协议漂移/错误导出拒绝、工具/多模态不静默fallback，以及真实BPE换行合并导致Dev前缀不一致时拒绝发布。该BPE夹具先误用默认ByteLevel正则（已将换行分开、未形成目标merge），改为明确use_regex=False后才真实复现边界；未放宽断言。

复核命令：`PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /tmp/cc-p003-closeout-env/bin/python -B -m scripts.train.instruction.test_template_export`，生命周期将模块换为 `scripts.train.instruction.test_eos`。

## 交付与边界

- [chat_template.jinja](../scripts/train/instruction/chat_template.jinja)：可读的固定直接答案对话协议；[template_export.py](../scripts/train/instruction/template_export.py)：从保存的Swift模板校验结构并嵌入配置、保存和独立重载核对。
- [finish.py](../scripts/train/instruction/finish.py)接入导出，instruction_selection.json引用chat_template_check.json；[integrity.py](../scripts/train/instruction/integrity.py)仅补独立进程模板注册。
- [模板测试](../scripts/train/instruction/test_template_export.py)、[EOS/导出回归](../scripts/train/instruction/test_eos.py)、[操作说明](../scripts/train/instruction/README.md)。

代码只对以后新导出的General-SFT模型生效。本轮没有修改学校或本地现有模型产物，没有运行真实1.7B/GPU推理/训练，也不证明外部生成质量恢复、所有历史输入逐Token相同或HF能复现Swift训练labels。既有模板内容/权重历史证据保留；当前模型可发布与否仍需原质量验收。无Git提交或推送。

交付检查：5个修改/新增Python模块AST、11个本地文档链接和git diff --check通过；scripts/train、scripts/model_build、src无新增__pycache__。复核两真实Tokenizer的正常/冻结Dev数据，各17份完整训练输入IDs也全部相同；此结论仅限这34份已测记录，换行边界不在其中。最终仍为master/eace860基线，变更留在当前工作区供审阅。
