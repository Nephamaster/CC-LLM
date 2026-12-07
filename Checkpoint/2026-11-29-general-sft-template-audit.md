# General-SFT模板核查：Swift内部对齐，导出Jinja协议不同

> 后续用户已授权并完成[新导出Jinja对齐实现](2026-11-29-general-sft-jinja-export.md)。本页保留当时核查证据；已有模型目录未改，另确认分段分词导致的换行边界限制，不将文本对齐夸大为所有输入的IDs等价。

用户在EOS正式链路实施前询问chat template是否正确。本轮仅核查、记录；未开始EOS接入或修改训练/发布代码，未启动训练。基线master/1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05，保留.gitignore/TODO.md/command.md既有dirty。

## 结论

当前cc_llm_instruction继承ms-swift4.6的qwen3_nothinking，是直接答案的ChatML协议。训练及仓库恢复该Swift协议的推理内部自洽，不能据此认定模板导致既有EOS同权重约束。该协议与官方Qwen3混合思考模板的enable_thinking=False渲染不等价。

已确认一个独立交付缺口：Base1641和Shared1000模型目录保留的chat_template.jinja会在非思考生成前缀插入空think块，实际Swift训练协议没有该块。外部直接用AutoTokenizer.apply_chat_template(enable_thinking=False)得到不同Prompt。仓库的training_template和LMEH install_chat显式恢复Swift模板，所核查路径没有因这个Jinja发生同样切换。外部实际质量影响未测，不能将其追认为当前仓库实验异常根因。

## 证据

- scripts/train/downstream/plugin.py:19、145：qwen3_nothinking注册为cc_llm_instruction；instruction/run.sh指定enable_thinking=false、add_non_thinking_prefix=false；原Base/Shared args和P0-03 labels.json的template_backend均swift，设置一致。
- scripts/evaluation/inference.py:66恢复保存的Swift模板；scripts/evaluation/lmeh/chat.py:11、67将Harness格式化替换为该Swift模板并核对IDs。
- scripts/train/instruction/finish.py:71保存processor，但没有把原有Jinja改写为实际训练协议。已下载Base/Shared benchmark目录中的Jinja含空think块分支。
- 学校原完整视图重编码：Base Train104968行/109533个Assistant EOS、Dev2134行/2255 EOS；Shared Train104754行/109278 EOS、Dev2129行/2250 EOS。四份EOS监督覆盖100%、前缀不一致0行、非Assistant监督0、collator改标签0。原始记录位于experiment/p0_03_eos/runs/v0/{base,shared}/labels/labels.json。这是保存参数下重编码，不冒充历史encoded缓存。
- 本轮本地仅加载两份已下载Tokenizer/processor，无模型权重。真实Swift编码单轮+含system的多轮，共4例：训练/推理前缀相同、每轮Assistant EOS受监督；HF原生非思考渲染与Swift的Prompt IDs在4例均不同。输出留在/tmp/cc-p003-template-audit-20261129.json。

Swift实际训练示例（换行是真实换行）：

```text
<|im_start|>user
你好<|im_end|>
<|im_start|>assistant
你好！<|im_end|>
```

对应推理Prompt在assistant后换行结束；原生Jinja在其后额外渲染`<think>\n\n</think>\n\n`。字符串尾部差异还会影响换行的BPE切分，不能简单把Token ID差异当作只追加固定个数Token。

官方对照（2026-11-29读取）：[Qwen3-1.7B tokenizer配置](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/tokenizer_config.json)包含该空块分支；[官方用法](https://huggingface.co/Qwen/Qwen3-1.7B#switching-between-thinking-and-non-thinking-mode)使用enable_thinking=False。基座SFT可以选择直接答案ChatML；不应把本项目协议称作与官方混合思考模板逐Token相同。官方指令模型参考应使用它自己的原生协议。

## 范围与下一步

建议保留当前SFT直接答案协议，EOS接入无需顺带改训练模板；导出Jinja对齐是一个独立的必要交付修复，需与用户确认是否纳入其指定的EOS单步范围，不自动夹带修改。不能只在推理加think块而不改变训练协议，也不应为适配遗留Jinja直接重做训练。

环境：本地Py3.14.6/Torch2.15cpu/Transformers5.19/Swift4.6，CUDA不可见、HF离线；两份实际Tokenizer正常加载、四例编码成功。全程PYTHONDONTWRITEBYTECODE=1与-B，无新增项目__pycache__；未清理旧缓存。CPU编码检查不证明额外think前缀的真实生成影响，不完成P0-06后端全局验收。

## 构建阶段归属补充

用户追问是否应在最初Char/PGCA构建时修改。代码链路：src/vocab/semantic_vocab.py::_write_tokenizer_assets先保存源Tokenizer（包含原模板），src/embedding/semantic_embedding.py:118–119保存Char权重/Tokenizer，src/pgca/build_pgca.py:374复制Char完整目录，SFT finish.py:71再次保存processor，未写入实际Swift协议对应的Jinja。

判断：构建阶段应验证Tokenizer特殊Token映射及所携模板可解析、可继承，但词表/结构改造本身不决定未来SFT协议；把Jinja改为直接答案协议不是Char/PGCA构建的必然要求。项目可以提前统一声明该协议，然而最终SFT导出仍必须依据实际训练模板生成/校验，而不能依赖早期继承。Base→INS路线没有经过Char/PGCA构建，也会发生当前不一致，故仅修构建阶段不能覆盖全部路线。当前缺口的主要修复点是General-SFT导出和模板一致性验收；不需要为Jinja元数据对齐重建权重或重跑CPT。尚未实施修复。
