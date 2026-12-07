# P0-05后续：官方CMNLI预算与停止原因对照

## 范围与基线

用户纠正下一步顺序后明确授权继续，只做官方Qwen3-1.7B同8题128/512 Token与原始停止原因对照。不启动General-SFT、不追加旧Base/Shared评测、不改正式Prompt/抽取/预算、不跑全量。master/822d17d及前轮datasets修复dirty保留，不换分支/add/commit/push。

## 已实施

experiment/p0_05_cmnli_budget独立目录：从学校v3官方CMNLI样本和前32Prompt记录冻结8个原始doc、gold、User消息、渲染文本/IDs及128档输出；cases.jsonl/inputs.json无需学校再次下载Dataset。固定来源和语义/源码摘要。使用原生官方非思考模板、同一HF/BF16/SDPA/batch1/greedy/Cache On/seed42，仅预算128→512。

复用p0_02_official.worker.prepare的完整官方1.7B形状/EOS/模板/权重预检及generate_cases，复用p0_01_generation.records.HFTrace保留generate前缀IDs、原始生成IDs、真实EOS/MaxLength/StopString事件并恢复钩子。模型只加载一次，每独立请求重设seed；所有Prompt必须与v3逐ID一致，512预算预检查溢出且拒绝截题。记录模型元数据摘要和权重stat，不能声称整份权重哈希；结束后检查文件元数据/权重stat未变。

summary分别给两档有效选项/正确数/实际停止事件、长度预算而无EOS事件、两档raw token前缀/非预算配置是否相同、128输出文本是否复现v3、512是否从invalid变valid。停止事件可能重叠，保留全事件；complete只表示完整收集，all_pairs_controlled另给受控配对结果，不自行宣布提高正式预算。

启动入口run.sh --model参数，单官方模型/16条生成，自动新vN/成功失败归档。只读本地模型、无训练、无需NLTK/Swift/vLLM参与此任务。复用学校已有p0_01/p0_02和公共评测模块，新增目录包含冻结输入，不依赖下载v3全包。

## 本地验证完成与待真实运行

7项本地检查12.776秒通过：真实小型HF/BF16两档自然EOS、两档长度上限与raw前缀/非预算配置、固定8题、Prompt IDs不一致在权重加载前拒绝、严格官方模型形状守卫、子进程失败和输入损坏仍归档。另检查完整收集与受控配对状态分开；raw前缀不一致不得all_pairs_controlled，CLI在不受控或不完整时返回非零但保留记录。

独立使用已下载的真实官方Tokenizer（无权重）检查8/8原生非思考文本/IDs逐位匹配v3，Prompt长度73..134、最大含512预算646，低于8192，不需要截题。证据在verification/checks.log、environment.json、official-tokenizer.json。README/学校一条命令及TODO状态已更新；静态AST、shell语法和文档本地链接通过。所有生产评测/训练实现未新增改动，只新增独立实验工具及相关状态文档；已有dirty修复保留。

学校真实权重/GPU尚未执行。用户只同步experiment/p0_05_cmnli_budget全目录，沿用官方完整模型路径传--model，顺序共16次生成，下载新runs/vN.tar.gz即可。冻结输入齐备，无需再下载CLUE或NLTK资源，无需重跑v3三模型。

全部Python使用-B/PYTHONDONTWRITEBYTECODE=1，未清理既有缓存。与用户保持的当前任务严格一致，后续新模型训练验收仍独立待办。

## 后续：学校v0分析完成，自动打包取消

用户下载v0后要求分析，并明确后续实验取消自动打包run目录。本轮只读审计16条实际记录：128档8/8仅MaxLengthCriteria、均128 Token、无EOS；512档全部185–401 Token生成151645自然EOS，EOS/停止串同时触发是同一停止事件，7/8有效选项、4/8正确。8对实际Prompt/前128raw IDs/非预算配置一致，128文本8/8复现v3。剩余cmnli/6先在Satyajit Ray里遇到S，末尾虽写C，冻结first-capital仍S/invalid，不人工补第5题。见analysis/v0/report.md、audit.py/json/log；原始runs/v0不改写。

本组预算原因确认，可收尾；建议后续版本化调整正式CMNLI预算，抽取规则另处理。本轮未改正式预算/Prompt/抽取器/模型，没有训练或重新运行学校模型。

当前p0_05_cmnli_budget/run.py与p0_05_clue_full/run.py移除tarfile/自动打包，只打印并保留新run目录，summary/status/log在失败/输入损坏时仍保存。对应检查改为验证目录存在且没有新tar；5项14.078秒通过，日志verification/no_auto_archive/checks.log。全局experiment/README与TODO约定后续新实验/复用入口均不自动打包，历史已完成脚本与既有压缩包保留，未批量重写来源记录。上述旧段落的“下载tar”指实施时历史行为，已被本条新约定替代。

此前未提交的兼容修复继续保留；本轮无add/commit/push。新实验/相关文件被Git忽略，后续同步目录/修改过的run.py即可。所有Python仍-B，无项目缓存清理或环境升级。
