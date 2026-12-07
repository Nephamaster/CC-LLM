# CC-LLM 论文

[英文评审稿](main.pdf) · [中文对照稿](main-zh.pdf) · [改稿前的完整备份](../Checkpoint/paper/paper-original-2026-12-01.tar.gz) · [修订与证据记录](../Checkpoint/paper/2026-12-01-acl-revision.md)

论文考察字符对齐与音形记忆对自回归中文建模的作用。英文主文件为 `main.tex`，中文主文件为 `main-zh.tex`，对应章节放在 `sections/`。两稿共用参考文献，各自嵌入本语言的五幅矢量图。英文稿按 ACL 匿名长文排版，中文供作者对照阅读。

## 编译

在 `paper/` 中运行以下命令。英文使用 pdfLaTeX，中文使用 XeLaTeX 和 ctex；两者均由 latexmk 调用 BibTeX。

```bash
latexmk -pdf -synctex=1 main.tex
latexmk -xelatex -synctex=1 main-zh.tex
```

在空目录复现英文 PDF 所需的文件为 `main.tex`、英文 `sections/*.tex`、`custom.bib`、`acl.sty`、`acl_natbib.bst` 和下表的五个英文图件。中文编译使用同名的 `-zh.pdf`。两份模板文件来自 ACL 官方仓库的固定版本。[模板源文件](https://github.com/acl-org/acl-style-files/tree/d5adc823ff0f80f98c80405ca0ab66c68e684409) · [ARR 篇幅说明](https://aclrollingreview.org/cfp)

## 图件与数据

| 图 | 英文矢量文件 | 读图方式 |
| --- | --- | --- |
| 1 · 模型结构 | [architecture.pdf](figures/architecture.pdf) | 跟随“去银行”的最后一字，查看有效读音、屏蔽槽、字形槽与解码器的两条注意力路径。 |
| 2 · 字符对齐的代价 | [token_lengths.pdf](figures/token_lengths.pdf) | 按原文中目标汉字的占比分组，比较单篇词元增幅的中位数、四分位区间和第 10 至 90 百分位。 |
| 3 · 固定权重干预 | [branch_interventions.pdf](figures/branch_interventions.pdf) | 点与线段给出按目标加权的损失差及其置信区间。曲线给出损失增量超过各个阈值的序列比例。 |
| 4 · 多音字配对 | [reading_pairs.pdf](figures/reading_pairs.pdf) | 上部展示四个真实语境中的全部候选读音。下部每列一个字，每行一个模型层，共 300 个配对结果。 |
| 5 · 联合训练轨迹 | [joint_trajectories.pdf](figures/joint_trajectories.pdf) | 三组运行分别展示验证损失及每 500 步的降幅，横轴保留各自的观测区间。 |

## 复核实验数字

下面的命令在仓库根目录执行。分词统计需要 Python 3.10+ 与 `tokenizers`（本次为 0.23.2），配对读音统计只需 Python 标准库。分词和干预图使用 NumPy、Matplotlib、DejaVu Sans 和 AR PL SungtiL GB。配对图与训练轨迹图使用 Cairo、PangoCairo、Noto Sans CJK SC 和 Poppler 的 `pdftoppm`。

```bash
PYTHONDONTWRITEBYTECODE=1 python -B paper/scripts/tokenization_cost.py
PYTHONDONTWRITEBYTECODE=1 python -B paper/scripts/reading_pairs.py --counts-only
PYTHONDONTWRITEBYTECODE=1 python -B paper/scripts/reading_pairs.py
PYTHONDONTWRITEBYTECODE=1 python -B paper/scripts/validation_figures.py
PYTHONDONTWRITEBYTECODE=1 python -B paper/scripts/training_trajectories.py
```

单独更新方法示意图时，从仓库根目录执行以下命令。日常编译论文直接读取 PDF。

```bash
fig_build_dir=$(mktemp -d)
xelatex -halt-on-error -output-directory="$fig_build_dir" -jobname=architecture paper/scripts/architecture.tex
xelatex -halt-on-error -output-directory="$fig_build_dir" -jobname=architecture-zh '\def\ChineseLabels{}\input{paper/scripts/architecture.tex}'
cp "$fig_build_dir/architecture.pdf" "$fig_build_dir/architecture-zh.pdf" paper/figures/
```

| 论文问题 | 本地证据 |
| --- | --- |
| 单字覆盖和语料长度 | [目标字词典](../models/Qwen3-1.7B-Base-Char/features/char_features.json)、[分词统计脚本及两套 tokenizer 路径](scripts/tokenization_cost.py)、[阶段一/二验证语料](../data/pretrain) |
| 固定权重下的分支与均匀注意力干预 | [开关分支的逐序列测量与清单](../outputs/experiments/rnd2/p0_pgca_probe)、[均匀权重的逐序列测量与清单](../outputs/experiments/rnd2/p0_uniform_pgca) |
| 50 个多音字的配对选择、词典属性是否能区分字符 | [逐例注意力和人工复核的读音](../outputs/experiments/rnd2/p0_pgca_probe/probe_samples.jsonl)、[复核与绘图脚本](scripts/reading_pairs.py) |
| 模型构建、训练暴露量与验证走势 | [建模产物](../models)、[六处注入的训练记录](../outputs/experiments/rnd2/training)、[九处注入的共享及级联模型](../outputs/train)、[级联训练快照](../experiment/training_records/2026-12-01-hierarchical-phase2b-analysis.md) |
| 指令微调后的任务迁移及终止异常 | [通用基准输出](../outputs/evaluation)、[题目配对与评测配置](../Checkpoint/2026-11-26-ins-benchmark-comparison.md)、[特殊词元输出行](../experiment/p0_03_token_rows/analysis/v0/report.md)、[结束符行干预](../experiment/p0_03_eos_ab/analysis/v1/report.md) |

训练量按训练阶段及日志区间给出。语言模型的负对数似然按有效的下一词元目标加权。多音字分析分别以 100 个语境和 50 对语境为分母。历史 CLUE 表采用当次本地评测协议。早期图片 `fig1_architecture` 至 `fig4_benchmarks` 和原制图入口仍可用于对照初版。

当前证据支持对固定检查点解释音形记忆的使用情况。字符模型独立重训后的净收益、完整级联模型的下游效果，以及拼写纠错、语法纠错和古汉语的匹配对照，仍须正式实验。

本轮图表改版以前的稿件另存于[改图前备份](../Checkpoint/paper/paper-before-figures-2026-12-01.tar.gz)。[图表核验记录](../Checkpoint/paper/2026-12-01-acl-figures.md)给出样本量、绘图口径和排版检查。
