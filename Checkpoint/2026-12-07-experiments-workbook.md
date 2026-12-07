# experiments.xlsx 最新实测结果填充

用户要求更新 `experiments.xlsx` 的 Phase1&2、CSC&CGEC，仅Base与级联模型；Char-CPT尚未训练不填。本轮只处理有本地实测的1.7B，保留表格格式及其他规模原内容，未修改实验代码或提交Git。

## 用户确认的边界

- 保留Phase1 PPL口径；本地只有INS后PPL，因此整个PPL区域不动，不将INS数据填进Phase1表。
- CSC&CGEC的Base行暂无本轮对应数据，Char-CPT行尚未训练；按用户明确选择保留这两行旧数值，本次不更新。它们不能当作本轮已核对的实测结果。
- 其余模型规模和全部其他sheet不动；未清除其预填/历史值，也未对这些数值作实测确认。

## 已更新范围与口径

- Phase1&2：Base-INS和Char-PGCA-INS的1.7B通用5项及CLUE五组，共20个指标格。
- CSC&CGEC：级联1.7B行B8:M8，LEMON七域宏平均和CSCD-NS的raw句子级纠正P/R/F1；FCGEC Valid、NaCGEC显式参考Test的ChERRANT P/R/F1。按表头填写F1，不用主报F0.5或NaCGEC双评分器F0.5均值冒充F1。
- CLUE使用full-v3最新完整结果：Base为after-ins/v0，级联为after-ins-v2/v1。五组沿用表格既有研究汇总口径：语义组3任务等权、分类2任务等权、CSL、CHID、阅读组C3准确率与CMRC F1等权；不是官方CLUE总分。通用值与CLUE值保留4位小数。
- Base源模型是Base-INS/v0/merged；级联为Char-PGCA-Align-CPT-INS/v2/merged。未混入历史Shared、smoke或有limit的结果。旧表中的Char-PGCA-CPT行作为用户所指“我们的模型”对应行，名称未更改。

核对32格，实际修改30格（两格CSL=0.5原值相同）。每格原值、新值、精确源路径和指标字段记录于 `experiment/results_workbook/runs/v0/{updates.json,updated_cells.csv}`。原文件临时备份位置见updates.json，临时编辑脚本在/tmp，未加入代码仓。

## 验证

- 通用table_metrics逐一与同轮results原始字段核对；manifest均complete、非smoke、无limit、instruct模式。
- CSC按原始预测独立累计句子级TP、预测修改数、金标错误数，逐域计算并等权宏平均，与正式table_metrics一致。CGEC F1按TP/FP/FN独立核对，P/R按评分输出精度核对。
- 保存后重新读取XLSX，确认ZIP成员仅两张目标sheet的XML改变；所有其他成员（含styles、共享字符串等）逐字节不变。目标sheet全部单元格样式属性不变，非目标单元格/公式、列宽、合并及打印设置保留；PPL全部单元格和CSC两行保护值另行复核不变。
- 未进行Excel界面渲染检查；采用局部数值XML替换以避免重存格式或扩展组件。无新增sheet、颜色、批注或来源路径列。
