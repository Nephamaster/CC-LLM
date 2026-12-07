# P0-05：首批四任务协议接入

2026-11-30，基于master/ca0493ee。已完成CMRC官方EM/F1实现、TNEWS/CMNLI/CSL来源协议接入、固定样例回归；使用显式core-v2独立四任务配置，旧九项保留为legacy复现。

**后续进度：** 其余五项已接入独立full-v2；三模型学校小样本命令见[完整九任务记录](../p0_05_clue_full/README.md)。以下保留首批实施时的证据与范围。

- [实现、验证和范围](../../Checkpoint/2026-11-30-p0-05-clue-core.md)
- [使用方法及后续手动小样本命令](../../scripts/evaluation/lmeh/README.md)
- [协议来源](../../scripts/evaluation/lmeh/tasks/clue_core/PROVENANCE.md)
- [8项固定回归日志](verification/checks.log)、[4项共享回归日志](verification/shared-regression.log)
- [24条Prompt及256组CMRC官方函数对照](verification/source-equivalence.json)、[本地依赖版本](verification/environment.json)、[本地NLTK资源来源](verification/nltk-source.json)

回归使用临时CPU BF16小模型和固定数据夹具，不等于完整原CLUE数据或真实1.7B/GPU验收。本轮未执行学校/BAAI服务器模型，用户当前无需启动服务器；其余五项及三模型真实重评待后续阶段。

固定期望值见仓库内[参考夹具](../../scripts/evaluation/lmeh/fixtures/clue_core_reference.json)，[重建脚本](build_reference.py)只读取P0-04冻结来源生成独立期望，不参与正式评分。
