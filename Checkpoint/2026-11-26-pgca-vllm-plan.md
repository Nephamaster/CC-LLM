# PGCA 接入 vLLM 的实施范围

当前分支 master。本次为源码审查与方案说明。核对 src/modeling_qwen3_pgca.py、src/embedding/context_encoder.py、src/embedding/feature_memory.py、src/pgca/attention.py 和 scripts/evaluation/lmeh/backend.py。工作区已有训练默认值和检查记录修改，继续保留。

当前显式选择 vLLM 会传 model_impl=transformers，PGCA 自动模式仍走 HF。用户已实测辅助头权重加载报错。HF 模型的因果音形编码器依赖 DynamicCache 和二维 padding mask，Shared 有四层额外时序注意力，Hierarchical 有三组四层。逐 Token 的 PGCA 只读当前位置音形槽，需保留其运算和主分支并行相加关系。

建议通过外部模型注册增加本仓库的原生 vLLM PGCA 推理实现，复用 vLLM Qwen3 主干。模型权重转换映射覆盖主干、音形 embedding/projector、上下文编码器、各 PGCA 层及持久化特征索引 buffer；推理允许忽略辅助预测头及辅助训练计数。主干 QKV 合并加载、RoPE、归一化、tie embeddings 和 Tensor Parallel 切分以实际 checkpoint 配置为准。

音形编码器的时序注意力接入引擎 KV cache，使用请求边界和位置元数据完成 prefill/decode；需要验证其不同于主干的 head_dim/KV-head 规格在实际 vLLM 版本的缓存分组中受支持。Shared 四层各持有唯一缓存层标识，Hierarchical 十二层保留三个阶段路由。PGCA 槽内交叉注意力无需独立历史 KV cache。检查 prefix cache、chunked prefill、连续批处理、结束/取消/抢占重算的状态完整性。

实施顺序建议为单卡 Shared 合并权重数值验收，随后批请求与缓存生命周期、双卡 TP、Hierarchical 及统一 benchmark 入口。编译和 CUDA Graph 在 eager 结果正确后验证。原生 vLLM LoRA 与量化需要独立适配和验证，可先用现有训练后合并的完整权重进行实验。

验收以用户实际训练后非零 PGCA 模型为准，对照 HF 的完整前向、缓存前向、logits/NLL、停止与重复行为。覆盖中英文、缺失音形/多音字、不同长度、混合批次、请求独立性和 TP 1/2 一致性，再比较六项 benchmark 和同批量/长度/硬件下的吞吐、延迟与峰值显存。容差根据 dtype 和基准数值分布确定，不预设逐位一致或速度倍率。已有 Dev 重复样本保留作对照。

尚缺服务器实际 vLLM/Transformers/Torch/FlashInfer 版本及可执行 GPU、完整模型权重。本地未执行 vLLM 模型加载、GPU 数值或性能测试。以部署环境的实际 API 开发，无须提交依赖版本锁或更改模型权重。

参考 https://docs.vllm.ai/en/latest/contributing/model/basic/ 与 https://docs.vllm.ai/en/latest/models/supported_models/ 。这些为当前官方文档，实际部署版本仍需独立核对。
