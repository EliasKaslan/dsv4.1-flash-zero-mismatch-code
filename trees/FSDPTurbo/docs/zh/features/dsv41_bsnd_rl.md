# DeepSeek V4.1 Flash 的 BSND 训推一致性

此路径用于真实检查点的图文 GRPO。训练采用 TP1、FSDP8、EP8、KV-AllGather CP4，每个 micro-batch 一条序列。启用时由 verl 构造模型并传入 `align_rollout_numerics=True`，配置 `data.sfa_layout=BSND` 和原生稀疏 attention。

CP 组先在完整图文前缀上对齐输入，再分配文本查询。索引器按样本的有效长度选择历史行，向后续层传递拼接 KV 的全局行号。调用 BSND 分块算子时转成压缩区内的相对行号，辅助索引器梯度也使用同一坐标约定。输出端由各 CP rank 计算本地条带的下一 token 分数，再汇总所选分数。真实前向的梯度沿 gather 返回所属 rank。

模型在分片后物化并载入检查点。对齐模式保留构造时为 FP32 的参数，检查点拥有的缓冲区沿原加载路径恢复。mHC pre 在 AscendC 后端以固定行数调用原生可求导算子。冻结视觉塔的 attention 采用与推理匹配的 BI 算子，打包图像按照每张图的序列终点隔离。启用方式见[环境变量说明](./environment_variable.md)。

CPU 回归覆盖了有效长度、压缩行号与分块算子的接口。NPU 上的逐位判定使用真实 GRPO 的 Actor loss 输入，逐 token 比较原始 FP32 位模式，并检查优化器更新及下一轮 rollout。
