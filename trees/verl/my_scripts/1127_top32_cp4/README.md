# 1127 基线 · DeepSeek V4.1 Flash CountBenchQA 训推一致性

本目录支持单机四卡和八卡。严格验收比较在线 rollout 的原始 FP32 logprob 与 Actor 实际用于 loss 的有梯度前向结果，并在优化器更新和权重同步后重复比较。四卡配置和 A5 对照方法见末节。

## 版本与输入

“1127 基线”固定指同事启动说明末尾第 6.4 节列出的四个提交。日期、分支名和后续移动的分支头都不足以识别源码。[同事的启动说明](https://github.com/menjiantong/verl/blob/dev_dsv41_rebase1030_cp_engram/my_scripts/DeepSeek-V4.1-Flash%E5%90%AF%E5%8A%A8%E8%AF%B4%E6%98%8E.md)

| 仓库 | 基线提交 | 本次工作 |
| --- | --- | --- |
| verl | `41cc535e644e2a495de963534e9d8d37a51dbe64` | 图文输入、Actor 评分、优化器和接收端证据、启动与验收 |
| FSDPTurbo | `936583ced05ab3e00aa5790054546215d9c838af` | CP4 BSND、训练精度、冻结视觉 attention、mHC 及空专家分片 |
| vllm-ascend | `16c3159dd375721a94d293d5ef8c82302daad8f3` | BF16 KV 页、训练式索引器、RoPE、视觉、mHC、MoE 和输出词表 |
| vLLM | `fd46ca5adaee11331a4c2f1b74483fef491f03cf` | 使用基线原提交及其 V2 runner |

四卡实验使用 verl 与 vllm-ascend 的 `codex/1127-four-card-validation`，以及 FSDPTurbo 的 `codex/1127-cp4-align`。初始八卡适配保存在三个仓库的 `codex/1127-cp4-align`。在同一环境中使用这三份源码和固定的 vLLM core。保留与这组源码匹配的 CANN、torch_npu、vLLM/Ascend 已编译扩展和 batch_invariant_ops。脚本在启动前记录 Python 实际解析到的源码路径与提交，输出在 `sources.json`。

| 项目 | 固定口径 |
| --- | --- |
| 权重 | 40 层，32 个 routed experts，BF16 专家权重，无 Engram，Actor 和 rollout 使用同一检查点及 tokenizer |
| 数据 | 既有固定实长 CountBenchQA Lite 训练 parquet 与对应 catalog，保留图像；每步 12 道不同题，每题在线采样 8 条 |
| 长度 | 图像占位符展开后，每条 **1,024 个有效输入 token**，实际生成 **2,048 个有效输出 token**，忽略 EOS 直到长度上限 |
| Rollout | 单机 TP1／DP8／EP8，V2，BI，decode graph，可用图档位 1、2、4、8、16，最高 16 条并发、2,048 个调度 token |
| Actor | TP1／FSDP8／EP8／KV-AllGather CP4，BSND；两组独立数据、每组四个连续 CP rank，micro-batch=1 |
| 更新 | GRPO，学习率 1e-6，单 epoch、每步一次 Actor 更新；关闭 KL/ref；每请求采样 seed 从 42、步号和轨迹位置派生 |
| 验收 | 默认连续 4 步，至少 2 步；每步 96 条、196,608 个生成 token；4 步合计 786,432 个 |

## 本地先看配置

在有 Bash、Python 和 hydra-core 的环境执行下列命令。该模式会展开原始 GRPO 脚本传给 Hydra 的参数，保存 `config.yaml`；可使用示例中的占位资产路径。输出目录须为新目录。

```bash
cd /src/verl
RUN_DIR=/tmp/1127-config \
MODEL_PATH=/models/top32-bf16 FIXED_DATA_DIR=/datasets/countbenchqa-fixed \
bash my_scripts/1127_top32_cp4/run.sh --config
```

## 获得机时后运行

计算卡任务或容器被他人终止后，重启前须由用户明确确认该机器当前的机时。程序或配置报错可在已授权机时内排障并重试。此规则也适用于脚本、队列和监控。

在专用训练容器中加载 CANN 和 Ascend 算子环境。以下示例中的四个源码目录、模型目录与输出根目录按实际挂载替换。数据目录使用此前的固定负载资产，内含 `countbenchqa_lite_train.parquet` 和 `catalog.json`。

```bash
cd /src/verl
export PYTHONPATH="/src/verl:/src/FSDPTurbo:/src/vllm-ascend:/src/vllm${PYTHONPATH:+:$PYTHONPATH}"
export MODEL_PATH=/models/top32-bf16
export FIXED_DATA_DIR=/data/fixed_length_1k2k
export RUN_DIR=/runs/1127-cp4-$(date +%Y%m%d-%H%M%S)
STEPS=4 bash my_scripts/1127_top32_cp4/run.sh --run
```

`--run` 在同一容器内新建本地 Ray 实例，使用当前容器可见的八张卡。脚本先校验资产指纹、模型配置及专家分片 dtype，随后通过原始 GRPO 入口执行。保留同事的分片后加载流程，开启 Actor 主存卸载、激活重算，并在训练期保留 rollout 引擎。由此产生的显存峰值和性能需要在这组提交上重新测量。

## 怎样判读结果

| 证据 | 验证内容 |
| --- | --- |
| `config.yaml`、`sources.json`、`actors/`、`workers/` | Hydra 配置、实际源码提交、训练和推理的八个运行进程、并行组大小和 NPU 确定性 3 级 |
| `before_actor/`、`cp_scores/` | 每题的展开输入 ID 匹配固定 catalog；保存回复 ID 和 rollout FP32 分数指纹。各 CP rank 在本地计算 768 行 logits 的所选分数 |
| `raw/` | 从带梯度的真实 Actor loss 入口保存原始 Actor／rollout FP32、mask 及完整 token IDs。CP 源 rank 0、4 各提供每步 48 条，验收按轨迹指纹多重集逐条对账 |
| `updates/`、`sync/` | 八个训练 rank 的优化器记录；记录每步的抽样参数变化量。若自然奖励导致组内所有优势为零，则须同时证明所有 rank 梯度为零。整场必须覆盖一次已观测到的参数变化及随后一轮完整生成评分。每个推理 worker 每次同步接收第 0、20、39 层共 18 个敏感 FP32 参数，逐项核对发送与接收字节哈希 |
| `metrics.jsonl`、`logs/`、`launch.log`、`verification.json` | 已完成的框架步、reward 和阶段耗时、完整启动日志，以及通过独立逐位复核后的结果 |

在已有运行目录可单独复核：`python3 verl/utils/debug/dsv41_fixed_run.py verify "$RUN_DIR" 4`。退出码为零、所有步骤明细齐全且 `bit_mismatches=0` 才通过。复核覆盖有符号零、NaN、每条回复的完整 mask、重复或遗漏轨迹，以及每次更新的接收记录。优化器与权重同步检查均为抽样；分数比较覆盖全部生成 token。

首个失败位置可从对应阶段定位。图文前缀不符时先核对 parquet、原图、tokenizer 和展开后的 ID；分数位差从首个错误 token 回查其 CP 条带、压缩行号、KV 页及专家 ID；只有第二步之后出现差异时，优先核对上一轮优化器、FP32 权重导出和所有推理 rank 的接收记录。四步验收只涵盖上述 Top32 固定负载。

## 四卡与双模型对照

四卡运行设置 `NDEVICES_PER_NODE=4`，按容器实际枚举填写 `ASCEND_RT_VISIBLE_DEVICES`。训练为 TP1 FSDP4 EP4 CP4，推理为 TP1 DP4 EP4。设置 `DSV41_VARIANT=full-expert-reduced` 验证减层 384 专家模型，或用 `top32` 验证全深度 32 专家模型。启动前逐层检查 BF16 专家权重，并从实际深度选择首、中、末层记录更新与接收。四卡 CP 源 rank 0 记录每步全部回复。默认每步 12 题 × 8 条，共 96 条，每条实长 1,024 → 2,048。设置 `TRAIN_BSZ=2` 可跑每步 2 题 × 8 条的较小对照，两个批次的秒/步单独比较。

分别用新目录运行 `DSV41_ARM=verify`、`native`、`timing`。verify 保存逐 token 证据，至少完成一次更新及同步后的下一步。native 使用 1127 四个原始提交，另设 `NATIVE_VERL_ROOT` 并在 PYTHONPATH 指向各原始仓，观测实际确定性等级。timing 使用一致性实现。后两组采用相同计时口径，首步和后续步分列。两组须保持相同缓存回收、休眠、显存比例及负载设置。

A5 的 DeepSeek V4.1 使用 Model Runner V2。原脚本指定的 MC2 `fullmesh_v2` 在 Ascend950DT 硬件配置检查中报错，原生 MoE combine 也拒绝字面值 `fullmesh`。四卡对照两端统一将 `mc2_comm_alg` 设为空字符串，由硬件选择算法。

`DSV41_ARM=native` 严格锁定原始四个提交。A5 上该组合会在 V4.1 的多组件 KV 清页处失败。`native-a5` 使用单独锁定的兼容性提交，修复 KV tuple 展开、原生 BI 的整数求和 out 缓冲接口，以及 verl 原生 AgentLoop 输出校验接受图像列表。它保持原生路由和评分，各推理 rank 会记录实际确定性等级。`verify` 保存逐 token 证据，`timing` 保留相同算术并关闭证据落盘。性能比较使用同一模型、题数、采样数、长度和设备拓扑。

四卡 4 层全专家组为每个推理进程显式配置 2 GiB KV 缓存。两个版本的容量相同，每条仍为 3,072 个有效位置。适配组在训练结束、重建 vLLM 权重之前，等待全部训练 rank 同步并释放分配器缓存；推理权重恢复完毕后，各 rank 开始暂存待传参数。

四版配对计时分别运行连续四个 GRPO 步，第 1 步单列，第 2–4 步算术平均。固定回复取 `DSV41_RESPONSE_POLICY=fixed`。自然结束计时设置 `DSV41_RESPONSE_POLICY=natural TRAIN_BSZ=12 STEPS=4`，每题采样八条，输入固定为 1,024 token，EOS 生效，输出上限为 2,048。验收会把实际生成 token 数与框架总 token 数、回复均长和无中断轨迹交叉核对。汇总吞吐按三步实际 token 总数除以对应阶段总耗时计算。
