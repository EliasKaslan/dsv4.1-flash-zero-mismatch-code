# DeepSeek V4.1 Flash 训推一致性源码 · v13

**1209 对齐版 DQ** 在 Ascend A5 上对齐了 Rollout 采样时记录的 logprob 和 Actor 带梯度前向计算的 logprob。这里提供四个框架的运行源码、mHC 算子补丁、四卡 RL 启动脚本及逐 token 验证代码。

[查看 1203 到 v13 的全部 139 个文件差异](https://github.com/EliasKaslan/dsv4.1-flash-zero-mismatch-code/compare/2570f8ebcd89bc01dbc4f8ca708d4ee0db7bcdb6...e706ffe3eb6084da46c4293ca7be9cbbd6600698) · [查看运行配方](scripts/env.sh) · [查看历史实验记录](https://github.com/EliasKaslan/dsv4.1-flash-zero-mismatch)

## 从哪里读起

| 关注点 | 源码入口 | 对比 1203 的变更文件数 |
|---|---|---:|
| 训练与采样衔接 | [verl](trees/verl) 的 [Actor 评分](trees/verl/verl/utils/dsv41_logprob.py)、[轨迹与版本检查](trees/verl/verl/utils/debug/dsv41_async_guard.py)、[权重同步检查](trees/verl/verl/workers/rollout/vllm_rollout/dsv41_weight_precision_audit.py) | 65 |
| 训练 | [FSDPTurbo](trees/FSDPTurbo) 的 [DeepSeek V4.1 层实现](trees/FSDPTurbo/fsdp_turbo/models/deepseek/deepseek_v41/layers.py)、[CP 切分](trees/FSDPTurbo/fsdp_turbo/models/deepseek/deepseek_v41/context_parallel.py)、[分块 logprob](trees/FSDPTurbo/fsdp_turbo/memory/chunk_loss/chunked_logprob.py) | 24 |
| 推理 | [vLLM Ascend](trees/vllm-ascend) 的 [模型](trees/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py)、[索引计算](trees/vllm-ascend/vllm_ascend/ops/dsv41_training_indexer.py)、[小批量 MoE](trees/vllm-ascend/vllm_ascend/ops/triton/dsv41_small_moe.py) | 49 |
| 专家计算 | [vLLM](trees/vllm) 的 [RoutedExperts](trees/vllm/vllm/model_executor/layers/fused_moe/routed_experts.py) | 1 |

四个框架以目录形式存放。公开仓重新建立了提交历史，`2570f8e` 为 1203 源码快照，`e706ffe` 为 DQ 的框架改动。发布工具和运行说明在后续提交中。原始四仓的版本号见 [code-pins.json](code-pins.json)，各文件的原始与公开 Git 对象哈希见 [changes.json](changes.json)。130 个发生变化的 Python 文件全部与归档逐字节相同，差异清单中仅旧版启动说明做了匿名化处理。

## 先在 CPU 上检查源码

完整克隆后，使用 Python 3.12 和 Git 即可核对文件、编译变更的 Python 源码，并从历史汇总复算耗时。

```bash
git clone https://github.com/EliasKaslan/dsv4.1-flash-zero-mismatch-code.git
cd dsv4.1-flash-zero-mismatch-code
python3 scripts/check_release.py
git diff --stat 2570f8e e706ffe -- trees
```

如需检查多层 shell 和 Hydra 覆盖后的实际配置，在已安装 `hydra-core` 1.3 和 `omegaconf` 2.3 的环境中运行以下命令。`config` 模式不启动 Ray 或训练。请使用无空格的绝对路径，输出目录由脚本新建。

```bash
RUN_DIR="$(mktemp -d)/config" bash scripts/run.sh single config
```

## 四卡 RL 配方

| 项目 | DQ 验收配置 |
|---|---|
| 模型 | DeepSeek V4.1 Flash BF16，40 层，32 个路由专家，关闭 Engram |
| 数据 | CountBenchQA Lite，12 题 × 8 回答，图文展开后每条固定 1,024 输入和 2,048 输出，忽略 EOS |
| 训练 | 单机 4 卡，TP1、FSDP4、EP4、CP4，GRPO，保留 Ref |
| 推理 | TP1、DP4、EP4，同步共卡，使用 Rollout 的原始 logprob |
| 验收 | 4 步 RL，第 1 步纳入一致性检查，耗时取第 2–4 步平均 |

### 准备环境和输入

原环境为 Linux AArch64、Ascend 950、Python 3.12、CANN 9.2.1。请在兼容的 Ascend RL 环境中准备 torch、torch_npu、Ray、TransferQueue、Triton Ascend、fla_npu、batch_invariant 和框架所需的原生扩展。构建说明见 [算子和依赖](ops/README.md)。运行入口会检查导入目录及 `vllm_ascend/_cann_ops_custom/vendors/custom_transformer`。请在运行环境中提供可写的 `/work` 缓存和 Ray 临时空间。

模型目录需包含权重分片、`config.json` 和 tokenizer。固定负载目录需包含 `countbenchqa_lite_train.parquet` 和 `catalog.json`。已有相同固定负载时，跳过数据准备命令。若从原始数据生成，提供 450 行、448 × 448 图像的 CountBenchQA Lite 训练集，确保模型及 tokenizer 来源可信。生成器会加载 tokenizer 的自定义代码。

```bash
export MODEL_PATH=/data/models/dsv41-flash-top32-bf16
export FIXED_DATA_DIR=/data/countbench-fixed-1024
export COUNTBENCH_SOURCE=/data/countbenchqa_lite_train.parquet
PYTHONPATH="$PWD/trees/verl:$PWD/trees/FSDPTurbo:$PWD/trees/vllm-ascend:$PWD/trees/vllm:${PYTHONPATH:-}" \
  python3 scripts/build_long_prompts.py
sha256sum "$FIXED_DATA_DIR/catalog.json"
```

生成器要求 `FIXED_DATA_DIR` 尚不存在。历史验收的目录清单 SHA-256 是 `d1bc4f123c541ad16101e7858d2f0aa27efc82ea9492687ed76d3f41d8d62ff6`。数据顺序、图像字节、tokenizer 或 Parquet 序列化差异都可能改变哈希。[预检](scripts/audit.py)会拒绝清单不匹配的输入，避免误将不同负载的结果作为同组复现。

### 预检、运行和核对

在已分配的 A5 设备 0–3 上运行。按本机实际情况设置网卡、CANN 环境和 mHC 路径。使用已有数据时同样需要设置 `MODEL_PATH` 和 `FIXED_DATA_DIR`。

```bash
export NIC=eth0 DSV41_ALLOCATED=yes
export CANN_ENV=/usr/local/Ascend/ascend-toolkit/set_env.sh
export MHC_OPP=/work/src/cann_mhc_5120/vendors/codex_mhc_transformer
export RUN_DIR="$(mktemp -d)/dq"
bash scripts/run.sh single check && bash scripts/run.sh single run
cat "$RUN_DIR/verification.json"
```

[启动脚本](scripts/run.sh)先合成配置、检查导入来源和权重，再启动训练。外层脚本选择 Top32，内层保留了历史文件名中的 `top64`。请从本仓根目录的 `scripts/run.sh` 进入。运行后可查看 `config.yaml`、`sources.json`、`launch.log` 和 `verification.json`。

[逐 token 检查](scripts/audit.py)要求实际采样值和优化器更新前的 Actor 带梯度前向值均为有限 FP32，按 int32 位模式比较每个有效输出位置。还会检查轨迹指纹、版本、优化器更新和敏感权重同步。

## 历史验收范围

DQ 四步共 384 条轨迹，786,432 个有效输出 token，**位差为 0**。第 2–4 步平均整步墙钟耗时 **297.536 秒**。可查阅 [逐步验收汇总](reports/verification.json)、[严格检查汇总](reports/strict.json) 和 [计时记录](reports/wall.jsonl)。

这些数字来自 1209 单机 Top32 验收。公开打包时只执行了离线检查。`check_release.py` 验证代码与汇总记录，重新验证原始张量需执行四卡训练。这组数据不代表多机全专家模型或其他版本的长跑表现。

## 发布范围与许可

本仓包含运行所需的主要源码及全部 139 个框架变更文件，保留各组件的版权声明和许可证。[verl](trees/verl/LICENSE) · [FSDPTurbo](trees/FSDPTurbo/LICENSE) · [vLLM Ascend](trees/vllm-ascend/LICENSE) · [vLLM](trees/vllm/LICENSE) · [verl Notice](trees/verl/Notice.txt)。

交付范围不含私有 Git 历史、内部挂载信息、模型权重、训练样本、原始张量、编译产物及容器镜像。省略了与该模型无关的部分文档、示例、CI、测试和可选模型文件。其他框架文档中的相对链接可能指向上游仓。完整依赖和补丁前提见 [ops](ops/README.md)。
