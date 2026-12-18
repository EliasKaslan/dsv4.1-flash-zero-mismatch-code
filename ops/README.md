# Ascend 算子与构建前提

本仓提供 DQ 改动过的源码和 mHC 差分。运行需要与原环境匹配的 CANN 开发包、mHC 5120 基础工程、算子生成参数、原生扩展和可用权重。请在单独的构建目录中应用补丁，保留原工程。

## vLLM Ascend

历史 vLLM Ascend 工程以子模块引入 CATLASS。本仓将运行源码合并到一个 Git 仓，采用下列命令准备构建依赖。仅阅读代码或检查配置时无需执行。

```bash
# 从仓库根目录运行
set -e
dest=trees/vllm-ascend/csrc/third_party/catlass
cp -n ops/catlass.gitmodules trees/vllm-ascend/.gitmodules
git clone https://gitcode.com/cann/catlass.git "$dest"
git -C "$dest" checkout --detach 41bf90da655bba3c66d0acd7e00abe33960ecfd6
test -d "$dest/include"
```

根据运行镜像中的 torch_npu 和 CANN 版本准备原生扩展。参见 [vLLM Ascend 构建入口](../trees/vllm-ascend/setup.py) 和 [自定义算子构建脚本](../trees/vllm-ascend/csrc/build_aclnn.sh)。使用自有构建环境时，注意原脚本会修改 Git 的全局 safe.directory。已安装兼容算子时可将 vendor 目录挂载到 `trees/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer`。检查实际导入路径的逻辑在 [sources.py](../scripts/sources.py)。

上游 vLLM 的两个可选模块 `vllm/model_executor/models/radio.py` 和 `vllm/multimodal/video_prune/evs.py` 带有额外分发限制，本快照未收录。若其他模型或运行环境导入这些模块，请通过有权使用的对应上游发行版补齐。它们均不在 DQ 的变更清单内。

## mHC 前向

**Host 侧**在原始 `mhc_pre_sinkhorn_premix_tiling_arch35.cpp` 所在目录依次应用 Q 和 DK 补丁。DK 扩展了前向 premix 使用确定性分块的条件。如果起点已包含 Q 的变更，只应用 DK。使用原 Host 工程重编译 `cust_opmaster`。

```bash
set -e
patches="$PWD/ops/mhc"
export TILING_DIR=/build/mhc/experimental/mhc/mhc_pre_sinkhorn_premix/op_host/op_tiling
patch --batch --forward -d "$TILING_DIR" -p1 < "$patches/q-host.patch"
patch --batch --forward -d "$TILING_DIR" -p1 < "$patches/dk-host.patch"
```

**Device 侧**使用 Q 的设备工程副本。`DL_SRC` 下应有 `src/mhc_pre_sinkhorn_premix_apt` 和 `gen`。`gen` 需包含与 [编译脚本](mhc/compile_dl.sh) 中算子 ID 一致的普通及 relocatable 参数 JSON，`Q_KERNEL_DIR` 存放父版对应的两份元数据。

```bash
set -e
export DL_SRC=/build/mhc-dl-src
export Q_KERNEL_DIR=/build/q/kernel
patch --batch --forward -d "$DL_SRC" -p1 < ops/mhc/dl.patch
bash ops/mhc/compile_dl.sh
```

原始目标为 `Ascend950PR_9599`。编译脚本使用 `asc_opc`，校验输出对象和元数据，保留父版部署路径。按已有 OPP 工程布局把 Host 库、Device 对象及 JSON 放入独立 vendor 目录，运行时将 `MHC_OPP` 指向该目录。不得用其他算子 ID 或芯片型号的构建结果替代。

[mHC 参考哈希](mhc/reference.sha256)记录了验收时的库和内核。若拥有同一套构建产物，可在含 `libcust_opmaster_rt2.0.so` 及 `kernel/` 的目录运行 `sha256sum -c /absolute/path/to/ops/mhc/reference.sha256`。本次发布未重新编译或分发这些二进制文件。
