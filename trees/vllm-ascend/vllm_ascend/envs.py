#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# This file is mainly Adapted from vllm-project/vllm/vllm/envs.py
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import os
from collections.abc import Callable
from typing import Any

# The begin-* and end* here are used by the documentation generator
# to extract the used env vars.

# begin-env-vars-definition


env_variables: dict[str, Callable[[], Any]] = {
    # Use the native Ascend linear primitive in the DSV4.1 vision tower/aligner.
    # Boolean 0/1, default 0; non-sensitive; set before model construction.
    "VLLM_ASCEND_DSV41_TRAINING_VISION": lambda: bool(int(os.getenv("VLLM_ASCEND_DSV41_TRAINING_VISION", "0"))),
    # Match the training Engram gate on unrotated BF16 weights. Boolean 0/1, default 0, non-sensitive.
    "VLLM_ASCEND_DSV41_TRAINING_ENGRAM": lambda: bool(int(os.getenv("VLLM_ASCEND_DSV41_TRAINING_ENGRAM", "0"))),
    # Opt-in native-training index math: BF16 K cache/scaled weights and FP32
    # scores/candidate selection. 0 (default) keeps QLI; 1 requires BF16_CACHE=1.
    # Non-sensitive; changes the cache ABI, so set before worker construction.
    "VLLM_ASCEND_DSV41_TRAINING_INDEXER": lambda: bool(int(os.getenv("VLLM_ASCEND_DSV41_TRAINING_INDEXER", "0"))),
    # Decode-only A5 experiment: read paged BF16 index keys directly into FP32.
    # Boolean 0/1, default 0, non-sensitive; effective only with the training indexer.
    "VLLM_ASCEND_DSV41_FUSED_INDEX_KEY_READ": lambda: bool(
        int(os.getenv("VLLM_ASCEND_DSV41_FUSED_INDEX_KEY_READ", "0"))
    ),
    # Limit the training indexer's candidate scratch to the configured context.
    # Boolean 0/1, default 0, non-sensitive.
    "VLLM_ASCEND_DSV41_COMPACT_INDEX_CANDIDATES": lambda: bool(
        int(os.getenv("VLLM_ASCEND_DSV41_COMPACT_INDEX_CANDIDATES", "0"))
    ),
    # Reuse unchanged DSV4.1 token IDs across MoE layers within one DP forward.
    # Boolean 0/1, default 0, non-sensitive; PCP and EP sequence parallel keep their existing path.
    "VLLM_ASCEND_DSV41_REUSE_DP_ROUTER_IDS": lambda: bool(
        int(os.getenv("VLLM_ASCEND_DSV41_REUSE_DP_ROUTER_IDS", "0"))
    ),
    # Pack DSV4.1 BF16 hidden states and FP32 routing logits into one lossless DP AllGather.
    # Boolean 0/1, default 0, non-sensitive; limited to the unquantized TP1/PCP1 layout.
    "VLLM_ASCEND_DSV41_PACK_DP_MOE_INPUTS": lambda: bool(
        int(os.getenv("VLLM_ASCEND_DSV41_PACK_DP_MOE_INPUTS", "0"))
    ),
    # Pageable backups leave locked host memory available to colocated FSDP workers.
    "VLLM_ASCEND_SLEEP_PIN_MEMORY": lambda: bool(int(os.getenv("VLLM_ASCEND_SLEEP_PIN_MEMORY", os.getenv("MY_ENV_VLLM_SLEEP_PIN_MEMORY", "1")))),
    "VLLM_ASCEND_DSV41_FUSED_TRAINING_ROPE": lambda: bool(int(os.getenv("VLLM_ASCEND_DSV41_FUSED_TRAINING_ROPE", "0"))),
    "VLLM_ASCEND_DSV41_TRAINING_ROPE": lambda: bool(int(os.getenv("VLLM_ASCEND_DSV41_TRAINING_ROPE", "0"))),
    # Scale routed BF16 output and add shared output in FP32, then cast once.
    "VLLM_ASCEND_DSV41_TRAINING_MOE_COMBINE": lambda: bool(
        int(os.getenv("VLLM_ASCEND_DSV41_TRAINING_MOE_COMBINE", "0"))
    ),
    # Match native BF16 RMSNorm output followed by the FP32 router projection.
    "VLLM_ASCEND_DSV41_ROUNDED_ROUTER_INPUT": lambda: bool(
        int(os.getenv("VLLM_ASCEND_DSV41_ROUNDED_ROUTER_INPUT", "0"))
    ),
    # Share the delayed-premix CANN training MHC forward and fixed launch geometry.
    "VLLM_ASCEND_DSV41_TRAINING_MHC": lambda: bool(int(os.getenv("VLLM_ASCEND_DSV41_TRAINING_MHC", "0"))),
    # Use actual rows in the supported 950 Level-3 BF16 mHC pre kernel. Boolean 0/1, default 0, non-sensitive.
    "VLLM_ASCEND_DSV41_MHC_NATIVE_PRE_ROWS": lambda: bool(int(os.getenv("VLLM_ASCEND_DSV41_MHC_NATIVE_PRE_ROWS", "0"))),
    # Use actual rows in the corresponding mHC post kernel. Boolean 0/1, default 0, non-sensitive.
    "VLLM_ASCEND_DSV41_MHC_NATIVE_POST_ROWS": lambda: bool(
        int(os.getenv("VLLM_ASCEND_DSV41_MHC_NATIVE_POST_ROWS", "0"))
    ),
    # Retain BF16 attention KV caches and use the standard indexer layout.
    "VLLM_ASCEND_DSV41_BF16_CACHE": lambda: bool(int(os.getenv("VLLM_ASCEND_DSV41_BF16_CACHE", "0"))),
    # max compile thread number for package building. Usually, it is set to
    # the number of CPU cores. If not set, the default value is None, which
    # means all number of CPU cores will be used.
    "MAX_JOBS": lambda: os.getenv("MAX_JOBS", None),
    # The build type of the package. It can be one of the following values:
    # Release, Debug, RelWithDebugInfo. If not set, the default value is Release.
    "CMAKE_BUILD_TYPE": lambda: os.getenv("CMAKE_BUILD_TYPE"),
    # Whether to compile custom kernels. If not set, the default value is True.
    # If set to False, the custom kernels will not be compiled.
    # This configuration option should only be set to False when running UT
    # scenarios in an environment without an NPU. Do not set it to False in
    # other scenarios.
    "COMPILE_CUSTOM_KERNELS": lambda: bool(int(os.getenv("COMPILE_CUSTOM_KERNELS", "1"))),
    # The CXX compiler used for compiling the package. If not set, the default
    # value is None, which means the system default CXX compiler will be used.
    "CXX_COMPILER": lambda: os.getenv("CXX_COMPILER", None),
    # The C compiler used for compiling the package. If not set, the default
    # value is None, which means the system default C compiler will be used.
    "C_COMPILER": lambda: os.getenv("C_COMPILER", None),
    # The version of the Ascend chip. It's used for package building.
    # If not set, we will query chip info through `npu-smi`.
    # Please make sure that the version is correct.
    "SOC_VERSION": lambda: os.getenv("SOC_VERSION", None),
    # If set, vllm-ascend will print verbose logs during compilation
    "VERBOSE": lambda: bool(int(os.getenv("VERBOSE", "0"))),
    # The home path for CANN toolkit. If not set, the default value is
    # /usr/local/Ascend/ascend-toolkit/latest
    "ASCEND_HOME_PATH": lambda: os.getenv("ASCEND_HOME_PATH", None),
    # The path for HCCL library, it's used by pyhccl communicator backend. If
    # not set, the default value is libhccl.so.
    "HCCL_SO_PATH": lambda: os.getenv("HCCL_SO_PATH", None),
    # The version of vllm is installed. This value is used for developers who
    # installed vllm from source locally. In this case, the version of vllm is
    # usually changed. For example, if the version of vllm is "0.9.0", but when
    # it's installed from source, the version of vllm is usually set to "0.9.1".
    # In this case, developers need to set this value to "0.9.0" to make sure
    # that the correct package is installed.
    "VLLM_VERSION": lambda: os.getenv("VLLM_VERSION", None),
    # Whether to anbale dynamic EPLB
    "DYNAMIC_EPLB": lambda: os.getenv("DYNAMIC_EPLB", "false").lower(),
    # Control the aclrtMemcpyBatchAsync compile path for KV cache offloading.
    # "1": force enable, "0": force disable, None: auto-detect from CANN headers.
    "VLLM_ASCEND_ENABLE_BATCH_MEMCPY": lambda: os.getenv("VLLM_ASCEND_ENABLE_BATCH_MEMCPY", None),
}

# end-env-vars-definition


def __getattr__(name: str):
    # lazy evaluation of environment variables
    if name in env_variables:
        return env_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(env_variables.keys())
