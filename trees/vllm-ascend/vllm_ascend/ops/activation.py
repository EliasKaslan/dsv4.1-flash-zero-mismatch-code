#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
#

import os

import torch
import torch_npu
from vllm.model_executor.layers.activation import (
    QuickGELU,
    SiluAndMul,
    SiluAndMulWithClamp,
    SwigluOAIAndMul,
    SwigluStepAndMul,
)

from vllm_ascend.device.device_op import DeviceOperator


class AscendQuickGELU(QuickGELU):
    def forward_oot(self, x: torch.tensor) -> torch.Tensor:
        out = torch_npu.npu_fast_gelu(x)
        return out


class AscendSiluAndMul(SiluAndMul):
    def forward_oot(self, x: torch.Tensor) -> torch.Tensor:
        out = torch_npu.npu_swiglu(x)
        return out


class AscendSiluAndMulWithClamp(SiluAndMulWithClamp):
    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        from vllm_ascend import envs as ascend_envs

        if ascend_envs.VLLM_ASCEND_DSV41_TRAINING_MOE_COMBINE and self.alpha == 1.0 and self.beta == 0.0 and x.numel():
            import torch_npu

            gate, up = x.float().chunk(2, dim=-1)
            packed = torch.cat(
                (gate.clamp(max=self.swiglu_limit), up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)), dim=-1
            )
            return torch_npu.npu_swiglu(packed, dim=-1).to(x.dtype)
        return super().forward_native(x)

    def forward_oot(self, x: torch.Tensor) -> torch.Tensor:
        from vllm_ascend import envs as ascend_envs

        training_math = ascend_envs.VLLM_ASCEND_DSV41_TRAINING_MOE_COMBINE and self.alpha == 1.0 and self.beta == 0.0
        if (
            training_math and os.getenv("VLLM_ASCEND_DSV41_SMALL_MOE") == "1"
            and x.device.type == "npu" and x.dtype == torch.bfloat16 and x.ndim == 2
            and x.shape[1] == 4608 and 0 < x.shape[0] <= 32 and x.is_contiguous()
            and not x.requires_grad and self.swiglu_limit == 10.0
        ):
            from vllm_ascend.ops.triton import dsv41_small_moe as fast

            fast.mark("shared", x.shape[0])
            packed = fast.clip(x, self.swiglu_limit, torch.float32)
            return torch_npu.npu_swiglu(packed, dim=-1).to(x.dtype)
        # Dense/shared training experts evaluate SwiGLU in FP32 before BF16.
        out = DeviceOperator.clipped_swiglu(
            x.float() if training_math else x,
            swiglu_limit=self.swiglu_limit,
            swiglu_alpha=self.alpha,
            swiglu_beta=self.beta,
        )
        return out.to(x.dtype) if training_math else out


class AscendSwigluOAIAndMul:
    def swiglu_oai_forward(x: torch.Tensor, alpha: float = 1.702, limit: float = 7.0) -> torch.Tensor:
        class MinimalSwigluOAIAndMul:
            def __init__(self):
                self.alpha = alpha
                self.limit = limit

        layer = MinimalSwigluOAIAndMul()
        return SwigluOAIAndMul.forward_native(layer, x)


class AscendSwigluStepAndMul:
    def swiglustep_forward(x: torch.Tensor, limit: float = 7.0) -> torch.Tensor:
        if limit is None:
            raise ValueError("SwigluStepAndMul requires limit to be set.")

        # Triton fused path: 1D-grid row-loop kernel that fuses
        # silu + clamp + mul into a single launch (see
        # vllm_ascend/ops/triton/activation/swiglustep.py). Numerically
        # equivalent to forward_native below.
        from vllm.triton_utils import HAS_TRITON

        if HAS_TRITON:
            from vllm_ascend.ops.triton.activation.swiglustep import (
                swiglustep_forward_triton,
            )

            return swiglustep_forward_triton(x, limit)

        # Fallback when triton is unavailable: vllm's native silu+clamp+mul.
        class MinimalSwigluStepAndMul:
            def __init__(self):
                self.limit = limit

        layer = MinimalSwigluStepAndMul()
        return SwigluStepAndMul.forward_native(layer, x)
