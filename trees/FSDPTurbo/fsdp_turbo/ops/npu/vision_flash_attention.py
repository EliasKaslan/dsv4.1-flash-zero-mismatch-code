# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""Adapter for CANN FlashAttentionScore used by the DeepSeek vision tower."""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from math import sqrt

import torch

from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.utils.env import vision_batch_invariant


_FULL_SEQUENCE_TOKENS = 2**31 - 1
_BI_BLOCK_SIZE = 128


@lru_cache(maxsize=1)
def _get_fusion_attention():
    try:
        torch_npu = import_module("torch_npu")
        return torch_npu.npu_fusion_attention
    except (ImportError, AttributeError) as error:
        raise RuntimeError(
            "use_fused_vision_flash_attn=True requires "
            "torch_npu.npu_fusion_attention backed by "
            "FlashAttentionScore/FlashAttentionScoreGrad"
        ) from error


@lru_cache(maxsize=1)
def _get_batch_invariant_attention():
    import_module("batch_invariant_ops")
    return torch.ops.batch_invariant_ops.npu_fused_infer_attention_score_batch_invariant


def _validate_shape_and_dtype(tensor: torch.Tensor, name: str) -> None:
    if tensor.device.type != "npu":
        raise ValueError("Fused vision FlashAttentionScore requires NPU tensors")
    if tensor.dtype != torch.bfloat16:
        raise ValueError(f"Fused vision FlashAttentionScore requires BF16 {name}, got {tensor.dtype}")
    if tensor.shape[-1] <= 0 or tensor.shape[-1] > 512:
        raise ValueError(f"FlashAttentionScore requires head_dim in [1, 512], got {tensor.shape[-1]}")


@register_op("fused_vision_flash_attention", "npu")
def fused_vision_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    sequence_ends: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Compute BSND or packed TND attention through CANN's autograd operator."""
    for tensor, name in ((query, "query"), (key, "key"), (value, "value")):
        _validate_shape_and_dtype(tensor, name)
    query = query.contiguous()
    key = key.contiguous()
    value = value.contiguous()
    if vision_batch_invariant():
        if any(tensor.requires_grad for tensor in (query, key, value)):
            raise RuntimeError("BI vision inference attention requires a frozen vision tower; no backward is provided")
        # The packed path supplies cumulative image ends. Keep images isolated
        # in the same TND layout used by the serving vision encoder.
        packed = sequence_ends is not None
        ends = list(sequence_ends) if packed else [query.shape[1]]
        q, k, v = (query, key, value) if packed else (query[0], key[0], value[0])
        output, _ = _get_batch_invariant_attention()(
            query=q, key=k, value=v,
            atten_mask=None, block_table=None, input_layout="TND", block_size=_BI_BLOCK_SIZE,
            actual_seq_lengths=ends, actual_seq_lengths_kv=ends,
            num_key_value_heads=k.shape[-2], num_heads=q.shape[-2],
            scale=1.0 / sqrt(query.shape[-1]), sparse_mode=0,
            pre_tokens=_FULL_SEQUENCE_TOKENS, next_tokens=_FULL_SEQUENCE_TOKENS,
        )
        return output if packed else output.unsqueeze(0)
    outputs = _get_fusion_attention()(
        query,
        key,
        value,
        query.shape[-2],
        input_layout="BSND" if sequence_ends is None else "TND",
        pse=None,
        padding_mask=None,
        atten_mask=None,
        scale=1.0 / sqrt(query.shape[-1]),
        keep_prob=1.0,
        pre_tockens=_FULL_SEQUENCE_TOKENS,
        next_tockens=_FULL_SEQUENCE_TOKENS,
        inner_precise=0,
        prefix=None,
        actual_seq_qlen=sequence_ends,
        actual_seq_kvlen=sequence_ends,
        sparse_mode=0,
    )
    return outputs[0]


__all__ = ["fused_vision_flash_attention"]
