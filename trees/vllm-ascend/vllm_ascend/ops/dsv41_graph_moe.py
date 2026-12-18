# SPDX-License-Identifier: Apache-2.0
"""Preserve individual BF16 expert results across graph-safe communication."""

from collections.abc import Callable

import os

import torch
import torch_npu


def combine_training_expert_slots(
    expert_outputs: torch.Tensor,
    expanded_row_idx: torch.Tensor,
    weights: torch.Tensor,
    *,
    owner_rank: int,
    owner_size: int,
    reduce_scatter: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Scatter unweighted expert slots, then use training's FP32 unpermute.

    A5 InitRoutingV2 maps original slots to sorted rows, with -1 for nonlocal
    expert slots. Explicit gather/mask restores the token/top-k grid; missing
    slots must be filled with +0 rather than reading an uninitialized output.
    Exactly one EP owner supplies each slot. An integer SUM communicates the
    BF16 bit patterns unchanged, including negative zero; it is not a floating
    sum of already weighted rank partials. The owner group is DP with PCP=1,
    or PCP with DP=1. TP is 1 for both layouts.
    """
    if expert_outputs.dtype != torch.bfloat16:
        raise ValueError("DSV41 graph slot combine requires BF16 expert outputs")
    tokens, top_k = weights.shape
    if tokens % owner_size:
        raise ValueError("AllGather token padding must be divisible by the token-owner group size")
    local_tokens = tokens // owner_size
    small = (
        os.getenv("VLLM_ASCEND_DSV41_SMALL_MOE") == "1"
        and expert_outputs.device.type == "npu" and expert_outputs.ndim == 2
        and expert_outputs.shape[1] == 5120 and expert_outputs.is_contiguous()
        and expert_outputs.storage_offset() % 2 == 0
        and expanded_row_idx.dtype == torch.int32 and expanded_row_idx.is_contiguous()
        and expanded_row_idx.shape == (tokens * top_k,) and top_k == 6
        and 0 < local_tokens <= 32 and tokens * top_k <= 1024
        and weights.dtype == torch.float32 and weights.is_contiguous()
        and not expert_outputs.requires_grad and not weights.requires_grad
    )
    if small:
        from vllm_ascend.ops.triton import dsv41_small_moe as fast

        fast.mark("slots", local_tokens)
        slots = fast.slots(expert_outputs, expanded_row_idx)
    elif expanded_row_idx.numel() <= 1024 and expanded_row_idx.dtype == torch.int32:
        # One constant zero row serves every missing expert. Preserve the
        # payload of present BF16 slots, including signed zero. No full-grid mask.
        source = torch.cat((expert_outputs.new_zeros((1, expert_outputs.shape[1])), expert_outputs))
        slots = source.index_select(0, expanded_row_idx.clamp_min(-1) + 1)
    else:
        indices = expanded_row_idx.to(torch.int64)
        slots = expert_outputs.index_select(0, indices.clamp_min(0))
        slots.masked_fill_(indices[:, None] < 0, 0)
    # Each complete row belongs to exactly one EP rank. Pack pairs directly
    # when the hidden width is even (5120 for DSV41), avoiding a widening cast
    # and halving communication bytes relative to one int32 per BF16 element.
    packed_pairs = slots.shape[-1] % 2 == 0
    slot_bits = slots.view(torch.int32) if packed_pairs else slots.view(torch.int16).to(torch.int32)
    if owner_size > 1:
        slot_bits = reduce_scatter(slot_bits)
    local_slots = slot_bits.view(torch.bfloat16) if packed_pairs else slot_bits.to(torch.int16).view(torch.bfloat16)
    local_weights = weights[owner_rank * local_tokens : (owner_rank + 1) * local_tokens]
    if small and local_slots.is_contiguous():
        # Communication still carries individual BF16 bit patterns. Accumulate
        # the six products on the owner in training order without FMA.
        fast.mark("combine", local_tokens)
        return fast.combine(local_slots, local_weights)
    identity = torch.arange(local_tokens * top_k, device=slots.device, dtype=torch.int32)
    return torch_npu.npu_moe_token_unpermute(local_slots.float(), identity, probs=local_weights.float()).to(
        expert_outputs.dtype
    )
