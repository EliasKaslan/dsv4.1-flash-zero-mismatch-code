# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged BF16 indexing with the native DSV4.1 training arithmetic.

This correctness path keeps BF16 Q/K and scaled head weights, computes the
dot/ReLU/weighted head sum in FP32, and preserves causal two-level selection.
It intentionally avoids the lossy quantized indexer and its A5 candidate gap.
"""

import os

import torch
import torch.nn.functional as F


def _gather_decode_keys(key_cache: torch.Tensor, pages: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    page_count, page_rows, heads, width = key_cache.shape
    page_stride, row_stride, _, col_stride = key_cache.stride()
    if heads != 1 or width == 0 or row_stride != width or col_stride != 1 or page_stride % width or not page_count:
        return key_cache[pages.long(), rows[None, :], 0]

    # Physical pages may include other cache planes or alignment gaps. Keep
    # their actual spacing and inherit the tensor's storage offset.
    physical_rows_per_page = page_stride // width
    addressable_rows = (page_count - 1) * physical_rows_per_page + page_rows
    physical_keys = key_cache.as_strided((addressable_rows, width), (width, 1))
    row_ids = pages.long() * physical_rows_per_page + rows
    return physical_keys.index_select(0, row_ids.reshape(-1)).reshape(*pages.shape, width)


def select_training_indexer_decode_graph(
    query: torch.Tensor,
    head_weights: torch.Tensor,
    positions: torch.Tensor,
    key_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_lengths: torch.Tensor,
    *,
    max_cache_tokens: int,
    compress_ratio: int,
    topk: int,
    is_candidate_source: bool,
    uses_candidate_filter: bool,
    candidate_topk_blocks: int,
    candidate_block_size: int,
    candidates: torch.Tensor | None,
    read_decode_keys_fp32=None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Select index keys for a fixed-capacity, one-token-per-request decode graph.

    All changing lengths, positions and physical page IDs remain device tensors.
    Padded requests have zero ``cache_lengths``; their unread page-table entries
    are replaced by page zero before gathering. The static capacity comes from
    the configured model limit, never a host readback of the current KV length.
    This function is inference-only and does not replace the training backward.
    """
    token_count = query.shape[0]
    page_rows = key_cache.shape[1]
    capacity = min(max_cache_tokens, block_table.shape[1] * page_rows)
    key_positions = torch.arange(capacity, device=query.device)
    valid_keys = key_positions[None, :] < cache_lengths[:token_count, None]
    keys = None
    if read_decode_keys_fp32 is not None:
        keys = read_decode_keys_fp32(key_cache, block_table[:token_count], cache_lengths[:token_count], capacity)
    if keys is None:
        pages = block_table[:token_count].index_select(1, key_positions.div(page_rows, rounding_mode="floor").long())
        pages = torch.where(valid_keys, pages, 0)
        keys = _gather_decode_keys(key_cache, pages, key_positions.remainder(page_rows)).float()
    q = query.float()
    scores = None
    if os.getenv("VLLM_ASCEND_DSV41_BATCH_INDEX_DOT") == "1" and read_decode_keys_fp32 is not None:
        from vllm_ascend.ops.triton.dsv41_decode_index_dot import decode_index_dot

        scores = decode_index_dot(q, keys)
    if scores is None:
        scores = torch.einsum("shd,skd->shk", q, keys)
    scores = (scores.relu_() * head_weights.float()[:, :, None]).sum(dim=1)
    visible = (positions[:token_count] + 1).div(compress_ratio, rounding_mode="floor")[:, None]
    visible = torch.minimum(visible, cache_lengths[:token_count, None])
    scores.masked_fill_(~valid_keys | (key_positions[None, :] >= visible), -torch.inf)
    candidate_out = candidates
    if is_candidate_source:
        block_scores = F.pad(scores, (0, -capacity % candidate_block_size), value=-torch.inf)
        block_scores = block_scores.unflatten(-1, (-1, candidate_block_size)).amax(dim=-1)
        block_numbers = torch.arange(block_scores.shape[-1], device=query.device)
        newest = (visible - 1).div(candidate_block_size, rounding_mode="floor")
        block_scores.masked_fill_(block_numbers == newest, torch.inf)
        block_top = block_scores.topk(min(candidate_topk_blocks, block_scores.shape[-1]), dim=-1)
        block_ids = torch.where(block_top.values > -torch.inf, block_top.indices, -1).to(torch.int32)
        candidate_out = torch.full((token_count, 1, candidate_topk_blocks), -1, dtype=torch.int32, device=query.device)
        candidate_out[:, 0, : block_ids.shape[-1]] = block_ids
    elif uses_candidate_filter:
        if candidates is None:
            raise ValueError("Candidate consumer has no source block IDs")
        block_count = (capacity + candidate_block_size - 1) // candidate_block_size
        keep = torch.zeros((token_count, block_count + 1), dtype=torch.bool, device=query.device)
        candidate_ids = candidates[:token_count, 0].long()
        safe_ids = torch.where((candidate_ids >= 0) & (candidate_ids < block_count), candidate_ids, block_count)
        keep.scatter_(1, safe_ids, True)
        scores.masked_fill_(~keep[:, :-1].repeat_interleave(candidate_block_size, dim=-1)[:, :capacity], -torch.inf)
    indexes = scores.topk(min(topk, capacity), dim=-1, sorted=False).indices.sort(dim=-1).values
    lengths = torch.minimum(visible, cache_lengths[:token_count, None])
    indexes = torch.where(indexes < lengths, indexes, -1).to(torch.int32)
    if indexes.shape[-1] < topk:
        indexes = F.pad(indexes, (0, topk - indexes.shape[-1]), value=-1)
    return indexes, candidate_out


def select_training_indexer(
    query: torch.Tensor,
    head_weights: torch.Tensor,
    positions: torch.Tensor,
    key_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_starts: list[int],
    cache_lengths: list[int],
    *,
    compress_ratio: int,
    topk: int,
    is_candidate_source: bool,
    uses_candidate_filter: bool,
    candidate_topk_blocks: int,
    candidate_block_size: int,
    candidates: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return sorted compressed positions and per-query candidate block IDs.

    ``query_starts`` and ``cache_lengths`` are scheduler metadata copied once
    to the host by the caller. Advanced indexing honors noncontiguous physical
    page strides. Candidate IDs are a set representation of training's bool
    mask; -1 is padding. The newest partial block is always retained.
    """
    selected = torch.full((query.shape[0], topk), -1, dtype=torch.int32, device=query.device)
    candidate_out = candidates
    if is_candidate_source:
        candidate_out = torch.full(
            (query.shape[0], 1, candidate_topk_blocks), -1, dtype=torch.int32, device=query.device
        )
    page_rows = key_cache.shape[1]
    for request, key_length in enumerate(cache_lengths):
        begin, end = query_starts[request : request + 2]
        if begin == end or key_length == 0:
            continue
        key_positions = torch.arange(key_length, device=query.device)
        physical_blocks = block_table[request, key_positions.div(page_rows, rounding_mode="floor").long()]
        keys = key_cache[physical_blocks.long(), key_positions.remainder(page_rows), 0]
        scores = torch.einsum("bshd,btd->bsht", query[begin:end].float().unsqueeze(0), keys.float().unsqueeze(0))
        scores = (scores.relu_() * head_weights[begin:end].float()[None, :, :, None]).sum(dim=2).squeeze(0)
        visible = (positions[begin:end] + 1).div(compress_ratio, rounding_mode="floor").unsqueeze(-1)
        scores.masked_fill_(key_positions >= visible, -torch.inf)
        if is_candidate_source:
            block_scores = F.pad(scores, (0, -key_length % candidate_block_size), value=-torch.inf)
            block_scores = block_scores.unflatten(-1, (-1, candidate_block_size)).amax(dim=-1)
            block_numbers = torch.arange(block_scores.shape[-1], device=query.device)
            newest = (visible - 1).div(candidate_block_size, rounding_mode="floor")
            block_scores.masked_fill_(block_numbers == newest, torch.inf)
            block_top = block_scores.topk(min(candidate_topk_blocks, block_scores.shape[-1]), dim=-1)
            block_ids = torch.where(block_top.values > -torch.inf, block_top.indices, -1).to(torch.int32)
            candidate_out[begin:end, 0, : block_ids.shape[-1]] = block_ids
        elif uses_candidate_filter:
            if candidates is None:
                raise ValueError("Candidate consumer has no source block IDs")
            block_count = (key_length + candidate_block_size - 1) // candidate_block_size
            keep = torch.zeros((end - begin, block_count + 1), dtype=torch.bool, device=query.device)
            candidate_ids = candidates[begin:end, 0].long()
            # Route padded/irrelevant IDs to a sentinel column, not block zero.
            safe_ids = torch.where((candidate_ids >= 0) & (candidate_ids < block_count), candidate_ids, block_count)
            keep.scatter_(1, safe_ids, True)
            scores.masked_fill_(
                ~keep[:, :-1].repeat_interleave(candidate_block_size, dim=-1)[:, :key_length], -torch.inf
            )
        indexes = scores.topk(min(topk, key_length), dim=-1, sorted=False).indices.sort(dim=-1).values
        indexes = torch.where(indexes < visible, indexes, -1).to(torch.int32)
        selected[begin:end, : indexes.shape[-1]] = indexes
    return selected, candidate_out
