# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode-only paged BF16 index key reads with lossless FP32 conversion."""

import os

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _read_index_keys(
    cache,
    table,
    lengths,
    out,
    CACHE_PAGE_STRIDE: tl.constexpr,
    CACHE_ROW_STRIDE: tl.constexpr,
    TABLE_BATCH_STRIDE: tl.constexpr,
    LENGTH_STRIDE: tl.constexpr,
    CAPACITY: tl.constexpr,
    PAGE_ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE_ROWS: tl.constexpr,
):
    request = tl.program_id(0)
    row = tl.program_id(1) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    column = tl.arange(0, WIDTH)
    length = tl.load(lengths + request * LENGTH_STRIDE)
    page = tl.load(
        table + request * TABLE_BATCH_STRIDE + row // PAGE_ROWS,
        (row < CAPACITY) & (row < length),
        other=0,
    ).to(tl.int64)
    offset = page * CACHE_PAGE_STRIDE + (row % PAGE_ROWS) * CACHE_ROW_STRIDE
    # Preserve the reference's page-zero reads for padded keys. Scoring
    # applies the existing visibility and candidate masks afterwards.
    values = tl.load(cache + offset[:, None] + column[None, :], row[:, None] < CAPACITY, other=0)
    destination = (request * CAPACITY + row[:, None]) * WIDTH + column[None, :]
    tl.store(out + destination, values.to(tl.float32), row[:, None] < CAPACITY)


def read_decode_keys_fp32(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_lengths: torch.Tensor,
    capacity: int,
) -> torch.Tensor | None:
    """Return the same keys as the reference gather followed by `.float()`.

    Keep the reference gather for layouts outside the kernel's decode contract.
    """
    requests = block_table.shape[0]
    if (
        cache.dtype != torch.bfloat16
        or cache.shape[2:] != (1, 128)
        or cache.shape[1] not in (64, 128)
        or cache.stride(-1) != 1
        or block_table.stride(1) != 1
        or not 0 < capacity <= block_table.shape[1] * cache.shape[1]
        or not requests
    ):
        return None
    if (
        os.getenv("VLLM_ASCEND_DSV41_ROUTE_TILES") == "1" and capacity % 32 == 0
        and cache.stride(1) == 128 and cache.device.type == "npu"
    ):
        from vllm_ascend.ops.triton.dsv41_route_tiles import pages
        from vllm_ascend.ops.triton.dsv41_small_moe import mark

        mark("pages", capacity)
        return pages(cache, block_table, cache_lengths, capacity)
    output = torch.empty((requests, capacity, cache.shape[-1]), device=cache.device, dtype=torch.float32)
    tile_rows = 32
    _read_index_keys[(requests, triton.cdiv(capacity, tile_rows))](
        cache,
        block_table,
        cache_lengths,
        output,
        cache.stride(0),
        cache.stride(1),
        block_table.stride(0),
        cache_lengths.stride(0),
        capacity,
        cache.shape[1],
        cache.shape[-1],
        tile_rows,
    )
    return output
