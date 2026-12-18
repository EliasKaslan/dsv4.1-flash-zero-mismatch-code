# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-shape strided cache writes through the device row-store adaptor."""

import math

import torch

from vllm_ascend.device.device_op import DeviceOperator


def scatter_strided_cache_rows(
    cache: torch.Tensor,
    coordinates: torch.Tensor,
    values: torch.Tensor,
) -> None:
    """Write valid paged rows while retaining skip slots and backing-store alias.

    ``cache`` is [physical_pages, rows_per_page, width] with contiguous columns.
    Reinterpret its existing storage as contiguous chunks whose width divides
    every row/page stride. Map each logical update chunk to a physical row, then
    use the device adaptor's row-store negative-index skip contract. No destination
    copy, null-page write, data-dependent shape, or device-to-host read is used.
    """
    width = cache.shape[-1]
    chunk_width = math.gcd(width, cache.stride(0), cache.stride(1))
    storage_base = cache.storage_offset() % chunk_width
    storage_elements = cache.untyped_storage().nbytes() // cache.element_size()
    storage_rows = (storage_elements - storage_base) // chunk_width
    physical_cache = cache.as_strided((storage_rows, chunk_width), (chunk_width, 1), storage_offset=storage_base)
    offsets = coordinates[:, 0] * cache.stride(0) + coordinates[:, 1] * cache.stride(1)
    offsets = offsets + cache.storage_offset() - storage_base
    chunks = width // chunk_width
    chunk_ids = torch.arange(chunks, dtype=coordinates.dtype, device=coordinates.device)
    row_ids = offsets[:, None].div(chunk_width, rounding_mode="floor") + chunk_ids[None, :]
    row_ids = torch.where((coordinates >= 0).all(dim=-1)[:, None], row_ids, -1)
    updates = values.to(cache.dtype).contiguous().view(-1, chunk_width)
    DeviceOperator.scatter_cache(physical_cache, row_ids.reshape(-1, 1), updates)
