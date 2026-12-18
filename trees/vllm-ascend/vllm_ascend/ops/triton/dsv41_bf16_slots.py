# SPDX-License-Identifier: Apache-2.0
"""Write the two persistent DSV4.1 BF16 slot buffers in one decode launch."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["n", "actual", "skip"])
def _slots(src, pos, end, coords, flat, n, actual, skip,
           SHIFT: tl.constexpr, C2: tl.constexpr, B: tl.constexpr):
    i = tl.arange(0, B)
    mask = i < n
    slot = tl.load(src + i, mask, -1).to(tl.int64)
    valid = slot >= 0
    # Unlike the mixed-quant mapping, Q's BF16 SWA/C1 path uses the slot
    # itself as the validity indicator. Only C2 consults the request end.
    if C2:
        limit = tl.minimum(tl.load(end).to(tl.int64), actual)
        p = tl.load(pos + i, mask, 0).to(tl.int64)
        valid = valid & ((slot & 1) == 1) & ((p & 1) == 1) & (i < limit) & (skip == 0)
        slot = slot >> 1
    page = tl.where(valid, slot >> SHIFT, -1).to(tl.int32)
    row = tl.where(valid, slot & ((1 << SHIFT) - 1), -1).to(tl.int32)
    pair = tl.reshape(tl.join(page, row), (2 * B,))
    j = tl.arange(0, 2 * B)
    tl.store(coords + j, pair, j < 2 * n)
    tl.store(flat + i, tl.where(valid, slot, -1), mask)


def prepare(src, positions, starts, n, reqs, actual, page, ratio, skip, coords, flat):
    if not (0 < n <= 128 and ratio in (1, 2) and isinstance(page, int)
            and 1 <= page <= 4096 and page & (page - 1) == 0
            and src.shape == (n,) and src.dtype in (torch.int32, torch.int64)
            and coords.shape == (n, 2) and coords.dtype == torch.int32
            and flat.shape == (n,) and flat.dtype == torch.int64
            and src.device.type == "npu" and coords.device == flat.device == src.device
            and src.is_contiguous() and coords.is_contiguous() and flat.is_contiguous()):
        return None
    if ratio == 2:
        if not (isinstance(positions, torch.Tensor) and positions.shape == (n,)
                and positions.dtype in (torch.int32, torch.int64) and positions.is_contiguous()
                and isinstance(starts, torch.Tensor) and starts.ndim == 1 and 0 <= reqs < starts.numel()
                and starts.dtype in (torch.int32, torch.int64) and starts.is_contiguous()
                and starts.device == positions.device == src.device):
            return None
        end = starts[reqs:reqs + 1]
    else:
        positions = end = src
    _slots[(1,)](src, positions, end, coords, flat, n, actual, int(skip),
                 page.bit_length() - 1, ratio == 2, 128)
    return coords, flat

