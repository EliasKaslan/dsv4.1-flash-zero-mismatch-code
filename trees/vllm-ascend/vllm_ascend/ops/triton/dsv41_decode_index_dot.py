# SPDX-License-Identifier: Apache-2.0
"""Decode index scores with the same two FP32 K tiles as the BI reference."""
import torch
from vllm.triton_utils import tl, triton


_seen = set()


@triton.jit
def _decode_index_dot(q, keys, out, N: tl.constexpr):
    batch = tl.program_id(0)
    col = tl.program_id(1) * 128 + tl.arange(0, 128)
    row = tl.arange(0, 32)
    acc = tl.zeros((32, 128), dtype=tl.float32)
    # Keep each request independent. The old BI path transposed and launched
    # per request, padded 32 heads to 128, and stacked the individual results.
    for tile in range(2):
        k = tile * 64 + tl.arange(0, 64)
        a = tl.load(q + (batch * 32 + row[:, None]) * 128 + k[None, :])
        b = tl.load(keys + (batch * N + col[:, None]) * 128 + k[None, :])
        acc += tl.dot(a, tl.trans(b), allow_tf32=False)
    tl.store(out + (batch * 32 + row[:, None]) * N + col[None, :], acc)


def decode_index_dot(q, keys):
    if (q.ndim != 3 or keys.ndim != 3 or q.shape[1:] != (32, 128)
            or keys.shape[0] != q.shape[0] or keys.shape[2] != 128
            or q.device.type != "npu" or keys.device != q.device
            or q.dtype != torch.float32 or keys.dtype != torch.float32
            or not q.is_contiguous() or not keys.is_contiguous()
            or not 0 < q.shape[0] <= 32 or not 0 < keys.shape[1] <= 4096
            or keys.shape[1] % 128 or q.requires_grad or keys.requires_grad):
        return None
    n = keys.shape[1]
    out = q.new_empty((q.shape[0], 32, n))
    _decode_index_dot[(q.shape[0], n // 128)](q, keys, out, n)
    shape = (q.shape[0], n)
    if shape not in _seen:
        _seen.add(shape)
        print("[index-dot] launched", shape, flush=True)
    return out

