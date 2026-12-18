# SPDX-License-Identifier: Apache-2.0
"""Inference-only partial interleaved RoPE for the DSV4.1 training contract."""
import os

from vllm.triton_utils import tl, triton


_seen = set()


@triton.jit
def _rotate(x, cos, sin, pairs, token_stride, head_stride, cos_stride, sin_stride,
            HEADS: tl.constexpr, START: tl.constexpr, WIDTH: tl.constexpr,
            INVERSE: tl.constexpr, BLOCK: tl.constexpr):
    pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = pair < pairs
    row = pair // (WIDTH // 2)
    token = row // HEADS
    channel = (pair % (WIDTH // 2)) * 2
    addr = x + token * token_stride + (row % HEADS) * head_stride + START + channel
    left = tl.load(addr, active, 0).to(tl.float32)
    right = tl.load(addr + 1, active, 0).to(tl.float32)
    c = tl.load(cos + token * cos_stride + channel, active, 0).to(tl.float32)
    s = tl.load(sin + token * sin_stride + channel, active, 0).to(tl.float32)
    if INVERSE:
        s = -s
    real = left * c - right * s
    imag = right * c + left * s
    tl.store(addr, real.to(tl.bfloat16, fp_downcast_rounding="rtne"), active)
    tl.store(addr + 1, imag.to(tl.bfloat16, fp_downcast_rounding="rtne"), active)


@triton.jit
def _rotate_heads(x, cos, sin, token_stride, head_stride, cos_stride, sin_stride,
                  START: tl.constexpr, INVERSE: tl.constexpr, ROWS: tl.constexpr):
    token = tl.program_id(0)
    heads = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 64)
    addr = x + token * token_stride + heads[:, None] * head_stride + START + col[None, :]
    # Load contiguous channels, including the unused odd RoPE coefficients.
    # Each tile shares one token's coefficients across several heads.
    v = tl.load(addr).to(tl.float32)
    c0 = tl.load(cos + token * cos_stride + col).to(tl.float32)
    s0 = tl.load(sin + token * sin_stride + col).to(tl.float32)
    left, right = tl.split(tl.reshape(v, (ROWS, 32, 2)))
    c, _ = tl.split(tl.reshape(c0, (32, 2)))
    s, _ = tl.split(tl.reshape(s0, (32, 2)))
    if INVERSE:
        s = -s
    real = left * c[None, :] - right * s[None, :]
    imag = right * c[None, :] + left * s[None, :]
    result = tl.reshape(tl.join(real, imag), (ROWS, 64))
    tl.store(addr, result.to(tl.bfloat16, fp_downcast_rounding="rtne"))



def rotate_bsnd_inplace(work, cos, sin, start, end, inverse):
    tokens, _, heads, _ = work.shape
    width = end - start
    pairs = tokens * heads * (width // 2)
    if pairs:
        if (width == 64 and heads == 64 and tokens in (24, 32)
                and os.getenv("VLLM_ASCEND_DSV41_TILE_ROPE") == "1"):
            rows = 16
            _rotate_heads[(tokens, heads // rows)](
                work, cos, sin, work.stride(0), work.stride(2), cos.stride(0), sin.stride(0),
                START=start, INVERSE=inverse, ROWS=rows, enable_fp_fusion=False,
            )
            shape = (tokens, heads, inverse)
            if shape not in _seen:
                _seen.add(shape)
                print("[rope-tile] launched", shape, flush=True)
            return
        block = 128
        _rotate[(triton.cdiv(pairs, block),)](
            work, cos, sin, pairs, work.stride(0), work.stride(2), cos.stride(0), sin.stride(0),
            HEADS=heads, START=start, WIDTH=width, INVERSE=inverse, BLOCK=block, enable_fp_fusion=False,
        )
