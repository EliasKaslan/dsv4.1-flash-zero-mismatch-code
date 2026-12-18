# SPDX-License-Identifier: Apache-2.0
"""Small decode kernels for the 5120-wide aligned MoE."""
import torch
import triton
import triton.language as tl


@triton.jit
def _slots(x, ids, out, B: tl.constexpr):
    r = tl.program_id(0)
    j = tl.program_id(1) * B + tl.arange(0, B)
    i = tl.load(ids + r)
    if i >= 0:
        v = tl.load(x + i * 2560 + j)
    else:
        v = tl.full((B,), 0, tl.int32)
    tl.store(out + r * 2560 + j, v)


@triton.jit
def _row_slots(x, ids, out):
    # Each rank contributes one complete BF16 row or bitwise positive zero.
    # Use one index load per row. Two contiguous spans cover all 2560 pairs.
    r = tl.program_id(0)
    i = tl.load(ids + r)
    a = tl.arange(0, 2048)
    b = 2048 + tl.arange(0, 512)
    if i >= 0:
        va = tl.load(x + i * 2560 + a)
        vb = tl.load(x + i * 2560 + b)
    else:
        va = tl.full((2048,), 0, tl.int32)
        vb = tl.full((512,), 0, tl.int32)
    tl.store(out + r * 2560 + a, va)
    tl.store(out + r * 2560 + b, vb)


def slots(x, ids, block=512):
    out = x.new_empty((ids.numel(), 5120))
    if ids.numel() == 576:
        mark("row-slots", ids.numel())
        _row_slots[(ids.numel(),)](x.view(torch.int32), ids, out.view(torch.int32))
        return out
    _slots[(ids.numel(), 2560 // block)](x.view(torch.int32), ids, out.view(torch.int32), block)
    return out


@triton.jit
def _combine(x, w, out, B: tl.constexpr):
    r = tl.program_id(0)
    j = tl.program_id(1) * B + tl.arange(0, B)
    acc = tl.full((B,), 0., tl.float32)
    for t in tl.static_range(6):
        i = r * 6 + t
        a = tl.load(x + i * 5120 + j).to(tl.float32)
        b = tl.load(w + i).to(tl.float32)
        acc = acc + a * b
    # Native unpermute starts its sequential FP32 sum at +0. The compiler
    # can fold away that initial addition. Restore +0 for exact zero sums
    # before rounding, preserving the sign of values that underflow on cast.
    bits = acc.to(tl.int32, bitcast=True)
    acc = tl.where((bits & 2147483647) == 0, 0, bits).to(tl.float32, bitcast=True)
    tl.store(out + r * 5120 + j, acc.to(tl.bfloat16, fp_downcast_rounding="rtne"))


def combine(x, w, block=512):
    out = x.new_empty((w.shape[0], 5120))
    _combine[(w.shape[0], 5120 // block)](x, w, out, block, enable_fp_fusion=False)
    return out


@triton.jit
def _clip(x, out, limit, B: tl.constexpr):
    # Each program owns matching contiguous gate/up segments.
    p = tl.program_id(0)
    i = (p // (2304 // B)) * 4608 + (p % (2304 // B)) * B + tl.arange(0, B)
    g = tl.load(x + i).to(tl.float32)
    u = tl.load(x + i + 2304).to(tl.float32)
    tl.store(out + i, tl.where(g > limit, limit, g))
    tl.store(out + i + 2304, tl.where(u > limit, limit, tl.where(u < -limit, -limit, u)))


def clip(x, limit, dtype, block=256):
    out = torch.empty_like(x, dtype=dtype)
    _clip[(x.numel() // (2 * block),)](x, out, float(limit), block)
    return out


_seen = set()


def mark(name, n):
    if (name, n) not in _seen:
        _seen.add((name, n))
        print("[small-moe]", name, n, flush=True)


@triton.jit
def _shared_sum(shared, routed, out, SCALE: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    a = tl.load(shared + i).to(tl.float32)
    b = tl.load(routed + i).to(tl.float32)
    tl.store(out + i, a + (b * SCALE))


def shared_sum(shared, routed, block=1024):
    out = torch.empty_like(shared, dtype=torch.float32)
    _shared_sum[(shared.numel() // block,)](shared, routed, out, 1.5, block, enable_fp_fusion=False)
    return out


@triton.jit
def _finish(shared, routed, out, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    a = tl.load(shared + i).to(tl.float32)
    b = tl.load(routed + i).to(tl.float32)
    y = a + b * 1.5
    tl.store(out + i, y.to(tl.bfloat16, fp_downcast_rounding="rtne"))


def finish(shared, routed, block=256):
    out = torch.empty_like(shared)
    _finish[(shared.numel() // block,)](shared, routed, out, block, enable_fp_fusion=False)
    return out
