# SPDX-License-Identifier: Apache-2.0
"""Decode specializations for Top32. All variable inputs stay on device."""
import torch
import triton
import triton.language as tl


@triton.jit
def _exp_arg(x, y):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    v = tl.load(x + i)
    tl.store(y + i, tl.where(v < -20., v * 0.5, tl.where(v > 20., 20., v)))


@triton.jit
def _sqrt_arg(x, soft, y):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    v = tl.load(x + i)
    tl.store(y + i, tl.where(v > 20., v, tl.load(soft + i)))


@triton.jit
def _bias(x, exp, root, image, text_bias, image_bias, scores, ranked):
    row = tl.program_id(0)
    j = tl.arange(0, 32)
    i = row * 32 + j
    s = tl.where(tl.load(x + i) < -20., tl.load(exp + i), tl.load(root + i))
    b = tl.where(tl.load(image + row), tl.load(image_bias + j), tl.load(text_bias + j))
    tl.store(scores + i, s)
    tl.store(ranked + i, s + b)


def router(x, image, text_bias, image_bias):
    # Only one branch contributes per element. Use native FP32 exp, log1p
    # and sqrt, the same thresholds and the same top-k tie handling as J.
    arg = torch.empty_like(x)
    grid = (x.numel() // 128,)
    _exp_arg[grid](x, arg)
    exp = arg.exp()
    _sqrt_arg[grid](x, torch.log1p(exp), arg)
    scores, ranked = torch.empty_like(x), torch.empty_like(x)
    _bias[(x.shape[0],)](x, exp, arg.sqrt(), image, text_bias, image_bias, scores, ranked)
    return scores, ranked


@triton.jit
def _clip_part(x, base, N: tl.constexpr):
    i = base + tl.arange(0, N)
    g = tl.load(x + i).to(tl.float32)
    u = tl.load(x + i + 2304).to(tl.float32)
    tl.store(x + i, tl.where(g > 10., 10., g))
    tl.store(x + i + 2304, tl.where(u > 10., 10., tl.where(u < -10., -10., u)))


@triton.jit
def _live_clip(x, counts):
    row = tl.program_id(0)
    n = tl.sum(tl.load(counts + tl.arange(0, 8)).to(tl.int32), axis=0)
    # InitRouting packs local expert rows contiguously. GMM2 reads precisely
    # this prefix. The suffix is capacity padding, never a valid expert slot.
    if row < n:
        _clip_part(x, row * 4608, 2048)
        _clip_part(x, row * 4608 + 2048, 256)


def live_clip(x, counts):
    _live_clip[(x.shape[0],)](x, counts)


@triton.jit
def _pages(cache, table, lengths, out, PS: tl.constexpr, TS: tl.constexpr,
           LS: tl.constexpr, N: tl.constexpr, PAGE: tl.constexpr):
    r = tl.program_id(0)
    start = tl.program_id(1) * 32
    n = tl.load(lengths + r * LS)
    page = tl.load(table + r * TS + start // PAGE, start < n, other=0).to(tl.int64)
    i = tl.arange(0, 4096)
    off = (start % PAGE) * 128 + i
    # On a partial tile preserve the original page-zero padding exactly.
    v = tl.load(cache + page * PS + off)
    if (start < n) & (n < start + 32):
        v = tl.where(start + i // 128 < n, v, tl.load(cache + off))
    tl.store(out + (r * N + start) * 128 + i, v.to(tl.float32))


def pages(cache, table, lengths, n):
    out = cache.new_empty((table.shape[0], n, 128), dtype=torch.float32)
    _pages[(table.shape[0], n // 32)](cache, table, lengths, out, cache.stride(0),
                                      table.stride(0), lengths.stride(0), n, cache.shape[1])
    return out


@triton.jit
def _write_cache(cache, ids, values, PS: tl.constexpr, RS: tl.constexpr,
                 IS: tl.constexpr, PAGES: tl.constexpr, ROWS: tl.constexpr, D: tl.constexpr):
    r = tl.program_id(0)
    page = tl.load(ids + r * IS).to(tl.int64)
    row = tl.load(ids + r * IS + 1).to(tl.int64)
    if (page >= 0) & (page < PAGES) & (row >= 0) & (row < ROWS):
        i = tl.arange(0, D)
        tl.store(cache + page * PS + row * RS + i, tl.load(values + r * D + i))


def write_cache(cache, ids, values):
    # Decode assigns distinct live destinations. Repeated negative slots are
    # padding and must not write to the first cache page.
    _write_cache[(values.shape[0],)](cache, ids, values, cache.stride(0), cache.stride(1),
                                     ids.stride(0), *cache.shape)
