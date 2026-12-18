# Copyright 2026 Huawei Technologies Co., Ltd.
# Copyright (c) 2026, The HuggingFace Inc. Team. All rights reserved.
# Copyright (c) 2026 NVIDIA CORPORATION AFFILIATES. All rights reserved.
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

"""Portable PyTorch mHC implementations with autograd."""

import os

import torch
import torch.nn.functional as F

from fsdp_turbo.ops.registry import register_op

# [1126 P3] 默认开启：复用 flat_x 取代第二份 xt.float()，逐位等价、只省显存。
_F32_REUSE = os.environ.get("MY_ENV_DSV41_MHC_F32_REUSE", "1") not in ("0", "false", "False")


def _hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute coefficients locally, preserving the reference dtype contract."""
    output_dtype = mixes.dtype
    compute_dtype = torch.float32 if output_dtype in (torch.float16, torch.bfloat16) else output_dtype
    mixes = mixes.to(compute_dtype)
    hc_scale = hc_scale.to(compute_dtype)
    hc_base = hc_base.to(compute_dtype)
    hc = hc_mult
    pre_w, post_w, comb_w = mixes.split([hc, hc, hc * hc], dim=-1)
    pre_b, post_b, comb_b = hc_base.split([hc, hc, hc * hc])
    pre_scale, post_scale, comb_scale = hc_scale.unbind(0)
    pre = torch.sigmoid(pre_w * pre_scale + pre_b) + eps
    post = 2 * torch.sigmoid(post_w * post_scale + post_b)

    comb_logits = comb_w.view(*comb_w.shape[:-1], hc, hc) * comb_scale + comb_b.view(hc, hc)
    comb = torch.softmax(comb_logits, dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)

    return pre.to(output_dtype), post.to(output_dtype), comb.to(output_dtype)


@register_op("mhc_pre_sinkhorn_premix", "eager")
def mhc_pre_sinkhorn_premix(
    x: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    premix: torch.Tensor,
    *,
    hc_mult: int = 4,
    num_iters: int = 20,
    hc_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    sequence_tile_size: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Match reference arithmetic; sequence_tile_size applies only to AscendC.

    [1126 P2] MY_ENV_DSV41_MHC_SEQ_TILE=N (>0) 时 eager 路径也沿序列维分块。
    逐行核对：flatten(-2) 只是把 (HC,D) 并维、mean(dim=-1) 沿最后一维、
    F.linear 沿最后一维、`_hc_split_sinkhorn` 只在 [...,hc,hc] 上做 softmax 与
    归一化、h_in 沿 HC 维(dim=-2)求和 —— **全部逐 token，不含跨序列维运算**，
    故分块与整块逐位等价。默认 0 = 关闭，与历史行为完全一致。
    """
    tile = int(os.environ.get("MY_ENV_DSV41_MHC_SEQ_TILE", "0") or 0)
    if tile > 0 and x.dim() == 4 and x.size(1) > tile:
        ns = x.size(1)
        # mixes 很小（[B,S, hc + 2*hc] 量级），先按块算好再整体做 sinkhorn；
        # 大张量（flat_x / flat_x.square() / x.float()）只在块内存在。
        mixes = torch.empty((x.size(0), ns, phi.shape[0]), dtype=torch.float32, device=x.device)
        # h_in 是沿 HC 维求和后的结果 => [B, S, D]（3 维），不是 x 的 4 维形状。
        h_in = torch.empty((x.size(0), ns, x.size(-1)), dtype=x.dtype, device=x.device)
        phi_f = phi.float()
        for s0 in range(0, ns, tile):
            s1 = min(s0 + tile, ns)
            xt = x[:, s0:s1]
            flat_x = xt.flatten(-2).float()
            inv_rms = torch.rsqrt(flat_x.square().mean(dim=-1, keepdim=True) + norm_eps)
            mixes[:, s0:s1] = F.linear(flat_x, phi_f) * inv_rms
            # [1126 P3] 复用 flat_x（= xt.flatten(-2).float()）代替再申请一份
            # xt.float()。两者数值逐位相同（flatten(-2) 只合并 (HC,D) 两维，
            # .float() 逐元素等价，view 回去只是换形状、不复制），因此
            # premix*xtf 的乘积与逐位求和结果完全一致，可省下一份 tile 大小的
            # fp32 临时量。MY_ENV_DSV41_MHC_F32_REUSE=0 可关闭回到旧行为。
            if _F32_REUSE:
                xtf = flat_x.view(x.size(0), s1 - s0, x.size(2), x.size(3))
            else:
                xtf = xt.float()
            h_in[:, s0:s1] = torch.sum(premix[:, s0:s1].unsqueeze(-1) * xtf, dim=-2).to(x.dtype)
        h_pre, h_post, h_res = _hc_split_sinkhorn(
            mixes, alpha, bias, hc_mult=hc_mult, sinkhorn_iters=num_iters, eps=hc_eps
        )
        return h_in, h_post, h_res, h_pre
    flat_x = x.flatten(-2).float()
    inv_rms = torch.rsqrt(flat_x.square().mean(dim=-1, keepdim=True) + norm_eps)
    mixes = F.linear(flat_x, phi.float()) * inv_rms
    h_pre, h_post, h_res = _hc_split_sinkhorn(mixes, alpha, bias, hc_mult=hc_mult, sinkhorn_iters=num_iters, eps=hc_eps)
    h_in = torch.sum(premix.unsqueeze(-1) * x.float(), dim=-2).to(x.dtype)
    return h_in, h_post, h_res, h_pre


@register_op("mhc_post", "eager")
def mhc_post(
    h_out: torch.Tensor,
    residual: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
) -> torch.Tensor:
    """Mix streams with FP32 coefficients and return the activation dtype.

    [1124 b64] MY_ENV_DSV41_MHC_SEQ_TILE=N (>0) 时沿序列维切成 N-token 块再拼接：
    逐 token 运算（元素乘 / 沿 HC 求和 / 逐元素加 / dtype 转换）不跨 token，
    分块与整块**逐位等价**；整块 [B,S,HC,HC,D] fp32 在 S=6.2k 时是 1.9 GiB 单次瞬态
    （UA 反向 OOM 的直接触发者，见 task/1124_batch_size_64_suzhou worklog §5.29）。
    默认 0 = 关闭，与历史行为完全一致。
    """
    tile = int(os.environ.get("MY_ENV_DSV41_MHC_SEQ_TILE", "0") or 0)
    if tile > 0 and h_out.dim() == 3 and h_out.size(1) > tile:
        # [1126 P1] 预分配 + 原地写入，取代 outs 列表 + torch.cat。
        # 旧写法在拼接瞬间同时持有一份块累计输出（outs，合计一个 [B,S,HC,D]）和
        # 一份 cat 结果（又一个 [B,S,HC,D]）；新写法只申请一份、逐块写入。
        # 逐元素运算与写入内容均未改变 ⇒ 与旧分块版、以及未分块版**逐位等价**。
        out = torch.empty(residual.shape, dtype=h_out.dtype, device=h_out.device)
        for s0 in range(0, h_out.size(1), tile):
            s1 = min(s0 + tile, h_out.size(1))
            mixed = (
                h_res[:, s0:s1].float().unsqueeze(-1)
                * residual[:, s0:s1].float().unsqueeze(-2)
            ).sum(dim=-3)
            out[:, s0:s1] = (
                h_post[:, s0:s1].float().unsqueeze(-1)
                * h_out[:, s0:s1].float().unsqueeze(-2)
                + mixed
            ).to(h_out.dtype)
        return out
    mixed = (h_res.float().unsqueeze(-1) * residual.float().unsqueeze(-2)).sum(dim=-3)
    return (h_post.float().unsqueeze(-1) * h_out.float().unsqueeze(-2) + mixed).to(h_out.dtype)
