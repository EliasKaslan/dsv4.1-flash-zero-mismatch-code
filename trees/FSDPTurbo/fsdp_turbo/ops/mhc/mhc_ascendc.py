# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""Training adapters for the CANN MHC pre/post operators."""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module

import torch
from torch.utils.checkpoint import checkpoint

from fsdp_turbo.ops.registry import register_op
from fsdp_turbo.utils.env import mhc_batch_invariant

MHC_ROWS_PER_LAUNCH = 128


class _MhcOps:
    def __init__(self, pre, pre_backward, post, post_backward):
        self.pre = pre
        self.pre_backward = pre_backward
        self.post = post
        self.post_backward = post_backward


@lru_cache(maxsize=1)
def _get_mhc_ops() -> _MhcOps:
    errors = []
    operator_names = (
        "mhc_pre_sinkhorn_premix",
        "mhc_pre_sinkhorn_premix_backward",
        "mhc_post",
        "mhc_post_backward",
    )
    for registration_package in (
        "cann_ops_transformer_customize",
        "cann_ops_transformer_custom",
        "cann_ops_transformer",
    ):
        try:
            import_module(registration_package)
        except ImportError as error:
            errors.append(f"{registration_package}: {error!r}")
            continue
        try:
            ops = import_module(f"{registration_package}.ops")
        except ImportError as error:
            errors.append(f"{registration_package}.ops: {error!r}")
            ops = None
        for operator_name in operator_names:
            try:
                # Lazy exports and entry points register operators in the
                # shared torch.ops.cann_ops_transformer namespace.
                getattr(ops, operator_name)
            except (ImportError, AttributeError) as error:
                errors.append(f"{registration_package}.ops.{operator_name}: {error!r}")
                module_name = f"{registration_package}.ops.mhc.{operator_name}"
                try:
                    # Experimental operators may be absent from lazy exports.
                    import_module(module_name)
                except ImportError as module_error:
                    errors.append(f"{module_name}: {module_error!r}")

    try:
        namespace = torch.ops.cann_ops_transformer
        return _MhcOps(
            namespace.mhc_pre_sinkhorn_premix.default,
            namespace.mhc_pre_sinkhorn_premix_backward.default,
            namespace.mhc_post.default,
            namespace.mhc_post_backward.default,
        )
    except AttributeError as error:
        raise ModuleNotFoundError(
            "The mHC ascendc backend requires mhc_pre_sinkhorn_premix, "
            "mhc_pre_sinkhorn_premix_backward, mhc_post and mhc_post_backward from "
            "matching cann_ops_transformer packages, including experimental premix "
            "forward/backward operators (Ascend 950 requires PR #13280). " + "; ".join(errors)
        ) from error


class _MhcPreSinkhornPremixFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        phi,
        alpha,
        bias,
        premix,
        hc_mult,
        num_iters,
        hc_eps,
        norm_eps,
    ):
        ops = _get_mhc_ops()
        outputs = ops.pre(
            x,
            phi,
            alpha,
            bias,
            premix,
            hc_mult,
            num_iters,
            hc_eps,
            norm_eps,
            True,
        )
        (
            h_in,
            h_post,
            h_res,
            h_pre,
            hc_before_norm,
            inv_rms,
            sum_out,
            norm_out,
        ) = outputs
        ctx.save_for_backward(
            x,
            phi,
            alpha,
            bias,
            premix,
            h_pre,
            hc_before_norm,
            inv_rms,
            sum_out,
            norm_out,
        )
        ctx.hc_eps = hc_eps
        ctx.set_materialize_grads(False)
        return h_in, h_post, h_res, h_pre

    @staticmethod
    def backward(ctx, grad_h_in, grad_h_post, grad_h_res, grad_h_pre):
        (
            x,
            phi,
            alpha,
            bias,
            premix,
            h_pre,
            hc_before_norm,
            inv_rms,
            sum_out,
            norm_out,
        ) = ctx.saved_tensors
        if grad_h_in is None:
            grad_h_in = torch.zeros_like(x.select(-2, 0))
        if grad_h_post is None:
            grad_h_post = torch.zeros_like(h_pre)
        if grad_h_res is None:
            grad_h_res = torch.zeros(
                *h_pre.shape[:-1],
                h_pre.shape[-1] ** 2,
                dtype=h_pre.dtype,
                device=h_pre.device,
            )

        if grad_h_pre is None:
            grad_h_pre = torch.zeros_like(h_pre)

        # The premix backward handles both the external collapse weights and
        # the cross-layer gradient of this call's h_pre. Its h_res contract is
        # [B,S,N,N], while the raw forward returns [B,S,N*N].
        grad_x, grad_phi, grad_alpha, grad_bias, grad_premix = _get_mhc_ops().pre_backward(
            grad_h_in.contiguous(),
            grad_h_post.contiguous(),
            grad_h_res.unflatten(-1, (h_pre.shape[-1], h_pre.shape[-1])).contiguous(),
            x,
            phi,
            alpha,
            bias,
            h_pre,
            hc_before_norm,
            inv_rms,
            sum_out,
            norm_out,
            premix,
            grad_h_pre.contiguous(),
            ctx.hc_eps,
        )
        return (
            grad_x,
            grad_phi,
            grad_alpha,
            grad_bias,
            grad_premix,
            None,
            None,
            None,
            None,
        )


class _RowTiles(torch.autograd.Function):
    """The six disjoint slices need only one concatenation in backward."""
    @staticmethod
    def forward(ctx, value):
        ctx.set_materialize_grads(False)
        return value.split(128, dim=0)

    @staticmethod
    def backward(ctx, *pieces):
        # SliceBackward originally added positive zeros outside each tile.
        # Retain the resulting sign of exact zeros, including incoming -0.
        live = [p for p in pieces if p is not None]
        if not live:
            return None
        joined = torch.cat([p if p is not None else torch.zeros_like(live[0])
                            for p in pieces], dim=0)
        return joined.add_(0.0) if len(live) > 1 else joined


class _SavedTile(torch.autograd.Function):
    """Retain one original 128-row autograd edge per tile and its native backward."""
    @staticmethod
    def forward(ctx, x, phi, alpha, bias, premix, hc_eps, tile):
        ctx.save_for_backward(x, phi, alpha, bias, premix, *tile[3:])
        ctx.hc_eps = hc_eps
        ctx.set_materialize_grads(False)
        return tile[:4]

    @staticmethod
    def backward(ctx, *grads):
        values = _MhcPreSinkhornPremixFunction.backward(ctx, *grads)
        return (*values[:5], None, None)


class _WideOutputs(torch.autograd.Function):
    """Expose the original full outputs with exactly the six tile gradient edges.

    No extra saved tensors. Preserve missing gradients and pass row views in
    tile-major order to the original backward nodes, including under checkpoint.
    """
    @staticmethod
    def forward(ctx, full, *edges):
        ctx.set_materialize_grads(False)
        return full

    @staticmethod
    def backward(ctx, *grads):
        columns = [g.split(128, dim=0) if g is not None else (None,) * 6 for g in grads]
        return (None, *(g for tile in zip(*columns) for g in tile))


def _wide_pre(x, phi, alpha, bias, mix, mult, iters, eps, norm_eps):
    # Keep the original gradient node order. Only the forward is coalesced.
    with torch.no_grad():
        outputs = _get_mhc_ops().pre(x, phi, alpha, bias, mix, mult, iters, eps, norm_eps, True)
    if not torch.is_grad_enabled():
        return tuple(outputs[:4])
    parts = []
    xs = _RowTiles.apply(x)
    mixes = _RowTiles.apply(mix)
    # [iteration, row, ...] -> [tile, iteration, row_in_tile, ...].
    # One contiguous copy per saved tensor retains the original tile layout.
    saved = [t.unflatten(1, (6, 128)).transpose(0, 1).contiguous().unbind(0)
             for t in outputs[6:]]
    for i in range(6):
        sl = slice(i * 128, (i + 1) * 128)
        tile = tuple(t[sl] for t in outputs[:6]) + tuple(t[i] for t in saved)
        parts.append(_SavedTile.apply(xs[i], phi, alpha, bias, mixes[i], eps, tile))
    return _WideOutputs.apply(tuple(outputs[:4]), *(t for tile in parts for t in tile))


@lru_cache(maxsize=2)
def _mark_wide(grad):
    print("[mhc-wide] rows=768 backward_tile=128 join_grad=1 grad=", grad, flush=True)
    print(f"[mhc-reuse] rows=768 grad={int(grad)}", flush=True)


class _MhcPostFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, h_res, h_out, h_post):
        output = _get_mhc_ops().post(residual, h_res, h_out, h_post)
        ctx.save_for_backward(residual, h_res, h_out, h_post)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        residual, h_res, h_out, h_post = ctx.saved_tensors
        return _get_mhc_ops().post_backward(grad_output.contiguous(), residual, h_res, h_out, h_post)


def _validate_pre_inputs(
    x: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    premix: torch.Tensor,
    hc_mult: int,
    num_iters: int,
) -> None:
    if x.device.type != "npu":
        raise ValueError("Fused MHC operators require NPU tensors")
    if x.ndim != 4 or x.shape[-2] != hc_mult:
        raise ValueError(f"MHC input must have shape [B,S,{hc_mult},D], got {tuple(x.shape)}")
    expected_mix = hc_mult * hc_mult + 2 * hc_mult
    if phi.shape != (expected_mix, hc_mult * x.shape[-1]):
        raise ValueError(f"MHC phi must have shape {(expected_mix, hc_mult * x.shape[-1])}, got {tuple(phi.shape)}")
    if alpha.shape != (3,) or bias.shape != (expected_mix,):
        raise ValueError("MHC alpha/bias shapes do not match hc_mult")
    if premix.shape != x.shape[:-1]:
        raise ValueError(f"MHC premix must have shape {tuple(x.shape[:-1])}, got {tuple(premix.shape)}")
    if hc_mult != 4 or num_iters != 20:
        raise ValueError("Fused MHC operators currently require hc_mult=4 and num_iters=20")


@register_op("mhc_pre_sinkhorn_premix", "ascendc", devices=("npu",))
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
    """Fuse MHC projection, Sinkhorn and collapse using the previous premix.

    Long sequences use recomputed token tiles to bound FP32 activation memory.
    """
    _validate_pre_inputs(x, phi, alpha, bias, premix, hc_mult, num_iters)
    if sequence_tile_size and x.shape[1] > sequence_tile_size and not mhc_batch_invariant():
        phi = phi.float().contiguous()
        alpha = alpha.float().contiguous()
        bias = bias.float().contiguous()
        premix = premix.float().contiguous()

        def forward_tile(tile_x, tile_premix, tile_phi, tile_alpha, tile_bias):
            h_in, h_post, h_res, h_pre = _MhcPreSinkhornPremixFunction.apply(
                tile_x.contiguous(),
                tile_phi,
                tile_alpha,
                tile_bias,
                tile_premix.contiguous(),
                hc_mult,
                num_iters,
                hc_eps,
                norm_eps,
            )
            return h_in, h_post, h_res.unflatten(-1, (hc_mult, hc_mult)), h_pre

        output_chunks = ([], [], [], [])
        for start in range(0, x.shape[1], sequence_tile_size):
            end = start + sequence_tile_size
            tile_inputs = (x[:, start:end], premix[:, start:end], phi, alpha, bias)
            if torch.is_grad_enabled():
                tile_outputs = checkpoint(forward_tile, *tile_inputs, use_reentrant=False, preserve_rng_state=False)
            else:
                tile_outputs = forward_tile(*tile_inputs)
            for chunks, output in zip(output_chunks, tile_outputs, strict=True):
                chunks.append(output)
        # The operator already backpropagates h_pre. Checkpointing its tile
        # avoids the full-sequence eager h_pre projection and saved FP32 stream.
        return tuple(torch.cat(chunks, dim=1) for chunks in output_chunks)

    contiguous_inputs = (
        x.contiguous(),
        phi.float().contiguous(),
        alpha.float().contiguous(),
        bias.float().contiguous(),
        premix.float().contiguous(),
    )

    if mhc_batch_invariant() and x.numel():
        flat_x = contiguous_inputs[0].reshape(-1, hc_mult, x.shape[-1])
        flat_mix = contiguous_inputs[-1].reshape(-1, hc_mult)
        if (flat_x.shape == (768, 4, 5120) and flat_x.dtype == torch.bfloat16
                and flat_x.device.type == "npu" and hc_mult == 4 and num_iters == 20
                and MHC_ROWS_PER_LAUNCH == 128):
            _mark_wide(torch.is_grad_enabled())
            a, b, c, d = _wide_pre(flat_x, *contiguous_inputs[1:4], flat_mix,
                                    hc_mult, num_iters, hc_eps, norm_eps)
            lead = x.shape[:-2]
            return (a.reshape(*lead, 5120), b.reshape(*lead, 4),
                    c.reshape(*lead, 4, 4), d.reshape(*lead, 4))
        parts = []
        for start in range(0, flat_x.shape[0], MHC_ROWS_PER_LAUNCH):
            block_x = flat_x[start:start + MHC_ROWS_PER_LAUNCH]
            block_mix = flat_mix[start:start + MHC_ROWS_PER_LAUNCH]
            rows = block_x.shape[0]
            padding = MHC_ROWS_PER_LAUNCH - rows
            if padding:
                block_x = torch.cat((block_x, block_x.new_zeros((padding, *block_x.shape[1:]))))
                block_mix = torch.cat((block_mix, block_mix.new_zeros((padding, hc_mult))))
            values = _MhcPreSinkhornPremixFunction.apply(
                block_x, *contiguous_inputs[1:4], block_mix,
                hc_mult, num_iters, hc_eps, norm_eps,
            )
            parts.append(tuple(value[:rows] for value in values))
        merged = tuple(torch.cat(values, dim=0) for values in zip(*parts))
        leading = x.shape[:-2]
        h_in = merged[0].reshape(*leading, x.shape[-1])
        h_post = merged[1].reshape(*leading, hc_mult)
        h_res = merged[2].reshape(*leading, hc_mult * hc_mult)
        operator_h_pre = merged[3].reshape(*leading, hc_mult)
    else:
        h_in, h_post, h_res, operator_h_pre = _MhcPreSinkhornPremixFunction.apply(
            *contiguous_inputs, hc_mult, num_iters, hc_eps, norm_eps,
        )

    # The native backward consumes grad_h_pre exactly once. Keeping this edge
    # inside the autograd Function also lets checkpoint discard its saved tensors.
    return h_in, h_post, h_res.unflatten(-1, (hc_mult, hc_mult)), operator_h_pre


@register_op("mhc_post", "ascendc", devices=("npu",))
def mhc_post(
    h_out: torch.Tensor,
    residual: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
) -> torch.Tensor:
    """Fuse residual-stream mixing and broadcast of a sublayer output."""
    if residual.device.type != "npu":
        raise ValueError("Fused MHC operators require NPU tensors")
    if residual.ndim != 4 or h_out.shape != residual.shape[:2] + residual.shape[3:]:
        raise ValueError("MHC post inputs have incompatible shapes")
    if h_post.shape != residual.shape[:-1]:
        raise ValueError("MHC h_post shape does not match the residual stream")
    if h_res.shape != residual.shape[:-2] + residual.shape[-2:-1] * 2:
        raise ValueError("MHC h_res shape does not match the residual stream")
    return _MhcPostFunction.apply(
        residual.contiguous(),
        h_res.float().contiguous(),
        h_out.contiguous(),
        h_post.float().contiguous(),
    )


__all__ = ["mhc_post", "mhc_pre_sinkhorn_premix"]
