"""Batch-invariant mHC launches for Ascend 950.

The CANN HcPre kernel changes its K reduction topology with the token count.
Padding independent rows to a fixed launch geometry keeps that topology fixed.
The 5120-wide training pre kernel at determinism level 3 fixes its K partition
itself. The opt-in pre path uses the live row count, while the post path
retains a complete 16-row tile for small decode batches.
"""

from importlib import import_module

import torch
from vllm.utils.torch_utils import direct_register_custom_op

import vllm_ascend.envs as ascend_envs

HC_ROWS_PER_LAUNCH = 128
HC_NATIVE_MIN_ROWS = 16
_DSV41_HIDDEN_SIZE = 5120
_DSV41_HC_MULT = 4
_DSV41_MIX_CHANNELS = (2 + _DSV41_HC_MULT) * _DSV41_HC_MULT
_DSV41_PRE_OPTIONS = (_DSV41_HC_MULT, 20, 1e-20, 1e-6)
_MAX_NATIVE_ROWS = 3072

# Registration belongs to module initialization. Importing through a cached
# resolver inside forward still makes Dynamo trace importlib's skipped code.
if ascend_envs.VLLM_ASCEND_DSV41_TRAINING_MHC:
    import_module("cann_ops_transformer_customize")


def _supports_native_rows(x):
    if x.device.type != "npu" or x.dtype != torch.bfloat16 or x.shape[-1] != _DSV41_HIDDEN_SIZE:
        return False
    if not 0 < x.shape[0] <= _MAX_NATIVE_ROWS:
        return False
    # Resolve the NPU runtime only inside an opted-in real worker. The custom
    # op's fake implementation can be used without initializing the device.
    import torch_npu

    from vllm_ascend.device.device_config import is_950

    return is_950() and torch_npu._C._npu_get_deterministic_level() == 3


def _hc_pre_batch_invariant_impl(x, fn, scale, base, pre_mix, **kwargs):
    """Run the same per-row mHC arithmetic for every batch size and row offset."""
    forward_only = False
    launch_rows = HC_ROWS_PER_LAUNCH
    if (
        ascend_envs.VLLM_ASCEND_DSV41_MHC_NATIVE_PRE_ROWS
        and ascend_envs.VLLM_ASCEND_DSV41_TRAINING_MHC
        and x.ndim == 3
        and x.shape[1] == _DSV41_HC_MULT
        and pre_mix is not None
        and pre_mix.shape == x.shape[:2]
        and (fn.shape, scale.shape, base.shape)
        == ((_DSV41_MIX_CHANNELS, _DSV41_HC_MULT * _DSV41_HIDDEN_SIZE), (3,), (_DSV41_MIX_CHANNELS,))
        and all(t.dtype == torch.float32 for t in (fn, scale, base, pre_mix))
        and (kwargs["hc_mult"], kwargs["hc_sinkhorn_iters"], kwargs["norm_eps"], kwargs["hc_eps"]) == _DSV41_PRE_OPTIONS
        and _supports_native_rows(x)
    ):
        launch_rows = x.shape[0]
        forward_only = x.shape[0] == 24 and not torch.is_grad_enabled()
        if forward_only and not getattr(_hc_pre_batch_invariant_impl, "_marked", False):
            import os
            print(f"[mhc-forward] rows=24 pid={os.getpid()}", flush=True)
            _hc_pre_batch_invariant_impl._marked = True
    outputs = []
    for start in range(0, x.shape[0], launch_rows):
        block = x[start : start + launch_rows]
        rows = block.shape[0]
        padding = launch_rows - rows
        mix_block = None if pre_mix is None else pre_mix[start : start + rows]
        if padding:
            block = torch.cat((block, block.new_zeros((padding, *block.shape[1:]))))
            if mix_block is not None:
                mix_block = torch.cat((mix_block, mix_block.new_zeros((padding, *mix_block.shape[1:]))))
        if ascend_envs.VLLM_ASCEND_DSV41_TRAINING_MHC:
            values = torch.ops.cann_ops_transformer.mhc_pre_sinkhorn_premix(
                block.contiguous(),
                fn.float().contiguous(),
                scale.float().contiguous(),
                base.float().contiguous(),
                None if mix_block is None else mix_block.float().contiguous(),
                kwargs["hc_mult"],
                kwargs["hc_sinkhorn_iters"],
                kwargs["hc_eps"],
                kwargs["norm_eps"],
                not forward_only,
            )
            result = (values[0], values[1], values[2].unflatten(-1, (kwargs["hc_mult"], kwargs["hc_mult"])), values[3])
        else:
            result = torch.ops._C_ascend.npu_hc_pre_v3(block, fn, scale, base, mix_block, **kwargs)
        outputs.append(tuple(component[:rows] for component in result))
    if not outputs:
        return torch.ops._C_ascend.npu_hc_pre_v3(x, fn, scale, base, pre_mix, **kwargs)
    # The training kernel owns its outputs. A single tile only needs its
    # unpadded, contiguous rows, so there is nothing to concatenate.
    if ascend_envs.VLLM_ASCEND_DSV41_TRAINING_MHC and len(outputs) == 1:
        return tuple(component.contiguous() for component in outputs[0])
    return tuple(torch.cat(parts, dim=0) for parts in zip(*outputs))


def _hc_post_training_batch_invariant_impl(x, residual, post, comb):
    """Use native training's CANN MHC post arithmetic."""
    launch_rows = HC_ROWS_PER_LAUNCH
    if (
        ascend_envs.VLLM_ASCEND_DSV41_MHC_NATIVE_POST_ROWS
        and ascend_envs.VLLM_ASCEND_DSV41_TRAINING_MHC
        and x.ndim == 2
        and residual.shape == (x.shape[0], _DSV41_HC_MULT, _DSV41_HIDDEN_SIZE)
        and residual.dtype == x.dtype
        and post.shape == (x.shape[0], _DSV41_HC_MULT)
        and comb.shape == (x.shape[0], _DSV41_HC_MULT, _DSV41_HC_MULT)
        and post.dtype == comb.dtype == torch.float32
        and _supports_native_rows(x)
    ):
        launch_rows = max(x.shape[0], HC_NATIVE_MIN_ROWS)
    parts = []
    for start in range(0, x.shape[0], launch_rows):
        blocks = [value[start : start + launch_rows] for value in (residual, comb, x, post)]
        rows = blocks[0].shape[0]
        padding = launch_rows - rows
        if padding:
            blocks = [torch.cat((value, value.new_zeros((padding, *value.shape[1:])))) for value in blocks]
        value = torch.ops.cann_ops_transformer.mhc_post(
            blocks[0].unsqueeze(0).contiguous(),
            blocks[1].unsqueeze(0).float().contiguous(),
            blocks[2].unsqueeze(0).contiguous(),
            blocks[3].unsqueeze(0).float().contiguous(),
        )
        parts.append(value.squeeze(0)[:rows])
    if not parts:
        return residual.clone()
    if len(parts) == 1:
        return parts[0].contiguous()
    return torch.cat(parts, dim=0)


def _training_hc_pre(
    x: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    pre_mix: torch.Tensor | None,
    hc_mult: int,
    hc_sinkhorn_iters: int,
    norm_eps: float,
    hc_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _hc_pre_batch_invariant_impl(
        x,
        fn,
        scale,
        base,
        pre_mix,
        hc_mult=hc_mult,
        hc_sinkhorn_iters=hc_sinkhorn_iters,
        norm_eps=norm_eps,
        hc_eps=hc_eps,
    )


def _training_hc_pre_fake(
    x: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    pre_mix: torch.Tensor | None,
    hc_mult: int,
    hc_sinkhorn_iters: int,
    norm_eps: float,
    hc_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = x.shape[0]
    return (
        x.new_empty((rows, x.shape[-1])),
        x.new_empty((rows, hc_mult), dtype=torch.float32),
        x.new_empty((rows, hc_mult, hc_mult), dtype=torch.float32),
        x.new_empty((rows, hc_mult), dtype=torch.float32),
    )


def _training_hc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    return _hc_post_training_batch_invariant_impl(x, residual, post, comb)


def _training_hc_post_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    return torch.empty(residual.shape, dtype=residual.dtype, device=residual.device)


direct_register_custom_op(
    op_name="dsv41_training_hc_pre",
    op_func=_training_hc_pre,
    mutates_args=[],
    fake_impl=_training_hc_pre_fake,
    dispatch_key="PrivateUse1",
)
direct_register_custom_op(
    op_name="dsv41_training_hc_post",
    op_func=_training_hc_post,
    mutates_args=[],
    fake_impl=_training_hc_post_fake,
    dispatch_key="PrivateUse1",
)


def hc_pre_batch_invariant(x, fn, scale, base, pre_mix, **kwargs):
    """Keep fixed-row arithmetic opaque to dynamic-shape Dynamo tracing."""
    if ascend_envs.VLLM_ASCEND_DSV41_TRAINING_MHC:
        return torch.ops.vllm.dsv41_training_hc_pre(
            x,
            fn,
            scale,
            base,
            pre_mix,
            kwargs["hc_mult"],
            kwargs["hc_sinkhorn_iters"],
            kwargs["norm_eps"],
            kwargs["hc_eps"],
        )
    return _hc_pre_batch_invariant_impl(x, fn, scale, base, pre_mix, **kwargs)


def hc_post_training_batch_invariant(x, residual, post, comb):
    """Keep row tiling outside Dynamo without changing the NPU graph body."""
    return torch.ops.vllm.dsv41_training_hc_post(x, residual, post, comb)
