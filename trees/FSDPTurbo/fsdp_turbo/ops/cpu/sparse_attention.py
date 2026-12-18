# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""PyTorch fallback for indexed sparse attention."""

import os

import torch

from fsdp_turbo.ops.registry import register_op

# Train-vs-inference alignment A/B (wiki/work_log/pearson_0999/).
# The eager fallback below is what the *trainer* runs (the engine's fused `npu_sparse_flash_mla`
# keeps the scores and the softmax probabilities inside the kernel at fp32). Two extra bf16
# roundings are therefore introduced on the trainer side that the engine never takes:
#   1. the QK einsum returns in the activation dtype -> the *scores* are rounded to bf16,
#   2. the probabilities are cast back to the activation dtype before the PV product.
# Setting VERL_DSV41_ALIGN_ATTN=1 keeps both in fp32, i.e. removes two rounding points from the
# trainer instead of adding any to the engine. Default off -> bit-identical to the previous path.
#
# RESULT (2026-09-27, real 4-layer weights, 8-card GRPO): pooled
# `rollout_actor_probs_pearson_corr` 0.99486 with the gate ON vs 0.99464 OFF -- inside the +-0.0005
# run-to-run noise, i.e. no gain (the fp32 einsums did cost ~40% of `update_actor`, so the gate
# really was in effect). Conclusion: the engine's fused kernel rounds at these points too, so these
# were not "extra" roundings. Kept as a diagnostic switch, not as a fix.
ALIGN_ATTN_FP32 = os.environ.get("VERL_DSV41_ALIGN_ATTN") == "1"

# Queries are processed in chunks of this many rows. The gather below needs a 4-D int64
# index of shape (b, s, topk, head_dim) -- at the GRPO production shape that is ~19.5 GiB
# at seq 2048, and it OOM'd the card during the first training update (trainer-only smoke
# 2026-10-08; the colocated GRPO run died in the same op). Everything in this function is
# independent per query (gather / QK scores / softmax over keys / PV product), so chunking
# dim 1 is numerically identical -- including the two fp32 roundings ALIGN_ATTN_FP32 keeps.
# Tune with FSDP_TURBO_ATTN_CHUNK when a bigger per-call temporary still fits.
_ATTN_CHUNK = int(os.environ.get("FSDP_TURBO_ATTN_CHUNK", "256"))

# Recompute the chunk in backward instead of keeping its intermediates alive. Even after
# chunking, the eager fallback retains ~5 GiB per layer for the backward pass (selected
# keys, fp32 scores, probabilities); over 40 layers that retention alone is several times
# a 61 GB card, and the forward OOM'd around layer 8 with 56.6 GiB active (same smoke).
# Checkpointing the chunk keeps only its (small) inputs between forward and backward and
# rebuilds the rest on the fly, so the retention becomes O(1) per layer. Numerically the
# same computation -- FSDP_TURBO_ATTN_RECOMPUTE=0 restores the save-everything behaviour.
_ATTN_RECOMPUTE = os.environ.get("FSDP_TURBO_ATTN_RECOMPUTE", "1") != "0"

# FSDP_TURBO_ATTN_DEBUG=1: print the allocator state on every chunk call, so the per-layer
# growth of the training step is readable as a curve (which call grows how much). Built for
# the 2026-10-08 OOM hunt: chunking + recompute removed the big single allocations but the
# step still plateaus at ~56 GiB before the forward finishes.
_ATTN_DEBUG = os.environ.get("FSDP_TURBO_ATTN_DEBUG") == "1"
_ATTN_CALLS = [0]


class _AttentionRecomputeFn(torch.autograd.Function):
    """One query chunk, recomputed in backward instead of saving its intermediates."""

    @staticmethod
    def forward(ctx, query, key_value, attention_sink, topk_indices, attention_mask, softmax_scale):
        ctx.save_for_backward(query, key_value, attention_sink, topk_indices, attention_mask)
        ctx.softmax_scale = softmax_scale
        with torch.no_grad():
            return _indexed_sparse_attention_queries(
                query, key_value, attention_sink, topk_indices, softmax_scale, attention_mask
            )

    @staticmethod
    def backward(ctx, grad_output):
        query, key_value, attention_sink, topk_indices, attention_mask = ctx.saved_tensors
        if not (
            query.requires_grad or key_value.requires_grad or attention_sink.requires_grad
        ):
            return (None, None, None, None, None, None)
        with torch.enable_grad():
            q = query.detach().requires_grad_(query.requires_grad)
            kv = key_value.detach().requires_grad_(key_value.requires_grad)
            sk = attention_sink.detach().requires_grad_(attention_sink.requires_grad)
            out = _indexed_sparse_attention_queries(
                q, kv, sk, topk_indices, ctx.softmax_scale, attention_mask
            )
        grads = torch.autograd.grad(out, [q, kv, sk], grad_output, allow_unused=True)
        return (grads[0], grads[1], grads[2], None, None, None)


def _indexed_sparse_attention_queries(
    query: torch.Tensor,
    key_value: torch.Tensor,
    attention_sink: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    attention_mask: torch.Tensor | None = None,
    use_sparse_flash_attn: bool = False,
    compressed_key_value: torch.Tensor | None = None,
    compressed_topk_indices: torch.Tensor | None = None,
    compress_ratio: int = 1,
    window_size: int = 128,
    layout: str = "BSND",
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """One chunk of queries (dim 1 of ``query``) against the full key set."""
    del use_sparse_flash_attn, compress_ratio, window_size, cu_seqlens
    if layout.upper() != "BSND":
        raise NotImplementedError("The PyTorch indexed-attention fallback only supports BSND.")
    if compressed_key_value is not None:
        if compressed_topk_indices is None:
            # [1120 rebase] 上游 0383285 的 HCA 因果前缀：未给索引时按 compress_ratio 预填
            # 压缩 KV 的因果可见前缀（原 fork 版本在此直接报错，HCA 路径由上游补齐）
            compressed_length = compressed_key_value.size(1)
            compressed_topk_indices = torch.arange(compressed_length, device=query.device)
            compressed_topk_indices = compressed_topk_indices.view(1, 1, -1).expand(query.size(0), query.size(1), -1)
            causal_threshold = (torch.arange(query.size(1), device=query.device) + 1) // compress_ratio
            compressed_topk_indices = compressed_topk_indices.masked_fill(
                compressed_topk_indices >= causal_threshold.view(1, -1, 1),
                -1,
            )
        compressed_topk_indices = torch.where(
            compressed_topk_indices >= 0,
            compressed_topk_indices + key_value.size(1),
            compressed_topk_indices,
        )
        topk_indices = torch.cat((topk_indices, compressed_topk_indices), dim=-1)
        key_value = torch.cat((key_value, compressed_key_value), dim=1)
    if _ATTN_DEBUG:
        _ATTN_CALLS[0] += 1
        try:
            free, _ = torch.npu.mem_get_info()
            print(
                f"[attn-dbg] call#{_ATTN_CALLS[0]} b={query.shape[0]} s={query.shape[1]} "
                f"topk={topk_indices.shape[-1]} hd={query.shape[-1]} kv={key_value.shape[1]} "
                f"alloc={torch.npu.memory_allocated() / 2**30:.2f}GB "
                f"reserved={torch.npu.memory_reserved() / 2**30:.2f}GB "
                f"free={free / 2**30:.2f}GB",
                flush=True,
            )
        except Exception:  # noqa: BLE001 - debug print must never break a run
            pass
    batch_size, sequence_length, _, head_dim = query.shape
    topk_size = topk_indices.shape[-1]
    topk_indices = topk_indices.to(query.device)
    safe_indices = topk_indices.clamp_min(0).long()
    expanded_key_value = key_value.unsqueeze(1).expand(-1, sequence_length, -1, -1)
    selected_key_value = torch.gather(
        expanded_key_value,
        2,
        safe_indices.unsqueeze(-1).expand(batch_size, sequence_length, topk_size, head_dim),
    )
    if ALIGN_ATTN_FP32:  # no bf16 rounding of the scores (the engine's kernel keeps them fp32)
        attention_scores = (
            torch.einsum(
                "bshd,bskd->bshk", query.float(), selected_key_value.float()
            )
            * softmax_scale
        )
    else:
        attention_scores = (
            torch.einsum("bshd,bskd->bshk", query, selected_key_value).float()
            * softmax_scale
        )
    attention_scores = attention_scores.masked_fill(topk_indices.unsqueeze(2) < 0, -torch.inf)
    if attention_mask is not None and key_value.size(1) == attention_mask.size(1):
        selected_key_mask = torch.gather(attention_mask.bool(), 1, safe_indices.flatten(1)).view(
            batch_size, sequence_length, topk_size
        )
        attention_scores = attention_scores.masked_fill(~selected_key_mask.unsqueeze(2), -torch.inf)

    sink_scores = attention_sink.float().view(1, 1, -1, 1).expand(batch_size, sequence_length, -1, -1)
    attention_probabilities = torch.softmax(torch.cat((attention_scores, sink_scores), dim=-1), dim=-1)[..., :-1]
    if ALIGN_ATTN_FP32:  # no bf16 rounding of the probabilities before the PV product
        attention_output = torch.einsum(
            "bshk,bskd->bshd", attention_probabilities, selected_key_value.float()
        )
    else:
        attention_output = torch.einsum(
            "bshk,bskd->bshd",
            attention_probabilities.to(selected_key_value.dtype),
            selected_key_value,
        )
    return attention_output.to(query.dtype)


@register_op("indexed_sparse_attention", "cpu")
def indexed_sparse_attention_torch(
    query: torch.Tensor,
    key_value: torch.Tensor,
    attention_sink: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    attention_mask: torch.Tensor | None = None,
    use_sparse_flash_attn: bool = False,
    compressed_key_value: torch.Tensor | None = None,
    compressed_topk_indices: torch.Tensor | None = None,
    compress_ratio: int = 1,
    window_size: int = 128,
    layout: str = "BSND",
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute indexed attention with an additional normalization sink."""
    del use_sparse_flash_attn, compress_ratio, window_size, cu_seqlens
    if layout.upper() != "BSND":
        raise NotImplementedError("The PyTorch indexed-attention fallback only supports BSND.")
    if compressed_key_value is not None:
        if compressed_topk_indices is None:
            raise ValueError(
                "compressed_topk_indices is required with compressed_key_value"
            )
        compressed_topk_indices = torch.where(
            compressed_topk_indices >= 0,
            compressed_topk_indices + key_value.size(1),
            compressed_topk_indices,
        )
        topk_indices = torch.cat((topk_indices, compressed_topk_indices), dim=-1)
        key_value = torch.cat((key_value, compressed_key_value), dim=1)
    sequence_length = query.shape[1]
    if sequence_length <= _ATTN_CHUNK:
        return _indexed_sparse_attention_queries(
            query, key_value, attention_sink, topk_indices, softmax_scale, attention_mask
        )
    use_recompute = _ATTN_RECOMPUTE and torch.is_grad_enabled()
    outputs = []
    for start in range(0, sequence_length, _ATTN_CHUNK):
        query_chunk = query[:, start : start + _ATTN_CHUNK]
        indices_chunk = topk_indices[:, start : start + _ATTN_CHUNK]
        if use_recompute:
            outputs.append(
                _AttentionRecomputeFn.apply(
                    query_chunk, key_value, attention_sink, indices_chunk, attention_mask, softmax_scale
                )
            )
        else:
            outputs.append(
                _indexed_sparse_attention_queries(
                    query_chunk, key_value, attention_sink, indices_chunk, softmax_scale, attention_mask
                )
            )
    return torch.cat(outputs, dim=1)


@register_op("sparse_flash_attention", "cpu")
def sparse_flash_attention_torch(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    rope_head_dim: int = 0,
    query_rope: torch.Tensor | None = None,
    key_rope: torch.Tensor | None = None,
    sparse_mode: int = 3,
) -> torch.Tensor:
    """Gather-based reference for ``npu_sparse_flash_attention`` (MLA-absorb DSA).

    query is the absorbed query [B, S, N, D]; key and value are the shared latent
    [B, KV, 1, D]; topk_indices is [B, S, topk] with -1 marking unused slots.
    The indices already encode causality and padding, so ``sparse_mode`` needs
    no separate handling here.
    """
    del sparse_mode
    batch_size, sequence_length, _, head_dim = query.shape
    kv_length = key.shape[1]
    topk_size = topk_indices.shape[-1]

    safe_indices = topk_indices.clamp(0, kv_length - 1).long()
    selected_key = torch.gather(
        key.squeeze(2).unsqueeze(1).expand(-1, sequence_length, -1, -1),
        2,
        safe_indices.unsqueeze(-1).expand(batch_size, sequence_length, topk_size, head_dim),
    )
    selected_value = torch.gather(
        value.squeeze(2).unsqueeze(1).expand(-1, sequence_length, -1, -1),
        2,
        safe_indices.unsqueeze(-1).expand(batch_size, sequence_length, topk_size, head_dim),
    )

    attention_scores = torch.einsum("bsnd,bstd->bsnt", query.float(), selected_key.float()) * softmax_scale
    if rope_head_dim != 0:
        if query_rope is None or key_rope is None:
            raise ValueError(f"rope_head_dim={rope_head_dim} but no rope tensors were given.")
        selected_key_rope = torch.gather(
            key_rope.squeeze(2).unsqueeze(1).expand(-1, sequence_length, -1, -1),
            2,
            safe_indices.unsqueeze(-1).expand(batch_size, sequence_length, topk_size, rope_head_dim),
        )
        attention_scores += (
            torch.einsum("bsnr,bstr->bsnt", query_rope.float(), selected_key_rope.float()) * softmax_scale
        )
    attention_scores = attention_scores.masked_fill(topk_indices.unsqueeze(2) < 0, -torch.inf)

    attention_probabilities = torch.softmax(attention_scores, dim=-1)
    attention_output = torch.einsum(
        "bsnt,bstd->bsnd",
        attention_probabilities.to(selected_value.dtype),
        selected_value,
    )
    return attention_output.to(query.dtype)


__all__ = ["indexed_sparse_attention_torch", "sparse_flash_attention_torch"]
