# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Chunked full-vocabulary log-prob / entropy for the verl RL head path.

verl's FSDP engine asks the LM head for *dense* fp32 logits and reduces them
afterwards (``logprobs_from_logits`` / ``entropy_from_logits``).  At the
DeepSeek-V4.1 vocabulary (129,280) that tensor costs ``seq_len * vocab * 4``
bytes -- 3.1 GiB for a 6,144-token micro batch -- and it is the single largest
allocation of the ``update_actor`` stage.

This module produces the same per-token numbers without ever materialising it:

* the projection is evaluated in ``chunk_size``-token slices along the sequence
  dimension, so the transient logits slice is ``chunk_size * vocab * 4`` bytes
  (512 tokens -> 264 MiB instead of 3.1 GiB);
* every slice is wrapped in ``torch.utils.checkpoint`` when gradients are
  required, so autograd keeps only the slice *inputs* (hidden states, head
  weight, targets) and recomputes the slice in backward instead of retaining
  its logits.

Numerics: the reduction over the vocabulary is delegated to the identical
operations verl uses (``torch_npu.npu_cross_entropy_loss`` for the log-probs and
the ``logsumexp(logits) - sum(softmax(logits) * logits)`` identity for the
entropy), so the only difference from the dense path is that the hidden-state
GEMM is split along its M dimension.
"""

from __future__ import annotations

import os
from functools import partial

import torch
import torch.nn.functional as F

try:  # torch_npu provides the fused cross entropy verl's reference path uses
    import torch_npu

    _NPU_CE_AVAILABLE = hasattr(torch_npu, "npu_cross_entropy_loss")
except Exception:  # pragma: no cover - non-NPU environments
    _NPU_CE_AVAILABLE = False


def _logprob_from_logits_flat(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Per-row log-prob of ``labels``.

    Mirrors ``verl.utils.torch_functional.logprobs_from_logits``: the fused Ascend
    cross entropy is selected there whenever ``NPU_CROSS_ENTROPY_LOSS_AVAILABLE``,
    with the pure ``log_softmax + gather`` form as the fallback.
    """
    if _NPU_CE_AVAILABLE:
        loss, _, _, _ = torch_npu.npu_cross_entropy_loss(logits, labels, reduction="none")
        return -loss
    log_probs = F.log_softmax(logits, dim=-1, dtype=torch.float32)
    return log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)


def _entropy_from_logits_flat(logits: torch.Tensor) -> torch.Tensor:
    """``H(p) = logsumexp(logits) - sum(p * logits)``; identical to verl's helper."""
    pd = torch.softmax(logits, dim=-1)
    return torch.logsumexp(logits, dim=-1) - torch.sum(pd * logits, dim=-1)


def _project_chunk(
    hidden_chunk: torch.Tensor,
    weight: torch.Tensor,
    compute_dtype: torch.dtype,
    use_hf32: bool,
) -> torch.Tensor:
    """Head projection with exactly the dispatch ``ParallelHead.forward`` uses."""
    hidden_chunk = hidden_chunk.to(compute_dtype)

    # [1124 b64] vocab 分片 cast：整块 [vocab, hidden] 权重 cast 成 fp32 是 2.466 GiB
    # 瞬态（129280×5120），在反传首段与激活峰值叠加。按 vocab 行分片后瞬态降到
    # (slab/vocab)×2.466 GiB；每个输出元素仍在完整 hidden 维上做点积，数学恒等。
    # 默认 0 = 关（行为逐位不变）。证据：task/1124_batch_size_64_suzhou/scripts/
    # check_head_vocab_chunk_numerics_v1.py
    vocab_chunk = int(os.environ.get("MY_ENV_DSV41_HEAD_VOCAB_CHUNK", "0") or 0)
    if (
        vocab_chunk > 0
        and weight.dtype != compute_dtype
        and weight.shape[0] > vocab_chunk
    ):
        if use_hf32:
            from fsdp_turbo.ops.hf32_linear import hf32_linear

        parts = []
        for v0 in range(0, weight.shape[0], vocab_chunk):
            w = weight[v0 : v0 + vocab_chunk].to(compute_dtype)
            parts.append(hf32_linear(hidden_chunk, w) if use_hf32 else F.linear(hidden_chunk, w))
        return torch.cat(parts, dim=-1)

    weight = weight.to(compute_dtype)
    if use_hf32:
        from fsdp_turbo.ops.hf32_linear import hf32_linear

        return hf32_linear(hidden_chunk, weight)
    return F.linear(hidden_chunk, weight)


def _prepare_chunk(
    hidden_chunk: torch.Tensor,
    weight: torch.Tensor,
    target_chunk: torch.Tensor,
    temperature: torch.Tensor | None,
    compute_dtype: torch.dtype,
    use_hf32: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project one slice and return ``(flat_logits, safe_targets, valid_mask)``.

    ``-100`` marks ignored positions (packed padding).  They are mapped to token 0
    for the fused op and masked out of the result afterwards, so they contribute
    neither values nor gradients; verl drops them again when re-packing the valid
    tokens.
    """
    logits = _project_chunk(hidden_chunk, weight, compute_dtype, use_hf32)
    if temperature is not None:
        # Same scaling as verl's _scale_logits_by_temperature.
        logits = logits / temperature.view(-1, 1, 1).clamp(min=1e-8).to(logits.dtype)
    flat = logits.reshape(-1, logits.size(-1))
    targets = target_chunk.reshape(-1)
    valid = targets != -100
    safe_targets = targets.masked_fill(~valid, 0)
    return flat, safe_targets, valid


def _chunk_logprob(
    hidden_chunk: torch.Tensor,
    weight: torch.Tensor,
    target_chunk: torch.Tensor,
    temperature: torch.Tensor | None,
    compute_dtype: torch.dtype,
    use_hf32: bool,
) -> torch.Tensor:
    flat, safe_targets, valid = _prepare_chunk(
        hidden_chunk, weight, target_chunk, temperature, compute_dtype, use_hf32
    )
    return (_logprob_from_logits_flat(flat, safe_targets) * valid).view(target_chunk.shape)


def _chunk_logprob_entropy(
    hidden_chunk: torch.Tensor,
    weight: torch.Tensor,
    target_chunk: torch.Tensor,
    temperature: torch.Tensor | None,
    compute_dtype: torch.dtype,
    use_hf32: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    flat, safe_targets, valid = _prepare_chunk(
        hidden_chunk, weight, target_chunk, temperature, compute_dtype, use_hf32
    )
    log_probs = (_logprob_from_logits_flat(flat, safe_targets) * valid).view(target_chunk.shape)
    entropy = (_entropy_from_logits_flat(flat) * valid).view(target_chunk.shape)
    return log_probs, entropy


def chunked_logprob_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_size: int = 512,
    temperature: torch.Tensor | None = None,
    need_entropy: bool = False,
    compute_dtype: torch.dtype = torch.float32,
    use_hf32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Per-token log-prob (and entropy) without the dense ``[B, S, vocab]`` logits.

    Args:
        hidden_states: ``[B, S, H]`` backbone output (bf16 in training).
        weight: full head weight ``[vocab, H]`` as seen *inside* the head's forward
            (FSDP has already all-gathered it there).
        targets: ``[B, S]`` next-token ids aligned with ``hidden_states``; ``-100``
            marks positions to ignore.
        chunk_size: token slices processed at a time.
        temperature: optional ``[B]`` sampling temperature (applied before softmax).
        need_entropy: also return the per-token entropy.
        compute_dtype / use_hf32: head projection precision, from ``ParallelHead``.

    Returns:
        ``(log_probs, entropy)`` with shape ``[B, S]`` each (``entropy`` is ``None``
        when ``need_entropy`` is False).
    """
    if hidden_states.dim() != 3:
        raise ValueError(f"hidden_states must be [B, S, H], got {tuple(hidden_states.shape)}")
    if tuple(targets.shape) != tuple(hidden_states.shape[:2]):
        raise ValueError(
            f"targets must be [B, S] matching hidden_states, got {tuple(targets.shape)} "
            f"vs {tuple(hidden_states.shape[:2])}"
        )
    if targets.device != hidden_states.device:
        targets = targets.to(hidden_states.device)
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    # Only checkpoint when something needs a gradient; the reference / old-log-prob
    # forwards run under no_grad and then the direct call is both cheaper and safe
    # (inference tensors cannot be saved for a backward that will never happen).
    need_grad = torch.is_grad_enabled() and (
        hidden_states.requires_grad or weight.requires_grad
    )
    chunk_fn = _chunk_logprob_entropy if need_entropy else _chunk_logprob

    log_probs_chunks: list[torch.Tensor] = []
    entropy_chunks: list[torch.Tensor] = []
    for start in range(0, hidden_states.size(1), chunk_size):
        hidden_chunk = hidden_states[:, start : start + chunk_size]
        target_chunk = targets[:, start : start + chunk_size]
        if need_grad:
            # use_reentrant=False: the recompute runs inside the module's backward,
            # after FSDP has all-gathered the head weight again.  The precision flags
            # are bound through a partial so checkpoint only sees tensor inputs.
            chunk_call = partial(
                chunk_fn,
                temperature=temperature,
                compute_dtype=compute_dtype,
                use_hf32=use_hf32,
            )
            outputs = torch.utils.checkpoint.checkpoint(
                chunk_call, hidden_chunk, weight, target_chunk, use_reentrant=False
            )
        else:
            outputs = chunk_fn(
                hidden_chunk, weight, target_chunk, temperature, compute_dtype, use_hf32
            )
        if need_entropy:
            log_probs_chunk, entropy_chunk = outputs
            entropy_chunks.append(entropy_chunk)
        else:
            log_probs_chunk = outputs
        log_probs_chunks.append(log_probs_chunk)

    log_probs = torch.cat(log_probs_chunks, dim=1)
    entropy = torch.cat(entropy_chunks, dim=1) if need_entropy else None
    return log_probs, entropy
