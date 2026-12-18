# Copyright 2026
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Audit independent training-forward and rollout FP32 scores before an update."""

import json
from pathlib import Path
from uuid import uuid4

import torch
import torch.distributed as dist


def audit_train_rollout_logprobs(
    actor_log_probs: torch.Tensor,
    rollout_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    step: int,
    strict: bool,
    dump_dir: str | None = None,
    dp_group=None,
    input_ids: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compare original FP32 bits, optionally dumping evidence and failing all ranks.

    This consumes actual differentiable actor outputs, never the ``old_log_probs``
    field that bypass mode aliases to rollout. The caller must ensure one optimizer
    update per rollout batch, so every audited micro-batch uses the rollout policy.
    Returned sums/counts need token-weighted aggregation; max uses MAX aggregation.
    """
    if actor_log_probs.dtype != torch.float32 or rollout_log_probs.dtype != torch.float32:
        raise TypeError("Train/rollout audit requires original FP32 log probabilities")
    if not actor_log_probs.requires_grad:
        raise ValueError("Train/rollout audit requires the actual gradient-enabled actor forward")
    if actor_log_probs.shape != rollout_log_probs.shape or response_mask.shape != actor_log_probs.shape:
        raise ValueError("Train/rollout audit score and response-mask shapes differ")
    actor = actor_log_probs.detach().cpu().contiguous()
    observed_level = None
    if actor_log_probs.device.type == "npu":
        import torch_npu

        observed_level = int(torch_npu._C._npu_get_deterministic_level())
    rollout = rollout_log_probs.detach().cpu().contiguous()
    mask = response_mask.detach().cpu().bool()
    valid_tokens = int(mask.sum())
    finite = bool(torch.isfinite(actor[mask]).all() and torch.isfinite(rollout[mask]).all())
    invalid = valid_tokens == 0 or not finite or (observed_level is not None and observed_level != 3)
    different = (actor.view(torch.int32) != rollout.view(torch.int32)) & mask
    mismatch_count = int(different.sum())
    differences = (actor[mask].double() - rollout[mask].double()).abs()
    rank = dist.get_rank() if dist.is_initialized() else 0
    metrics = {
        "valid_tokens": valid_tokens,
        "bit_mismatches": mismatch_count,
        "logpdiff_abs_sum": float(differences.sum()) if not invalid else float("nan"),
        "logpdiff_max": float(differences.max()) if not invalid else float("nan"),
    }
    if dump_dir is not None:
        from safetensors.torch import save_file

        folder = Path(dump_dir)
        folder.mkdir(parents=True, exist_ok=True)
        tensors = {"actor_log_probs": actor.clone(), "rollout_log_probs": rollout.clone(), "response_mask": mask}
        if input_ids is not None:
            if input_ids.is_nested:
                tensors["input_ids"] = input_ids.values().detach().cpu().contiguous()
                tensors["input_offsets"] = input_ids.offsets().detach().cpu().contiguous()
            else:
                tensors["input_ids"] = input_ids.detach().cpu().contiguous()
        execution = uuid4().hex
        target = folder / f"step{step:06d}_rank{rank:03d}_{execution}.safetensors"
        save_file(
            tensors,
            str(target),
            metadata={
                "step": str(step),
                "rank": str(rank),
                "execution_id": execution,
                "source": "actual_actor_grad_forward_vs_actual_rollout",
                "phase": "before_optimizer",
                "metrics": json.dumps(metrics),
                "requires_grad": "true",
                "deterministic_level": str(observed_level),
            },
        )
    # Every DP rank reaches the same boundary before backward; fail together so a
    # mismatch on one rank does not strand its peers in gradient collectives.
    failures = torch.tensor([int(invalid), int(strict and mismatch_count > 0)], dtype=torch.int32)
    if dist.is_initialized():
        if dist.get_backend(dp_group) != "gloo":
            failures = failures.to(actor_log_probs.device)
        dist.all_reduce(failures, op=dist.ReduceOp.MAX, group=dp_group)
    invalid_any, mismatch_any = failures.cpu().tolist()
    if invalid_any:
        raise ValueError(f"Invalid train/rollout audit (nonfinite, empty, or NPU level !=3) at step {step}, rank {rank}")
    if mismatch_any:
        raise AssertionError(f"Train/rollout FP32 bit mismatch at step {step}, rank {rank}: {metrics}")
    return metrics
