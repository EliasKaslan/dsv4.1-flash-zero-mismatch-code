# Copyright 2026
# Licensed under the Apache License, Version 2.0.
"""Opt-in evidence that actual optimizer-owned parameter shards change."""

import hashlib
import json
import os
from pathlib import Path
import re

import torch
import torch.distributed as dist


def sample_indices(numel, count, device):
    """Use integer arithmetic: FP32 linspace can round large endpoints OOB."""
    return (torch.arange(count, device=device, dtype=torch.int64) * (numel - 1)).div(
        max(count - 1, 1), rounding_mode="floor"
    )


def capture_optimizer_samples(module, optimizer):
    """Sample real optimizer tensors without gathering full model parameters.

    A changed sample proves a real parameter change. Unchanged samples do not
    prove the whole model is unchanged. No sample replaces a gradient golden.
    """
    owned = {id(p) for group in optimizer.param_groups for p in group["params"]}
    observed_layers = set(os.environ.get("VERL_DSV41_AUDIT_LAYERS", "0,20,39").split(","))
    result = {}
    for name, parameter in module.named_parameters():
        if id(parameter) not in owned:
            continue
        layer = re.search(r"layers\.(\d+)\.", name)
        if not ((layer and layer[1] in observed_layers) or name.endswith("norm.weight")):
            continue
        local = parameter.to_local() if hasattr(parameter, "to_local") else parameter
        local = local.detach()
        if local.numel() == 0 or not local.is_contiguous():
            continue
        flat = local.view(-1)
        indices = sample_indices(flat.numel(), min(flat.numel(), 1024), flat.device)
        sample = flat.index_select(0, indices).cpu().contiguous().clone()
        result[name] = {"value": sample, "local_shape": list(local.shape)}
    if not result:
        raise ValueError("Optimizer update audit selected no real parameter shards")
    return result


def write_optimizer_update_audit(directory, before, after, *, step, grad_norm, elapsed_seconds):
    if before.keys() != after.keys():
        raise ValueError("Optimizer audit parameter coverage changed during step")
    records = []
    for name, entry in before.items():
        a, b = entry["value"], after[name]["value"]
        if a.dtype != b.dtype or a.shape != b.shape:
            raise ValueError("Optimizer changed sampled parameter dtype or shape")
        a_bits = a.view(torch.uint8).reshape(a.numel(), a.element_size())
        b_bits = b.view(torch.uint8).reshape(b.numel(), b.element_size())
        records.append({"name": name, "dtype": str(a.dtype), "local_shape": entry["local_shape"],
            "sample_count": a.numel(), "changed_sample_elements": int((a_bits != b_bits).any(-1).sum()),
            "finite": bool(a.isfinite().all() and b.isfinite().all()),
            "before_sha256": hashlib.sha256(a_bits.numpy().tobytes()).hexdigest(),
            "after_sha256": hashlib.sha256(b_bits.numpy().tobytes()).hexdigest()})
    rank = dist.get_rank() if dist.is_initialized() else 0
    record = {"rank": rank, "optimizer_call": step, "grad_norm": float(grad_norm),
        "source": "actual_optimizer_owned_parameter_shards_before_and_after_step",
        "changed_sample_elements": sum(r["changed_sample_elements"] for r in records),
        "sample_scope_only": True, "optimizer_wall_seconds": elapsed_seconds, "parameters": records}
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    with (root / f"rank{rank:03d}.jsonl").open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    if not all(r["finite"] for r in records):
        raise FloatingPointError("Nonfinite sampled optimizer parameters")
    return record
