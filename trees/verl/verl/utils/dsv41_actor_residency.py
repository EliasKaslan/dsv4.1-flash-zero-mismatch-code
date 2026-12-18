"""Reuse selected dense weights during microbatch accumulation, never across updates."""
from contextlib import contextmanager


@contextmanager
def reuse_until_update(root, budget):
    from torch.distributed.fsdp._fully_shard._fully_shard import FSDPModule

    seen = set()
    candidates = []
    for name, module in root.named_modules():
        if not isinstance(module, FSDPModule):
            continue
        state = module._get_fsdp_state()
        if id(state) in seen:
            continue
        seen.add(id(state))
        group = state._fsdp_param_group
        if group is None or group.mesh_info.shard_mesh_size <= 1:
            continue
        # Use the padded shard size so uneven final shards cannot change collective selection across ranks.
        size = sum(p.padded_sharded_param_size.numel() * p.sharded_param.element_size()
                   for p in group.fsdp_params) * group.mesh_info.shard_mesh_size
        candidates.append((size, name, module, state, group))

    saved = []
    remaining = budget
    try:
        for size, name, module, state, group in sorted(candidates, key=lambda x: x[:2]):
            if size > remaining:
                break
            saved.append((module, state, group, state._auto_reshard_after_forward,
                          group.post_forward_mesh_info, group.reshard_after_backward))
            module.set_reshard_after_forward(False, recurse=False)
            module.set_reshard_after_backward(False, recurse=False)
            remaining -= size
        if not saved:
            raise RuntimeError("No eligible dense groups within the Actor reuse budget")
        print(f"[actor-residency] groups={len(saved)} bytes={budget-remaining}", flush=True)
        yield
    finally:
        # Keep the original per-microbatch gradient reductions. Return every
        # parameter to its optimizer-owned shard before clipping and updating.
        for module, state, group, auto, mesh, backward in reversed(saved):
            state._auto_reshard_after_forward = auto
            group.post_forward_mesh_info = mesh
            group.reshard_after_backward = backward
            module.reshard()
