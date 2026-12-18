"""Keep read-only Ref weights for one evaluation, restoring normal resharding afterwards."""
from contextlib import contextmanager

import torch


def _identity(t):
    try:
        version = t._version
    except RuntimeError:  # inference tensors have no version counter
        version = None
    return (t.device, t.data_ptr(), tuple(t.shape), t.dtype, version)


def _check_copy(src, dst):
    # On the first Ref step compare the complete resident payload to its
    # authoritative shard in bounded chunks. Do not retain copies for training.
    if src.dtype != dst.dtype or src.shape != dst.shape:
        raise RuntimeError("Ref expert shape or dtype changed")
    if not src.is_contiguous() or not dst.is_contiguous():
        raise RuntimeError("unexpected strided Ref expert")
    a, b = src.view(torch.uint8).reshape(-1), dst.detach().view(torch.uint8).reshape(-1)
    for i in range(0, a.numel(), 32 << 20):
        sl = slice(i, i + (32 << 20))
        if not torch.equal(a[sl].cpu(), b[sl].cpu()):
            raise RuntimeError("Ref resident expert differs from its source shard")
    return a.numel()


@contextmanager
def keep_dense_for_eval(root):
    from torch.distributed.fsdp._fully_shard._fully_shard import FSDPModule
    from fsdp_turbo.distributed.fine_grained_fully_shard.param_group import FSDPParamGroup

    saved, experts, seen = [], [], set()
    verify = not getattr(root, "_ref_expert_checked", False)
    try:
        for module in root.modules():
            if not isinstance(module, FSDPModule):
                continue
            state = module._get_fsdp_state()
            group = state._fsdp_param_group
            if group is None or id(group) in seen:
                continue
            seen.add(id(group))
            if group.mesh_info.shard_mesh_size <= 1:
                if not isinstance(group, FSDPParamGroup):
                    continue
                if hasattr(group, "_ref_materializations"):
                    raise RuntimeError("nested Ref residency")
                identities = []
                experts.append((group, identities))
                group._ref_materializations = 0
                group._ref_capture_source = lambda params, dst=identities: dst.extend(
                    (p, _identity(p._sharded_local_tensor)) for p in params
                )
            saved.append((module, state, group, state._auto_reshard_after_forward, group.post_forward_mesh_info))
            module.set_reshard_after_forward(False, recurse=False)
        if not saved or not experts:
            raise RuntimeError("expected both dense and expert Ref groups")
        yield
        calls = checked = host = params = 0
        for group, identities in experts:
            calls += group._ref_materializations
            if group._ref_materializations != 1 or len(identities) != len(group.fsdp_params):
                raise RuntimeError(f"unexpected Ref materialization count {group._ref_materializations}")
            for p, identity in identities:
                src = p._sharded_local_tensor
                if _identity(src) != identity:
                    raise RuntimeError("Ref source changed within evaluation")
                dst = p._unsharded_param
                dst = dst._local_tensor if p.is_dtensor else dst
                params += 1
                if src.device.type == "cpu":
                    host += src.numel() * src.element_size()
                if verify:
                    checked += _check_copy(src, dst)
        root._ref_expert_checked = True
        print(f"[ref-expert] groups={len(experts)} materializations={calls} params={params} "
              f"cpu_bytes={host} verified_bytes={checked}", flush=True)
    finally:
        for group, _ in experts:
            del group._ref_materializations
            del group._ref_capture_source
        for module, state, group, auto, mesh in reversed(saved):
            state._auto_reshard_after_forward = auto
            group.post_forward_mesh_info = mesh
            module.reshard()
