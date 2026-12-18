"""Bound Python cycle collection before waking this four-rank rollout.

Never skip the allocator release, stream drain or either distributed barrier.
Each process learns its own post-cleanup footprint from the first optimizer
update. Unexpected state or memory pressure restores the full cleanup.
"""
import gc
import json
import time

MiB = 1 << 20

def footprint(device):
    free, total = device.mem_get_info()
    return dict(free=int(free), total=int(total), allocated=int(device.memory_allocated()),
                reserved=int(device.memory_reserved()))

def fits(base, now):
    return (now["total"] == base["total"] and now["free"] >= max(56 << 30, base["free"] - 128 * MiB)
            and now["allocated"] <= base["allocated"] + 2 * MiB
            and now["reserved"] <= base["reserved"] + 64 * MiB)

def cleanup(owner, device, step, rank, full):
    t0 = time.perf_counter()
    prior = getattr(owner, "_dsv41_gc_reference", None)
    owner._dsv41_gc_reference = None
    known = type(step) is int and step > 0
    periodic = known and (step - 1) % 4 == 0
    use_short = known and not periodic and prior is not None and prior[0] + 1 == step
    phases = {}
    mode = "full"
    before_full = None
    if use_short:
        gc.collect(1)
        t1 = time.perf_counter()
        device.empty_cache()
        device.synchronize()
        t2 = time.perf_counter()
        phases.update(young=t1-t0, release=t2-t1)
        current = footprint(device)
        if fits(prior[1], current):
            mode = "short"
        else:
            mode = "fallback"
            before_full = current
    if mode != "short":
        start = time.perf_counter()
        full(force_sync=True, max_retries=1)
        phases["full"] = time.perf_counter()-start
        current = footprint(device)
    # Never ratchet the reference up after a partial collection.
    if known:
        base = prior[1] if use_short else current
        if fits(base, current):
            owner._dsv41_gc_reference = (step, base)
    print("[sync-cleanup] " + json.dumps(dict(step=step, rank=rank, mode=mode,
          total=time.perf_counter()-t0, seconds=phases, memory=current, before_full=before_full)), flush=True)

