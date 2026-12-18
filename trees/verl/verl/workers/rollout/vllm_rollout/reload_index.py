"""Reuse module indexes for one synchronous stream of in-place weight loads."""
from contextlib import contextmanager


def _unchanged(label, before, after):
    if before.keys() != after.keys() or any(v is not after[k] for k, v in before.items()):
        raise RuntimeError(f"model {label} changed identity during bucketed reload")


@contextmanager
def reload_indexes(model, enabled):
    if not enabled:
        yield
        return
    owners = [m for m in model.modules() if type(m).__module__ in (
        "vllm_ascend.models.deepseek_v41.model",
        "vllm_ascend.models.deepseek_v41.vl_model",
    ) and callable(getattr(m, "load_weights", None))]
    if not owners:
        yield
        return
    records = []
    try:
        for obj, name, getter in [(model, "_dsv41_reload_buffers", model.named_buffers)] + [
            (m, "_dsv41_reload_params", m.named_parameters) for m in owners
        ]:
            if name in vars(obj):
                raise RuntimeError("nested weight reload")
            index = dict(getter())
            setattr(obj, name, index)
            records.append((obj, name, getter, index))
        yield
        for obj, name, getter, index in records:
            _unchanged(name, index, dict(getter()))
        print(f"[reload-index] checked {len(owners)} parameter maps and one buffer map", flush=True)
    finally:
        for obj, name, _, _ in reversed(records):
            delattr(obj, name)

