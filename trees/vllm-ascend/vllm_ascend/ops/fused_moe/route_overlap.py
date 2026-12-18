"""Overlap Q's native router weights with index dispatch and expert GEMMs.

The unquantized AllGather path carries the same weight tensor untouched from
selection to combine. Only indices feed InitRouting. Keep every main-stream
allocation alive until the side stream rejoins, including on exceptional exit.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import torch

_scope = ContextVar("dsv41_route_overlap", default=None)


@lru_cache(None)
def _stream(device):
    return torch.npu.Stream(device=device)


class _Pending:
    inputs = None

    def join(self):
        if self.inputs is not None:
            self.main.wait_stream(self.side)
            self.inputs = None


@contextmanager
def scope():
    pending = _Pending()
    token = _scope.set(pending)
    try:
        yield
        if pending.inputs is not None:
            raise RuntimeError("DSV41 routing did not reach the slot combine")
    finally:
        try:
            pending.join()
        finally:
            _scope.reset(token)


def launch(scores, ids):
    p = _scope.get()
    if p is None:
        return None
    if p.inputs is not None:
        raise RuntimeError("duplicate DSV41 routing")
    p.main = torch.npu.current_stream()
    p.side = _stream(scores.device)
    out = scores.new_empty(ids.shape)
    p.inputs = (scores, ids, out)
    p.side.wait_stream(p.main)
    with torch.npu.stream(p.side):
        w = scores.gather(1, ids)
        denominator = torch.ops.aten.sum.dim_IntList(w, [-1], True)
        out.copy_(w / (denominator + 1e-20))
    return out


def join(weights):
    p = _scope.get()
    if p is not None and p.inputs is not None:
        if weights is not p.inputs[2] or torch.npu.current_stream() != p.main:
            raise RuntimeError("unexpected DSV41 weight or consumer stream")
        p.join()

