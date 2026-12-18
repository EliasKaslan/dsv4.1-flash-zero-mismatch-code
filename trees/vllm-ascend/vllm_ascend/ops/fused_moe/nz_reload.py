"""Bounded, complete-shard reload for the Top32 TP1 BF16 experiment."""
import torch
import torch_npu


class ExpertReload:
    # Export emits all local shards of one projection together. Refuse
    # unexpected interleaving before retaining an entire model in ND.
    active = 0

    def __init__(self, target):
        assert target.dtype == torch.bfloat16 and torch_npu.get_npu_format(target) == 29
        e, k, n = target.shape
        assert (e, k, n) in ((8, 5120, 4608), (8, 2304, 5120))
        self.ptr = target.data_ptr()
        self.shards = ("w1", "w3") if n == 4608 else ("w2",)
        self.seen = set()
        self.buf = None
        self.done = False

    @torch.no_grad()
    def add(self, target, expert, shard, value):
        if target.data_ptr() != self.ptr or self.done or (expert, shard) in self.seen:
            raise RuntimeError("unexpected destination or repeated expert update")
        e, k, n = target.shape
        width = n // len(self.shards)
        if not 0 <= expert < e or tuple(value.shape) != (width, k) or value.dtype not in (target.dtype, torch.float32):
            raise ValueError((expert, shard, value.shape, value.dtype))
        start = self.shards.index(shard) * width
        if self.buf is None:
            if ExpertReload.active >= 2:
                raise RuntimeError("more than two incomplete expert projections")
            self.buf = torch.empty((e, k, n), device=target.device, dtype=target.dtype)
            ExpertReload.active += 1
        self.buf[expert, :, start:start + width].copy_(value.T)
        self.seen.add((expert, shard))
        if len(self.seen) == e * len(self.shards):
            target.copy_(torch_npu.npu_format_cast(self.buf, 29))
            self.buf = None
            ExpertReload.active -= 1
            self.done = True

