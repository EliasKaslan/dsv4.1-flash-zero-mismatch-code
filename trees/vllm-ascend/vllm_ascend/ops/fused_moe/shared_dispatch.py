"""Delay the row-count check until the graph has concrete tensor sizes."""
import torch


def shared_sum_runtime(shared: torch.Tensor, routed: torch.Tensor) -> torch.Tensor:
    if (shared.shape == routed.shape == (24, 5120) and shared.dtype == routed.dtype == torch.bfloat16
            and shared.device == routed.device and shared.device.type == "npu"
            and shared.is_contiguous() and routed.is_contiguous()
            and not shared.requires_grad and not routed.requires_grad):
        from vllm_ascend.ops.triton import dsv41_small_moe as fast
        if not getattr(shared_sum_runtime, "_reported", False):
            import os
            print(f"[shared-runtime] rows=24 pid={os.getpid()}", flush=True)
            shared_sum_runtime._reported = True
        return fast.shared_sum(shared, routed, block=256)
    # Preserve both conversions, scale, and original addition order on fallback.
    scaled = routed.float()
    scaled *= 1.5
    return torch._foreach_add([shared.float()], [scaled])[0]


def shared_sum_fake(shared: torch.Tensor, routed: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(shared, dtype=torch.float32, memory_format=torch.contiguous_format)



def shared_finish_runtime(shared: torch.Tensor, routed: torch.Tensor) -> torch.Tensor:
    if (shared.shape == routed.shape == (24, 5120) and shared.dtype == routed.dtype == torch.bfloat16
            and shared.device == routed.device and shared.device.type == "npu"
            and shared.is_contiguous() and routed.is_contiguous()
            and not shared.requires_grad and not routed.requires_grad):
        from vllm_ascend.ops.triton import dsv41_small_moe as fast
        if not getattr(shared_finish_runtime, "_reported", False):
            import os
            print(f"[shared-finish] rows=24 pid={os.getpid()}", flush=True)
            shared_finish_runtime._reported = True
        return fast.finish(shared, routed, block=1024)
    return shared_sum_runtime(shared, routed).to(torch.bfloat16)


def shared_finish_fake(shared: torch.Tensor, routed: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(shared, dtype=torch.bfloat16, memory_format=torch.contiguous_format)
