"""Set and verify the Ascend deterministic mode in the process executing the model."""


def enable_level3() -> int:
    import torch
    import torch_npu

    torch_npu.npu.set_deterministic_level(3)
    observed = int(torch_npu._C._npu_get_deterministic_level())
    if observed != 3 or not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError(f"DSV4.1 requires deterministic algorithms at NPU level 3, observed {observed}")
    return observed
