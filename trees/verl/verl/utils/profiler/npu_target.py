"""Physical Ascend device selection without importing serving custom operators."""
import ctypes
import socket

import torch


def matches_npu_profile_target(node_ip: str | None, physical_device: int | None) -> bool:
    """Check the bound runtime device against an explicit node/physical NPU pair.

    CANN resolves ASCEND visibility and container remapping. Failure to resolve
    the mapping raises instead of silently collecting a different card.
    """
    if node_ip is None and physical_device is None:
        return True
    if node_ip is None or physical_device is None or physical_device < 0:
        raise ValueError("NPU profiling target requires both node IP and nonnegative physical device")
    if socket.gethostbyname(socket.gethostname()) != node_ip:
        return False
    user_device = torch.accelerator.current_device_index()
    lib = ctypes.CDLL("libascendcl.so")
    lookup = lib.aclrtGetPhyDevIdByUserDevId
    lookup.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
    lookup.restype = ctypes.c_int32
    resolved = ctypes.c_int32(-1)
    status = lookup(user_device, ctypes.byref(resolved))
    if status != 0 or resolved.value < 0:
        raise RuntimeError(f"CANN physical NPU lookup failed: user={user_device}, status={status}")
    return resolved.value == physical_device
