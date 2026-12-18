"""Select a node-local IPv4 interface before creating rollout transports."""
import os
import socket

import psutil


def configure_vllm_network_address(default_address: str) -> str:
    interface = os.environ.get("VERL_DSV41_RPC_IFNAME")
    if not interface:
        return default_address
    addresses = sorted({
        entry.address
        for entry in psutil.net_if_addrs().get(interface, [])
        if entry.family == socket.AF_INET
    })
    if len(addresses) != 1:
        raise ValueError(
            f"VERL_DSV41_RPC_IFNAME={interface!r} requires one local IPv4 address; "
            f"found {len(addresses)}"
        )
    address = addresses[0]
    # EngineCore subprocesses inherit this node's address. A job-wide constant
    # would incorrectly give every node the same address.
    os.environ["VLLM_HOST_IP"] = address
    return address
