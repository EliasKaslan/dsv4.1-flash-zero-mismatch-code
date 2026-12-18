# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Centralized environment access used by distributed startup and feature flags."""

import os
from functools import lru_cache

_TRUE = frozenset({"1", "true", "yes", "on"})

SKIP_MOE_PAD_TOKENS = os.environ.get("SKIP_MOE_PAD_TOKENS", "0") == "1"


def get_local_rank() -> int:
    """Return torchrun's local rank, or -1 outside a distributed launcher."""
    return int(os.environ.get("LOCAL_RANK", "-1"))


def sparse_flash_mla_validation_enabled() -> bool:
    """Enable expensive sparse-attention mask/index checks only when explicitly set to 1."""
    return os.environ.get("FSDP_TURBO_VALIDATE_SPARSE_FLASH_MLA", "0") == "1"


def env_flag(name: str, default: bool = False) -> bool:
    """Read a boolean flag; ``1``/``true``/``yes``/``on`` (any case) are true.

    Unset variables keep ``default``. Any other value is false, which lets a
    caller disable a switch without deleting it from a launch script.
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUE


__all__ = ["env_flag", "get_local_rank", "sparse_flash_mla_validation_enabled"]


@lru_cache(maxsize=None)
def mhc_batch_invariant() -> bool:
    """Use fixed 128-row CANN MHC launches when explicitly requested."""
    value = os.getenv("FSDP_TURBO_MHC_BATCH_INVARIANT", "0")
    if value not in ("0", "1"):
        raise ValueError("FSDP_TURBO_MHC_BATCH_INVARIANT must be 0 or 1")
    return value == "1"


@lru_cache(maxsize=None)
def vision_batch_invariant() -> bool:
    """Select the shared BI inference attention forward for a frozen vision tower."""
    value = os.getenv("FSDP_TURBO_VISION_BATCH_INVARIANT", "0")
    if value not in ("0", "1"):
        raise ValueError("FSDP_TURBO_VISION_BATCH_INVARIANT must be 0 or 1")
    return value == "1"


@lru_cache(maxsize=None)
def grad_pin_max_shard_bytes() -> int:
    """Return the largest CPU-offloaded gradient shard eligible for asynchronous copy."""
    mib = int(os.getenv("FSDP_TURBO_GRAD_PIN_MAX_SHARD_MIB", "0"))
    if mib < 0:
        raise ValueError("FSDP_TURBO_GRAD_PIN_MAX_SHARD_MIB must be nonnegative")
    return mib * 2**20
