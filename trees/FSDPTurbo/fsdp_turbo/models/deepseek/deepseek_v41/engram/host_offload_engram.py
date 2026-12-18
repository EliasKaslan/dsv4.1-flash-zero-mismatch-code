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

"""Ascend Host-offloaded sparse embedding used by DeepSeek-V4.1 Engram.

The authoritative EP-local BF16 weight and FP32 Adam moments stay on CPU. CANN's
ElasticBuffer moves only requested rows to the accelerator and routes their
gradients back to the owning EP rank. This module is optional: importing it does
not import ``cann_ops_transformer``; selecting the backend without the operator
package fails with an actionable error while the regular PyTorch Engram path
remains available.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch._library.opaque_object import register_opaque_type

try:
    from torch._custom_class_base import CustomClassBase as _OpaqueHandleBase
except ImportError:
    try:
        from torch._opaque_base import OpaqueBase as _OpaqueHandleBase
    except ImportError:
        try:
            from torch._library.opaque_object import OpaqueBase as _OpaqueHandleBase
        except ImportError:
            _OpaqueHandleBase = object


from fsdp_turbo.utils.log import print_rank

logger = logging.getLogger(__name__)
_ROW_ALIGNMENT = 128
_TABLE_ROW_ALIGNMENT = 2048
_INT32_MAX = torch.iinfo(torch.int32).max
_ENGRAM_GROUPS: dict[tuple[tuple[int, ...], int], dist.ProcessGroup] = {}

# ---------------------------------------------------------------------------
# [1107 E1] Engram fetch 探针（默认关闭，关掉时对训练零影响）
#   回答两个问题：
#     1) 每个 rank 每次 fetch 看到的是「本 rank 的 token」还是「全局 token」；
#     2) 一次 forward 的时间花在哪一段（all_to_all / D2H / CPU 随机 gather / H2D）。
#   开关（全部 MY_ENV_ 前缀）：
#     MY_ENV_DSV41_ENGRAM_FETCH_PROBE=1        打开探针
#     MY_ENV_DSV41_ENGRAM_FETCH_PROBE_SYNC=1   每段前后做 device 同步（分段耗时才准，但会改变时序）
#     MY_ENV_DSV41_ENGRAM_FETCH_PROBE_CALLS=N  每个进程最多打印 N 次（0=不限）
#   输出形如：
#     [engram-probe] kind=fwd rank=37 layer=1 rows=1547 uniq=1203 recv=1502 ...
# ---------------------------------------------------------------------------
import os as _os
import time as _time

_ENGRAM_PROBE = _os.getenv("MY_ENV_DSV41_ENGRAM_FETCH_PROBE", "0") == "1"
_ENGRAM_PROBE_SYNC = _os.getenv("MY_ENV_DSV41_ENGRAM_FETCH_PROBE_SYNC", "0") == "1"
_ENGRAM_PROBE_CALLS = int(_os.getenv("MY_ENV_DSV41_ENGRAM_FETCH_PROBE_CALLS", "0") or 0)
# [1106 opt] 重算复用开关：整层重算时用同一份 row_ids 再来一次，结果必然相同，
# 直接复用上一次的 fetch 结果（表 frozen，不影响任何数值）。
_ENGRAM_REUSE = _os.getenv("MY_ENV_DSV41_ENGRAM_REUSE_RECOMPUTE", "0") == "1"

# [1106 P0-C2] 复用 pinned 主机中转缓冲。
#   现象（云道 E1 日志）：t_cpu_gather_ms 单次 16 986 ms，而同一次调用的
#   a2a_* 全部 <= 1.55 ms；这一段包住 torch.empty(..., pin_memory=True) 即 rtMallocHost。
#   7 MB 的分配耗 17 s（0.4 MB/s）只能是阻塞，不是带宽。
#   反向思考：复用必须解决「上一跳 non_blocking H2D 还没拷完、CPU 就覆盖了同一块主机缓冲」
#   的竞争。这里给每个 (layer, 容量桶) 记一个 device event，下次复用前 synchronize 它；
#   拿不到 event 就退回同步拷贝（安全但不重叠）。缓冲上限默认 256 MB/rank，防止吃内存。
_ENGRAM_HOST_BUF = _os.getenv("MY_ENV_DSV41_ENGRAM_REUSE_HOST_BUF", "0") == "1"
_ENGRAM_HOST_BUF_MAX_MB = int(_os.getenv("MY_ENV_DSV41_ENGRAM_HOST_BUF_MAX_MB", "256"))
_HOST_BUF_CACHE: dict = {}

# ---------------------------------------------------------------------------
# [1107 P0] actor/ref 共用同一份 frozen Engram 表（默认关闭）
#
# 背景（云道 1106/1107 实测，见 mjt_workplace/worklog/worklog_20261106_dsv41_engram_mem_forensics.md）：
#   ActorRolloutRefWorker.init_model() 先 build ref、再 build actor；两个引擎在同一
#   进程里各自执行 pre_fsdp_hook -> shard_()，每次都为 2 层表各分配一份 pinned 主机
#   内存。节点上因此有 4 次 pinned 分配；每次 payload 183.1 GiB，实占 ~259 GiB
#   （Ascend host 分配器 16 GiB 粒度），合计 ~1036 GiB 隐藏内存，meminfo/cgroup
#   都看不到。这是 engram 把 MemAvailable 打到 0 的主因。
#
# 做法：进程级注册表。key 覆盖「实现类 + 层号 + 逻辑行数 + 本 rank 行数 + 维度 +
#   dtype + EP rank/size + pin 状态」，任一维度不同就不共享。ref 先建并登记，
#   actor 命中后直接复用同一个 storage，跳过第二次 torch.empty(pin_memory=True)
#   与第二次 checkpoint 回填（_load_host_engram_tables 里由 _shared_hit 跳过）。
#
# 反向思考（安全性）：
#   1) 表 requires_grad=False，训练只读，actor/ref 不会写它；
#   2) 只有 TorchHostOffloadEngram（host_offload 后端）允许共享——它的
#      _init_buffer/_register_storage 是空操作；ElasticBuffer 实现每层要建独立
#      HCCL 通信域，共享同一 storage 的语义未验证，明确排除；
#   3) 开关默认 0，关闭时逐字节走旧逻辑；key 不命中自动退回旧行为，不会错共享。
# 开关：MY_ENV_DSV41_ENGRAM_SHARE_MODEL=1
# ---------------------------------------------------------------------------
_ENGRAM_SHARE_MODEL = _os.getenv("MY_ENV_DSV41_ENGRAM_SHARE_MODEL", "0") == "1"
_SHARED_ENGRAM_TABLES: dict[tuple, torch.Tensor] = {}

# ---------------------------------------------------------------------------
# [1110] engram 表 NUMA 摊开（默认关闭，行为不变）
#   表是数百 GiB 级 pinned 主机内存，默认全部落在首次触达线程所在节点，把该节点抽干后，
#   同节点上的匿名页分配会走 THP 直接压缩慢路径（云道 P0：6/16 rank 86~311 s）。
#   MY_ENV_DSV41_ENGRAM_SPREAD=1 时，在「分配 + 首次填充(torch.empty + nn.init.normal_)」
#   整段把线程钉到 rank 对应 NUMA 节点（first-touch 落位），16 rank 均摊到有内存节点；
#   MY_ENV_DSV41_NUMA_INTERLEAVE=1 时改用 set_mempolicy（容器允许时优先）。
#   syscall/亲和实现复用 verl.utils.host_numa，仅在开关打开时惰性导入，
#   避免 FSDPTurbo 对 verl 的静态依赖。
# ---------------------------------------------------------------------------
_ENGRAM_SPREAD = _os.getenv("MY_ENV_DSV41_ENGRAM_SPREAD", "0") == "1"
_ENGRAM_INTERLEAVE = _os.getenv("MY_ENV_DSV41_NUMA_INTERLEAVE", "0") == "1"


@contextlib.contextmanager
def _engram_host_alloc_ctx():
    if not (_ENGRAM_SPREAD or _ENGRAM_INTERLEAVE):
        yield
        return
    try:
        from verl.utils.host_numa import host_alloc_spread_ctx
    except ImportError as exc:
        print_rank(logger.warning, "[1110] engram host spread unavailable: %s" % exc)
        yield
        return
    with host_alloc_spread_ctx(_os.getenv("MY_ENV_DSV41_NUMA_NODES")):
        yield


def _host_buf_slot(layer_id: int, n_rows: int, dim: int, dtype) -> dict | None:
    """按「向上取整到 64 行的桶」找/建一块可复用 pinned 缓冲；超上限放弃复用。"""
    if n_rows <= 0:
        return None
    bucket = ((n_rows + 63) // 64) * 64
    need_mb = bucket * dim * dtype.itemsize / (1024 * 1024)
    if need_mb > _ENGRAM_HOST_BUF_MAX_MB:
        return None
    key = (int(layer_id), bucket)
    slot = _HOST_BUF_CACHE.get(key)
    if slot is None:
        try:
            buf = torch.empty(bucket, dim, dtype=dtype, device="cpu", pin_memory=True)
        except Exception:
            return None
        slot = {"buf": buf, "event": None}
        _HOST_BUF_CACHE[key] = slot
    return slot


def _host_buf_release_event(slot: dict) -> None:
    """记录一次 device event，标记「这块主机缓冲的 H2D 何时拷完」。"""
    try:
        import torch_npu  # noqa: F401

        ev = torch.npu.Event()
        ev.record()
        slot["event"] = ev
    except Exception:
        slot["event"] = "unsafe"


_ENGRAM_PROBE_COUNT = {"fwd": 0, "bwd": 0}


def _probe_rank() -> int:
    """当前全局 rank；未初始化时返回 -1。"""
    try:
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank()
    except Exception:
        pass
    return -1


def _probe_sync(device) -> None:
    """按需做一次 device 同步，让分段计时反映真实完成时间。"""
    if not _ENGRAM_PROBE_SYNC:
        return
    try:
        import torch_npu  # noqa: F401

        torch.npu.synchronize(device)
    except Exception:
        pass


def _probe_emit(kind: str, **fields) -> None:
    """打印一行探针；超过 CALLS 上限后静默。"""
    if not _ENGRAM_PROBE:
        return
    _ENGRAM_PROBE_COUNT[kind] = _ENGRAM_PROBE_COUNT.get(kind, 0) + 1
    if _ENGRAM_PROBE_CALLS and _ENGRAM_PROBE_COUNT[kind] > _ENGRAM_PROBE_CALLS:
        return
    body = " ".join(f"{k}={v}" for k, v in fields.items())
    # [1106 probe] 加调用序号与墙钟秒：日志里没有阶段字段，只能靠 seq/ts 把每次
    # fetch 归到 old_log_prob / ref / update_actor 的哪一次（前向 vs 重算）。
    print(
        f"[engram-probe] kind={kind} seq={_ENGRAM_PROBE_COUNT[kind]} "
        f"ts={_time.time():.3f} rank={_probe_rank()} {body}",
        flush=True,
    )


def _dedicated_engram_group(ep_group, layer_id):
    """ElasticBuffer needs a distinct HCCL communicator for every table."""
    ranks = tuple(dist.get_process_group_ranks(ep_group))
    key = (ranks, layer_id)
    group = _ENGRAM_GROUPS.get(key)
    if group is None:
        group = dist.new_group(ranks=list(ranks), backend="hccl", use_local_synchronization=True)
        _ENGRAM_GROUPS[key] = group
    return group


class _BufferHandle(_OpaqueHandleBase):
    def __init__(self, value: Any = None):
        self.value = value
        self._fetch_contexts = {}
        self._next_fetch_token = 0

    def store_fetch_context(self, context):
        token = self._next_fetch_token
        self._next_fetch_token += 1
        self._fetch_contexts[token] = context
        return token

    def pop_fetch_context(self, token):
        try:
            return self._fetch_contexts.pop(token)
        except KeyError as error:
            raise RuntimeError(f"Unknown or already consumed Engram fetch token: {token}") from error

    def __eq__(self, other):
        return isinstance(other, _BufferHandle) and self.value is other.value

    def __hash__(self):
        return 0 if self.value is None else id(self.value)

    def __fx_repr__(self):
        return "_BufferHandle()", {"_BufferHandle": _BufferHandle}


class _TableHandle(_OpaqueHandleBase):
    def __init__(self, value: Any = None):
        self.value = value

    def __eq__(self, other):
        return isinstance(other, _TableHandle) and self.value is other.value

    def __hash__(self):
        return 0 if self.value is None else id(self.value)

    def __fx_repr__(self):
        return "_TableHandle()", {"_TableHandle": _TableHandle}


register_opaque_type(_BufferHandle, typ="reference")
register_opaque_type(_TableHandle, typ="reference")


@torch.library.custom_op("fsdp_turbo_engram::fetch", mutates_args="unknown")
def _fetch(
    weight: torch.Tensor,
    indices: torch.Tensor,
    buffer: _BufferHandle,
) -> tuple[torch.Tensor, torch.Tensor]:
    fetched, fetch_context = buffer.value.engram_fetch(indices.contiguous())()
    token = buffer.store_fetch_context(fetch_context)
    # The token names Python-owned state and is never consumed by an accelerator
    # kernel. Keep it on the host so backward does not introduce an NPU-to-host
    # synchronization merely to recover a Python dictionary key.
    return fetched.contiguous(), torch.tensor(token, dtype=torch.int64, device="cpu")


@_fetch.register_fake
def _fetch_fake(weight, indices, buffer):
    return (
        torch.empty(
            indices.shape[0],
            weight.shape[1],
            dtype=weight.dtype,
            device=indices.device,
        ),
        torch.empty((), dtype=torch.int64, device="cpu"),
    )


@torch.library.custom_op("fsdp_turbo_engram::fetch_grad", mutates_args=())
def _fetch_grad(
    grad_fetched: torch.Tensor,
    fetch_token: torch.Tensor,
    buffer: _BufferHandle,
) -> tuple[torch.Tensor, torch.Tensor]:
    fetch_context = buffer.pop_fetch_context(int(fetch_token.item()))
    return buffer.value.engram_fetch_grad(grad_fetched.contiguous(), fetch_context)


@_fetch_grad.register_fake
def _fetch_grad_fake(grad_fetched, fetch_token, buffer):
    num_unique = torch.library.get_ctx().new_dynamic_size()
    return (
        grad_fetched.new_empty(num_unique, grad_fetched.shape[1]),
        grad_fetched.new_empty(num_unique, dtype=torch.int32),
    )


@torch.library.custom_op("fsdp_turbo_engram::accumulate_sparse_grad", mutates_args="unknown")
def _accumulate_sparse_grad(
    grad_rows: torch.Tensor,
    local_ids: torch.Tensor,
    table: _TableHandle,
) -> torch.Tensor:
    table.value.accumulate_sparse_gradient(local_ids, grad_rows)
    return grad_rows.new_zeros(())


@_accumulate_sparse_grad.register_fake
def _accumulate_sparse_grad_fake(grad_rows, local_ids, table):
    return grad_rows.new_empty(())


class _HostFetch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, row_ids, buffer, table, keepalive):
        fetched, fetch_token = torch.ops.fsdp_turbo_engram.fetch(
            weight,
            row_ids.reshape(-1).to(torch.int32),
            buffer,
        )
        ctx.buffer = buffer
        ctx.table = table
        ctx.row_dim = weight.shape[1]
        ctx.save_for_backward(fetch_token)
        return fetched

    @staticmethod
    def backward(ctx, grad_output):
        (fetch_token,) = ctx.saved_tensors
        grad_rows, local_ids = torch.ops.fsdp_turbo_engram.fetch_grad(
            grad_output.reshape(-1, ctx.row_dim),
            fetch_token,
            ctx.buffer,
        )
        # AOTAutograd may eliminate a backward containing only an opaque side
        # effect.  Returning this scalar as the keepalive gradient creates a
        # real data dependency without checkpointing the anchor.
        sink = torch.ops.fsdp_turbo_engram.accumulate_sparse_grad(grad_rows, local_ids, ctx.table)
        return None, None, None, None, sink


class HostOffloadEngram(nn.Module):
    """CPU BF16 Engram table sharded over EP and served by ElasticBuffer."""

    uses_host_offload = True
    requires_cann_alignment = True

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        layer_id: int,
        num_max_tokens_per_rank: int,
        pin_memory: bool = True,
    ):
        super().__init__()
        if num_max_tokens_per_rank <= 0:
            raise ValueError("Host-offload Engram requires a positive lookup capacity.")
        if self.requires_cann_alignment and embedding_dim % _ROW_ALIGNMENT:
            raise ValueError(
                f"CANN EngramFetch requires embedding_dim to be a multiple of {_ROW_ALIGNMENT}, got {embedding_dim}."
            )
        physical_num_embeddings = (
            (num_embeddings + _TABLE_ROW_ALIGNMENT - 1) // _TABLE_ROW_ALIGNMENT
        ) * _TABLE_ROW_ALIGNMENT
        if physical_num_embeddings > _INT32_MAX:
            raise ValueError("CANN EngramFetch row IDs are int32 but the table is larger than int32.")
        self.logical_num_embeddings = num_embeddings
        self.num_embeddings = physical_num_embeddings
        self.embedding_dim = embedding_dim
        self.layer_id = layer_id
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.pin_memory = pin_memory
        self.init_std = 0.02
        # [1107 P0] True 表示本模块复用了进程内已存在的物理表（actor 命中 ref），
        # 下游 _load_host_engram_tables 据此跳过第二次 checkpoint 回填。
        self._shared_hit = False
        # Ownership is unknown until FSDPTurbo has constructed its EP mesh.
        self.weight = nn.Parameter(
            torch.empty(
                self.num_embeddings,
                embedding_dim,
                dtype=torch.bfloat16,
                device="meta",
            )
        )
        self.mesh = None
        self.row_start = 0
        self.local_rows = num_embeddings
        self._buffer = None
        self._buffer_handle = _BufferHandle()
        self._table_handle = _TableHandle(self)
        self._storage_registered = False
        self._pending_sparse_grad: torch.Tensor | None = None
        self._deferred_sparse_parts: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._replica_group = None
        # [1106 opt] 重算复用缓存：(row_ids 对象, numel, 输出张量)
        self._reuse_cache = None
        self._reuse_hits = 0
        self._replica_size = 1
        self._grad_keepalive = torch.zeros((), requires_grad=True)

    @staticmethod
    def _elastic_buffer_type():
        try:
            from cann_ops_transformer import ElasticBuffer
        except ImportError as error:
            raise RuntimeError(
                "engram_storage_backend='elastic_buffer' requires a CANN operator package "
                "providing cann_ops_transformer.ElasticBuffer."
            ) from error
        return ElasticBuffer

    def shard_(self, mesh):
        if mesh is None or mesh.ndim != 1 or mesh.size() <= 1:
            raise ValueError("Host-offload Engram requires a one-dimensional EP mesh with EP > 1.")
        if self.mesh is not None:
            if self.mesh != mesh:
                raise ValueError("Host-offload Engram cannot change EP topology after materialization.")
            return self
        if self.num_embeddings % mesh.size():
            raise ValueError(f"Host Engram rows ({self.num_embeddings}) must be divisible by EP ({mesh.size()}).")
        self.mesh = mesh
        self.local_rows = self.num_embeddings // mesh.size()
        self.row_start = mesh.get_local_rank() * self.local_rows

        # [1107 P0] 先查进程级共享表。ref 先 build 时注册表为空，走下面的分配分支；
        # actor 后 build 时命中同一个 key，直接复用 ref 的 storage。
        share_key = self._engram_share_key(mesh)
        shared = None
        if _ENGRAM_SHARE_MODEL and getattr(self, "supports_table_sharing", False):
            shared = _SHARED_ENGRAM_TABLES.get(share_key)
        if shared is not None:
            # 共享表在 ref 的 _load_host_engram_tables 里已经冻结；这里显式 requires_grad=False，
            # 因为 actor 的 loader 会整段跳过（不再执行原来的 requires_grad_(False)）。
            self.weight = nn.Parameter(shared, requires_grad=False)
            self.weight._engram_host_offload = True
            self.weight._engram_checkpoint_suffix = self._checkpoint_suffix()
            self._grad_keepalive = torch.zeros((), device=mesh.device_type, requires_grad=True)
            self._shared_hit = True
            self._init_buffer()
            print_rank(
                logger.info,
                "[1107 P0] Engram table shared: layer=%d rows/rank=%d dim=%d ep_rank=%d/%d pin=%s "
                "(skip second host allocation)" % (
                    self.layer_id,
                    self.local_rows,
                    self.embedding_dim,
                    mesh.get_local_rank(),
                    mesh.size(),
                    self.pin_memory,
                ),
            )
            return self

        # [1110] 摊开策略覆盖“分配 + 首次填充”，确保页在目标节点/策略下落位。
        with _engram_host_alloc_ctx():
            try:
                local = torch.empty(
                    self.local_rows,
                    self.embedding_dim,
                    dtype=self.weight.dtype,
                    device="cpu",
                    pin_memory=self.pin_memory,
                )
            except RuntimeError:
                if not self.pin_memory:
                    raise
                print_rank(logger.warning, "Pinned Host allocation is unavailable; allocating pageable Engram storage.")
                local = torch.empty(self.local_rows, self.embedding_dim, dtype=self.weight.dtype)
            # [MY_ENV_DSV41_ENGRAM_INIT] 主机表首次填充策略（默认 normal 保持原行为）。
            # 实测（1113）：单 rank 表 22.89 GiB 的 nn.init.normal_ 单核 RNG 需 ~100 s，
            # 16 rank 并行时是 actor.fsdp_wrap 228 s 的主项；而 _load_host_engram_tables
            # 随后把 checkpoint 行整段 copy 到本地表前段，只有尾部对齐 padding 行保留
            # 初始值（padding 行 hash 从不寻址，见本模块文档与
            # fsdp_turbo_dsv41_impl._load_host_engram_tables 的 end 计算）。
            #   normal：原逻辑（N(0, init_std)）
            #   zero  ：整表 memset 0；padding 行也变 0，与推理引擎 HostUvaBuffer 的
            #           torch.zeros/zero_() 初始化一致（vllm_ascend .../engram/embedding.py）
            #   skip  ：不填充（padding 行未初始化，仅实验用，有 NaN 风险）
            _init_mode = _os.environ.get("MY_ENV_DSV41_ENGRAM_INIT", "normal")
            if _init_mode == "zero":
                local.zero_()
            elif _init_mode != "skip":
                generator = torch.Generator(device="cpu")
                seed = (torch.initial_seed() + self.layer_id + self.row_start) % (2**64)
                generator.manual_seed(seed)
                nn.init.normal_(local, std=self.init_std, generator=generator)
        self.weight = nn.Parameter(local, requires_grad=self.weight.requires_grad)
        self.weight._engram_host_offload = True
        self.weight._engram_checkpoint_suffix = self._checkpoint_suffix()
        if _ENGRAM_SHARE_MODEL and getattr(self, "supports_table_sharing", False):
            # 先登记再 _init_buffer：注册表持有 detach 后的强引用，即使 ref 的模块对象
            # 之后被替换/回收，物理 storage 也不会释放。
            _SHARED_ENGRAM_TABLES[share_key] = self.weight.detach()
        self._grad_keepalive = torch.zeros((), device=mesh.device_type, requires_grad=True)
        self._init_buffer()
        return self

    def wire_replica_mesh(self, mesh):
        if mesh is None:
            return
        flat = mesh if mesh.ndim == 1 else mesh._flatten()
        if flat.size() > 1:
            self._replica_group = flat.get_group()
            self._replica_size = flat.size()

    def pre_fsdp_hook(self, parallel_state):
        """Materialize the owner-local table before its parent is FSDP-wrapped."""
        self.shard_(parallel_state.get_ep_device_mesh())
        replica_mesh = parallel_state.get_device_mesh("edp_efsdp")
        if replica_mesh.ndim != 1:
            replica_mesh = replica_mesh._flatten(mesh_dim_name="engram_replica")
        self.wire_replica_mesh(replica_mesh)

    @torch.no_grad()
    def reduce_sparse_gradient_across_replicas(self):
        """Sparse reduce-by-key over replicas of one EP-owned shard."""
        if self._replica_group is None:
            return
        pending = self._materialize_pending_sparse_grad()
        if pending is None:
            ids = torch.empty(0, dtype=torch.int64)
            values = torch.empty(0, self.embedding_dim, dtype=torch.float32)
        else:
            ids = pending.indices()[0]
            values = pending.values()
        device = self._grad_keepalive.device
        count = torch.tensor([ids.numel()], device=device, dtype=torch.int64)
        gathered_counts = [torch.empty_like(count) for _ in range(self._replica_size)]
        dist.all_gather(gathered_counts, count, group=self._replica_group)
        counts = [int(item.item()) for item in gathered_counts]
        max_rows = max(counts)
        if max_rows == 0:
            return
        padded_ids = torch.zeros(max_rows, dtype=torch.int64, device=device)
        padded_values = torch.zeros(max_rows, self.embedding_dim, dtype=torch.float32, device=device)
        padded_ids[: ids.numel()] = ids.to(device)
        padded_values[: values.shape[0]] = values.to(device)
        gathered_ids = [torch.empty_like(padded_ids) for _ in counts]
        gathered_values = [torch.empty_like(padded_values) for _ in counts]
        dist.all_gather(gathered_ids, padded_ids, group=self._replica_group)
        dist.all_gather(gathered_values, padded_values, group=self._replica_group)
        ids_parts = [part[:count].cpu() for part, count in zip(gathered_ids, counts) if count]
        value_parts = [part[:count].cpu() for part, count in zip(gathered_values, counts) if count]
        self._pending_sparse_grad = torch.sparse_coo_tensor(
            torch.cat(ids_parts).unsqueeze(0),
            torch.cat(value_parts),
            self.weight.shape,
            dtype=torch.float32,
        ).coalesce()

    def _checkpoint_suffix(self):
        if self.mesh is None:
            return ""
        return f".ep_shard_{self.mesh.get_local_rank():05d}_of_{self.mesh.size():05d}"

    def _engram_share_key(self, mesh):
        """[1107 P0] 进程内共享表的身份；任一维度不同都不共享，自动退回旧行为。"""
        return (
            type(self).__name__,
            int(self.layer_id),
            int(self.logical_num_embeddings),
            int(self.local_rows),
            int(self.embedding_dim),
            str(self.weight.dtype),
            int(mesh.get_local_rank()),
            int(mesh.size()),
            bool(self.pin_memory),
        )

    def _init_buffer(self):
        buffer_type = self._elastic_buffer_type()
        storage_bytes = buffer_type.get_engram_storage_size_hint(self.local_rows, self.embedding_dim, self.weight.dtype)
        self._buffer = buffer_type(
            _dedicated_engram_group(self.mesh.get_group(), self.layer_id),
            num_cpu_bytes=storage_bytes,
            num_max_tokens_per_rank=self.num_max_tokens_per_rank,
            with_grad=True,
        )
        self._buffer_handle = _BufferHandle(self._buffer)
        self._register_storage()

    def _register_storage(self):
        storage = self.weight.detach()
        self._buffer.engram_write(storage)
        self._storage_registered = getattr(self._buffer, "_engram_storage_ref", None) is storage

    def _check_lookup_inputs(self, indices):
        if self.mesh is None or self.weight.is_meta:
            raise RuntimeError("Host Engram must be EP-sharded by FSDPTurbo before forward.")
        request_count = indices.numel()
        if request_count > self.num_max_tokens_per_rank:
            raise ValueError(f"Engram lookup has {request_count} rows but capacity is {self.num_max_tokens_per_rank}.")

    def forward(self, indices):
        self._check_lookup_inputs(indices)
        if not self._storage_registered:
            if torch.compiler.is_compiling():
                raise RuntimeError(
                    "Compiled Host Engram requires CANN direct storage registration; "
                    "this operator package needs a per-forward engram_write."
                )
            self._register_storage()
        fetched = _HostFetch.apply(
            self.weight,
            indices.reshape(-1),
            self._buffer_handle,
            self._table_handle,
            self._grad_keepalive,
        )
        return fetched.reshape(*indices.shape, self.embedding_dim)

    def accumulate_sparse_gradient(self, local_ids: torch.Tensor, grad_rows: torch.Tensor) -> None:
        """Buffer one backward's sparse gradient on its accelerator tensors.

        The D2H copies, bounds checks and sparse coalescing are deferred to the
        optimizer/clip consumers so the backward main stream is not stalled
        waiting for host synchronization. Parts replay in arrival order,
        preserving the eager coalescing order and therefore the float32
        reduction result bit for bit.
        """
        self._deferred_sparse_parts.append((local_ids.reshape(-1), grad_rows.reshape(-1, self.embedding_dim)))

    def _materialize_pending_sparse_grad(self) -> torch.Tensor | None:
        """Replay buffered parts through the original eager coalescing path."""
        for local_ids, grad_rows in self._deferred_sparse_parts:
            ids = local_ids.to(device="cpu", dtype=torch.int64)
            values = grad_rows.to(device="cpu", dtype=torch.float32)
            if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= self.local_rows):
                raise IndexError("EngramFetchGrad returned a row outside the owner-local shard.")
            gradient = torch.sparse_coo_tensor(
                ids.unsqueeze(0),
                values,
                self.weight.shape,
                dtype=torch.float32,
                check_invariants=False,
            ).coalesce()
            self._pending_sparse_grad = (
                gradient if self._pending_sparse_grad is None else (self._pending_sparse_grad + gradient).coalesce()
            )
        self._deferred_sparse_parts.clear()
        return self._pending_sparse_grad

    def pending_sparse_grad(self) -> torch.Tensor | None:
        """Return the coalesced sparse gradient, materializing buffered parts.

        Returns ``None`` when no backward accumulated rows for this table.
        """
        return self._materialize_pending_sparse_grad()

    def scale_pending_sparse_grad(self, scale: float) -> None:
        """Materialize and multiply the pending sparse gradient by ``scale``."""
        gradient = self._materialize_pending_sparse_grad()
        if gradient is None:
            return
        self._pending_sparse_grad = torch.sparse_coo_tensor(
            gradient.indices(),
            gradient.values() * scale,
            gradient.shape,
            check_invariants=False,
        ).coalesce()

    def clear_sparse_gradient(self) -> None:
        """Drop buffered and materialized gradients and parameter grads."""
        self._pending_sparse_grad = None
        self._deferred_sparse_parts.clear()
        self.weight.grad = None
        self._grad_keepalive.grad = None

    def mark_sparse_step_complete(self) -> None:
        """Discard the step's sparse gradient after the sparse optimizer ran."""
        self._pending_sparse_grad = None
        self._deferred_sparse_parts.clear()

    @staticmethod
    def custom_clip_grad_norm(
        model: torch.nn.Module,
        engram_tables: list,
        max_norm: float,
        norm_type: int | float,
        group: dist.ProcessGroup | None,
    ) -> float:
        """Clip dense and pending Host Engram gradients by one global norm."""
        from fsdp_turbo.training.clip_grads import _to_local_if_dtensor, compute_grad_norm

        if norm_type != 2.0:
            raise NotImplementedError("Host Engram currently supports global 2-norm clipping only.")
        for table in sorted(engram_tables, key=lambda item: item.layer_id):
            table.reduce_sparse_gradient_across_replicas()

        if hasattr(model, "clip_grad_norm_"):
            dense_norm = model.clip_grad_norm_(float("inf"), norm_type)
        else:
            dense_parameters = [
                parameter for parameter in model.parameters() if not getattr(parameter, "_engram_host_offload", False)
            ]
            dense_norm = torch.tensor(compute_grad_norm(dense_parameters, norm_type, group=group))
        if not isinstance(dense_norm, torch.Tensor):
            dense_norm = torch.tensor(dense_norm)

        # FSDP may return a CPU scalar while its process group requires an
        # accelerator tensor. The keepalive tensor follows the Engram mesh.
        collective_device = (
            engram_tables[0]._grad_keepalive.device if engram_tables[0].mesh is not None else dense_norm.device
        )
        dense_norm = dense_norm.detach().to(device=collective_device, dtype=torch.float32)
        sparse_squared_norm = torch.zeros((), dtype=torch.float32, device=collective_device)
        for table in engram_tables:
            pending_gradient = table.pending_sparse_grad()
            if pending_gradient is not None:
                sparse_squared_norm += pending_gradient.values().float().square().sum().to(sparse_squared_norm.device)
        if engram_tables[0].mesh is not None:
            dist.all_reduce(sparse_squared_norm, group=engram_tables[0].mesh.get_group())

        total_norm = torch.sqrt(dense_norm.square() + sparse_squared_norm)
        clip_coefficient = min(float(max_norm / (total_norm + 1e-6)), 1.0)
        if clip_coefficient < 1.0:
            if hasattr(model, "clip_grad_norm_"):
                model.clip_grad_norm_(float(dense_norm) * clip_coefficient, norm_type)
            else:
                for parameter in dense_parameters:
                    if parameter.grad is not None:
                        _to_local_if_dtensor(parameter.grad).detach().mul_(clip_coefficient)
            for table in engram_tables:
                table.scale_pending_sparse_grad(clip_coefficient)
        return float(total_norm)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        suffix = self._checkpoint_suffix()
        if suffix and prefix + "weight" in destination:
            destination[prefix + "weight" + suffix] = destination.pop(prefix + "weight")

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        suffix = self._checkpoint_suffix()
        shard_key = prefix + "weight" + suffix
        if suffix and shard_key in state_dict:
            state_dict[prefix + "weight"] = state_dict.pop(shard_key)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if self._buffer is not None:
            self._register_storage()


class _TorchHostFetch(torch.autograd.Function):
    """EP-routed CPU lookup using only PyTorch collectives and copies."""

    @staticmethod
    def forward(ctx, weight, row_ids, table, keepalive):
        _t0 = _time.perf_counter()
        # [1106 opt] 重算复用：checkpoint 重算传入的是同一个 row_ids 张量对象，
        # 表 frozen ⇒ 结果逐位相同，直接返回缓存，跳过整套 unique/a2a/gather。
        if _ENGRAM_REUSE:
            _c = table._reuse_cache
            # [1106 opt] 重算时 row_ids 是**同值的新张量**（对象与 data_ptr 都会变），
            # 所以按内容比较：numel + shape + torch.equal。
            if (
                _c is not None
                and _c[0] == row_ids.numel()
                and _c[1].shape == row_ids.shape
                and torch.equal(_c[1], row_ids)
            ):
                table._reuse_hits += 1
                return _c[2]
        _rows = row_ids.numel()
        flat_ids = row_ids.reshape(-1)
        if flat_ids.numel():
            invalid_ids = ((flat_ids < 0) | (flat_ids >= table.logical_num_embeddings)).any()
            if bool(invalid_ids):
                raise IndexError(f"Engram row IDs must be in [0, {table.logical_num_embeddings}).")

        unique_ids, inverse = torch.unique(flat_ids, return_inverse=True)
        owners = torch.div(unique_ids, table.local_rows, rounding_mode="floor")
        order = torch.argsort(owners)
        send_ids = unique_ids[order]
        send_counts = torch.bincount(owners, minlength=table.mesh.size())
        recv_counts = torch.empty_like(send_counts)
        group = table.mesh.get_group()
        _probe_sync(row_ids.device)
        _t1 = _time.perf_counter()
        dist.all_to_all_single(recv_counts, send_counts, group=group)
        _probe_sync(row_ids.device)
        _t2 = _time.perf_counter()
        # Materialize both count vectors with one D2H synchronization. These
        # lists are reused by every collective in forward and backward.
        split_values = torch.cat((send_counts, recv_counts)).to(device="cpu")
        split_values = split_values.numpy().tolist()
        _t3 = _time.perf_counter()
        mesh_size = table.mesh.size()
        send_sizes = split_values[:mesh_size]
        recv_sizes = split_values[mesh_size:]
        recv_ids = torch.empty(sum(recv_sizes), device=row_ids.device, dtype=row_ids.dtype)
        dist.all_to_all_single(
            recv_ids,
            send_ids,
            output_split_sizes=recv_sizes,
            input_split_sizes=send_sizes,
            group=group,
        )
        _probe_sync(row_ids.device)
        _t4 = _time.perf_counter()

        local_ids = (recv_ids - table.row_start).to(device="cpu", dtype=torch.long)
        # [1106 probe] 单独计时：pinned 主机分配本身（rtMallocHost）与 CPU gather 分开，
        # 用于判定 update_actor 的停顿是否落在驱动 pinned 分配器上。
        _t_alloc0 = _time.perf_counter()
        n_rows = int(local_ids.numel())
        values_cpu = None
        _slot = None
        if _ENGRAM_HOST_BUF and table.pin_memory and weight.is_pinned():
            _slot = _host_buf_slot(table.layer_id, n_rows, table.embedding_dim, weight.dtype)
            if _slot is not None:
                _ev = _slot.get("event")
                if _ev == "unsafe":
                    # 上一轮拿不到 event：本轮回退同步拷贝，保证不会覆盖在途数据
                    _slot = None
                elif _ev is not None:
                    try:
                        _ev.synchronize()      # 只在真的还没拷完时才等
                    except Exception:
                        _slot = None
                if _slot is not None:
                    values_cpu = _slot["buf"][:n_rows]
        _t_alloc1 = _time.perf_counter()
        _t_g0 = _time.perf_counter()
        if values_cpu is None:
            if table.pin_memory and weight.is_pinned():
                # 原路径：每次 fetch 都 rtMallocHost（云道实测单次 16.99 s）
                values_cpu = torch.empty(
                    n_rows,
                    table.embedding_dim,
                    dtype=weight.dtype,
                    device="cpu",
                    pin_memory=True,
                )
            else:
                values_cpu = torch.empty(n_rows, table.embedding_dim, dtype=weight.dtype, device="cpu")
        _t_g1 = _time.perf_counter()
        torch.index_select(weight.detach(), 0, local_ids, out=values_cpu)
        _t5 = _time.perf_counter()
        # 复用模式下如果拿不到 event，就退成同步 H2D（安全，代价是不重叠）
        _nb = table.pin_memory
        if _slot is not None and _slot.get("event") is None:
            _nb = False
        values = values_cpu.to(device=row_ids.device, non_blocking=_nb)
        if _slot is not None:
            _host_buf_release_event(_slot)
        _probe_sync(row_ids.device)
        _t6 = _time.perf_counter()
        selected_ordered = values.new_empty((sum(send_sizes), table.embedding_dim))
        dist.all_to_all_single(
            selected_ordered,
            values,
            output_split_sizes=send_sizes,
            input_split_sizes=recv_sizes,
            group=group,
        )
        selected = selected_ordered[torch.argsort(order)]
        _probe_sync(row_ids.device)
        _t7 = _time.perf_counter()

        ctx.table = table
        ctx.send_sizes = send_sizes
        ctx.recv_sizes = recv_sizes
        ctx.save_for_backward(inverse, order, recv_ids)
        if _ENGRAM_PROBE:
            _ms = lambda a, b: round((b - a) * 1000, 2)
            _probe_emit(
                "fwd",
                layer=table.layer_id,
                rows=_rows,
                uniq=int(unique_ids.numel()),
                send=sum(send_sizes),
                recv=sum(recv_sizes),
                ep=mesh_size,
                pinned=bool(table.pin_memory and weight.is_pinned()),
                local_rows=table.local_rows,
                t_uniq_ms=_ms(_t0, _t1),
                t_a2a_cnt_ms=_ms(_t1, _t2),
                t_d2h_list_ms=_ms(_t2, _t3),
                t_a2a_ids_ms=_ms(_t3, _t4),
                # [1106 P0-C2] 把原来笼统的 t_alloc_ms 拆成三段，才能判定那 17 s
                # 到底在「等上一跳 H2D」「rtMallocHost」「纯主机 gather」中的哪一段。
                t_buf_wait_ms=_ms(_t_alloc0, _t_alloc1),
                t_buf_alloc_ms=_ms(_t_g0, _t_g1),
                t_gather_ms=_ms(_t_g1, _t5),
                buf=("reuse" if _slot is not None else ("alloc" if (table.pin_memory and weight.is_pinned()) else "pageable")),
                t_cpu_gather_ms=_ms(_t4, _t5),
                t_h2d_ms=_ms(_t5, _t6),
                t_a2a_val_ms=_ms(_t6, _t7),
                total_ms=_ms(_t0, _t7),
            )
        _out = selected[inverse]
        if _ENGRAM_REUSE:
            # [1106 opt] 只保留最近一次；持有 row_ids 的引用可防止 data_ptr 被复用后误命中。
            table._reuse_cache = (row_ids.numel(), row_ids.detach(), _out)
        return _out

    @staticmethod
    def backward(ctx, grad_output):
        _b0 = _time.perf_counter()
        inverse, order, recv_ids = ctx.saved_tensors
        table = ctx.table
        grad_unique = grad_output.new_zeros((order.numel(), table.embedding_dim))
        grad_unique.index_add_(0, inverse, grad_output.reshape(-1, table.embedding_dim))
        grad_ordered = grad_unique[order]
        owner_grads = grad_output.new_empty((sum(ctx.recv_sizes), table.embedding_dim))
        _probe_sync(grad_output.device)
        _b1 = _time.perf_counter()
        dist.all_to_all_single(
            owner_grads,
            grad_ordered,
            output_split_sizes=ctx.recv_sizes,
            input_split_sizes=ctx.send_sizes,
            group=table.mesh.get_group(),
        )
        _probe_sync(grad_output.device)
        _b2 = _time.perf_counter()
        table.accumulate_sparse_gradient(
            recv_ids - table.row_start,
            owner_grads,
        )
        _b3 = _time.perf_counter()
        if _ENGRAM_PROBE:
            _ms = lambda a, b: round((b - a) * 1000, 2)
            _probe_emit(
                "bwd",
                layer=table.layer_id,
                grad_rows=int(order.numel()),
                send=sum(ctx.send_sizes),
                recv=sum(ctx.recv_sizes),
                ep=table.mesh.size(),
                t_prep_ms=_ms(_b0, _b1),
                t_a2a_grad_ms=_ms(_b1, _b2),
                t_accum_ms=_ms(_b2, _b3),
                total_ms=_ms(_b0, _b3),
            )
        return None, None, None, grad_output.new_zeros(())


class TorchHostOffloadEngram(HostOffloadEngram):
    """CPU BF16 Engram table routed over EP without ElasticBuffer."""

    requires_cann_alignment = False
    # [1107 P0] 只有这一实现允许 actor/ref 共用表：它的 _init_buffer/_register_storage
    # 都是空操作；ElasticBuffer 实现每层要建独立 HCCL 通信域，共享同一 storage 的
    # 语义未验证，明确排除。
    supports_table_sharing = True

    def _init_buffer(self):
        # Lookups are explicitly staged through CPU and the existing EP group.
        return None

    def _register_storage(self):
        return None

    @torch.compiler.disable
    def forward(self, indices):
        self._check_lookup_inputs(indices)
        fetched = _TorchHostFetch.apply(
            self.weight,
            indices.reshape(-1),
            self,
            self._grad_keepalive,
        )
        return fetched.reshape(*indices.shape, self.embedding_dim)


def host_engram_tables(model):
    return [module for module in model.modules() if getattr(module, "uses_host_offload", False)]



__all__ = [
    "HostOffloadEngram",
    "TorchHostOffloadEngram",
    "host_engram_tables",
]
