"""
viberl.distributed._nccl_sync — bucketed broadcast of a state_dict via Ray collective.

Topology (one collective group per training run):

                       weight-sync collective group
    ┌───────────────────┬───────────────────┬───────────────────┐
    │   trainer rank 0  │ rollout actor #1  │ rollout actor #N  │
    │   (sender)        │ (receiver, rank 1)│ (receiver, rank N)│
    └───────────────────┴───────────────────┴───────────────────┘

Per weight sync (one call site, one ``broadcast_state_dict``):

  1. **Plan**: trainer side iterates ``state_dict.items()`` and groups
     tensors into buckets of ≤ ``bucket_bytes`` total bytes. The plan is
     a list of ``BucketPlan`` objects (pure Python, picklable). The driver
     fetches the plan once via Ray and forwards it to all receivers.

  2. **Pack + broadcast** (per bucket, sequentially):
        sender:    pack tensors into a uint8 cuda buffer of exact size,
                   then ``collective.broadcast(buf, src_rank=0, group)``
        receiver:  allocate same-size uint8 buffer,
                   ``collective.broadcast(buf, src_rank=0, group)``,
                   then slice tensors out of the buffer via the plan.

  3. **Apply**: receiver hands the reconstructed dict to the existing
     ``InferenceServer._apply_colocated_state_dict`` path, which already
     handles vLLM TP > 1 sharding internally — no special handling here
     for tensor-parallel.

Invariants:

  N1. The bucket plan is the contract. Sender and receiver MUST loop the
      buckets in the same order; any divergence corrupts the broadcast.
  N2. Each bucket's byte buffer is sized exactly to its packed payload.
      No padding — the metadata's last (offset + nbytes) equals
      ``bucket.total_bytes``.
  N3. Tensors are packed in ``state_dict.items()`` insertion order, NOT
      sorted. PyTorch state_dict order is stable across calls within a
      run, so this is enough; cross-run reproducibility is not required.
  N4. Single-bucket tensor too large to fit: raise; do NOT silently grow
      the bucket. The user can raise ``nccl_bucket_bytes``.
  N5. Sender + receiver must call ``broadcast`` for the SAME bucket index
      at the SAME time — Ray's collective is sync. The driver enforces
      this by dispatching all ``.remote(...)`` calls first, then waiting
      via ``ray.get``.

Why we don't double-buffer (cf. verl's ``nccl_checkpoint_engine``): the
overlap of broadcast(N) with pack(N+1) saves ~30% wall time but adds an
asyncio executor + a swap-buffer state machine. Phase B-1 trades that
speed for ~80 fewer lines and an obviously-correct sequential loop. Add
double-buffering when a real run shows weight sync is the bottleneck
(measure first).

Used by: viberl.distributed._actors (sender/receiver method bodies).
Uses: torch, viberl.distributed._collective.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch

from viberl.core.errors import InferenceServerError


# ---------------------------------------------------------------------------
# Plan: the contract between sender and receiver
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _TensorEntry:
    """One tensor's location in a bucket buffer.

    `offset` and `nbytes` index into the bucket's flat uint8 buffer.
    `dtype` and `shape` describe how to reconstruct the tensor on the
    receiver side via ``buf[offset:offset+nbytes].view(dtype).view(shape)``.
    """
    name: str
    offset: int   # in bytes within the bucket
    nbytes: int   # tensor's total byte size
    dtype: str    # torch dtype name, e.g. "bfloat16" — picklable across versions
    shape: tuple[int, ...]


@dataclass(frozen=True)
class BucketPlan:
    """Description of one bucket's payload. Picklable, sent over Ray."""
    bucket_index: int
    total_bytes: int            # == sum(e.nbytes for e in entries)
    entries: tuple[_TensorEntry, ...]


def _torch_dtype_from_name(name: str) -> torch.dtype:
    # Picklable dtype names round-trip through torch.<name>; safer than
    # pickling the dtype object itself across versions.
    dt = getattr(torch, name, None)
    if not isinstance(dt, torch.dtype):
        raise InferenceServerError(
            f"_nccl_sync: unknown torch dtype name {name!r}. The plan was "
            f"produced by a torch version that names this dtype differently. "
            f"Sender and receiver must run compatible torch versions."
        )
    return dt


# All entries are placed at offsets aligned to this many bytes. 8 bytes
# covers every torch dtype we care about — int64/float64 require 8-byte
# alignment for ``view(dtype)``; smaller dtypes only need ≤ 4 and a
# multiple of 8 also satisfies them. The padding cost per tensor is at
# most ALIGN-1 = 7 bytes, negligible vs. typical multi-MB tensors.
_ALIGN = 8


def _aligned(offset: int, align: int = _ALIGN) -> int:
    return (offset + align - 1) // align * align


def plan_buckets(
    named_tensors: Iterable[tuple[str, torch.Tensor]],
    bucket_bytes: int,
) -> list[BucketPlan]:
    """Group tensors into buckets ≤ ``bucket_bytes`` each.

    The returned plan is the layout BOTH sender and receiver use. Make
    this call only on the sender; ship the result to receivers via Ray.

    Order is preserved — the i-th tensor in ``named_tensors`` lands in
    the (lexicographically) earliest bucket that has room. Within a
    bucket, entries are stored in arrival order (Invariant N3).

    Each entry's ``offset`` is rounded up to the next ``_ALIGN``-byte
    boundary so that ``buf[offset:].view(dtype)`` is well-defined for any
    dtype (int64 in particular requires 8-byte alignment).
    """
    if bucket_bytes <= 0:
        raise InferenceServerError(
            f"plan_buckets: bucket_bytes={bucket_bytes} must be positive. "
            f"A reasonable production default is 1 GB (1_073_741_824)."
        )
    plans: list[BucketPlan] = []
    cur_entries: list[_TensorEntry] = []
    cur_bytes = 0
    for name, t in named_tensors:
        nbytes = t.element_size() * t.numel()
        # If a single tensor doesn't even fit alone in an empty aligned
        # bucket, we can't help — bail with a clear hint.
        if _aligned(0) + nbytes > bucket_bytes:
            raise InferenceServerError(
                f"plan_buckets: tensor {name!r} ({tuple(t.shape)}, "
                f"{t.dtype}) needs {nbytes} bytes, exceeds bucket_bytes="
                f"{bucket_bytes}. Increase nccl_bucket_bytes in your "
                f"RayConfig (single tensors must fit in one bucket; we "
                f"don't split tensors across buckets — invariant N4)."
            )
        offset = _aligned(cur_bytes)
        # If aligning + adding this tensor would overflow the bucket,
        # flush the current bucket and start a fresh one.
        if offset + nbytes > bucket_bytes and cur_entries:
            plans.append(BucketPlan(
                bucket_index=len(plans),
                total_bytes=cur_bytes,
                entries=tuple(cur_entries),
            ))
            cur_entries = []
            cur_bytes = 0
            offset = 0
        cur_entries.append(_TensorEntry(
            name=name,
            offset=offset,
            nbytes=nbytes,
            dtype=str(t.dtype).removeprefix("torch."),
            shape=tuple(t.shape),
        ))
        cur_bytes = offset + nbytes
    if cur_entries:
        plans.append(BucketPlan(
            bucket_index=len(plans),
            total_bytes=cur_bytes,
            entries=tuple(cur_entries),
        ))
    return plans


# ---------------------------------------------------------------------------
# Pack / unpack (no collective calls — pure tensor copies)
# ---------------------------------------------------------------------------

def pack_bucket(
    state_dict: dict[str, torch.Tensor],
    plan: BucketPlan,
    device: torch.device | str,
) -> torch.Tensor:
    """Allocate a uint8 buffer on ``device`` and copy each tensor's bytes
    into it at the offset the plan specifies. Returns the buffer."""
    buf = torch.empty(plan.total_bytes, dtype=torch.uint8, device=device)
    for entry in plan.entries:
        t = state_dict[entry.name]
        # ``view(-1)`` flattens; ``.view(uint8)`` reinterprets as bytes.
        # Requires contiguous — make a contiguous copy if needed.
        if not t.is_contiguous():
            t = t.contiguous()
        # Move to device if necessary (state_dict from FSDP-gather may be CPU).
        if t.device != torch.device(device):
            t = t.to(device, non_blocking=True)
        flat_bytes = t.view(-1).view(torch.uint8)
        if flat_bytes.numel() != entry.nbytes:
            raise InferenceServerError(
                f"pack_bucket: tensor {entry.name!r} packed size "
                f"{flat_bytes.numel()} != plan size {entry.nbytes}. The "
                f"sender's state_dict differs from the plan it produced "
                f"— the model changed shape mid-flight (very unusual)."
            )
        buf[entry.offset : entry.offset + entry.nbytes].copy_(flat_bytes)
    return buf


def unpack_bucket(
    buf: torch.Tensor,
    plan: BucketPlan,
) -> dict[str, torch.Tensor]:
    """Slice the byte buffer back into named tensors using the plan.

    The returned tensors are VIEWS into ``buf`` — they share storage with
    it. Caller must ``.clone()`` (or hand them to vLLM's load_weights
    which copies into the engine's buffers) before reusing ``buf``.
    """
    out: dict[str, torch.Tensor] = {}
    for entry in plan.entries:
        sl = buf[entry.offset : entry.offset + entry.nbytes]
        dtype = _torch_dtype_from_name(entry.dtype)
        out[entry.name] = sl.view(dtype).view(entry.shape)
    return out


# ---------------------------------------------------------------------------
# Send / receive (the only place collective.broadcast appears)
# ---------------------------------------------------------------------------

def send_state_dict(
    state_dict: dict[str, torch.Tensor],
    plans: list[BucketPlan],
    group_name: str,
    device: torch.device | str,
) -> None:
    """Trainer-side loop. For each plan, pack and broadcast.

    Must be called concurrently with one ``receive_state_dict`` per other
    rank in the group (Invariant N5). The driver dispatches all
    ``.remote(...)`` calls before ``ray.get`` to satisfy this.
    """
    from ray.util.collective import collective
    for plan in plans:
        buf = pack_bucket(state_dict, plan, device=device)
        collective.broadcast(buf, src_rank=0, group_name=group_name)


def receive_state_dict(
    plans: list[BucketPlan],
    group_name: str,
    device: torch.device | str,
) -> dict[str, torch.Tensor]:
    """Receiver-side loop. For each plan, allocate buffer, recv, slice.

    Returns a dict mapping tensor names to *clone*d tensors (so the
    caller can keep them past the next bucket — see ``unpack_bucket``).
    """
    from ray.util.collective import collective
    out: dict[str, torch.Tensor] = {}
    for plan in plans:
        buf = torch.empty(plan.total_bytes, dtype=torch.uint8, device=device)
        collective.broadcast(buf, src_rank=0, group_name=group_name)
        # Slice + clone so the per-bucket buffer can be GC'd safely.
        for name, view_tensor in unpack_bucket(buf, plan).items():
            out[name] = view_tensor.clone()
    return out
