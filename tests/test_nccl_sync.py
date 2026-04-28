"""
tests/test_nccl_sync.py — bucket pack/unpack + gloo broadcast end-to-end.

Three layers, each independently runnable:

  1. ``plan_buckets`` produces well-formed plans that cover all tensors
     and respect the bucket size limit. Pure CPU, no Ray.

  2. ``pack_bucket`` + ``unpack_bucket`` round-trip preserves dtype, shape,
     and bit-exact values. Pure CPU, no Ray.

  3. End-to-end: spawn 2 Ray actors on a local cluster, init a gloo
     collective group between them, sender packs+broadcasts a fake
     state_dict, receiver gets the same dict back. Tests that the actor
     boundary doesn't drop anything and that the gloo backend works.

Why gloo and not nccl: the test must run on CPU (no GPU available in CI).
The on-the-wire protocol is identical between gloo and nccl — gloo just
uses TCP instead of RDMA — so a passing gloo test is strong evidence
that the nccl path will also work.
"""
from __future__ import annotations

import sys

import pytest

torch = pytest.importorskip("torch")
ray = pytest.importorskip("ray")
from ray import cloudpickle  # noqa: E402

from viberl.distributed._nccl_sync import (  # noqa: E402
    BucketPlan,
    pack_bucket,
    plan_buckets,
    receive_state_dict,
    send_state_dict,
    unpack_bucket,
)

cloudpickle.register_pickle_by_value(sys.modules[__name__])


# ---------------------------------------------------------------------------
# 1. plan_buckets — covers, doesn't overflow, raises on too-big tensors
# ---------------------------------------------------------------------------

def test_plan_buckets_covers_all_tensors() -> None:
    sd = {
        "a": torch.zeros(100, dtype=torch.float32),    # 400 bytes
        "b": torch.zeros(50, dtype=torch.float16),     # 100 bytes
        "c": torch.zeros((10, 10), dtype=torch.bfloat16),  # 200 bytes
    }
    plans = plan_buckets(sd.items(), bucket_bytes=1000)
    # All tensor names appear exactly once across plans.
    names_in_plans = [e.name for p in plans for e in p.entries]
    assert sorted(names_in_plans) == sorted(sd.keys())
    # Total bytes ≥ payload (≥, because of alignment padding between
    # entries). Also bounded by num_tensors × 8 of overhead.
    payload = 400 + 100 + 200
    total = sum(p.total_bytes for p in plans)
    assert payload <= total <= payload + len(sd) * 8


def test_plan_buckets_respects_size_limit() -> None:
    sd = {f"t{i}": torch.zeros(100, dtype=torch.float32) for i in range(5)}
    # 5 tensors × 400 bytes; bucket = 800 → should fit 2 per bucket.
    plans = plan_buckets(sd.items(), bucket_bytes=800)
    for plan in plans:
        assert plan.total_bytes <= 800, f"bucket {plan.bucket_index} overflows: {plan.total_bytes}"
    assert len(plans) == 3  # ⌈5/2⌉ = 3


def test_plan_buckets_raises_on_oversized_tensor() -> None:
    sd = {"big": torch.zeros(1000, dtype=torch.float32)}  # 4000 bytes
    from viberl.core.errors import InferenceServerError
    with pytest.raises(InferenceServerError, match="exceeds bucket_bytes"):
        plan_buckets(sd.items(), bucket_bytes=2000)


def test_plan_buckets_rejects_nonpositive_bucket() -> None:
    from viberl.core.errors import InferenceServerError
    with pytest.raises(InferenceServerError, match="must be positive"):
        plan_buckets([("x", torch.zeros(1))], bucket_bytes=0)


# ---------------------------------------------------------------------------
# 2. pack_bucket / unpack_bucket round-trip
# ---------------------------------------------------------------------------

def test_pack_unpack_round_trip_bit_exact() -> None:
    """The byte layout is the contract — packing then unpacking must give
    bit-exact reconstruction across multiple dtypes and shapes."""
    sd = {
        "fp32_vec": torch.randn(50, dtype=torch.float32),
        "bf16_mat": torch.randn(7, 11, dtype=torch.bfloat16),
        "i64_scalar": torch.tensor([42, -3, 7], dtype=torch.int64),
        "fp16_3d": torch.randn(2, 3, 4, dtype=torch.float16),
    }
    plans = plan_buckets(sd.items(), bucket_bytes=10_000)
    # Single bucket here (small total).
    assert len(plans) == 1
    plan = plans[0]

    buf = pack_bucket(sd, plan, device="cpu")
    out = unpack_bucket(buf, plan)

    assert set(out.keys()) == set(sd.keys())
    for name, original in sd.items():
        recovered = out[name]
        assert recovered.dtype == original.dtype, name
        assert tuple(recovered.shape) == tuple(original.shape), name
        # Bit-exact: integer-equal byte payload, regardless of dtype's
        # numeric representation (this catches dtype/shape decode bugs
        # even with non-finite values).
        assert torch.equal(
            recovered.view(-1).view(torch.uint8),
            original.view(-1).view(torch.uint8),
        ), name


def test_pack_unpack_multi_bucket_round_trip() -> None:
    """Same round-trip, but the plan splits into multiple buckets."""
    sd = {f"t{i}": torch.randn(50, dtype=torch.float32) for i in range(5)}  # 200 bytes each
    plans = plan_buckets(sd.items(), bucket_bytes=400)  # 2 per bucket → 3 buckets
    assert len(plans) == 3

    out: dict[str, torch.Tensor] = {}
    for plan in plans:
        buf = pack_bucket(sd, plan, device="cpu")
        for name, view_t in unpack_bucket(buf, plan).items():
            out[name] = view_t.clone()

    for name, original in sd.items():
        assert torch.allclose(out[name], original), name


# ---------------------------------------------------------------------------
# 3. End-to-end via gloo on a local Ray cluster
# ---------------------------------------------------------------------------

@ray.remote
class _SyncProbe:
    """Test actor: joins a collective group, then either sends or receives
    a state_dict via the bucketed broadcast loop."""

    def init_group(self, rank: int, world_size: int, group_name: str) -> int:
        from viberl.distributed._collective import init_collective_group
        init_collective_group(rank, world_size, group_name, backend="gloo")
        return rank

    def do_send(self, state_dict_bytes: dict, plans: list[BucketPlan], group_name: str) -> None:
        # state_dict_bytes is a dict[name, (dtype_name, shape, raw_bytes)].
        # We rebuild tensors here on the actor side because Ray serializes
        # tensors in a way that may not preserve dtype byte-exactly across
        # processes; using raw bytes makes the test transport-agnostic.
        sd = _rebuild_state_dict(state_dict_bytes)
        send_state_dict(sd, plans, group_name, device="cpu")

    def do_recv(self, plans: list[BucketPlan], group_name: str) -> dict:
        out = receive_state_dict(plans, group_name, device="cpu")
        # Return as raw bytes for bit-exact comparison on the driver side.
        return {
            name: (str(t.dtype).removeprefix("torch."), tuple(t.shape), t.view(-1).view(torch.uint8).tolist())
            for name, t in out.items()
        }


def _state_dict_to_bytes(sd: dict[str, torch.Tensor]) -> dict:
    return {
        name: (str(t.dtype).removeprefix("torch."), tuple(t.shape), t.contiguous().view(-1).view(torch.uint8).tolist())
        for name, t in sd.items()
    }


def _rebuild_state_dict(d: dict) -> dict[str, torch.Tensor]:
    out = {}
    for name, (dtype_name, shape, byte_list) in d.items():
        dtype = getattr(torch, dtype_name)
        buf = torch.tensor(byte_list, dtype=torch.uint8)
        out[name] = buf.view(dtype).view(shape).clone()
    return out


@pytest.fixture(scope="module")
def gloo_cluster():
    """Local 4-CPU cluster. The conftest already pins
    RAY_ENABLE_UV_RUN_RUNTIME_ENV=0; nothing else needed."""
    ray.init(
        num_cpus=4,
        ignore_reinit_error=True,
        log_to_driver=False,
        include_dashboard=False,
        configure_logging=False,
    )
    yield
    ray.shutdown()


def test_two_actor_broadcast_round_trip_via_gloo(gloo_cluster) -> None:
    """Spawn two actors, run a real broadcast, verify receiver gets bit-
    exact bytes the sender packed.

    Catches: collective group init issues, dispatch ordering bugs,
    bucket layout mismatch between sender and receiver, dtype-name
    decode errors crossing the actor boundary."""
    sender = _SyncProbe.remote()
    receiver = _SyncProbe.remote()
    group_name = "test_two_actor_round_trip"

    ray.get([
        sender.init_group.remote(0, 2, group_name),
        receiver.init_group.remote(1, 2, group_name),
    ])

    sd = {
        "alpha": torch.randn(64, dtype=torch.float32),
        "beta": torch.randn(8, 12, dtype=torch.bfloat16),
        "gamma": torch.tensor(list(range(20)), dtype=torch.int32),
    }
    plans = plan_buckets(sd.items(), bucket_bytes=400)
    assert len(plans) >= 2  # exercise multi-bucket path

    # CRITICAL: dispatch BOTH .remote() calls before ray.get, otherwise
    # rank 0's broadcast blocks waiting for rank 1 that hasn't started.
    # See the lesson learned during V2 verification.
    send_ref = sender.do_send.remote(_state_dict_to_bytes(sd), plans, group_name)
    recv_ref = receiver.do_recv.remote(plans, group_name)
    _, recv_dict = ray.get([send_ref, recv_ref])

    # Compare bit-exactly.
    expected = _state_dict_to_bytes(sd)
    assert set(recv_dict.keys()) == set(expected.keys())
    for name in expected:
        assert recv_dict[name] == expected[name], (
            f"{name}: receiver bytes != sender bytes; broadcast corrupted "
            f"this tensor"
        )
