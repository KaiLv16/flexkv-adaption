"""Unit tests for batched store_kv_batch_with_result, coalesced slot signatures, follower skip, and skip_cp barrier."""

from __future__ import annotations

import queue
import sys
import threading
import time
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest


def _ensure_stub_modules():
    """Install minimal stubs only when torch/nvtx/flexkv.c_ext cannot be imported."""
    try:
        import torch  # noqa: F401
    except (ImportError, OSError):
        torch_mod = types.ModuleType("torch")
        torch_mod.int64 = np.int64
        torch_mod.long = np.int64
        torch_mod.bool = np.bool_
        torch_mod.float32 = np.float32
        torch_mod.bfloat16 = np.uint16
        torch_mod.float16 = np.float16
        torch_mod.float8_e4m3fn = np.uint8
        torch_mod.float8_e5m2 = np.uint8
        torch_mod.int8 = np.int8
        torch_mod.uint8 = np.uint8
        torch_mod.device = object
        torch_mod.dtype = object

        class _FakeTensor:
            def __init__(self, data, device="cpu"):
                self._arr = np.asarray(data)
                self.device = SimpleNamespace(
                    type="cuda" if "cuda" in str(device) else "cpu"
                )
                self.dtype = self._arr.dtype
                self.ndim = self._arr.ndim
                self.shape = self._arr.shape
                self.bool_indexed = False

            @property
            def is_cuda(self):
                return self.device.type == "cuda"

            def numel(self):
                return int(self._arr.size)

            def __len__(self):
                return int(self._arr.shape[0])

            def __getitem__(self, key):
                if isinstance(key, slice):
                    return _FakeTensor(self._arr[key], device=self.device.type)
                arr_key = key._arr if isinstance(key, _FakeTensor) else np.asarray(key)
                if arr_key.dtype == np.bool_:
                    self.bool_indexed = True
                return _FakeTensor(self._arr[arr_key], device=self.device.type)

            def index_select(self, dim, index):
                assert dim == 0
                idx = index._arr if isinstance(index, _FakeTensor) else np.asarray(index)
                return _FakeTensor(self._arr[idx], device=self.device.type)

            def cpu(self):
                return _FakeTensor(self._arr.copy(), device="cpu")

            def numpy(self):
                return self._arr.copy()

            def tolist(self):
                return self._arr.tolist()

            def to(self, *args, **kwargs):
                return _FakeTensor(self._arr.copy(), device=self.device.type)

            def contiguous(self):
                return _FakeTensor(
                    np.ascontiguousarray(self._arr), device=self.device.type
                )

        torch_mod.Tensor = _FakeTensor
        torch_mod.tensor = lambda data, dtype=None, device="cpu": _FakeTensor(
            np.asarray(data, dtype=dtype), device=device
        )
        torch_mod.empty = lambda *shape, dtype=None, device="cpu": _FakeTensor(
            np.empty(shape, dtype=dtype or np.float32), device=device
        )
        torch_mod.cat = lambda tensors, dim=0: _FakeTensor(
            np.concatenate([t._arr for t in tensors], axis=dim),
            device=tensors[0].device.type,
        )
        torch_mod.arange = lambda *a, **kw: _FakeTensor(
            np.arange(*a, dtype=kw.get("dtype", np.int64)),
            device=kw.get("device", "cpu"),
        )
        torch_mod.from_numpy = lambda arr: _FakeTensor(arr, device="cpu")
        torch_mod.as_tensor = lambda data, dtype=None, device="cpu": _FakeTensor(
            np.asarray(data, dtype=dtype), device=device
        )
        torch_mod.distributed = SimpleNamespace(
            is_initialized=lambda: False,
            barrier=MagicMock(),
            all_reduce=MagicMock(),
            broadcast_object_list=MagicMock(),
            ReduceOp=SimpleNamespace(MIN=0, MAX=1),
        )
        torch_mod.cuda = SimpleNamespace(
            is_available=lambda: False,
            current_stream=lambda: SimpleNamespace(synchronize=lambda: None),
            synchronize=lambda *a, **kw: None,
        )
        torch_mod.__path__ = []
        mp_mod = types.ModuleType("torch.multiprocessing")
        mp_mod.__path__ = []
        red_mod = types.ModuleType("torch.multiprocessing.reductions")
        mp_mod.reductions = red_mod
        torch_mod.multiprocessing = mp_mod
        sys.modules["torch"] = torch_mod
        sys.modules["torch.distributed"] = torch_mod.distributed
        sys.modules["torch.multiprocessing"] = mp_mod
        sys.modules["torch.multiprocessing.reductions"] = red_mod

    try:
        import nvtx  # noqa: F401
    except (ImportError, OSError):
        nvtx_mod = types.ModuleType("nvtx")
        nvtx_mod.push_range = lambda *a, **kw: None
        nvtx_mod.pop_range = lambda *a, **kw: None
        nvtx_mod.start_range = lambda *a, **kw: None
        nvtx_mod.end_range = lambda *a, **kw: None
        nvtx_mod.mark = lambda *a, **kw: None
        nvtx_mod.annotate = lambda *a, **kw: (lambda fn: fn)
        sys.modules["nvtx"] = nvtx_mod

    try:
        import zmq  # noqa: F401
    except (ImportError, OSError):
        zmq_mod = types.ModuleType("zmq")
        zmq_mod.Context = object
        zmq_mod.SocketType = object
        zmq_mod.Socket = object
        sys.modules["zmq"] = zmq_mod

    try:
        import psutil  # noqa: F401
    except (ImportError, OSError):
        sys.modules["psutil"] = types.ModuleType("psutil")

    try:
        import sympy  # noqa: F401
    except (ImportError, OSError):
        sympy_mod = types.ModuleType("sympy")
        sympy_mod.__path__ = []
        assump = types.ModuleType("sympy.assumptions")
        assump.__path__ = []
        assume = types.ModuleType("sympy.assumptions.assume")
        assume.true = True
        sys.modules["sympy"] = sympy_mod
        sys.modules["sympy.assumptions"] = assump
        sys.modules["sympy.assumptions.assume"] = assume

    if sys.version_info < (3, 10):
        try:
            import flexkv.transfer_manager  # noqa: F401
        except (ImportError, OSError, TypeError):
            tm_mod = types.ModuleType("flexkv.transfer_manager")
            tm_mod.TransferManagerHandle = object
            tm_mod.TransferManagerOnRemote = object
            tm_mod.TransferManagerMultiNodeHandle = type(
                "TransferManagerMultiNodeHandle", (), {}
            )
            sys.modules["flexkv.transfer_manager"] = tm_mod

    try:
        import flexkv.c_ext  # noqa: F401
    except (ImportError, OSError):
        c_ext = types.ModuleType("flexkv.c_ext")
        c_ext.TransferType = SimpleNamespace(
            H2D=0, D2H=1, DISK2H=2, H2DISK=3, REMOTE2H=4, H2REMOTE=5,
            PEERH2H=6, PEERSSD2H=7, VIRTUAL=8,
        )
        c_ext.DeviceType = SimpleNamespace(GPU=0, CPU=1, SSD=2, REMOTE=3)
        c_ext.TPTransferThreadGroup = object
        c_ext.TransferEngine = object
        c_ext.hash_tensor = lambda *a, **kw: 0
        c_ext.get_hash_size = lambda: 8
        c_ext.CRadixTreeIndex = object
        c_ext.CRadixNode = object
        c_ext.CMatchResult = object
        c_ext.Hasher = lambda: SimpleNamespace(
            reset=lambda: None, update=lambda *a: None, digest=lambda: 0
        )
        c_ext.gen_hashes = lambda *a, **kw: np.zeros(0, dtype=np.int64)
        sys.modules["flexkv.c_ext"] = c_ext
        if sys.platform == "darwin":
            import ctypes
            if not getattr(ctypes.CDLL, "_is_flexkv_darwin_stub", False):
                _orig_cdll = ctypes.CDLL
                def _darwin_cdll(name, *args, **kwargs):
                    if name and ".so" in str(name):
                        return MagicMock()
                    return _orig_cdll(name, *args, **kwargs)
                _darwin_cdll._is_flexkv_darwin_stub = True
                ctypes.CDLL = _darwin_cdll

_ensure_stub_modules()




def test_barrier_skip_cp_respects_cp_tp_pp_topology(monkeypatch):
    import torch.distributed as dist
    from flexkv.integration.sglang.comm import FlexKVComm

    calls = []
    monkeypatch.setattr(dist, "barrier", lambda group=None: calls.append(group))

    def _make_comm(cp_size, tp_size, pp_size):
        comm = FlexKVComm.__new__(FlexKVComm)
        comm.needs_sync = True
        comm.attn_cp_size = cp_size
        comm.attn_tp_size = tp_size
        comm.pp_size = pp_size
        comm.attn_cp_cpu_group = "CP_GRP" if cp_size > 1 else None
        comm.attn_tp_cpu_group = "TP_GRP" if tp_size > 1 else None
        comm.pp_cpu_group = "PP_GRP" if pp_size > 1 else None
        comm._pp_cross_node = pp_size > 1
        comm.is_pp_rank0 = True
        comm.is_pp_stage_leader = True
        comm._pp_stage_member_ranks = []
        comm._use_pp_p2p = False
        return comm

    # CP-only: skip_cp=True avoids redundant barrier completely
    comm_cp = _make_comm(cp_size=8, tp_size=1, pp_size=1)
    comm_cp.barrier(skip_cp=True)
    assert calls == []
    comm_cp.barrier(skip_cp=False)
    assert calls == ["CP_GRP"]

    # TP+CP: skip_cp=True skips CP barrier but keeps TP barrier
    calls.clear()
    comm_tp_cp = _make_comm(cp_size=2, tp_size=4, pp_size=1)
    comm_tp_cp.barrier(skip_cp=True)
    assert calls == ["TP_GRP"]
    calls.clear()
    comm_tp_cp.barrier(skip_cp=False)
    assert calls == ["TP_GRP", "CP_GRP"]

    # PP+CP: skip_cp=True skips CP barrier but keeps PP barrier
    calls.clear()
    comm_pp_cp = _make_comm(cp_size=8, tp_size=1, pp_size=2)
    comm_pp_cp._pp_barrier_p2p = lambda: calls.append("PP_P2P")
    comm_pp_cp.barrier(skip_cp=True)
    assert calls == ["PP_P2P"]


def test_store_kv_batch_with_result_single_fence_and_single_scatter():
    import torch
    from flexkv.common.request import PutMatchDisposition
    from flexkv.integration.sglang.connector import (
        FlexKVConnector,
        FlexKVScatterChannel,
        FlexKVStoreResult,
    )

    from contextlib import nullcontext

    conn = FlexKVConnector.__new__(FlexKVConnector)
    conn._is_enabled = True
    conn._is_initialized = True
    conn._label = "[test]"
    conn.page_size = 4
    conn._cache_layer_split = True
    conn._slot_signature = lambda s: b"sig"
    conn._store_profile_scope = lambda _name: nullcontext()
    conn._inflight_stores = {}
    conn._inflight_store_contexts = {}
    conn._to_cpu_int64 = lambda t: t.numpy()
    conn._build_swa_slot_mapping = lambda t: None
    conn._store_contexts = {}
    conn.tp_client = SimpleNamespace(_local_gdr_owner=SimpleNamespace(d2h_enabled=True))
    conn._pp_cross_node = False
    conn._partial_block_store_rids = set()
    conn._ongoing_stores = {}
    conn._last_store_already_cached = False
    conn.cache_config = SimpleNamespace(tokens_per_block=4)
    conn.model_config = SimpleNamespace(tp_size=1, pp_size=1)
    conn.rank_info = SimpleNamespace(tp_rank=0, pp_rank=0, dp_rank=0, attn_cp_rank=0)

    barrier_calls = []
    scatter_calls = []
    cp_agrees_calls = []

    sync_ctx = SimpleNamespace(
        is_sync_leader=True,
        needs_sync=True,
        attn_cp_size=8,
        should_send_slot_mapping_to_remote=False,
        cp_agrees=lambda sig: (cp_agrees_calls.append(sig), sig is not None)[1],
        barrier=lambda *, skip_cp=False: barrier_calls.append(skip_cp),
        scatter=lambda payload, channel=None: (scatter_calls.append((channel, payload)), payload)[1],
    )
    conn._sync_ctx = sync_ctx
    conn._cache_namespace = lambda ns: ns
    conn._new_op_context = lambda op, rid, req_id=None, task_id=None: SimpleNamespace(
        op=op, rid=rid, req_id=req_id, task_id=task_id
    )
    conn._log_cache_op = MagicMock()

    launched_tasks = []
    put_match_responses = [
        # Item 0: normal D2H on last 4 tokens
        (101, np.array([False, False, False, False, True, True, True, True]), PutMatchDisposition.READS_GPU),
        # Item 1: already cached
        (-1, np.zeros(8, dtype=np.bool_), PutMatchDisposition.ALREADY_CACHED),
        # Item 2: host-only (no GPU D2H)
        (102, np.zeros(8, dtype=np.bool_), PutMatchDisposition.HOST_ONLY),
    ]
    put_calls = []

    def _put_match(token_ids, token_mask=None, namespace=None, return_disposition=False):
        idx = len(put_calls)
        put_calls.append((len(token_ids), token_mask))
        return put_match_responses[idx]

    conn.kv_manager = SimpleNamespace(
        put_match=_put_match,
        launch=lambda task_ids, slot_mappings, swa_slot_mappings=None, as_batch=False, layerwise_transfer=False: (
            launched_tasks.append((list(task_ids), [s.tolist() for s in slot_mappings]))
        ),
    )

    kv0 = torch.tensor(list(range(100, 108)), dtype=torch.int64)
    kv1 = torch.tensor(list(range(200, 208)), dtype=torch.int64)
    kv2 = torch.tensor(list(range(300, 308)), dtype=torch.int64)

    results = conn.store_kv_batch_with_result(
        [
            {"rid": "r0", "token_ids": list(range(8)), "kv_indices": kv0, "sglang_req_id": "req0"},
            {"rid": "r1", "token_ids": list(range(8)), "kv_indices": kv1, "sglang_req_id": "req1"},
            {"rid": "r2", "token_ids": list(range(8)), "kv_indices": kv2, "sglang_req_id": "req2"},
        ]
    )

    # Exactly ONE cp_agrees, ONE barrier(skip_cp=True), ONE launch, and ONE scatter!
    assert len(cp_agrees_calls) == 1
    assert barrier_calls == [True]
    assert len(scatter_calls) == 1
    assert scatter_calls[0][0] == FlexKVScatterChannel.STORE_START

    assert results == [
        FlexKVStoreResult(task_id=101, already_cached=False, reads_gpu=True),
        FlexKVStoreResult(task_id=-1, already_cached=True, reads_gpu=False),
        FlexKVStoreResult(task_id=102, already_cached=False, reads_gpu=False),
    ]
    # Single coalesced launch across task 101 (unmatched suffix [104..107]) and 102 (host-only [])
    assert launched_tasks == [
        ([101, 102], [[104, 105, 106, 107], []]),
    ]
    if hasattr(FlexKVConnector, "_filter_slot_mapping_by_mask") and hasattr(kv0, "bool_indexed"):
        assert not kv0.bool_indexed


def test_store_kv_batch_mixed_reads_gpu_and_host_only_launches_cleanly():
    from contextlib import nullcontext
    import torch
    from flexkv.common.request import PutMatchDisposition
    from flexkv.integration.sglang.connector import FlexKVConnector
    from flexkv.kvmanager import KVManager

    for order_name, dispositions in (
        ("d2h_then_host", (PutMatchDisposition.READS_GPU, PutMatchDisposition.HOST_ONLY)),
        ("host_then_d2h", (PutMatchDisposition.HOST_ONLY, PutMatchDisposition.READS_GPU)),
    ):
        launched = []
        mgr = KVManager.__new__(KVManager)
        mgr.server_client_mode = False
        mgr.kv_task_engine = SimpleNamespace(
            launch_tasks=lambda task_ids, slot_mappings, **kw: (
                launched.append((list(task_ids), list(slot_mappings))) or list(task_ids)
            )
        )

        calls = [0]

        def _put_match(token_ids, token_mask, namespace, return_disposition=True):
            idx = calls[0]
            calls[0] += 1
            disp = dispositions[idx]
            mask = (
                np.ones(len(token_ids), dtype=bool)
                if disp == PutMatchDisposition.READS_GPU
                else np.zeros(len(token_ids), dtype=bool)
            )
            return (101 + idx, mask, disp)

        mgr.put_match = _put_match

        conn = FlexKVConnector.__new__(FlexKVConnector)
        conn.page_size = 4
        conn._cache_layer_split = False
        conn._swa_kv_pool = None
        conn._inflight_stores = {}
        conn._inflight_store_contexts = {}
        conn._sync_ctx = SimpleNamespace(
            is_sync_leader=True,
            needs_sync=False,
            is_cross_node_pp=False,
            should_send_slot_mapping_to_remote=False,
        )
        conn.kv_manager = mgr
        conn._store_profile_scope = lambda _name: nullcontext()
        conn._cache_namespace = lambda ns: ns
        conn._new_op_context = lambda *a, **kw: SimpleNamespace(task_id=-1)
        conn._log_cache_op = lambda *a, **kw: None
        conn._fence_gdr_d2h_producers = lambda **kw: None
        conn._build_swa_slot_mapping = lambda slots: None

        slots1 = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        slots2 = torch.tensor([4, 5, 6, 7], dtype=torch.int64)
        results = conn.store_kv_batch_with_result(
            [
                (f"rid_0_{order_name}", [1, 2, 3, 4], slots1, "req0", ["ns"]),
                (f"rid_1_{order_name}", [5, 6, 7, 8], slots2, "req1", ["ns"]),
            ]
        )

        assert len(results) == 2
        assert results[0].task_id == 101 and results[0].reads_gpu is (dispositions[0] == PutMatchDisposition.READS_GPU)
        assert results[1].task_id == 102 and results[1].reads_gpu is (dispositions[1] == PutMatchDisposition.READS_GPU)
        assert len(launched) == 1
        tids, sms = launched[0]
        assert tids == [101, 102]
        assert all(isinstance(sm, np.ndarray) for sm in sms)
        if dispositions[0] == PutMatchDisposition.READS_GPU:
            assert np.array_equal(sms[0], np.array([0, 1, 2, 3], dtype=np.int64))
            assert sms[1].size == 0
        else:
            assert sms[0].size == 0
            assert np.array_equal(sms[1], np.array([4, 5, 6, 7], dtype=np.int64))


def test_store_follower_skips_token_ids_numpy_materialization():
    from contextlib import nullcontext
    import torch
    from flexkv.integration.sglang.connector import FlexKVConnector

    class _NoIterateCountOnly:
        def __init__(self, n: int):
            self._n = n

        def __len__(self) -> int:
            return self._n

        def __iter__(self):
            raise AssertionError("Follower must not iterate/materialize token_ids")

        def __array__(self, dtype=None):
            raise AssertionError("Follower must not call np.asarray on token_ids")

    conn = FlexKVConnector.__new__(FlexKVConnector)
    conn.page_size = 4
    conn._cache_layer_split = True
    conn._swa_kv_pool = None
    conn._inflight_stores = {}
    conn._inflight_store_contexts = {}
    conn.kv_manager = None
    conn._store_profile_scope = lambda _name: nullcontext()
    conn._cache_namespace = lambda ns: ns
    conn._new_op_context = lambda *a, **kw: SimpleNamespace(task_id=-1)
    conn._log_cache_op = lambda *a, **kw: None
    conn._fence_gdr_d2h_producers = lambda **kw: None

    # 1) Single-item follower store_kv_with_result
    conn._sync_ctx = SimpleNamespace(
        is_sync_leader=False,
        needs_sync=True,
        should_send_slot_mapping_to_remote=False,
        cp_agrees=lambda sig: sig is not None,
        scatter=lambda payload, channel: {
            "rid": "r_single",
            "task_id": 77,
            "active": True,
            "already_cached": False,
            "reads_gpu": True,
            "slot_count": 8,
            "unmatched_mask": [],
            "error": "",
        },
    )
    slots_single = torch.tensor(list(range(10)), dtype=torch.int64)
    res_single = conn.store_kv_with_result(
        "r_single", _NoIterateCountOnly(10), slots_single, sglang_req_id="req_s"
    )
    assert res_single.task_id == 77 and res_single.reads_gpu is True

    # 2) Batched follower store_kv_batch_with_result
    conn._sync_ctx = SimpleNamespace(
        is_sync_leader=False,
        needs_sync=True,
        should_send_slot_mapping_to_remote=False,
        cp_agrees=lambda sig: sig is not None,
        scatter=lambda payload, channel: {
            "items": [
                {
                    "rid": "r_b0",
                    "task_id": 88,
                    "active": True,
                    "already_cached": False,
                    "reads_gpu": True,
                    "slot_count": 8,
                    "unmatched_mask": [],
                    "error": "",
                },
                {
                    "rid": "r_b1",
                    "task_id": 89,
                    "active": True,
                    "already_cached": False,
                    "reads_gpu": False,
                    "slot_count": 4,
                    "unmatched_mask": [],
                    "error": "",
                },
            ]
        },
    )
    slots_b0 = torch.tensor(list(range(9)), dtype=torch.int64)
    slots_b1 = torch.tensor(list(range(4)), dtype=torch.int64)
    res_batch = conn.store_kv_batch_with_result(
        [
            ("r_b0", _NoIterateCountOnly(9), slots_b0, "req_b0", ["ns"]),
            ("r_b1", _NoIterateCountOnly(4), slots_b1, "req_b1", ["ns"]),
        ]
    )
    assert [(r.task_id, r.reads_gpu) for r in res_batch] == [(88, True), (89, False)]


def test_store_batch_slot_signature_coalesces_to_single_d2h_and_matches_per_item():
    import hashlib
    import torch
    from flexkv.integration.sglang.connector import FlexKVConnector

    conn = FlexKVConnector.__new__(FlexKVConnector)
    conn.page_size = 4

    s0 = torch.tensor([10, 11, 12, 13, 20, 21, 22, 23], dtype=torch.int64)
    s1 = torch.tensor([30, 31, 32, 33], dtype=torch.int64)
    s2 = torch.tensor([40, 41, 42, 43, 50, 51, 52, 53, 60, 61, 62, 63], dtype=torch.int64)

    # Compute reference digest by hashing each entry individually via _slot_signature
    ref = hashlib.blake2b(digest_size=16)
    for aligned_len, slots in ((8, s0), (0, None), (4, s1), (12, s2)):
        if aligned_len == 0 or slots is None:
            ref.update(b"\x00")
        else:
            ref.update(b"\x01")
            ref.update(conn._slot_signature(slots))
    expected_digest = ref.digest()

    # Now count _to_cpu_int64 calls during _batch_slot_signature (without overriding _slot_signature)
    d2h_calls = [0]
    orig_to_cpu = FlexKVConnector._to_cpu_int64

    def _counting_to_cpu(tensor):
        d2h_calls[0] += 1
        return orig_to_cpu(tensor)

    conn._to_cpu_int64 = _counting_to_cpu
    actual_digest = conn._batch_slot_signature([(8, s0), (0, None), (4, s1), (12, s2)])

    assert d2h_calls[0] == 1
    assert actual_digest == expected_digest
