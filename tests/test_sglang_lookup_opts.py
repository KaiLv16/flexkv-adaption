"""Unit tests for lookup_kv / lookup_kv_batch zero-hit release, error hardening, and release_pending_batch."""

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




def test_lookup_kv_batch_marks_failed_items_without_breaking_2tuple_abi():
    from flexkv.integration.sglang.connector import FlexKVConnector

    conn = FlexKVConnector.__new__(FlexKVConnector)
    conn.page_size = 4
    conn._swa_kv_pool = None
    conn._chunked_prefetch = False
    conn._pending_lookups = {}
    conn._pending_lookup_contexts = {}
    conn._sync_ctx = SimpleNamespace(is_sync_leader=True, needs_sync=False)
    conn._cache_namespace = lambda ns: ns
    conn._new_op_context = lambda *a, **kw: None
    conn._log_cache_op = lambda *a, **kw: None
    conn._release_prefetch_result = lambda rid: None

    calls = [0]

    def _get_match(token_ids, token_mask, cpu_only, swa_aware, namespace):
        calls[0] += 1
        if calls[0] == 1:
            raise TimeoutError("transient rpc timeout")
        if calls[0] == 2:
            return 42, np.zeros(len(token_ids), dtype=bool)
        return 43, np.ones(len(token_ids), dtype=bool)

    cancelled = []
    conn.kv_manager = SimpleNamespace(
        get_match=_get_match,
        cancel=lambda tids: cancelled.extend(tids),
    )

    queries = [
        ("r_err", lambda: np.arange(8, dtype=np.int64), 0, 8, "req_err", ["ns"]),
        ("r_miss", lambda: np.arange(8, dtype=np.int64), 0, 8, "req_miss", ["ns"]),
        ("r_hit", lambda: np.arange(8, dtype=np.int64), 0, 8, "req_hit", ["ns"]),
    ]
    out = conn.lookup_kv_batch(queries)

    assert len(out) == 3
    # Exact plain tuple (not a subclass) required for Cython PyTuple_CheckExact on -> Tuple[int, int].
    # Failed items return (-1, 0); confirmed misses return (task_id >= 0, 0).
    assert out[0] == (-1, 0) and type(out[0]) is tuple
    assert out[1] == (42, 0) and type(out[1]) is tuple
    assert out[2] == (43, 8) and type(out[2]) is tuple
    # Confirmed zero-hit task 42 is immediately cancelled/released to avoid leaking return_mask
    assert cancelled == [42]
    tid0, hit0 = out[0]
    assert (tid0, hit0) == (-1, 0)


def test_single_lookup_kv_handles_leader_prep_parse_errors_and_releases_zero_hit():
    from flexkv.integration.sglang.connector import FlexKVConnector

    scatter_payloads = []
    cancelled = []

    conn = FlexKVConnector.__new__(FlexKVConnector)
    conn.page_size = 4
    conn._swa_kv_pool = None
    conn._chunked_prefetch = False
    conn._pending_lookups = {}
    conn._pending_lookup_contexts = {}
    conn._sync_ctx = SimpleNamespace(
        is_sync_leader=True,
        needs_sync=True,
        scatter=lambda payload, channel: (scatter_payloads.append(payload) or payload),
    )
    conn._cache_namespace = lambda ns: ns
    conn._new_op_context = lambda *a, **kw: SimpleNamespace(task_id=-1)
    conn._log_cache_op = lambda *a, **kw: None
    conn._release_prefetch_result = lambda rid: None
    conn._as_numpy_mask = lambda m: np.asarray(m, dtype=bool)

    # 1) Mask parse error on leader still enters scatter with failed=True
    class _BadMask:
        def sum(self):
            raise RuntimeError("corrupt mask")

    conn.kv_manager = SimpleNamespace(
        get_match=lambda **kw: (99, _BadMask()),
        cancel=lambda tids: cancelled.extend(tids),
    )
    res_err = conn.lookup_kv([1, 2, 3, 4], [True] * 4, rid="r_err")
    assert res_err == (-1, 0) and type(res_err) is tuple
    assert len(scatter_payloads) == 1 and scatter_payloads[0]["failed"] is True
    assert cancelled == [99]

    # 2) Confirmed zero-hit immediately cancels/releases the task
    cancelled.clear()
    conn.kv_manager = SimpleNamespace(
        get_match=lambda **kw: (42, np.zeros(4, dtype=bool)),
        cancel=lambda tids: cancelled.extend(tids),
    )
    res_miss = conn.lookup_kv([1, 2, 3, 4], [True] * 4, rid="r_miss")
    assert res_miss == (42, 0) and type(res_miss) is tuple
    assert cancelled == [42]


def test_release_pending_batch_cancels_in_one_call_and_delegates_prepared():
    from flexkv.integration.sglang.connector import FlexKVConnector

    conn = FlexKVConnector.__new__(FlexKVConnector)
    ctx1 = SimpleNamespace(operation="lookup")
    ctx2 = SimpleNamespace(operation="lookup")
    conn._pending_lookups = {"r1": 101, "r2": 102}
    conn._pending_lookup_contexts = {"r1": ctx1, "r2": ctx2}
    conn._prepared_layerwise_loads = {"r_prep": SimpleNamespace(task_id=103)}
    conn._sync_ctx = SimpleNamespace(is_sync_leader=True)

    cancel_batches = []
    conn.kv_manager = SimpleNamespace(cancel=lambda tids: cancel_batches.append(list(tids)))
    log_calls = []
    conn._log_cache_op = lambda ctx, stage, status, **kw: log_calls.append(
        (ctx, stage, status, kw)
    )
    delegated = []
    conn.release_pending = lambda rid: delegated.append(rid)

    conn.release_pending_batch(["r1", "r2", "r_prep", "r_missing"])

    assert cancel_batches == [[101, 102]]
    assert delegated == ["r_prep"]
    assert conn._pending_lookups == {}
    assert conn._pending_lookup_contexts == {}
    assert len(log_calls) == 2
    assert all(
        stage == "complete" and status == "cancelled" and kw.get("reason") == "lookup_released"
        for _, stage, status, kw in log_calls
    )
    assert ctx1.operation == "load" and ctx2.operation == "load"
