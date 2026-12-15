"""Unit tests for async Mooncake L3 prefetch probe (FLEXKV_ASYNC_PREFETCH_PROBE).

Self-contained so they execute both in full GPU CI and lightweight CPU-only
environments without requiring CUDA or torch installed.
"""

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
    """Install minimal stubs only when torch/nvtx/flexkv._C are unavailable."""
    if "torch" not in sys.modules:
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
            def __init__(self, data, device="cuda:0"):
                self._arr = np.asarray(data)
                self.device = SimpleNamespace(type="cuda" if "cuda" in str(device) else "cpu")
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
                # Guard: boolean indexing on a GPU tensor would trigger D2H sync!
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

            def to(self, *args, **kwargs):
                return _FakeTensor(self._arr.copy(), device=self.device.type)

        torch_mod.Tensor = _FakeTensor
        torch_mod.tensor = lambda data, dtype=None, device="cpu": _FakeTensor(
            np.asarray(data, dtype=dtype), device=device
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

    if "nvtx" not in sys.modules:
        nvtx_mod = types.ModuleType("nvtx")
        nvtx_mod.push_range = lambda *a, **kw: None
        nvtx_mod.pop_range = lambda *a, **kw: None
        nvtx_mod.start_range = lambda *a, **kw: None
        nvtx_mod.end_range = lambda *a, **kw: None
        nvtx_mod.mark = lambda *a, **kw: None
        nvtx_mod.annotate = lambda *a, **kw: (lambda fn: fn)
        sys.modules["nvtx"] = nvtx_mod

    if "zmq" not in sys.modules:
        zmq_mod = types.ModuleType("zmq")
        zmq_mod.Context = object
        zmq_mod.SocketType = object
        zmq_mod.Socket = object
        sys.modules["zmq"] = zmq_mod
    if "psutil" not in sys.modules:
        sys.modules["psutil"] = types.ModuleType("psutil")
    if "sympy" not in sys.modules:
        sympy_mod = types.ModuleType("sympy")
        sympy_mod.__path__ = []
        assump = types.ModuleType("sympy.assumptions")
        assump.__path__ = []
        assume = types.ModuleType("sympy.assumptions.assume")
        assume.true = True
        sys.modules["sympy"] = sympy_mod
        sys.modules["sympy.assumptions"] = assump
        sys.modules["sympy.assumptions.assume"] = assume
    if sys.version_info < (3, 10) and "flexkv.transfer_manager" not in sys.modules:
        tm_mod = types.ModuleType("flexkv.transfer_manager")
        tm_mod.TransferManagerHandle = object
        tm_mod.TransferManagerOnRemote = object
        tm_mod.TransferManagerMultiNodeHandle = type("TransferManagerMultiNodeHandle", (), {})
        sys.modules["flexkv.transfer_manager"] = tm_mod

    if "flexkv.c_ext" not in sys.modules:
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
        c_ext.Hasher = lambda: SimpleNamespace(reset=lambda: None, update=lambda *a: None, digest=lambda: 0)
        c_ext.gen_hashes = lambda *a, **kw: np.zeros(0, dtype=np.int64)
        sys.modules["flexkv.c_ext"] = c_ext

    if sys.platform == "darwin":
        import ctypes
        _orig_cdll = ctypes.CDLL
        def _darwin_cdll(name, *args, **kwargs):
            if name and ".so" in str(name):
                return MagicMock()
            return _orig_cdll(name, *args, **kwargs)
        ctypes.CDLL = _darwin_cdll


_ensure_stub_modules()


# ---------------------------------------------------------------------------
# 2-3: Off-thread L3 batch_exists() in KVTaskEngine.prefetch_async
# ---------------------------------------------------------------------------
def _make_kvtask_manager_for_async_probe(remote_match_fn, local_blocks=0, swa_aware=False):
    from flexkv.cache.cache_engine import GlobalCacheEngine
    from flexkv.common.transfer import TransferOpGraph
    from flexkv.kvtask import KVTaskEngine

    mgr = KVTaskEngine.__new__(KVTaskEngine)
    mgr.tasks = {}
    mgr._terminal_tasks = {}
    mgr.prefetch_tasks = {}
    mgr._gen_prefetch_key = lambda tids, ns: hash((tuple(tids.tolist()), tuple(ns or ())))
    mgr.graph_to_task = {}
    mgr.uncompleted_ops = {}
    mgr.uncompleted_op_results = {}
    mgr.uncompleted_graphs = {}
    mgr.transfer_handles = []
    mgr.required_completed_count = 0
    mgr.task_id_counter = 0
    mgr.task_id_lock = threading.Lock()
    mgr.running_tasks = 0
    mgr._runtime = None
    mgr._async_probe_enabled = True
    mgr._async_probe_results = queue.SimpleQueue()
    mgr._async_probe_executor = None
    mgr._async_probe_inflight = 0
    mgr._remote_match_lock = threading.Lock()
    mgr.tracer = SimpleNamespace(
        trace_request=lambda *a, **kw: None,
        trace_wait_request=lambda *a, **kw: None,
    )
    mgr.model_config = SimpleNamespace(nnodes=1, pp_size=1)
    mgr.cache_config = SimpleNamespace(enable_remote=True, tokens_per_block=4)

    # Create a real GlobalCacheEngine instance stub via __new__
    ce = GlobalCacheEngine.__new__(GlobalCacheEngine)
    ce._cache_tree_lock = threading.RLock()
    ce.cache_config = mgr.cache_config
    ce.tokens_per_block = 4
    ce.use_mooncake_store_backend = True
    ce.enable_kv_sharing = False
    ce.index_accel = False
    ce._inflight_lockfree_matches = 0
    ce.remote_cache_engine = SimpleNamespace(
        stateless_remote_match=True,
        match=remote_match_fn,
    )

    get_locked_calls = []

    def _prepare_request(token_ids, token_mask, slot_mapping, namespace):
        n_blocks = len(token_ids) // 4
        return SimpleNamespace(
            block_start_idx=0,
            block_end_idx=n_blocks,
            gpu_block_ids=np.zeros(n_blocks, dtype=np.int64),
            sequence_meta=SimpleNamespace(token_ids=token_ids, num_blocks=n_blocks),
        )

    def _match_cpu_ssd_remote(seq_meta, strategy=None):
        return (
            SimpleNamespace(num_matched_blocks=local_blocks),
            SimpleNamespace(num_matched_blocks=0),
            SimpleNamespace(num_matched_blocks=0, empty=True),
        )

    def _get_locked(**kwargs):
        get_locked_calls.append(kwargs)
        g = TransferOpGraph.create_empty_graph()
        rm = np.ones(len(kwargs["token_mask"]), dtype=np.bool_)
        return g, rm, None, {}, -1

    ce._prepare_request = _prepare_request
    ce._with_ignore_remote = lambda s: s
    ce.match_cpu_ssd_remote = _match_cpu_ssd_remote
    ce._get_locked = _get_locked
    mgr.cache_engine = ce
    mgr._get_completed_ops = lambda timeout=0.001: []
    mgr._get_locked_calls = get_locked_calls
    return mgr


def test_async_prefetch_probe_nonblocking_and_commits_on_main_thread():
    from flexkv.common.request import KVResponseStatus

    gate = threading.Event()
    match_threads = []

    def slow_remote_match(seq_meta, start_block=0):
        match_threads.append((threading.current_thread().name, start_block))
        gate.wait(timeout=2.0)
        return SimpleNamespace(num_matched_blocks=4, matched_from_remote=True)

    mgr = _make_kvtask_manager_for_async_probe(slow_remote_match, local_blocks=1)
    try:
        tids = np.arange(16, dtype=np.int64)
        t0 = time.monotonic()
        task_id = mgr.prefetch_async(tids)
        elapsed = time.monotonic() - t0

        # Returned immediately without waiting for slow_remote_match!
        assert elapsed < 0.1
        assert mgr.tasks[task_id].async_probe_pending is True
        assert mgr._async_probe_inflight == 1
        assert mgr._inflight_prefetch_task(tids) is None
        assert mgr.try_wait([task_id]) == {}

        # Reset must refuse while probe is inflight
        with pytest.raises(RuntimeError, match="async L3 probe"):
            mgr._require_drained_for_reset()

        # Unblock background probe and poll from main thread
        gate.set()
        deadline = time.monotonic() + 2.0
        resp = {}
        while not resp and time.monotonic() < deadline:
            resp = mgr.try_wait([task_id])
            if not resp:
                time.sleep(0.005)

        assert task_id in resp
        assert resp[task_id].status == KVResponseStatus.SUCCESS
        assert len(match_threads) == 1
        assert match_threads[0][0].startswith("flexkv-l3-probe")
        assert match_threads[0][1] == 1  # queried_start == local_blocks
        assert len(mgr._get_locked_calls) == 1
        assert mgr._get_locked_calls[0]["precomputed_remote_start"] == 1
        assert mgr._async_probe_inflight == 0
    finally:
        gate.set()
        mgr.shutdown()


def test_async_prefetch_probe_local_hit_short_circuits_rpc():
    remote_calls = []
    mgr = _make_kvtask_manager_for_async_probe(
        lambda *a, **kw: remote_calls.append((a, kw)),
        local_blocks=4,  # all 4 blocks (16 tokens) already local
    )
    try:
        tids = np.arange(16, dtype=np.int64)
        task_id = mgr.prefetch_async(tids)
        assert remote_calls == [], "Local hit must short-circuit with zero remote RPC"
        assert mgr._async_probe_inflight == 0
        assert mgr.tasks[task_id].is_completed()
    finally:
        mgr.shutdown()


def test_async_prefetch_probe_cancel_while_probing_skips_commit():
    gate = threading.Event()

    def slow_remote_match(seq_meta, start_block=0):
        gate.wait(timeout=2.0)
        return SimpleNamespace(num_matched_blocks=4)

    mgr = _make_kvtask_manager_for_async_probe(slow_remote_match, local_blocks=0)
    try:
        tids = np.arange(16, dtype=np.int64)
        task_id = mgr.prefetch_async(tids)
        assert mgr.tasks[task_id].async_probe_pending is True

        # Cancel before probe completes
        mgr._cancel_task(task_id)
        assert mgr.tasks[task_id].cancel_requested is True

        gate.set()
        deadline = time.monotonic() + 2.0
        while mgr._async_probe_inflight > 0 and time.monotonic() < deadline:
            mgr._update_tasks(timeout=0)
            time.sleep(0.005)

        assert mgr._async_probe_inflight == 0
        assert task_id not in mgr.tasks  # released cleanly
        assert mgr._get_locked_calls == [], "Cancelled probe must never commit a plan"
    finally:
        gate.set()
        mgr.shutdown()


def test_async_prefetch_probe_exception_marks_task_failed():
    from flexkv.common.request import KVResponseStatus

    def failing_remote_match(seq_meta, start_block=0):
        raise RuntimeError("mooncake rpc timeout")

    mgr = _make_kvtask_manager_for_async_probe(failing_remote_match, local_blocks=0)
    try:
        tids = np.arange(16, dtype=np.int64)
        task_id = mgr.prefetch_async(tids)

        deadline = time.monotonic() + 2.0
        resp = {}
        while not resp and time.monotonic() < deadline:
            resp = mgr.try_wait([task_id])
            if not resp:
                time.sleep(0.005)

        assert task_id in resp
        assert resp[task_id].status == KVResponseStatus.FAILED
        assert mgr._async_probe_inflight == 0
    finally:
        mgr.shutdown()
