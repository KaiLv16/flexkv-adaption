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

    class _FakeSeqMeta:
        def __init__(self, token_ids, num_blocks):
            self.token_ids = token_ids
            self.num_blocks = num_blocks

    def _prepare_request(token_ids, token_mask, slot_mapping, namespace):
        n_blocks = len(token_ids) // 4
        return SimpleNamespace(
            block_start_idx=0,
            block_end_idx=n_blocks,
            gpu_block_ids=np.zeros(n_blocks, dtype=np.int64),
            sequence_meta=_FakeSeqMeta(token_ids=token_ids, num_blocks=n_blocks),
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

def test_async_prefetch_probe_cancel_while_queued_skips_remote_rpc():
    from flexkv.common.request import KVResponseStatus

    first_started = threading.Event()
    release_first = threading.Event()
    probed_first_tokens = []

    def tracking_remote_match(seq_meta, start_block=0):
        first_tok = int(seq_meta.token_ids[0])
        probed_first_tokens.append(first_tok)
        if first_tok == 0:
            first_started.set()
            release_first.wait(timeout=2.0)
        return SimpleNamespace(num_matched_blocks=4)

    mgr = _make_kvtask_manager_for_async_probe(tracking_remote_match, local_blocks=0)
    try:
        # Task 1 enters the single-worker executor and blocks on release_first.
        t1 = mgr.prefetch_async(np.arange(0, 16, dtype=np.int64))
        assert first_started.wait(timeout=2.0)

        # Tasks 2, 3, and 4 queue behind Task 1.
        t2 = mgr.prefetch_async(np.arange(100, 116, dtype=np.int64))
        t3 = mgr.prefetch_async(np.arange(200, 216, dtype=np.int64))
        t4 = mgr.prefetch_async(np.arange(300, 316, dtype=np.int64))

        # Cancel Tasks 2 and 3 while still queued (Task 1 is STILL blocked!).
        assert mgr._async_probe_inflight == 4
        mgr._cancel_task(t2)
        mgr._cancel_task(t3)

        # Queued tasks confirmed never started MUST retire immediately while
        # Task 1 is still blocked, so prefetch_window reclaims slots right away!
        assert t2 not in mgr.tasks
        assert t3 not in mgr.tasks
        assert mgr._async_probe_inflight == 2
        reap_resp = mgr.try_wait([t2, t3])
        assert reap_resp[t2].status == KVResponseStatus.NOTFOUND
        assert reap_resp[t3].status == KVResponseStatus.NOTFOUND

        # Unblock Task 1 and wait for Tasks 1 and 4 to complete.
        release_first.set()
        deadline = time.monotonic() + 2.0
        while mgr._async_probe_inflight > 0 and time.monotonic() < deadline:
            mgr._update_tasks(timeout=0)
            time.sleep(0.005)

        resp = mgr.try_wait([t1, t4])
        assert resp[t1].status == KVResponseStatus.SUCCESS
        assert resp[t4].status == KVResponseStatus.SUCCESS
        assert t2 not in mgr.tasks
        assert t3 not in mgr.tasks
        assert mgr._async_probe_inflight == 0
        # Queued cancelled probes (100 and 200) must NEVER invoke remote_engine.match().
        assert probed_first_tokens == [0, 300]
    finally:
        release_first.set()
        mgr.shutdown()


def test_async_prefetch_probe_executor_submit_failure_does_not_wedge_reset():
    mgr = _make_kvtask_manager_for_async_probe(
        lambda seq_meta, start_block=0: SimpleNamespace(num_matched_blocks=4),
        local_blocks=0,
    )
    try:
        # Shut down the probe executor so submit() raises RuntimeError.
        executor = mgr._get_async_probe_executor()
        executor.shutdown(wait=True)

        tids = np.arange(16, dtype=np.int64)
        with pytest.raises(RuntimeError):
            mgr.prefetch_async(tids)

        assert mgr._async_probe_inflight == 0
        assert mgr.tasks == {}
        assert mgr.prefetch_tasks == {}
        # Must NOT wedge reset_cache() drain check.
        mgr._require_drained_for_reset()
    finally:
        mgr.shutdown()


def test_async_prefetch_probe_thread_spawn_failure_skips_stale_rpc_and_preserves_inflight_count():
    from flexkv.common.request import KVResponseStatus

    second_started = threading.Event()
    release_second = threading.Event()
    probed_first_tokens = []

    def tracking_remote_match(seq_meta, start_block=0):
        first_tok = int(seq_meta.token_ids[0])
        probed_first_tokens.append(first_tok)
        if first_tok == 100:
            second_started.set()
            release_second.wait(timeout=2.0)
        return SimpleNamespace(num_matched_blocks=4)

    mgr = _make_kvtask_manager_for_async_probe(tracking_remote_match, local_blocks=0)
    try:
        executor = mgr._get_async_probe_executor()
        orig_adjust = executor._adjust_thread_count
        fail_once = [True]

        def flaky_adjust():
            if fail_once[0]:
                fail_once[0] = False
                raise RuntimeError("pthread_create failed")
            return orig_adjust()

        executor._adjust_thread_count = flaky_adjust

        # First submit enqueues work item into executor._work_queue, then fails thread spawn.
        with pytest.raises(RuntimeError, match="pthread_create failed"):
            mgr.prefetch_async(np.arange(0, 16, dtype=np.int64))
        assert mgr._async_probe_inflight == 0

        # Second submit succeeds and spawns worker, which pops stale item 0 first, then item 100.
        t2 = mgr.prefetch_async(np.arange(100, 116, dtype=np.int64))
        assert second_started.wait(timeout=2.0)

        # Drain stale item 0's queue message while t2 is STILL running!
        mgr._drain_async_prefetch_probes()
        assert probed_first_tokens == [100], "Stale rolled-back item must NEVER call remote_engine.match"
        assert mgr._async_probe_inflight == 1, "Stale item must NOT decrement inflight count for active t2"

        # Finish t2 cleanly.
        release_second.set()
        deadline = time.monotonic() + 2.0
        resp = {}
        while not resp and time.monotonic() < deadline:
            resp = mgr.try_wait([t2])
            if not resp:
                time.sleep(0.005)
        assert resp[t2].status == KVResponseStatus.SUCCESS
        assert mgr._async_probe_inflight == 0
    finally:
        release_second.set()
        mgr.shutdown()


def test_async_prefetch_probe_cancel_releases_seq_meta_and_uncertain_submit_fails_closed():
    import gc
    import weakref
    from flexkv.kvtask import TaskStatus

    first_started = threading.Event()
    release_first = threading.Event()

    def slow_remote_match(seq_meta, start_block=0):
        if int(seq_meta.token_ids[0]) == 0:
            first_started.set()
            release_first.wait(timeout=2.0)
        return SimpleNamespace(num_matched_blocks=4)

    mgr = _make_kvtask_manager_for_async_probe(slow_remote_match, local_blocks=0)
    try:
        # 1) Queued cancel immediately drops seq_meta reference so token arrays GC
        t1 = mgr.prefetch_async(np.arange(0, 16, dtype=np.int64))
        assert first_started.wait(timeout=2.0)

        t2 = mgr.prefetch_async(np.arange(100, 116, dtype=np.int64))
        seq_ref = weakref.ref(mgr.tasks[t2].async_probe_seq_holder[0])
        mgr._cancel_task(t2)
        gc.collect()
        assert seq_ref() is None, "Cancelled queued probe must release sequence_meta immediately"

        # 2) Uncertain submit() exception MUST stay RUNNING fail-closed (never abort
        #    plans or recycle Host blocks while backend worker may still write them)
        class _UncertainHandle:
            _handle = object()

            def submit(self, graph, task_end_op_id=-1):
                raise RuntimeError("post-enqueue IPC failure")

            def shutdown(self):
                pass

        class _NonEmptyGraph:
            graph_id = 777
            num_ops = 1
            _op_map = {}

        mgr.transfer_handles = [_UncertainHandle()]
        orig_get_locked = mgr.cache_engine._get_locked
        aborted = []

        def _non_empty_get_locked(**kw):
            _, mask, cb, op_cb, end_id = orig_get_locked(**kw)
            return _NonEmptyGraph(), mask, cb, op_cb, end_id

        mgr.cache_engine._get_locked = _non_empty_get_locked
        mgr._abort_task_plans = lambda task: aborted.append(task.task_id)

        release_first.set()
        deadline = time.monotonic() + 2.0
        while mgr._async_probe_inflight > 0 and time.monotonic() < deadline:
            mgr._drain_async_prefetch_probes()
            time.sleep(0.005)
        assert mgr._async_probe_inflight == 0
        assert aborted == [], "Uncertain submit failure must NOT abort plans / recycle Host blocks"
        assert mgr.tasks[t1].status == TaskStatus.RUNNING
        assert mgr.tasks[t1].transfer_failed is True
        assert mgr.graph_to_task[777] == t1
    finally:
        release_first.set()
        mgr.shutdown()
