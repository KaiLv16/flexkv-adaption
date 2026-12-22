"""Standalone CPU unit tests for L2-assisted L3 prefetch min-uncached threshold."""

from __future__ import annotations

import ast
import copy
import os
from pathlib import Path
import queue
import threading
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE_ENGINE_PATH = ROOT / "flexkv" / "cache" / "cache_engine.py"
KVTASK_PATH = ROOT / "flexkv" / "kvtask.py"


def _extract_func(path: Path, fn_name: str, *, cls_name: str | None = None, env_extra=None):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    container = tree.body
    if cls_name is not None:
        cls_node = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name
        )
        container = cls_node.body
    fn_node = next(
        n for n in container if isinstance(n, ast.FunctionDef) and n.name == fn_name
    )
    fn_node.decorator_list = []
    fn_node.returns = None
    for arg in list(fn_node.args.args) + list(fn_node.args.kwonlyargs):
        arg.annotation = None
    env = {"os": os, "copy": copy, "np": np, "threading": threading}
    env.update(env_extra or {})
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(path), "exec"), env)
    return env[fn_name]


class _FakeStrategy:
    def __init__(self, *, ignore_gpu: bool = False, ignore_remote: bool = False):
        self.ignore_gpu = ignore_gpu
        self.ignore_remote = ignore_remote
        self.ignore_gds = False


class _DummyGlobalEngine:
    should_skip_remote_prefetch = _extract_func(
        CACHE_ENGINE_PATH, "should_skip_remote_prefetch", cls_name="GlobalCacheEngine"
    )
    _get_with_lockfree_remote_match = _extract_func(
        CACHE_ENGINE_PATH,
        "_get_with_lockfree_remote_match",
        cls_name="GlobalCacheEngine",
        env_extra={
            "SequenceMeta": object,
            "CacheStrategy": _FakeStrategy,
            "TransferOpGraph": object,
            "Any": object,
            "Callable": object,
            "Dict": dict,
            "List": list,
            "Optional": None,
            "Tuple": tuple,
        },
    )

    def __init__(self, *, tokens_per_block: int = 128, min_uncached: int = 0):
        self.tokens_per_block = tokens_per_block
        self._l3_prefetch_min_uncached_tokens = min_uncached
        self._cache_tree_lock = threading.RLock()
        self.index_accel = False
        self.use_mooncake_store_backend = True
        self.cpu_cache_engine = None
        self.ssd_cache_engine = None
        self.remote_cache_engine = SimpleNamespace(match=lambda *a, **kw: None)
        self.inflight_lockfree_matches = 0
        self._inflight_lockfree_matches = 0
        self.local_blocks = 0
        self.locked_calls = []
        self.remote_calls = []

    def _with_ignore_remote(self, strategy):
        return _FakeStrategy(ignore_gpu=strategy.ignore_gpu, ignore_remote=True)

    def match_cpu_ssd_remote(self, seq_meta, strategy):
        return (
            SimpleNamespace(num_matched_blocks=self.local_blocks, last_node=None),
            SimpleNamespace(num_matched_blocks=0, last_node=None),
            SimpleNamespace(num_matched_blocks=0, last_node=None),
        )

    def _get_locked(self, **kwargs):
        self.locked_calls.append(kwargs)
        return ("graph", np.zeros(1, dtype=np.bool_), lambda: None, {}, 0)


class _DummyFuture:
    pass


class _DummyExecutor:
    def __init__(self):
        self.submitted = 0

    def submit(self, fn):
        self.submitted += 1
        return _DummyFuture()


class _FakeKVTask(SimpleNamespace):
    async_probe_pending: bool = False


class _DummyKVTaskEngine:
    _KVTASK_ENV = {
        "Optional": None,
        "List": list,
        "Any": object,
        "Dict": dict,
        "Tuple": tuple,
        "TransferOpGraph": object,
        "DEFAULT_CACHE_STRATEGY": _FakeStrategy(),
        "resolve_get_cache_strategy": lambda use_mc, s: s,
        "GlobalCacheEngine": _DummyGlobalEngine,
        "KVTask": _FakeKVTask,
        "TaskType": SimpleNamespace(PREFETCH="prefetch"),
        "TaskStatus": SimpleNamespace(READY="ready"),
        "TransferType": SimpleNamespace(REMOTE2H="remote2h"),
    }
    _attach_prefetch_graph = _extract_func(
        KVTASK_PATH, "_attach_prefetch_graph", cls_name="KVTaskManager", env_extra=_KVTASK_ENV
    )
    _register_prefetch_task = _extract_func(
        KVTASK_PATH, "_register_prefetch_task", cls_name="KVTaskManager", env_extra=_KVTASK_ENV
    )
    _create_prefetch_task = _extract_func(
        KVTASK_PATH, "_create_prefetch_task", cls_name="KVTaskManager", env_extra=_KVTASK_ENV
    )

    def __init__(self, cache_engine: _DummyGlobalEngine):
        self.cache_engine = cache_engine
        self.tasks = {}
        self.prefetch_tasks = {}
        self.graph_to_task = {}
        self._async_probe_results = queue.SimpleQueue()
        self._remote_match_lock = threading.Lock()
        self._async_probe_inflight = 0
        self.executor = _DummyExecutor()

    def _can_async_prefetch_probe(self, strategy) -> bool:
        return True

    def _get_async_probe_executor(self):
        return self.executor

    def _gen_prefetch_key(self, token_ids, namespace):
        return (len(token_ids), tuple(namespace or ()))

    def _log_task_created(self, task):
        pass


class TestL2PrefetchMinUncachedTokens(unittest.TestCase):
    def test_parse_nonneg_int_env_and_threshold(self):
        parse_fn = _extract_func(CACHE_ENGINE_PATH, "_parse_nonneg_int_env")
        prev = os.environ.get("FLEXKV_L3_PREFETCH_MIN_UNCACHED_TOKENS")
        try:
            os.environ.pop("FLEXKV_L3_PREFETCH_MIN_UNCACHED_TOKENS", None)
            self.assertEqual(parse_fn("FLEXKV_L3_PREFETCH_MIN_UNCACHED_TOKENS", 0), 0)
            os.environ["FLEXKV_L3_PREFETCH_MIN_UNCACHED_TOKENS"] = "2048"
            self.assertEqual(parse_fn("FLEXKV_L3_PREFETCH_MIN_UNCACHED_TOKENS", 0), 2048)
            for bad in ("-128", "bad", ""):
                os.environ["FLEXKV_L3_PREFETCH_MIN_UNCACHED_TOKENS"] = bad
                self.assertEqual(parse_fn("FLEXKV_L3_PREFETCH_MIN_UNCACHED_TOKENS", 0), 0)
        finally:
            if prev is None:
                os.environ.pop("FLEXKV_L3_PREFETCH_MIN_UNCACHED_TOKENS", None)
            else:
                os.environ["FLEXKV_L3_PREFETCH_MIN_UNCACHED_TOKENS"] = prev

        # Legacy min_uncached=0: skips iff local_blocks >= block_end_idx
        eng0 = _DummyGlobalEngine(tokens_per_block=128, min_uncached=0)
        self.assertFalse(eng0.should_skip_remote_prefetch(960, 961))
        self.assertTrue(eng0.should_skip_remote_prefetch(961, 961))

        # min_uncached=2048 (16 blocks of 128)
        eng = _DummyGlobalEngine(tokens_per_block=128, min_uncached=2048)
        self.assertTrue(eng.should_skip_remote_prefetch(961, 961))   # 0 uncached
        self.assertTrue(eng.should_skip_remote_prefetch(946, 961))   # 15*128 = 1920 < 2048
        self.assertFalse(eng.should_skip_remote_prefetch(945, 961))  # 16*128 = 2048 >= 2048
        self.assertTrue(eng.should_skip_remote_prefetch(0, 10))      # total 1280 < 2048

    def test_kvtask_skips_remote_probe_when_l2_leaves_small_tail(self):
        eng = _DummyGlobalEngine(tokens_per_block=128, min_uncached=2048)
        eng._get_locked = lambda **kwargs: (
            eng.locked_calls.append(kwargs),
            (
                SimpleNamespace(graph_id=len(eng.locked_calls), _op_map={}),
                np.zeros(kwargs["block_end_idx"] * 128, dtype=np.bool_),
                SimpleNamespace(
                    prefetch_local_hit_blocks=eng.local_blocks,
                    cpu_matched_blocks=eng.local_blocks,
                ),
                {},
                0,
            ),
        )[1]
        eng._prepare_request = lambda token_ids, mask, slot, ns: SimpleNamespace(
            sequence_meta=SimpleNamespace(num_blocks=len(token_ids) // 128),
            block_start_idx=0,
            block_end_idx=len(token_ids) // 128,
            gpu_block_ids=slot,
        )

        engine = _DummyKVTaskEngine(eng)
        toks = np.arange(961 * 128, dtype=np.int64)

        # 1) L2 matches 953/961 blocks (gap=1024 < 2048) -> skips async L3 probe
        eng.local_blocks = 953
        engine._create_prefetch_task(1, toks, 0, ["ns"], swa_aware=False)
        self.assertEqual(engine.executor.submitted, 0)
        self.assertFalse(engine.tasks[1].async_probe_pending)
        self.assertEqual(engine.tasks[1].prefetch_local_hit_blocks, 953)
        self.assertEqual(eng.locked_calls[-1]["precomputed_remote_start"], 961)

        # 2) L2 matches 945/961 blocks (gap=2048 >= 2048) -> launches async L3 probe
        eng.local_blocks = 945
        engine._create_prefetch_task(2, toks, 0, ["ns"], swa_aware=False)
        self.assertEqual(engine.executor.submitted, 1)
        self.assertTrue(engine.tasks[2].async_probe_pending)

        # 3) swa_aware=True never skips remote probe even when full KV gap < 2048
        eng.local_blocks = 953
        engine._create_prefetch_task(3, toks, 0, ["ns"], swa_aware=True)
        self.assertEqual(engine.executor.submitted, 2)
        self.assertTrue(engine.tasks[3].async_probe_pending)

    def test_lockfree_remote_match_only_skips_when_ignore_gpu_true(self):
        eng = _DummyGlobalEngine(tokens_per_block=128, min_uncached=2048)
        eng.local_blocks = 953  # gap = 8 * 128 = 1024 < 2048
        remote_engine = SimpleNamespace(
            match=lambda seq, start_block=0: (
                eng.remote_calls.append(start_block),
                SimpleNamespace(num_matched_blocks=start_block),
            )[1]
        )
        seq_meta = SimpleNamespace(num_blocks=961)
        gpu_ids = np.zeros(961, dtype=np.int64)
        mask = np.ones(961 * 128, dtype=np.bool_)

        # 1) Prefetch path (ignore_gpu=True) skips remote_engine.match
        eng._get_with_lockfree_remote_match(
            1, seq_meta, 0, 961, gpu_ids, mask,
            _FakeStrategy(ignore_gpu=True), 0, remote_engine, False,
        )
        self.assertEqual(eng.remote_calls, [])
        self.assertEqual(eng.locked_calls[-1]["precomputed_remote_start"], 961)

        # 2) Compute GET path (ignore_gpu=False) still queries remote_engine.match
        eng._get_with_lockfree_remote_match(
            2, seq_meta, 0, 961, gpu_ids, mask,
            _FakeStrategy(ignore_gpu=False), 0, remote_engine, False,
        )
        self.assertEqual(eng.remote_calls, [953])


if __name__ == "__main__":
    unittest.main()
