"""Pure-CPU unit tests for lock-free stateless remote match (2A) and reset draining."""

from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from flexkv.cache.cache_engine import CacheStrategy, GlobalCacheEngine
from flexkv.common.block import SequenceMeta
from flexkv.common.config import (
    CacheConfig,
    GLOBAL_CONFIG_FROM_ENV,
    ModelConfig,
    SWAPoolConfig,
)
from flexkv.common.transfer import DeviceType, TransferType
from flexkv.common.type import MatchResultAccel
from flexkv.external import mooncake_store_utils as mc_utils
from flexkv.kvtask import KVTaskEngine


pytestmark = pytest.mark.unit

TPB = 16


def _tokens(num_blocks: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 50000, num_blocks * TPB, dtype=np.int64)


def _seq(tokens: np.ndarray) -> SequenceMeta:
    return SequenceMeta(token_ids=np.asarray(tokens, dtype=np.int64), tokens_per_block=TPB)


def _locks(node) -> int:
    if node is None:
        return 0
    getter = getattr(node, "get_lock_cnt", None)
    return getter() if getter is not None else node.lock_cnt


class _FakeMooncakeGetRemote:
    """Stateless remote stub tracking start_block and optional RPC hook."""

    MATCHED_POS = "global"

    def __init__(
        self,
        *,
        stateless_remote_match: bool = True,
        remote_kv_blocks: int = 0,
        remote_swa_blocks: int = 0,
        on_match=None,
    ):
        self.stateless_remote_match = stateless_remote_match
        self.remote_kv_blocks = remote_kv_blocks
        self.remote_swa_blocks = remote_swa_blocks
        self.on_match = on_match
        self.match_calls = []

    @property
    def swa_enabled(self) -> bool:
        return self.remote_swa_blocks > 0

    def match(self, sequence_meta: SequenceMeta, *, start_block: int = 0) -> MatchResultAccel:
        self.match_calls.append(start_block)
        if self.on_match is not None:
            self.on_match(sequence_meta, start_block)
        kv_matched = min(self.remote_kv_blocks, sequence_meta.num_blocks)
        if self.remote_swa_blocks > 0:
            joint = min(kv_matched, self.remote_swa_blocks)
            swa_hit = joint
        else:
            joint = kv_matched
            swa_hit = 0
        return MatchResultAccel(
            num_matched_blocks=joint,
            kv_matched_blocks=kv_matched,
            swa_hit_blocks=swa_hit,
            last_node=None,
            last_node_matched_length=joint,
            physical_blocks=np.arange(joint, dtype=np.int64),
            matched_pos=self.MATCHED_POS,
        )

    def match_swa_from_result(self, match_result, sequence_meta, upper_bound_blocks: int,
                              lock_for_load: bool = False):
        del sequence_meta, lock_for_load
        swa_hit = int(getattr(match_result, "swa_hit_blocks", 0) or 0) if match_result else 0
        if swa_hit <= 0 or upper_bound_blocks <= 0:
            return 0, -1, None
        return min(swa_hit, int(upper_bound_blocks)), 0, None

    def take(self, num_required_blocks: int, protected_node=None, strict: bool = True) -> np.ndarray:
        del protected_node, strict
        return np.zeros(num_required_blocks, dtype=np.int64)

    def recycle(self, physical_blocks: np.ndarray) -> None:
        del physical_blocks

    def lock_node(self, node) -> None:
        del node

    def unlock(self, node) -> None:
        del node

    def reset(self) -> None:
        pass


def _build_engine(
    monkeypatch,
    *,
    num_cpu_blocks: int = 32,
    enable_swa: bool = False,
    remote_engine=None,
) -> GlobalCacheEngine:
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "index_accel", False)
    swa_cfg = (
        SWAPoolConfig(
            enabled=True,
            num_slots=8,
            num_swa_layers=2,
            bytes_per_token_per_layer=8,
            pin_memory=False,
        )
        if enable_swa else None
    )
    cache_config = CacheConfig(
        tokens_per_block=TPB,
        enable_cpu=True,
        enable_ssd=False,
        num_cpu_blocks=num_cpu_blocks,
        num_remote_blocks=8,
        swa=swa_cfg,
    )
    cache_config.enable_remote = True
    if enable_swa:
        cache_config.enable_swa_transfer = True
    model_config = ModelConfig(num_layers=2, num_kv_heads=2, head_size=8, tp_size=1)
    engine = GlobalCacheEngine(cache_config, model_config)
    engine.use_mooncake_store_backend = True
    if remote_engine is not None:
        engine.remote_cache_engine = remote_engine
        engine.cache_engines[DeviceType.REMOTE] = remote_engine
    return engine


def test_lockfree_remote_match_env_flag_defaults_and_validates(monkeypatch):
    monkeypatch.setattr(
        mc_utils.MooncakeStoreConfig,
        "from_file",
        classmethod(lambda cls, cfg: SimpleNamespace(global_segment_size=0)),
    )
    monkeypatch.setattr(
        mc_utils,
        "MooncakeStoreClient",
        lambda cfg, query_only=False: SimpleNamespace(cfg=cfg, query_only=query_only),
    )

    monkeypatch.delenv("FLEXKV_LOCKFREE_REMOTE_MATCH", raising=False)
    default_remote = mc_utils.MooncakeStoreCacheEngine(CacheConfig(tokens_per_block=TPB))
    assert default_remote.stateless_remote_match is True

    monkeypatch.setenv("FLEXKV_LOCKFREE_REMOTE_MATCH", "0")
    disabled_remote = mc_utils.MooncakeStoreCacheEngine(CacheConfig(tokens_per_block=TPB))
    assert disabled_remote.stateless_remote_match is False

    monkeypatch.setenv("FLEXKV_LOCKFREE_REMOTE_MATCH", "invalid")
    with pytest.raises(ValueError, match="FLEXKV_LOCKFREE_REMOTE_MATCH must be 0 or 1"):
        mc_utils.MooncakeStoreCacheEngine(CacheConfig(tokens_per_block=TPB))


def test_get_2a_releases_cache_tree_lock_during_remote_match(monkeypatch):
    entered = threading.Event()
    release = threading.Event()

    remote = _FakeMooncakeGetRemote(stateless_remote_match=True, remote_kv_blocks=4)
    engine = _build_engine(monkeypatch, remote_engine=remote)

    def _blocking_match(seq_meta, _start_block):
        if seq_meta.num_blocks == 4:
            entered.set()
            assert release.wait(timeout=3.0)

    remote.on_match = _blocking_match

    tokens = _tokens(4, seed=21)
    mask = np.ones_like(tokens, dtype=bool)
    slots = np.zeros_like(tokens, dtype=np.int64)
    prefetch_strategy = CacheStrategy(ignore_gpu=True, ignore_gds=True)

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(engine.get, 10, tokens, mask, slots, 0, prefetch_strategy)
        assert entered.wait(timeout=3.0)

        other_tokens = _tokens(2, seed=22)
        put_graph, _m, put_cb, _oc, _end = engine.put(
            request_id=11,
            token_ids=other_tokens,
            token_mask=np.ones_like(other_tokens, dtype=bool),
            slot_mapping=np.arange(other_tokens.size, dtype=np.int64),
            dp_client_id=0,
            temp_cache_strategy=CacheStrategy(ignore_remote=True),
        )
        assert put_graph.num_ops > 0
        put_cb.abort()

        release.set()
        graph, return_mask, callback, _oc2, _end2 = fut.result(timeout=3.0)

    assert remote.match_calls == [0]
    assert return_mask.all()
    assert any(op.transfer_type == TransferType.REMOTE2H for op in graph._op_map.values())
    callback.abort()


def test_get_2a_pins_local_prefix_during_remote_match_and_unlocks_on_error(monkeypatch):
    tokens = _tokens(4, seed=23)
    prefix = tokens[: 2 * TPB]

    evict_attempts = {}
    remote = _FakeMooncakeGetRemote(stateless_remote_match=True, remote_kv_blocks=4)
    engine = _build_engine(monkeypatch, num_cpu_blocks=4, remote_engine=remote)
    cpu = engine.cpu_cache_engine

    prefix_blocks = cpu.take(2)
    anchor = cpu.insert(_seq(prefix), prefix_blocks)
    pins_before = _locks(anchor)

    def _try_evict_while_remote_matches(_seq_meta, _start_block):
        evict_attempts["locks_during_rpc"] = _locks(anchor)
        other = cpu.take(3, strict=False)
        evict_attempts["other_taken"] = len(other)
        cpu.recycle(other)

    remote.on_match = _try_evict_while_remote_matches
    prefetch_strategy = CacheStrategy(ignore_gpu=True, ignore_gds=True)
    _graph, return_mask, callback, _oc, _end = engine.get(
        request_id=12,
        token_ids=tokens,
        token_mask=np.ones_like(tokens, dtype=bool),
        slot_mapping=np.zeros_like(tokens, dtype=np.int64),
        dp_client_id=0,
        temp_cache_strategy=prefetch_strategy,
    )

    assert remote.match_calls == [2]
    assert evict_attempts["locks_during_rpc"] == pins_before + 1
    assert cpu.match(_seq(prefix)).num_matched_blocks == 2
    assert _locks(anchor) == pins_before + 1
    assert int(return_mask.sum()) == 2 * TPB
    callback.abort()
    assert _locks(anchor) == pins_before

    def _raise_rpc(_seq_meta, _start_block):
        evict_attempts["locks_before_raise"] = _locks(anchor)
        raise RuntimeError("boom")

    remote.on_match = _raise_rpc
    with pytest.raises(RuntimeError, match="boom"):
        engine.get(
            request_id=13,
            token_ids=tokens,
            token_mask=np.ones_like(tokens, dtype=bool),
            slot_mapping=np.zeros_like(tokens, dtype=np.int64),
            dp_client_id=0,
            temp_cache_strategy=prefetch_strategy,
        )
    assert evict_attempts["locks_before_raise"] == pins_before + 1
    assert _locks(anchor) == pins_before


def test_get_2a_truncates_on_unexpected_prefix_shrink_and_preserves_swa_start_zero(monkeypatch):
    tokens = _tokens(4, seed=24)
    prefix = tokens[: 2 * TPB]

    remote = _FakeMooncakeGetRemote(stateless_remote_match=True, remote_kv_blocks=4)
    engine = _build_engine(monkeypatch, remote_engine=remote)
    cpu = engine.cpu_cache_engine
    cpu.insert(_seq(prefix), cpu.take(2))
    remote.on_match = lambda _seq_meta, _start: cpu.reset()

    prefetch_strategy = CacheStrategy(ignore_gpu=True, ignore_gds=True)
    graph, return_mask, callback, _oc, _end = engine.get(
        request_id=14,
        token_ids=tokens,
        token_mask=np.ones_like(tokens, dtype=bool),
        slot_mapping=np.zeros_like(tokens, dtype=np.int64),
        dp_client_id=0,
        temp_cache_strategy=prefetch_strategy,
    )

    assert remote.match_calls == [2]
    assert graph.num_ops == 0
    assert not return_mask.any()
    callback.abort()

    swa_remote = _FakeMooncakeGetRemote(
        stateless_remote_match=True, remote_kv_blocks=4, remote_swa_blocks=4
    )
    swa_engine = _build_engine(monkeypatch, enable_swa=True, remote_engine=swa_remote)
    swa_cpu = swa_engine.cpu_cache_engine
    swa_cpu.insert(_seq(prefix), swa_cpu.take(2))
    swa_remote.on_match = lambda _seq_meta, _start: swa_cpu.reset()

    g_swa, mask_swa, cb_swa, _oc_swa, _end_swa = swa_engine.get(
        request_id=15,
        token_ids=tokens,
        token_mask=np.ones_like(tokens, dtype=bool),
        slot_mapping=np.zeros_like(tokens, dtype=np.int64),
        dp_client_id=0,
        temp_cache_strategy=prefetch_strategy,
        swa_aware=True,
    )
    assert swa_remote.match_calls == [0]
    assert int(mask_swa.sum()) == 4 * TPB
    assert any(op.transfer_type == TransferType.REMOTE2H and not op.is_swa for op in g_swa._op_map.values())
    assert any(op.transfer_type == TransferType.REMOTE2H and op.is_swa for op in g_swa._op_map.values())
    cb_swa.abort()


def test_get_2a_blocks_reset_while_inflight_and_skips_unlock_after_direct_reset(monkeypatch):
    tokens = _tokens(4, seed=25)
    prefix = tokens[: 2 * TPB]
    entered = threading.Event()
    release = threading.Event()

    remote = _FakeMooncakeGetRemote(stateless_remote_match=True, remote_kv_blocks=4)
    engine = _build_engine(monkeypatch, remote_engine=remote)
    cpu = engine.cpu_cache_engine
    cpu.insert(_seq(prefix), cpu.take(2))

    task_mgr = object.__new__(KVTaskEngine)
    task_mgr.tasks = {}
    task_mgr.prefetch_jobs = {}
    task_mgr.prefetch_tasks = {}
    task_mgr.graph_to_task = {}
    task_mgr.uncompleted_ops = {}
    task_mgr.uncompleted_op_results = {}
    task_mgr.uncompleted_graphs = {}
    task_mgr._terminal_tasks = {}
    task_mgr.cache_engine = engine
    task_mgr._prefetch = None
    task_mgr._runtime = None

    def _blocking_match(seq_meta, _start_block):
        if seq_meta.num_blocks == 4:
            entered.set()
            assert release.wait(timeout=3.0)

    remote.on_match = _blocking_match
    prefetch_strategy = CacheStrategy(ignore_gpu=True, ignore_gds=True)

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(
            engine.get,
            16,
            tokens,
            np.ones_like(tokens, dtype=bool),
            np.zeros_like(tokens, dtype=np.int64),
            0,
            prefetch_strategy,
        )
        assert entered.wait(timeout=3.0)
        assert engine.inflight_lockfree_matches == 1
        with pytest.raises(RuntimeError, match="lock-free"):
            engine.reset()
        with pytest.raises(RuntimeError, match="lock-free"):
            KVTaskEngine.reset_cache(task_mgr)

        release.set()
        _g, _m, cb, _oc, _end = fut.result(timeout=3.0)
    assert engine.inflight_lockfree_matches == 0
    cb.abort()
    KVTaskEngine.reset_cache(task_mgr)

    unlocked_stale_nodes = []
    orig_unlock = cpu.unlock
    pre_reset_anchor = cpu.insert(_seq(prefix), cpu.take(2))

    def _spy_unlock(node):
        if node is pre_reset_anchor:
            unlocked_stale_nodes.append(node)
        return orig_unlock(node)

    monkeypatch.setattr(cpu, "unlock", _spy_unlock)
    remote.on_match = lambda _seq_meta, _start: cpu.reset()
    g2, m2, cb2, _oc2, _end2 = engine.get(
        request_id=17,
        token_ids=tokens,
        token_mask=np.ones_like(tokens, dtype=bool),
        slot_mapping=np.zeros_like(tokens, dtype=np.int64),
        dp_client_id=0,
        temp_cache_strategy=prefetch_strategy,
    )
    assert unlocked_stale_nodes == []
    assert engine.inflight_lockfree_matches == 0
    assert g2.num_ops == 0
    assert not m2.any()
    cb2.abort()



def test_prefetch_plan_remains_visible_to_reset_until_task_registration(monkeypatch):
    remote = _FakeMooncakeGetRemote(stateless_remote_match=True, remote_kv_blocks=4)
    engine = _build_engine(monkeypatch, remote_engine=remote)
    tokens = _tokens(4)
    task_mgr = object.__new__(KVTaskEngine)
    task_mgr.cache_engine = engine
    task_mgr.tasks = {}
    task_mgr.prefetch_tasks = {}
    task_mgr.graph_to_task = {}
    task_mgr._gen_prefetch_key = lambda *_: 1
    task_mgr._log_task_created = lambda _: None
    original_get = engine.get

    def get_then_reset(*args, **kwargs):
        plan = original_get(*args, **kwargs)
        assert engine.inflight_lockfree_matches == 0
        assert not task_mgr.tasks
        with pytest.raises(RuntimeError, match="1 prefetch task"):
            task_mgr.reset_cache()
        with pytest.raises(RuntimeError, match="1 prefetch task"):
            task_mgr._clear_cpu_cache()
        return plan

    monkeypatch.setattr(engine, "get", get_then_reset)
    task_mgr.create_prefetch_task(18, tokens, 0)
    try:
        assert task_mgr._prefetch_task_plans == 0
        assert task_mgr.tasks[18].graph.num_ops > 0
        with pytest.raises(RuntimeError, match="1 task"):
            task_mgr.reset_cache()
    finally:
        task_mgr.tasks[18].callback.abort()
