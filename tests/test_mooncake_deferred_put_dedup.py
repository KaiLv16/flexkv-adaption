"""Pure-CPU unit tests for opt-in worker PUT dedup (1A) and moved-byte accounting."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flexkv.cache.cache_engine import GlobalCacheEngine
from flexkv.common.block import SequenceMeta
from flexkv.common.config import (
    CacheConfig,
    GLOBAL_CONFIG_FROM_ENV,
    ModelConfig,
    SWAPoolConfig,
)
from flexkv.common.request import PutMatchDisposition
from flexkv.common.transfer import DeviceType, TransferType
from flexkv.common.type import MatchResultAccel
from flexkv.external import mooncake_store_utils as mc_utils
from flexkv.external.mooncake_store_keys import PoolKind
from flexkv.transfer.backends import MooncakeStoreBackend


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


class _FakeMooncakePutRemote:
    """Stateless remote stub tracking synchronous match() invocations."""

    MATCHED_POS = "global"

    def __init__(self, *, defers_put_dedup_to_worker: bool, remote_kv_blocks: int = 0):
        self.defers_put_dedup_to_worker = defers_put_dedup_to_worker
        self.remote_kv_blocks = remote_kv_blocks
        self.match_calls = 0

    def match(self, sequence_meta: SequenceMeta, *, start_block: int = 0) -> MatchResultAccel:
        del start_block
        self.match_calls += 1
        kv_matched = min(self.remote_kv_blocks, sequence_meta.num_blocks)
        return MatchResultAccel(
            num_matched_blocks=kv_matched,
            kv_matched_blocks=kv_matched,
            swa_hit_blocks=0,
            last_node=None,
            last_node_matched_length=kv_matched,
            physical_blocks=np.arange(kv_matched, dtype=np.int64),
            matched_pos=self.MATCHED_POS,
        )

    def take(self, num_required_blocks: int, protected_node=None, strict: bool = True) -> np.ndarray:
        del protected_node, strict
        return np.zeros(num_required_blocks, dtype=np.int64)

    def recycle(self, physical_blocks: np.ndarray) -> None:
        del physical_blocks

    def lock_node(self, node) -> None:
        del node

    def unlock(self, node) -> None:
        del node


def _build_engine(monkeypatch, *, enable_swa: bool = False, remote_engine=None) -> GlobalCacheEngine:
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
        num_cpu_blocks=32,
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


def test_put_dedup_env_flag_defaults_opt_in_and_validates(monkeypatch):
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

    monkeypatch.delenv("FLEXKV_DEFER_REMOTE_PUT_DEDUP", raising=False)
    default_remote = mc_utils.MooncakeStoreCacheEngine(CacheConfig(tokens_per_block=TPB))
    assert default_remote.defers_put_dedup_to_worker is False

    monkeypatch.setenv("FLEXKV_DEFER_REMOTE_PUT_DEDUP", "1")
    enabled_remote = mc_utils.MooncakeStoreCacheEngine(CacheConfig(tokens_per_block=TPB))
    assert enabled_remote.defers_put_dedup_to_worker is True

    monkeypatch.setenv("FLEXKV_DEFER_REMOTE_PUT_DEDUP", "yes")
    with pytest.raises(ValueError, match="FLEXKV_DEFER_REMOTE_PUT_DEDUP must be 0 or 1"):
        mc_utils.MooncakeStoreCacheEngine(CacheConfig(tokens_per_block=TPB))


def test_put_1a_skips_remote_match_and_submits_full_prefix_for_worker_dedup(monkeypatch):
    remote = _FakeMooncakePutRemote(defers_put_dedup_to_worker=True, remote_kv_blocks=1)
    engine = _build_engine(monkeypatch, remote_engine=remote)
    cpu = engine.cpu_cache_engine

    tokens = _tokens(4, seed=11)
    prefix = tokens[: 2 * TPB]
    cpu_blocks_before = cpu.take(2)
    anchor = cpu.insert(_seq(prefix), cpu_blocks_before)
    pins_before = _locks(anchor)

    graph, mask, callback, _op_cbs, _end, disposition = engine.put(
        request_id=1,
        token_ids=tokens,
        token_mask=np.ones_like(tokens, dtype=bool),
        slot_mapping=np.arange(tokens.size, dtype=np.int64),
        dp_client_id=0,
        return_disposition=True,
    )

    assert remote.match_calls == 0
    assert disposition == PutMatchDisposition.READS_GPU
    assert mask[: 2 * TPB].sum() == 0
    assert mask[2 * TPB :].all()

    h2remote_ops = [op for op in graph._op_map.values() if op.transfer_type == TransferType.H2REMOTE]
    assert len(h2remote_ops) == 1
    h2r = h2remote_ops[0]
    assert len(h2r.src_block_ids) == 4
    assert np.array_equal(h2r.src_block_ids[:2], cpu_blocks_before)
    assert len(h2r.mooncake_store_block_hashes) == 4
    assert _locks(anchor) == pins_before + 1

    callback.abort()
    assert _locks(anchor) == pins_before


def test_put_1a_full_cpu_hit_returns_host_only_without_take_zero(monkeypatch):
    remote = _FakeMooncakePutRemote(defers_put_dedup_to_worker=True, remote_kv_blocks=4)
    engine = _build_engine(monkeypatch, remote_engine=remote)
    cpu = engine.cpu_cache_engine

    tokens = _tokens(4, seed=12)
    cpu_blocks = cpu.take(4)
    anchor = cpu.insert(_seq(tokens), cpu_blocks)
    pins_before = _locks(anchor)

    take_calls = []
    orig_take = cpu.take

    def _spy_take(*args, **kwargs):
        take_calls.append(kwargs.get("num_required_blocks", args[0] if args else -1))
        return orig_take(*args, **kwargs)

    monkeypatch.setattr(cpu, "take", _spy_take)

    graph, mask, callback, _op_cbs, _end, disposition = engine.put(
        request_id=2,
        token_ids=tokens,
        token_mask=np.ones_like(tokens, dtype=bool),
        slot_mapping=np.arange(tokens.size, dtype=np.int64),
        dp_client_id=0,
        return_disposition=True,
    )

    assert remote.match_calls == 0
    assert take_calls == []
    assert disposition == PutMatchDisposition.HOST_ONLY
    assert not mask.any()
    ops = list(graph._op_map.values())
    assert [op.transfer_type for op in ops] == [TransferType.H2REMOTE]
    assert np.array_equal(ops[0].src_block_ids, cpu_blocks)
    assert _locks(anchor) == pins_before + 1

    callback()
    assert _locks(anchor) == pins_before

    _g2, _m2, cb2, _oc2, _e2, disp2 = engine.put(
        request_id=3,
        token_ids=tokens,
        token_mask=np.ones_like(tokens, dtype=bool),
        slot_mapping=np.arange(tokens.size, dtype=np.int64),
        dp_client_id=0,
        return_disposition=True,
    )
    assert disp2 == PutMatchDisposition.HOST_ONLY
    assert _locks(anchor) == pins_before + 1
    cb2.abort()
    assert _locks(anchor) == pins_before


def test_put_1a_disabled_fallback_and_swa_reads_gpu_behavior(monkeypatch):
    remote_off = _FakeMooncakePutRemote(defers_put_dedup_to_worker=False, remote_kv_blocks=4)
    engine_off = _build_engine(monkeypatch, remote_engine=remote_off)
    tokens = _tokens(4, seed=13)
    engine_off.cpu_cache_engine.insert(_seq(tokens), engine_off.cpu_cache_engine.take(4))

    graph_off, mask_off, _cb, _oc, _end, disp_off = engine_off.put(
        request_id=4,
        token_ids=tokens,
        token_mask=np.ones_like(tokens, dtype=bool),
        slot_mapping=np.arange(tokens.size, dtype=np.int64),
        dp_client_id=0,
        return_disposition=True,
    )
    assert remote_off.match_calls == 1
    assert disp_off == PutMatchDisposition.ALREADY_CACHED
    assert graph_off.num_ops == 0
    assert not mask_off.any()

    # With opt-in 1A enabled and SWA enabled, full CPU hit still plans SWA D2H (READS_GPU).
    remote_swa = _FakeMooncakePutRemote(defers_put_dedup_to_worker=True, remote_kv_blocks=0)
    engine_swa = _build_engine(monkeypatch, enable_swa=True, remote_engine=remote_swa)
    tokens_swa = _tokens(3, seed=14)
    anchor_swa = engine_swa.cpu_cache_engine.insert(
        _seq(tokens_swa), engine_swa.cpu_cache_engine.take(3)
    )
    pins_before = _locks(anchor_swa)

    graph_swa, mask_swa, cb_swa, _oc_swa, _end_swa, disp_swa = engine_swa.put(
        request_id=5,
        token_ids=tokens_swa,
        token_mask=np.ones_like(tokens_swa, dtype=bool),
        slot_mapping=np.arange(tokens_swa.size, dtype=np.int64),
        dp_client_id=0,
        return_disposition=True,
    )
    assert remote_swa.match_calls == 0
    assert not mask_swa.any()
    assert disp_swa == PutMatchDisposition.READS_GPU
    assert any(op.transfer_type == TransferType.D2H and op.is_swa for op in graph_swa._op_map.values())
    assert any(op.transfer_type == TransferType.H2REMOTE and not op.is_swa for op in graph_swa._op_map.values())
    assert any(op.transfer_type == TransferType.H2REMOTE and op.is_swa for op in graph_swa._op_map.values())
    assert _locks(anchor_swa) == pins_before + 1
    cb_swa.abort()
    assert _locks(anchor_swa) == pins_before


def test_batch_put_with_written_and_backend_moved_bytes():
    class _FakeStore:
        def __init__(self, exist_states, put_states):
            self.exist_states = exist_states
            self.put_states = put_states
            self.put_keys = []

        def batch_is_exist(self, keys):
            return list(self.exist_states[: len(keys)])

        def batch_put_from(self, keys, ptrs, sizes):
            del ptrs, sizes
            self.put_keys.append(list(keys))
            return list(self.put_states[: len(keys)])

    client = mc_utils.MooncakeStoreClient.__new__(mc_utils.MooncakeStoreClient)
    client._is_setup = True
    client._config = SimpleNamespace(max_put_batch_bytes=0)

    # Empty input contract.
    assert client.batch_put_with_written([], [], []) == ([], [])

    # All keys deduped: block_results all True, written all False -> moved=0.
    client._store = _FakeStore([1, 1, 1], [])
    ok_all, written_all = client.batch_put_with_written(
        ["k0", "k1", "k2"], [100, 200, 300], [64, 64, 64]
    )
    assert ok_all == [True, True, True]
    assert written_all == [False, False, False]
    assert client._store.put_keys == []

    backend = object.__new__(MooncakeStoreBackend)
    backend.mooncake_client = client
    backend.pool_kind = PoolKind.KV
    backend.pp_rank = 0
    backend.pp_size = 1
    backend.node_layer_start = 0
    backend.node_layer_end = 0
    backend.total_layers = 0
    backend.block_size_bytes = 128
    backend._cpu_buffer = torch.zeros(16, dtype=torch.uint8)
    op = SimpleNamespace(
        valid_block_num=3,
        transfer_type=TransferType.H2REMOTE,
        transfer_op_id=1,
        transfer_graph_id=1,
        mooncake_store_block_hashes=["1", "2", "3"],
    )
    src = torch.tensor([0, 1, 2], dtype=torch.int64)
    dst = torch.tensor([0, 0, 0], dtype=torch.int64)
    block_results, moved = backend.transfer_blocks(None, op, src, dst)
    assert block_results == (True, True, True)
    assert moved == 0

    # Mixed: k0 deduped, k1 written ok, k2 failed -> moved counts only k1 (128 bytes).
    client._store = _FakeStore([1, 0, 0], [0, -1])
    block_results2, moved2 = backend.transfer_blocks(None, op, src, dst)
    assert block_results2 == (True, True, False)
    assert moved2 == 128


    # Two independent H2REMOTE ops share an SDK call but report their own bytes.
    other = SimpleNamespace(**vars(op))
    other.mooncake_store_block_hashes = ["4", "5", "6"]
    worker = SimpleNamespace(
        get_transfer_block_ids=lambda _op, pinned=False: (src, dst)
    )
    client._store = _FakeStore([1, 1, 1, 1, 0, 0], [0, -1])
    assert backend.try_transfer_batch(worker, [op, other]) == [
        ((True, True, True), 0),
        ((True, True, False), 128),
    ]


def test_remote_worker_launch_mooncake_batch_reports_written_bytes():
    from flexkv.transfer.workers.remote import CPURemoteTransferWorker

    worker = object.__new__(CPURemoteTransferWorker)
    worker._backend = SimpleNamespace(
        try_transfer_batch=lambda _w, _ops: [
            ((True, True, True), 0),
            ((True, True, False), 128),
        ]
    )
    worker._log_transfer_performance = lambda *a, **kw: None
    h2remote_ops = [
        SimpleNamespace(transfer_op_id=1, transfer_type=TransferType.H2REMOTE, valid_block_num=3),
        SimpleNamespace(transfer_op_id=2, transfer_type=TransferType.H2REMOTE, valid_block_num=3),
    ]
    h2remote_res = worker._launch_mooncake_batch(h2remote_ops)
    assert h2remote_res[1][0].transferred_bytes == 0
    assert h2remote_res[1][0].block_results == (True, True, True)
    assert h2remote_res[2][0].transferred_bytes == 128
    assert h2remote_res[2][0].block_results == (True, True, False)

    remote2h_ops = [
        SimpleNamespace(transfer_op_id=3, transfer_type=TransferType.REMOTE2H, valid_block_num=3),
        SimpleNamespace(transfer_op_id=4, transfer_type=TransferType.REMOTE2H, valid_block_num=3),
    ]
    remote2h_res = worker._launch_mooncake_batch(remote2h_ops)
    assert remote2h_res[3][0].transferred_bytes is None
    assert remote2h_res[4][0].transferred_bytes is None
