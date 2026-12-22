"""CPU protocol tests using the real Linux eventfd counter (no GPU DMA)."""

import os
import copy
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from flexkv.integration.sglang.comm import FlexKVLayerDoneCounter, FlexKVScatterChannel
from flexkv.integration.sglang.connector import FlexKVConnector

pytestmark = pytest.mark.unit


@pytest.fixture
def connector():
    c = FlexKVConnector.__new__(FlexKVConnector)
    c.enable_layerwise = True
    c.page_size = 1
    c.layer_done_counter = FlexKVLayerDoneCounter(3)
    c.layer_done_counter.wait_timeout_s = 0.1
    c._sync_ctx = SimpleNamespace(
        is_sync_leader=True, needs_sync=False, world_rank=0,
        should_send_slot_mapping_to_remote=False,
    )
    c.kv_manager = MagicMock()
    c.kv_manager.launch.return_value = [900]
    c._swa_kv_pool = None
    c._pending_lookups = {}
    c._pending_lookup_contexts = {}
    c._prepared_layerwise_loads = {}
    c._layerwise_batch_launch_error = None
    c._launched_load_tids = []
    c._launched_load_contexts = {}
    c._prefetch_contexts = {}
    c._ongoing_prefetches = {}
    c._inflight_loads = {}
    c._completed_layerwise = []
    c._inflight_stores = {}
    c._log_cache_op = MagicMock()
    yield c
    for event in c.layer_done_counter.events:
        event.close()


def prepare(c, rid, tid, size=4, defer=True):
    c._pending_lookups[rid] = tid
    return c.start_load_kv_layerwise(
        rid, torch.arange(tid * 10, tid * 10 + size), defer_launch=defer
    )


def consume(c, producer):
    event = c.layer_done_counter.events[producer]
    for layer, fd in enumerate(event.load_event_fds):
        os.eventfd_write(fd, 1)
        c.layer_done_counter.wait_until(layer)
    assert c.layer_done_counter.consumer_index == -1


def test_batch_lookup_shares_results_once_and_preserves_pending_ownership(connector):
    c = connector
    c.page_size = 2
    c._pending_lookups["hit"] = 40
    c._prefetch_result_sessions = {"hit": "prefetch-handle"}
    c.kv_manager.get_match.side_effect = [
        (41, np.array([False, False, True, True])),
        (42, np.array([False, False, True, False])),
        RuntimeError("lookup failed"),
    ]
    c._sync_ctx.needs_sync = True
    c._sync_ctx.scatter = MagicMock(side_effect=lambda payload, **_: payload)
    queries = [
        (key, lambda: [10, 11, 12, 13], 2, 4, key, ["namespace"])
        for key in ("hit", "short", "failed")
    ]

    assert c.lookup_kv_batch(queries) == [(41, 2), (42, 0), (-1, 0)]
    payload, = c._sync_ctx.scatter.call_args.args
    c._sync_ctx.scatter.assert_called_once_with(
        payload, channel=FlexKVScatterChannel.LOOKUP_BATCH
    )
    assert c.kv_manager.get_match.call_count == 3
    for call in c.kv_manager.get_match.call_args_list:
        assert call.kwargs["token_mask"].tolist() == [False, False, True, True]
        assert call.kwargs["namespace"] == ["namespace"]
    assert c._pending_lookups == {"hit": 41}
    c.kv_manager.release_prefetch.assert_called_once_with("prefetch-handle")
    assert [call.args[0] for call in c.kv_manager.cancel.call_args_list] == [[42], [40]]
    c.kv_manager.launch.assert_not_called()

    def follower_tokens():
        pytest.fail("The follower must not build query tokens")

    c._sync_ctx.is_sync_leader = False
    c._sync_ctx.scatter = MagicMock(return_value=payload)
    c.kv_manager.get_match.reset_mock()
    c._pending_lookups.clear()
    assert c.lookup_kv_batch([]) == []
    follower_queries = [(q[0], follower_tokens, *q[2:]) for q in queries]
    assert c.lookup_kv_batch(follower_queries) == [(41, 2), (42, 0), (-1, 0)]
    c._sync_ctx.scatter.assert_called_once()
    c.kv_manager.get_match.assert_not_called()
    assert c._pending_lookups == {"hit": 41}


@pytest.mark.parametrize("local_ready", [False, True])
@pytest.mark.parametrize("needs_sync", [False, True])
def test_allocation_readiness_votes_before_restore(connector, local_ready, needs_sync):
    connector._sync_ctx.needs_sync = needs_sync
    connector._sync_ctx.all_reduce_min = MagicMock(return_value=0)
    assert connector.sync_load_ready(local_ready) is (False if needs_sync else local_ready)
    if needs_sync:
        connector._sync_ctx.all_reduce_min.assert_called_once_with(int(local_ready))
    else:
        connector._sync_ctx.all_reduce_min.assert_not_called()


def test_admitted_batch_launches_once_and_consumes_one_signal_per_layer(connector):
    c = connector
    for round_id in range(5):  # rotate through the counter ring more than once
        tids = [round_id * 10 + i for i in range(1, 4)]
        rids = [f"r{tid}" for tid in tids]
        pids = [prepare(c, rid, tid, size=i + 2)[1]
                for i, (rid, tid) in enumerate(zip(rids, tids))]
        assert len(set(pids)) == 1
        assert c.kv_manager.launch.call_count == round_id
        assert c.layer_done_counter.events[pids[0]].wait_remaining == [3] * 3
        c.flush_layerwise_loads(["gpu-hit", *rids, "uncached"])
        call = c.kv_manager.launch.call_args.kwargs
        assert call["task_ids"] == tids
        assert [m.numel() for m in call["slot_mappings"]] == [2, 3, 4]
        assert call["as_batch"] and call["layerwise_transfer"]
        assert call["counter_id"] == pids[0]
        assert c.layer_done_counter.events[pids[0]].wait_remaining == [1] * 3
        assert not c._prepared_layerwise_loads
        consume(c, pids[0])
    assert c.kv_manager.launch.call_count == 5


def test_empty_batch_has_no_rpc(connector):
    connector.flush_layerwise_loads(["gpu-hit"])
    connector.kv_manager.launch.assert_not_called()


def test_legacy_immediate_api_keeps_per_request_signals(connector):
    c = connector
    _, producer = prepare(c, "a", 1, defer=False)
    prepare(c, "b", 2, defer=False)
    assert c.kv_manager.launch.call_count == 2
    assert c.layer_done_counter.events[producer].wait_remaining == [2] * 3
    c.flush_layerwise_loads(["a", "b"])
    for layer, fd in enumerate(c.layer_done_counter.events[producer].load_event_fds):
        os.eventfd_write(fd, 2)
        c.layer_done_counter.wait_until(layer)


def test_cancel_prepared_member_retains_other_destinations(connector):
    c = connector
    _, producer = prepare(c, "a", 1)
    prepare(c, "b", 2)
    c.release_pending("a")
    c.kv_manager.cancel.assert_called_once_with([1])
    assert c.layer_done_counter.events[producer].wait_remaining == [1] * 3
    c.flush_layerwise_loads(["b"])
    assert c.kv_manager.launch.call_args.kwargs["task_ids"] == [2]
    consume(c, producer)


def test_reset_cancels_unsubmitted_members_and_reuses_counter(connector):
    c = connector
    prepare(c, "a", 1)
    prepare(c, "b", 2)
    c.reset()
    assert c.kv_manager.cancel.call_count == 2
    c.kv_manager.launch.assert_not_called()
    assert not c._prepared_layerwise_loads
    _, producer = prepare(c, "c", 3)
    c.flush_layerwise_loads(["c"])
    consume(c, producer)


@pytest.mark.parametrize("rids", [["a"], ["a", "a", "b"], ["b", "a"]])
def test_invalid_admission_never_submits_dma(connector, rids):
    c = connector
    prepare(c, "a", 1)
    prepare(c, "b", 2)
    with pytest.raises(RuntimeError):
        c.flush_layerwise_loads(rids)
    c.kv_manager.launch.assert_not_called()
    assert len(c._prepared_layerwise_loads) == 2
    c.reset()


def test_other_rank_rejection_retains_prepared_batch(connector):
    c = connector
    prepare(c, "a", 1)
    c._sync_ctx.needs_sync = True
    c._sync_ctx.scatter = MagicMock(side_effect=lambda payload, **kw: payload)
    c._sync_ctx.all_reduce_min = MagicMock(return_value=0)
    with pytest.raises(RuntimeError, match="Another rank"):
        c.flush_layerwise_loads(["a"])
    c.kv_manager.launch.assert_not_called()
    assert len(c._prepared_layerwise_loads) == 1


def test_launch_transport_failure_cannot_free_potential_dma_targets(connector):
    c = connector
    prepare(c, "a", 1)
    c.kv_manager.launch.side_effect = OSError("reply lost")
    with pytest.raises(RuntimeError, match="reply lost"):
        c.flush_layerwise_loads(["a"])
    for action in [lambda: c.release_pending("a"), c.reset,
                   lambda: c.flush_layerwise_loads(["a"])]:
        with pytest.raises(RuntimeError):
            action()
    assert "a" in c._prepared_layerwise_loads
    c.kv_manager.cancel.assert_not_called()


@pytest.mark.parametrize("case", [None, "individual", "batch", "empty", "slots", "registration"])
def test_four_rank_protocol_agrees_before_single_leader_launch(case):
    # Synchronous collectives are simulated; eventfd state is real on each rank.
    fixtures = [connector.__wrapped__() for _ in range(4)]
    ranks = [next(f) for f in fixtures]
    barrier = threading.Barrier(4, timeout=5)
    payload = [None]
    votes = [None] * 4
    mismatch = case if case != "individual" else None
    def context(rank):
        def scatter(value, **kwargs):
            if rank == 0:
                payload[0] = value
            barrier.wait()
            result = copy.deepcopy(payload[0])
            barrier.wait()
            return result
        def reduce_min(value):
            votes[rank] = value
            barrier.wait()
            result = min(votes)
            barrier.wait()
            return result
        return SimpleNamespace(
            is_sync_leader=rank == 0, needs_sync=True, world_rank=rank,
            should_send_slot_mapping_to_remote=False,
            scatter=scatter, all_reduce_min=reduce_min,
        )
    for i, c in enumerate(ranks):
        c._sync_ctx = context(i)
        c._cache_layer_split = True
        c._sync_ctx.scatter = MagicMock(wraps=c._sync_ctx.scatter)
        c._sync_ctx.all_reduce_min = MagicMock(wraps=c._sync_ctx.all_reduce_min)
    if mismatch == "registration":
        counter = ranks[2].layer_done_counter
        register = counter.register_task_with_explicit_counter_id

        def reject_second(task_id, producer_id):
            if task_id == 2:
                raise RuntimeError("injected registration failure")
            register(task_id, producer_id)

        counter.register_task_with_explicit_counter_id = reject_second

    def run(rank):
        c = ranks[rank]
        work = [("a", 1), ("b", 2), ("c", 3)]
        if mismatch == "empty" and rank == 2:
            work = []
        items = []
        for rid, tid in work:
            c._pending_lookups[rid] = tid
            start = tid * 10 + (100 if mismatch == "slots" and rank == 2 and tid == 2 else 0)
            items.append((rid, torch.arange(start, start + 4)))
        if mismatch in ("empty", "slots", "registration"):
            with pytest.raises(RuntimeError, match="preparation rejected"):
                c.prepare_layerwise_loads(items)
            assert not c._prepared_layerwise_loads
            assert not c._pending_lookups
            assert c.layer_done_counter.consumer_index == -1
            c._sync_ctx.scatter.assert_called_once()
            assert c._sync_ctx.all_reduce_min.call_count == 2  # preflight and rollback
            return
        if case == "individual":
            for rid, slots in items:
                loaded, _ = c.start_load_kv_layerwise(rid, slots, defer_launch=True)
                assert loaded == slots.numel()
            assert c._sync_ctx.scatter.call_count == len(items)
            assert [call.args for call in c._sync_ctx.all_reduce_min.call_args_list] == [
                (1,),
            ] * len(items)
        else:
            c.prepare_layerwise_loads(items)
            c._sync_ctx.scatter.assert_called_once()
            c._sync_ctx.all_reduce_min.assert_called_once_with(1)
        producers = {p.producer_id for p in c._prepared_layerwise_loads.values()}
        assert len(producers) == 1
        producer = producers.pop()
        rids = ["a", "b"] if mismatch and rank == 2 else ["a", "b", "c"]
        if mismatch:
            with pytest.raises(RuntimeError):
                c.flush_layerwise_loads(rids)
        else:
            c.flush_layerwise_loads(rids)
            consume(c, producer)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(run, range(4)))
        assert ranks[0].kv_manager.launch.call_count == (0 if mismatch else 1)
        if mismatch in ("empty", "slots", "registration"):
            assert [call.args[0] for call in ranks[0].kv_manager.cancel.call_args_list] == [[1], [2], [3]]
        for c in ranks[1:]:
            c.kv_manager.launch.assert_not_called()
    finally:
        for f in fixtures:
            next(f, None)


def test_cp_sync_restore_with_layerwise_worker(connector):
    c = connector
    c.model_config = SimpleNamespace(num_layers=3)
    c._sync_ctx.all_reduce_min = MagicMock(side_effect=lambda value: value)
    c._cache_layer_split = True
    c._invalidate_layer_split_cache = MagicMock()
    c._pending_lookups["r"] = 71

    def launch(**kwargs):
        assert kwargs["layerwise_transfer"] and kwargs["task_ids"] == [71]
        event = c.layer_done_counter.events[kwargs["counter_id"]]
        for fd in event.load_event_fds:
            os.eventfd_write(fd, 1)
        return [900]

    c.kv_manager.launch.side_effect = launch
    assert c.retrieve_kv("r", torch.arange(4)) == 4
    c._invalidate_layer_split_cache.assert_called_once()
    assert c.layer_done_counter.consumer_index == -1
    assert c._launched_load_tids == [900]


def test_cp_immediate_launch_failure_retains_counter(connector):
    c = connector
    c._cache_layer_split = True
    c._invalidate_layer_split_cache = MagicMock()
    c._sync_ctx.all_reduce_min = MagicMock(side_effect=lambda value: value)
    c.kv_manager.launch.side_effect = OSError("reply lost")
    with pytest.raises(OSError, match="reply lost"):
        prepare(c, "a", 1, defer=False)
    c._sync_ctx.all_reduce_min.assert_called_with(0)
    assert c.layer_done_counter.consumer_index >= 0
    with pytest.raises(RuntimeError):
        c.reset()


def test_cp_whole_restore_retains_task_until_terminal(connector):
    c = connector
    c.enable_layerwise = False
    c._cache_layer_split = True
    c._invalidate_layer_split_cache = MagicMock()
    c._sync_ctx.all_reduce_min = MagicMock(side_effect=lambda value: value)
    c._sync_ctx.cp_agrees = MagicMock(return_value=True)
    c._pending_lookups["r"] = 71
    c.kv_manager.wait.return_value = {}
    with pytest.raises(RuntimeError, match="uncertain"):
        c.retrieve_kv("r", torch.arange(4))
    assert c.kv_manager.launch.call_args.kwargs["task_ids"] == [71]
    assert not c.kv_manager.launch.call_args.kwargs["as_batch"]
    c.kv_manager.wait.assert_called_with([71], timeout=30.0, completely=True)
    assert c._launched_load_tids == [71]
    c._sync_ctx.all_reduce_min.assert_called_with(-1)

def test_cp_whole_restore_rejects_slots_before_launch(connector):
    connector.enable_layerwise = False
    connector._cache_layer_split = True
    connector._sync_ctx.cp_agrees = MagicMock(return_value=False)
    connector._sync_ctx.all_reduce_min = MagicMock(side_effect=lambda value: value)
    connector._pending_lookups["r"] = 71
    with pytest.raises(RuntimeError, match="disagree on H2D slots"):
        connector.retrieve_kv("r", torch.arange(4))
    connector.kv_manager.cancel.assert_called_once_with([71])
    connector.kv_manager.launch.assert_not_called()


def test_cp_sync_restore_leaves_existing_prepared_batch_intact(connector):
    c = connector
    c._cache_layer_split = True
    c._invalidate_layer_split_cache = MagicMock()
    c._sync_ctx.all_reduce_min = MagicMock(side_effect=lambda value: value)
    prepare(c, "first", 1)
    c._invalidate_layer_split_cache.assert_not_called()
    c._pending_lookups["second"] = 2
    with pytest.raises(RuntimeError, match="active layerwise batch"):
        c.retrieve_kv("second", torch.arange(4))
    assert list(c._prepared_layerwise_loads) == ["first"]
    assert c._pending_lookups["second"] == 2
    c.kv_manager.launch.assert_not_called()



def test_restore_hook_alone_does_not_enable_cache_layer_split(connector):
    connector.enable_layerwise = False
    connector._invalidate_layer_split_cache = MagicMock()
    connector._pending_lookups["r"] = 71
    connector.kv_manager.wait.return_value = {71: SimpleNamespace(status="success")}

    assert connector.retrieve_kv("r", torch.arange(4)) == 4
    connector._invalidate_layer_split_cache.assert_called_once()
    assert connector.kv_manager.launch.call_args.kwargs["as_batch"]
    assert not connector.kv_manager.wait.call_args.kwargs["completely"]


def _setup_four_rank_connectors(ranks):
    barrier = threading.Barrier(4, timeout=5)
    box = {}
    votes = {}

    def _make_context(rank):
        def _scatter(value, **kwargs):
            ch = kwargs.get("channel")
            if rank == 0:
                box[ch] = copy.deepcopy(value)
            barrier.wait()
            out = copy.deepcopy(box[ch])
            barrier.wait()
            return out

        def _all_reduce_min(value):
            votes[rank] = value
            barrier.wait()
            out = min(votes.values())
            barrier.wait()
            return out

        return SimpleNamespace(
            is_sync_leader=(rank == 0),
            needs_sync=True,
            world_rank=rank,
            should_send_slot_mapping_to_remote=False,
            scatter=MagicMock(side_effect=_scatter),
            all_reduce_min=MagicMock(side_effect=_all_reduce_min),
        )

    for idx, c in enumerate(ranks):
        c._sync_ctx = _make_context(idx)
        c._cache_layer_split = True
        c._invalidate_layer_split_cache = MagicMock()


def test_prepare_and_flush_layerwise_loads_collapses_collectives_and_handles_errors():
    """Fused prepare_and_flush_layerwise_loads runs 1 manifest scatter + 1 ready vote +
    1 result scatter (3 collectives vs 5), rolls back cleanly on preflight mismatch,
    and coordinates empty-step participation across ranks.
    """
    for mismatch in (False, True):
        fixtures = [connector.__wrapped__() for _ in range(4)]
        ranks = [next(f) for f in fixtures]
        _setup_four_rank_connectors(ranks)
        for c in ranks:
            c._pending_lookups = {"a": 1, "b": 2}

        def run(rank):
            c = ranks[rank]
            items = [("a", torch.arange(4)), ("b", torch.arange(4))]
            if mismatch and rank == 2:
                items = [("a", torch.arange(8)), ("b", torch.arange(4))]
            if mismatch:
                with pytest.raises(RuntimeError, match="preparation rejected"):
                    c.prepare_and_flush_layerwise_loads(items)
                assert not c._layerwise_batch_launch_error
                assert c._sync_ctx.scatter.call_count == 1
                assert c._sync_ctx.all_reduce_min.call_count == 2  # ready + rollback
                assert not c._pending_lookups
                assert c.layer_done_counter.consumer_index == -1
                assert c._launched_load_tids == []
            else:
                c.prepare_and_flush_layerwise_loads(items)
                assert c._layerwise_batch_launch_error is None
                # 1 manifest scatter + 1 result scatter, 1 ready all_reduce_min!
                assert c._sync_ctx.scatter.call_count == 2
                assert c._sync_ctx.all_reduce_min.call_count == 1
                assert not c._pending_lookups
                if rank == 0:
                    assert c._launched_load_tids == [900]
                else:
                    assert c._launched_load_tids == []
                consume(c, c.layer_done_counter.consumer_index)

        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(run, range(4)))
            assert ranks[0].kv_manager.launch.call_count == (0 if mismatch else 1)
            for c in ranks[1:]:
                c.kv_manager.launch.assert_not_called()
            if mismatch:
                assert [
                    call.args[0] for call in ranks[0].kv_manager.cancel.call_args_list
                ] == [[1], [2]]
        finally:
            for f in fixtures:
                next(f, None)

    # Empty-vs-empty and non-empty-vs-empty (both directions) with allow_empty=True:
    # verifies ranks meet on LAYERWISE_MANIFEST scatter and fail fast without deadlock.
    for empty_case in ("all_empty", "leader_only", "follower_only"):
        fixtures = [connector.__wrapped__() for _ in range(4)]
        ranks = [next(f) for f in fixtures]
        _setup_four_rank_connectors(ranks)
        for c in ranks:
            c._pending_lookups = {"a": 1}

        def run_empty(rank):
            c = ranks[rank]
            if empty_case == "all_empty":
                items = []
            elif empty_case == "leader_only":
                items = [("a", torch.arange(4))] if rank == 0 else []
            else:
                items = [("a", torch.arange(4))] if rank == 2 else []
            if empty_case == "all_empty":
                c.prepare_and_flush_layerwise_loads(items, allow_empty=True)
                assert c._layerwise_batch_launch_error is None
                assert c._sync_ctx.scatter.call_count == 1
                assert c._sync_ctx.all_reduce_min.call_count == 1
            else:
                with pytest.raises(RuntimeError, match="preparation rejected"):
                    c.prepare_and_flush_layerwise_loads(items, allow_empty=not items)
                assert not c._layerwise_batch_launch_error
                assert c._sync_ctx.scatter.call_count == 1
                assert c._sync_ctx.all_reduce_min.call_count == 2
            assert c._launched_load_tids == []

        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(run_empty, range(4)))
            assert ranks[0].kv_manager.launch.call_count == 0
            if empty_case == "leader_only":
                assert [
                    call.args[0] for call in ranks[0].kv_manager.cancel.call_args_list
                ] == [[1]]
            elif empty_case == "follower_only":
                assert "a" not in ranks[2]._pending_lookups
        finally:
            for f in fixtures:
                next(f, None)


@pytest.mark.parametrize(
    ("exc_factory", "expected_error"),
    [
        (lambda: TimeoutError(), "TimeoutError"),
        (lambda: RuntimeError("ipc launch boom"), "ipc launch boom"),
    ],
)
def test_prepare_and_flush_layerwise_loads_launch_failure_is_fail_closed(
    exc_factory, expected_error
):
    """Launch failures (including empty-message exceptions) keep fail-closed state across ranks."""
    fixtures = [connector.__wrapped__() for _ in range(4)]
    ranks = [next(f) for f in fixtures]
    _setup_four_rank_connectors(ranks)
    for c in ranks:
        c._pending_lookups = {"a": 1, "b": 2}
    ranks[0].kv_manager.launch.side_effect = exc_factory()

    def run(rank):
        c = ranks[rank]
        items = [("a", torch.arange(4)), ("b", torch.arange(4))]
        with pytest.raises(RuntimeError, match=f"Layerwise batch launch failed: {expected_error}"):
            c.prepare_and_flush_layerwise_loads(items)
        assert c._layerwise_batch_launch_error == expected_error
        assert not c._pending_lookups
        with pytest.raises(RuntimeError, match="unacknowledged layerwise batch launch"):
            c.reset()

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(run, range(4)))
        ranks[0].kv_manager.launch.assert_called_once()
        ranks[0].kv_manager.cancel.assert_not_called()
    finally:
        for f in fixtures:
            next(f, None)


class _StubLayerEvent:
    def __init__(self):
        self._finished = True
        self._wait_started = False
        self._pending = 0
        self.wait_remaining = []

    def reset_for_new_transfer(self):
        self._finished = False
        self._wait_started = False
        self._pending = 0
        self.wait_remaining = []

    def add_transfer(self):
        self._pending += 1

    def remove_transfer(self):
        self._pending = max(0, self._pending - 1)

    def pending_transfers(self):
        return self._pending

    def mark_reusable(self):
        self._finished = True
        self._wait_started = False
        self._pending = 0


class _StubLayerDoneCounter:
    def __init__(self, num_counters=3, num_layers=2):
        self.num_counters = num_counters
        self.num_layers = num_layers
        self.events = [_StubLayerEvent() for _ in range(num_counters)]
        self.producer_index = num_counters - 1
        self.consumer_index = -1
        self._task_to_producer = {}
        self._consumer_task_ids = []
        self._cls = FlexKVLayerDoneCounter

    def expected_transfer_count(self, counter_id, *, allow_unclaimed_active=False):
        return self._cls.expected_transfer_count(
            self, counter_id, allow_unclaimed_active=allow_unclaimed_active
        )

    def register_task(self, task_id, producer_id):
        return self._cls.register_task(self, task_id, producer_id)

    def register_task_with_explicit_counter_id(self, task_id, counter_id):
        return self._cls.register_task_with_explicit_counter_id(
            self, task_id, counter_id
        )

    def update_producer(self):
        return self._cls.update_producer(self)

    def set_consumer(self, task_id):
        return self._cls.set_consumer(self, task_id)

    def rollback_prepared_transfer(
        self, task_id, producer_id, *, transfer_added, prev_producer_index=None
    ):
        return self._cls.rollback_prepared_transfer(
            self,
            task_id,
            producer_id,
            transfer_added=transfer_added,
            prev_producer_index=prev_producer_index,
        )

    def validate_prepared_batch(self, task_ids, producer_id):
        return self._cls.validate_prepared_batch(self, task_ids, producer_id)

    def coalesce_prepared_batch(self, task_ids, producer_id):
        return self._cls.coalesce_prepared_batch(self, task_ids, producer_id)

    def abort_unregistered_selection(self, producer_id, *, prev_producer_index=None):
        return self._cls.abort_unregistered_selection(
            self, producer_id, prev_producer_index=prev_producer_index
        )

    def finish_active_consumer(self):
        assert self.consumer_index >= 0
        self.events[self.consumer_index].mark_reusable()
        self.consumer_index = -1
        self._consumer_task_ids.clear()


def test_flexkv_comm_sync_agrees_tp_cp_and_pp_guard(monkeypatch):
    import torch.distributed as dist_mod
    from flexkv.integration.sglang.comm import FlexKVComm

    def _run_4ranks(sigs, *, cp_size=1):
        tp_size = 4 // cp_size
        tp_barriers = [threading.Barrier(tp_size) for _ in range(cp_size)]
        cp_barriers = [threading.Barrier(cp_size) for _ in range(tp_size)]
        tp_boxes = [{} for _ in range(cp_size)]
        cp_boxes = [{} for _ in range(tp_size)]

        def _fake_all_reduce(tensor, op=None, group=None):
            kind, gid, r = group
            arr = tensor.numpy()
            if kind == "tp":
                tp_boxes[gid][r] = arr.copy()
                tp_barriers[gid].wait()
                reduced = np.minimum.reduce([tp_boxes[gid][k] for k in range(tp_size)])
                tp_barriers[gid].wait()
            else:
                cp_boxes[gid][r] = arr.copy()
                cp_barriers[gid].wait()
                reduced = np.minimum.reduce([cp_boxes[gid][k] for k in range(cp_size)])
                cp_barriers[gid].wait()
            tensor.copy_(torch.from_numpy(reduced))

        monkeypatch.setattr(dist_mod, "all_reduce", _fake_all_reduce, raising=False)

        comms = []
        for idx in range(4):
            tp_r = idx % tp_size
            cp_r = idx // tp_size
            c = FlexKVComm.__new__(FlexKVComm)
            c.pp_size = 1
            c.attn_tp_size = tp_size
            c.attn_cp_size = cp_size
            c.attn_tp_cpu_group = ("tp", cp_r, tp_r) if tp_size > 1 else None
            c.attn_cp_cpu_group = ("cp", tp_r, cp_r) if cp_size > 1 else None
            comms.append(c)

        with ThreadPoolExecutor(max_workers=4) as pool:
            return list(pool.map(lambda i: comms[i].sync_agrees(sigs[i]), range(4)))

    sig_a = b"0123456789abcdef"
    sig_b = b"0123456789abcdeg"
    assert _run_4ranks([sig_a] * 4, cp_size=1) == [True] * 4
    assert _run_4ranks([sig_a] * 4, cp_size=2) == [True] * 4
    assert _run_4ranks([sig_a, sig_a, sig_b, sig_a], cp_size=2) == [False] * 4
    assert _run_4ranks([sig_a, sig_a, None, sig_a], cp_size=1) == [False] * 4
    assert _run_4ranks([None] * 4, cp_size=2) == [False] * 4

    c_pp = FlexKVComm.__new__(FlexKVComm)
    c_pp.pp_size = 2
    with pytest.raises(RuntimeError, match="PP=1"):
        c_pp.sync_agrees(sig_a)


def test_layer_done_counter_explicit_sync_and_safe_producer_rollback():
    ctr = _StubLayerDoneCounter(num_counters=3, num_layers=2)
    assert ctr.producer_index == 2

    ctr.register_task_with_explicit_counter_id(101, 1)
    assert ctr.producer_index == 1

    ctr.events[2].mark_reusable()
    pid = ctr.update_producer()
    assert pid == 2
    ctr.abort_unregistered_selection(pid, prev_producer_index=1)
    assert ctr.producer_index == 1
    assert ctr.events[2]._finished is True

    pid = ctr.update_producer()
    assert pid == 2
    ctr.register_task(202, pid)
    ctr.set_consumer(202)
    ctr.rollback_prepared_transfer(202, pid, transfer_added=True, prev_producer_index=1)
    assert ctr.producer_index == 1
    assert ctr.consumer_index == -1
    assert ctr.events[2]._finished is True


def _make_layerwise_rank_connector(
    world_rank, is_leader, *, is_pp_active=False, send_remote=False, with_sync_agrees=True
):
    c = FlexKVConnector.__new__(FlexKVConnector)
    c.enable_layerwise = True
    c.page_size = 1
    c.layer_done_counter = _StubLayerDoneCounter(num_counters=3, num_layers=2)
    c._cache_layer_split = False
    c._invalidate_layer_split_cache = None
    c._layerwise_generation = 0
    c._layerwise_batch_launch_error = None
    c._swa_kv_pool = None
    c._prepared_layerwise_loads = {}
    c._pending_lookups = {}
    c._pending_lookup_contexts = {}
    c._launched_load_tids = []
    c._launched_load_contexts = {}
    c._prefetch_contexts = {}
    c._ongoing_prefetches = {}
    c._inflight_loads = {}
    c._completed_layerwise = []
    c._inflight_stores = {}
    c._log_cache_op = MagicMock()
    c.tp_client = MagicMock()
    c._sync_ctx = SimpleNamespace(
        is_sync_leader=is_leader,
        needs_sync=True,
        world_rank=world_rank,
        is_pp_active=is_pp_active,
        should_send_slot_mapping_to_remote=send_remote,
    )
    if with_sync_agrees:
        c._sync_ctx.sync_agrees = None
    c.kv_manager = MagicMock()
    c.kv_manager.launch.return_value = [900]
    return c


def test_prepare_and_flush_layerwise_loads_two_collectives_and_rollbacks():
    def _wire_collectives(ranks):
        barrier = threading.Barrier(4)
        sigs = {}
        scatter_box = {}
        votes = {}

        def _make_sync_agrees(r):
            def _sa(sig):
                sigs[r] = sig
                barrier.wait()
                vals = list(sigs.values())
                ok = all(v is not None for v in vals) and len(set(vals)) == 1
                barrier.wait()
                return ok

            return _sa

        def _make_scatter(r):
            def _sc(val, **kwargs):
                ch = kwargs.get("channel")
                if r == 0:
                    scatter_box[ch] = val
                barrier.wait()
                out = scatter_box[ch]
                barrier.wait()
                return out

            return _sc

        def _make_ar(r):
            def _ar(v):
                votes[r] = v
                barrier.wait()
                out = min(votes.values())
                barrier.wait()
                return out

            return _ar

        for idx, c in enumerate(ranks):
            c._sync_ctx.sync_agrees = MagicMock(side_effect=_make_sync_agrees(idx))
            c._sync_ctx.scatter = MagicMock(side_effect=_make_scatter(idx))
            c._sync_ctx.all_reduce_min = MagicMock(side_effect=_make_ar(idx))

    ranks = [_make_layerwise_rank_connector(r, r == 0) for r in range(4)]
    _wire_collectives(ranks)
    for c in ranks:
        c._pending_lookups = {"a": 1, "b": 2}

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(
            pool.map(
                lambda r: ranks[r].prepare_and_flush_layerwise_loads(
                    [("a", torch.arange(4)), ("b", torch.arange(4))]
                ),
                range(4),
            )
        )

    for c in ranks:
        assert c._layerwise_batch_launch_error is None
        assert c._sync_ctx.sync_agrees.call_count == 1
        assert c._sync_ctx.scatter.call_count == 1
        assert c._sync_ctx.all_reduce_min.call_count == 0
        assert not c._pending_lookups
        c.layer_done_counter.finish_active_consumer()

    for c in ranks:
        c._sync_ctx.sync_agrees.reset_mock()
        c._sync_ctx.scatter.reset_mock()
        c._sync_ctx.all_reduce_min.reset_mock()
        c._pending_lookups = {"c": 3, "d": 4}
    prev_producers = [c.layer_done_counter.producer_index for c in ranks]

    def _run_mismatch(r):
        items = [("c", torch.arange(8 if r == 2 else 4)), ("d", torch.arange(4))]
        with pytest.raises(RuntimeError, match="preparation rejected"):
            ranks[r].prepare_and_flush_layerwise_loads(items)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_run_mismatch, range(4)))

    for r, c in enumerate(ranks):
        assert c.layer_done_counter.producer_index == prev_producers[r]
        assert c.layer_done_counter.consumer_index == -1
        assert not c._pending_lookups
        assert not c._layerwise_batch_launch_error

    for c in ranks:
        c._pending_lookups = {"e": 5}
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(
            pool.map(
                lambda r: ranks[r].prepare_and_flush_layerwise_loads(
                    [("e", torch.arange(4))]
                ),
                range(4),
            )
        )
    assert ranks[0].kv_manager.launch.call_count == 2
    for c in ranks:
        assert c.layer_done_counter.producer_index == ranks[0].layer_done_counter.producer_index
        c.layer_done_counter.finish_active_consumer()

    ranks_empty = [_make_layerwise_rank_connector(r, r == 0) for r in range(4)]
    _wire_collectives(ranks_empty)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(
            pool.map(
                lambda r: ranks_empty[r].prepare_and_flush_layerwise_loads([], allow_empty=True),
                range(4),
            )
        )
    for c in ranks_empty:
        assert c._sync_ctx.sync_agrees.call_count == 1
        assert c._sync_ctx.scatter.call_count == 0
        c._sync_ctx.sync_agrees.reset_mock()
        c._pending_lookups = {"z": 9}

    def _run_half_empty(r):
        items = [("z", torch.arange(4))] if r == 0 else []
        with pytest.raises(RuntimeError, match="preparation rejected"):
            ranks_empty[r].prepare_and_flush_layerwise_loads(items, allow_empty=not items)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_run_half_empty, range(4)))
    for c in ranks_empty:
        assert c.layer_done_counter.producer_index == 2
        assert c.layer_done_counter.consumer_index == -1

    ranks_err = [_make_layerwise_rank_connector(r, r == 0) for r in range(4)]
    _wire_collectives(ranks_err)
    ranks_err[0].kv_manager.launch.side_effect = OSError("server down")
    for c in ranks_err:
        c._pending_lookups = {"x": 11}

    def _run_err(r):
        with pytest.raises(RuntimeError, match="launch failed"):
            ranks_err[r].prepare_and_flush_layerwise_loads([("x", torch.arange(4))])

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_run_err, range(4)))
    for c in ranks_err:
        assert "server down" in c._layerwise_batch_launch_error

    for pp_active, send_remote in ((True, False), (False, True)):
        ranks_pp = [
            _make_layerwise_rank_connector(
                r, r == 0, is_pp_active=pp_active, send_remote=send_remote
            )
            for r in range(4)
        ]
        _wire_collectives(ranks_pp)
        for c in ranks_pp:
            c._pending_lookups = {"p": 12}
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(
                pool.map(
                    lambda r: ranks_pp[r].prepare_and_flush_layerwise_loads(
                        [("p", torch.arange(4))]
                    ),
                    range(4),
                )
            )
        for c in ranks_pp:
            assert c._sync_ctx.sync_agrees.call_count == 0
            assert c._sync_ctx.scatter.call_count == 2
            assert c._sync_ctx.all_reduce_min.call_count == 1


def test_connector_avoids_negative_list_subscripts_under_wraparound_false():
    """Guard unified layerwise helpers against Cython wraparound=False list[-1]."""
    import ast
    from pathlib import Path

    rel = "flexkv/integration/sglang/connector.py"
    path = Path(__file__).resolve().parents[1] / rel
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
    allowlisted_loads = {"unmapped[-1]"}
    bad = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Subscript):
            continue
        sl = node.slice
        if isinstance(sl, ast.UnaryOp) and isinstance(sl.op, ast.USub):
            expr = ast.unparse(node)
            if isinstance(node.ctx, ast.Store) or expr not in allowlisted_loads:
                bad.append((node.lineno, expr))
    assert not bad, f"Unexpected negative subscripts in {rel}: {bad}"
