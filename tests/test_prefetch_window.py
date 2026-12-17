"""Standalone tests for single-threaded FLEXKV_L3_PREFETCH_MAX_BLOCKS and lookahead warmup."""

import importlib.util
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

import numpy as np


_MODULE_PATH = (
    Path(__file__).resolve().parent.parent
    / "flexkv"
    / "integration"
    / "sglang"
    / "prefetch_window.py"
)
_SPEC = importlib.util.spec_from_file_location("flexkv_prefetch_window", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
pw = importlib.util.module_from_spec(_SPEC)
sys.modules["flexkv_prefetch_window"] = pw
_SPEC.loader.exec_module(pw)


class _DummyConnector:
    def __init__(self, *, is_leader=True, needs_sync=False, num_cpu_blocks=100, page_size=64):
        self._prefetch_enabled = True
        self._prefetch_wait_s = 1.0
        self._swa_kv_pool = None
        self.page_size = page_size
        self.cache_config = SimpleNamespace(num_cpu_blocks=num_cpu_blocks)
        self._ongoing_prefetches = {}
        self._prefetch_contexts = {}
        self._prefetch_planned_tokens = {}
        self._prefetch_loaded_tokens = {}
        self._prefetch_l2_hit_tokens = {}
        self._pending_lookups = {}
        self._pending_lookup_contexts = {}
        self._sync_ctx = SimpleNamespace(
            is_sync_leader=is_leader,
            needs_sync=needs_sync,
            scatter=MagicMock(),
        )
        self.kv_manager = MagicMock()
        self.cancelled_tids = set()
        self.sticky_cancel_tids = set()

        def _default_cancel(tids):
            for tid in tids:
                self.cancelled_tids.add(int(tid))

        def _default_try_wait(task_ids=()):
            rv = self.kv_manager.try_wait.return_value
            out = dict(rv) if isinstance(rv, dict) else {}
            for tid in task_ids:
                tid_i = int(tid)
                if (
                    tid_i not in out
                    and tid_i in self.cancelled_tids
                    and tid_i not in self.sticky_cancel_tids
                ):
                    out[tid_i] = SimpleNamespace(status="not_found", return_mask=None)
            return out

        self.kv_manager.cancel.side_effect = _default_cancel
        self.kv_manager.try_wait.side_effect = _default_try_wait
        self.logged_ops = []
        self.lookup_calls = []
        self.lookup_batch_calls = []
        self.reset_calls = 0
        self.cancel_calls = []

    def _cache_namespace(self, ns):
        return ns

    def _new_op_context(self, operation, tracking_key, sglang_req_id=None, task_id=-1):
        return SimpleNamespace(
            operation=operation,
            sglang_req_id=sglang_req_id if sglang_req_id is not None else tracking_key,
            start_ns=time.perf_counter_ns(),
            task_id=task_id,
        )

    def _pop_context(self, attr, key, operation, task_id):
        ctx = getattr(self, attr).pop(key, None)
        if ctx is None:
            ctx = self._new_op_context(operation, str(key), task_id=task_id)
        ctx.operation = operation
        ctx.task_id = task_id
        return ctx

    def _log_cache_op(self, context, action, status, **fields):
        if self._sync_ctx.is_sync_leader:
            self.logged_ops.append((context.operation, action, status, context.sglang_req_id, fields))

    def pop_prefetch_loaded_tokens(self, rid):
        return int(self._prefetch_loaded_tokens.pop(rid, 0))

    def cancel_prefetch(self, rid):
        self.cancel_calls.append(rid)
        tid = self._ongoing_prefetches.pop(rid, -1)
        if tid >= 0 and self._sync_ctx.is_sync_leader:
            self.kv_manager.cancel([tid])
        self._prefetch_planned_tokens.pop(rid, None)
        self._prefetch_loaded_tokens.pop(rid, None)
        self._prefetch_contexts.pop(rid, None)

    def lookup_kv(self, token_ids, token_mask, rid=None, sglang_req_id=None, namespace=None):
        self.lookup_calls.append((rid, sglang_req_id))
        return -1, 0

    def lookup_kv_batch(self, queries):
        self.lookup_batch_calls.append(list(queries))
        return [(-1, 0) for _ in queries]

    def reset(self):
        self.reset_calls += 1
        self._ongoing_prefetches.clear()
        self._prefetch_contexts.clear()
        self._prefetch_planned_tokens.clear()
        self._prefetch_loaded_tokens.clear()


class TestPrefetchWindowParsers(unittest.TestCase):
    def test_parse_prefetch_max_blocks(self):
        self.assertEqual(pw.parse_prefetch_max_blocks(None, 1000), 0)
        self.assertEqual(pw.parse_prefetch_max_blocks("", 1000), 0)
        self.assertEqual(pw.parse_prefetch_max_blocks("0", 1000), 0)
        self.assertEqual(pw.parse_prefetch_max_blocks("auto", 2000), 1000)
        self.assertEqual(pw.parse_prefetch_max_blocks("AUTO", 1), 1)
        self.assertEqual(pw.parse_prefetch_max_blocks("256", 2000), 256)
        with self.assertRaises(ValueError):
            pw.parse_prefetch_max_blocks("auto", 0)
        with self.assertRaises(ValueError):
            pw.parse_prefetch_max_blocks("-5", 100)
        with self.assertRaises(ValueError):
            pw.parse_prefetch_max_blocks("invalid", 100)

class TestPrefetchWindowGating(unittest.TestCase):
    def test_block_window_staging_and_fifo_promotion_batch(self):
        c = _DummyConnector(num_cpu_blocks=20, page_size=64)
        c.kv_manager.prefetch_async.side_effect = [(10, 128), (11, 128), (12, 128), (13, 128)]
        blocks = pw.install_prefetch_window(c, max_blocks=4)
        self.assertEqual(blocks, 4)
        self.assertIn("lookup_kv", c.__dict__)
        self.assertIn("lookup_kv_batch", c.__dict__)

        items = [
            (f"k{i}", np.arange(128, dtype=np.int64), f"req-{i}", None)
            for i in range(4)
        ]
        tids = c.prefetch_batch_async(items)
        self.assertEqual(tids[0], 10)
        self.assertEqual(tids[1], 11)
        self.assertGreaterEqual(tids[2], 1_000_000_000)
        self.assertGreaterEqual(tids[3], 1_000_000_000)
        self.assertEqual(len(c._ongoing_prefetches), 2)
        self.assertEqual(list(c._staged_prefetches), ["k2", "k3"])

        c.kv_manager.try_wait.return_value = {
            10: SimpleNamespace(status="success", return_mask=np.ones(128, dtype=np.bool_)),
        }
        done_flags = c.poll_prefetch_batch(["k0", "k1", "k2", "k3"])
        self.assertEqual(done_flags, [True, False, False, False])
        self.assertEqual(c.pop_prefetch_loaded_tokens("k0"), 128)
        c.lookup_kv([1, 2], None, rid="k0", sglang_req_id="req-0")
        c.poll_prefetch_batch(["k1", "k2", "k3"])
        self.assertEqual(set(c._ongoing_prefetches), {"k1", "k2"})
        self.assertEqual(list(c._staged_prefetches), ["k3"])

        c.cancel_prefetch("k3")
        self.assertEqual(c._staged_prefetches, {})
        c.kv_manager.cancel.assert_not_called()

    def test_block_window_admission_lookup_release_and_ttl(self):
        c = _DummyConnector(num_cpu_blocks=20, page_size=64)
        c.kv_manager.prefetch_async.side_effect = [(1, 256), (2, 256), (3, 256), (4, 1024)]
        blocks = pw.install_prefetch_window(c, max_blocks=8)
        self.assertEqual(blocks, 8)
        self.assertIn("lookup_kv", c.__dict__)
        self.assertIn("lookup_kv_batch", c.__dict__)

        t0 = c.prefetch_async("k0", np.arange(256, dtype=np.int64), sglang_req_id="r0")
        t1 = c.prefetch_async("k1", np.arange(256, dtype=np.int64), sglang_req_id="r1")
        t2 = c.prefetch_async("k2", np.arange(256, dtype=np.int64), sglang_req_id="r2")
        self.assertEqual((t0, t1), (1, 2))
        self.assertGreaterEqual(t2, 1_000_000_000)
        self.assertEqual(c._window_active_blocks_sum, 8)

        c.kv_manager.try_wait.return_value = {
            1: SimpleNamespace(status="success", return_mask=np.ones(256, dtype=np.bool_)),
        }
        self.assertTrue(c.check_prefetch_progress("k0"))
        self.assertIn("k0", c._prefetch_window._unconsumed)
        self.assertEqual(c._window_active_blocks_sum, 8)
        self.assertFalse(c.check_prefetch_progress("k2"))
        self.assertIn("k2", c._staged_prefetches)

        c.lookup_kv([1, 2], None, rid="k0", sglang_req_id="r0")
        self.assertEqual(c._window_active_blocks_sum, 4)
        self.assertFalse(c.check_prefetch_progress("k2"))
        self.assertIn("k2", c._ongoing_prefetches)
        self.assertEqual(c._window_active_blocks_sum, 8)

        c.reset()
        self.assertEqual(c._window_active_blocks_sum, 0)
        self.assertEqual(c.reset_calls, 1)
        t3 = c.prefetch_async("k3", np.arange(1024, dtype=np.int64), sglang_req_id="r3")
        self.assertEqual(t3, 4)
        self.assertEqual(c._window_active_blocks_sum, 16)

    def test_block_window_deadlock_eviction_and_leader_follower_parity(self):
        leader = _DummyConnector(is_leader=True, needs_sync=True, num_cpu_blocks=20, page_size=64)
        follower = _DummyConnector(is_leader=False, needs_sync=True, num_cpu_blocks=20, page_size=64)
        leader.kv_manager.prefetch_async.side_effect = [(10, 384), (11, 384)]

        pw.install_prefetch_window(leader, max_blocks=8)
        pw.install_prefetch_window(follower, max_blocks=8)

        leader._sync_ctx.scatter.side_effect = lambda obj, channel=None: obj

        tid0 = leader.prefetch_async("k0", np.arange(384, dtype=np.int64), sglang_req_id="r0")
        follower._sync_ctx.scatter.side_effect = [leader._sync_ctx.scatter.call_args_list[0].args[0]]
        ftid0 = follower.prefetch_async("k0", np.arange(384, dtype=np.int64), sglang_req_id="r0")
        self.assertEqual((tid0, ftid0), (10, 10))

        leader._sync_ctx.scatter.reset_mock()
        tid1 = leader.prefetch_async("k1", np.arange(384, dtype=np.int64), sglang_req_id="r1")
        follower._sync_ctx.scatter.side_effect = [leader._sync_ctx.scatter.call_args_list[0].args[0]]
        ftid1 = follower.prefetch_async("k1", np.arange(384, dtype=np.int64), sglang_req_id="r1")
        self.assertEqual(tid1, ftid1)
        self.assertGreaterEqual(tid1, 1_000_000_000)

        leader._sync_ctx.scatter.reset_mock()
        leader.kv_manager.try_wait.return_value = {
            10: SimpleNamespace(status="success", return_mask=np.ones(384, dtype=np.bool_)),
        }
        self.assertTrue(leader.check_prefetch_progress("k0"))
        follower._sync_ctx.scatter.side_effect = [leader._sync_ctx.scatter.call_args_list[0].args[0]]
        self.assertTrue(follower.check_prefetch_progress("k0"))
        self.assertEqual(leader._window_active_blocks_sum, 6)
        self.assertEqual(follower._window_active_blocks_sum, 6)

        leader._sync_ctx.scatter.reset_mock()
        leader.poll_prefetch_batch(["k1"])
        follower._sync_ctx.scatter.side_effect = [leader._sync_ctx.scatter.call_args_list[0].args[0]]
        follower.poll_prefetch_batch(["k1"])
        self.assertEqual(leader._ongoing_prefetches, {"k1": 11})
        self.assertEqual(follower._ongoing_prefetches, {"k1": 11})
        self.assertEqual(leader._prefetch_window._unconsumed, {})
        self.assertEqual(follower._prefetch_window._unconsumed, {})

    def test_disabled_when_max_blocks_zero(self):
        c = _DummyConnector()
        blocks = pw.install_prefetch_window(c, max_blocks=0)
        self.assertEqual(blocks, 0)
        self.assertEqual(c._prefetch_max_blocks, 0)
        self.assertNotIn("prefetch_async", c.__dict__)
        self.assertNotIn("lookup_kv", c.__dict__)

    def test_block_window_only_allows_unlimited_inflight(self):
        c = _DummyConnector(num_cpu_blocks=20, page_size=64)
        c.kv_manager.prefetch_async.side_effect = [(1, 64), (2, 64), (3, 64), (4, 64)]
        blocks = pw.install_prefetch_window(c, max_blocks=3)
        self.assertEqual(blocks, 3)
        tids = [
            c.prefetch_async(f"k{i}", np.arange(64, dtype=np.int64), sglang_req_id=f"r{i}")
            for i in range(4)
        ]
        self.assertEqual(tids[:3], [1, 2, 3])
        self.assertGreaterEqual(tids[3], 1_000_000_000)
        self.assertEqual(len(c._ongoing_prefetches), 3)
        self.assertEqual(list(c._staged_prefetches), ["k3"])

    def test_single_poll_promotes_at_most_one_and_batch_poll_promotes_all(self):
        c = _DummyConnector(is_leader=True, needs_sync=True, num_cpu_blocks=20, page_size=64)
        c._sync_ctx.scatter.side_effect = lambda obj, channel=None: obj
        c.kv_manager.prefetch_async.side_effect = [(80, 256), (81, 128), (82, 128)]
        pw.install_prefetch_window(c, max_blocks=4)

        self.assertEqual(
            c.prefetch_async("k0", np.arange(4 * 64, dtype=np.int64), sglang_req_id="r0"),
            80,
        )
        self.assertGreaterEqual(
            c.prefetch_async("k1", np.arange(2 * 64, dtype=np.int64), sglang_req_id="r1"),
            1_000_000_000,
        )
        self.assertGreaterEqual(
            c.prefetch_async("k2", np.arange(2 * 64, dtype=np.int64), sglang_req_id="r2"),
            1_000_000_000,
        )

        c.kv_manager.try_wait.side_effect = None
        c.kv_manager.try_wait.return_value = {
            80: SimpleNamespace(status="success", return_mask=np.ones(256, dtype=np.bool_)),
        }
        self.assertTrue(c.check_prefetch_progress("k0"))
        c.lookup_kv([1, 2], None, rid="k0", sglang_req_id="r0")

        c._sync_ctx.scatter.reset_mock()
        self.assertFalse(c.check_prefetch_progress("k1"))
        self.assertEqual(c._sync_ctx.scatter.call_count, 1)
        self.assertEqual(c._ongoing_prefetches, {"k1": 81})
        self.assertEqual(list(c._staged_prefetches), ["k2"])

        c2 = _DummyConnector(is_leader=True, needs_sync=True, num_cpu_blocks=20, page_size=64)
        c2._sync_ctx.scatter.side_effect = lambda obj, channel=None: obj
        c2.kv_manager.prefetch_async.side_effect = [(90, 256), (91, 128), (92, 128)]
        pw.install_prefetch_window(c2, max_blocks=4)
        self.assertEqual(
            c2.prefetch_async("k0", np.arange(4 * 64, dtype=np.int64), sglang_req_id="r0"),
            90,
        )
        self.assertGreaterEqual(
            c2.prefetch_async("k1", np.arange(2 * 64, dtype=np.int64), sglang_req_id="r1"),
            1_000_000_000,
        )
        self.assertGreaterEqual(
            c2.prefetch_async("k2", np.arange(2 * 64, dtype=np.int64), sglang_req_id="r2"),
            1_000_000_000,
        )
        c2.kv_manager.try_wait.side_effect = None
        c2.kv_manager.try_wait.return_value = {
            90: SimpleNamespace(status="success", return_mask=np.ones(256, dtype=np.bool_)),
        }
        self.assertTrue(c2.check_prefetch_progress("k0"))
        c2.lookup_kv([1, 2], None, rid="k0", sglang_req_id="r0")
        c2._sync_ctx.scatter.reset_mock()
        self.assertEqual(c2.poll_prefetch_batch(["k1", "k2"]), [False, False])
        self.assertEqual(c2._sync_ctx.scatter.call_count, 1)
        self.assertEqual(c2._ongoing_prefetches, {"k1": 91, "k2": 92})
        self.assertEqual(c2._staged_prefetches, {})

    def test_single_poll_scatter_parity_when_clocks_diverge_across_ranks(self):
        leader = _DummyConnector(is_leader=True, needs_sync=True, num_cpu_blocks=20, page_size=64)
        follower = _DummyConnector(is_leader=False, needs_sync=True, num_cpu_blocks=20, page_size=64)
        leader._prefetch_wait_s = 1.0
        follower._prefetch_wait_s = 1.0
        leader.kv_manager.prefetch_async.side_effect = [(400, 64)]

        pw.install_prefetch_window(leader, max_blocks=1)
        pw.install_prefetch_window(follower, max_blocks=1)

        sent = []

        def leader_scatter(obj, channel=None):
            sent.append(obj)
            return obj

        def follower_scatter(_obj, channel=None):
            self.assertTrue(sent, "follower entered scatter without leader message!")
            return sent.pop(0)

        leader._sync_ctx.scatter.side_effect = leader_scatter
        follower._sync_ctx.scatter.side_effect = follower_scatter

        tokens = np.arange(64, dtype=np.int64)
        for rid, req_id in (("k0", "r0"), ("k1", "r1"), ("k2", "r2")):
            lt = leader.prefetch_async(rid, tokens, sglang_req_id=req_id)
            ft = follower.prefetch_async(rid, tokens, sglang_req_id=req_id)
            self.assertEqual(lt, ft)
        self.assertEqual(sent, [])

        follower._staged_prefetches["k2"].staged_mono -= 10.0
        self.assertFalse(leader.check_prefetch_progress("k2"))
        self.assertFalse(follower.check_prefetch_progress("k2"))
        self.assertEqual(sent, [])

        follower._staged_prefetches["k2"].staged_mono += 10.0
        leader._staged_prefetches["k2"].staged_mono -= 10.0
        self.assertFalse(leader.check_prefetch_progress("k2"))
        self.assertFalse(follower.check_prefetch_progress("k2"))
        self.assertEqual(sent, [])

        self.assertFalse(leader.check_prefetch_progress("k1"))
        self.assertFalse(follower.check_prefetch_progress("k1"))
        self.assertEqual(sent, [])
        self.assertNotIn("k2", leader._staged_prefetches)
        self.assertNotIn("k2", follower._staged_prefetches)
        self.assertTrue(leader.check_prefetch_progress("k2"))
        self.assertTrue(follower.check_prefetch_progress("k2"))
        self.assertEqual(sent, [])

    def test_batch_poll_ongoing_timeout_does_not_free_budget_until_backend_terminates(self):
        c = _DummyConnector(num_cpu_blocks=20, page_size=64)
        c._prefetch_wait_s = 0.05
        c.sticky_cancel_tids.add(700)
        c.kv_manager.prefetch_async.side_effect = [(700, 64), (701, 64)]
        pw.install_prefetch_window(c, max_blocks=1)

        tokens = np.arange(64, dtype=np.int64)
        self.assertEqual(c.prefetch_async("k0", tokens, sglang_req_id="r0"), 700)
        self.assertGreaterEqual(
            c.prefetch_async("k1", tokens, sglang_req_id="r1"), 1_000_000_000
        )

        c._prefetch_contexts["k0"].start_ns -= int(2e9)
        done_flags = c.poll_prefetch_batch(["k0", "k1"])
        self.assertEqual(done_flags, [True, False])
        self.assertIn(700, c.cancelled_tids)
        self.assertEqual(c.kv_manager.prefetch_async.call_count, 1)
        self.assertEqual(c._ongoing_prefetches, {})
        self.assertEqual(list(c._staged_prefetches), ["k1"])
        self.assertEqual(c._window_active_blocks_sum, 1)

        c.sticky_cancel_tids.discard(700)
        done_flags2 = c.poll_prefetch_batch(["k1"])
        self.assertEqual(done_flags2, [False])
        self.assertEqual(c.kv_manager.prefetch_async.call_count, 2)
        self.assertEqual(c._ongoing_prefetches, {"k1": 701})
        self.assertEqual(c._staged_prefetches, {})

    def test_reset_retains_undrained_running_tasks_after_drain_timeout(self):
        c = _DummyConnector(num_cpu_blocks=20, page_size=64)
        c.sticky_cancel_tids.add(800)
        c.kv_manager.prefetch_async.side_effect = [(800, 64), (801, 64)]
        pw.install_prefetch_window(c, max_blocks=1)
        c._prefetch_window._reset_drain_timeout_s = 0.02

        tokens = np.arange(64, dtype=np.int64)
        self.assertEqual(c.prefetch_async("k0", tokens, sglang_req_id="r0"), 800)

        with self.assertLogs(pw.logger, level="WARNING") as cm:
            c.reset()
        self.assertTrue(any("retaining their window budget" in m for m in cm.output))
        self.assertIn(800, c._prefetch_window._running_tasks)
        self.assertEqual(c._window_active_blocks_sum, 1)

        v1 = c.prefetch_async("k1", tokens, sglang_req_id="r1")
        self.assertGreaterEqual(v1, 1_000_000_000)
        self.assertEqual(c.kv_manager.prefetch_async.call_count, 1)

        c.sticky_cancel_tids.discard(800)
        self.assertEqual(c.poll_prefetch_batch(["k1"]), [False])
        self.assertEqual(c._ongoing_prefetches, {"k1": 801})

    def test_probe_l2_and_warmup_l3_leader_only_zero_scatter_and_budgeted(self):
        leader = _DummyConnector(is_leader=True, needs_sync=True, num_cpu_blocks=20, page_size=64)
        follower = _DummyConnector(is_leader=False, needs_sync=True, num_cpu_blocks=20, page_size=64)
        pw.install_prefetch_window(leader, max_blocks=8)
        pw.install_prefetch_window(follower, max_blocks=8)

        tokens = np.arange(256, dtype=np.int64)

        # Follower is always a pure no-op with zero scatter and zero kv_manager calls.
        self.assertEqual(follower.probe_l2_and_warmup_l3("r0", tokens, 64), (0, False))
        follower._sync_ctx.scatter.assert_not_called()
        follower.kv_manager.get_match.assert_not_called()

        # Leader: L2 hit >= min_l2_hit -> cancels probe tid, no prefetch_async, zero scatter.
        warm_mask = np.zeros(256, dtype=np.bool_)
        warm_mask[64:192] = True
        leader.kv_manager.get_match.return_value = (901, warm_mask)
        l2_hit, launched = leader.probe_l2_and_warmup_l3(
            "r0", tokens, 64, min_l2_hit=128
        )
        self.assertEqual((l2_hit, launched), (128, False))
        self.assertIn(901, leader.cancelled_tids)
        leader.kv_manager.prefetch_async.assert_not_called()
        leader._sync_ctx.scatter.assert_not_called()

        # Leader: L2 evicted (hit=0) -> cancels probe tid and fires non-blocking warmup.
        leader.kv_manager.get_match.return_value = (902, np.zeros(256, dtype=np.bool_))
        leader.kv_manager.prefetch_async.return_value = (950, 256)
        l2_hit, launched = leader.probe_l2_and_warmup_l3(
            "r0", tokens, 64, min_l2_hit=128
        )
        self.assertEqual((l2_hit, launched), (0, True))
        self.assertIn(902, leader.cancelled_tids)
        self.assertEqual(leader._ongoing_prefetches, {})
        self.assertEqual(leader._staged_prefetches, {})
        self.assertIn(950, leader._prefetch_window._running_tasks)
        self.assertEqual(leader._window_active_blocks_sum, 4)
        leader._sync_ctx.scatter.assert_not_called()

        # Duplicate warmup for the same req_key while running is deduplicated.
        self.assertEqual(
            leader.probe_l2_and_warmup_l3("r0", tokens, 64, min_l2_hit=128), (0, False)
        )
        self.assertEqual(leader.kv_manager.prefetch_async.call_count, 1)

        # Once warmup finishes, background reap moves it to unconsumed; lookup_kv releases it.
        leader.kv_manager.try_wait.return_value = {
            950: SimpleNamespace(status="success", return_mask=np.ones(256, dtype=np.bool_)),
        }
        leader._prefetch_window._reap_background_tasks_on_leader()
        self.assertNotIn(950, leader._prefetch_window._running_tasks)
        self.assertIn("__warmup__:r0", leader._prefetch_window._unconsumed)
        self.assertEqual(leader._window_active_blocks_sum, 4)

        leader.lookup_kv([1, 2], None, rid="k0", sglang_req_id="r0")
        self.assertEqual(leader._prefetch_window._unconsumed, {})
        self.assertEqual(leader._window_active_blocks_sum, 0)

        # skip_probe=True bypasses get_match and launches warmup directly.
        leader.kv_manager.get_match.reset_mock()
        leader.kv_manager.prefetch_async.return_value = (951, 256)
        self.assertEqual(
            leader.probe_l2_and_warmup_l3("r1", tokens, 64, skip_probe=True), (0, True)
        )
        leader.kv_manager.get_match.assert_not_called()
        self.assertIn(951, leader._prefetch_window._running_tasks)

    def test_lookup_miss_does_not_zero_running_task_blocks_and_zero_load_success_reserves_nothing(self):
        # Direction A: lookup_kv miss while a 4-block warmup/prefetch is still running
        # MUST NOT zero its in-flight blocks or admit a second 4-block task into a 4-block window.
        c = _DummyConnector(num_cpu_blocks=20, page_size=64)
        pw.install_prefetch_window(c, max_blocks=4)
        tokens = np.arange(256, dtype=np.int64)  # 4 blocks

        c.kv_manager.prefetch_async.return_value = (1001, 256)
        self.assertEqual(
            c.probe_l2_and_warmup_l3("r0", tokens, 64, skip_probe=True), (0, True)
        )
        self.assertEqual(c._window_active_blocks_sum, 4)

        # Lookup miss for r0 while task 1001 is still running: budget MUST remain 4!
        c.lookup_kv([1, 2], None, rid="lk0", sglang_req_id="r0")
        self.assertEqual(c._window_active_blocks_sum, 4)
        self.assertEqual(c._prefetch_window._running_tasks[1001].blocks, 4)

        # Second 4-block foreground prefetch MUST stage instead of overflowing the 4-block window.
        v1 = c.prefetch_async("k1", tokens, sglang_req_id="r1")
        self.assertGreaterEqual(v1, 1_000_000_000)
        self.assertEqual(c.kv_manager.prefetch_async.call_count, 1)

        # Direction B (warmup): task 1001 completes with status="success" but 0 loaded tokens ->
        # reserves 0 unconsumed blocks and immediately allows k1 to promote on poll!
        c.kv_manager.try_wait.return_value = {
            1001: SimpleNamespace(status="success", return_mask=np.zeros(256, dtype=np.bool_)),
        }
        c.kv_manager.prefetch_async.return_value = (1002, 256)
        self.assertEqual(c.poll_prefetch_batch(["k1"]), [False])
        self.assertEqual(c._prefetch_window._unconsumed, {})
        self.assertEqual(c._ongoing_prefetches, {"k1": 1002})
        self.assertEqual(c._window_active_blocks_sum, 4)

        # Direction B (foreground): k2 stages behind k1; k1 returns status="success" with 0 loaded
        # tokens -> reserves 0 unconsumed blocks and promotes k2 in the SAME poll_prefetch_batch!
        v2 = c.prefetch_async("k2", tokens, sglang_req_id="r2")
        self.assertGreaterEqual(v2, 1_000_000_000)
        c.kv_manager.try_wait.return_value = {
            1002: SimpleNamespace(status="success", return_mask=np.zeros(256, dtype=np.bool_)),
        }
        c.kv_manager.prefetch_async.return_value = (1003, 256)
        self.assertEqual(c.poll_prefetch_batch(["k1", "k2"]), [True, False])
        self.assertEqual(c.pop_prefetch_loaded_tokens("k1"), 0)
        self.assertEqual(c._prefetch_window._unconsumed, {})
        self.assertEqual(c._ongoing_prefetches, {"k2": 1003})
        self.assertEqual(c._window_active_blocks_sum, 4)

        # Partial load (128 tokens = 2 blocks out of 4 planned) reserves only 2 blocks, not 4.
        c.kv_manager.try_wait.return_value = {
            1003: SimpleNamespace(
                status="success",
                return_mask=np.concatenate(
                    [np.ones(128, dtype=np.bool_), np.zeros(128, dtype=np.bool_)]
                ),
            ),
        }
        self.assertTrue(c.check_prefetch_progress("k2"))
        self.assertEqual(c._prefetch_window._unconsumed["k2"].blocks, 2)
        self.assertEqual(c._window_active_blocks_sum, 2)

    def test_per_request_prefetch_coalesces_background_reap_within_round(self):
        # Regression test for P2 #3: with a still-running cancelled task in
        # _running_tasks, 16 sequential per-request prefetch_async calls must
        # poll try_wait at most once instead of 16 times, and a round-level
        # reap_background_tasks() reaps it immediately once the backend finishes.
        c = _DummyConnector(num_cpu_blocks=256, page_size=64)
        c.sticky_cancel_tids.add(900)
        c.kv_manager.prefetch_async.side_effect = [(900, 64)] + [
            (901 + i, 64) for i in range(16)
        ]
        pw.install_prefetch_window(c, max_blocks=64)
        tokens = np.arange(64, dtype=np.int64)

        self.assertEqual(c.prefetch_async("k_old", tokens, sglang_req_id="r_old"), 900)
        c.cancel_prefetch("k_old")
        self.assertIn(900, c._prefetch_window._running_tasks)
        self.assertTrue(c._prefetch_window._running_tasks[900].cancelled)

        c.kv_manager.try_wait.reset_mock()
        for i in range(16):
            tid = c.prefetch_async(f"k_{i}", tokens, sglang_req_id=f"r_{i}")
            self.assertEqual(tid, 901 + i)

        self.assertEqual(c.kv_manager.try_wait.call_count, 1)

        # Next scheduling round: backend task terminates and round-level reap frees it.
        c.sticky_cancel_tids.discard(900)
        reaped = c.reap_background_tasks()
        self.assertEqual(reaped, 1)
        self.assertNotIn(900, c._prefetch_window._running_tasks)

    def test_prefetch_propagates_l2_hit_tokens_when_l3_loaded_is_zero(self):
        c = _DummyConnector(num_cpu_blocks=256, page_size=64)
        c.kv_manager.prefetch_async.side_effect = [(2001, 0), (2002, 128)]
        pw.install_prefetch_window(c, max_blocks=64)
        tokens = np.arange(256, dtype=np.int64)

        # Single-request path: L3 loaded 0, but local Host L2 already had 192 tokens.
        self.assertEqual(c.prefetch_async("k_l2_only", tokens, sglang_req_id="r1"), 2001)
        c.kv_manager.try_wait.return_value = {
            2001: SimpleNamespace(
                status="success",
                return_mask=np.zeros(256, dtype=np.bool_),
                l2_hit_tokens=192,
            )
        }
        self.assertTrue(c.check_prefetch_progress("k_l2_only"))
        self.assertEqual(c._prefetch_loaded_tokens.pop("k_l2_only", 0), 0)
        self.assertEqual(c._prefetch_l2_hit_tokens.pop("k_l2_only", 0), 192)

        # Batch poll path: L2 had 128 tokens and L3 loaded 128 tail tokens.
        self.assertEqual(c.prefetch_async("k_l2_and_l3", tokens, sglang_req_id="r2"), 2002)
        c.kv_manager.try_wait.return_value = {
            2002: SimpleNamespace(
                status="success",
                return_mask=np.concatenate(
                    [np.zeros(128, dtype=np.bool_), np.ones(128, dtype=np.bool_)]
                ),
                l2_hit_tokens=128,
            )
        }
        self.assertEqual(c.poll_prefetch_batch(["k_l2_and_l3"]), [True])
        self.assertEqual(c._prefetch_loaded_tokens.pop("k_l2_and_l3", 0), 128)
        self.assertEqual(c._prefetch_l2_hit_tokens.pop("k_l2_and_l3", 0), 128)

    def test_empty_materialized_tokens_skips_prefetch_cleanly_in_single_and_batch(self):
        c = _DummyConnector(num_cpu_blocks=256, page_size=64)
        c.kv_manager.prefetch_async.return_value = (3001, 128)
        pw.install_prefetch_window(c, max_blocks=64)

        class _LazyEmpty:
            def __len__(self):
                return 128

            def __array__(self, dtype=None, copy=None):
                return np.asarray((), dtype=dtype)

        # Single path: empty materialized array skips kv_manager.prefetch_async and returns -1.
        self.assertEqual(
            c.prefetch_async("k_skip", _LazyEmpty(), sglang_req_id="r_skip"),
            -1,
        )
        c.kv_manager.prefetch_async.assert_not_called()
        self.assertNotIn("k_skip", c._ongoing_prefetches)

        # Batch path: mixed L1-hit skip + normal request only launches the normal request.
        tokens = np.arange(128, dtype=np.int64)
        res = c.prefetch_batch_async(
            [
                ("k_b_skip", _LazyEmpty(), "r_b_skip", None),
                ("k_b_hit", tokens, "r_b_hit", None),
            ]
        )
        self.assertEqual(res, [-1, 3001])
        c.kv_manager.prefetch_async.assert_called_once()

    def test_l1_full_hit_bypasses_full_prefetch_window_without_staging(self):
        c = _DummyConnector(num_cpu_blocks=256, page_size=64)
        c.kv_manager.prefetch_async.return_value = (4001, 128)
        # Window holds only 2 blocks (= 128 tokens); one cold request fills it.
        pw.install_prefetch_window(c, max_blocks=2)
        cold_tokens = np.arange(128, dtype=np.int64)
        self.assertEqual(
            c.prefetch_async("k_cold", cold_tokens, sglang_req_id="r_cold"),
            4001,
        )

        l1_checks = []
        materialize_calls = []

        class _L1HitTokens:
            def __len__(self):
                return 128

            def is_l1_full_hit(self):
                l1_checks.append(1)
                return True

            def __array__(self, dtype=None, copy=None):
                materialize_calls.append(1)
                return np.asarray((), dtype=dtype)

        # Single path: L1 full-hit must skip immediately even though window is full.
        self.assertEqual(
            c.prefetch_async("k_l1_single", _L1HitTokens(), sglang_req_id="r_l1_s"),
            -1,
        )
        self.assertEqual(len(l1_checks), 1)
        self.assertEqual(len(materialize_calls), 0)
        self.assertEqual(len(c._prefetch_window._staged), 0)

        # Batch path: L1 full-hit skips immediately while cold request stages.
        res = c.prefetch_batch_async(
            [
                ("k_l1_batch", _L1HitTokens(), "r_l1_b", None),
                ("k_cold_2", cold_tokens, "r_cold_2", None),
            ]
        )
        self.assertEqual(res[0], -1)
        self.assertGreaterEqual(res[1], 0)
        self.assertEqual(len(l1_checks), 2)
        self.assertEqual(len(materialize_calls), 0)
        self.assertEqual(list(c._prefetch_window._staged.keys()), ["k_cold_2"])

    def test_poll_does_not_rescan_staged_l1_and_cancel_releases_without_evicting_unconsumed(self):
        c = _DummyConnector(num_cpu_blocks=256, page_size=64)
        c.kv_manager.prefetch_async.side_effect = [(6001, 128), (6002, 128)]
        pw.install_prefetch_window(c, max_blocks=2)
        cold_tokens = np.arange(128, dtype=np.int64)

        # 1) Fill window with an inflight cold request k_run.
        self.assertEqual(c.prefetch_async("k_run", cold_tokens, sglang_req_id="r_run"), 6001)

        # 2) Stage k_staged while window is full; intake checks L1 once,
        #    subsequent polls while blocked perform ZERO L1 rescans.
        l1_checks = []

        class _StagedTokens:
            def __len__(self):
                return 128

            def is_l1_full_hit(self):
                l1_checks.append(1)
                return False

            def __array__(self, dtype=None, copy=None):
                return cold_tokens

        vid = c.prefetch_async("k_staged", _StagedTokens(), sglang_req_id="r_s")
        self.assertGreaterEqual(vid, 0)
        self.assertEqual(len(l1_checks), 1)

        l1_checks.clear()
        c.kv_manager.try_wait.return_value = {}
        self.assertEqual(c.poll_prefetch_batch(["k_run", "k_staged"]), [False, False])
        self.assertEqual(len(l1_checks), 0)

        # 3) Once k_run completes (unconsumed), SGLang cancelling k_staged on
        #    aligned L1 hit removes it before next poll -> k_run stays unconsumed.
        c.cancel_prefetch("k_staged")
        self.assertNotIn("k_staged", c._prefetch_window._staged)
        c.kv_manager.try_wait.return_value = {
            6001: SimpleNamespace(status="success", return_mask=np.ones(128, dtype=np.bool_))
        }
        self.assertEqual(c.poll_prefetch_batch(["k_run"]), [True])
        self.assertIn("k_run", c._prefetch_window._unconsumed)

        # 4) When budget frees up, promoting a staged request that warmed into L1
        #    re-checks is_l1_full_hit() before launching and skips kv_manager.prefetch_async.
        c2 = _DummyConnector(num_cpu_blocks=256, page_size=64)
        c2.kv_manager.prefetch_async.side_effect = [(7001, 128), (7002, 128)]
        pw.install_prefetch_window(c2, max_blocks=2)
        self.assertEqual(c2.prefetch_async("k1", cold_tokens, sglang_req_id="r1"), 7001)

        hot_now = [False]
        k2_l1_checks = []
        k2_materialized = []

        class _WarmBeforePromote:
            def __len__(self):
                return 128

            def is_l1_full_hit(self):
                k2_l1_checks.append(hot_now[0])
                return hot_now[0]

            def __array__(self, dtype=None, copy=None):
                k2_materialized.append(1)
                return cold_tokens

        self.assertGreaterEqual(
            c2.prefetch_async("k2", _WarmBeforePromote(), sglang_req_id="r2"), 0
        )
        # k1 finishes & is consumed -> budget opens; k2 warmed into L1 before promote!
        c2.kv_manager.try_wait.return_value = {
            7001: SimpleNamespace(status="success", return_mask=np.ones(128, dtype=np.bool_))
        }
        self.assertEqual(c2.poll_prefetch_batch(["k1"]), [True])
        c2.lookup_kv([1, 2], None, rid="k1", sglang_req_id="r1")
        hot_now[0] = True
        c2.kv_manager.try_wait.return_value = {}
        self.assertEqual(c2.poll_prefetch_batch(["k2"]), [True])
        self.assertEqual(k2_l1_checks, [False, True])
        self.assertEqual(k2_materialized, [])
        self.assertEqual(c2.kv_manager.prefetch_async.call_count, 1)

    def test_l3_adaptive_backoff_removed_while_l2_hit_skip_preserved(self):
        import os

        c = _DummyConnector(num_cpu_blocks=256, page_size=64)
        c._prefetch_l2_hit_tokens = {}
        prev_backoff = os.environ.get("FLEXKV_L3_PROBE_ADAPTIVE_BACKOFF")
        os.environ["FLEXKV_L3_PROBE_ADAPTIVE_BACKOFF"] = "1"
        try:
            pw.install_prefetch_window(c, max_blocks=64)
        finally:
            if prev_backoff is None:
                os.environ.pop("FLEXKV_L3_PROBE_ADAPTIVE_BACKOFF", None)
            else:
                os.environ["FLEXKV_L3_PROBE_ADAPTIVE_BACKOFF"] = prev_backoff
        ctrl = c._prefetch_window
        self.assertFalse(hasattr(ctrl, "_l3_backoff_enabled"))
        self.assertFalse(hasattr(ctrl, "_has_active_l3_backoff"))

        next_tid = [8000]

        def _fake_prefetch_async(**kwargs):
            next_tid[0] += 1
            return (next_tid[0], 0)

        c.kv_manager.prefetch_async.side_effect = _fake_prefetch_async
        tokens = np.arange(192, dtype=np.int64)

        # Even after repeated zero-loaded prefetches, subsequent prefetches still probe normally.
        for idx in range(5):
            rid = f"t{idx}"
            tid = c.prefetch_async(rid, tokens, sglang_req_id=f"r{idx}")
            self.assertGreaterEqual(tid, 0)
            c.kv_manager.try_wait.return_value = {
                tid: SimpleNamespace(
                    status="success",
                    return_mask=np.zeros(192, dtype=np.bool_),
                    l2_hit_tokens=64,
                )
            }
            self.assertEqual(c.poll_prefetch_batch([rid]), [True])
        self.assertEqual(c.kv_manager.prefetch_async.call_count, 5)

    def test_fast_harvest_local_completed_empty_graph_prefetch_single_and_batch(self):
        leader = _DummyConnector(is_leader=True, needs_sync=True, num_cpu_blocks=256, page_size=64)
        follower = _DummyConnector(is_leader=False, needs_sync=True, num_cpu_blocks=256, page_size=64)
        pw.install_prefetch_window(leader, max_blocks=64)
        pw.install_prefetch_window(follower, max_blocks=64)

        leader._sync_ctx.scatter.side_effect = lambda obj, channel=None: obj
        leader.kv_manager.prefetch_async.side_effect = [(501, 0), (502, 0), (503, 0)]
        leader.kv_manager.harvest_zero_op_prefetches.side_effect = [
            {501: 192},
            {502: 128},
        ]

        tokens = np.arange(256, dtype=np.int64)

        # 1) Single prefetch_async with locally-completed empty graph -> instant return -1 + l2_hit_tokens=192
        leader.logged_ops.clear()
        tid_s = leader.prefetch_async("k_s", tokens, sglang_req_id="r_s")
        follower._sync_ctx.scatter.side_effect = [
            leader._sync_ctx.scatter.call_args_list[-1].args[0]
        ]
        ftid_s = follower.prefetch_async("k_s", tokens, sglang_req_id="r_s")
        self.assertEqual((tid_s, ftid_s), (-1, -1))
        self.assertNotIn("k_s", leader._ongoing_prefetches)
        self.assertNotIn("k_s", follower._ongoing_prefetches)
        self.assertEqual(leader._prefetch_l2_hit_tokens.get("k_s"), 192)
        self.assertEqual(follower._prefetch_l2_hit_tokens.get("k_s"), 192)
        self.assertEqual(leader._prefetch_loaded_tokens.get("k_s"), 0)
        self.assertEqual(follower._prefetch_loaded_tokens.get("k_s"), 0)
        self.assertEqual(leader.logged_ops[-1][2], "skipped")
        self.assertEqual(leader.logged_ops[-1][4].get("reason"), "l2_hit")

        # 2) Batch prefetch_batch_async mixes local completed (502) and async probe pending (503)
        leader._sync_ctx.scatter.reset_mock()
        tids_b = leader.prefetch_batch_async([
            ("k_b_l2", tokens, 256, "r_b1", None),
            ("k_b_probe", tokens, 256, "r_b2", None),
        ])
        follower._sync_ctx.scatter.side_effect = [
            leader._sync_ctx.scatter.call_args_list[-1].args[0]
        ]
        ftids_b = follower.prefetch_batch_async([
            ("k_b_l2", tokens, 256, "r_b1", None),
            ("k_b_probe", tokens, 256, "r_b2", None),
        ])
        self.assertEqual(tids_b, [-1, 503])
        self.assertEqual(ftids_b, [-1, 503])
        self.assertEqual(leader._prefetch_l2_hit_tokens.get("k_b_l2"), 128)
        self.assertEqual(follower._prefetch_l2_hit_tokens.get("k_b_l2"), 128)
        self.assertNotIn("k_b_l2", leader._ongoing_prefetches)
        self.assertEqual(leader._ongoing_prefetches.get("k_b_probe"), 503)
        self.assertEqual(follower._ongoing_prefetches.get("k_b_probe"), 503)
        harvest_calls = [call.args[0] for call in leader.kv_manager.harvest_zero_op_prefetches.call_args_list]
        self.assertEqual(harvest_calls, [[501], [502, 503]])
        leader.kv_manager.try_wait.assert_not_called()

    def test_l1_hit_skip_and_failure_do_not_write_l2_hit_tokens(self):
        leader = _DummyConnector(is_leader=True, needs_sync=True, num_cpu_blocks=256, page_size=64)
        follower = _DummyConnector(is_leader=False, needs_sync=True, num_cpu_blocks=256, page_size=64)
        pw.install_prefetch_window(leader, max_blocks=64)
        pw.install_prefetch_window(follower, max_blocks=64)

        leader._sync_ctx.scatter.side_effect = lambda obj, channel=None: obj
        leader.kv_manager.prefetch_async.side_effect = RuntimeError("backend down")

        class _SkipTokens:
            def __init__(self, skip: bool):
                self._skip = skip

            def is_l1_full_hit(self):
                return self._skip

            def __len__(self):
                return 256

            def __array__(self, dtype=None):
                return np.arange(256, dtype=dtype or np.int64)

        # Pre-seed stale entries to ensure non-l2_hit_skip paths clear them.
        for conn in (leader, follower):
            conn._prefetch_loaded_tokens["k_l1_s"] = 99
            conn._prefetch_l2_hit_tokens["k_l1_s"] = 99
            conn._prefetch_loaded_tokens["k_err_s"] = 99
            conn._prefetch_l2_hit_tokens["k_err_s"] = 99

        # 1) Single prefetch_async on l1_hit_skip and launch exception
        tid_skip = leader.prefetch_async("k_l1_s", _SkipTokens(True), sglang_req_id="r1")
        follower._sync_ctx.scatter.side_effect = [
            leader._sync_ctx.scatter.call_args_list[-1].args[0]
        ]
        ftid_skip = follower.prefetch_async("k_l1_s", _SkipTokens(True), sglang_req_id="r1")
        self.assertEqual((tid_skip, ftid_skip), (-1, -1))
        for conn in (leader, follower):
            self.assertNotIn("k_l1_s", conn._prefetch_l2_hit_tokens)
            self.assertNotIn("k_l1_s", conn._prefetch_loaded_tokens)

        tid_err = leader.prefetch_async("k_err_s", _SkipTokens(False), sglang_req_id="r2")
        follower._sync_ctx.scatter.side_effect = [
            leader._sync_ctx.scatter.call_args_list[-1].args[0]
        ]
        ftid_err = follower.prefetch_async("k_err_s", _SkipTokens(False), sglang_req_id="r2")
        self.assertEqual((tid_err, ftid_err), (-1, -1))
        for conn in (leader, follower):
            self.assertNotIn("k_err_s", conn._prefetch_l2_hit_tokens)
            self.assertNotIn("k_err_s", conn._prefetch_loaded_tokens)

        # 2) Batch prefetch_batch_async on l1_hit_skip and launch exception
        leader._sync_ctx.scatter.reset_mock()
        for conn in (leader, follower):
            conn._prefetch_loaded_tokens["k_l1_b"] = 77
            conn._prefetch_l2_hit_tokens["k_l1_b"] = 77
            conn._prefetch_loaded_tokens["k_err_b"] = 77
            conn._prefetch_l2_hit_tokens["k_err_b"] = 77

        tids_b = leader.prefetch_batch_async([
            ("k_l1_b", _SkipTokens(True), 256, "rb1", None),
            ("k_err_b", _SkipTokens(False), 256, "rb2", None),
        ])
        follower._sync_ctx.scatter.side_effect = [
            leader._sync_ctx.scatter.call_args_list[-1].args[0]
        ]
        ftids_b = follower.prefetch_batch_async([
            ("k_l1_b", _SkipTokens(True), 256, "rb1", None),
            ("k_err_b", _SkipTokens(False), 256, "rb2", None),
        ])
        self.assertEqual(tids_b, [-1, -1])
        self.assertEqual(ftids_b, [-1, -1])
        for conn in (leader, follower):
            for rid in ("k_l1_b", "k_err_b"):
                self.assertNotIn(rid, conn._prefetch_l2_hit_tokens)
                self.assertNotIn(rid, conn._prefetch_loaded_tokens)

        # All three immediate outcomes have tid=-1, but only one permits L1 recovery.
        leader.kv_manager.prefetch_async.side_effect = [RuntimeError("down"), (901, 0)]
        leader.kv_manager.harvest_zero_op_prefetches.return_value = {901: 0}
        items = [("l1", _SkipTokens(True), 256, "a", None),
                 ("err", _SkipTokens(False), 256, "b", None),
                 ("l2", _SkipTokens(False), 256, "c", None)]
        leader._sync_ctx.scatter.reset_mock()
        results = leader.prefetch_batch_with_result(items)
        leader._sync_ctx.scatter.assert_called_once()
        follower._sync_ctx.scatter.side_effect = [leader._sync_ctx.scatter.call_args.args[0]]
        self.assertEqual(results, follower.prefetch_batch_with_result(items))
        self.assertEqual(results, [(-1, True, None), (-1, False, None), (-1, False, 0)])
        for conn in (leader, follower):
            self.assertNotIn("l2", conn._prefetch_l2_hit_tokens)
            self.assertNotIn("l2", conn._prefetch_loaded_tokens)

    def test_kvtask_harvest_zero_op_prefetches_works_without_async_probe_attr(self):
        """harvest_zero_op_prefetches works after shed_heavy_resources and without #8."""
        from types import SimpleNamespace
        from flexkv.common.transfer import TransferOpGraph
        from flexkv.kvtask import KVTask, KVTaskEngine, TaskStatus, TaskType

        mgr = object.__new__(KVTaskEngine)
        mgr.cache_config = SimpleNamespace(tokens_per_block=64)
        mgr.cache_engine = SimpleNamespace(
            tokens_per_block=64,
            abort_task=lambda *a, **kw: None,
        )
        mgr.tasks = {}
        mgr.prefetch_tasks = {}
        mgr.prefetch_jobs = {}
        mgr.graph_to_task = {}
        mgr._terminal_tasks = {}
        mgr._log_task_terminal = lambda *a, **kw: None
        mgr.release_graph = lambda *a, **kw: None
        mgr._notify_task_done = lambda *a, **kw: None

        g_empty = TransferOpGraph.create_empty_graph()
        cb_a = lambda: None
        cb_a.prefetch_local_hit_blocks = 3
        cb_a.cpu_matched_blocks = 3
        task_a = KVTask(
            task_id=10,
            task_type=TaskType.PREFETCH,
            task_end_op_id=-1,
            task_end_op_finished=False,
            status=TaskStatus.READY,
            token_ids=np.arange(256, dtype=np.int64),
            slot_mapping=np.zeros(256, dtype=np.int64),
            token_mask=np.ones(256, dtype=np.int64),
            graph=g_empty,
            return_mask=np.zeros(256, dtype=np.bool_),
            callback=cb_a,
            op_callback_dict={},
            prefetch_key="pk-a",
            prefetch_local_hit_blocks=3,
        )
        mgr.tasks[10] = task_a
        mgr.prefetch_tasks["pk-a"] = 10
        mgr.graph_to_task[g_empty.graph_id] = 10
        mgr._process_empty_graph(10)
        self.assertEqual(task_a.status, TaskStatus.COMPLETED)
        self.assertIsNone(task_a.graph)

        # Task C: completed prefetch that actually loaded L3 tokens -> must NOT be harvested.
        loaded_mask = np.zeros(256, dtype=np.bool_)
        loaded_mask[:128] = True
        task_c = KVTask(
            task_id=12,
            task_type=TaskType.PREFETCH,
            task_end_op_id=-1,
            task_end_op_finished=True,
            status=TaskStatus.COMPLETED,
            token_ids=np.arange(256, dtype=np.int64),
            slot_mapping=np.zeros(256, dtype=np.int64),
            token_mask=np.ones(256, dtype=np.int64),
            graph=None,
            return_mask=loaded_mask,
            callback=None,
            op_callback_dict={},
            prefetch_key="pk-c",
            prefetch_local_hit_blocks=2,
        )
        mgr.tasks[12] = task_c
        mgr.prefetch_tasks["pk-c"] = 12

        harvested = mgr.harvest_zero_op_prefetches([10, 12])
        self.assertEqual(harvested, {10: 192})
        self.assertNotIn(10, mgr.tasks)
        self.assertNotIn("pk-a", mgr.prefetch_tasks)
        self.assertNotIn(10, mgr._terminal_tasks)
        self.assertIn(12, mgr.tasks)

    def test_batch_poll_includes_cancelled_tasks_in_one_wait(self):
        c = _DummyConnector(page_size=64)
        pw.install_prefetch_window(c, max_blocks=16)
        c.kv_manager.prefetch_async.side_effect = [(i, 64) for i in range(10, 14)]
        c.prefetch_batch_async([(str(i), np.arange(64), 64, str(i), None) for i in range(4)])
        c.cancel_prefetch("1")
        c.cancel_prefetch("3")
        c.kv_manager.try_wait.reset_mock()
        self.assertEqual(c.poll_prefetch_batch(["0", "2"]), [False, False])
        c.kv_manager.try_wait.assert_called_once_with(task_ids=[10, 12, 11, 13])
        self.assertEqual(c._window_active_blocks_sum, 2)

    def test_window_batch_projects_once_and_releases_matching_blocks(self):
        c = _DummyConnector(page_size=64)
        pw.install_prefetch_window(c, max_blocks=128)
        w = c._prefetch_window
        w._usage = MagicMock(wraps=w._usage)
        c.kv_manager.prefetch_async.side_effect = range(32)
        c.kv_manager.harvest_zero_op_prefetches.return_value = {}
        rows = [(str(i), np.arange(256), 256, f"req{i}", None) for i in range(32)]
        self.assertEqual(c.prefetch_batch_async(rows), list(range(32)))
        self.assertEqual(w._usage.call_count, 1)
        self.assertEqual(c._window_active_blocks_sum, 128)
        c.kv_manager.try_wait.return_value = {
            i: SimpleNamespace(status="success", return_mask=np.ones(128, dtype=bool))
            for i in range(32)
        }
        self.assertTrue(all(c.poll_prefetch_batch([r[0] for r in rows])))
        self.assertEqual(c._window_active_blocks_sum, 64)
        c.lookup_kv_batch([(f"key{i}", None, 0, 256, f"req{i}", None) for i in range(16)])
        self.assertEqual(c._window_active_blocks_sum, 32)
        self.assertEqual(set(w._unconsumed), {str(i) for i in range(16, 32)})
        c.cancel_prefetch("20")
        c.cancel_prefetch("20")
        self.assertEqual(c._window_active_blocks_sum, 30)
        c.reset()
        self.assertEqual(c._window_active_blocks_sum, 0)

    def test_batch_harvest_flushes_before_defer_and_promoted_l1_skip_marks_rid(self):
        # P1: Tight window (max_blocks=4) with zero-op L2 hit A (4 blocks) + L3 miss B (4 blocks).
        # Harvesting A on budget pressure frees its 4 blocks so B launches immediately instead of staging.
        leader = _DummyConnector(is_leader=True, needs_sync=True, num_cpu_blocks=256, page_size=64)
        follower = _DummyConnector(is_leader=False, needs_sync=True, num_cpu_blocks=256, page_size=64)
        pw.install_prefetch_window(leader, max_blocks=4)
        pw.install_prefetch_window(follower, max_blocks=4)

        leader._sync_ctx.scatter.side_effect = lambda obj, channel=None: obj
        leader.kv_manager.prefetch_async.side_effect = [(801, 0), (802, 256)]
        leader.kv_manager.harvest_zero_op_prefetches.side_effect = [{801: 256}]

        tokens = np.arange(256, dtype=np.int64)
        tids = leader.prefetch_batch_async([
            ("k_a", tokens, 256, "ra", None),
            ("k_b", tokens, 256, "rb", None),
        ])
        follower._sync_ctx.scatter.side_effect = [
            leader._sync_ctx.scatter.call_args_list[-1].args[0]
        ]
        ftids = follower.prefetch_batch_async([
            ("k_a", tokens, 256, "ra", None),
            ("k_b", tokens, 256, "rb", None),
        ])
        self.assertEqual(tids, [-1, 802])
        self.assertEqual(ftids, [-1, 802])
        self.assertEqual(len(leader._staged_prefetches), 0)
        self.assertEqual(len(follower._staged_prefetches), 0)
        self.assertEqual(leader.kv_manager.prefetch_async.call_count, 2)
        self.assertEqual(leader._prefetch_l2_hit_tokens.get("k_a"), 256)
        self.assertEqual(follower._prefetch_l2_hit_tokens.get("k_a"), 256)

        # P2: Promoted staged item skipped via l1_hit_skip marks _prefetch_l1_skipped_rids on all ranks.
        class _PromotedSkipTokens:
            def __init__(self):
                self.skip = False

            def is_l1_full_hit(self):
                return self.skip

            def __len__(self):
                return 256

            def __array__(self, dtype=None):
                return np.arange(256, dtype=dtype or np.int64)

        promo_tok = _PromotedSkipTokens()
        tid_staged = leader.prefetch_async("k_staged", promo_tok, sglang_req_id="rs")
        follower._sync_ctx.scatter.side_effect = [
            leader._sync_ctx.scatter.call_args_list[-1].args[0]
        ]
        ftid_staged = follower.prefetch_async("k_staged", promo_tok, sglang_req_id="rs")
        self.assertGreaterEqual(tid_staged, 0)
        self.assertEqual(tid_staged, ftid_staged)
        self.assertIn("k_staged", leader._staged_prefetches)

        # Task 802 finishes with loaded=0, freeing budget for promotion; meanwhile k_staged becomes L1 hit.
        promo_tok.skip = True
        leader.kv_manager.try_wait.return_value = {
            802: SimpleNamespace(status="success", return_mask=np.zeros(256, dtype=np.bool_), l2_hit_tokens=0)
        }
        leader._sync_ctx.scatter.reset_mock()
        done_flags = leader.poll_prefetch_batch(["k_b", "k_staged"])
        follower._sync_ctx.scatter.side_effect = [
            leader._sync_ctx.scatter.call_args_list[-1].args[0]
        ]
        fdone_flags = follower.poll_prefetch_batch(["k_b", "k_staged"])
        self.assertEqual(done_flags, [True, True])
        self.assertEqual(fdone_flags, [True, True])
        self.assertIn("k_staged", leader._prefetch_l1_skipped_rids)
        self.assertIn("k_staged", follower._prefetch_l1_skipped_rids)
        self.assertNotIn("k_staged", leader._prefetch_l2_hit_tokens)
        self.assertNotIn("k_staged", follower._prefetch_l2_hit_tokens)


if __name__ == "__main__":
    unittest.main()
