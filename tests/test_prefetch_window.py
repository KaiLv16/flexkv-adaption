"""Standalone tests for FLEXKV_L3_PREFETCH_MAX_BLOCKS and MAX_INFLIGHT gating."""

from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
from threading import Event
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
        self._pending_lookups = {}
        self._pending_lookup_contexts = {}
        self._sync_ctx = SimpleNamespace(
            is_sync_leader=is_leader,
            needs_sync=needs_sync,
            scatter=MagicMock(),
        )
        self.kv_manager = MagicMock()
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

    def test_parse_prefetch_max_inflight(self):
        self.assertEqual(pw.parse_prefetch_max_inflight(None, 16), 0)
        self.assertEqual(pw.parse_prefetch_max_inflight("", 16), 0)
        self.assertEqual(pw.parse_prefetch_max_inflight("0", 16), 0)
        self.assertEqual(pw.parse_prefetch_max_inflight("12", 16), 12)
        self.assertEqual(pw.parse_prefetch_max_inflight("max_running_requests", 16), 16)
        self.assertEqual(pw.parse_prefetch_max_inflight("MAX_RUNNING_REQUESTS", 24), 24)
        # Missing / invalid max_running_requests falls back safely to default 64.
        self.assertEqual(pw.parse_prefetch_max_inflight("max_running_requests", None), 64)
        self.assertEqual(pw.parse_prefetch_max_inflight("max_running_requests", 0), 64)
        with self.assertRaises(ValueError):
            pw.parse_prefetch_max_inflight("-2", 16)
        with self.assertRaises(ValueError):
            pw.parse_prefetch_max_inflight("abc", 16)


class TestPrefetchWindowGating(unittest.TestCase):
    def test_early_prefetch_cannot_reuse_foreground_credits(self):
        for batched in (False, True):
            with self.subTest(batched=batched):
                connector = _DummyConnector()
                entered, resume = Event(), Event()
                tokens = np.arange(4 * connector.page_size, dtype=np.int64)

                def prefetch(**kwargs):
                    entered.set()
                    self.assertTrue(resume.wait(3))
                    return 10, len(kwargs["token_ids"])

                connector.kv_manager.prefetch_async.side_effect = prefetch
                pw.install_prefetch_window(connector, max_blocks=4, max_inflight=1)

                with ThreadPoolExecutor(max_workers=1) as pool:
                    if batched:
                        future = pool.submit(connector.prefetch_batch_async, [
                            ("foreground", tokens, "req-1", None),
                            ("staged", tokens, "req-2", None),
                        ])
                    else:
                        future = pool.submit(connector.prefetch_async, "foreground", tokens)
                    try:
                        self.assertTrue(entered.wait(3))
                        self.assertEqual(
                            connector.try_submit_early_prefetch("early", tokens), -1
                        )
                    finally:
                        resume.set()
                    result = future.result(3)
                self.assertEqual(result[0] if batched else result, 10)
                self.assertEqual(connector.kv_manager.prefetch_async.call_count, 1)
                self.assertEqual(connector._window_active_blocks_sum, 4)
                self.assertFalse(connector._foreground_reservations)

    def test_inflight_staging_and_fifo_promotion_batch(self):
        c = _DummyConnector()
        c.kv_manager.prefetch_async.side_effect = [(10, 128), (11, 128), (12, 128), (13, 128)]
        inflight, blocks = pw.install_prefetch_window(c, max_blocks=0, max_inflight=2)
        self.assertEqual((inflight, blocks), (2, 0))
        # When max_blocks == 0, lookup_kv is untouched.
        self.assertNotIn("lookup_kv", c.__dict__)
        self.assertNotIn("lookup_kv_batch", c.__dict__)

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

        # Complete k0; poll_prefetch_batch should settle k0 and promote k2 in FIFO order.
        c.kv_manager.try_wait.return_value = {
            10: SimpleNamespace(status="success", return_mask=np.ones(128, dtype=np.bool_)),
        }
        done_flags = c.poll_prefetch_batch(["k0", "k1", "k2", "k3"])
        self.assertEqual(done_flags, [True, False, False, False])
        self.assertEqual(c.pop_prefetch_loaded_tokens("k0"), 128)
        self.assertEqual(set(c._ongoing_prefetches), {"k1", "k2"})
        self.assertEqual(list(c._staged_prefetches), ["k3"])

        # Staged cancel drops k3 without calling kv_manager.cancel.
        c.cancel_prefetch("k3")
        self.assertEqual(c._staged_prefetches, {})
        c.kv_manager.cancel.assert_not_called()

    def test_block_window_admission_lookup_release_and_ttl(self):
        c = _DummyConnector(num_cpu_blocks=20, page_size=64)
        c.kv_manager.prefetch_async.side_effect = [(1, 256), (2, 256), (3, 256), (4, 1024)]
        inflight, blocks = pw.install_prefetch_window(c, max_blocks=8, max_inflight=4)
        self.assertEqual((inflight, blocks), (4, 8))
        self.assertIn("lookup_kv", c.__dict__)
        self.assertIn("lookup_kv_batch", c.__dict__)

        # k0 (4 blks) + k1 (4 blks) fill the 8-block window; k2 (4 blks) must stage.
        t0 = c.prefetch_async("k0", np.arange(256, dtype=np.int64), sglang_req_id="r0")
        t1 = c.prefetch_async("k1", np.arange(256, dtype=np.int64), sglang_req_id="r1")
        t2 = c.prefetch_async("k2", np.arange(256, dtype=np.int64), sglang_req_id="r2")
        self.assertEqual((t0, t1), (1, 2))
        self.assertGreaterEqual(t2, 1_000_000_000)
        self.assertEqual(c._window_active_blocks_sum, 8)

        # k0 completes -> still holds 4 unconsumed blocks until lookup_kv releases r0.
        c.kv_manager.try_wait.return_value = {
            1: SimpleNamespace(status="success", return_mask=np.ones(256, dtype=np.bool_)),
        }
        self.assertTrue(c.check_prefetch_progress("k0"))
        self.assertIn("k0", c._window_unconsumed_rids)
        self.assertEqual(c._window_active_blocks_sum, 8)
        # k2 still blocked because r0 has not been consumed yet and k1 is still ongoing.
        self.assertFalse(c.check_prefetch_progress("k2"))
        self.assertIn("k2", c._staged_prefetches)

        # lookup_kv for r0 releases k0's 4 blocks, unblocking k2 on next poll.
        c.lookup_kv([1, 2], None, rid="k0", sglang_req_id="r0")
        self.assertEqual(c._window_active_blocks_sum, 4)
        self.assertFalse(c.check_prefetch_progress("k2"))
        self.assertIn("k2", c._ongoing_prefetches)
        self.assertEqual(c._window_active_blocks_sum, 8)

        # Verify oversized single request is admitted when active == 0.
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

        pw.install_prefetch_window(leader, max_blocks=8, max_inflight=4)
        pw.install_prefetch_window(follower, max_blocks=8, max_inflight=4)

        def sync_scatter(obj, channel=None):
            return obj

        leader._sync_ctx.scatter.side_effect = sync_scatter

        # Launch k0 (6 blks), stage k1 (6 blks).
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

        # k0 completes -> enters unconsumed (6 blks).
        leader._sync_ctx.scatter.reset_mock()
        leader.kv_manager.try_wait.return_value = {
            10: SimpleNamespace(status="success", return_mask=np.ones(384, dtype=np.bool_)),
        }
        self.assertTrue(leader.check_prefetch_progress("k0"))
        follower._sync_ctx.scatter.side_effect = [leader._sync_ctx.scatter.call_args_list[0].args[0]]
        self.assertTrue(follower.check_prefetch_progress("k0"))
        self.assertEqual(leader._window_active_blocks_sum, 6)
        self.assertEqual(follower._window_active_blocks_sum, 6)

        # No ongoing prefetches and r0 was never consumed -> poll_prefetch_batch evicts unconsumed k0
        # so staged head k1 is promoted on both leader and follower.
        leader._sync_ctx.scatter.reset_mock()
        leader.poll_prefetch_batch(["k1"])
        follower._sync_ctx.scatter.side_effect = [leader._sync_ctx.scatter.call_args_list[0].args[0]]
        follower.poll_prefetch_batch(["k1"])
        self.assertEqual(leader._ongoing_prefetches, {"k1": 11})
        self.assertEqual(follower._ongoing_prefetches, {"k1": 11})
        self.assertEqual(leader._window_unconsumed_rids, {})
        self.assertEqual(follower._window_unconsumed_rids, {})

    def test_disabled_when_both_limits_zero(self):
        c = _DummyConnector()
        inflight, blocks = pw.install_prefetch_window(c, max_blocks=0, max_inflight=0)
        self.assertEqual((inflight, blocks), (0, 0))
        self.assertEqual(c._prefetch_max_blocks, 0)
        self.assertEqual(c._prefetch_max_inflight, 0)
        self.assertNotIn("prefetch_async", c.__dict__)
        self.assertNotIn("lookup_kv", c.__dict__)

    def test_block_window_only_allows_unlimited_inflight(self):
        c = _DummyConnector(num_cpu_blocks=20, page_size=64)
        c.kv_manager.prefetch_async.side_effect = [(1, 64), (2, 64), (3, 64), (4, 64)]
        inflight, blocks = pw.install_prefetch_window(c, max_blocks=3, max_inflight=0)
        self.assertEqual((inflight, blocks), (0, 3))
        tids = [
            c.prefetch_async(f"k{i}", np.arange(64, dtype=np.int64), sglang_req_id=f"r{i}")
            for i in range(4)
        ]
        # First 3 (3 blocks total) launch immediately; 4th stages only due to max_blocks=3.
        self.assertEqual(tids[:3], [1, 2, 3])
        self.assertGreaterEqual(tids[3], 1_000_000_000)
        self.assertEqual(len(c._ongoing_prefetches), 3)
        self.assertEqual(list(c._staged_prefetches), ["k3"])

    def test_oversized_foreground_with_smaller_early_reservation_does_not_stall(self):
        c = _DummyConnector(num_cpu_blocks=20, page_size=64)
        c.kv_manager.prefetch_async.side_effect = [(10, 256), (11, 320)]
        pw.install_prefetch_window(c, max_blocks=4, max_inflight=2)

        early_tid = c.try_submit_early_prefetch(
            "req-1", np.arange(4 * 64, dtype=np.int64)
        )
        self.assertEqual(early_tid, 10)
        self.assertEqual(c._early_reserved_blocks, 4)

        fg_tid = c.prefetch_async(
            "rid-1", np.arange(5 * 64, dtype=np.int64), sglang_req_id="req-1"
        )
        self.assertEqual(fg_tid, 11)
        self.assertFalse(c._staged_prefetches)
        self.assertEqual(c._early_reserved_blocks, 0)
        self.assertEqual(c._window_active_blocks_sum, 5)
        self.assertEqual(c.kv_manager.prefetch_async.call_count, 2)
        c.kv_manager.cancel.assert_called_once_with([10])

    def test_early_adopt_timeout_preserves_single_owner_and_prefix_index(self):
        c = _DummyConnector(num_cpu_blocks=20, page_size=64)
        entered, resume = Event(), Event()
        tokens = np.arange(2 * 64, dtype=np.int64)
        prefetch_tasks = {}

        def prefetch(**kwargs):
            entered.set()
            self.assertTrue(resume.wait(5))
            prefetch_tasks["prefix-key"] = 10
            return 10, len(kwargs["token_ids"])

        c.kv_manager.prefetch_async.side_effect = prefetch
        pw.install_prefetch_window(c, max_blocks=8, max_inflight=1)

        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(c.try_submit_early_prefetch, "req-slow", tokens)
            self.assertTrue(entered.wait(3))
            # Timeout waiting for slow background submit stages the foreground
            # request without issuing a duplicate prefetch_async call.
            fg_tid = c.prefetch_async("rid-slow", tokens, sglang_req_id="req-slow")
            self.assertGreaterEqual(fg_tid, 1_000_000_000)
            self.assertEqual(list(c._staged_prefetches), ["rid-slow"])
            self.assertEqual(c.kv_manager.prefetch_async.call_count, 1)

            # Polling while background is still submitting returns non-blockingly.
            t0 = time.monotonic()
            self.assertEqual(c.poll_prefetch_batch(["rid-slow"]), [False])
            self.assertLess(time.monotonic() - t0, 0.25)
            self.assertEqual(list(c._staged_prefetches), ["rid-slow"])
            self.assertEqual(c.kv_manager.prefetch_async.call_count, 1)

            resume.set()
            early_ret = fut.result(3)

        self.assertEqual(early_ret, 10)
        # Next poll adopts the single background task without cancel/overwrite.
        self.assertEqual(c.poll_prefetch_batch(["rid-slow"]), [False])
        self.assertEqual(c._ongoing_prefetches, {"rid-slow": 10})
        self.assertFalse(c._staged_prefetches)
        self.assertFalse(c._early_prefetches)
        self.assertEqual(c._early_reserved_blocks, 0)
        self.assertEqual(c.kv_manager.prefetch_async.call_count, 1)
        c.kv_manager.cancel.assert_not_called()
        self.assertEqual(prefetch_tasks.get("prefix-key"), 10)

    def test_staged_early_owner_breaks_head_of_line_deadlock_on_admit_and_poll(self):
        tokens_b = np.arange(4 * 64, dtype=np.int64)
        tokens_a = np.arange(2 * 64, dtype=np.int64)
        tokens_c = np.arange(1 * 64, dtype=np.int64)

        # Subtest A: single-request admit adopts early reservation behind staged head A.
        c = _DummyConnector(num_cpu_blocks=20, page_size=64)
        c.kv_manager.prefetch_async.side_effect = [(10, 256), (11, 128), (12, 64)]
        pw.install_prefetch_window(c, max_blocks=4, max_inflight=4)
        self.assertEqual(c.try_submit_early_prefetch("req-B", tokens_b), 10)
        v_a = c.prefetch_async("rid-A", tokens_a, sglang_req_id="req-A")
        self.assertGreaterEqual(v_a, 1_000_000_000)
        self.assertEqual(list(c._staged_prefetches), ["rid-A"])
        self.assertEqual(c.prefetch_async("rid-B", tokens_b, sglang_req_id="req-B"), 10)
        self.assertEqual(c._ongoing_prefetches, {"rid-B": 10})
        self.assertEqual(list(c._staged_prefetches), ["rid-A"])

        # Subtest B: poll_prefetch_batch promotes staged early owner B past blocked A,
        # while keeping non-early C behind A; check_prefetch_progress does the same.
        for use_single_poll in (False, True):
            with self.subTest(use_single_poll=use_single_poll):
                c2 = _DummyConnector(num_cpu_blocks=20, page_size=64)
                entered, resume = Event(), Event()

                def slow_b(**kwargs):
                    if len(kwargs["token_ids"]) == len(tokens_b):
                        entered.set()
                        self.assertTrue(resume.wait(5))
                        return 20, len(tokens_b)
                    return 21, len(kwargs["token_ids"])

                c2.kv_manager.prefetch_async.side_effect = slow_b
                pw.install_prefetch_window(c2, max_blocks=4, max_inflight=4)

                with ThreadPoolExecutor(max_workers=1) as pool:
                    fut = pool.submit(c2.try_submit_early_prefetch, "req-B", tokens_b)
                    self.assertTrue(entered.wait(3))
                    v_a2 = c2.prefetch_async("rid-A", tokens_a, sglang_req_id="req-A")
                    v_b2 = c2.prefetch_async("rid-B", tokens_b, sglang_req_id="req-B")
                    v_c2 = c2.prefetch_async("rid-C", tokens_c, sglang_req_id="req-C")
                    self.assertGreaterEqual(min(v_a2, v_b2, v_c2), 1_000_000_000)
                    resume.set()
                    self.assertEqual(fut.result(3), 20)

                self.assertEqual(
                    list(c2._staged_prefetches), ["rid-A", "rid-B", "rid-C"]
                )
                if use_single_poll:
                    self.assertFalse(c2.check_prefetch_progress("rid-A"))
                else:
                    self.assertEqual(
                        c2.poll_prefetch_batch(["rid-A", "rid-B", "rid-C"]),
                        [False, False, False],
                    )
                self.assertEqual(c2._ongoing_prefetches, {"rid-B": 20})
                self.assertEqual(list(c2._staged_prefetches), ["rid-A", "rid-C"])
                self.assertEqual(c2._early_reserved_blocks, 0)

    def test_poll_sweeps_expired_early_reservation_to_unblock_staged_head(self):
        tokens_b = np.arange(4 * 64, dtype=np.int64)
        tokens_a = np.arange(2 * 64, dtype=np.int64)
        for use_single_poll in (False, True):
            with self.subTest(use_single_poll=use_single_poll):
                c = _DummyConnector(num_cpu_blocks=20, page_size=64)
                c.kv_manager.prefetch_async.side_effect = [(30, 256), (31, 128)]
                pw.install_prefetch_window(c, max_blocks=4, max_inflight=4)

                self.assertEqual(
                    c.try_submit_early_prefetch("req-B", tokens_b, ttl_s=1.0), 30
                )
                v_a = c.prefetch_async("rid-A", tokens_a, sglang_req_id="req-A")
                self.assertGreaterEqual(v_a, 1_000_000_000)
                self.assertEqual(list(c._staged_prefetches), ["rid-A"])

                with c._early_prefetch_lock:
                    c._early_prefetches["req-B"]["created_mono"] -= 10.0

                if use_single_poll:
                    self.assertFalse(c.check_prefetch_progress("rid-A"))
                else:
                    self.assertEqual(c.poll_prefetch_batch(["rid-A"]), [False])

                c.kv_manager.cancel.assert_called_once_with([30])
                self.assertFalse(c._early_prefetches)
                self.assertEqual(c._early_reserved_blocks, 0)
                self.assertEqual(c._ongoing_prefetches, {"rid-A": 31})
                self.assertFalse(c._staged_prefetches)


if __name__ == "__main__":
    unittest.main()
