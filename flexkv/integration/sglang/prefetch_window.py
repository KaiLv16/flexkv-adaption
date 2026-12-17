# cython: annotation_typing=False
"""Single-threaded L3 prefetch sliding block window controller for ``FlexKVConnector``.

Enforces a sliding Host L2 block budget (``FLEXKV_L3_PREFETCH_MAX_BLOCKS``,
``"auto"`` = ``num_cpu_blocks // 2``) with FIFO staging so L3→L2 prefetches
never overwhelm the local Host L2 cache pool.

Architecture
------------
Two strictly orthogonal state machines live inside ``_PrefetchWindowController``
(all calls execute on the scheduler main thread — no background threads or locks):

1. **Backend Resource Ledger** (leader-authoritative):
   Tracks physical Host/inflight occupancy across ``_running_tasks`` (keyed by
   ``task_id``, covering active foreground prefetches, timed-out/cancelled tasks
   still draining on the backend, and fire-and-forget lookahead warmups) and
   ``_unconsumed`` (completed prefetches waiting for ``lookup_kv`` consumption).
   *Invariant*: a launched ``task_id`` stays in ``_running_tasks`` (consuming 1
   inflight slot + its block budget) until ``kv_manager.try_wait()`` observes a
   backend terminal status. Request-side timeouts or ``reset()`` never release
   backend budget early.

2. **Request Wait State** (replicated identically across all TP/CP ranks via
   ``scatter``): ``connector._ongoing_prefetches`` and ``_staged``.
   *Invariant*: collective ``scatter`` participation depends solely on
   replicated deterministic state (never on rank-local clocks).
"""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from enum import Enum
import logging
import os
import time
import types
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


class _DefaultScatterChannel(Enum):
    PREFETCH_START = "prefetch_start"
    PREFETCH_PROGRESS = "prefetch_progress"


_UNSET_SENTINEL = object()
_DEFER_BUDGET = object()
_TERMINAL_STATUSES = frozenset({"success", "failed", "cancelled", "not_found", "timeout"})


class _BackendTask:
    """Launched backend task holding inflight/block budget until terminal ``try_wait``."""

    __slots__ = (
        "task_id",
        "req_key",
        "rid",
        "blocks",
        "planned_tokens",
        "cancelled",
        "is_warmup",
    )

    def __init__(
        self,
        *,
        task_id: int,
        req_key: str,
        blocks: int,
        rid: Optional[str] = None,
        planned_tokens: int = 0,
        cancelled: bool = False,
        is_warmup: bool = False,
    ):
        self.task_id = int(task_id)
        self.req_key = req_key
        self.rid = rid
        self.blocks = int(blocks)
        self.planned_tokens = int(planned_tokens)
        self.cancelled = bool(cancelled)
        self.is_warmup = bool(is_warmup)


class _UnconsumedBlocks:
    """Completed L2 blocks waiting for ``lookup_kv`` consumption or eviction."""

    __slots__ = ("rid", "req_key", "blocks", "created_mono")

    def __init__(self, *, rid: str, req_key: str, blocks: int, created_mono: float):
        self.rid = rid
        self.req_key = req_key
        self.blocks = int(blocks)
        self.created_mono = float(created_mono)


class _StagedPrefetch:
    """Request queued in FIFO order waiting for backend window admission."""

    __slots__ = (
        "rid",
        "token_ids",
        "req_key",
        "namespace",
        "count",
        "blocks",
        "context",
        "virtual_id",
        "staged_mono",
    )

    def __init__(
        self, rid, token_ids, req_key, namespace, count, blocks, context, virtual_id
    ):
        self.rid = rid
        self.token_ids = token_ids
        self.req_key = req_key
        self.namespace = namespace
        self.count = count
        self.blocks = blocks
        self.context = context
        self.virtual_id = virtual_id
        self.staged_mono = time.monotonic()


def parse_prefetch_max_blocks(raw, num_cpu_blocks=0) -> int:
    """Parse ``FLEXKV_L3_PREFETCH_MAX_BLOCKS`` into a nonnegative block budget."""
    if raw is None:
        return 0
    val = str(raw).strip().lower()
    if not val or val == "0":
        return 0
    if val == "auto":
        if int(num_cpu_blocks or 0) <= 0:
            raise ValueError(
                "FLEXKV_L3_PREFETCH_MAX_BLOCKS=auto requires positive num_cpu_blocks"
            )
        return max(1, int(num_cpu_blocks) // 2)
    try:
        parsed = int(val)
    except ValueError as exc:
        raise ValueError(
            "FLEXKV_L3_PREFETCH_MAX_BLOCKS must be a nonnegative integer or 'auto'"
        ) from exc
    if parsed < 0:
        raise ValueError(
            "FLEXKV_L3_PREFETCH_MAX_BLOCKS must be a nonnegative integer or 'auto'"
        )
    return parsed


def _status_value(response) -> str:
    status = getattr(response, "status", None)
    value = getattr(status, "value", status)
    return str(value).lower() if value is not None else "missing"


def _extract_response_loaded_tokens(response, fallback_planned: int = 0) -> int:
    return_mask = getattr(response, "return_mask", None)
    if return_mask is None:
        return int(fallback_planned)
    if isinstance(return_mask, list):
        return sum(int(np.count_nonzero(mask)) for mask in return_mask)
    return int(np.count_nonzero(return_mask))


def _extract_loaded_tokens(connector, rid: str, response) -> int:
    return _extract_response_loaded_tokens(
        response, int(connector._prefetch_planned_tokens.get(rid, 0))
    )


def _unpack_batch_item(item):
    if len(item) == 5:
        rid, token_ids, token_count, sglang_req_id, namespace = item
    elif len(item) == 4:
        rid, token_ids, sglang_req_id, namespace = item
        token_count = None
    else:
        raise ValueError(f"Expected 4- or 5-tuple prefetch item, got len={len(item)}")
    count = int(token_count if token_count is not None else len(token_ids))
    return rid, token_ids, count, sglang_req_id, namespace


class _PrefetchWindowController:
    """Single-threaded two-ledger admission, staging, and block-window controller."""

    def __init__(
        self,
        connector,
        *,
        max_blocks: int,
        max_staged: int,
        scatter_channels,
        unconsumed_ttl_s: float = 60.0,
        reset_drain_timeout_s: float = 5.0,
    ):
        self._connector = connector
        self.max_blocks = int(max_blocks)
        self.max_staged = int(max_staged)
        self._scatter_channels = scatter_channels
        self._unconsumed_ttl_s = float(unconsumed_ttl_s)
        self._reset_drain_timeout_s = max(0.0, float(reset_drain_timeout_s))

        # --- Ledger 1: Backend physical resource occupancy ---
        self._running_tasks: dict[int, _BackendTask] = {}
        self._unconsumed: dict[str, _UnconsumedBlocks] = {}
        # --- Ledger 2: Replicated request wait state ---
        self._staged: dict[str, _StagedPrefetch] = {}
        self._token_counts: dict[str, int] = {}
        self._consumed_since_poll = False
        self._next_virtual_id = 1_000_000_000
        self._last_bg_reap_mono: float = 0.0
        self._last_bg_reap_tids: tuple[int, ...] = ()
        self._bg_reap_coalesce_s: float = 0.05

        # Derived observability mirror.
        connector._window_active_blocks_sum = 0

    # ------------------------------------------------------------------
    # Backend-ledger helpers
    # ------------------------------------------------------------------

    def _page_size(self) -> int:
        return max(1, int(getattr(self._connector, "page_size", 64) or 64))

    def _tokens_to_blocks(self, tokens: int) -> int:
        ps = self._page_size()
        return max(1, (int(tokens) + ps - 1) // ps) if int(tokens) > 0 else 0

    def _actual_loaded_blocks(self, task: Optional[_BackendTask], loaded_tokens: int) -> int:
        if task is None or task.blocks <= 0 or int(loaded_tokens) <= 0:
            return 0
        loaded_blocks = self._tokens_to_blocks(int(loaded_tokens))
        return min(task.blocks, loaded_blocks) if loaded_blocks > 0 else 0

    def _usage(
        self,
        *,
        backend_terminal_tids: AbstractSet[int] = frozenset(),
        new_unconsumed_blocks: int = 0,
        evicted_unconsumed_rids: AbstractSet[str] = frozenset(),
    ) -> int:
        """Return active blocks reserved in backend ledger."""
        blocks = int(new_unconsumed_blocks)
        for tid, task in self._running_tasks.items():
            if tid not in backend_terminal_tids:
                blocks += task.blocks
        for u_rid, unc in self._unconsumed.items():
            if u_rid not in evicted_unconsumed_rids:
                blocks += unc.blocks
        return blocks

    def _sync_stats(self) -> None:
        self._connector._window_active_blocks_sum = self._usage()

    def _has_active_req_key(self, req_key: str) -> bool:
        for task in self._running_tasks.values():
            if task.req_key == req_key:
                return True
        for unc in self._unconsumed.values():
            if unc.req_key == req_key:
                return True
        return False

    def _cancel_tasks_quiet(self, task_ids: list[int]) -> None:
        km = self._connector.kv_manager
        tids = [int(t) for t in task_ids if int(t) >= 0]
        if not tids or km is None or not hasattr(km, "cancel"):
            return
        try:
            km.cancel(tids)
        except Exception:  # noqa: BLE001
            logger.debug("[FlexKV] prefetch task cancel failed for %s", tids)

    def _reap_bg_responses(self, bg_tids: list[int], responses: dict, now: float) -> int:
        reaped = 0
        for tid in bg_tids:
            resp = responses.get(tid)
            if resp is None:
                continue
            status = _status_value(resp)
            if status not in _TERMINAL_STATUSES:
                continue
            task = self._running_tasks.pop(tid, None)
            if task is not None:
                reaped += 1
                if (
                    task.is_warmup
                    and not task.cancelled
                    and status == "success"
                ):
                    loaded_tokens = _extract_response_loaded_tokens(
                        resp, task.planned_tokens
                    )
                    if self.max_blocks > 0:
                        actual_blocks = self._actual_loaded_blocks(task, loaded_tokens)
                        if actual_blocks > 0:
                            u_key = f"__warmup__:{task.req_key}"
                            self._unconsumed[u_key] = _UnconsumedBlocks(
                                rid=u_key,
                                req_key=task.req_key,
                                blocks=actual_blocks,
                                created_mono=now,
                            )
        if reaped:
            self._sync_stats()
        self._last_bg_reap_mono = now
        self._last_bg_reap_tids = tuple(
            tid
            for tid, task in self._running_tasks.items()
            if task.cancelled or task.is_warmup
        )
        return reaped

    def _reap_background_tasks_on_leader(self, *, force: bool = True) -> int:
        """Non-blocking ``try_wait`` for cancelled or lookahead-warmup tasks.

        When ``force=False`` (bursty per-request admission/warmup calls within
        one scheduling round), coalesce redundant ``try_wait`` polls for the
        exact same background task set within ``_bg_reap_coalesce_s``.
        """
        c = self._connector
        if not c._sync_ctx.is_sync_leader or c.kv_manager is None:
            return 0
        bg_tids = [
            tid
            for tid, task in self._running_tasks.items()
            if task.cancelled or task.is_warmup
        ]
        if not bg_tids:
            self._last_bg_reap_tids = ()
            return 0
        bg_key = tuple(bg_tids)
        if (
            not force
            and bg_key == self._last_bg_reap_tids
            and (time.monotonic() - self._last_bg_reap_mono) < self._bg_reap_coalesce_s
        ):
            return 0
        try:
            responses = c.kv_manager.try_wait(task_ids=bg_tids) or {}
        except Exception:  # noqa: BLE001
            return 0
        return self._reap_bg_responses(bg_tids, responses, time.monotonic())

    def reap_background_tasks(self) -> int:
        """Force one leader-only background task reap for the current scheduling round."""
        return self._reap_background_tasks_on_leader(force=True)

    def _scatter(self, payload: dict[str, Any], channel, _exchange=None) -> dict[str, Any]:
        if _exchange is not None:
            return _exchange(payload)
        if self._connector._sync_ctx.needs_sync:
            return self._connector._sync_ctx.scatter(payload, channel=channel)
        return payload

    # ------------------------------------------------------------------
    # Leader-only lookahead L2 probe & fire-and-forget L3 warmup
    # ------------------------------------------------------------------

    def probe_l2_and_warmup_l3(
        self,
        req_key: str,
        token_ids,
        prefix_skip: int,
        *,
        namespace=None,
        min_l2_hit: int = 0,
        skip_probe: bool = False,
    ) -> tuple[int, bool]:
        """Leader-only pure-local L2 check + non-blocking L3->L2 warmup.

        Never touches collective scatter, ``_ongoing_prefetches``, or
        ``_staged``, so it cannot cause cross-rank divergence or block
        admission. Respects ``max_blocks`` budget and
        releases its local ``get_match`` probe immediately via ``cancel``.
        When ``skip_probe=True`` (caller already observed live L2 miss in the
        current step), skips the redundant ``get_match`` probe.
        """
        c = self._connector
        if (
            not c._prefetch_enabled
            or getattr(c, "_chunked_prefetch", False)
            or not c._sync_ctx.is_sync_leader
            or c.kv_manager is None
            or not req_key
        ):
            return 0, False

        self._reap_background_tasks_on_leader(force=False)
        if self._staged or self._has_active_req_key(req_key):
            return 0, False

        ids = np.asarray(token_ids() if callable(token_ids) else token_ids, dtype=np.int64)
        token_count = int(ids.size)
        if ids.ndim != 1 or token_count <= 0:
            return 0, False
        skip = max(0, min(int(prefix_skip), token_count))
        if skip >= token_count:
            return 0, False

        blocks = self._tokens_to_blocks(token_count)
        active_blocks = self._usage()
        if self.max_blocks > 0 and active_blocks + blocks > self.max_blocks:
            return 0, False

        resolved_ns = c._cache_namespace(namespace)
        l2_hit = 0
        if not skip_probe:
            mask = np.zeros(token_count, dtype=bool)
            mask[skip:] = True
            try:
                res = c.kv_manager.get_match(
                    token_ids=ids,
                    token_mask=mask,
                    cpu_only=True,
                    swa_aware=c._swa_kv_pool is not None,
                    namespace=resolved_ns,
                )
                if res is not None:
                    match_tid, matched = res
                    if match_tid >= 0:
                        self._cancel_tasks_quiet([match_tid])
                    raw_hit = int(matched.sum()) if matched is not None else 0
                    ps = self._page_size()
                    l2_hit = (raw_hit // ps) * ps
            except Exception as exc:  # noqa: BLE001
                logger.debug("[FlexKV] lookahead L2 probe failed for %s: %s", req_key, exc)
                return 0, False

            threshold = max(self._page_size(), int(min_l2_hit))
            if l2_hit >= threshold:
                return l2_hit, False

        try:
            pf_res = c.kv_manager.prefetch_async(
                token_ids=ids,
                namespace=resolved_ns,
                swa_aware=c._swa_kv_pool is not None,
            )
            tid = int(pf_res[0]) if isinstance(pf_res, tuple) else int(pf_res)
            planned = int(pf_res[1]) if isinstance(pf_res, tuple) and len(pf_res) > 1 else 0
        except Exception as exc:  # noqa: BLE001
            logger.debug("[FlexKV] lookahead L3 warmup failed for %s: %s", req_key, exc)
            return l2_hit, False

        if tid < 0:
            return l2_hit, False

        self._running_tasks[tid] = _BackendTask(
            task_id=tid,
            req_key=req_key,
            rid=None,
            blocks=blocks,
            planned_tokens=planned,
            is_warmup=True,
        )
        self._sync_stats()
        return l2_hit, True

    # ------------------------------------------------------------------
    # Foreground admission & launch (leader main thread)
    # ------------------------------------------------------------------

    def _admit_and_launch_on_leader(
        self,
        rid: str,
        token_ids,
        count: int,
        blocks: int,
        namespace,
        req_key: str,
        *,
        allow_new: bool,
        backend_terminal_tids: AbstractSet[int] = frozenset(),
        new_unconsumed_blocks: int = 0,
        evicted_unconsumed_rids: AbstractSet[str] = frozenset(),
        reap_bg: bool = True,
    ):
        c = self._connector
        if reap_bg:
            self._reap_background_tasks_on_leader(force=False)

        # Evaluate cheap read-only L1 full-hit skip BEFORE checking FIFO or
        # window budget so an already-resident request is never staged behind
        # cold requests when the prefetch window is full, and a promoted staged
        # request re-verifies L1 freshness right before launching an L3 RPC.
        skip_fn = getattr(token_ids, "is_l1_full_hit", None)
        if callable(skip_fn):
            try:
                if skip_fn():
                    return -1, 0, "l1_hit_skip"
            except Exception as exc:  # noqa: BLE001
                return -1, 0, str(exc)

        if not allow_new:
            return _DEFER_BUDGET

        active_blocks = self._usage(
            backend_terminal_tids=backend_terminal_tids,
            new_unconsumed_blocks=new_unconsumed_blocks,
            evicted_unconsumed_rids=evicted_unconsumed_rids,
        )
        if (
            self.max_blocks > 0
            and active_blocks > 0
            and active_blocks + blocks > self.max_blocks
        ):
            return _DEFER_BUDGET

        try:
            ids = np.asarray(
                token_ids() if callable(token_ids) else token_ids, dtype=np.int64
            )
            if ids.ndim != 1 or len(ids) != count:
                if len(ids) == 0:
                    return -1, 0, "l1_hit_skip"
                raise ValueError(
                    f"Expected 1-D prefetch token_ids of len {count}, got {ids.shape}"
                )
            resolved_ns = c._cache_namespace(namespace)
            res = c.kv_manager.prefetch_async(
                token_ids=ids,
                namespace=resolved_ns,
                swa_aware=c._swa_kv_pool is not None,
            )
            tid = int(res[0]) if isinstance(res, tuple) else int(res)
            planned = int(res[1]) if isinstance(res, tuple) and len(res) > 1 else 0
            return tid, planned, ""
        except Exception as exc:  # noqa: BLE001
            return -1, 0, str(exc)

    # ------------------------------------------------------------------
    # State transition helpers (replicated on all ranks)
    # ------------------------------------------------------------------

    def _commit_staged(
        self, rid: str, token_ids, req_key: str, namespace, count: int, blocks: int, context, virtual_id: int
    ) -> None:
        self._staged[rid] = _StagedPrefetch(
            rid, token_ids, req_key, namespace, count, blocks, context, virtual_id
        )

    def _commit_ongoing(
        self,
        rid: str,
        task_id: int,
        planned_tokens: int,
        count: int,
        blocks: int,
        req_key: str,
        context,
    ) -> None:
        c = self._connector
        tid = int(task_id)
        context.task_id = tid
        c._ongoing_prefetches[rid] = tid
        c._prefetch_contexts[rid] = context
        c._prefetch_planned_tokens[rid] = int(planned_tokens)
        c._prefetch_loaded_tokens.pop(rid, None)
        getattr(c, "_prefetch_l2_hit_tokens", {}).pop(rid, None)
        l1_skipped = getattr(c, "_prefetch_l1_skipped_rids", None)
        if isinstance(l1_skipped, set):
            l1_skipped.discard(rid)
        self._token_counts[rid] = int(count)
        self._running_tasks[tid] = _BackendTask(
            task_id=tid,
            req_key=req_key,
            rid=rid,
            blocks=blocks,
            planned_tokens=planned_tokens,
        )
        self._sync_stats()
        if c._sync_ctx.is_sync_leader:
            c._log_cache_op(context, "launch", "running", tokens=int(count))

    def _apply_ongoing_completion(
        self,
        rid: str,
        status: str,
        loaded_tokens: int,
        backend_terminal: bool,
        now_mono: float,
        l2_hit_tokens: int = 0,
    ) -> None:
        c = self._connector
        task_id = c._ongoing_prefetches.pop(rid, None)
        c._prefetch_planned_tokens.pop(rid, None)
        token_count = self._token_counts.pop(rid, 0)
        c._prefetch_loaded_tokens[rid] = int(loaded_tokens) if status == "success" else 0
        if hasattr(c, "_prefetch_l2_hit_tokens"):
            c._prefetch_l2_hit_tokens[rid] = (
                int(l2_hit_tokens) if status == "success" else 0
            )

        if task_id is not None:
            if backend_terminal:
                task = self._running_tasks.pop(task_id, None)
                if status == "success" and self.max_blocks > 0:
                    actual_blocks = self._actual_loaded_blocks(task, loaded_tokens)
                    if actual_blocks > 0 and task is not None:
                        self._unconsumed[rid] = _UnconsumedBlocks(
                            rid=rid,
                            req_key=task.req_key,
                            blocks=actual_blocks,
                            created_mono=now_mono,
                        )
            else:
                # Timed out on request side while still draining in FlexKV backend:
                # retain inflight + block occupancy until try_wait() confirms termination.
                task = self._running_tasks.get(task_id)
                if task is not None:
                    task.cancelled = True
                    task.rid = None
            self._sync_stats()

        context = c._pop_context("_prefetch_contexts", rid, "prefetch", task_id)
        if c._sync_ctx.is_sync_leader:
            extra = {"loaded_tokens": int(loaded_tokens)} if status == "success" else {}
            if status == "timeout":
                extra["reason"] = "wait_timeout"
            elif status == "cancelled":
                extra["reason"] = "cancelled"
            elif status == "failed":
                extra["reason"] = "backend_failed"
            c._log_cache_op(
                context, "complete", status, tokens=token_count, **extra
            )

    def _apply_staged_timeout(self, s_rid: str) -> None:
        c = self._connector
        staged = self._staged.pop(s_rid, None)
        if staged is None:
            return
        c._prefetch_loaded_tokens[s_rid] = 0
        if hasattr(c, "_prefetch_l2_hit_tokens"):
            c._prefetch_l2_hit_tokens[s_rid] = 0
        if c._sync_ctx.is_sync_leader:
            c._log_cache_op(
                staged.context, "complete", "timeout", reason="staged_wait_timeout"
            )

    def _record_prefetch_skip_or_failure(
        self, rid: str, count: int, context, planned_tokens: int, err: str
    ) -> None:
        c = self._connector
        if err == "l2_hit_skip":
            c._prefetch_loaded_tokens[rid] = 0
            if hasattr(c, "_prefetch_l2_hit_tokens"):
                c._prefetch_l2_hit_tokens[rid] = int(planned_tokens)
        else:
            c._prefetch_loaded_tokens.pop(rid, None)
            if hasattr(c, "_prefetch_l2_hit_tokens"):
                c._prefetch_l2_hit_tokens.pop(rid, None)
        if not c._sync_ctx.is_sync_leader:
            return
        if err == "l1_hit_skip":
            c._log_cache_op(context, "complete", "skipped", reason="l1_hit")
        elif err == "l2_hit_skip":
            c._log_cache_op(
                context, "complete", "skipped", tokens=int(count), reason="l2_hit"
            )
        else:
            c._log_cache_op(
                context,
                "complete",
                "failed",
                reason="task_not_created" if not err else None,
                error=err or None,
            )

    def _commit_prefetch_start_outcome(
        self,
        rid: str,
        token_ids,
        req_key: str,
        namespace,
        count: int,
        blocks: int,
        context,
        task_id: int,
        planned_tokens: int,
        staged: bool,
        err: str,
    ) -> int:
        tid = int(task_id)
        if staged and tid >= 0:
            self._commit_staged(
                rid, token_ids, req_key, namespace, count, blocks, context, tid
            )
        elif tid >= 0:
            self._commit_ongoing(
                rid, tid, planned_tokens, count, blocks, req_key, context
            )
        else:
            self._record_prefetch_skip_or_failure(rid, count, context, planned_tokens, err)
        return tid

    def _apply_window_transitions(self, payload: dict, now_apply: float) -> None:
        for entry in payload.get("completed", ()):
            rid, status, loaded, backend_terminal = entry[:4]
            l2_hit = int(entry[4]) if len(entry) > 4 else 0
            self._apply_ongoing_completion(
                rid, status, int(loaded), bool(backend_terminal),
                now_apply, l2_hit_tokens=l2_hit,
            )
        for s_rid in payload.get("timed_out_staged", ()):
            self._apply_staged_timeout(s_rid)
        self._release_evicted_unconsumed(payload.get("evicted_unconsumed", ()))
        for promo in payload.get("promoted", ()):
            self._apply_promoted_entry(*promo)

    def _collect_window_transitions_on_leader(
        self,
        now: float,
        *,
        backend_terminal_tids: AbstractSet[int] = frozenset(),
        new_unconsumed_blocks: int = 0,
        max_promotions: Optional[int] = None,
    ) -> dict[str, list]:
        timed_out = self._collect_timed_out_staged_on_leader(now)
        evicted = self._collect_evictions_on_leader(
            now,
            backend_terminal_tids=backend_terminal_tids,
            new_unconsumed_blocks=new_unconsumed_blocks,
            skip_staged_rids=set(timed_out),
        )
        promoted = self._promote_staged_on_leader(
            backend_terminal_tids=backend_terminal_tids,
            new_unconsumed_blocks=new_unconsumed_blocks,
            evicted_unconsumed_rids=set(evicted),
            skip_rids=set(timed_out),
            max_promotions=max_promotions,
        )
        return {
            "timed_out_staged": timed_out,
            "evicted_unconsumed": evicted,
            "promoted": promoted,
        }

    def _apply_promoted_entry(
        self, s_rid: str, task_id: int, planned_tokens: int, err: str
    ) -> None:
        staged = self._staged.pop(s_rid, None)
        if staged is None:
            return
        tid = int(task_id)
        l1_skipped = getattr(self._connector, "_prefetch_l1_skipped_rids", None)
        if tid >= 0:
            if isinstance(l1_skipped, set):
                l1_skipped.discard(s_rid)
            staged.context.start_ns = time.perf_counter_ns()
            self._commit_ongoing(
                s_rid, tid, planned_tokens, staged.count, staged.blocks,
                staged.req_key, staged.context,
            )
        else:
            if err == "l1_hit_skip":
                if not isinstance(l1_skipped, set):
                    l1_skipped = set()
                    self._connector._prefetch_l1_skipped_rids = l1_skipped
                l1_skipped.add(s_rid)
            elif isinstance(l1_skipped, set):
                l1_skipped.discard(s_rid)
            self._record_prefetch_skip_or_failure(
                s_rid, staged.count, staged.context, planned_tokens, err
            )

    def _release_evicted_unconsumed(self, evicted_rids) -> None:
        if not evicted_rids:
            return
        changed = False
        for rid in evicted_rids:
            if self._unconsumed.pop(rid, None) is not None:
                changed = True
        if changed:
            self._sync_stats()

    def release_by_req_id(self, sglang_req_id, rid=None) -> int:
        if self.max_blocks <= 0:
            return 0
        target = (
            str(sglang_req_id)
            if sglang_req_id is not None and sglang_req_id is not _UNSET_SENTINEL
            else None
        )
        freed = 0
        for u_rid in list(self._unconsumed):
            if u_rid in self._staged:
                continue
            unc = self._unconsumed[u_rid]
            if (rid is not None and u_rid == rid) or (
                target is not None and unc.req_key == target
            ):
                freed += unc.blocks
                del self._unconsumed[u_rid]
        if freed > 0:
            self._consumed_since_poll = True
            self._sync_stats()
        return freed

    # ------------------------------------------------------------------
    # Leader-side poll helpers
    # ------------------------------------------------------------------

    def _settle_ongoing_on_leader(self, rid: str, task_id: int, responses: dict):
        """Return ``(done, status, loaded_tokens, l2_hit_tokens, backend_terminal)``."""
        c = self._connector
        status = "running"
        done = False
        backend_terminal = False
        loaded_tokens = 0
        l2_hit_tokens = 0
        response = responses.get(task_id)
        if response is not None:
            status = _status_value(response)
            done = status in _TERMINAL_STATUSES
            backend_terminal = done
            if done and status == "success":
                loaded_tokens = _extract_loaded_tokens(c, rid, response)
                l2_hit_tokens = max(
                    0, int(getattr(response, "l2_hit_tokens", 0) or 0)
                )
        if not done and c._prefetch_wait_s is not None:
            context = c._prefetch_contexts[rid]
            elapsed_s = (time.perf_counter_ns() - context.start_ns) / 1e9
            if elapsed_s >= c._prefetch_wait_s:
                try:
                    c.kv_manager.cancel([task_id])
                except Exception:  # noqa: BLE001
                    logger.exception("FlexKV timed-out prefetch cancellation failed")
                done = True
                status = "timeout"
                backend_terminal = False
                loaded_tokens = 0
                l2_hit_tokens = 0
        return done, status, int(loaded_tokens), int(l2_hit_tokens), backend_terminal

    def _collect_timed_out_staged_on_leader(self, now: float) -> list[str]:
        wait_s = getattr(self._connector, "_prefetch_wait_s", None)
        if wait_s is None:
            return []
        wait_s_f = float(wait_s)
        return [
            s_rid
            for s_rid, staged in self._staged.items()
            if now - staged.staged_mono >= wait_s_f
        ]

    def _collect_evictions_on_leader(
        self,
        now: float,
        *,
        backend_terminal_tids: AbstractSet[int] = frozenset(),
        new_unconsumed_blocks: int = 0,
        skip_staged_rids: AbstractSet[str] = frozenset(),
    ) -> list[str]:
        if self.max_blocks <= 0:
            return []
        evicted: list[str] = []
        prior_unconsumed: list[tuple[str, int]] = []
        for u_rid, unc in self._unconsumed.items():
            if now - unc.created_mono >= self._unconsumed_ttl_s:
                evicted.append(u_rid)
            else:
                prior_unconsumed.append((u_rid, unc.blocks))

        remaining_staged = [
            st
            for s_rid, st in self._staged.items()
            if s_rid not in skip_staged_rids
        ]
        running_inflight = sum(
            1
            for tid, task in self._running_tasks.items()
            if tid not in backend_terminal_tids and not task.is_warmup
        )
        if remaining_staged and prior_unconsumed and running_inflight == 0:
            head_blocks = remaining_staged[0].blocks
            projected = self._usage(
                backend_terminal_tids=backend_terminal_tids,
                new_unconsumed_blocks=new_unconsumed_blocks,
                evicted_unconsumed_rids=set(evicted),
            )
            if projected > 0 and projected + head_blocks > self.max_blocks:
                for u_rid, u_blocks in prior_unconsumed:
                    evicted.append(u_rid)
                    projected -= u_blocks
                    if projected <= 0 or projected + head_blocks <= self.max_blocks:
                        break
        return evicted

    def _harvest_zero_op_prefetches_on_leader(
        self, task_ids: list[int]
    ) -> dict[int, int]:
        if not task_ids:
            return {}
        harvest_fn = getattr(
            self._connector.kv_manager, "harvest_zero_op_prefetches", None
        )
        if not callable(harvest_fn):
            return {}
        try:
            return dict(harvest_fn(task_ids) or {})
        except Exception:  # noqa: BLE001
            return {}

    def _promote_staged_on_leader(
        self,
        *,
        backend_terminal_tids: AbstractSet[int] = frozenset(),
        new_unconsumed_blocks: int = 0,
        evicted_unconsumed_rids: AbstractSet[str] = frozenset(),
        skip_rids: AbstractSet[str] = frozenset(),
        max_promotions: Optional[int] = None,
    ) -> list[tuple[str, int, int, str]]:
        promoted: list[tuple[str, int, int, str]] = []
        sim_extra_blocks = 0
        for s_rid, staged in list(self._staged.items()):
            if s_rid in skip_rids:
                continue
            if max_promotions is not None and len(promoted) >= max_promotions:
                break
            active_blocks = self._usage(
                backend_terminal_tids=backend_terminal_tids,
                new_unconsumed_blocks=new_unconsumed_blocks + sim_extra_blocks,
                evicted_unconsumed_rids=evicted_unconsumed_rids,
            )
            if (
                self.max_blocks > 0
                and active_blocks > 0
                and active_blocks + staged.blocks > self.max_blocks
            ):
                break
            res = self._admit_and_launch_on_leader(
                s_rid,
                staged.token_ids,
                staged.count,
                staged.blocks,
                staged.namespace,
                staged.req_key,
                allow_new=True,
                backend_terminal_tids=backend_terminal_tids,
                new_unconsumed_blocks=new_unconsumed_blocks + sim_extra_blocks,
                evicted_unconsumed_rids=evicted_unconsumed_rids,
                reap_bg=False,
            )
            if res is _DEFER_BUDGET:
                break
            tid, planned, err = res
            if tid >= 0 and planned == 0:
                harvested = self._harvest_zero_op_prefetches_on_leader([tid])
                if tid in harvested:
                    tid, planned, err = -1, int(harvested[tid]), "l2_hit_skip"
            promoted.append((s_rid, tid, planned, err))
            if tid >= 0:
                sim_extra_blocks += staged.blocks
            elif err in ("l1_hit_skip", "l2_hit_skip"):
                continue
            else:
                break
        return promoted

    # ------------------------------------------------------------------
    # Public connector methods
    # ------------------------------------------------------------------

    def prefetch_async(
        self,
        rid: str,
        token_ids,
        sglang_req_id=_UNSET_SENTINEL,
        namespace=None,
        *,
        candidate_start_token: int = 0,
        token_count=None,
        _exchange=None,
    ) -> int:
        del candidate_start_token
        c = self._connector
        if not c._prefetch_enabled or not rid:
            return -1
        if rid in c._ongoing_prefetches:
            return c._ongoing_prefetches[rid]
        if rid in self._staged:
            return self._staged[rid].virtual_id
        count = int(token_count if token_count is not None else len(token_ids))
        if count <= 0:
            return -1
        blocks = self._tokens_to_blocks(count)
        resolved_req_id = (
            rid
            if sglang_req_id is _UNSET_SENTINEL or sglang_req_id is None
            else sglang_req_id
        )
        req_key = str(resolved_req_id)
        context = c._new_op_context("prefetch", rid, resolved_req_id)

        payload = {"task_id": -1, "planned_tokens": 0, "staged": False, "error": ""}
        if c._sync_ctx.is_sync_leader and c.kv_manager is not None:
            res = self._admit_and_launch_on_leader(
                rid,
                token_ids,
                count,
                blocks,
                namespace,
                req_key,
                allow_new=not self._staged,
            )
            if res is not _DEFER_BUDGET:
                tid, planned, err = res
                if tid >= 0 and planned == 0:
                    harvested = self._harvest_zero_op_prefetches_on_leader([tid])
                    if tid in harvested:
                        tid, planned, err = -1, int(harvested[tid]), "l2_hit_skip"
                payload["task_id"] = tid
                payload["planned_tokens"] = planned
                payload["error"] = err
            elif len(c._ongoing_prefetches) + len(self._staged) < self.max_staged:
                self._next_virtual_id += 1
                payload["task_id"] = self._next_virtual_id
                payload["staged"] = True

        payload = self._scatter(
            payload, self._scatter_channels.PREFETCH_START, _exchange=_exchange
        )
        return self._commit_prefetch_start_outcome(
            rid,
            token_ids,
            req_key,
            namespace,
            count,
            blocks,
            context,
            int(payload["task_id"]),
            int(payload.get("planned_tokens", 0)),
            bool(payload.get("staged")),
            payload.get("error", ""),
        )

    def prefetch_batch_async(self, items):
        c = self._connector
        if not c._prefetch_enabled or not items:
            return [-1] * len(items)
        if len(items) == 1:
            rid, token_ids, count, sglang_req_id, namespace = _unpack_batch_item(
                items[0]
            )
            return [
                self.prefetch_async(
                    rid,
                    token_ids,
                    sglang_req_id,
                    namespace=namespace,
                    token_count=count,
                )
            ]

        results = [-1] * len(items)
        pending = []
        seen_rids = set()
        for idx, item in enumerate(items):
            rid, token_ids, count, sglang_req_id, namespace = _unpack_batch_item(item)
            if not rid or count <= 0:
                continue
            if rid in c._ongoing_prefetches:
                results[idx] = c._ongoing_prefetches[rid]
                continue
            if rid in self._staged:
                results[idx] = self._staged[rid].virtual_id
                continue
            if rid in seen_rids:
                continue
            seen_rids.add(rid)
            blocks = self._tokens_to_blocks(count)
            resolved_req_id = rid if sglang_req_id is None else sglang_req_id
            req_key = str(resolved_req_id)
            context = c._new_op_context("prefetch", rid, resolved_req_id)
            pending.append(
                (idx, rid, token_ids, req_key, namespace, count, blocks, context)
            )
        if not pending:
            return results

        payload: dict[str, Any] = {"entries": []}
        if c._sync_ctx.is_sync_leader and c.kv_manager is not None:
            self._reap_background_tasks_on_leader()
            sim_staged = len(self._staged)
            fifo_blocked = sim_staged > 0
            launched = 0
            sim_blocks = 0
            unharvested_zero_op: list[tuple[int, int, int]] = []

            def _flush_unharvested_zero_op() -> bool:
                nonlocal launched, sim_blocks
                if not unharvested_zero_op:
                    return False
                harvested = self._harvest_zero_op_prefetches_on_leader(
                    [t for _, t, _ in unharvested_zero_op]
                )
                freed = False
                for entry_idx, tid, blk in unharvested_zero_op:
                    if tid in harvested:
                        entry = payload["entries"][entry_idx]
                        payload["entries"][entry_idx] = (
                            entry[0], -1, int(harvested[tid]), False, "l2_hit_skip"
                        )
                        launched = max(0, launched - 1)
                        sim_blocks = max(0, sim_blocks - blk)
                        freed = True
                unharvested_zero_op.clear()
                return freed

            for _idx, rid, token_ids, req_key, namespace, count, blocks, _ctx in pending:
                item_allow_new = not fifo_blocked
                if item_allow_new and self.max_blocks > 0:
                    active_blocks = self._usage(new_unconsumed_blocks=sim_blocks)
                    if active_blocks > 0 and active_blocks + blocks > self.max_blocks:
                        if _flush_unharvested_zero_op():
                            active_blocks = self._usage(new_unconsumed_blocks=sim_blocks)
                        if active_blocks > 0 and active_blocks + blocks > self.max_blocks:
                            item_allow_new = False
                res = self._admit_and_launch_on_leader(
                    rid,
                    token_ids,
                    count,
                    blocks,
                    namespace,
                    req_key,
                    allow_new=item_allow_new,
                    new_unconsumed_blocks=sim_blocks,
                    reap_bg=False,
                )
                if res is not _DEFER_BUDGET:
                    tid, planned, err = res
                    payload["entries"].append((rid, tid, planned, False, err))
                    if tid >= 0:
                        launched += 1
                        sim_blocks += blocks
                        if planned == 0:
                            unharvested_zero_op.append(
                                (len(payload["entries"]) - 1, tid, blocks)
                            )
                else:
                    if (
                        unharvested_zero_op
                        and len(c._ongoing_prefetches) + launched + sim_staged >= self.max_staged
                    ):
                        _flush_unharvested_zero_op()
                    fifo_blocked = True
                    if len(c._ongoing_prefetches) + launched + sim_staged < self.max_staged:
                        self._next_virtual_id += 1
                        payload["entries"].append(
                            (rid, self._next_virtual_id, 0, True, "")
                        )
                        sim_staged += 1
                    else:
                        payload["entries"].append((rid, -1, 0, False, ""))
            _flush_unharvested_zero_op()

        payload = self._scatter(payload, self._scatter_channels.PREFETCH_START)
        pending_by_rid = {entry[1]: entry for entry in pending}
        for rid, task_id, planned_tokens, staged, err in payload["entries"]:
            idx, _r, token_ids, req_key, namespace, count, blocks, context = (
                pending_by_rid[rid]
            )
            results[idx] = self._commit_prefetch_start_outcome(
                rid, token_ids, req_key, namespace, count, blocks, context,
                int(task_id), int(planned_tokens), bool(staged), err,
            )
        return results

    def check_prefetch_progress(
        self, rid: str, *, _exchange=None, _results=None
    ) -> bool:
        c = self._connector
        if not c._prefetch_enabled:
            return True

        if rid in c._ongoing_prefetches:
            task_id = c._ongoing_prefetches[rid]
            done, status, loaded_tokens, l2_hit_tokens, backend_terminal = (
                False,
                "running",
                0,
                0,
                False,
            )
            if c._sync_ctx.is_sync_leader and c.kv_manager is not None:
                try:
                    completed = (
                        c.kv_manager.try_wait(task_ids=[task_id]) or {}
                        if _results is None
                        else _results
                    )
                except Exception as exc:  # noqa: BLE001
                    context = c._prefetch_contexts.get(rid) or c._new_op_context(
                        "prefetch", rid, task_id=task_id
                    )
                    c._log_cache_op(context, "poll", "failed", error=str(exc))
                    completed = {}
                done, status, loaded_tokens, l2_hit_tokens, backend_terminal = (
                    self._settle_ongoing_on_leader(rid, task_id, completed)
                )
            payload = self._scatter(
                {
                    "done": done,
                    "status": status,
                    "loaded_tokens": loaded_tokens,
                    "l2_hit_tokens": l2_hit_tokens,
                    "backend_terminal": backend_terminal,
                },
                self._scatter_channels.PREFETCH_PROGRESS,
                _exchange=_exchange,
            )
            if payload["done"]:
                self._apply_ongoing_completion(
                    rid,
                    payload["status"],
                    int(payload["loaded_tokens"]),
                    bool(payload.get("backend_terminal", payload["status"] != "timeout")),
                    time.monotonic(),
                    l2_hit_tokens=int(payload.get("l2_hit_tokens", 0)),
                )
            return bool(payload["done"])

        if rid in self._staged:
            # Collective participation MUST depend solely on replicated
            # deterministic state — never on rank-local clocks.
            head_rid = next(iter(self._staged))
            if rid != head_rid:
                return False

            payload: dict[str, Any] = {
                "timed_out_staged": [],
                "evicted_unconsumed": [],
                "promoted": [],
            }
            if c._sync_ctx.is_sync_leader and c.kv_manager is not None:
                self._reap_background_tasks_on_leader()
                payload = self._collect_window_transitions_on_leader(
                    time.monotonic(), max_promotions=1
                )

            if self.max_blocks > 0:
                self._consumed_since_poll = False
            payload = self._scatter(
                payload, self._scatter_channels.PREFETCH_PROGRESS, _exchange=_exchange
            )
            self._apply_window_transitions(payload, time.monotonic())
            return rid not in self._staged and rid not in c._ongoing_prefetches

        return True

    def poll_prefetch_batch(self, rids):
        c = self._connector
        if not rids:
            return []
        if not c._prefetch_enabled:
            return [True] * len(rids)
        if len(rids) == 1 and not self._staged:
            return [self.check_prefetch_progress(rids[0])]

        ongoing_ids = [
            (rid, c._ongoing_prefetches[rid])
            for rid in rids
            if rid in c._ongoing_prefetches
        ]
        payload: dict[str, Any] = {
            "completed": [],
            "timed_out_staged": [],
            "evicted_unconsumed": [],
            "promoted": [],
        }

        if c._sync_ctx.is_sync_leader and c.kv_manager is not None:
            now = time.monotonic()
            bg_tids = [
                tid
                for tid, task in self._running_tasks.items()
                if task.cancelled or task.is_warmup
            ]
            poll_tids = [tid for _, tid in ongoing_ids] + [
                tid for tid in bg_tids if tid not in {t for _, t in ongoing_ids}
            ]
            responses = {}
            if poll_tids:
                try:
                    responses = c.kv_manager.try_wait(task_ids=poll_tids) or {}
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[FlexKV] poll_prefetch_batch try_wait failed: %s", exc)
                    responses = {}

            self._reap_bg_responses(bg_tids, responses, now)

            completed_entries = []
            backend_terminal_tids: set[int] = set()
            new_unconsumed_blocks = 0
            for rid, tid in ongoing_ids:
                done, status, loaded, l2_hit, backend_terminal = (
                    self._settle_ongoing_on_leader(rid, tid, responses)
                )
                if done:
                    completed_entries.append(
                        (rid, status, loaded, backend_terminal, l2_hit)
                    )
                    if backend_terminal:
                        backend_terminal_tids.add(tid)
                        if status == "success" and self.max_blocks > 0:
                            task = self._running_tasks.get(tid)
                            new_unconsumed_blocks += self._actual_loaded_blocks(
                                task, loaded
                            )

            payload["completed"] = completed_entries
            payload.update(
                self._collect_window_transitions_on_leader(
                    now,
                    backend_terminal_tids=backend_terminal_tids,
                    new_unconsumed_blocks=new_unconsumed_blocks,
                    max_promotions=None,
                )
            )

        if self.max_blocks > 0:
            self._consumed_since_poll = False
        payload = self._scatter(payload, self._scatter_channels.PREFETCH_PROGRESS)
        self._apply_window_transitions(payload, time.monotonic())

        return [
            rid not in c._ongoing_prefetches and rid not in self._staged
            for rid in rids
        ]

    def cancel_prefetch(self, rid: str) -> None:
        c = self._connector
        staged = self._staged.pop(rid, None)
        self._unconsumed.pop(rid, None)
        l1_skipped = getattr(c, "_prefetch_l1_skipped_rids", None)
        if isinstance(l1_skipped, set):
            l1_skipped.discard(rid)
        if staged is not None:
            self._sync_stats()
            if c._sync_ctx.is_sync_leader:
                c._log_cache_op(
                    staged.context, "complete", "cancelled", reason="cancelled"
                )
            return

        tid = c._ongoing_prefetches.get(rid)
        if tid is not None:
            task = self._running_tasks.get(tid)
            if task is not None:
                task.cancelled = True
                task.rid = None
        self._token_counts.pop(rid, None)
        self._sync_stats()
        c._orig_cancel_prefetch(rid)

    def reset(self) -> None:
        c = self._connector
        self._staged.clear()
        self._unconsumed.clear()
        self._token_counts.clear()
        self._consumed_since_poll = False
        l1_skipped = getattr(c, "_prefetch_l1_skipped_rids", None)
        if isinstance(l1_skipped, set):
            l1_skipped.clear()

        to_cancel: list[int] = []
        for tid, task in self._running_tasks.items():
            task.cancelled = True
            task.rid = None
            to_cancel.append(tid)
        self._sync_stats()

        if c._sync_ctx.is_sync_leader:
            ongoing = [
                tid
                for tid in c._ongoing_prefetches.values()
                if tid >= 0 and tid not in to_cancel
            ]
            self._cancel_tasks_quiet(to_cancel + ongoing)
            deadline = time.monotonic() + self._reset_drain_timeout_s
            km = c.kv_manager
            if km is not None:
                while True:
                    self._reap_background_tasks_on_leader()
                    rem_tids = list(self._running_tasks)
                    if not rem_tids or time.monotonic() >= deadline:
                        break
                    if hasattr(km, "wait"):
                        rem = max(0.01, deadline - time.monotonic())
                        try:
                            km.wait(rem_tids, timeout=rem, completely=True)
                        except Exception:  # noqa: BLE001
                            pass
                        self._reap_background_tasks_on_leader()
                        break
                    time.sleep(0.01)

            if self._running_tasks:
                logger.warning(
                    "[FlexKV] prefetch reset drain timed out with %d unconfirmed "
                    "backend task(s); retaining their window budget",
                    len(self._running_tasks),
                )
            self._sync_stats()
        else:
            self._running_tasks.clear()
            self._sync_stats()
        c._orig_reset()


def install_prefetch_window(connector, *, max_blocks=None) -> int:
    """Attach single-threaded sliding Host L2 block-budget gating."""
    num_cpu_blocks = int(
        getattr(getattr(connector, "cache_config", None), "num_cpu_blocks", 0) or 0
    )
    if max_blocks is None:
        max_blocks = parse_prefetch_max_blocks(
            os.environ.get("FLEXKV_L3_PREFETCH_MAX_BLOCKS"),
            num_cpu_blocks=num_cpu_blocks,
        )
    if int(max_blocks) < 0:
        raise ValueError("max_blocks must be nonnegative")

    connector._prefetch_max_blocks = int(max_blocks)
    if connector._prefetch_max_blocks <= 0:
        return 0

    max_staged = int(os.environ.get("FLEXKV_L3_PREFETCH_MAX_STAGED", "512"))
    if max_staged <= 0:
        raise ValueError("FLEXKV_L3_PREFETCH_MAX_STAGED must be positive")

    scatter_channels = _DefaultScatterChannel
    try:
        from flexkv.integration.sglang.comm import FlexKVScatterChannel

        scatter_channels = FlexKVScatterChannel
    except Exception:  # noqa: BLE001
        pass

    ctrl = _PrefetchWindowController(
        connector,
        max_blocks=int(max_blocks),
        max_staged=max_staged,
        scatter_channels=scatter_channels,
        unconsumed_ttl_s=float(
            os.environ.get("FLEXKV_L3_PREFETCH_UNCONSUMED_TTL_S", "60.0")
        ),
    )

    connector._prefetch_window = ctrl
    connector._prefetch_max_staged = ctrl.max_staged
    connector._staged_prefetches = ctrl._staged
    if not isinstance(getattr(connector, "_prefetch_l1_skipped_rids", None), set):
        connector._prefetch_l1_skipped_rids = set()
    connector._orig_cancel_prefetch = connector.cancel_prefetch
    connector._orig_reset = connector.reset

    connector.prefetch_async = types.MethodType(
        lambda self, *a, **kw: ctrl.prefetch_async(*a, **kw), connector
    )
    connector.prefetch_batch_async = types.MethodType(
        lambda self, items: ctrl.prefetch_batch_async(items), connector
    )
    connector.check_prefetch_progress = types.MethodType(
        lambda self, rid, **kw: ctrl.check_prefetch_progress(rid, **kw), connector
    )
    connector.poll_prefetch_batch = types.MethodType(
        lambda self, rids: ctrl.poll_prefetch_batch(rids), connector
    )
    connector.cancel_prefetch = types.MethodType(
        lambda self, rid: ctrl.cancel_prefetch(rid), connector
    )
    connector.reset = types.MethodType(lambda self: ctrl.reset(), connector)
    connector.probe_l2_and_warmup_l3 = types.MethodType(
        lambda self, *a, **kw: ctrl.probe_l2_and_warmup_l3(*a, **kw), connector
    )
    connector.reap_background_tasks = types.MethodType(
        lambda self: ctrl.reap_background_tasks(), connector
    )

    if connector._prefetch_max_blocks > 0:
        orig_lookup_kv = getattr(connector, "lookup_kv", None)
        orig_lookup_kv_batch = getattr(connector, "lookup_kv_batch", None)

        def wrapped_lookup_kv(*args, **kwargs):
            sglang_req_id = kwargs.get("sglang_req_id", _UNSET_SENTINEL)
            rid = kwargs.get("rid")
            if rid is None and len(args) >= 3:
                rid = args[2]
            try:
                return (
                    orig_lookup_kv(*args, **kwargs)
                    if orig_lookup_kv is not None
                    else (-1, 0)
                )
            finally:
                ctrl.release_by_req_id(sglang_req_id, rid=rid)

        def wrapped_lookup_kv_batch(queries, *args, **kwargs):
            try:
                return (
                    orig_lookup_kv_batch(queries, *args, **kwargs)
                    if orig_lookup_kv_batch is not None
                    else []
                )
            finally:
                for item in queries or ():
                    req_id = item[4] if len(item) >= 5 else _UNSET_SENTINEL
                    rid = item[0] if len(item) >= 1 else None
                    ctrl.release_by_req_id(req_id, rid=rid)

        connector.lookup_kv = wrapped_lookup_kv
        if orig_lookup_kv_batch is not None:
            connector.lookup_kv_batch = wrapped_lookup_kv_batch
        logger.info(
            "[FlexKV] L3 prefetch block window enabled: max_blocks=%d "
            "(num_cpu_blocks=%d, max_staged=%d)",
            connector._prefetch_max_blocks,
            num_cpu_blocks,
            connector._prefetch_max_staged,
        )

    return int(connector._prefetch_max_blocks)


install_prefetch_block_window = install_prefetch_window
