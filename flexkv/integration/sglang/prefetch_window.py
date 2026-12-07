"""Inflight- and block-budgeted L3 prefetch gating for ``FlexKVConnector``.

Always enforces ``FLEXKV_L3_PREFETCH_MAX_INFLIGHT`` (positive integer or
``"max_running_requests"``) with FIFO staging so burst arrivals beyond the
limit wait in the connector rather than dropping L3 prefetches.

Optionally enforces a sliding block budget via ``FLEXKV_L3_PREFETCH_MAX_BLOCKS``
(``"0"`` / unset disables block budgeting, ``"auto"`` uses ``num_cpu_blocks // 2``,
or a positive integer block count).
"""

from __future__ import annotations

from contextlib import ExitStack
from enum import Enum
from functools import wraps
import logging
import os
import threading
import time
import types
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class _DefaultScatterChannel(Enum):
    PREFETCH_START = "prefetch_start"
    PREFETCH_PROGRESS = "prefetch_progress"


_UNSET_SENTINEL = object()
_EARLY_SUBMITTING = object()
_TERMINAL_STATUSES = {"success", "failed", "cancelled", "not_found", "timeout"}


class _StagedPrefetch:
    __slots__ = (
        "rid",
        "token_ids",
        "req_key",
        "namespace",
        "count",
        "blocks",
        "context",
        "virtual_id",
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


def parse_prefetch_max_inflight(
    raw, max_running_requests=None, default: int = 0
) -> int:
    """Parse ``FLEXKV_L3_PREFETCH_MAX_INFLIGHT`` (0=off, int > 0, or ``max_running_requests``)."""
    if raw is None or not str(raw).strip():
        return int(default)
    val = str(raw).strip()
    if val.lower() == "max_running_requests":
        if max_running_requests is not None:
            mrr = int(max_running_requests)
            if mrr > 0:
                return mrr
        logger.warning(
            "[FlexKV] FLEXKV_L3_PREFETCH_MAX_INFLIGHT=max_running_requests requested, "
            "but server_args.max_running_requests=%r is unavailable; falling back to 64",
            max_running_requests,
        )
        return 64
    try:
        parsed = int(val)
    except ValueError as exc:
        raise ValueError(
            "FLEXKV_L3_PREFETCH_MAX_INFLIGHT must be a nonnegative integer or "
            "'max_running_requests'"
        ) from exc
    if parsed < 0:
        raise ValueError(
            "FLEXKV_L3_PREFETCH_MAX_INFLIGHT must be a nonnegative integer or "
            "'max_running_requests'"
        )
    return parsed


def _status_value(response) -> str:
    status = getattr(response, "status", None)
    value = getattr(status, "value", status)
    return str(value).lower() if value is not None else "missing"


def _is_terminal_status(status: str) -> bool:
    return status in _TERMINAL_STATUSES


def _extract_loaded_tokens(connector, rid: str, response) -> int:
    return_mask = getattr(response, "return_mask", None)
    if return_mask is None:
        return int(connector._prefetch_planned_tokens.get(rid, 0))
    if isinstance(return_mask, list):
        return sum(int(np.count_nonzero(mask)) for mask in return_mask)
    return int(np.count_nonzero(return_mask))


def _set_window_rid_blocks(self, rid, blocks, req_key=None) -> None:
    if self._prefetch_max_blocks <= 0:
        return
    b = int(blocks)
    prev = self._window_held_blocks.get(rid, 0)
    self._window_held_blocks[rid] = b
    self._window_active_blocks_sum = max(
        0, self._window_active_blocks_sum + b - prev
    )
    if req_key is not None:
        self._window_rid_to_req_key[rid] = req_key


def _release_window_rid(self, rid) -> int:
    if self._prefetch_max_blocks <= 0:
        return 0
    freed = self._window_held_blocks.pop(rid, 0)
    if freed:
        self._window_active_blocks_sum = max(
            0, self._window_active_blocks_sum - freed
        )
    self._window_unconsumed_rids.pop(rid, None)
    self._window_rid_to_req_key.pop(rid, None)
    return freed


def _release_window_by_req_id(self, sglang_req_id, rid=None) -> int:
    if self._prefetch_max_blocks <= 0:
        return 0
    freed = 0
    if rid is not None and rid not in self._staged_prefetches:
        freed += _release_window_rid(self, rid)
    if sglang_req_id is not None and sglang_req_id is not self._window_unset_sentinel:
        target = str(sglang_req_id)
        for held_rid, req_key in list(self._window_rid_to_req_key.items()):
            if req_key == target and held_rid not in self._staged_prefetches:
                freed += _release_window_rid(self, held_rid)
    if freed > 0:
        self._window_consumed_since_poll = True
    return freed


def _reconcile_window_blocks(self, now=None) -> int:
    """Calibrate held block budget in O(window_size) memory operations."""
    if self._prefetch_max_blocks <= 0:
        return 0
    if now is None:
        now = time.monotonic()
    page = max(1, int(getattr(self, "page_size", 64) or 64))
    ongoing = self._ongoing_prefetches
    unconsumed = self._window_unconsumed_rids
    held = self._window_held_blocks
    counts = self._prefetch_token_counts

    for rid in list(held):
        if rid not in ongoing and rid not in unconsumed:
            _release_window_rid(self, rid)
    for rid in ongoing:
        if rid not in held:
            tok = int(counts.get(rid, page))
            held[rid] = max(1, (tok + page - 1) // page)

    recomputed = sum(held.values())
    if self._window_active_blocks_sum != recomputed:
        logger.warning(
            "[FlexKV] prefetch block window sum drifted (%d -> %d); reconciled",
            self._window_active_blocks_sum,
            recomputed,
        )
        self._window_active_blocks_sum = recomputed
    self._window_last_reconcile_mono = now
    return recomputed


def _cancel_tasks_quiet(self, task_ids) -> None:
    valid = [int(t) for t in task_ids if int(t) >= 0]
    if valid and self.kv_manager is not None:
        try:
            self.kv_manager.cancel(valid)
        except Exception as exc:  # noqa: BLE001
            logger.debug("[FlexKV] early prefetch cancel failed: %s", exc)


def _early_sweep_locked(self, now_mono: float, ttl_s: Optional[float] = None) -> list[int]:
    expired = [
        k for k, e in self._early_prefetches.items()
        if e["state"] == "ready"
        and now_mono - e["created_mono"] >= (
            float(e.get("ttl_s", 30.0))
            if ttl_s is None
            else min(float(ttl_s), float(e.get("ttl_s", float(ttl_s))))
        )
    ]
    to_cancel = []
    for k in expired:
        e = self._early_prefetches.pop(k)
        self._early_reserved_blocks = max(0, self._early_reserved_blocks - e["blocks"])
        if e["task_id"] >= 0:
            to_cancel.append(e["task_id"])
    return to_cancel


def _sweep_expired_early(self, now_mono: Optional[float] = None) -> None:
    if not getattr(self, "_early_prefetches", None):
        return
    ts = time.monotonic() if now_mono is None else now_mono
    with self._early_prefetch_lock:
        to_cancel = _early_sweep_locked(self, ts)
    if to_cancel:
        _cancel_tasks_quiet(self, to_cancel)


def _early_submit(self, req_key: str, token_ids, *, namespace=None, max_pending: int = 64, ttl_s: float = 30.0) -> int:
    if (
        not self._prefetch_enabled or getattr(self, "_chunked_prefetch", False)
        or not self._sync_ctx.is_sync_leader or self.kv_manager is None or not req_key
    ):
        return -1
    ids = np.asarray(token_ids, dtype=np.int64)
    if ids.ndim != 1 or len(ids) == 0:
        return -1
    page = max(1, int(getattr(self, "page_size", 64) or 64))
    blocks = max(1, (len(ids) + page - 1) // page)
    resolved_ns = self._cache_namespace(namespace)
    now_mono = time.monotonic()
    entry = None
    with self._early_prefetch_lock:
        to_cancel = _early_sweep_locked(self, now_mono, ttl_s)
        fg_count, fg_blocks = _foreground_credits(self)
        active = self._window_active_blocks_sum + self._early_reserved_blocks + fg_blocks
        can_reserve = (
            req_key not in self._early_prefetches
            and req_key not in self._foreground_reservations
            and len(self._early_prefetches) < max(1, int(max_pending))
            and not self._staged_prefetches
            and (self._prefetch_max_inflight <= 0
                 or len(self._ongoing_prefetches) + len(self._early_prefetches)
                 + fg_count < self._prefetch_max_inflight)
            and (self._prefetch_max_blocks <= 0 or active == 0 or active + blocks <= self._prefetch_max_blocks)
        )
        if can_reserve:
            entry = {"state": "submitting", "event": threading.Event(), "cancelled": False, "task_id": -1, "planned_tokens": 0, "blocks": blocks, "namespace": resolved_ns, "ids": ids, "created_mono": now_mono, "ttl_s": float(ttl_s)}
            self._early_prefetches[req_key] = entry
            self._early_reserved_blocks += blocks
    if to_cancel:
        _cancel_tasks_quiet(self, to_cancel)
    if entry is None:
        return -1

    tid, planned = -1, 0
    try:
        res = self.kv_manager.prefetch_async(token_ids=ids, namespace=resolved_ns, swa_aware=self._swa_kv_pool is not None)
        tid = int(res[0]) if isinstance(res, tuple) else int(res)
        planned = int(res[1]) if isinstance(res, tuple) and len(res) > 1 else 0
    except Exception as exc:  # noqa: BLE001
        logger.debug("[FlexKV] early prefetch_async failed: %s", exc)

    cancel_submitted = False
    with self._early_prefetch_lock:
        if entry["cancelled"] or tid < 0:
            if self._early_prefetches.get(req_key) is entry:
                self._early_prefetches.pop(req_key, None)
                self._early_reserved_blocks = max(0, self._early_reserved_blocks - blocks)
            cancel_submitted = entry["cancelled"] and tid >= 0
        else:
            entry.update(state="ready", task_id=tid, planned_tokens=planned, created_mono=time.monotonic())
        entry["event"].set()
    if cancel_submitted:
        _cancel_tasks_quiet(self, [tid])
        return -1
    return tid


def _early_adopt(self, req_key: str, ids: np.ndarray, namespace, ttl_s: float = 30.0, *, wait_s: float = 0.5):
    if not req_key or not self._sync_ctx.is_sync_leader or self.kv_manager is None:
        return None
    resolved_ns = self._cache_namespace(namespace)
    wait_ev = None
    entry = None
    still_submitting = False
    with self._early_prefetch_lock:
        to_cancel = _early_sweep_locked(self, time.monotonic(), ttl_s)
        cand = self._early_prefetches.get(req_key)
        if cand is not None and cand["state"] == "submitting":
            wait_ev = cand["event"]
            if wait_s <= 0:
                still_submitting = True
        elif cand is not None and cand["state"] == "ready":
            entry = self._early_prefetches.pop(req_key)
            self._early_reserved_blocks = max(0, self._early_reserved_blocks - entry["blocks"])
    if wait_ev is not None and wait_s > 0:
        wait_ev.wait(timeout=wait_s)
        with self._early_prefetch_lock:
            to_cancel.extend(_early_sweep_locked(self, time.monotonic(), ttl_s))
            cand = self._early_prefetches.get(req_key)
            if cand is not None and cand["state"] == "ready":
                entry = self._early_prefetches.pop(req_key)
                self._early_reserved_blocks = max(0, self._early_reserved_blocks - entry["blocks"])
            elif cand is not None and cand["state"] == "submitting":
                # Leave the in-flight background submission as the sole owner so a
                # late completion cannot duplicate the request or overwrite indexes.
                still_submitting = True
    if to_cancel:
        _cancel_tasks_quiet(self, to_cancel)
    if still_submitting:
        return _EARLY_SUBMITTING
    if entry is None:
        return None
    if entry["task_id"] >= 0 and entry["namespace"] == resolved_ns and np.array_equal(entry["ids"], ids):
        return int(entry["task_id"]), int(entry["planned_tokens"]), ""
    _cancel_tasks_quiet(self, [entry["task_id"]])
    return None


def _early_cancel(self, req_key: Optional[str] = None, *, abort_all: bool = False) -> int:
    to_cancel, cancelled = [], 0
    with self._early_prefetch_lock:
        keys = list(self._early_prefetches) if abort_all else ([req_key] if req_key in self._early_prefetches else [])
        for k in keys:
            e = self._early_prefetches.pop(k)
            self._early_reserved_blocks = max(0, self._early_reserved_blocks - e["blocks"])
            if e["state"] == "submitting":
                e["cancelled"] = True
            elif e["task_id"] >= 0:
                to_cancel.append(e["task_id"])
            cancelled += 1
    if to_cancel:
        _cancel_tasks_quiet(self, to_cancel)
    return cancelled


def _foreground_credits(self) -> tuple[int, int]:
    """Additional foreground credits, with already-reserved early work counted once."""
    early = self._early_prefetches
    count = blocks = 0
    for req_key, size in self._foreground_reservations.items():
        entry = early.get(req_key)
        if entry is None:
            count += 1
            blocks += size
        else:
            blocks += max(0, size - entry["blocks"])
    return count, blocks


def _with_foreground_reservations(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with ExitStack() as reservations:
            def reserve(req_key, blocks, *, allow_new=True, active_blocks=None, inflight=None):
                admitted = False
                with self._early_prefetch_lock:
                    to_cancel = _early_sweep_locked(self, time.monotonic())
                    if req_key not in self._foreground_reservations:
                        early = self._early_prefetches.get(req_key)
                        if early is not None or allow_new:
                            fg_count, fg_blocks = _foreground_credits(self)
                            cur_inflight = (
                                len(self._ongoing_prefetches) if inflight is None else inflight
                            )
                            inflight_ok = (
                                early is not None
                                or self._prefetch_max_inflight <= 0
                                or cur_inflight + len(self._early_prefetches) + fg_count
                                < self._prefetch_max_inflight
                            )
                            if inflight_ok:
                                cur_active = (
                                    self._window_active_blocks_sum
                                    if active_blocks is None
                                    else active_blocks
                                )
                                active = cur_active + self._early_reserved_blocks + fg_blocks
                                added = blocks if early is None else max(0, blocks - early["blocks"])
                                other_active = active - (early["blocks"] if early is not None else 0)
                                blocks_ok = (
                                    not added
                                    or other_active <= 0
                                    or self._prefetch_max_blocks <= 0
                                    or active + added <= self._prefetch_max_blocks
                                )
                                if blocks_ok:
                                    self._foreground_reservations[req_key] = blocks
                                    admitted = True
                if to_cancel:
                    _cancel_tasks_quiet(self, to_cancel)
                if not admitted:
                    return None

                reserved = True

                def release():
                    nonlocal reserved
                    with self._early_prefetch_lock:
                        if reserved:
                            del self._foreground_reservations[req_key]
                            reserved = False

                reservations.callback(release)
                return release

            return method(self, *args, **kwargs, _reserve=reserve)

    return wrapped


def _launch_on_leader(self, token_ids, count: int, namespace, req_key: Optional[str] = None, *, wait_early_s: float = 0.5):
    try:
        ids = np.asarray(
            token_ids() if callable(token_ids) else token_ids,
            dtype=np.int64,
        )
        if ids.ndim != 1 or len(ids) != count:
            if len(ids) == 0:
                if req_key:
                    _early_cancel(self, req_key=req_key)
                return -1, 0, ""
            raise ValueError("prefetch token count differs from logical KV units")
        if req_key:
            adopted = _early_adopt(self, req_key, ids, namespace, wait_s=wait_early_s)
            if adopted is _EARLY_SUBMITTING:
                return _EARLY_SUBMITTING
            if adopted is not None:
                return adopted
        prefetch_result = self.kv_manager.prefetch_async(
            token_ids=ids,
            namespace=self._cache_namespace(namespace),
            swa_aware=self._swa_kv_pool is not None,
        )
        if isinstance(prefetch_result, tuple):
            task_id = int(prefetch_result[0])
            planned_tokens = (
                int(prefetch_result[1]) if len(prefetch_result) > 1 else 0
            )
        else:
            task_id = int(prefetch_result)
            planned_tokens = 0
        return task_id, planned_tokens, ""
    except Exception as exc:  # noqa: BLE001
        return -1, 0, (str(exc) or type(exc).__name__)


def _unpack_batch_item(item):
    # Support both native 4-tuples (rid, token_ids, req_id, namespace)
    # and legacy 5-tuples (rid, token_ids, token_count, req_id, namespace).
    if len(item) == 5:
        rid, token_ids, token_count, sglang_req_id, namespace = item
    elif len(item) == 4:
        rid, token_ids, sglang_req_id, namespace = item
        token_count = None
    else:
        raise ValueError(f"Expected 4- or 5-tuple prefetch item, got len={len(item)}")
    count = int(token_count if token_count is not None else len(token_ids))
    return rid, token_ids, count, sglang_req_id, namespace


@_with_foreground_reservations
def _windowed_prefetch_async(
    self,
    rid: str,
    token_ids,
    sglang_req_id=_UNSET_SENTINEL,
    namespace=None,
    *,
    candidate_start_token: int = 0,
    token_count=None,
    _exchange=None,
    _reserve,
) -> int:
    del candidate_start_token
    if not self._prefetch_enabled or not rid:
        return -1
    if rid in self._ongoing_prefetches:
        return self._ongoing_prefetches[rid]
    if rid in self._staged_prefetches:
        return self._staged_prefetches[rid].virtual_id
    count = int(token_count if token_count is not None else len(token_ids))
    if count <= 0:
        return -1
    page = max(1, int(getattr(self, "page_size", 64) or 64))
    blocks = max(1, (count + page - 1) // page)
    if sglang_req_id is _UNSET_SENTINEL or sglang_req_id is None:
        resolved_req_id = rid
    else:
        resolved_req_id = sglang_req_id
    req_key = str(resolved_req_id)
    context = self._new_op_context("prefetch", rid, resolved_req_id)

    payload = {
        "task_id": -1,
        "planned_tokens": 0,
        "staged": False,
        "reconcile": False,
        "error": "",
    }
    if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
        if self._prefetch_max_blocks > 0:
            now = time.monotonic()
            if now - self._window_last_reconcile_mono >= self._window_reconcile_interval_s:
                _reconcile_window_blocks(self, now=now)
                payload["reconcile"] = True
        release = _reserve(req_key, blocks, allow_new=not self._staged_prefetches)
        launch_res = (
            _launch_on_leader(
                self, token_ids, count, namespace, req_key=req_key
            )
            if release is not None
            else None
        )
        if launch_res is _EARLY_SUBMITTING:
            release()
            launch_res = None
        if launch_res is not None:
            task_id, planned_tokens, err = launch_res
            if task_id < 0:
                release()
            payload["task_id"] = task_id
            payload["planned_tokens"] = planned_tokens
            payload["error"] = err
        elif (
            len(self._ongoing_prefetches) + len(self._staged_prefetches)
            < self._prefetch_max_staged
        ):
            self._window_next_virtual_id += 1
            payload["task_id"] = self._window_next_virtual_id
            payload["staged"] = True

    if _exchange is not None:
        payload = _exchange(payload)
    elif self._sync_ctx.needs_sync:
        payload = self._sync_ctx.scatter(
            payload, channel=self._window_scatter_channels.PREFETCH_START
        )
    if payload.get("reconcile") and not self._sync_ctx.is_sync_leader:
        _reconcile_window_blocks(self)

    task_id = int(payload["task_id"])
    planned_tokens = int(payload.get("planned_tokens", 0))
    err = payload.get("error", "")

    if payload.get("staged") and task_id >= 0:
        self._staged_prefetches[rid] = _StagedPrefetch(
            rid, token_ids, req_key, namespace, count, blocks, context, task_id
        )
        if self._prefetch_max_blocks > 0:
            self._window_rid_to_req_key[rid] = req_key
        return task_id

    if task_id >= 0:
        context.task_id = task_id
        self._ongoing_prefetches[rid] = task_id
        self._prefetch_contexts[rid] = context
        self._prefetch_planned_tokens[rid] = planned_tokens
        self._prefetch_token_counts[rid] = count
        _set_window_rid_blocks(self, rid, blocks, req_key)
        self._log_cache_op(context, "launch", "running", tokens=count)
    elif self._sync_ctx.is_sync_leader:
        self._log_cache_op(
            context,
            "complete",
            "failed",
            reason="task_not_created" if not err else None,
            error=err or None,
        )
    return task_id


@_with_foreground_reservations
def _windowed_prefetch_batch_async(self, items, *, _reserve):
    if not self._prefetch_enabled or not items:
        return [-1] * len(items)
    if len(items) == 1:
        rid, token_ids, count, sglang_req_id, namespace = _unpack_batch_item(items[0])
        return [
            self.prefetch_async(
                rid,
                token_ids,
                sglang_req_id,
                namespace=namespace,
                token_count=count,
            )
        ]

    page = max(1, int(getattr(self, "page_size", 64) or 64))
    results = [-1] * len(items)
    pending = []
    seen_rids = set()

    for idx, item in enumerate(items):
        rid, token_ids, count, sglang_req_id, namespace = _unpack_batch_item(item)
        if not rid or count <= 0:
            continue
        if rid in self._ongoing_prefetches:
            results[idx] = self._ongoing_prefetches[rid]
            continue
        if rid in self._staged_prefetches:
            results[idx] = self._staged_prefetches[rid].virtual_id
            continue
        if rid in seen_rids:
            continue
        seen_rids.add(rid)
        blocks = max(1, (count + page - 1) // page)
        resolved_req_id = rid if sglang_req_id is None else sglang_req_id
        req_key = str(resolved_req_id)
        context = self._new_op_context("prefetch", rid, resolved_req_id)
        pending.append(
            (idx, rid, token_ids, req_key, namespace, count, blocks, context)
        )

    if not pending:
        return results

    payload = {
        "entries": [],
        "reconcile": False,
    }
    if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
        if self._prefetch_max_blocks > 0:
            now = time.monotonic()
            if now - self._window_last_reconcile_mono >= self._window_reconcile_interval_s:
                _reconcile_window_blocks(self, now=now)
                payload["reconcile"] = True
        sim_staged = len(self._staged_prefetches)
        launched = 0
        for idx, rid, token_ids, req_key, namespace, count, blocks, _ctx in pending:
            release = _reserve(req_key, blocks, allow_new=sim_staged == 0)
            launch_res = (
                _launch_on_leader(
                    self, token_ids, count, namespace, req_key=req_key
                )
                if release is not None
                else None
            )
            if launch_res is _EARLY_SUBMITTING:
                release()
                launch_res = None
            if launch_res is not None:
                task_id, planned_tokens, err = launch_res
                payload["entries"].append((rid, task_id, planned_tokens, False, err))
                if task_id >= 0:
                    launched += 1
                else:
                    release()
            elif len(self._ongoing_prefetches) + launched + sim_staged < self._prefetch_max_staged:
                self._window_next_virtual_id += 1
                payload["entries"].append(
                    (rid, self._window_next_virtual_id, 0, True, "")
                )
                sim_staged += 1
            else:
                payload["entries"].append((rid, -1, 0, False, ""))

    if self._sync_ctx.needs_sync:
        payload = self._sync_ctx.scatter(
            payload, channel=self._window_scatter_channels.PREFETCH_START
        )
    if payload.get("reconcile") and not self._sync_ctx.is_sync_leader:
        _reconcile_window_blocks(self)

    pending_by_rid = {entry[1]: entry for entry in pending}
    for rid, task_id, planned_tokens, staged, err in payload["entries"]:
        idx, _r, token_ids, req_key, namespace, count, blocks, context = pending_by_rid[
            rid
        ]
        tid = int(task_id)
        results[idx] = tid
        if staged and tid >= 0:
            self._staged_prefetches[rid] = _StagedPrefetch(
                rid, token_ids, req_key, namespace, count, blocks, context, tid
            )
            if self._prefetch_max_blocks > 0:
                self._window_rid_to_req_key[rid] = req_key
        elif tid >= 0:
            context.task_id = tid
            self._ongoing_prefetches[rid] = tid
            self._prefetch_contexts[rid] = context
            self._prefetch_planned_tokens[rid] = int(planned_tokens)
            self._prefetch_token_counts[rid] = count
            _set_window_rid_blocks(self, rid, blocks, req_key)
            self._log_cache_op(context, "launch", "running", tokens=count)
        elif self._sync_ctx.is_sync_leader:
            self._log_cache_op(
                context,
                "complete",
                "failed",
                reason="task_not_created" if not err else None,
                error=err or None,
            )
    return results


def _collect_evictions_on_leader(
    self, now: float, sim_unconsumed: list, sim_held: dict, finished_rids: set
) -> list[str]:
    if self._prefetch_max_blocks <= 0:
        return []
    evicted = []
    for u_rid in list(sim_unconsumed):
        if u_rid not in finished_rids:
            start_ts = self._window_unconsumed_rids.get(u_rid, now)
            if now - start_ts >= self._window_unconsumed_ttl_s:
                sim_unconsumed.remove(u_rid)
                sim_held.pop(u_rid, None)
                evicted.append(u_rid)

    prior_unconsumed = [u for u in sim_unconsumed if u not in finished_rids]
    if (
        not self._ongoing_prefetches
        and not finished_rids
        and self._staged_prefetches
        and prior_unconsumed
        and not self._window_consumed_since_poll
    ):
        head_blocks = next(iter(self._staged_prefetches.values())).blocks
        while (
            prior_unconsumed
            and sum(sim_held.values()) + head_blocks > self._prefetch_max_blocks
        ):
            oldest = prior_unconsumed.pop(0)
            if oldest in sim_unconsumed:
                sim_unconsumed.remove(oldest)
            sim_held.pop(oldest, None)
            evicted.append(oldest)
    return evicted


def _settle_ongoing_on_leader(self, rid: str, task_id: int, responses: dict):
    status = "running"
    done = False
    loaded_tokens = 0
    response = responses.get(task_id)
    if response is not None:
        status = _status_value(response)
        done = _is_terminal_status(status)
        if done and status == "success":
            loaded_tokens = _extract_loaded_tokens(self, rid, response)
    if not done and self._prefetch_wait_s is not None:
        context = self._prefetch_contexts[rid]
        elapsed_s = (time.perf_counter_ns() - context.start_ns) / 1e9
        if elapsed_s >= self._prefetch_wait_s:
            try:
                self.kv_manager.cancel([task_id])
            except Exception:
                logger.exception("FlexKV timed-out prefetch cancellation failed")
            done = True
            status = "timeout"
            loaded_tokens = 0
    return done, status, int(loaded_tokens)


def _apply_ongoing_completion(self, rid: str, status: str, loaded_tokens: int, now_mono: float) -> None:
    page = max(1, int(getattr(self, "page_size", 64) or 64))
    task_id = self._ongoing_prefetches.pop(rid)
    self._prefetch_planned_tokens.pop(rid, None)
    self._prefetch_token_counts.pop(rid, None)
    self._prefetch_loaded_tokens[rid] = int(loaded_tokens)
    if self._prefetch_max_blocks > 0:
        if status == "success" and int(loaded_tokens) > 0:
            _set_window_rid_blocks(
                self, rid, max(1, (int(loaded_tokens) + page - 1) // page)
            )
            self._window_unconsumed_rids[rid] = now_mono
        else:
            _release_window_rid(self, rid)
    context = self._pop_context("_prefetch_contexts", rid, "prefetch", task_id)
    self._log_cache_op(context, "complete", status)


def _apply_promoted_entry(self, s_rid: str, task_id: int, planned_tokens: int, err: str) -> None:
    staged = self._staged_prefetches.pop(s_rid, None)
    if staged is None:
        return
    tid = int(task_id)
    if tid >= 0:
        staged.context.task_id = tid
        staged.context.start_ns = time.perf_counter_ns()
        self._ongoing_prefetches[s_rid] = tid
        self._prefetch_contexts[s_rid] = staged.context
        self._prefetch_planned_tokens[s_rid] = int(planned_tokens)
        self._prefetch_token_counts[s_rid] = staged.count
        _set_window_rid_blocks(self, s_rid, staged.blocks, staged.req_key)
        self._log_cache_op(staged.context, "launch", "running", tokens=staged.count)
    else:
        _release_window_rid(self, s_rid)
        self._prefetch_loaded_tokens[s_rid] = 0
        if self._sync_ctx.is_sync_leader:
            self._log_cache_op(
                staged.context,
                "complete",
                "failed",
                reason="task_not_created" if not err else None,
                error=err or None,
            )


@_with_foreground_reservations
def _windowed_check_prefetch_progress(
    self, rid: str, *, _exchange=None, _results=None, _reserve
) -> bool:
    if not self._prefetch_enabled:
        return True

    if rid in self._ongoing_prefetches:
        task_id = self._ongoing_prefetches[rid]
        done = False
        status = "running"
        loaded_tokens = 0
        if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            try:
                completed = (
                    self.kv_manager.try_wait(task_ids=[task_id]) or {}
                    if _results is None
                    else _results
                )
            except Exception as exc:  # noqa: BLE001
                context = self._prefetch_contexts.get(rid) or self._new_op_context(
                    "prefetch", rid, task_id=task_id
                )
                self._log_cache_op(context, "poll", "failed", error=str(exc))
                completed = {}
            done, status, loaded_tokens = _settle_ongoing_on_leader(
                self, rid, task_id, completed
            )

        if _exchange is not None:
            payload = _exchange(
                {"done": done, "status": status, "loaded_tokens": loaded_tokens}
            )
            done = payload["done"]
            status = payload["status"]
            loaded_tokens = int(payload["loaded_tokens"])
        elif self._sync_ctx.needs_sync:
            payload = self._sync_ctx.scatter(
                {"done": done, "status": status, "loaded_tokens": loaded_tokens},
                channel=self._window_scatter_channels.PREFETCH_PROGRESS,
            )
            done = payload["done"]
            status = payload["status"]
            loaded_tokens = int(payload["loaded_tokens"])

        if done:
            _apply_ongoing_completion(self, rid, status, loaded_tokens, time.monotonic())
        return done

    if rid in self._staged_prefetches:
        head_rid = next(iter(self._staged_prefetches))
        if rid != head_rid:
            return False
        if (
            self._prefetch_max_blocks <= 0
            and self._prefetch_max_inflight > 0
            and len(self._ongoing_prefetches) >= self._prefetch_max_inflight
        ):
            return False

        payload = {
            "evicted_unconsumed": [],
            "reconcile": False,
            "promoted": None,
        }
        if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
            now = time.monotonic()
            _sweep_expired_early(self, now)
            if (
                self._prefetch_max_blocks > 0
                and now - self._window_last_reconcile_mono
                >= self._window_reconcile_interval_s
            ):
                _reconcile_window_blocks(self, now=now)
                payload["reconcile"] = True
            sim_held = dict(self._window_held_blocks)
            sim_unconsumed = list(self._window_unconsumed_rids)
            evicted = _collect_evictions_on_leader(self, now, sim_unconsumed, sim_held, set())
            payload["evicted_unconsumed"] = evicted

            fifo_blocked = False
            active_blocks = sum(sim_held.values())
            for s_rid, staged in self._staged_prefetches.items():
                release = _reserve(
                    staged.req_key,
                    staged.blocks,
                    allow_new=not fifo_blocked,
                    active_blocks=active_blocks,
                )
                if release is None:
                    fifo_blocked = True
                    continue
                launch_res = _launch_on_leader(
                    self,
                    staged.token_ids,
                    staged.count,
                    staged.namespace,
                    req_key=staged.req_key,
                    wait_early_s=0.0,
                )
                if launch_res is _EARLY_SUBMITTING:
                    release()
                    fifo_blocked = True
                    continue
                tid, planned, err = launch_res
                if tid < 0:
                    release()
                payload["promoted"] = (s_rid, tid, planned, err)
                break

        if self._prefetch_max_blocks > 0:
            self._window_consumed_since_poll = False
        if _exchange is not None:
            payload = _exchange(payload)
        elif self._sync_ctx.needs_sync:
            payload = self._sync_ctx.scatter(
                payload, channel=self._window_scatter_channels.PREFETCH_PROGRESS
            )
        if payload.get("reconcile") and not self._sync_ctx.is_sync_leader:
            _reconcile_window_blocks(self)
        for u_rid in payload.get("evicted_unconsumed", ()):
            _release_window_rid(self, u_rid)
        promo = payload.get("promoted")
        if promo is not None:
            _apply_promoted_entry(self, *promo)
        return False

    return True


@_with_foreground_reservations
def _windowed_poll_prefetch_batch(self, rids, *, _reserve):
    if not rids:
        return []
    if not self._prefetch_enabled:
        return [True] * len(rids)
    if len(rids) == 1 and not self._staged_prefetches:
        return [self.check_prefetch_progress(rids[0])]

    page = max(1, int(getattr(self, "page_size", 64) or 64))
    ongoing_ids = [
        (rid, self._ongoing_prefetches[rid])
        for rid in rids
        if rid in self._ongoing_prefetches
    ]

    payload = {
        "completed": [],
        "evicted_unconsumed": [],
        "promoted": [],
        "reconcile": False,
    }
    if self._sync_ctx.is_sync_leader and self.kv_manager is not None:
        now = time.monotonic()
        _sweep_expired_early(self, now)
        if (
            self._prefetch_max_blocks > 0
            and now - self._window_last_reconcile_mono
            >= self._window_reconcile_interval_s
        ):
            _reconcile_window_blocks(self, now=now)
            payload["reconcile"] = True

        responses = {}
        if ongoing_ids:
            try:
                responses = (
                    self.kv_manager.try_wait(task_ids=[tid for _, tid in ongoing_ids])
                    or {}
                )
            except Exception:
                logger.exception("FlexKV prefetch batch poll failed")

        sim_held = dict(self._window_held_blocks) if self._prefetch_max_blocks > 0 else {}
        sim_unconsumed = (
            list(self._window_unconsumed_rids) if self._prefetch_max_blocks > 0 else []
        )
        finished_rids = set()
        for rid, tid in ongoing_ids:
            done, status, loaded_tokens = _settle_ongoing_on_leader(
                self, rid, tid, responses
            )
            if done:
                finished_rids.add(rid)
                payload["completed"].append((rid, status, loaded_tokens))
                if self._prefetch_max_blocks > 0:
                    if status == "success" and loaded_tokens > 0:
                        sim_held[rid] = max(1, (loaded_tokens + page - 1) // page)
                        if rid not in sim_unconsumed:
                            sim_unconsumed.append(rid)
                    else:
                        sim_held.pop(rid, None)
                        if rid in sim_unconsumed:
                            sim_unconsumed.remove(rid)

        if self._prefetch_max_blocks > 0:
            payload["evicted_unconsumed"] = _collect_evictions_on_leader(
                self, now, sim_unconsumed, sim_held, finished_rids
            )

        remaining_ongoing = len(self._ongoing_prefetches) - len(finished_rids)
        fifo_blocked = False
        active_blocks = sum(sim_held.values())
        for s_rid, staged in self._staged_prefetches.items():
            release = _reserve(
                staged.req_key,
                staged.blocks,
                allow_new=not fifo_blocked,
                active_blocks=active_blocks,
                inflight=remaining_ongoing,
            )
            if release is None:
                fifo_blocked = True
                continue
            launch_res = _launch_on_leader(
                self,
                staged.token_ids,
                staged.count,
                staged.namespace,
                req_key=staged.req_key,
                wait_early_s=0.0,
            )
            if launch_res is _EARLY_SUBMITTING:
                release()
                fifo_blocked = True
                continue
            tid, planned, err = launch_res
            payload["promoted"].append((s_rid, tid, planned, err))
            if tid < 0:
                release()
                fifo_blocked = True

    if self._prefetch_max_blocks > 0:
        self._window_consumed_since_poll = False
    if self._sync_ctx.needs_sync:
        payload = self._sync_ctx.scatter(
            payload, channel=self._window_scatter_channels.PREFETCH_PROGRESS
        )
    if payload.get("reconcile") and not self._sync_ctx.is_sync_leader:
        _reconcile_window_blocks(self)

    now_mono = time.monotonic()
    for rid, status, loaded_tokens in payload["completed"]:
        _apply_ongoing_completion(self, rid, status, loaded_tokens, now_mono)
    for u_rid in payload.get("evicted_unconsumed", ()):
        _release_window_rid(self, u_rid)
    for s_rid, tid, planned, err in payload.get("promoted", ()):
        _apply_promoted_entry(self, s_rid, tid, planned, err)

    return [
        rid not in self._ongoing_prefetches and rid not in self._staged_prefetches
        for rid in rids
    ]


def _windowed_cancel_prefetch(self, rid: str) -> None:
    req_key = self._window_rid_to_req_key.get(rid)
    _release_window_rid(self, rid)
    staged = self._staged_prefetches.pop(rid, None)
    _early_cancel(self, req_key=req_key or (staged.req_key if staged else rid))
    if staged is not None:
        self._prefetch_loaded_tokens.pop(rid, None)
        self._log_cache_op(
            staged.context, "complete", "cancelled", reason="caller_cancelled"
        )
        return
    self._prefetch_token_counts.pop(rid, None)
    self._orig_cancel_prefetch(rid)


def _windowed_reset(self) -> None:
    _early_cancel(self, abort_all=True)
    for staged in list(self._staged_prefetches.values()):
        self._log_cache_op(
            staged.context, "complete", "cancelled", reason="connector_reset"
        )
    self._staged_prefetches.clear()
    if getattr(self, "_sync_ctx", None) is not None and self._sync_ctx.is_sync_leader:
        km = getattr(self, "kv_manager", None)
        ongoing = [tid for tid in self._ongoing_prefetches.values() if tid >= 0]
        if km is not None and ongoing:
            try:
                km.cancel(ongoing)
            except Exception as exc:  # noqa: BLE001
                logger.debug("[FlexKV] reset cancel prefetches: %s", exc)
    self._prefetch_token_counts.clear()
    self._window_held_blocks.clear()
    self._window_active_blocks_sum = 0
    self._window_unconsumed_rids.clear()
    self._window_rid_to_req_key.clear()
    self._window_consumed_since_poll = False
    self._orig_reset()


def install_prefetch_window(
    connector, *, max_blocks=None, max_inflight=None
) -> tuple[int, int]:
    """Attach inflight and optional block-budget gating onto ``connector``."""
    num_cpu_blocks = int(
        getattr(getattr(connector, "cache_config", None), "num_cpu_blocks", 0) or 0
    )
    if max_blocks is None:
        max_blocks = parse_prefetch_max_blocks(
            os.environ.get("FLEXKV_L3_PREFETCH_MAX_BLOCKS"),
            num_cpu_blocks=num_cpu_blocks,
        )
    if max_inflight is None:
        max_inflight = parse_prefetch_max_inflight(
            os.environ.get("FLEXKV_L3_PREFETCH_MAX_INFLIGHT")
        )
    if int(max_blocks) < 0 or int(max_inflight) < 0:
        raise ValueError("max_blocks and max_inflight must be nonnegative")

    connector._prefetch_max_blocks = int(max_blocks)
    connector._prefetch_max_inflight = int(max_inflight)
    if connector._prefetch_max_blocks <= 0 and connector._prefetch_max_inflight <= 0:
        return 0, 0

    max_staged = int(os.environ.get("FLEXKV_L3_PREFETCH_MAX_STAGED", "512"))
    if max_staged <= 0:
        raise ValueError("FLEXKV_L3_PREFETCH_MAX_STAGED must be positive")

    scatter_channels = _DefaultScatterChannel
    try:
        from flexkv.integration.sglang.comm import FlexKVScatterChannel

        scatter_channels = FlexKVScatterChannel
    except Exception:  # noqa: BLE001
        pass

    connector._prefetch_max_staged = max(max_staged, int(max_inflight))
    connector._window_unset_sentinel = _UNSET_SENTINEL
    connector._window_scatter_channels = scatter_channels
    connector._staged_prefetches = {}
    connector._prefetch_token_counts = {}
    connector._window_held_blocks = {}
    connector._window_active_blocks_sum = 0
    connector._window_unconsumed_rids = {}
    connector._window_rid_to_req_key = {}
    connector._window_next_virtual_id = 1_000_000_000
    connector._window_consumed_since_poll = False
    connector._window_unconsumed_ttl_s = float(
        os.environ.get("FLEXKV_L3_PREFETCH_UNCONSUMED_TTL_S", "60.0")
    )
    connector._window_reconcile_interval_s = float(
        os.environ.get("FLEXKV_L3_PREFETCH_RECONCILE_INTERVAL_S", "60.0")
    )
    connector._window_last_reconcile_mono = time.monotonic()

    connector._orig_cancel_prefetch = connector.cancel_prefetch
    connector._orig_reset = connector.reset
    connector.prefetch_async = types.MethodType(_windowed_prefetch_async, connector)
    connector.prefetch_batch_async = types.MethodType(
        _windowed_prefetch_batch_async, connector
    )
    connector.check_prefetch_progress = types.MethodType(
        _windowed_check_prefetch_progress, connector
    )
    connector.poll_prefetch_batch = types.MethodType(
        _windowed_poll_prefetch_batch, connector
    )
    connector.cancel_prefetch = types.MethodType(_windowed_cancel_prefetch, connector)
    connector.reset = types.MethodType(_windowed_reset, connector)
    connector._early_prefetch_lock = threading.Lock()
    connector._early_prefetches = {}
    connector._early_reserved_blocks = 0
    connector._foreground_reservations = {}
    connector.try_submit_early_prefetch = types.MethodType(_early_submit, connector)
    connector.cancel_early_prefetch = types.MethodType(_early_cancel, connector)

    if connector._prefetch_max_blocks > 0:
        orig_lookup_kv = getattr(connector, "lookup_kv", None)
        orig_lookup_kv_batch = getattr(connector, "lookup_kv_batch", None)

        def wrapped_lookup_kv(*args, **kwargs):
            sglang_req_id = kwargs.get(
                "sglang_req_id", connector._window_unset_sentinel
            )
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
                _release_window_by_req_id(connector, sglang_req_id, rid=rid)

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
                    _release_window_by_req_id(connector, req_id, rid=rid)

        connector.lookup_kv = wrapped_lookup_kv
        if orig_lookup_kv_batch is not None:
            connector.lookup_kv_batch = wrapped_lookup_kv_batch
        logger.info(
            "[FlexKV] L3 prefetch block window enabled: max_blocks=%d "
            "(num_cpu_blocks=%d, max_inflight=%d, max_staged=%d)",
            connector._prefetch_max_blocks,
            num_cpu_blocks,
            connector._prefetch_max_inflight,
            connector._prefetch_max_staged,
        )

    return int(connector._prefetch_max_inflight), int(connector._prefetch_max_blocks)


install_prefetch_block_window = install_prefetch_window
