"""Unit tests for Mooncake reverse-order LRU I/O and PUT batch-byte env override.

No live Mooncake server or GPU/RDMA hardware is required.
"""

from __future__ import annotations

import json
from threading import Barrier, Lock
from types import SimpleNamespace

import pytest

from flexkv.external.mooncake_store_utils import MooncakeStoreClient, MooncakeStoreConfig

pytestmark = pytest.mark.unit


def _make_stub_client(
    monkeypatch,
    *,
    env: dict[str, str] | None = None,
    max_get_batch_bytes: int = 0,
    max_put_batch_bytes: int = 0,
    get_concurrency: int = 1,
    get_max_inflight_bytes: int = 512 * 1024 * 1024,
    get_results: dict[str, int] | None = None,
    put_results: dict[str, int] | None = None,
    exists: set[str] | None = None,
):
    for key in (
        "FLEXKV_MOONCAKE_REVERSE_ORDER_PUT",
        "FLEXKV_MOONCAKE_REVERSE_ORDER_GET",
        "FLEXKV_MOONCAKE_REVERSE_ORDER_EXISTS",
        "FLEXKV_MOONCAKE_MAX_PUT_BATCH_BYTES",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_CONCURRENCY", str(get_concurrency))
    monkeypatch.setenv("FLEXKV_MOONCAKE_GET_MAX_INFLIGHT_BYTES", str(get_max_inflight_bytes))
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)

    monkeypatch.setattr(MooncakeStoreClient, "setup", lambda self: setattr(self, "_is_setup", True))
    monkeypatch.setattr(MooncakeStoreClient, "check_server", lambda self: None)
    monkeypatch.setattr(MooncakeStoreClient, "warm_up", lambda self: None)

    calls: list[tuple] = []

    def batch_get_into(keys, pointers, sizes):
        calls.append(("get", list(keys), list(pointers), list(sizes)))
        return [get_results[k] for k in keys] if get_results is not None else list(sizes)

    def batch_put_from(keys, pointers, sizes):
        calls.append(("put", list(keys), list(pointers), list(sizes)))
        return [put_results[k] for k in keys] if put_results is not None else [0] * len(keys)

    def batch_is_exist(keys):
        calls.append(("exists", list(keys)))
        return [int(k in (exists or set())) for k in keys]

    cfg = MooncakeStoreConfig(
        max_get_batch_bytes=max_get_batch_bytes,
        max_put_batch_bytes=max_put_batch_bytes,
    )
    client = MooncakeStoreClient(cfg)
    client._store = SimpleNamespace(
        batch_get_into=batch_get_into,
        batch_put_from=batch_put_from,
        batch_is_exist=batch_is_exist,
    )
    return client, calls


@pytest.mark.parametrize("explicit_zero", [False, True])
def test_defaults_preserve_forward_order_behavior(monkeypatch, explicit_zero):
    env = (
        {
            "FLEXKV_MOONCAKE_REVERSE_ORDER_PUT": "0",
            "FLEXKV_MOONCAKE_REVERSE_ORDER_GET": "0",
            "FLEXKV_MOONCAKE_REVERSE_ORDER_EXISTS": "0",
        }
        if explicit_zero
        else {}
    )
    client, calls = _make_stub_client(
        monkeypatch,
        env=env,
        max_get_batch_bytes=8,
        max_put_batch_bytes=8,
        get_results={"a": 4, "b": -1, "c": 4, "d": 5},
        put_results={"a": 0, "c": -1, "d": 0},
        exists={"b"},
    )
    try:
        assert client.batch_put(list("abcd"), [10, 20, 30, 40], [4, 4, 5, 4]) == [
            True, True, False, True
        ]
        assert client.batch_get(list("abcd"), [10, 20, 30, 40], [4, 4, 4, 5]) == [
            True, False, True, True
        ]
        assert client.batch_exists(list("abcd")) == 0
    finally:
        client.shutdown_get_workers()

    assert [c[1] for c in calls if c[0] == "put"] == [["a"], ["c"], ["d"]]
    assert [c[1] for c in calls if c[0] == "get"] == [["a", "b"], ["c"], ["d"]]
    assert [c[1] for c in calls if c[0] == "exists"] == [
        ["a", "b", "c", "d"],
        ["a", "b", "c", "d"],
    ]


def test_reverse_put_submits_tail_to_head_and_restores_caller_indices(monkeypatch):
    client, calls = _make_stub_client(
        monkeypatch,
        env={"FLEXKV_MOONCAKE_REVERSE_ORDER_PUT": "1"},
        max_put_batch_bytes=8,
        put_results={"a": 0, "c": -1, "d": 0, "e": 0},
        exists={"b"},
    )
    try:
        res = client.batch_put(list("abcde"), [10, 20, 30, 40, 50], [4, 4, 5, 4, 4])
    finally:
        client.shutdown_get_workers()

    # b already exists -> True; c failed -> False; a, d, e succeeded -> True
    assert res == [True, True, False, True, True]
    # Missing keys reversed: [e(4), d(4), c(5), a(4)] -> chunked at 8B: [e, d], [c], [a]
    put_calls = [c for c in calls if c[0] == "put"]
    assert [c[1] for c in put_calls] == [["e", "d"], ["c"], ["a"]]
    assert [c[2] for c in put_calls] == [[50, 40], [30], [10]]
    assert [c[3] for c in put_calls] == [[4, 4], [5], [4]]
    # Exists switch was OFF so pre-check stayed forward order
    assert [c[1] for c in calls if c[0] == "exists"] == [["a", "b", "c", "d", "e"]]


def test_reverse_get_serial_submits_tail_to_head_and_restores_order(monkeypatch):
    client, calls = _make_stub_client(
        monkeypatch,
        env={"FLEXKV_MOONCAKE_REVERSE_ORDER_GET": "1"},
        max_get_batch_bytes=8,
        get_results={"a": 4, "b": -1, "c": 4, "d": 5},
    )
    try:
        res = client.batch_get(list("abcd"), [10, 20, 30, 40], [4, 4, 4, 5])
    finally:
        client.shutdown_get_workers()

    assert res == [True, False, True, True]
    # Reversed inputs: [d(5), c(4), b(4), a(4)] -> chunked at 8B: [d], [c, b], [a]
    get_calls = [c for c in calls if c[0] == "get"]
    assert [c[1] for c in get_calls] == [["d"], ["c", "b"], ["a"]]
    assert [c[2] for c in get_calls] == [[40], [30, 20], [10]]
    assert [c[3] for c in get_calls] == [[5], [4, 4], [4]]


def test_reverse_get_parallel_admits_tail_first_and_restores_order(monkeypatch):
    client, _ = _make_stub_client(
        monkeypatch,
        env={"FLEXKV_MOONCAKE_REVERSE_ORDER_GET": "1"},
        max_get_batch_bytes=12288,
        get_concurrency=2,
        get_max_inflight_bytes=2 * 12288,
    )
    barrier = Barrier(2)
    observed: list[str] = []

    def get(keys, ptrs, sizes):
        assert len(keys) == 1
        observed.append(keys[0])
        barrier.wait(timeout=5)
        return [0 if keys[0] == "b" else sizes[0]]

    client.zero_copy_get_impl = get
    try:
        res = client.batch_get(list("abcd"), [1, 2, 3, 4], [1, 1, 1, 1])
    finally:
        client.shutdown_get_workers()

    assert res == [True, False, True, True]
    # Tail pair {d, c} must enter the first concurrency window before head pair {b, a}
    assert set(observed[:2]) == {"d", "c"}
    assert set(observed[2:]) == {"b", "a"}


def test_reverse_exists_queries_tail_to_head_and_preserves_prefix_length(monkeypatch):
    client, calls = _make_stub_client(
        monkeypatch,
        env={"FLEXKV_MOONCAKE_REVERSE_ORDER_EXISTS": "1"},
        exists={"a", "b", "d"},
    )
    try:
        statuses = client.batch_exists_impl(list("abcd"))
        prefix_len = client.batch_exists(list("abcd"))
    finally:
        client.shutdown_get_workers()

    assert statuses == [1, 1, 0, 1]
    assert prefix_len == 2
    assert [c[1] for c in calls if c[0] == "exists"] == [
        ["d", "c", "b", "a"],
        ["d", "c", "b", "a"],
    ]


def test_config_from_file_max_put_batch_bytes_env_override(tmp_path, monkeypatch):
    base = {
        "master_addr": "127.0.0.1:50051",
        "metadata_server": "http://127.0.0.1:9080/metadata",
        "protocol": "rdma",
        "device_name": "",
        "local_hostname": "127.0.0.1",
        "global_segment_size": 1,
        "enable_ssd_offload": False,
        "ssd_offload_path": "",
        "master_metrics_port": 9003,
        "max_put_batch_bytes": 65536,
    }
    cfg_path = tmp_path / "mooncake.json"
    cfg_path.write_text(json.dumps(base), encoding="utf-8")
    cache_cfg = SimpleNamespace(mooncake_store_config_path=str(cfg_path))

    # Unset -> preserves JSON value
    monkeypatch.delenv("FLEXKV_MOONCAKE_MAX_PUT_BATCH_BYTES", raising=False)
    assert MooncakeStoreConfig.from_file(cache_cfg).max_put_batch_bytes == 65536

    # Explicit "0" -> preserves JSON value (default no-op)
    monkeypatch.setenv("FLEXKV_MOONCAKE_MAX_PUT_BATCH_BYTES", "0")
    assert MooncakeStoreConfig.from_file(cache_cfg).max_put_batch_bytes == 65536

    # Positive integer -> overrides JSON value
    monkeypatch.setenv("FLEXKV_MOONCAKE_MAX_PUT_BATCH_BYTES", str(128 * 1024 * 1024))
    assert MooncakeStoreConfig.from_file(cache_cfg).max_put_batch_bytes == 128 * 1024 * 1024

    # Invalid values -> ValueError
    for bad in ("-1", "abc"):
        monkeypatch.setenv("FLEXKV_MOONCAKE_MAX_PUT_BATCH_BYTES", bad)
        with pytest.raises(ValueError, match="FLEXKV_MOONCAKE_MAX_PUT_BATCH_BYTES"):
            MooncakeStoreConfig.from_file(cache_cfg)


@pytest.mark.parametrize(
    "env_key",
    [
        "FLEXKV_MOONCAKE_REVERSE_ORDER_PUT",
        "FLEXKV_MOONCAKE_REVERSE_ORDER_GET",
        "FLEXKV_MOONCAKE_REVERSE_ORDER_EXISTS",
    ],
)
def test_invalid_reverse_order_env_raises(monkeypatch, env_key):
    with pytest.raises(ValueError, match=env_key):
        _make_stub_client(monkeypatch, env={env_key: "2"})


def test_bare_new_client_without_init_defaults_to_forward_order():
    calls = []
    c = MooncakeStoreClient.__new__(MooncakeStoreClient)
    c._is_setup = True
    c._get_lock = Lock()
    c._get_closed = False
    c._get_concurrency = 1
    c._get_executor = None
    c._config = MooncakeStoreConfig()
    c._store = SimpleNamespace(
        batch_is_exist=lambda keys: (calls.append(("exists", list(keys))), [0] * len(keys))[1],
        batch_put_from=lambda keys, ptrs, sizes: (calls.append(("put", list(keys))), [0] * len(keys))[1],
        batch_get_into=lambda keys, ptrs, sizes: (calls.append(("get", list(keys))), list(sizes))[1],
    )
    assert c.batch_put(["a", "b"], [1, 2], [4, 4]) == [True, True]
    assert c.batch_get(["a", "b"], [1, 2], [4, 4]) == [True, True]
    assert calls == [("exists", ["a", "b"]), ("put", ["a", "b"]), ("get", ["a", "b"])]
