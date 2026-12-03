"""Regression tests for P3: attach_routes iterator inputs & guarded summary cleanup."""

from __future__ import annotations

import importlib.util
import os
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


def _load_local_gdr():
    source = Path(__file__).resolve().parents[2] / "flexkv" / "transfer" / "local_gdr.py"
    spec = importlib.util.spec_from_file_location("local_gdr", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


local_gdr = _load_local_gdr()


class AttachRoutesCleanupTest(unittest.TestCase):
    def setUp(self):
        class FakeSender:
            def __init__(self, *args):
                self.qpns = [7]

            def register_host(self, _host):
                return None

            def connect(self, _targets, _views):
                return None

        self.pkg = types.ModuleType("flexkv")
        self.pkg.c_ext = types.SimpleNamespace(GdrSender=FakeSender)
        self.debug_mod = types.SimpleNamespace(
            flexkv_logger=types.SimpleNamespace(
                info=Mock(),
                warning=Mock(),
                error=Mock(),
                isEnabledFor=lambda _lvl: False,
            )
        )
        self.patch = patch.dict(
            sys.modules,
            {
                "flexkv": self.pkg,
                "flexkv.common.debug": self.debug_mod,
            },
        )
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def _start_fake_owner(self, sock_path: str, expect_drain: bool):
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sock_path)
        srv.listen(2)
        events = []

        def _serve():
            conn, _ = srv.accept()
            with conn, conn.makefile("rwb", buffering=0) as stream:
                _ = local_gdr._read(stream)
                local_gdr._write(stream, {"protocol": local_gdr._PROTOCOL, "qpns": [23]})
                if stream.read(1) != b"C":
                    return
                stream.write(b"A")
                stream.flush()
                events.append("confirmed")
                cmd = stream.read(1)
                events.append(("cmd", cmd))
                if expect_drain and cmd == b"D":
                    stream.write(b"A")
                    stream.flush()

        t = threading.Thread(target=_serve, daemon=True)
        t.start()
        self.addCleanup(srv.close)
        return t, events

    def test_attach_routes_accepts_iterators_for_devices_and_hosts(self):
        with tempfile.TemporaryDirectory() as d:
            sock_path = os.path.join(d, "owner")
            t, events = self._start_fake_owner(sock_path, expect_drain=True)
            gpu = types.SimpleNamespace(
                device=types.SimpleNamespace(index=0),
                data_ptr=lambda: 0x1000,
                numel=lambda: 8,
                element_size=lambda: 2,
                _flexkv_gdr_view=(sock_path, "mock0", "fp", 4, 0x2000, 16, 1),
            )
            host = types.SimpleNamespace()
            group = types.SimpleNamespace(install_gdr_route=Mock(), close_gdr=Mock())

            leases = local_gdr.attach_routes(group, iter([0]), [gpu], iter([host]))
            self.assertEqual(len(leases), 1)
            local_gdr.close_routes(group, leases)
            t.join(timeout=2.0)
            self.assertEqual(events, ["confirmed", ("cmd", b"D")])

    def test_summary_log_failure_still_triggers_close_routes(self):
        with tempfile.TemporaryDirectory() as d:
            sock_path = os.path.join(d, "owner")
            t, events = self._start_fake_owner(sock_path, expect_drain=True)
            gpu = types.SimpleNamespace(
                device=types.SimpleNamespace(index=0),
                data_ptr=lambda: 0x1000,
                numel=lambda: 8,
                element_size=lambda: 2,
                _flexkv_gdr_view=(sock_path, "mock0", "fp", 4, 0x2000, 16, 1),
            )
            host = types.SimpleNamespace()
            group = types.SimpleNamespace(install_gdr_route=Mock(), close_gdr=Mock())

            def fail_on_summary(msg, *args):
                if "Local GDR routes attached" in msg:
                    raise RuntimeError("injected summary log failure")

            self.debug_mod.flexkv_logger.info.side_effect = fail_on_summary
            with self.assertRaisesRegex(RuntimeError, "injected summary log failure"):
                local_gdr.attach_routes(group, [0], [gpu], [host])

            t.join(timeout=2.0)
            group.close_gdr.assert_called_once()
            self.assertEqual(events, ["confirmed", ("cmd", b"D")])

    def _make_fake_owner_pair(self, dir_path: str, count: int, expect_drain: bool = True):
        sock_paths = []
        threads = []
        events_by_rank = []
        for rank in range(count):
            sock_path = os.path.join(dir_path, f"owner_{rank}")
            t, ev = self._start_fake_owner(sock_path, expect_drain=expect_drain)
            sock_paths.append(sock_path)
            threads.append(t)
            events_by_rank.append(ev)
        gpus = [
            types.SimpleNamespace(
                device=types.SimpleNamespace(index=rank),
                data_ptr=lambda r=rank: 0x1000 + r * 0x100,
                numel=lambda: 8,
                element_size=lambda: 2,
                _flexkv_gdr_view=(sock_paths[rank], f"mock{rank}", "fp", 4, 0x2000, 16, 1),
            )
            for rank in range(count)
        ]
        return gpus, threads, events_by_rank

    def test_parallel_host_reg_runs_concurrently_and_serial_env_disables(self):
        with tempfile.TemporaryDirectory() as d:
            gpus, threads, events_by_rank = self._make_fake_owner_pair(d, 2, expect_drain=True)
            barrier = threading.Barrier(2, timeout=2.0)
            reg_calls = []
            reg_lock = threading.Lock()

            class ConcurrentSender:
                def __init__(self, device, *args):
                    self.device = device
                    self.qpns = [7 + device]

                def register_host(self, _host):
                    with reg_lock:
                        reg_calls.append((self.device, threading.get_ident()))
                    barrier.wait()

                def connect(self, _targets, _views):
                    return None

            self.pkg.c_ext.GdrSender = ConcurrentSender
            group = types.SimpleNamespace(install_gdr_route=Mock(), close_gdr=Mock())
            with patch.dict(os.environ, {"FLEXKV_GDR_PARALLEL_HOST_REG": "1"}, clear=False):
                leases = local_gdr.attach_routes(group, [0, 1], gpus, [object()])
            self.assertEqual(len(leases), 2)
            self.assertEqual(len(reg_calls), 2)
            self.assertNotEqual(reg_calls[0][1], reg_calls[1][1])
            self.assertEqual(group.install_gdr_route.call_count, 2)
            local_gdr.close_routes(group, leases)
            for t in threads:
                t.join(timeout=2.0)
            for ev in events_by_rank:
                self.assertEqual(ev, ["confirmed", ("cmd", b"D")])

        # FLEXKV_GDR_PARALLEL_HOST_REG=0 forces serial registration on caller thread.
        with tempfile.TemporaryDirectory() as d:
            gpus, threads, events_by_rank = self._make_fake_owner_pair(d, 2, expect_drain=True)
            main_tid = threading.get_ident()
            seen_tids = []

            class SerialSender:
                def __init__(self, device, *args):
                    self.qpns = [7 + device]

                def register_host(self, _host):
                    seen_tids.append(threading.get_ident())

                def connect(self, _targets, _views):
                    return None

            self.pkg.c_ext.GdrSender = SerialSender
            group = types.SimpleNamespace(install_gdr_route=Mock(), close_gdr=Mock())
            with patch.dict(os.environ, {"FLEXKV_GDR_PARALLEL_HOST_REG": "0"}, clear=False):
                leases = local_gdr.attach_routes(group, [0, 1], gpus, [object()])
            self.assertEqual(seen_tids, [main_tid, main_tid])
            local_gdr.close_routes(group, leases)
            for t in threads:
                t.join(timeout=2.0)

    def test_parallel_host_reg_failure_drains_workers_without_installing_routes(self):
        with tempfile.TemporaryDirectory() as d:
            gpus, _threads, _events = self._make_fake_owner_pair(d, 2, expect_drain=False)
            other_started = threading.Event()
            other_finished = threading.Event()

            class FailingSender:
                def __init__(self, device, *args):
                    self.device = device
                    self.qpns = [7 + device]

                def register_host(self, _host):
                    if self.device == 0:
                        self_ok = other_started.wait(timeout=2.0)
                        assert self_ok
                        raise RuntimeError("injected host MR error")
                    other_started.set()
                    time.sleep(0.05)
                    other_finished.set()

                def connect(self, _targets, _views):
                    return None

            self.pkg.c_ext.GdrSender = FailingSender
            group = types.SimpleNamespace(install_gdr_route=Mock(), close_gdr=Mock())
            with patch.dict(os.environ, {"FLEXKV_GDR_PARALLEL_HOST_REG": "1"}, clear=False):
                with self.assertRaisesRegex(RuntimeError, "injected host MR error"):
                    local_gdr.attach_routes(group, [0, 1], gpus, [object()])
            self.assertTrue(other_finished.is_set())
            group.install_gdr_route.assert_not_called()
            group.close_gdr.assert_called_once()


if __name__ == "__main__":
    unittest.main()
