"""Regression tests for P3: attach_routes iterator inputs & guarded summary cleanup."""

from __future__ import annotations

import importlib.util
import os
import socket
import sys
import tempfile
import threading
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


if __name__ == "__main__":
    unittest.main()
