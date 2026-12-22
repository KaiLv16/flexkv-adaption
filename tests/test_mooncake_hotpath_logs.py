"""Unit test for quiet MooncakeStoreClient hot-path logging."""

from __future__ import annotations

import queue
import sys
import threading
import time
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest


def _ensure_stub_modules():
    """Install minimal stubs only when torch/nvtx/flexkv.c_ext cannot be imported."""
    try:
        import torch  # noqa: F401
    except (ImportError, OSError):
        torch_mod = types.ModuleType("torch")
        torch_mod.int64 = np.int64
        torch_mod.long = np.int64
        torch_mod.bool = np.bool_
        torch_mod.float32 = np.float32
        torch_mod.bfloat16 = np.uint16
        torch_mod.float16 = np.float16
        torch_mod.float8_e4m3fn = np.uint8
        torch_mod.float8_e5m2 = np.uint8
        torch_mod.int8 = np.int8
        torch_mod.uint8 = np.uint8
        torch_mod.device = object
        torch_mod.dtype = object

        class _FakeTensor:
            def __init__(self, data, device="cpu"):
                self._arr = np.asarray(data)
                self.device = SimpleNamespace(
                    type="cuda" if "cuda" in str(device) else "cpu"
                )
                self.dtype = self._arr.dtype
                self.ndim = self._arr.ndim
                self.shape = self._arr.shape
                self.bool_indexed = False

            @property
            def is_cuda(self):
                return self.device.type == "cuda"

            def numel(self):
                return int(self._arr.size)

            def __len__(self):
                return int(self._arr.shape[0])

            def __getitem__(self, key):
                if isinstance(key, slice):
                    return _FakeTensor(self._arr[key], device=self.device.type)
                arr_key = key._arr if isinstance(key, _FakeTensor) else np.asarray(key)
                if arr_key.dtype == np.bool_:
                    self.bool_indexed = True
                return _FakeTensor(self._arr[arr_key], device=self.device.type)

            def index_select(self, dim, index):
                assert dim == 0
                idx = index._arr if isinstance(index, _FakeTensor) else np.asarray(index)
                return _FakeTensor(self._arr[idx], device=self.device.type)

            def cpu(self):
                return _FakeTensor(self._arr.copy(), device="cpu")

            def numpy(self):
                return self._arr.copy()

            def tolist(self):
                return self._arr.tolist()

            def to(self, *args, **kwargs):
                return _FakeTensor(self._arr.copy(), device=self.device.type)

            def contiguous(self):
                return _FakeTensor(
                    np.ascontiguousarray(self._arr), device=self.device.type
                )

        torch_mod.Tensor = _FakeTensor
        torch_mod.tensor = lambda data, dtype=None, device="cpu": _FakeTensor(
            np.asarray(data, dtype=dtype), device=device
        )
        torch_mod.empty = lambda *shape, dtype=None, device="cpu": _FakeTensor(
            np.empty(shape, dtype=dtype or np.float32), device=device
        )
        torch_mod.cat = lambda tensors, dim=0: _FakeTensor(
            np.concatenate([t._arr for t in tensors], axis=dim),
            device=tensors[0].device.type,
        )
        torch_mod.arange = lambda *a, **kw: _FakeTensor(
            np.arange(*a, dtype=kw.get("dtype", np.int64)),
            device=kw.get("device", "cpu"),
        )
        torch_mod.from_numpy = lambda arr: _FakeTensor(arr, device="cpu")
        torch_mod.as_tensor = lambda data, dtype=None, device="cpu": _FakeTensor(
            np.asarray(data, dtype=dtype), device=device
        )
        torch_mod.distributed = SimpleNamespace(
            is_initialized=lambda: False,
            barrier=MagicMock(),
            all_reduce=MagicMock(),
            broadcast_object_list=MagicMock(),
            ReduceOp=SimpleNamespace(MIN=0, MAX=1),
        )
        torch_mod.cuda = SimpleNamespace(
            is_available=lambda: False,
            current_stream=lambda: SimpleNamespace(synchronize=lambda: None),
            synchronize=lambda *a, **kw: None,
        )
        torch_mod.__path__ = []
        mp_mod = types.ModuleType("torch.multiprocessing")
        mp_mod.__path__ = []
        red_mod = types.ModuleType("torch.multiprocessing.reductions")
        mp_mod.reductions = red_mod
        torch_mod.multiprocessing = mp_mod
        sys.modules["torch"] = torch_mod
        sys.modules["torch.distributed"] = torch_mod.distributed
        sys.modules["torch.multiprocessing"] = mp_mod
        sys.modules["torch.multiprocessing.reductions"] = red_mod

    try:
        import nvtx  # noqa: F401
    except (ImportError, OSError):
        nvtx_mod = types.ModuleType("nvtx")
        nvtx_mod.push_range = lambda *a, **kw: None
        nvtx_mod.pop_range = lambda *a, **kw: None
        nvtx_mod.start_range = lambda *a, **kw: None
        nvtx_mod.end_range = lambda *a, **kw: None
        nvtx_mod.mark = lambda *a, **kw: None
        nvtx_mod.annotate = lambda *a, **kw: (lambda fn: fn)
        sys.modules["nvtx"] = nvtx_mod

    try:
        import zmq  # noqa: F401
    except (ImportError, OSError):
        zmq_mod = types.ModuleType("zmq")
        zmq_mod.Context = object
        zmq_mod.SocketType = object
        zmq_mod.Socket = object
        sys.modules["zmq"] = zmq_mod

    try:
        import psutil  # noqa: F401
    except (ImportError, OSError):
        sys.modules["psutil"] = types.ModuleType("psutil")

    try:
        import sympy  # noqa: F401
    except (ImportError, OSError):
        sympy_mod = types.ModuleType("sympy")
        sympy_mod.__path__ = []
        assump = types.ModuleType("sympy.assumptions")
        assump.__path__ = []
        assume = types.ModuleType("sympy.assumptions.assume")
        assume.true = True
        sys.modules["sympy"] = sympy_mod
        sys.modules["sympy.assumptions"] = assump
        sys.modules["sympy.assumptions.assume"] = assume

    if sys.version_info < (3, 10):
        try:
            import flexkv.transfer_manager  # noqa: F401
        except (ImportError, OSError, TypeError):
            tm_mod = types.ModuleType("flexkv.transfer_manager")
            tm_mod.TransferManagerHandle = object
            tm_mod.TransferManagerOnRemote = object
            tm_mod.TransferManagerMultiNodeHandle = type(
                "TransferManagerMultiNodeHandle", (), {}
            )
            sys.modules["flexkv.transfer_manager"] = tm_mod

    try:
        import flexkv.c_ext  # noqa: F401
    except (ImportError, OSError):
        c_ext = types.ModuleType("flexkv.c_ext")
        c_ext.TransferType = SimpleNamespace(
            H2D=0, D2H=1, DISK2H=2, H2DISK=3, REMOTE2H=4, H2REMOTE=5,
            PEERH2H=6, PEERSSD2H=7, VIRTUAL=8,
        )
        c_ext.DeviceType = SimpleNamespace(GPU=0, CPU=1, SSD=2, REMOTE=3)
        c_ext.TPTransferThreadGroup = object
        c_ext.TransferEngine = object
        c_ext.hash_tensor = lambda *a, **kw: 0
        c_ext.get_hash_size = lambda: 8
        c_ext.CRadixTreeIndex = object
        c_ext.CRadixNode = object
        c_ext.CMatchResult = object
        c_ext.Hasher = lambda: SimpleNamespace(
            reset=lambda: None, update=lambda *a: None, digest=lambda: 0
        )
        c_ext.gen_hashes = lambda *a, **kw: np.zeros(0, dtype=np.int64)
        sys.modules["flexkv.c_ext"] = c_ext
        if sys.platform == "darwin":
            import ctypes
            if not getattr(ctypes.CDLL, "_is_flexkv_darwin_stub", False):
                _orig_cdll = ctypes.CDLL
                def _darwin_cdll(name, *args, **kwargs):
                    if name and ".so" in str(name):
                        return MagicMock()
                    return _orig_cdll(name, *args, **kwargs)
                _darwin_cdll._is_flexkv_darwin_stub = True
                ctypes.CDLL = _darwin_cdll

_ensure_stub_modules()




def test_mooncake_store_client_hotpath_logs_at_debug_not_info():
    import logging
    sys.modules.setdefault("requests", types.ModuleType("requests"))
    from flexkv.common.debug import flexkv_logger
    from flexkv.external.mooncake_store_utils import MooncakeStoreClient

    client = MooncakeStoreClient.__new__(MooncakeStoreClient)
    client._ensure_setup = lambda: None
    client._validate_buffers = lambda k, p, s: None
    client.batch_exists_impl = lambda keys: [0] * len(keys)
    client.zero_copy_put_impl = lambda keys, ptrs, sizes: [0] * len(keys)

    records = []

    class _CapHandler(logging.Handler):
        def emit(self, record):
            records.append((record.levelno, record.getMessage()))

    handler = _CapHandler()
    flexkv_logger.logger.addHandler(handler)
    prev_level = flexkv_logger.logger.level
    prev_enabled = flexkv_logger.enabled
    try:
        flexkv_logger.set_level("INFO")
        assert client.batch_exists(["k1", "k2"]) == 0
        ok = client.batch_put(["k1"], [1024], [64])
        assert ok == [True]
        assert records == [], f"Expected zero INFO logs on hot path, got: {records}"

        flexkv_logger.set_level("DEBUG")
        assert client.batch_exists(["k1", "k2"]) == 0
        ok = client.batch_put(["k1"], [1024], [64])
        assert ok == [True]
        msgs = [m for lvl, m in records if lvl == logging.DEBUG]
        assert any("batch_exists, exit_results" in m for m in msgs)
        assert any("batch_put exist_results" in m for m in msgs)
        assert any("batch_put: 1 keys put" in m for m in msgs)
    finally:
        flexkv_logger.logger.removeHandler(handler)
        flexkv_logger.logger.setLevel(prev_level)
        flexkv_logger.enabled = prev_enabled


def test_cache_engine_has_no_segv_debug_info_logs():
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1] / "flexkv" / "cache" / "cache_engine.py"
    ).read_text(encoding="utf-8")
    assert "[FlexKV-SEGV-DEBUG]" not in source
