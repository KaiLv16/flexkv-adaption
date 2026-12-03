"""Unit tests for single-threaded zero-copy memfd shared CPU KV pool."""

from __future__ import annotations

import ctypes
import errno
import gc
import mmap
import os
import platform
import sys
import tempfile
import threading
import types
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import torch

_orig_cdll = ctypes.CDLL
try:
    if sys.platform == "darwin":
        class _DummyLib:
            def __getattr__(self, _name):
                return lambda *a, **kw: 0

        def _darwin_cdll(name, *a, **kw):
            if name == "libc.so.6":
                return _orig_cdll(None, *a, **kw)
            if isinstance(name, str) and name.startswith("libcudart.so"):
                return _DummyLib()
            return _orig_cdll(name, *a, **kw)

        ctypes.CDLL = _darwin_cdll
    from flexkv.common import numa
    from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
    from flexkv.storage import allocator as alloc
finally:
    ctypes.CDLL = _orig_cdll


@contextmanager
def _without_os_attr(name: str):
    had_attr = hasattr(os, name)
    saved = getattr(os, name, None)
    if had_attr:
        delattr(os, name)
    try:
        yield
    finally:
        if had_attr:
            setattr(os, name, saved)


@contextmanager
def _without_new_shared_fd_cpu():
    cls = torch.UntypedStorage
    in_dict = "_new_shared_fd_cpu" in cls.__dict__
    saved = cls.__dict__.get("_new_shared_fd_cpu")
    setattr(cls, "_new_shared_fd_cpu", None)
    try:
        yield
    finally:
        if in_dict:
            setattr(cls, "_new_shared_fd_cpu", saved)
        else:
            delattr(cls, "_new_shared_fd_cpu")


class MemfdSharedCpuPoolTest(unittest.TestCase):
    def setUp(self):
        numa.get_spread_nodes.cache_clear()

    def tearDown(self):
        numa.get_spread_nodes.cache_clear()

    @staticmethod
    def _layout(num_block: int = 16) -> KVCacheLayout:
        return KVCacheLayout(
            type=KVCacheLayoutType.BLOCKFIRST,
            num_layer=2,
            num_block=num_block,
            tokens_per_block=16,
            num_head=2,
            head_size=64,
        )

    def test_memfd_handle_is_not_hugepage_handle(self):
        self.assertFalse(issubclass(alloc.MemfdTensorHandle, alloc.HugePageTensorHandle))

    def test_memfd_handle_zero_copy_roundtrip(self):
        nbytes = 4096 * 4
        with tempfile.NamedTemporaryFile() as tmp:
            os.ftruncate(tmp.fileno(), nbytes)
            mm_owner = mmap.mmap(
                tmp.fileno(),
                nbytes,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
            try:
                owner_tensor = torch.frombuffer(
                    mm_owner, dtype=torch.uint8, count=nbytes
                ).view(torch.bfloat16)[: nbytes // 2]
                handle = alloc.MemfdTensorHandle(
                    path=tmp.name,
                    num_elements=nbytes // 2,
                    dtype=torch.bfloat16,
                    nbytes=nbytes,
                )
                worker_tensor = alloc.materialize_worker_tensor(handle)
                self.assertEqual(worker_tensor.numel(), nbytes // 2)
                self.assertEqual(worker_tensor.dtype, torch.bfloat16)

                # Mutate via owner mmap and verify zero-copy visibility in worker tensor.
                mm_owner[0] = 0x5A
                mm_owner[1] = 0xA5
                u8 = worker_tensor.view(torch.uint8)
                self.assertEqual(int(u8[0].item()), 0x5A)
                self.assertEqual(int(u8[1].item()), 0xA5)
                del u8
                del worker_tensor
                del owner_tensor
                gc.collect()
            finally:
                mm_owner.close()

    def test_default_cpu_allocator_keeps_legacy_path(self):
        layout = self._layout()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(numa.ENV_ENABLE_NUMA_SPREAD, None)
            os.environ.pop("FLEXKV_CPU_SHARED_MEMFD", None)
            numa.get_spread_nodes.cache_clear()
            with patch.object(
                os,
                "memfd_create",
                side_effect=AssertionError("should not call memfd"),
                create=True,
            ):
                handle = alloc.CPUAllocator.allocate(layout, torch.bfloat16)
        self.assertIsNone(handle.worker_data)
        self.assertFalse(handle.data.is_shared())
        self.assertEqual(handle.data.numel(), layout.get_total_elements())

    def test_allocator_uses_zero_copy_memfd_without_new_shared_fd_cpu(self):
        layout = self._layout(num_block=64)
        nbytes = layout.get_total_elements() * torch.bfloat16.itemsize
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            backing_path = tmp.name
        try:
            os.unlink(backing_path)
            created_fds = []

            def fake_memfd_create(_name, _flags=0):
                fd = os.open(backing_path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
                created_fds.append(fd)
                return fd

            populated = []
            threads_started = []
            orig_thread = threading.Thread

            class ForbiddenThread(orig_thread):
                def start(self):
                    threads_started.append(self)
                    raise AssertionError("CPUAllocator memfd allocation must be single-threaded")

            with patch.dict(
                os.environ,
                {
                    numa.ENV_ENABLE_NUMA_SPREAD: "1",
                    "FLEXKV_CPU_POOL_POPULATE_SHMEM": "1",
                },
                clear=False,
            ), patch.object(numa, "get_spread_nodes", return_value=(0, 1)), patch.object(
                numa, "bind_cpu_pool", return_value=True
            ) as mock_bind, patch.object(
                numa, "describe_cpu_pool_placement", return_value="[ok]"
            ), patch.object(
                os, "memfd_create", side_effect=fake_memfd_create, create=True
            ), patch.object(
                os,
                "posix_fallocate",
                side_effect=lambda fd, off, n: populated.append((off, n)),
                create=True,
            ), _without_new_shared_fd_cpu(), patch.object(
                threading, "Thread", ForbiddenThread
            ):
                handle = alloc.CPUAllocator.allocate(layout, torch.bfloat16)

            self.assertEqual(threads_started, [])
            self.assertTrue(created_fds)
            self.assertIsInstance(handle.worker_data, alloc.MemfdTensorHandle)
            self.assertIs(handle.get_worker_tensor(), handle.worker_data)
            self.assertEqual(handle.worker_data.nbytes, nbytes)
            self.assertEqual(handle.worker_data.path, f"/proc/{os.getpid()}/fd/{created_fds[0]}")
            mock_bind.assert_called_once()
            self.assertEqual(sum(length for _, length in populated), nbytes)
            del handle
            gc.collect()
        finally:
            if os.path.exists(backing_path):
                os.unlink(backing_path)

    def test_allocator_opt_in_shared_memfd_without_numa_spread(self):
        layout = self._layout(num_block=16)
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            backing_path = tmp.name
        try:
            os.unlink(backing_path)

            def fake_memfd_create(_name, _flags=0):
                return os.open(backing_path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)

            with patch.dict(
                os.environ,
                {
                    numa.ENV_ENABLE_NUMA_SPREAD: "0",
                    "FLEXKV_CPU_SHARED_MEMFD": "1",
                    "FLEXKV_CPU_POOL_POPULATE_SHMEM": "0",
                },
                clear=False,
            ), patch.object(
                os, "memfd_create", side_effect=fake_memfd_create, create=True
            ), patch.object(
                os,
                "posix_fallocate",
                side_effect=AssertionError("should skip populate"),
                create=True,
            ):
                numa.get_spread_nodes.cache_clear()
                handle = alloc.CPUAllocator.allocate(layout, torch.bfloat16)

            self.assertIsInstance(handle.worker_data, alloc.MemfdTensorHandle)
            self.assertEqual(handle.data.numel(), layout.get_total_elements())
            del handle
            gc.collect()
        finally:
            if os.path.exists(backing_path):
                os.unlink(backing_path)

    def test_create_shmem_fd_syscall_fallback_when_os_lacks_memfd_create(self):
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            backing_path = tmp.name
        try:
            real_fd = os.open(backing_path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
            calls = []

            class FakeLibc:
                class _Syscall:
                    restype = None

                    def __call__(self, nr, name_arg, flags_arg):
                        calls.append((nr.value, name_arg.value, flags_arg.value))
                        return real_fd

                def __init__(self):
                    self.syscall = self._Syscall()

            with _without_os_attr("memfd_create"), patch.object(
                sys, "platform", "linux"
            ), patch.object(platform, "machine", return_value="x86_64"), patch.object(
                ctypes, "CDLL", return_value=FakeLibc()
            ):
                fd, backend = alloc._create_shmem_fd("flexkv_cpu_kv_pool")

            try:
                self.assertEqual(fd, real_fd)
                self.assertEqual(backend, "memfd_syscall")
                self.assertEqual(calls, [(319, b"flexkv_cpu_kv_pool", alloc._MFD_CLOEXEC)])
            finally:
                os.close(fd)
        finally:
            if os.path.exists(backing_path):
                os.unlink(backing_path)

    def test_create_shmem_fd_unlinked_dev_shm_fallback(self):
        layout = self._layout(num_block=32)
        nbytes = layout.get_total_elements() * torch.bfloat16.itemsize
        threads_started = []
        orig_thread = threading.Thread

        class ForbiddenThread(orig_thread):
            def start(self):
                threads_started.append(self)
                raise AssertionError("unlinked /dev/shm fallback must be single-threaded")

        class EnosysLibc:
            class _Syscall:
                restype = None

                def __call__(self, *args):
                    return -1

            def __init__(self):
                self.syscall = self._Syscall()

        with tempfile.TemporaryDirectory() as shm_dir:
            with patch.dict(
                os.environ,
                {
                    numa.ENV_ENABLE_NUMA_SPREAD: "1",
                    "FLEXKV_CPU_POOL_POPULATE_SHMEM": "0",
                },
                clear=False,
            ), _without_os_attr("memfd_create"), patch.object(
                sys, "platform", "linux"
            ), patch.object(platform, "machine", return_value="x86_64"), patch.object(
                ctypes, "CDLL", return_value=EnosysLibc()
            ), patch.object(
                alloc, "_DEV_SHM_DIR", shm_dir
            ), patch.object(
                numa, "get_spread_nodes", return_value=(0, 1)
            ), patch.object(
                numa, "bind_cpu_pool", return_value=True
            ) as mock_bind, patch.object(
                numa, "describe_cpu_pool_placement", return_value="[ok]"
            ), _without_new_shared_fd_cpu(), patch.object(
                threading, "Thread", ForbiddenThread
            ):
                handle = alloc.CPUAllocator.allocate(layout, torch.bfloat16)

            self.assertEqual(threads_started, [])
            # Unlinked immediately on creation -> zero leftover files in shm_dir.
            self.assertEqual(os.listdir(shm_dir), [])
            self.assertIsInstance(handle.worker_data, alloc.MemfdTensorHandle)
            self.assertEqual(handle.worker_data.nbytes, nbytes)
            mock_bind.assert_called_once()
            del handle
            gc.collect()

    def test_p1_view_keeps_owner_and_worker_mmap_alive_until_last_view_dies(self):
        layout = self._layout(num_block=8)
        nbytes = layout.get_total_elements() * torch.bfloat16.itemsize
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            backing_path = tmp.name
        try:
            os.unlink(backing_path)
            created_fds = []

            def fake_memfd_create(_name, _flags=0):
                fd = os.open(backing_path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
                created_fds.append(fd)
                return fd

            with patch.dict(
                os.environ,
                {
                    numa.ENV_ENABLE_NUMA_SPREAD: "0",
                    "FLEXKV_CPU_SHARED_MEMFD": "1",
                    "FLEXKV_CPU_POOL_POPULATE_SHMEM": "0",
                },
                clear=False,
            ), patch.object(
                os, "memfd_create", side_effect=fake_memfd_create, create=True
            ):
                numa.get_spread_nodes.cache_clear()
                handle = alloc.CPUAllocator.allocate(layout, torch.bfloat16)

            owner_fd = created_fds[0]
            # Write sentinel bytes into worker mapping, then drop original worker tensor
            # while keeping a view ``worker_alias = worker_tensor[1:]``.
            worker_tensor = alloc.MemfdTensorHandle(
                path=backing_path,
                num_elements=handle.data.numel(),
                dtype=torch.bfloat16,
                nbytes=nbytes,
            ).get_tensor()
            worker_u8 = worker_tensor.view(torch.uint8)
            worker_u8[2] = 0x3C
            worker_u8[3] = 0x5A
            del worker_u8
            worker_alias = worker_tensor[1:]
            del worker_tensor
            gc.collect()
            w_u8 = worker_alias.view(torch.uint8)
            self.assertEqual(int(w_u8[0].item()), 0x3C)
            self.assertEqual(int(w_u8[1].item()), 0x5A)
            del w_u8
            del worker_alias
            gc.collect()

            # Owner side: drop handle + original tensor while keeping owner_alias = tensor[1:].
            owner_alias = handle.data[1:]
            del handle
            gc.collect()
            # owner_fd MUST still be open and owner_alias MUST read intact data.
            os.fstat(owner_fd)
            o_u8 = owner_alias.view(torch.uint8)
            self.assertEqual(int(o_u8[0].item()), 0x3C)
            self.assertEqual(int(o_u8[1].item()), 0x5A)
            del o_u8
            del owner_alias
            gc.collect()

            # Only after the last view dies should owner_fd be closed.
            with self.assertRaises(OSError) as ctx:
                os.fstat(owner_fd)
            self.assertEqual(ctx.exception.errno, errno.EBADF)
        finally:
            if os.path.exists(backing_path):
                os.unlink(backing_path)

    def test_p2_os_memfd_create_enosys_falls_back_cleanly(self):
        layout = self._layout(num_block=8)
        with tempfile.TemporaryDirectory() as shm_dir:
            with patch.dict(
                os.environ,
                {
                    numa.ENV_ENABLE_NUMA_SPREAD: "0",
                    "FLEXKV_CPU_SHARED_MEMFD": "1",
                    "FLEXKV_CPU_POOL_POPULATE_SHMEM": "0",
                },
                clear=False,
            ), patch.object(
                os, "memfd_create",
                side_effect=OSError(errno.ENOSYS, "not implemented"),
                create=True,
            ), patch.object(
                sys, "platform", "linux"
            ), patch.object(
                alloc, "_DEV_SHM_DIR", shm_dir
            ):
                class _EnosysLibc:
                    class _Syscall:
                        restype = None

                        def __call__(self, *args):
                            return -1

                    def __init__(self):
                        self.syscall = self._Syscall()

                with patch.object(ctypes, "CDLL", return_value=_EnosysLibc()):
                    handle = alloc.CPUAllocator.allocate(layout, torch.bfloat16)

                self.assertIsInstance(handle.worker_data, alloc.MemfdTensorHandle)
                self.assertEqual(os.listdir(shm_dir), [])
                del handle
                gc.collect()

            # When /dev/shm also fails with OSError, gracefully fall back to legacy torch.empty.
            with patch.dict(
                os.environ,
                {
                    numa.ENV_ENABLE_NUMA_SPREAD: "0",
                    "FLEXKV_CPU_SHARED_MEMFD": "1",
                    "FLEXKV_CPU_POOL_POPULATE_SHMEM": "0",
                },
                clear=False,
            ), patch.object(
                os, "memfd_create",
                side_effect=OSError(errno.ENOSYS, "not implemented"),
                create=True,
            ), patch.object(
                sys, "platform", "darwin"
            ), patch.object(
                alloc, "_DEV_SHM_DIR", "/nonexistent_dev_shm_dir_xyz"
            ):
                handle_legacy = alloc.CPUAllocator.allocate(layout, torch.bfloat16)
                self.assertIsNone(handle_legacy.worker_data)
                self.assertEqual(handle_legacy.data.numel(), layout.get_total_elements())

    def test_p2_post_finalizer_exception_closes_fd_exactly_once(self):
        layout = self._layout(num_block=32)
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            backing_path = tmp.name
        try:
            os.unlink(backing_path)
            created_fds = []
            closed_fds = []
            orig_close = os.close

            def fake_memfd_create(_name, _flags=0):
                fd = os.open(backing_path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
                created_fds.append(fd)
                return fd

            def tracking_close(fd):
                if fd in created_fds:
                    closed_fds.append(fd)
                return orig_close(fd)

            with patch.dict(
                os.environ,
                {
                    numa.ENV_ENABLE_NUMA_SPREAD: "1",
                    "FLEXKV_CPU_POOL_POPULATE_SHMEM": "0",
                },
                clear=False,
            ), patch.object(
                numa, "get_spread_nodes", return_value=(0, 1)
            ), patch.object(
                numa, "bind_cpu_pool", return_value=True
            ), patch.object(
                numa, "describe_cpu_pool_placement",
                side_effect=RuntimeError("injected diagnostic failure"),
            ), patch.object(
                os, "memfd_create", side_effect=fake_memfd_create, create=True
            ), patch.object(
                os, "close", side_effect=tracking_close
            ), _without_new_shared_fd_cpu():
                handle = alloc.CPUAllocator.allocate(layout, torch.bfloat16)
                gc.collect()

            self.assertIsNone(handle.worker_data)
            self.assertEqual(len(created_fds), 1)
            self.assertEqual(closed_fds, created_fds)
            del handle
            gc.collect()
        finally:
            if os.path.exists(backing_path):
                os.unlink(backing_path)

    def test_memfd_flag_with_numa_spread_and_use_memfd_alias(self):
        layout = self._layout(num_block=32)
        with patch.dict(
            os.environ,
            {
                numa.ENV_ENABLE_NUMA_SPREAD: "1",
                "FLEXKV_CPU_SHARED_MEMFD": "1",
                "FLEXKV_CPU_POOL_POPULATE_SHMEM": "0",
            },
            clear=False,
        ), patch.object(
            numa, "get_spread_nodes", return_value=(0, 1)
        ), patch.object(
            torch.UntypedStorage, "_new_shared_fd_cpu",
            staticmethod(lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unexpected _new_shared_fd_cpu"))),
            create=True,
        ):
            sentinel_tensor = torch.empty(layout.get_total_elements(), dtype=torch.bfloat16)
            sentinel_handle = alloc.MemfdTensorHandle("/proc/1/fd/99", layout.get_total_elements(), torch.bfloat16, 1024)
            with patch.object(
                alloc, "_alloc_memfd_cpu_tensor", return_value=(sentinel_tensor, sentinel_handle)
            ) as mock_alloc:
                handle = alloc.CPUAllocator.allocate(layout, torch.bfloat16)
            mock_alloc.assert_called_once()
            self.assertIs(handle.data, sentinel_tensor)
            self.assertIs(handle.worker_data, sentinel_handle)

        # FLEXKV_CPU_POOL_USE_MEMFD serves as an alias when FLEXKV_CPU_SHARED_MEMFD is unset,
        # and explicit FLEXKV_CPU_SHARED_MEMFD takes precedence.
        with patch.dict(os.environ, {"FLEXKV_CPU_POOL_USE_MEMFD": "1"}, clear=False):
            os.environ.pop("FLEXKV_CPU_SHARED_MEMFD", None)
            self.assertTrue(alloc._shared_memfd_env_enabled())
        with patch.dict(
            os.environ,
            {"FLEXKV_CPU_SHARED_MEMFD": "0", "FLEXKV_CPU_POOL_USE_MEMFD": "1"},
            clear=False,
        ):
            self.assertFalse(alloc._shared_memfd_env_enabled())


if __name__ == "__main__":
    unittest.main()
