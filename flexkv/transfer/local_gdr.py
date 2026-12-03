"""Control plane for opt-in same-host GDR. Socket messages never carry KV."""

import json
import os
import select
import socket
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

_PROTOCOL = "flexkv-local-gdr-2"
_TIMEOUT = 30
_owners = set()
_PEER_CLOSED = select.POLLHUP | select.POLLERR | getattr(select, "POLLRDHUP", 0)


class LocalGdrQuarantined(RuntimeError):
    """The transfer session lost its DMA drain guarantee."""


class StopSignal:
    """Crash-safe cross-process stop flag backed by lock-free shared memory.

    Unlike multiprocessing.Event (which uses Condition/Semaphore and deadlocks in
    notify_all() if a waiter process dies mid-wait), setting or polling a raw
    shared byte never blocks on a dead peer.
    """

    def __init__(self, mp_ctx):
        self._flag = mp_ctx.RawValue("b", 0)

    def set(self) -> None:
        self._flag.value = 1

    def is_set(self) -> bool:
        return bool(self._flag.value)

    def wait(self, timeout=None, poll_interval_s: float = 0.01) -> bool:
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        while not self._flag.value:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                time.sleep(min(poll_interval_s, remaining))
            else:
                time.sleep(poll_interval_s)
        return True


def enabled(direction=None):
    mode = os.environ.get("FLEXKV_LOCAL_GDR", "off").strip().lower()
    if mode not in {"off", "h2d", "d2h", "both"}:
        raise ValueError("FLEXKV_LOCAL_GDR must be off, h2d, d2h, or both")
    return mode != "off" if direction is None else mode in {direction, "both"}


def _qp_count():
    count = int(os.environ.get("FLEXKV_GDR_QP_COUNT", "1"))
    if not 1 <= count <= 16:
        raise ValueError("FLEXKV_GDR_QP_COUNT must be 1..16")
    return count


def _dir_qp_count(var_name, qp_count):
    value = int(os.environ.get(var_name, "0"))
    if not 0 <= value <= qp_count:
        raise ValueError(f"{var_name} must be 0 (auto) or 1..{qp_count}")
    return value


def _max_sge():
    value = int(os.environ.get("FLEXKV_GDR_MAX_SGE", "0"))
    if not 0 <= value <= 16:
        raise ValueError("FLEXKV_GDR_MAX_SGE must be 0 (auto) or 1..16")
    return value


def _valid_qpns(values, count):
    return (isinstance(values, list) and len(values) == count
            and all(type(qpn) is int and 0 < qpn <= 0xFFFFFF for qpn in values)
            and len(set(values)) == count)


def _read(stream):
    raw = stream.readline(65537)
    if not raw or len(raw) > 65536 or not raw.endswith(b"\n"):
        raise RuntimeError("Invalid GDR handshake")
    return json.loads(raw)


def _write(stream, message):
    stream.write(json.dumps(message).encode() + b"\n")
    stream.flush()


def _emit_diag(log, msg, *args):
    is_enabled = getattr(log, "is_enabled_for", None) or getattr(log, "isEnabledFor", None)
    if is_enabled is not None and is_enabled(20):
        log.info(msg, *args)
    else:
        log.warning(msg, *args)


class Owner:
    def __init__(self, tensors, local_rank):
        from flexkv import c_ext
        from flexkv.common.debug import flexkv_logger

        self._log = flexkv_logger
        self.tensors = list(tensors)
        self.device = self.tensors[0].device.index
        self.d2h_enabled = enabled("d2h")
        if any(not tensor.is_cuda or tensor.device.index != self.device for tensor in self.tensors):
            raise ValueError("A GDR owner requires views on exactly one local device")
        names = os.environ.get("FLEXKV_GDR_NICS", "").strip()
        nic = ""
        if names:
            choices = [name.strip() for name in names.split(",")]
            if not 0 <= local_rank < len(choices) or not choices[local_rank]:
                raise ValueError("FLEXKV_GDR_NICS must cover every local rank")
            nic = choices[local_rank]
        depth = int(os.environ.get("FLEXKV_GDR_READ_DEPTH", "0"))
        if not hasattr(c_ext, "GdrOwnerEndpoint"):
            raise RuntimeError("Build c_ext with FLEXKV_ENABLE_GDR=1")
        if (enabled("h2d") and c_ext.gdr_uses_mapped_memory
                and os.environ.get("FLEXKV_GDR_EXPERIMENTAL_MAPPED_H2D") != "1"):
            raise RuntimeError("Mapped GDR H2D requires FLEXKV_GDR_EXPERIMENTAL_MAPPED_H2D=1")
        self.qp_count = _qp_count()
        self.endpoint = c_ext.GdrOwnerEndpoint(self.device, nic, depth, self.qp_count)
        if enabled("h2d"):
            c_ext.gdr_device_visible(self.device)
        # Cache the negotiated endpoint once so a link fault during registration
        # cannot leave half of the handles advertising a different endpoint.
        self.fingerprint = self.endpoint.endpoint
        self.views = [self.endpoint.export_tensor(tensor) for tensor in self.tensors]
        self.directory = tempfile.TemporaryDirectory(prefix="flexkv-gdr-", dir="/tmp")
        self.path = os.path.join(self.directory.name, "owner")
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.lock = threading.Lock()
        self.sessions = set()
        self.confirmed_sockets = set()
        self.retiring = False
        self.uncertain = False
        self._profile = os.environ.get("FLEXKV_GDR_PROFILE") == "1"
        try:
            self.listener.bind(self.path)
            self.listener.listen()
            self.listener.settimeout(0.5)
            self.thread = threading.Thread(target=self._listen, daemon=True, name="flexkv-gdr-owner")
            _owners.add(self)
            self.thread.start()
        except BaseException:
            self.listener.close()
            self.directory.cleanup()
            _owners.discard(self)
            raise

    def metadata(self, index):
        remote, length, key = self.views[index]
        return (self.path, self.endpoint.nic, self.fingerprint,
                self.endpoint.read_depth, remote, length, key)

    def _listen(self):
        while not self.retiring:
            try:
                conn, _ = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                if not self.retiring:
                    raise
                break
            thread = threading.Thread(target=self._session, args=(conn,),
                                      daemon=True, name="flexkv-gdr-lease")
            with self.lock:
                if self.retiring or self.uncertain:
                    conn.close()
                    continue
                self.sessions.add(thread)
            try:
                thread.start()
            except BaseException:
                with self.lock:
                    self.sessions.remove(thread)
                conn.close()
                raise

    def _session(self, conn):
        from flexkv import c_ext

        targets = []
        posted_possible = False
        session_reason = "unknown"
        try:
            with conn, conn.makefile("rwb", buffering=0) as stream:
                conn.settimeout(_TIMEOUT)
                request = _read(stream)
                senders = request.get("qpns")
                if (request.get("protocol") != _PROTOCOL or
                        request.get("endpoint") != self.fingerprint or
                        request.get("depth") != self.endpoint.read_depth or
                        not _valid_qpns(senders, self.qp_count)):
                    raise RuntimeError("GDR endpoint handshake mismatch")
                with self.lock:
                    if self.retiring or self.uncertain:
                        raise RuntimeError("GDR owner no longer accepting leases")
                    for sender in senders:
                        targets.append(self.endpoint.accept(sender))
                _write(stream, {"protocol": _PROTOCOL, "qpns": targets})
                if stream.read(1) != b"C":
                    session_reason = "handshake_eof"
                    return
                # The sender can post only after acknowledging connection and
                # receiving its lease confirmation. Treat lost confirmation as unsafe.
                posted_possible = True
                with self.lock:
                    self.confirmed_sockets.add(conn)
                stream.write(b"A")
                stream.flush()
                conn.settimeout(None)
                profile_on = getattr(self, "_profile", False)
                if hasattr(c_ext, "gdr_serve_owner_commands"):
                    drained, r_calls, r_sync_ns, r_total_ns, v_calls, v_sync_ns, v_total_ns = (
                        c_ext.gdr_serve_owner_commands(conn.fileno(), self.device, profile_on)
                    )
                    if not drained:
                        session_reason = "eof"
                        return
                    if profile_on:
                        _emit_diag(
                            self._log,
                            "Local GDR owner profile (device=%s, R_calls=%d, R_sync_ms=%.3f, "
                            "R_total_ms=%.3f, V_calls=%d, V_sync_ms=%.3f, V_total_ms=%.3f)",
                            self.device, r_calls, r_sync_ns / 1e6, r_total_ns / 1e6,
                            v_calls, v_sync_ns / 1e6, v_total_ns / 1e6,
                        )
                    with self.lock:
                        while targets:
                            self.endpoint.release(targets[len(targets) - 1])
                            targets.pop()
                        self.confirmed_sockets.discard(conn)
                    stream.write(b"A")
                    stream.flush()
                    return
                prof = [0, 0, 0, 0, 0, 0]  # r_calls, r_sync_ns, r_total_ns, v_calls, v_sync_ns, v_total_ns
                while True:
                    command = stream.read(1)
                    if command == b"R":
                        if profile_on:
                            import time
                            t0 = time.perf_counter_ns()
                            c_ext.gdr_producer_ready(self.device)
                            t1 = time.perf_counter_ns()
                        else:
                            c_ext.gdr_producer_ready(self.device)
                    elif command == b"V":
                        if profile_on:
                            import time
                            t0 = time.perf_counter_ns()
                            c_ext.gdr_device_visible(self.device)
                            t1 = time.perf_counter_ns()
                        else:
                            c_ext.gdr_device_visible(self.device)
                    elif command == b"D":
                        if profile_on:
                            _emit_diag(
                                self._log,
                                "Local GDR owner profile (device=%s, R_calls=%d, R_sync_ms=%.3f, "
                                "R_total_ms=%.3f, V_calls=%d, V_sync_ms=%.3f, V_total_ms=%.3f)",
                                self.device, prof[0], prof[1] / 1e6, prof[2] / 1e6,
                                prof[3], prof[4] / 1e6, prof[5] / 1e6,
                            )
                        with self.lock:
                            while targets:
                                self.endpoint.release(targets[len(targets) - 1])
                                targets.pop()
                            self.confirmed_sockets.discard(conn)
                        stream.write(b"A")
                        stream.flush()
                        return
                    else:
                        session_reason = "eof" if not command else f"bad_cmd:{command!r}"
                        return
                    stream.write(b"A")
                    stream.flush()
                    if profile_on:
                        t2 = time.perf_counter_ns()
                        base = 0 if command == b"R" else 3
                        prof[base] += 1
                        prof[base + 1] += t1 - t0
                        prof[base + 2] += t2 - t0
        except Exception as exc:
            session_reason = f"exc:{type(exc).__name__}:{exc}"
            self._log.error("Local GDR owner session failed: %s", exc)
        finally:
            with self.lock:
                self.confirmed_sockets.discard(conn)
                if targets:
                    if posted_possible:
                        # A dropped connection does not revoke DMA. Retain the
                        # original allocation and its target until isolation.
                        self.uncertain = True
                        self._log.error(
                            "Local GDR Owner lease lost; allocation retained "
                            "(device=%s pid=%s reason=%s)",
                            self.device, os.getpid(), session_reason,
                        )
                    else:
                        for target in targets:
                            try:
                                self.endpoint.release(target)
                            except Exception:
                                self.uncertain = True
                self.sessions.discard(threading.current_thread())

    def check_healthy(self):
        """Observe a lost sender even while its Owner command is in a CUDA call."""
        with self.lock:
            if not self.uncertain and self.confirmed_sockets:
                poller = select.poll()
                for conn in self.confirmed_sockets:
                    fd = conn.fileno()
                    if fd < 0:
                        self.uncertain = True
                        break
                    poller.register(fd, _PEER_CLOSED)
                if poller.poll(0):
                    self.uncertain = True
            if self.uncertain:
                raise LocalGdrQuarantined("Local GDR Owner lost a confirmed Worker lease")

    def retire(self):
        with self.lock:
            if self.retiring:
                return
            self.retiring = True
        threading.Thread(target=self._retire, daemon=True,
                         name="flexkv-gdr-retire").start()

    def _retire(self):
        self.thread.join()
        self.listener.close()
        with self.lock:
            sessions = list(self.sessions)
        for session in sessions:
            session.join()
        with self.lock:
            if self.uncertain:
                return
            self.endpoint = None
            self.tensors.clear()
        self.directory.cleanup()
        _owners.discard(self)


def export_views(client, pairs):
    pairs = list(pairs)
    if not pairs:
        return
    owner = Owner((tensor for tensor, _ in pairs), client.intra_client_id)
    client._local_gdr_owner = owner
    for index, (_, handle) in enumerate(pairs):
        handle.local_gdr_view = owner.metadata(index)


def import_views(handles, tensors):
    for handle, tensor in zip(handles, tensors, strict=True):
        tensor._flexkv_gdr_view = getattr(handle, "local_gdr_view", None)


def _host_reg_parallel_workers(num_ranks: int) -> int:
    raw = os.environ.get("FLEXKV_GDR_PARALLEL_HOST_REG", "1").strip()
    if raw == "":
        raw = "1"
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"FLEXKV_GDR_PARALLEL_HOST_REG must be a non-negative integer, got {raw!r}"
        ) from exc
    if val < 0:
        raise ValueError(
            f"FLEXKV_GDR_PARALLEL_HOST_REG must be >= 0, got {val}"
        )
    if num_ranks <= 1 or val == 0:
        return 1
    limit = 8 if val == 1 else val
    return max(1, min(num_ranks, limit))


def attach_routes(group, devices, tensors, host_tensors):
    from flexkv import c_ext
    from flexkv.common.debug import flexkv_logger

    leases = []
    confirmed = []
    qp_count = _qp_count()
    h2d_qp_count = _dir_qp_count("FLEXKV_GDR_H2D_QP_COUNT", qp_count)
    d2h_qp_count = _dir_qp_count("FLEXKV_GDR_D2H_QP_COUNT", qp_count)
    max_sge = _max_sge()
    readbacks = int(os.environ.get("FLEXKV_GDR_READBACKS", "0"))
    if not 0 <= readbacks <= 16:
        raise ValueError("FLEXKV_GDR_READBACKS must be 0 (auto) or 1..16")
    device_list = list(devices)
    host_list = list(host_tensors)
    t_total = time.monotonic()
    num_ranks = len(device_list)
    reg_workers = _host_reg_parallel_workers(num_ranks) if host_list else 1
    try:
        # Phase 1 (serial): validate GPU views and construct per-rank GdrSender.
        pending_ranks = []
        for rank, device in enumerate(device_list):
            views = {}
            identity = None
            for tensor in tensors:
                if tensor.device.index != device:
                    continue
                meta = getattr(tensor, "_flexkv_gdr_view", None)
                if meta is None:
                    raise RuntimeError(f"GDR: GPU {device} has a view without an Owner")
                path, nic, fingerprint, depth, remote, length, key = meta
                if length != tensor.numel() * tensor.element_size():
                    raise ValueError("GDR: device view size changed across import")
                if identity is None:
                    identity = (path, nic, fingerprint, depth)
                elif identity != (path, nic, fingerprint, depth):
                    raise ValueError("GDR: inconsistent Owner identity")
                views[(tensor.data_ptr(), length, remote, key)] = None
            if identity is None:
                raise RuntimeError(f"GDR: GPU {device} has no Owner views")
            path, nic, fingerprint, depth = identity
            sender = c_ext.GdrSender(
                device, nic, fingerprint, depth, readbacks, qp_count,
                h2d_qp_count, d2h_qp_count, max_sge,
            )
            eff_h2d_qps = getattr(sender, "h2d_qp_count", qp_count)
            eff_d2h_qps = getattr(sender, "d2h_qp_count", qp_count)
            eff_w_sge = getattr(sender, "write_sge_limit", 1)
            eff_r_sge = getattr(sender, "read_sge_limit", 1)
            eff_wr_api = int(bool(getattr(sender, "uses_wr_api", False)))
            pending_ranks.append((
                rank, device, path, nic, fingerprint, depth, views, sender,
                eff_h2d_qps, eff_d2h_qps, eff_w_sge, eff_r_sge, eff_wr_api,
            ))

        # Phase 2 (parallelizable): register host MRs on independent per-rank PDs.
        def _register_rank_hosts(sender_obj):
            t_reg = time.monotonic()
            for host in host_list:
                sender_obj.register_host(host)
            return time.monotonic() - t_reg

        t_reg_wall = time.monotonic()
        if reg_workers > 1 and pending_ranks:
            host_reg_times = [0.0] * len(pending_ranks)
            with ThreadPoolExecutor(max_workers=reg_workers) as pool:
                futures = [
                    pool.submit(_register_rank_hosts, item[7])
                    for item in pending_ranks
                ]
                try:
                    for idx, fut in enumerate(futures):
                        host_reg_times[idx] = fut.result()
                except BaseException:
                    for fut in futures:
                        fut.cancel()
                    raise
        else:
            host_reg_times = [_register_rank_hosts(item[7]) for item in pending_ranks]
        host_reg_wall_s = time.monotonic() - t_reg_wall if host_list else 0.0
        host_reg_sum_s = sum(host_reg_times)

        # Phase 3 (serial): owner UNIX socket handshake, QP connect, and route install.
        for idx, (
            rank, device, path, nic, fingerprint, depth, views, sender,
            eff_h2d_qps, eff_d2h_qps, eff_w_sge, eff_r_sge, eff_wr_api,
        ) in enumerate(pending_ranks):
            host_reg_s = host_reg_times[idx]
            conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            leases.append(conn)
            conn.settimeout(_TIMEOUT)
            conn.connect(path)
            with conn.makefile("rwb") as stream:
                _write(stream, {"protocol": _PROTOCOL, "endpoint": fingerprint,
                                "depth": depth, "qpns": sender.qpns})
                reply = _read(stream)
                targets = reply.get("qpns")
                if reply.get("protocol") != _PROTOCOL or not _valid_qpns(targets, qp_count):
                    raise RuntimeError("GDR: Owner QP handshake mismatch")
                sender.connect(targets, list(views))
            group.install_gdr_route(rank, sender, conn.fileno())
            conn.sendall(b"C")
            if conn.recv(1) != b"A":
                raise RuntimeError("GDR: Owner did not confirm the lease")
            confirmed.append(conn)
            diag_requested = (
                os.environ.get("FLEXKV_GDR_LOG_COUNTERS") == "1"
                or os.environ.get("FLEXKV_GDR_PROFILE") == "1"
            )
            emit = (lambda m, *a: _emit_diag(flexkv_logger, m, *a)) if diag_requested else flexkv_logger.info
            emit(
                "Local GDR route ready: rank=%s device=%s nic=%s qps=%s(h2d=%s,d2h=%s) "
                "read_depth=%s sge=(w=%s,r=%s) wr_api=%s host_reg=%.2fs",
                rank, device, nic, qp_count, eff_h2d_qps, eff_d2h_qps,
                depth, eff_w_sge, eff_r_sge, eff_wr_api, host_reg_s,
            )
        flexkv_logger.info(
            "Local GDR routes attached: ranks=%d hosts=%d host_reg=%.2fs "
            "host_reg_sum=%.2fs parallel=%d total=%.2fs",
            num_ranks, len(host_list), host_reg_wall_s,
            host_reg_sum_s, reg_workers, time.monotonic() - t_total,
        )
    except BaseException:
        try:
            close_routes(group, confirmed)
        finally:
            for conn in leases:
                conn.close()
        raise
    return leases


def close_routes(group, leases):
    """Destroy the drained sender QPs before acknowledging Owner retirement."""
    group.close_gdr()
    error = None
    for conn in leases:
        try:
            conn.sendall(b"D")
            if conn.recv(1) != b"A":
                raise RuntimeError("GDR: missing Owner drain acknowledgement")
        except Exception as exc:
            if error is None:
                error = exc
        finally:
            conn.close()
    if error is not None:
        raise error


def quarantine(leases):
    # SHUT_RDWR also wakes the owner for descriptors duplicated into c_ext.
    for conn in leases:
        try:
            conn.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
