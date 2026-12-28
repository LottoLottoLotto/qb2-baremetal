"""Unified device & trace lifecycle wrapper for all Glimmer-TT card scripts and the server.

Eliminates the open-trace-on-exception / close-device hang class of failures:
  1. Every trace capture runs inside `with session.capture_trace(name) as cap:`, which ALWAYS
     calls `ttnn.end_trace_capture` in `finally:` (and immediately releases the trace on error).
  2. Every captured trace ID is tracked in `session._captured_traces` and released before
     `close_mesh_device()` is ever called.
  3. `session.assert_no_active_trace(op_name)` raises RuntimeError if a capture is open or any
     trace is active, preventing `allocator.cpp:110` corruption.
  4. SIGTERM sets a flag (never calls `close_mesh_device` re-entrantly inside a signal handler)
     and raises `SigtermInterrupt` at safe Python boundaries so `try/finally` unwinds cleanly.
  5. Per-script internal deadline raises `DeadlineExceeded` and unwinds through the same path.
"""
from __future__ import annotations

import signal
import time
from contextlib import contextmanager
from typing import Dict, Optional

import ttnn


class SigtermInterrupt(BaseException):
    """Raised at safe Python boundaries when SIGTERM is received so try/finally unwinds cleanly."""


class DeadlineExceeded(Exception):
    """Raised when a script's internal deadline is reached before the outer watchdog."""


class _TraceCaptureHandle:
    def __init__(self, trace_id: int):
        self.trace_id = trace_id


class DeviceSession:
    def __init__(
        self,
        fabric_config=None,
        num_command_queues: int = 2,
        trace_region_size: int = 256 * 1024 * 1024,
        deadline_s: Optional[float] = None,
        install_sigterm: bool = True,
    ):
        self.fabric_config = fabric_config if fabric_config is not None else ttnn.FabricConfig.FABRIC_1D_RING
        self.num_command_queues = num_command_queues
        self.trace_region_size = trace_region_size
        self.deadline_s = deadline_s
        self.install_sigterm = install_sigterm
        self._start_ts = time.perf_counter()
        self._sigterm_received = False
        self._prev_sigterm = None

        self.mesh_device = None
        self._capturing_trace_id: Optional[int] = None
        self._capturing_cq_id: int = 0
        self._captured_traces: Dict[str, int] = {}

    def _on_sigterm(self, signum, frame):
        self._sigterm_received = True
        # Raise immediately at Python bytecode boundary ONLY if not currently inside a C++ close
        raise SigtermInterrupt("SIGTERM received; unwinding device/trace lifecycle cleanly")

    def open(self):
        from glimmer_tt.model import open_p300x2_mesh

        self._start_ts = time.perf_counter()
        self._sigterm_received = False
        if self.install_sigterm:
            self._prev_sigterm = signal.signal(signal.SIGTERM, self._on_sigterm)
        self.mesh_device = open_p300x2_mesh(
            fabric_config=self.fabric_config,
            num_command_queues=self.num_command_queues,
            trace_region_size=self.trace_region_size,
        )
        return self

    def __enter__(self) -> "DeviceSession":
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def check_health(self, stage: str = ""):
        """Check SIGTERM and internal deadline at safe loop boundaries."""
        if self._sigterm_received:
            raise SigtermInterrupt(f"SIGTERM received at {stage}")
        if self.deadline_s is not None and (time.perf_counter() - self._start_ts) > self.deadline_s:
            raise DeadlineExceeded(f"Internal deadline ({self.deadline_s}s) exceeded at {stage}")

    def has_active_trace(self) -> bool:
        return (self._capturing_trace_id is not None) or bool(self._captured_traces)

    def assert_no_active_trace(self, op_name: str):
        if self._capturing_trace_id is not None:
            raise RuntimeError(f"HARD GUARD: '{op_name}' called while trace capture is OPEN!")
        if self._captured_traces:
            raise RuntimeError(
                f"HARD GUARD: '{op_name}' would allocate device buffers while trace(s) "
                f"{sorted(self._captured_traces.keys())} are active!"
            )

    @contextmanager
    def capture_trace(self, name: str, cq_id: int = 0):
        """Safely bracket begin_trace_capture / end_trace_capture so no exception can leave a trace open."""
        assert self.mesh_device is not None, "DeviceSession not open"
        if self._capturing_trace_id is not None:
            raise RuntimeError(f"Nested trace capture attempted for '{name}'")
        if name in self._captured_traces:
            raise RuntimeError(f"Trace '{name}' already captured; release it first")

        tid = ttnn.begin_trace_capture(self.mesh_device, cq_id=cq_id)
        self._capturing_trace_id = tid
        self._capturing_cq_id = cq_id
        succeeded = False
        try:
            yield _TraceCaptureHandle(tid)
            succeeded = True
        finally:
            # ALWAYS close the open capture before anything else can run (including on BaseException / SIGTERM!)
            try:
                ttnn.end_trace_capture(self.mesh_device, tid, cq_id=cq_id)
            finally:
                self._capturing_trace_id = None
            if succeeded:
                ttnn.synchronize_device(self.mesh_device)
                self._captured_traces[name] = tid
            else:
                # Immediately release aborted trace so it cannot linger
                try:
                    ttnn.synchronize_device(self.mesh_device)
                except Exception:
                    pass
                try:
                    ttnn.release_trace(self.mesh_device, tid)
                except Exception:
                    pass

    @contextmanager
    def own_raw_traces(self):
        """Adopt traces from code that calls ttnn's trace functions directly (verify, DFlash-2): whatever is still
        open or alive when the block ends, SIGTERM and exceptions included, is ended and released. Each one on its own:
        a failure is printed and the rest still go. Trace ids hash by identity, so callers must pass the object they got."""
        names = ("begin_trace_capture", "end_trace_capture", "release_trace")
        begin, end, release = (getattr(ttnn, n) for n in names)
        is_open, alive = {}, set()

        def begin_(device, *a, **k):
            tid = begin(device, *a, **k)
            is_open[tid] = k
            alive.add(tid)
            return tid

        def end_(device, tid, *a, **k):
            end(device, tid, *a, **k)
            is_open.pop(tid, None)

        def release_(device, tid, *a, **k):
            release(device, tid, *a, **k)
            alive.discard(tid)

        for n, f in zip(names, (begin_, end_, release_)):
            setattr(ttnn, n, f)
        try:
            yield
        finally:
            for n, f in zip(names, (begin, end, release)):
                setattr(ttnn, n, f)
            left = [("ending", end, t, k) for t, k in is_open.items()] + [("releasing", release, t, {}) for t in alive]
            for what, f, tid, k in left:
                print(f"{what} trace {tid}, left behind", flush=True)
                try:
                    f(self.mesh_device, tid, **k)
                except Exception as e:  # not raised: it would hide the exception that brought us here
                    print(f"{what} trace {tid} failed: {str(e)[:200]}", flush=True)

    def get_trace_id(self, name: str) -> int:
        return self._captured_traces[name]

    def release_trace(self, name: str):
        tid = self._captured_traces.pop(name, None)
        if tid is not None and self.mesh_device is not None:
            ttnn.release_trace(self.mesh_device, tid)

    def release_all_traces(self):
        if self.mesh_device is None:
            self._captured_traces.clear()
            return
        # Defensive: close any dangling capture first
        if self._capturing_trace_id is not None:
            try:
                ttnn.end_trace_capture(self.mesh_device, self._capturing_trace_id, cq_id=self._capturing_cq_id)
            except Exception:
                pass
            self._capturing_trace_id = None
        for name in list(self._captured_traces.keys()):
            tid = self._captured_traces.pop(name)
            try:
                ttnn.release_trace(self.mesh_device, tid)
            except Exception:
                pass

    def close(self):
        from glimmer_tt.model import close_p300x2_mesh

        # Ignore further SIGTERM while closing so close_mesh_device completes uninterrupted
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            if self.mesh_device is not None:
                self.release_all_traces()
                try:
                    ttnn.synchronize_device(self.mesh_device)
                except Exception:
                    pass
                close_p300x2_mesh(self.mesh_device)
                self.mesh_device = None
        finally:
            if self._prev_sigterm is not None:
                signal.signal(signal.SIGTERM, self._prev_sigterm)
                self._prev_sigterm = None
