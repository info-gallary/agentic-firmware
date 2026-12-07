"""Shared plumbing for perception module servers.

Every perception module does the same few things around its model: resolve
its bound device lazily (so a misconfiguration becomes a tool error the agent
can read, not a crash at startup), open the right frame source, stamp every
reply with `device_id` and `simulated`, and turn failures into
`{"ok": false, "code", "error"}`. This class does those once.
"""
from __future__ import annotations

import functools
import time
import traceback
from typing import Any, Callable

from .device import SensorContext, SensorError
from .sources import Frame, FrameSource, open_source


class SensorService:
    def __init__(self, module: str, kind: str, sim_kind: str) -> None:
        self.module = module
        self.kind = kind            # rgb | thermal | cube
        self.sim_kind = sim_kind    # used when no device is bound in sim mode
        self._ctx: SensorContext | None = None
        self._source: FrameSource | None = None

    def context(self) -> SensorContext:
        if self._ctx is None:
            self._ctx = SensorContext.from_env(self.sim_kind)
        return self._ctx

    def source(self) -> FrameSource:
        if self._source is None:
            self._source = open_source(self.context(), self.kind)
        return self._source

    def capture(self) -> Frame:
        return self.source().read()

    def reset(self) -> None:
        """Drop cached context and source (tests; re-binding after config change)."""
        if self._source is not None:
            self._source.close()
        self._ctx = None
        self._source = None

    def base(self, frame: Frame | None = None) -> dict[str, Any]:
        ctx = self.context()
        out: dict[str, Any] = {"ok": True, "module": self.module, **ctx.describe()}
        if frame is not None:
            out.update(frame.describe())
            # A frame can be simulated even if the context is not (e.g. Gazebo).
            out["simulated"] = bool(out["simulated"] or frame.simulated)
            if "hfov_deg" not in out and ctx.details.get("hfov_deg"):
                out["hfov_deg"] = float(ctx.details["hfov_deg"])
        return out

    def fail(self, code: str, error: str) -> dict[str, Any]:
        out: dict[str, Any] = {"ok": False, "module": self.module, "code": code, "error": error}
        try:
            out.update(self.context().describe())
        except SensorError:
            out.update({"device_id": "unbound", "simulated": False})
        return out

    def guarded(self, fn: Callable[..., dict]) -> Callable[..., dict]:
        """Wrap a tool so every failure is a structured reply with a latency."""

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> dict:
            started = time.perf_counter()
            try:
                result = fn(*args, **kwargs)
            except SensorError as exc:
                result = self.fail(exc.code, str(exc))
            except Exception as exc:  # a module must answer, never crash
                result = self.fail("internal_error", f"{type(exc).__name__}: {exc}")
                result["trace_tail"] = traceback.format_exc().splitlines()[-3:]
            result["latency_ms"] = round((time.perf_counter() - started) * 1000.0, 2)
            return result

        return wrapper
