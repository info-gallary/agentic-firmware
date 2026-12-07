"""Append-only JSONL mission log.

Every tool call, the model's stated reasoning for it, every safety verdict and
every module attach/detach is recorded. Two logs exist per run on purpose: the
agent's (what the agent believed happened) and each actuating module's own
(what the module actually did). A confused or compromised agent cannot edit the
module's log, so audits read that one.

Records are sequenced and timestamped on the monotonic clock, so a file cut off
by a crash is still analysable and detectably incomplete.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any


class Event:
    RUN_START = "run_start"
    RUN_END = "run_end"
    DETECTION = "detection"
    BINDING = "binding"
    MODULE_ATTACH = "module_attach"
    MODULE_DETACH = "module_detach"
    AGENT_TURN = "agent_turn"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    SAFETY_DECISION = "safety_decision"
    PERCEPTION = "perception"
    TELEMETRY = "telemetry"
    NOTE = "note"


def new_run_id(prefix: str = "run") -> str:
    return f"{prefix}-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"


class MissionLogger:
    """Thread-safe JSONL writer."""

    def __init__(self, path: Path, run_id: str) -> None:
        self.path = path
        self.run_id = run_id
        self._seq = 0
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, "a", encoding="utf-8", newline="\n")

    @classmethod
    def open(cls, run_dir: str | Path, run_id: str, meta: dict[str, Any] | None = None) -> "MissionLogger":
        logger = cls(Path(run_dir) / f"{run_id}.jsonl", run_id)
        logger.emit(Event.RUN_START, meta or {})
        return logger

    def emit(self, event: str, data: dict[str, Any]) -> None:
        with self._lock:
            self._seq += 1
            record = {
                "seq": self._seq,
                "run_id": self.run_id,
                "t_wall": round(time.time(), 3),
                "t_rel_s": round(time.monotonic() - self._t0, 4),
                "event": event,
                **data,
            }
            self._fh.write(json.dumps(record, default=str) + "\n")
            self._fh.flush()

    def tool_call(self, call_id: str, tool: str, args: dict[str, Any], rationale: str = "") -> None:
        self.emit(Event.TOOL_CALL, {"call_id": call_id, "tool": tool, "args": args, "rationale": rationale})

    def tool_result(self, call_id: str, tool: str, result: Any, ok: bool,
                    latency_ms: float, error: str | None = None) -> None:
        self.emit(Event.TOOL_RESULT, {
            "call_id": call_id, "tool": tool, "ok": ok, "result": result,
            "latency_ms": round(latency_ms, 2), "error": error,
        })

    def safety_decision(self, call_id: str, tool: str, verdict: dict[str, Any]) -> None:
        self.emit(Event.SAFETY_DECISION, {"call_id": call_id, "tool": tool, **verdict})

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.close()


def read_log(path: str | Path) -> list[dict[str, Any]]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                break  # a truncated final line marks where the run died
    return out
