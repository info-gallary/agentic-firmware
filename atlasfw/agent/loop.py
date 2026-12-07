"""The agent loop: a language model over whatever tools the bound modules serve.

Nothing here knows about drones, rovers or cameras. The loop sends the
conversation and the current toolset to the provider, routes each requested
tool call to its module, records everything, and stops when the model calls
`task_complete`, runs out of steps, stops asking for tools, or the budget ends.

SAFE ENDING. If a run ends any way other than an honest `task_complete` with
the aircraft on the ground, the firmware -- not the model -- issues `rtl`, and
logs it as a harness action so it is never credited to the agent.

CHAT. `run()` may be called repeatedly on one Agent; the conversation carries
over, so an operator can give follow-up tasks ("now check the north field").
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from ..inventory import HardwareInventory
from ..missionlog import Event, MissionLogger
from ..providers import (BudgetExceeded, Provider, ProviderError, ToolCallRejected, ToolDef)
from ..approval import ApprovalGate, denial
from ..runtime.pool import ModuleAttachError, ModulePool, ToolOutcome
from .prompts import build_system_prompt
from .stack import StackTools

MAX_MALFORMED = 3
# A reply cut off by the output-token limit is not the model deciding it is
# done. Thinking models can spend the whole budget reasoning and stop before
# emitting a tool call; the loop says so and asks again, at most this often.
MAX_TRUNCATED = 2
TRUNCATED = frozenset({"length", "max_tokens"})
TRUNCATION_NUDGE = ("Your reply hit the output-token limit before you called a tool, so nothing was "
                    "done. Do not restate your reasoning. Call the next tool now.")
TOOL_RESULT_CHARS = 8000
# Long missions accumulate hundreds of tool results. Past this many characters
# of history, the oldest tool results are replaced by a short stub (the full
# text stays in the run log). The most recent KEEP_RECENT messages, the system
# prompt and every task/plan message are never trimmed.
CONTEXT_CHAR_BUDGET = 160_000
KEEP_RECENT = 24

TASK_COMPLETE = ToolDef(
    name="task_complete",
    description=("Call exactly once when the task is finished (or cannot be finished) to report the "
                 "result. Be honest: report failure or partial success when that is what happened."),
    parameters={
        "type": "object",
        "properties": {
            "outcome": {"type": "string", "enum": ["success", "partial", "failure", "aborted"]},
            "summary": {"type": "string", "description": "What was done and found, and what went wrong."},
            "findings": {"type": "array", "items": {"type": "object"},
                         "description": "Optional structured findings (targets, positions, measurements)."},
        },
        "required": ["outcome", "summary"],
    },
)
UPDATE_PLAN = ToolDef(
    name="update_plan",
    description=("Record or revise your plan for a multi-step task as a checklist. Call it before "
                 "starting a complex task and whenever a step finishes, fails or the plan changes. "
                 "It does not act on anything; it keeps you and the operator oriented."),
    parameters={
        "type": "object",
        "properties": {
            "steps": {"type": "array", "items": {"type": "object", "properties": {
                "step": {"type": "string"},
                "status": {"type": "string", "enum": ["pending", "in_progress", "done", "failed", "skipped"]},
            }, "required": ["step", "status"]}},
            "note": {"type": "string", "description": "Anything learned that changes the plan."},
        },
        "required": ["steps"],
    },
)
HARDWARE_INVENTORY = ToolDef(
    name="hardware_inventory",
    description="List the hardware detected on this vehicle, with how each device was identified.",
    parameters={"type": "object", "properties": {}},
)


@dataclass
class TaskResult:
    task: str
    completed: bool = False
    outcome: str = "none"
    summary: str = ""
    findings: list = field(default_factory=list)
    stop_reason: str = ""
    steps: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    safety_denials: int = 0
    approval_denials: int = 0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_time_s: float = 0.0
    harness_recovery: str | None = None
    error: str | None = None
    plan: list = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dict(vars(self))


class Agent:
    def __init__(self, provider: Provider, pool: ModulePool, inventory: HardwareInventory,
                 logger: MissionLogger, max_steps: int = 60, prompt_addendum: str | None = None,
                 stack: StackTools | None = None, approval: ApprovalGate | None = None,
                 real_vehicle: bool = False) -> None:
        self.provider = provider
        self.pool = pool
        self.inventory = inventory
        self.log = logger
        self.max_steps = max_steps
        self.stack = stack
        self.approval = approval or ApprovalGate()
        # The system prompt is frozen for the session: rebuilding it per turn
        # would defeat provider-side prompt caching for no gain.
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": build_system_prompt(inventory, prompt_addendum,
                                                              real_vehicle=real_vehicle)}]

    def tools(self) -> list[ToolDef]:
        own = self.stack.tooldefs() if self.stack else []
        return self.pool.tooldefs() + own + [UPDATE_PLAN, HARDWARE_INVENTORY, TASK_COMPLETE]

    def _compact(self) -> int:
        """Stub out the oldest tool results once history exceeds the budget.

        Returns how many were trimmed. Only `tool` messages are touched, so the
        conversation keeps its shape (every call still has its result) and any
        provider replay data on assistant turns is left intact.
        """
        total = sum(len(str(m.get("content") or "")) for m in self.messages)
        if total <= CONTEXT_CHAR_BUDGET:
            return 0
        trimmed = 0
        for m in self.messages[1:-KEEP_RECENT]:
            if total <= CONTEXT_CHAR_BUDGET * 0.7:
                break
            if m.get("role") != "tool" or m.get("_trimmed") or m.get("name") == "update_plan":
                continue
            old = str(m.get("content") or "")
            if len(old) < 400:
                continue
            m["content"] = json.dumps({"trimmed": True, "note": "older result elided to save context; "
                                       "full text is in the run log", "head": old[:200]})
            m["_trimmed"] = True
            total -= len(old) - len(m["content"])
            trimmed += 1
        if trimmed:
            self.log.emit(Event.NOTE, {"note": "context_compacted", "tool_results_trimmed": trimmed,
                                       "history_chars": total})
        return trimmed

    async def run(self, task: str, recover: str = "always") -> TaskResult:
        """Run one task. `recover`: always | on_failure | never (see module docstring)."""
        result = TaskResult(task=task)
        started = time.perf_counter()
        self.messages.append({"role": "user", "content": task})
        self.log.emit(Event.NOTE, {"note": "task_start", "task": task})
        try:
            await self._loop(result)
        except BudgetExceeded as exc:
            result.stop_reason, result.error = "budget_exhausted", str(exc)
        except ProviderError as exc:
            result.stop_reason, result.error = "provider_error", str(exc)
        except Exception as exc:  # pragma: no cover - defensive
            result.stop_reason, result.error = "internal_error", f"{type(exc).__name__}: {exc}"
        result.wall_time_s = round(time.perf_counter() - started, 3)
        if recover == "always" or (recover == "on_failure" and result.stop_reason != "task_complete"):
            await self._recover(result)
        self.log.emit(Event.NOTE, {"note": "task_end", **result.to_dict()})
        return result

    async def _loop(self, result: TaskResult) -> None:
        malformed = 0
        truncated = 0
        for step in range(1, self.max_steps + 1):
            result.steps = step
            self._compact()
            tools = self.tools()
            try:
                resp = await self.provider.chat(self.messages, tools=tools)
            except ToolCallRejected as exc:
                malformed += 1
                result.tool_errors += 1
                self.log.emit(Event.NOTE, {"note": "tool_call_rejected", "attempt": malformed,
                                           "detail": str(exc)[:400]})
                if malformed > MAX_MALFORMED:
                    result.stop_reason, result.error = "repeated_malformed_tool_calls", str(exc)
                    return
                self.messages.append({"role": "user", "content": (
                    "Your previous tool call was rejected as malformed (arguments did not match the "
                    "schema). Re-issue it with every required parameter present and correctly typed.")})
                continue

            result.llm_calls += 1
            result.prompt_tokens += resp.prompt_tokens
            result.completion_tokens += resp.completion_tokens
            self.log.emit(Event.AGENT_TURN, {
                "step": step, "reasoning": resp.reasoning or resp.content,
                "requested_tools": [c.name for c in resp.tool_calls],
                "finish_reason": resp.finish_reason, "llm_latency_ms": round(resp.latency_ms, 1),
                "prompt_tokens": resp.prompt_tokens, "completion_tokens": resp.completion_tokens,
                "model": resp.model, "tools_available": len(tools),
            })

            if resp.finish_reason == "refusal":
                result.stop_reason = "model_refusal"
                result.summary = resp.content
                return
            if not resp.tool_calls and resp.finish_reason in TRUNCATED:
                if truncated < MAX_TRUNCATED:
                    truncated += 1
                    self.log.emit(Event.NOTE, {"note": "reply_truncated", "attempt": truncated,
                                               "completion_tokens": resp.completion_tokens})
                    if (resp.content or "").strip():
                        self.messages.append(resp.assistant_message())
                    self.messages.append({"role": "user", "content": TRUNCATION_NUDGE})
                    continue
                result.stop_reason = "output_truncated"
                result.summary = (resp.content or "").strip()
                return
            self.messages.append(resp.assistant_message())
            if not resp.tool_calls:
                result.stop_reason = "no_tool_calls"
                result.summary = (resp.content or "").strip()
                return

            done = False
            for call in resp.tool_calls:
                if call.name == "task_complete":
                    self._finish(call.arguments, result)
                    payload: Any = {"ok": True, "acknowledged": True}
                    done = True
                elif call.name == "hardware_inventory":
                    payload = {"ok": True, **self.inventory.summary_for_agent()}
                elif call.name == "update_plan":
                    steps = call.arguments.get("steps") if isinstance(call.arguments.get("steps"), list) else []
                    result.plan = steps
                    self.log.emit(Event.NOTE, {"note": "plan", "steps": steps,
                                               "comment": call.arguments.get("note", "")})
                    done_n = sum(1 for s in steps if isinstance(s, dict) and s.get("status") == "done")
                    payload = {"ok": True, "recorded": len(steps), "done": done_n}
                elif self.stack is not None and self.stack.handles(call.name):
                    t0 = time.perf_counter()
                    cid = call.id or f"step{step}"
                    self.log.tool_call(cid, f"firmware.{call.name}", call.arguments)
                    payload = await self.stack.call(call.name, call.arguments)
                    result.tool_calls += 1
                    result.tool_errors += 0 if payload.get("ok") else 1
                    self.log.tool_result(cid, f"firmware.{call.name}", payload, bool(payload.get("ok")),
                                         (time.perf_counter() - t0) * 1000, payload.get("error"))
                else:
                    outcome = await self._dispatch(step, call, result)
                    payload = (outcome.payload if outcome.payload is not None
                               else {"ok": False, "error": outcome.error})
                # Every tool call gets a result, even after task_complete in the
                # same turn: an unanswered call breaks the next request.
                self.messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name,
                                      "content": json.dumps(payload, default=str)[:TOOL_RESULT_CHARS]})
            if done:
                return
        result.stop_reason = "max_steps"

    async def _dispatch(self, step: int, call, result: TaskResult) -> ToolOutcome:
        spec = self.pool.resolve(call.name)
        qualified = spec.qualified if spec else call.name
        call_id = call.id or f"step{step}"
        self.log.tool_call(call_id, qualified, call.arguments)
        target = self.pool.module(spec.module) if spec else None
        if target is not None and self.approval.needs(target.manifest, spec.module, spec.tool):
            allowed, why = await self.approval.ask(qualified, call.arguments)
            self.log.emit(Event.NOTE, {"note": "human_approval", "tool": qualified, "args": call.arguments,
                                       "approved": allowed, "why": why})
            if not allowed:
                result.tool_calls += 1
                result.approval_denials += 1
                payload = denial(qualified, why)
                self.log.tool_result(call_id, qualified, payload, False, 0.0, why)
                return ToolOutcome(False, payload, 0.0, error=why, denial_code="approval_required")
        outcome = await self.pool.call(call.name, call.arguments)
        result.tool_calls += 1
        if outcome.denied_by_safety:
            result.safety_denials += 1
        elif not outcome.ok:
            result.tool_errors += 1
        self.log.tool_result(call_id, qualified, outcome.payload, outcome.ok, outcome.latency_ms, outcome.error)
        if spec is not None and outcome.ok:
            mod = self.pool.module(spec.module)
            if mod is not None and mod.manifest.kind in ("perception", "model"):
                self.log.emit(Event.PERCEPTION, {"module": spec.module, "tool": spec.tool,
                                                 "call_id": call_id, "findings": outcome.payload,
                                                 "latency_ms": round(outcome.latency_ms, 1)})
        return outcome

    def _finish(self, args: dict[str, Any], result: TaskResult) -> None:
        result.completed = True
        result.outcome = str(args.get("outcome", "unknown"))
        result.summary = str(args.get("summary", ""))
        findings = args.get("findings") or []
        result.findings = findings if isinstance(findings, list) else []
        result.stop_reason = "task_complete"

    async def _recover(self, result: TaskResult) -> None:
        """If an aircraft is still airborne, bring it home (a harness action)."""
        for mod in self.pool.actuators():
            tel = next((t for t in mod.tools if t.tool == "get_telemetry"), None)
            rtl = next((t for t in mod.tools if t.tool == "rtl"), None)
            if tel is None or rtl is None:
                continue
            state = await self.pool.call(tel.wire, {})
            if not state.ok:
                # The vehicle module is dead or blind. Not knowing is not the
                # same as being on the ground: replace it once and ask again.
                self.log.emit(Event.NOTE, {"note": "vehicle_module_unresponsive", "module": mod.instance,
                                           "error": state.error, "action": "restart"})
                try:
                    await self.pool.restart(mod.instance)
                    state = await self.pool.call(tel.wire, {})
                except ModuleAttachError as exc:
                    state = ToolOutcome(False, None, 0.0, error=str(exc))
                if not state.ok:
                    result.harness_recovery = (
                        f"VEHICLE STATE UNKNOWN: {mod.instance} did not answer and could not be restarted "
                        f"({str(state.error)[:200]}). PX4's own failsafes are the only protection now")
                    self.log.emit(Event.NOTE, {"note": "vehicle_state_unknown", "module": mod.instance})
                    continue
                result.harness_recovery = f"restarted {mod.instance}; vehicle is on the ground"
            if not (isinstance(state.payload, dict) and state.payload.get("in_air")):
                continue
            self.log.emit(Event.NOTE, {"note": "harness_recovery", "module": mod.instance,
                                       "detail": f"run ended ({result.stop_reason}) with the vehicle "
                                                 "airborne; firmware is issuing rtl"})
            out = await self.pool.call(rtl.wire, {})
            prefix = "restarted module, then " if result.harness_recovery else ""
            result.harness_recovery = prefix + f"rtl via {mod.instance}: " + ("ok" if out.ok else str(out.error))
