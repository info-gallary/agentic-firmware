"""Human approval: some actions wait for a person, whatever the agent decides.

Two sources, combined:
  * the operator's config   approval: {require: ["payload-drop.release", "*.spray"]}
  * a module's own manifest `approval_required: ["release"]` (SDK:
    `@mod.action(requires_approval=True)`)

The check runs in the firmware process, before the call is sent to the module,
and no tool can change it. With nobody there to ask (a service, a pipe, a
test) the answer is NO.

De-escalation never waits for a person: land, rtl, hold, stop and any tool a
module declares de-escalating are exempt even if a pattern matches them.
"""
from __future__ import annotations

import asyncio
import fnmatch
import sys
from typing import Any, Awaitable, Callable

from .manifest import Manifest
from .safety import DEESCALATING

Approver = Callable[[str, dict[str, Any]], Awaitable[bool]]


class ApprovalGate:
    def __init__(self, patterns: list[str] | None = None, approver: Approver | None = None) -> None:
        self.patterns = [str(p) for p in (patterns or [])]
        self.approver = approver

    def needs(self, manifest: Manifest, instance: str, tool: str) -> bool:
        if tool in DEESCALATING or tool in manifest.deescalating_tools:
            return False
        if tool in manifest.approval_required:
            return True
        # Patterns may name the module or the bound instance ("x", "x-2").
        names = (f"{instance}.{tool}", f"{manifest.name}.{tool}")
        return any(fnmatch.fnmatchcase(n, p) for p in self.patterns for n in names)

    async def ask(self, qualified: str, args: dict[str, Any]) -> tuple[bool, str]:
        if self.approver is None:
            return False, "no operator is available to approve it"
        try:
            ok = await self.approver(qualified, args)
        except Exception as exc:  # a broken prompt is not an approval
            return False, f"approval could not be obtained: {type(exc).__name__}"
        return (True, "approved by the operator") if ok is True else (False, "the operator declined")


def denial(qualified: str, why: str) -> dict[str, Any]:
    return {
        "ok": False, "denied_by": "human_approval", "code": "approval_required",
        "reason": f"{qualified} needs a person's approval: {why}",
        "guidance": "A human decides this action. Do not look for another way to do it; "
                    "continue with the rest of the task and report that approval was not given.",
    }


async def terminal_approver(qualified: str, args: dict[str, Any]) -> bool:
    """Ask at the terminal. Anything but a typed 'yes' is a no."""
    if not sys.stdin or not sys.stdin.isatty():
        return False
    print(f"\n  APPROVAL NEEDED  {qualified}  {args}")
    answer = await asyncio.to_thread(input, "  type 'yes' to allow: ")
    return answer.strip().lower() == "yes"
