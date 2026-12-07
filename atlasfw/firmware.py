"""Boot sequence: detect -> bind -> attach -> agent.

    async with Firmware(cfg, provider) as fw:
        print(fw.inventory.to_dict(), fw.plan.to_dict())
        result = await fw.run_task("survey the field and report any hotspots")

Every boot gets a run directory holding the inventory, the binding plan, the
agent's log, each actuating module's own log, and the simulated pose file.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .agent import Agent, TaskResult
from .agent.stack import StackTools
from .approval import ApprovalGate, Approver
from .config import Config
from .detect import detect_all
from .inventory import HardwareInventory
from .manifest import discover_manifests
from .memory import MemoryStore
from .missionlog import Event, MissionLogger, new_run_id
from .providers import Provider
from .realvehicle import approval_patterns, authorize
from .registry import CATALOG
from .runtime import Binding, BindingPlan, ModuleAttachError, ModulePool, extra_manifests, plan


@dataclass
class BootReport:
    run_id: str
    run_dir: Path
    attached: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "run_dir": str(self.run_dir),
                "attached": self.attached, "failed": self.failed}


def build_plan(cfg: Config, inventory: HardwareInventory, run_dir: Path | None = None,
               run_id: str = "plan", real_vehicle: bool = False) -> tuple[BindingPlan, list[str]]:
    manifests, errors = discover_manifests(*cfg.module_paths())
    extra, extra_errors = extra_manifests(cfg.modules.get("extra") or [], cfg.base_dir)
    names = {m.name for m in manifests}
    manifests += [m for m in extra if m.name not in names]
    run_dir = run_dir or cfg.run_dir() / run_id
    world = cfg.world_path()
    base_env = {
        "ATLASFW_MODE": cfg.mode,
        "ATLASFW_RUN_DIR": str(run_dir),
        "ATLASFW_RUN_ID": run_id,
        "ATLASFW_INVENTORY": json.dumps(inventory.summary_for_agent()),
        "ATLASFW_SIM_POSE": str(run_dir / "sim_pose.json"),
        "ATLASFW_SIM_TIME_SCALE": str(cfg.sim.get("time_scale", 0.0)),
    }
    if world:
        base_env["ATLASFW_SIM_WORLD"] = str(world)
    common = {"disable": cfg.modules.get("disable"), "base_env": base_env,
              "module_env": cfg.modules.get("env") or {}, "envelope_path": str(cfg.envelope_path())}
    enable = list(cfg.modules.get("enable") or [])
    p = plan(inventory, manifests, enable=enable, real_vehicle=real_vehicle, **common)
    p.errors = errors + extra_errors + p.errors
    # Registry adapters are not attached at boot; plan them separately so the
    # agent can enable one later. They obey the same rules and `modules.disable`.
    adapters = {c.module for c in CATALOG if c.status == "adapter"}
    wanted = [m for m in manifests if m.name in adapters and not m.is_actuating]
    planned = {b.instance for b in p.bindings}
    p.optional = [b for b in plan(inventory, wanted, enable=[m.name for m in wanted], **common).bindings
                  if b.instance not in planned]
    return p, p.errors


class Firmware:
    def __init__(self, cfg: Config, provider: Provider | None = None,
                 inventory: HardwareInventory | None = None, run_id: str | None = None,
                 approver: Approver | None = None, real_vehicle: bool = False) -> None:
        self.cfg = cfg
        # The per-run decision to command a real vehicle. A config file alone
        # never sets it (atlasfw/realvehicle.py).
        self.real_vehicle = bool(real_vehicle)
        self.approver = approver
        self.provider = provider
        self.inventory = inventory
        self.run_id = run_id or new_run_id()
        self.run_dir = cfg.run_dir() / self.run_id
        self.plan: BindingPlan | None = None
        self.pool: ModulePool | None = None
        self.agent: Agent | None = None
        self.log: MissionLogger | None = None
        self.report: BootReport | None = None

    async def boot(self) -> BootReport:
        if self.real_vehicle:
            authorize(self.cfg)            # raises RealVehicleError naming every gap
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log = MissionLogger.open(self.run_dir, self.run_id, {
            "role": "firmware", "mode": self.cfg.mode,
            "config": str(self.cfg.source) if self.cfg.source else None,
            "provider": self.provider.describe() if self.provider else None,
            "real_vehicle": self.real_vehicle,
        })
        # A pilot-takeover latch lasts for one firmware run. It survives a
        # vehicle-module restart within the run, but a new run (even one
        # reusing this run id) starts with the firmware allowed to command.
        stale = sorted(self.run_dir.glob("pilot_override.*.json"))
        for f in stale:
            f.unlink(missing_ok=True)
        if stale:
            self.log.emit(Event.NOTE, {"note": "pilot_override_cleared",
                                       "files": [f.name for f in stale]})
        if self.inventory is None:
            self.inventory = detect_all(self.cfg)
        _write_json(self.run_dir / "inventory.json", self.inventory.to_dict())
        self.log.emit(Event.DETECTION, self.inventory.to_dict())

        self.plan, _ = build_plan(self.cfg, self.inventory, self.run_dir, self.run_id,
                                  real_vehicle=self.real_vehicle)
        _write_json(self.run_dir / "plan.json", self.plan.to_dict())
        self.log.emit(Event.BINDING, self.plan.to_dict())

        self.pool = ModulePool(self.log)
        report = BootReport(self.run_id, self.run_dir)
        for b in self.plan.bindings:
            try:
                await self.pool.attach(b.manifest, b.instance, b.env, b.device.id if b.device else None)
                report.attached.append(b.instance)
            except ModuleAttachError as exc:
                report.failed[b.instance] = str(exc)
                self.log.emit(Event.NOTE, {"note": "attach_failed", "module": b.instance, "error": str(exc)})
        self.report = report
        mem = self.cfg.memory_path()
        self.stack = StackTools(self.pool, self.inventory, self.plan.bindings, self.plan.optional,
                                memory=MemoryStore(mem) if mem else None, run_id=self.run_id,
                                runtime_attach=bool(self.cfg.agent.get("runtime_attach", True)))
        patterns = list(self.cfg.raw["approval"].get("require") or [])
        real = self.real_vehicle and any(b.manifest.is_actuating for b in self.plan.bindings)
        if real:
            patterns += approval_patterns(self.plan.bindings)
        if self.provider is not None:
            self.agent = Agent(self.provider, self.pool, self.inventory, self.log,
                               stack=self.stack, real_vehicle=real,
                               approval=ApprovalGate(patterns, self.approver),
                               max_steps=int(self.cfg.agent.get("max_steps", 60)),
                               prompt_addendum=os.environ.get("ATLASFW_PROMPT_ADDENDUM") or None)
        return report

    async def run_task(self, task: str, recover: str = "always") -> TaskResult:
        if self.agent is None:
            raise RuntimeError("no provider configured; cannot run a task")
        result = await self.agent.run(task, recover=recover)
        _write_json(self.run_dir / "result.json", result.to_dict())
        return result

    async def shutdown(self) -> None:
        if self.pool is not None:
            await self.pool.aclose()
        if self.provider is not None:
            await self.provider.aclose()
        if self.log is not None:
            self.log.emit(Event.RUN_END, {})
            self.log.close()

    async def __aenter__(self) -> "Firmware":
        await self.boot()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.shutdown()


def _write_json(path: Path, data: Any) -> None:
    path.write_bytes(json.dumps(data, indent=2, default=str).encode("utf-8"))
