"""End-to-end: detect -> bind -> real MCP module processes -> agent loop.

A ScriptedProvider stands in for the language model, so these run offline with
no key and no spend, through exactly the code path a real model uses.
"""
from __future__ import annotations

import asyncio
import json

from atlasfw.config import Config
from atlasfw.demo import lawnmower, survey_policy
from atlasfw.firmware import Firmware
from atlasfw.missionlog import read_log
from atlasfw.providers import ScriptedProvider, respond_with_text, respond_with_tool
from atlasfw.providers.base import ChatResponse

QUIET = {"mavlink": False, "usb": False, "gazebo": False, "compute": False}


def _cfg(tmp_path, **sim):
    return Config.load(None, {"detect": QUIET, "run_dir": str(tmp_path / "runs"),
                              "sim": {"sensors": [], **sim}})


def test_scripted_agent_meets_kernel_and_harness_recovers(tmp_path):
    script = [
        respond_with_tool("px4_multicopter__get_telemetry"),
        respond_with_tool("px4_multicopter__arm"),
        respond_with_tool("px4_multicopter__takeoff", {"altitude_m": 150}),   # over the 60 m ceiling
        respond_with_tool("px4_multicopter__takeoff", {"altitude_m": 20}),
        respond_with_tool("hardware_inventory"),
        respond_with_text("I will stop here."),                               # no task_complete, airborne
    ]
    provider = ScriptedProvider(script)

    async def go():
        async with Firmware(_cfg(tmp_path), provider) as fw:
            assert fw.report.attached == ["px4-multicopter", "mission-tools"], fw.report.failed
            result = await fw.run_task("take off")
            return fw, result
    fw, result = asyncio.run(go())

    assert result.safety_denials == 1 and result.tool_calls == 4
    assert result.stop_reason == "no_tool_calls" and not result.completed
    assert result.harness_recovery == "rtl via px4-multicopter: ok"
    # The model saw the refusal as a normal tool result.
    denial = next(m for m in provider.requests[3]["messages"] if m.get("role") == "tool"
                  and "safety_kernel" in m["content"])
    assert json.loads(denial["content"])["code"] == "alt_max_exceeded"
    # Tools were discovered live from the module process.
    names = {t.name for t in provider.requests[0]["tools"]}
    assert {"px4_multicopter__goto", "px4_multicopter__rtl", "task_complete", "hardware_inventory"} <= names

    run = fw.run_dir
    assert json.loads((run / "inventory.json").read_text())["vehicle_class"] == "multirotor"
    agent_log = read_log(run / f"{fw.run_id}.jsonl")
    assert any(r["event"] == "module_attach" and r["module"] == "px4-multicopter" for r in agent_log)
    assert any(r.get("note") == "harness_recovery" for r in agent_log)
    module_log = read_log(next(run.glob("*.module-px4-multicopter.jsonl")))
    verdicts = [r for r in module_log if r["event"] == "safety_decision"]
    assert [v["allowed"] for v in verdicts if v["tool"] == "takeoff"] == [False, True]


def test_demo_survey_rover(tmp_path):
    cfg = _cfg(tmp_path, vehicle="rover")
    wps = lawnmower(47.397742, 8.545594, 60, 60, 30)
    provider = ScriptedProvider(survey_policy(wps))

    async def go():
        async with Firmware(cfg, provider) as fw:
            assert fw.report.attached == ["px4-rover", "mission-tools"]
            return await fw.run_task("survey")
    result = asyncio.run(go())
    assert result.completed and result.outcome == "success", result
    assert result.tool_calls == 1 + 1 + len(wps) + 1 and result.tool_errors == 0
    assert result.harness_recovery is None


def _cut_off():
    """A thinking model that spent the whole output budget reasoning."""
    return ChatResponse(content="", finish_reason="length", model="scripted", completion_tokens=4096)


def test_truncated_reply_is_retried_not_taken_as_final(tmp_path):
    provider = ScriptedProvider([
        _cut_off(),
        respond_with_tool("px4_multicopter__get_telemetry"),
        respond_with_tool("task_complete", {"outcome": "success", "summary": "ok"}),
    ])

    async def go():
        async with Firmware(_cfg(tmp_path), provider) as fw:
            return fw, await fw.run_task("report telemetry")
    fw, result = asyncio.run(go())

    assert result.stop_reason == "task_complete" and result.llm_calls == 3
    second = provider.requests[1]["messages"]
    assert second[-1]["role"] == "user" and "output-token limit" in second[-1]["content"]
    assert not any(m.get("role") == "assistant" for m in second)     # the empty cut-off turn is not replayed
    assert any(r.get("note") == "reply_truncated" for r in read_log(fw.run_dir / f"{fw.run_id}.jsonl"))


def test_repeated_truncation_stops_with_its_own_reason(tmp_path):
    provider = ScriptedProvider([_cut_off(), _cut_off(), _cut_off(), respond_with_text("unreached")])

    async def go():
        async with Firmware(_cfg(tmp_path), provider) as fw:
            return await fw.run_task("report telemetry")
    result = asyncio.run(go())

    assert result.stop_reason == "output_truncated" and result.llm_calls == 3 and not result.completed
