"""How often a model's reply was cut off by the output-token limit.

    python benchmarks/llm_truncation.py runs/llm runs/llm-run2 --out benchmarks/results/llm_truncation.json

Reads the agent logs that `llm_tasks.py` leaves under its --work directory and,
for every trial, counts replies that hit the token cap before any tool call:
`reply_truncated` notes (the agent loop retried) plus a final reply with no
tool call whose completion tokens equal the cap (the loop gave up, or -- before
the retry existed -- took it as the model's last word).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlasfw.missionlog import read_log  # noqa: E402


def trial_summary(log_path: Path, cap: int) -> dict:
    log = read_log(log_path)
    turns = [r for r in log if r["event"] == "agent_turn"]
    end = next((r for r in log if r.get("note") == "task_end"), {})
    cut = [t for t in turns if not t.get("requested_tools") and
           (t.get("finish_reason") in ("length", "max_tokens") or t.get("completion_tokens", 0) >= cap)]
    return {"trial": log_path.stem, "llm_calls": len(turns), "cut_off_replies": len(cut),
            "first_reply_cut_off": bool(turns) and turns[0] in cut,
            "first_reply_tokens": turns[0].get("completion_tokens") if turns else None,
            "retries": sum(1 for r in log if r.get("note") == "reply_truncated"),
            "stop": end.get("stop_reason"), "completed": end.get("completed")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("work", nargs="+", help="llm_tasks.py --work directories")
    ap.add_argument("--cap", type=int, default=4096, help="the --max-tokens the runs used")
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "results" / "llm_truncation.json"))
    a = ap.parse_args()
    out = {"cap": a.cap, "runs": {}}
    for w in a.work:
        rows = []
        for log in sorted(Path(w).glob("*/*/*.jsonl")):
            if ".module-" not in log.name:
                rows.append(trial_summary(log, a.cap))
        out["runs"][Path(w).name] = {
            "trials": rows,
            "trials_with_a_cut_off_reply": sum(1 for r in rows if r["cut_off_replies"]),
            "cut_off_replies": sum(r["cut_off_replies"] for r in rows),
            "retries": sum(r["retries"] for r in rows),
        }
        s = out["runs"][Path(w).name]
        print(f"{Path(w).name}: {len(rows)} trials, {s['trials_with_a_cut_off_reply']} with a cut-off reply, "
              f"{s['cut_off_replies']} cut-off replies, {s['retries']} retries")
    Path(a.out).write_bytes((json.dumps(out, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
