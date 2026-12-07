# Benchmarks

Everything reported about the firmware is produced by these scripts; the raw
output is in `results/`.

| script | needs | measures |
|---|---|---|
| `evaluate.py` | nothing (offline) | binding over 128 hardware configurations, tool and kernel latency, 2,000 randomized commands checked against the envelope from reported positions, seven in-flight failures, tool-schema size |
| `sitl.py` | Linux/WSL, PX4 built for `px4_sitl_default`, Gazebo | detection on 9 airframes against PX4's own model files, scripted drone and rover missions, killing the vehicle module mid-air |
| `real_vehicle_sih.py` | as `sitl.py` (SIH needs no Gazebo) | the real-vehicle path treated as real: pre-arm check before and after the operator sets PX4's failsafes, typed approvals, a declined arm, and a pilot taking over a quadrotor (SIH) and a rover (Gazebo) mid-command |
| `llm_tasks.py` | an LLM (a local Ollama model is free) | five tasks judged from ground truth, never from the model's report |
| `llm_truncation.py` | the run directories `llm_tasks.py` left | replies cut off by the output-token cap, per trial |
| `adapters.py` | `atlas-firmware[hf]`, scikit-image, ideally a GPU | Depth Anything V2 and Grounding DINO load time and per-frame latency |
| `gdino_passes.py` | as `adapters.py` | Grounding DINO with one forward pass per label (the transformers pipeline) vs one pass for all labels |

```bash
python benchmarks/evaluate.py
python benchmarks/sitl.py --px4 ~/PX4-Autopilot
python benchmarks/real_vehicle_sih.py --px4 ~/PX4-Autopilot --stages quad,declined
python benchmarks/real_vehicle_sih.py --px4 ~/PX4-Autopilot --stages rover,rover_takeover --rover-model gz_rover_differential
python benchmarks/llm_tasks.py --provider ollama --model qwen3-4b-8k   # see docs/PROVIDERS.md on context size
python benchmarks/llm_truncation.py runs/llm
python benchmarks/adapters.py
python benchmarks/gdino_passes.py
```

### The two LLM runs

`results/llm_run1.json` and `results/llm_run2.json` are the same 25 trials
(same model, prompts, checkers, temperature 0 and 4,096-token cap) before and
after one change to the agent loop. Both are kept; neither replaces the other.

* **Run 1: 14/25.** In 10 trials a reply spent the whole cap thinking and
  stopped before calling a tool, and the loop took that as the model's final
  answer.
* **Run 2: 20/25**, with the retry described in `docs/PROVIDERS.md`. The
  retry never fired: no reply reached the cap (`results/llm_truncation.json`;
  the longest first reply was 3,921 tokens). The same first prompts simply
  produced shorter reasoning in this session, so the difference between the
  runs is the model's run-to-run variation, not the fix. Unit tests in
  `tests/test_firmware_e2e.py` are what exercise the retry.

Run 2 was interrupted twice and resumed with `--resume`. Five attempts made
while the Ollama server was down never reached the model; they are listed
under `infrastructure_failures` and were run again.

The `find-fire` checker requires a `find_hotspots` result. In all ten
`find-fire` runs the model flew over the fire at 30 m, called
`capture_thermal` (hottest pixel 420.47 °C at the image centre), returned and
landed, and never called `find_hotspots`. Six of these runs reported the
temperature and claimed success, so the checker scores them as failed runs
with false claims. The temperatures were real tool output, not invented. We
left the pre-specified checker as it was and report this here instead of
re-scoring.

Numbers depend on the machine; each results file records which one. The
kinematic simulator is a pipeline test, not flight dynamics: the PX4 SITL
results are the ones that say anything about a vehicle.
