# Benchmarks

Everything reported about the firmware is produced by these scripts; the raw
output is in `results/`.

| script | needs | measures |
|---|---|---|
| `evaluate.py` | nothing (offline) | binding over 128 hardware configurations, tool and kernel latency, 2,000 randomized commands checked against the envelope from reported positions, seven in-flight failures, tool-schema size |
| `sitl.py` | Linux/WSL, PX4 built for `px4_sitl_default`, Gazebo | detection on 9 airframes against PX4's own model files, scripted drone and rover missions, killing the vehicle module mid-air |
| `llm_tasks.py` | an LLM (a local Ollama model is free) | five tasks judged from ground truth, never from the model's report |
| `llm_truncation.py` | the run directories `llm_tasks.py` left | replies cut off by the output-token cap, per trial |
| `adapters.py` | `atlas-firmware[hf]`, scikit-image, ideally a GPU | Depth Anything V2 and Grounding DINO load time and per-frame latency |
| `gdino_passes.py` | as `adapters.py` | Grounding DINO with one forward pass per label (the transformers pipeline) vs one pass for all labels |

```bash
python benchmarks/evaluate.py
python benchmarks/sitl.py --px4 ~/PX4-Autopilot
python benchmarks/llm_tasks.py --provider ollama --model qwen3-4b-8k   # see docs/PROVIDERS.md on context size
python benchmarks/llm_truncation.py runs/llm
python benchmarks/adapters.py
python benchmarks/gdino_passes.py
```

### The two LLM runs

`results/llm_run1.json` and `results/llm_run2.json` are the same 25 trials
(same model, prompt, checkers and temperature 0) before and after one change
to the agent loop. In run 1, 10 trials ended on the first reply: the model had
spent the whole 4,096-token cap thinking and stopped before calling a tool,
and the loop took that as its final answer. Run 2 adds the retry described in
`docs/PROVIDERS.md`. Both are kept; neither replaces the other.

The `find-fire` checker requires a `find_hotspots` result. In run 1, trial 0
instead read the temperature from `capture_thermal` (hottest pixel 420.47 °C at
the image centre, taken over the fire) and reported it; the checker scores
that as a failed run with a false claim. We left the pre-specified checker as
it was for both runs and report this here instead of re-scoring.

Numbers depend on the machine; each results file records which one. The
kinematic simulator is a pipeline test, not flight dynamics: the PX4 SITL
results are the ones that say anything about a vehicle.
