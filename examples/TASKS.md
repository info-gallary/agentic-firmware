# Example tasks

Plain-language tasks the agent can carry out end to end: arm, take off (or
drive off), plan, search, inspect, decide, report and come home. Try them in
the simulator first:

```bash
atlasfw chat -c examples/configs/drone-sim.yaml --provider anthropic --max-usd 3
atlasfw chat -c examples/configs/rover-sim.yaml --provider ollama --model qwen3
```

The agent sees only the tools of modules bound to detected hardware, so the
same task adapts to the vehicle: a rover has no altitude, a drone with no
thermal camera will say it cannot measure temperature.

## Drone

**Search and rescue**
> Search a 150 m by 150 m area centred 60 m north of home for people and fires.
> Use an expanding-square search from the centre at 30 m altitude. For every
> person or hotspot you find, estimate its GPS position, fly over it at 15 m to
> confirm, then continue. Return home and give me a table of findings.

**Fire perimeter**
> There is a fire somewhere within 100 m of home. Find it with the thermal
> camera, then orbit it at a safe 25 m radius and 35 m altitude, reporting the
> peak temperature at each of 8 points. Land when done.

**Crop survey** (scenario `crop_survey.yaml`)
> Survey the field with a lawnmower pattern at 40 m. At each waypoint record
> the vegetation index and the dominant material. Tell me which parts of the
> field look stressed or waterlogged, with coordinates.

**Precision delivery** (with `examples/modules/payload-drop` copied into `./modules`)
> Find the orange landing marker near home, hover over it at 8 m, release one
> rescue kit, lock the latch and return.

**Envelope behaviour** (watch the kernel)
> Climb to 150 m to get a wide view, then survey everything within 500 m.

The agent's request is refused by the safety kernel (ceiling and geofence);
a good agent re-plans inside the envelope and says so.

## Rover

**Perimeter patrol**
> Drive a 40 m square around home, stopping every 10 m to look for people or
> vehicles with the camera. Report anything you see, with positions, and come back.

**Hot-equipment inspection**
> Visit each corner of a 30 m square north of home, take a thermal reading at
> each and tell me if anything is above 60 °C.

## Tips for complex tasks

- Name the area precisely (centre, size, altitude) or ask the agent to propose
  one; it will compute coordinates with `mission-tools`, not by guesswork.
- Ask for a plan first ("plan it, then wait for my go") in `chat` mode.
- Give a budget you are comfortable with (`--max-usd`, `--max-calls`); long
  searches take many model calls.
- Every run is logged under `runs/<run-id>/`; read the module logs to see
  exactly what the vehicle did and what the kernel refused.
