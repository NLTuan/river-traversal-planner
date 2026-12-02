# LLM fleet: harbour mission

An LLM picks a target point for each vessel, a simple controller drives the vessels there, and MPE2
simulates and draws the result.  Only the naive baseline planner exists so far.

| File | Role |
|---|---|
| `fleet_world.py` | the world: vehicles, solid obstacles, boundary, breakdown event, contact counts, `VARIANTS` |
| `state.py` | what the LLM is told: the chart (all obstacles), vessel positions, breakdowns once they happen |
| `planner.py` | the naive LLM planner, a single DSPy call (unchanged from the starter) |
| `controller.py` | turns a target point into a motor command, no avoidance (unchanged from the starter) |
| `run.py` | the loop, model settings and run logging |
| `viz.py` | plots logged runs |

## Install and run

```
uv sync
ollama pull qwen3.5:9b
uv run python run.py harbour --trial 0 --seed 0      # add --headless for no window
uv run python viz.py runs/*.json
```

`FLEET_MODEL`, `FLEET_API_BASE` and `FLEET_API_KEY` select another model.

## Variants

`harbour` is for development.  `archipelago` is held out for testing: do not tune on it.  `channel` and
`islands` are the starter's layouts.  The seed sets which vessel breaks down and when; the trial number
selects an independent set of cached LLM responses.

A run succeeds when every working vessel is in the goal area and there were no collisions.  A run ends
early, marked `stalled`, if no working vessel has moved for 100 steps.  The console marks answers
replayed from the cache as `(cached)`.

## Coding assistants

Claude Code.
