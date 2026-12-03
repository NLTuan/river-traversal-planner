# LLM fleet: up the stream

Four paddle boats travel up a winding stream to a harbour.  The goal is to get as many boats in as possible:
hard collisions and scraping damage a boat, and a broken boat stays in the stream as a wreck.  An LLM picks a
target point for each boat, a simple controller drives the boats there, and MPE2 holds the world.

| File | Role |
|---|---|
| `stream.py` | the procedural stream: banks, rocks, current, `VARIANTS` |
| `fleet_world.py` | boats, motion, collision damage, wrecks, docking, mission text |
| `state.py` | what the planner is told: the chart (banks, rocks, harbour) and each boat's live readings |
| `planner.py` | the naive LLM planner (one DSPy call; not told how boats behave or about the current) and a hand-coded route follower that uses no LLM |
| `controller.py` | turns a target point into left and right paddle commands; ignores the current and obstacles |
| `run.py` | the loop, model settings and run logging |
| `viz.py` | plots logged runs |
| `view.py` | stream display for live runs, replays and GIFs |

## Install and run

```
uv sync
ollama pull qwen3.6:35b-a3b
uv run python run.py stream --seed 0                           # LLM baseline; add --headless for no window
uv run python run.py stream --seed 0 --planner centreline      # hand-coded follower, no LLM
uv run python viz.py runs/*.json
uv run python view.py runs/stream_qwen3.6-35b-a3b_trial0_seed0.json     # replay; add --gif out.gif to save
```

`FLEET_MODEL`, `FLEET_API_BASE` and `FLEET_API_KEY` select another model.

## World

- **Boats:** driven only by a left and a right paddle, each in [-1, 1]: their sum sets forward speed and their
  difference turns the boat.  The planner never sets paddles; it gives points and the controller paddles.
- **Stream:** a sine wave plus a smaller second harmonic, with a width that varies.  Boats start at the west end.
- **Current:** flows downstream along the bends, fastest mid-stream, plus a crosscurrent in a random direction.
- **Damage:** a hit faster than 0.08 units/s does damage (0.35 breaks a boat outright), and grinding against a
  bank or rock does 0.3 per second.  At 1.0 the boat is broken.
- **Arrival:** a boat whose centre reaches x >= 0.75 is safely in the harbour and leaves play.

A run ends when every boat is in the harbour or broken, at 500 steps, or (`stalled`) when no sailing boat has
moved for 100 steps.  The main metric is the number of boats in the harbour.

## Variants

The seed fixes the whole stream (bends, widths, rocks, crosscurrent).  `stream` is for development.
`stream_test` has sharper bends, tighter narrows and stronger water, and is held out: do not tune on it.
The trial number selects an independent set of cached LLM responses.

## Coding assistants

Claude Code.
