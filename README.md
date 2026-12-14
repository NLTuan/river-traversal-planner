# River traversal planner: an LLM fleet going up a stream

Four paddle boats travel in single file up a winding stream to a harbour.  The goal is to get as many boats in as possible:
hard collisions and scraping damage a boat, and a broken boat stays in the stream as a wreck.  An LLM picks a
target point for each boat, a simple controller drives the boats there, and MPE2 holds the world.

The report is in [`report/report.pdf`](report/report.pdf).

## Demos

The clips with their full explanations and prompts are also on one page with play and pause controls, followed by
clips of the other things we tried: open
`docs/index.html` from a clone, or https://nltuan.github.io/river-traversal-planner/ once GitHub Pages is switched on.

Recorded runs replayed side by side at about 3.4x real time, with the same model (Qwen4 `35b-a3b-q4_K_M`) in every LLM
panel.  Each clip is an example picked to show one point; the averages are over 25 maps.  "Best" below means
geometry view + checker + best of 3.

### 1. Naive prompt vs. checked plans
Does handing geometry to code help the same small model?  Here all four boats arrive, against none.
On average: 1.64 vs 0.32 boats.

![Naive LLM planner next to the best variant](docs/media/01_baseline_vs_best.gif)

### 2. Telling the model about its failures is not enough
Is a written warning enough, or does the plan need to be checked?  The warning did not stop the crashes.
On average: 0.44 vs 1.64 boats.

![Warning about known problems next to the best variant](docs/media/02_words_do_not_help.gif)

### 3. Keeping boats apart
Can re-planning one boat at a time stop boats hitting each other?  This is a good case: over 25 maps there are
fewer boat-on-boat hits, but the number of boats arriving is statistically tied.

![Best variant next to the keep-apart variant](docs/media/03_keep_boats_apart.gif)

### 4. A held-out map
Sharper bends and stronger current than the method was developed on.  It carries over here, but on average only
0.66 of 4 boats arrive on held-out maps.

![Naive and best planners on a held-out map](docs/media/04_held_out_success.gif)

### 5. Failure: simple hand-written rules do better
The best LLM variant loses every boat.  A potential-field controller, with no LLM, averages 2.84 boats on held-out maps
against 0.66.  Much of the gap is that the LLM commands every 2.5 s, not every step.

![Best LLM variant next to the potential field controller](docs/media/05_failure.gif)

## Code layout

`run.py` and `evaluate.py` are the entry points.  Library code is in `fleet/`; scripts that turn run logs into the
report and the demo clips are in `analysis/`.

| Path | Role |
|---|---|
| `fleet/world/stream.py` | the procedural stream: banks, rocks, current, `VARIANTS` |
| `fleet/world/fleet_world.py` | boats, motion, collision damage, wrecks, docking, mission text |
| `fleet/world/state.py` | what the planner is told: the chart (banks, rocks, harbour) and each boat's live readings |
| `fleet/world/controller.py` | turns a target point into left and right paddle commands; ignores the current and obstacles |
| `fleet/world/metrics.py` | formation error, near misses and clearances, computed from a run log |
| `fleet/planning/baselines.py` | the naive LLM planner (one DSPy call; not told how boats behave or about the current), the potential-field formation baseline and a hand-coded route follower |
| `fleet/planning/method.py` | the improved LLM planner and the parts that can be switched on for the ablation |
| `fleet/planning/checker.py` | finds colliding or blocked paths in proposed targets, for the model to fix |
| `run.py` | the loop, model settings, variant names (`VARIANT_PARTS`) and run logging |
| `evaluate.py` | runs planners over the same maps and writes the result tables |
| `analysis/rate_sweep.py` | runs the hand-coded planners at several command rates |
| `analysis/report_data.py` | writes every figure and table of the report from the run logs |
| `analysis/damage_analysis.py` | when and why boats are damaged: the damage section's numbers and figures (called by `report_data.py`) |
| `analysis/plots.py`, `fleet/viz.py` | quick charts and plots from run logs |
| `analysis/demo.py` | captioned side-by-side videos and GIFs of logged runs, for presentations -> `demo/` |
| `fleet/view.py` | stream display for live runs, replays and GIFs |
| `interesting_plots/` | extra pictures, such as the map coordinates the model is given, with the scripts that draw them |

## Install and run

```
uv sync
ollama pull qwen4:35b-a3b-q4_K_M     # needs Ollama 0.40.21 or newer
uv run python run.py stream --seed 0                           # LLM baseline; add --headless for no window
uv run python run.py stream --seed 0 --planner potential       # formation + potential field, no LLM
uv run python evaluate.py                                      # all baselines, both variants
uv run python -m fleet.viz runs/*.json
uv run python -m fleet.view runs/stream_qwen4-35b-a3b-q4_K_M_trial0_seed0.json     # replay; add --gif out.gif to save
```

`requirements.txt` pins the versions used for the report (Python 3.12 or newer); cached replies replay with them.
`uv run python -m analysis.demo` rebuilds the presentation clips from `runs/final` (needs `ffmpeg`; no model).

`FLEET_MODEL`, `FLEET_API_BASE` and `FLEET_API_KEY` select another model.  LLM responses are cached in `cache/`, so
repeating a run with the same trial number replays it.  Replies are requested as JSON.

## World

- **Boats:** driven only by a left and a right paddle, each in [-1, 1]: their sum sets forward speed and their
  difference turns the boat.  The planner never sets paddles; it gives points and the controller paddles.
- **Stream:** a sine wave plus a smaller second harmonic, with a width that varies.  Boats start at the west end.
- **Current:** flows downstream along the bends, fastest mid-stream, plus a crosscurrent.  Each seed draws its own
  downstream strength, crosscurrent strength and crosscurrent direction; they stay constant during a run.
- **Damage:** a hit faster than 0.08 units/s does damage (0.35 breaks a boat outright), and grinding against a
  bank or rock does 0.3 per second.  At 1.0 the boat is broken.
- **Arrival:** a boat whose centre reaches x >= 0.75 is safely in the harbour and leaves play.

A run ends when every boat is in the harbour or broken, at 500 steps, or (`stalled`) when no sailing boat has
moved for 100 steps.  The main metric is the number of boats in the harbour.

## Formation and baselines

The mission asks for single file with 0.2 between neighbouring boats' centres.  Formation error is, for each boat and
the one ahead of it, the wrong spacing along the stream combined with the sideways offset between them, averaged over
the sailing boats and over time.  A run in which boats break early is only scored while at least two still sail, so
read it together with the number of arrivals.

- `llm`: the naive baseline.  Every 25 steps, state and mission in, one point per boat out.
- `potential`: hand-coded single file up the charted middle with potential-field avoidance, run every step.  Like the
  naive LLM it does not read the current.  Obstacles ahead push sideways only, to avoid the usual local minimum.
- `potential_current`: the same, also aiming upstream of the current each boat measures.
- `centreline`: an earlier two-lane route follower (not a formation); kept to check that maps are solvable.

## Method and ablation

Every LLM planner uses the same model, controller, command rate and information about the world (no water current).
The variants (`--planner NAME`) change only what the model is told and how it answers; all but `llm` are also told
that the boats move at the same time.

| Name | Facts about commands | History of the last 3 | Reasons first | Second call reviews | Predicts, then compares |
|---|---|---|---|---|---|
| `llm` (baseline) | | | | | |
| `facts` | yes | | | | |
| `history` | | yes | | | |
| `reasoning` | | | yes | | |
| `review` | | | | yes | |
| `predict` | | | | | yes |
| `predict_facts` | yes | | | | yes |
| `problems` | yes, plus known problems | | | | |
| `problems_reasoning` | yes, plus known problems | | yes | | |
| `checker` | | | | code check, up to 2 revisions | |
| `bestof` | | | | code check on 3 plans, best one used, then up to 2 revisions | |
| `geometry` | per-boat view of banks, rocks and teammates | | | | |
| `geometry_checker` | per-boat view of banks, rocks and teammates | | | code check, up to 2 revisions | |
| `problems_checker` | yes, plus known problems | | | code check, up to 2 revisions | |
| `context_reasoning` | yes | yes | yes | | |
| `full` | yes | yes | yes | yes | |
| `geometry_bestof` | per-boat view | | | code check on 3 plans, best one used, up to 2 revisions | |
| `geometry_sequential` | per-boat view | | | code check, up to 2 revisions | one call per boat, lead first, each sees the earlier targets |
| `geometry_bestof_formation`, `geometry_sequential_formation` | as above | | | the check also faults targets not in single file | |
| `geometry_repair` | per-boat view | | | code check; each faulted boat re-planned alone (up to 6 repairs) | pilot |
| `geometry_separate` | per-boat view | | | as `geometry_repair`, and the check also flags boat paths within 0.05 of touching | final |
| `geometry_bestof_separate` | per-boat view | | | as `geometry_separate`, starting from the best of 3 plans | final |
| `cautious`, `cautious_nofacts` | per-boat view (`cautious` also the facts) | | | best of 3 | probe phase: commands every 5 steps until step 25 (pilot) |
| `geometry_bestof5` | per-boat view | | | as `geometry_bestof` with 5 plans | |
| `current`, `geometry_current`, `geometry_bestof_current` | water velocity at each boat's position | | | | |
| `strategy`, `geometry_strategy`, `geometry_bestof_strategy` | a menu of named strategies | | | | |

Names are built from parts in `VARIANT_PARTS` in `run.py`.  The final evaluation covers `llm`, `facts`, `history`, `reasoning`,
`predict`, `problems`, `checker`, `problems_checker`, `geometry`, `bestof`, `geometry_checker`, `geometry_bestof` and
`geometry_sequential`, `geometry_separate` and `geometry_bestof_separate`; the others are development pilots (`stream` seeds 100-119).

With the checker, the attempt with the fewest faults is carried out.  The known problems (`PROBLEMS` in `fleet/planning/method.py`) list failures seen on development maps, without remedies.

`evaluate.py --workers 2` needs `OLLAMA_NUM_PARALLEL=2` on the Ollama server to be any faster (about 1.2x here).

## Reproducing the report

The best variants are `geometry_bestof` and `geometry_bestof_separate` (tied on boats in; the latter has fewer boat-on-boat hits).  Everything below runs on a local Ollama server with `qwen4:35b-a3b-q4_K_M`;
`cache/` holds every LLM response used, so reruns with the same trial numbers replay without the model.

```
# final evaluation: 25 maps x 2 trials x both recipes (resumable; hand-coded planners need no LLM)
uv run python evaluate.py --variants stream stream_test --planners potential potential_current centreline --seeds 25 --out runs/final
uv run python evaluate.py --variants stream stream_test --planners llm geometry_bestof geometry checker --seeds 25 --trials 2 --workers 2 --out runs/final
# ... likewise for the other planners listed above
# development pilots
uv run python evaluate.py --variants stream --planners llm geometry_bestof_formation geometry_sequential --first-seed 100 --seeds 20 --trials 1 --out runs/pilot2
uv run python -m analysis.rate_sweep                  # hand-coded planners at several command rates -> runs/rate_sweep.csv
uv run python -m analysis.report_data                 # all figures and tables -> report/figures, report/tables
```

`report/main.tex` includes those figures and tables; upload `report/` to Overleaf to build it.

## Variants

The seed fixes the whole stream (bends, widths, rocks, crosscurrent).  `stream` is for development.
`stream_test` has sharper bends, tighter narrows and stronger water, and is held out: do not tune on it.
The trial number selects an independent set of cached LLM responses.

**Generating variants.**  Any seed gives a new map: `uv run python run.py stream_test --seed 7`, or `--seeds N --first-seed K` in
`evaluate.py`.  A new recipe is one more entry in `VARIANTS` in `fleet/world/stream.py` (ranges for bend sharpness, width,
rock count and current strength, drawn once per seed); `make_stream(variant, seed)` builds the map and `--variants NAME` selects it.

## Coding assistants

Claude Code (Anthropic) wrote most of the code and the report under our direction; the report's figures and tables are produced by `report_data.py` from the run logs.
