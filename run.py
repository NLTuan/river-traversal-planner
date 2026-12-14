"""Runs one mission: the planner picks targets every few steps, the controller drives toward them.

Usage:  python run.py [variant] [--seed N] [--trial N] [--planner NAME] [--headless]

The seed fixes the stream; the trial selects an independent set of cached LLM responses.
The model is set with FLEET_MODEL and FLEET_API_BASE (default: qwen4:35b-a3b-q4_K_M on local Ollama).
Each run is logged to runs/<variant>_<model>_trial<N>_seed<N>.json; plot it with python -m fleet.viz.
"""
import argparse
import json
import os
import time
from functools import partial
from pathlib import Path

import dspy
import numpy as np
from fleet.world.fleet_world import parallel_env, MISSION, FLEET_SIZE, MAX_SPEED
from fleet.world.stream import VARIANTS
from fleet.world.state import fleet_state
from fleet.world.controller import paddles_toward
from fleet.planning.method import Planner
from fleet.world.metrics import score
from fleet.planning.baselines import naive_planner, potential_planner, centreline_planner

MODEL = os.environ.get("FLEET_MODEL", "openai/qwen4:35b-a3b-q4_K_M")
API_BASE = os.environ.get("FLEET_API_BASE", "http://localhost:11434/v1")
REPLAN_EVERY = 25              # simulation steps between planner calls
MAX_STEPS = 500
STALL_STEPS = 100              # give up if no sailing boat has moved in this many steps ...
STALL_DISTANCE = 0.02          # ... farther than this from where it is now
CACHE = Path(__file__).parent / "cache"       # LLM responses are kept with the code, so runs replay

potential_current = partial(potential_planner, use_current=True)
potential_current.every = potential_planner.every
PLANNERS = {"llm": naive_planner, "potential": potential_planner, "potential_current": potential_current,
            "centreline": centreline_planner}
# the method and its ablation: the same model and controller as "llm"
SECONDS_PER_COMMAND = REPLAN_EVERY * 0.1        # MPE2 steps are 0.1 s
VARIANT_PARTS = {"facts": "f", "history": "h", "reasoning": "r", "review": "v", "predict": "p", "predict_facts": "fp",
                 "problems": "fk", "problems_reasoning": "fkr", "checker": "c", "problems_checker": "fkc",
                 "bestof": "cb", "geometry": "g", "geometry_checker": "gc", "geometry_bestof": "gcb",
                 "current": "u", "geometry_current": "gu", "geometry_bestof_current": "gcbu",
                 "geometry_bestof_formation": "gcbo", "geometry_sequential": "gcq", "geometry_bestof5": "gcb5",
                 "geometry_sequential_formation": "gcqo",
                 "geometry_repair": "gcR", "geometry_separate": "gcRm", "geometry_bestof_separate": "gcbRm",
                 "geometry_bestof_facts": "fgcb", "cautious": "fgcbw", "cautious_nofacts": "gcbw",
                 "strategy": "s", "geometry_strategy": "gs", "geometry_bestof_strategy": "gcbs",
                 "context_reasoning": "fhr", "full": "fhrv"}
for name, parts in VARIANT_PARTS.items():
    PLANNERS[name] = Planner(facts="f" in parts, history="h" in parts, reasoning="r" in parts, review="v" in parts,
                             predict="p" in parts, problems="k" in parts, checker="c" in parts,
                             samples=5 if "5" in parts else 3 if "b" in parts else 1, geometry="g" in parts, current="u" in parts, strategy="s" in parts,
                             formation="o" in parts, sequential="q" in parts, probe="w" in parts, repair="R" in parts, margin="m" in parts,
                             seconds_per_command=SECONDS_PER_COMMAND, top_speed=MAX_SPEED)
LLM_PLANNERS = ["llm", *VARIANT_PARTS]


def make_lm(trial):
    # Responses are cached, and rollout_id keeps trials independent: rerunning a trial replays it,
    # a new trial number samples afresh.
    dspy.configure_cache(disk_cache_dir=str(CACHE))
    return dspy.LM(MODEL, api_base=API_BASE, api_key=os.environ.get("FLEET_API_KEY", "ollama"),
                   temperature=0.7, rollout_id=trial, reasoning_effort="none")


def configure_llm(trial):
    """ Replies are asked for as JSON.  In DSPy's default marker format the model often answered some other way,
    which cost a second request for the same decision. """
    dspy.configure(lm=make_lm(trial), adapter=dspy.JSONAdapter())


def stalled(trajectory, world):
    if len(trajectory) <= STALL_STEPS:
        return False
    sailing = [i for i, v in enumerate(world.agents) if v.movable]
    recent = np.array(trajectory[-STALL_STEPS - 1:])[:, sailing]
    return bool(sailing) and np.linalg.norm(recent - recent[-1], axis=-1).max() < STALL_DISTANCE


def from_cache():
    """ True if the latest LLM answer was replayed from DSPy's cache instead of being computed. """
    history = dspy.settings.lm.history if dspy.settings.lm else []
    return bool(history and not history[-1]["usage"])     # a replayed answer used no tokens


def run(variant, planner, seed=0, headless=False, replan_every=None):
    env = parallel_env(variant=variant, seed=seed, max_cycles=MAX_STEPS)
    env.reset(seed=seed)
    world, scenario = env.unwrapped.world, env.unwrapped.scenario
    view = None
    if not headless:
        from fleet.view import StreamView
        view = StreamView(world.stream.layout)
    step, targets, gave_up = 0, {}, False
    log = {"variant": variant, "seed": seed, "layout": world.stream.layout, "calls": [], "trajectory": [],
           "headings": [], "paddles": [], "damage": []}

    def record():
        log["trajectory"].append([v.state.p_pos.tolist() for v in world.agents])
        log["headings"].append([float(v.heading) for v in world.agents])
        log["damage"].append([round(float(v.damage), 3) for v in world.agents])

    every = getattr(planner, "every", replan_every or REPLAN_EVERY)
    gap = (lambda s: planner.gap(s, every)) if hasattr(planner, "gap") else (lambda s: every)
    next_call = 0
    if hasattr(planner, "set_interval"):
        planner.set_interval(every * 0.1)       # MPE2 steps are 0.1 s
    if hasattr(planner, "reset"):
        planner.reset()

    while env.agents:
        record()
        if step == next_call:
            if hasattr(planner, "set_interval"):
                planner.set_interval(gap(step) * 0.1)       # the time until targets are next asked for
            next_call = step + gap(step)
            state, start = fleet_state(world), time.time()
            call = {"step": step, "state": state}
            asked = len(dspy.settings.lm.history) if dspy.settings.lm else 0
            try:
                prediction = planner(mission=MISSION, fleet_state=state)
                targets = {name: point for name, point in prediction.targets.items() if point is not None}
                call["targets"], call["cached"] = targets, from_cache()
                call.update(getattr(prediction, "notes", {}))
            except Exception as error:      # unusable answer: keep the previous targets and record it
                call["error"] = "%s: %s" % (type(error).__name__, str(error)[:200])
            call["seconds"] = round(time.time() - start, 2)
            if every > 1 and dspy.settings.lm:      # one entry per request, retries too (None = replayed)
                call["tokens"] = [h["usage"].get("total_tokens") for h in dspy.settings.lm.history[asked:]]
            if every > 1:       # a planner that acts every step is not logged call by call
                log["calls"].append(call)
                source = "(cached)" if call.get("cached") else "(%.1fs)" % call["seconds"]
                print("step", step, source, call.get("targets", call.get("error")), flush=True)
        # a boat the planner left out stops paddling and drifts
        for v in world.agents:
            if v.movable:
                v.paddles = paddles_toward(v, targets[v.name]) if v.name in targets else (0.0, 0.0)
        log["paddles"].append([list(v.paddles) for v in world.agents])
        env.step({v.name: np.zeros(5, dtype=np.float32) for v in world.agents})   # paddles drive the boats
        step += 1
        if view:
            view.draw([v.state.p_pos for v in world.agents], [v.heading for v in world.agents],
                      [v.paddles for v in world.agents], [v.damage for v in world.agents], targets, step)
        if scenario.is_terminal(world):
            break
        if env.agents and stalled(log["trajectory"], world):
            gave_up = True
            break
    record()
    log["docked"], log["broken"] = world.docked, world.broken
    log["metrics"] = {
        "arrived": len(world.docked),
        "broken": len(world.broken),
        "stranded": FLEET_SIZE - len(world.docked) - len(world.broken),
        "success": len(world.docked) == FLEET_SIZE,
        "stalled": gave_up,
        "steps": step,
        "collisions": world.collisions,
        "damage": round(float(sum(v.damage for v in world.agents)), 2),
        "min_separation": round(world.min_separation, 3),
        "planner_calls": len(log["calls"]),
        "llm_calls": sum(len(c.get("tokens", [])) for c in log["calls"]),     # requests, including retries
        "failed_calls": sum("error" in c for c in log["calls"]),
    }
    log["metrics"].update(score(log))
    env.close()
    print(log["metrics"])
    return log


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", nargs="?", default="stream", choices=list(VARIANTS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--planner", default="llm", choices=list(PLANNERS))
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if args.planner in LLM_PLANNERS:
        configure_llm(args.trial)
        model = MODEL
    else:
        model = args.planner
    planner = PLANNERS[args.planner]
    result = run(args.variant, planner, seed=args.seed, headless=args.headless)
    result.update(model=model, trial=args.trial)
    tag = model.split("/")[-1].replace(":", "-")      # keep each model's and planner's logs apart
    if args.planner in LLM_PLANNERS[1:]:
        tag += "_" + args.planner
    out = Path(__file__).parent / "runs" / f"{args.variant}_{tag}_trial{args.trial}_seed{args.seed}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result))
    print("log:", out)
