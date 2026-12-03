"""Runs one mission: the planner picks targets every few steps, the controller drives toward them.

Usage:  python run.py [variant] [--seed N] [--trial N] [--planner llm|centreline] [--headless]

The seed fixes the stream; the trial selects an independent set of cached LLM responses.
The model is set with FLEET_MODEL and FLEET_API_BASE (default: qwen3.6:35b-a3b on local Ollama).
Each run is logged to runs/<variant>_<model>_trial<N>_seed<N>.json; plot it with viz.py.
"""
import argparse
import json
import os
import time
from pathlib import Path

import dspy
import numpy as np
from fleet_world import parallel_env, MISSION, FLEET_SIZE
from stream import VARIANTS
from state import fleet_state
from controller import paddles_toward
from planner import naive_planner, centreline_planner

MODEL = os.environ.get("FLEET_MODEL", "openai/qwen3.6:35b-a3b")
API_BASE = os.environ.get("FLEET_API_BASE", "http://localhost:11434/v1")
REPLAN_EVERY = 25              # simulation steps between planner calls
MAX_STEPS = 500
STALL_STEPS = 100              # give up if no sailing boat has moved in this many steps ...
STALL_DISTANCE = 0.02          # ... farther than this from where it is now


def make_lm(trial):
    # Responses are cached, and rollout_id keeps trials independent: rerunning a trial replays it,
    # a new trial number samples afresh.
    return dspy.LM(MODEL, api_base=API_BASE, api_key=os.environ.get("FLEET_API_KEY", "ollama"),
                   temperature=0.7, rollout_id=trial, reasoning_effort="none")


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


def run(variant, planner, seed=0, headless=False):
    env = parallel_env(variant=variant, seed=seed, max_cycles=MAX_STEPS)
    env.reset(seed=seed)
    world, scenario = env.unwrapped.world, env.unwrapped.scenario
    view = None
    if not headless:
        from view import StreamView
        view = StreamView(world.stream.layout)
    step, targets, gave_up = 0, {}, False
    log = {"variant": variant, "seed": seed, "layout": world.stream.layout, "calls": [], "trajectory": [],
           "headings": [], "paddles": [], "damage": []}

    def record():
        log["trajectory"].append([v.state.p_pos.tolist() for v in world.agents])
        log["headings"].append([float(v.heading) for v in world.agents])
        log["damage"].append([round(float(v.damage), 3) for v in world.agents])

    while env.agents:
        record()
        if step % REPLAN_EVERY == 0:
            state, start = fleet_state(world), time.time()
            call = {"step": step, "state": state}
            try:
                answer = planner(mission=MISSION, fleet_state=state).targets
                targets = {name: point for name, point in answer.items() if point is not None}
                call["targets"], call["cached"] = targets, from_cache()
            except Exception as error:      # unusable answer: keep the previous targets and record it
                call["error"] = "%s: %s" % (type(error).__name__, str(error)[:200])
            call["seconds"] = round(time.time() - start, 2)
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
        "failed_calls": sum("error" in c for c in log["calls"]),
    }
    env.close()
    print(log["metrics"])
    return log


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", nargs="?", default="stream", choices=list(VARIANTS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--planner", default="llm", choices=["llm", "centreline"])
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if args.planner == "llm":
        dspy.configure(lm=make_lm(args.trial))
        planner, model = naive_planner, MODEL
    else:
        planner, model = centreline_planner, "centreline"
    result = run(args.variant, planner, seed=args.seed, headless=args.headless)
    result.update(model=model, trial=args.trial)
    tag = model.split("/")[-1].replace(":", "-")      # keep each model's logs apart
    out = Path(__file__).parent / "runs" / f"{args.variant}_{tag}_trial{args.trial}_seed{args.seed}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result))
    print("log:", out)
