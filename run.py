"""Runs one mission: the planner picks targets every few steps, the controller drives toward them.

Usage:  python run.py [variant] [--trial N] [--seed N] [--headless]

The model is set with FLEET_MODEL and FLEET_API_BASE (default: qwen3.5:9b on local Ollama).
Each run is logged to runs/<variant>_trial<N>_seed<N>.json; plot it with viz.py.
"""
import argparse
import json
import os
import time
from pathlib import Path

import dspy
import numpy as np
from fleet_world import parallel_env, VARIANTS
from state import fleet_state
from controller import action_toward
from planner import naive_planner

MODEL = os.environ.get("FLEET_MODEL", "openai/qwen3.5:9b")
API_BASE = os.environ.get("FLEET_API_BASE", "http://localhost:11434/v1")
REPLAN_EVERY = 25              # simulation steps between LLM calls
MAX_STEPS = 500
STALL_STEPS = 100              # give up if no working vessel has moved in this many steps ...
STALL_DISTANCE = 0.02          # ... farther than this from where it is now


def make_lm(trial):
    # Responses are cached, and rollout_id keeps trials independent: rerunning a trial replays it,
    # a new trial number samples afresh.
    return dspy.LM(MODEL, api_base=API_BASE, api_key=os.environ.get("FLEET_API_KEY", "ollama"),
                   temperature=0.7, rollout_id=trial, reasoning_effort="none")


def stalled(trajectory, world):
    if len(trajectory) <= STALL_STEPS:
        return False
    recent = np.array(trajectory[-STALL_STEPS - 1:])
    working = [i for i, v in enumerate(world.agents) if v.name not in world.disabled]
    return np.linalg.norm(recent[:, working] - recent[-1, working], axis=-1).max() < STALL_DISTANCE


def from_cache():
    """ True if the latest LLM answer was replayed from DSPy's cache instead of being computed. """
    history = dspy.settings.lm.history
    return bool(history and not history[-1]["usage"])     # a replayed answer used no tokens


def run(variant, planner, seed=0, headless=False):
    env = parallel_env(variant=variant, max_cycles=MAX_STEPS, render_mode=None if headless else "human")
    env.reset(seed=seed)
    world, scenario = env.unwrapped.world, env.unwrapped.scenario
    step, targets, gave_up = 0, {}, False
    log = {"variant": variant, "seed": seed, "dropout": world.dropout, "calls": [], "trajectory": []}
    while env.agents:
        log["trajectory"].append([v.state.p_pos.tolist() for v in world.agents])
        if step % REPLAN_EVERY == 0:
            state, start = fleet_state(world), time.time()
            call = {"step": step, "state": state}
            try:
                targets = planner(mission=VARIANTS[variant]["mission"], fleet_state=state).targets
                call["targets"], call["cached"] = targets, from_cache()
            except Exception as error:      # unusable answer: keep the previous targets and record it
                call["error"] = "%s: %s" % (type(error).__name__, str(error)[:200])
            call["seconds"] = round(time.time() - start, 2)
            log["calls"].append(call)
            source = "(cached)" if call.get("cached") else "(%.1fs)" % call["seconds"]
            print("step", step, source, call.get("targets", call.get("error")), flush=True)
        # a vehicle the planner forgot simply holds its position
        env.step({v.name: action_toward(v, targets.get(v.name, v.state.p_pos)) for v in world.agents})
        step += 1
        if env.agents and stalled(log["trajectory"], world):
            gave_up = True
            break
    log["trajectory"].append([v.state.p_pos.tolist() for v in world.agents])
    arrived = bool(scenario.is_terminal(world))
    log["metrics"] = {
        "arrived": arrived,
        "stalled": gave_up,
        "success": arrived and sum(world.collisions.values()) == 0,
        "steps": step,
        "collisions": world.collisions,
        "min_separation": round(world.min_separation, 3),
        "llm_calls": len(log["calls"]),
        "failed_calls": sum("error" in c for c in log["calls"]),
    }
    env.close()
    print(log["metrics"])
    return log


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", nargs="?", default="harbour", choices=list(VARIANTS))
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    dspy.configure(lm=make_lm(args.trial))
    result = run(args.variant, naive_planner, seed=args.seed, headless=args.headless)
    result.update(model=MODEL, trial=args.trial)
    out = Path(__file__).parent / "runs" / f"{args.variant}_trial{args.trial}_seed{args.seed}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result))
    print("log:", out)
