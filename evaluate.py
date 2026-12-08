"""Runs planners over the same maps and tabulates the results.

Usage:  python evaluate.py [--variants V ...] [--planners P ...] [--seeds N] [--first-seed N] [--trials N] [--workers N] [--replan-every N] [--out DIR]

Every planner sees the same maps (N seeds from --first-seed, default 0).  LLM planners are run --trials times per map; the others are
deterministic and run once.  Each run is logged under DIR and an existing log is reused, so an interrupted
evaluation carries on where it stopped.  --workers runs that many missions at once (only faster if the model
server also handles that many requests at once).  After changing the code, use a new DIR (or delete the old one).
Table values are means over maps (trials averaged first) with a 95% confidence interval.
"""
import argparse
import contextlib
import csv
import io
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from run import LLM_PLANNERS, MODEL, PLANNERS, configure_llm, run
from fleet.world.stream import VARIANTS

MEASURES = {
    "arrived": lambda m: m["arrived"],
    "success": lambda m: float(m["success"]),
    "broken": lambda m: m["broken"],
    "stranded": lambda m: m["stranded"],
    "formation_error": lambda m: m["formation_error"],
    "collisions": lambda m: sum(m["collisions"].values()),
    "near_misses": lambda m: m["near_misses"],
    "min_vehicle_gap": lambda m: m["min_vehicle_gap"],
    "min_obstacle_gap": lambda m: m["min_obstacle_gap"],
    "steps": lambda m: m["steps"],
    "arrival_step": lambda m: m["arrival_step"],
    "llm_calls": lambda m: m.get("llm_calls", m["planner_calls"]) if m["planner_calls"] else 0,
    "failed_calls": lambda m: m["failed_calls"],
}


def one_run(path, variant, name, seed, trial, replan_every):
    if path.exists():
        return json.loads(path.read_text())["metrics"]
    if name in LLM_PLANNERS:
        configure_llm(trial)
    with contextlib.redirect_stdout(io.StringIO()):
        log = run(variant, PLANNERS[name], seed=seed, headless=True, replan_every=replan_every)
    log.update(model=MODEL if name in LLM_PLANNERS else name, trial=trial)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(log))
    return log["metrics"]


def interval(values):
    """ Mean and 95% half-width; maps where a measure does not exist (e.g. no boat arrived) are left out. """
    values = [v for v in values if v is not None]
    if not values:
        return float("nan"), float("nan"), 0
    spread = 1.96 * np.std(values, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else float("nan")
    return float(np.mean(values)), float(spread), len(values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--planners", nargs="+", default=["potential", "potential_current", "llm"],
                        choices=list(PLANNERS))
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--replan-every", type=int, default=None, help="steps between LLM commands (default 25)")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "runs" / "eval")
    args = parser.parse_args()
    rows = []
    # separate processes: each has its own planner memory and LLM settings
    pool = ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) if args.workers > 1 else None
    for variant in args.variants:
        for name in args.planners:
            trials = args.trials if name in LLM_PLANNERS else 1
            results = [[] for _ in range(args.seeds)]
            # one whole trial at a time, so a partial evaluation still covers every map
            jobs = [(args.out / variant / name / f"trial{trial}_seed{seed}.json", variant, name, seed, trial,
                     args.replan_every)
                    for trial in range(trials) for seed in range(args.first_seed, args.first_seed + args.seeds)]
            for job, metrics in zip(jobs, (pool.map if pool else map)(one_run, *zip(*jobs))):
                seed, trial = job[3], job[4]
                results[seed - args.first_seed].append(metrics)
                print(variant, name, "trial", trial, "seed", seed, "arrived", metrics["arrived"], flush=True)
            for measure, read in MEASURES.items():
                per_map = []
                for runs in results:
                    values = [read(m) for m in runs if read(m) is not None]
                    per_map.append(np.mean(values) if values else None)
                mean, spread, n = interval(per_map)
                by_trial = [interval([read(r[t]) for r in results])[0] for t in range(trials)]
                rows.append({"variant": variant, "planner": name, "measure": measure, "mean": round(mean, 3),
                             "ci95": round(spread, 3), "maps": n, "trials": trials,
                             "trial_means": " ".join("%.3f" % v for v in by_trial)})
            print("\n%s / %s (%d maps, %d trials)" % (variant, name, args.seeds, trials))
            for row in rows[-len(MEASURES):]:
                print("  %-18s %8.3f +/- %.3f" % (row["measure"], row["mean"], row["ci95"]))
    table = args.out / f"summary_{'-'.join(args.variants)}_{'-'.join(args.planners)}.csv"
    with table.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("table:", table)
