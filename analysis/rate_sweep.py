"""How often the hand-coded potential field is allowed to act, with no LLM:  python -m analysis.rate_sweep [--seeds 25]

The LLM replans every 25 steps; the potential field normally acts every step.  This runs it at the LLM's rate and in
between, on the same seeds, and writes runs/rate_sweep.csv."""
import argparse, contextlib, csv, io
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from run import run, potential_planner
from fleet.planning.baselines import potential_planner as base

RATES = (1, 5, 10, 25)


def make(use_current):
    planner = partial(base, use_current=use_current)       # no .every attribute, so replan_every decides
    return planner


def one(job):
    variant, use_current, seed, every = job
    with contextlib.redirect_stdout(io.StringIO()):
        m = run(variant, make(use_current), seed=seed, headless=True, replan_every=every)["metrics"]
    return job, m["arrived"], m["formation_error"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=25)
    args = ap.parse_args()
    jobs = [(v, c, s, e) for v in ("stream", "stream_test") for c in (False, True) for e in RATES
            for s in range(args.seeds)]
    with ProcessPoolExecutor(12) as pool:
        results = list(pool.map(one, jobs, chunksize=4))
    rows = []
    for v in ("stream", "stream_test"):
        for c in (False, True):
            for e in RATES:
                a = [r[1] for r in results if r[0][:2] == (v, c) and r[0][3] == e]
                half = 1.96 * np.std(a, ddof=1) / np.sqrt(len(a))
                rows.append([v, "potential_current" if c else "potential", e, round(float(np.mean(a)), 2), round(float(half), 2), len(a)])
                print(rows[-1])
    with open("runs/rate_sweep.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["variant", "planner", "replan_every", "arrived", "ci95", "maps"]); w.writerows(rows)
