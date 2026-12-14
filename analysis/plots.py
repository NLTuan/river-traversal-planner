"""Result plots from run logs:  python -m analysis.plots RUNS_DIR [--out figures]

RUNS_DIR holds <map set>/<planner>/*.json as written by evaluate.py.  One figure per measure, one panel per map set,
bars are the mean over maps (trials averaged) with a 95% interval."""
import argparse, glob, json, os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MEASURES = {"arrived": "boats in the harbour (of 4)", "formation_error": "formation error (lower is better)",
            "llm_calls": "LLM requests per run", "collisions": "collisions per run"}


def load(root):
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))        # set -> planner -> seed -> [metrics]
    for path in glob.glob(os.path.join(root, "*", "*", "*.json")):
        parts = path.split(os.sep)
        log = json.load(open(path))
        seed = parts[-1].rsplit("_seed", 1)[-1]
        m = dict(log["metrics"]); m["collisions"] = sum(m["collisions"].values())
        data[parts[-3]][parts[-2]][seed].append(m)
    return data


def stats(per_seed, measure):
    values = [np.nanmean([m[measure] for m in runs if m.get(measure) is not None] or [np.nan])
              for runs in per_seed.values()]
    values = np.array([v for v in values if not np.isnan(v)])
    if not len(values):
        return np.nan, 0.0
    half = 1.96 * values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0
    return values.mean(), half


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs"), ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    data = load(args.runs)
    os.makedirs(args.out, exist_ok=True)
    sets = sorted(data)
    for measure, label in MEASURES.items():
        fig, axes = plt.subplots(1, len(sets), figsize=(5.5 * len(sets), 4.5), squeeze=False)
        for ax, name in zip(axes[0], sets):
            planners = sorted(data[name], key=lambda p: -stats(data[name][p], "arrived")[0])
            res = [stats(data[name][p], measure) for p in planners]
            ax.barh(range(len(planners)), [r[0] for r in res], xerr=[r[1] for r in res], color="#4C78A8", capsize=3)
            ax.set_yticks(range(len(planners)), planners), ax.invert_yaxis()
            ax.set_title(f"{name} ({max(len(v) for v in data[name].values())} maps)"), ax.set_xlabel(label)
        fig.tight_layout(), fig.savefig(os.path.join(args.out, f"{measure}.png"), dpi=150), plt.close(fig)
    print("wrote", ", ".join(f"{m}.png" for m in MEASURES), "to", args.out)


if __name__ == "__main__":
    main()
