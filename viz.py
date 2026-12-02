"""Plots logged runs.  Usage:  python viz.py runs/*.json   (writes a .png next to each log)"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fleet_world import VARIANTS, VEHICLE_SIZE


def plot(path):
    log = json.loads(Path(path).read_text())
    variant, traj = VARIANTS[log["variant"]], np.array(log["trajectory"])
    fig, ax = plt.subplots(figsize=(7, 7))
    for x, y, r in variant["obstacles"]:
        ax.add_patch(plt.Circle((x, y), r, color="0.5"))
    if "goal_area" in variant:
        x, y, r = variant["goal_area"]
        ax.add_patch(plt.Circle((x, y), r, color="green", alpha=0.15))
    for i in range(traj.shape[1]):
        line, = ax.plot(traj[:, i, 0], traj[:, i, 1], label=f"vehicle_{i}")
        ax.add_patch(plt.Circle(traj[-1, i], VEHICLE_SIZE, color=line.get_color()))
        for call in log["calls"]:
            target = call.get("targets", {}).get(f"vehicle_{i}")
            if target:
                ax.plot(*target, "+", color=line.get_color(), markersize=9)
    if log["dropout"] and log["dropout"][0] < len(traj):
        step, i = log["dropout"]
        ax.plot(*traj[step - 1, i], "rX", markersize=12, label=f"breakdown (step {step})")
    m = log["metrics"]
    ax.set_title(f"{log['variant']}: success={m['success']} arrived={m['arrived']} stalled={m.get('stalled')} steps={m['steps']}\n"
                 f"collisions={m['collisions']}  (+ = LLM targets)")
    ax.set_xlim(-1, 1), ax.set_ylim(-1, 1), ax.set_aspect("equal"), ax.legend(fontsize=8, loc="lower left")
    fig.savefig(Path(path).with_suffix(".png"), dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        plot(p)
