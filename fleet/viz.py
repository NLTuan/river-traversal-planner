"""Plots logged runs.  Usage:  python -m fleet.viz runs/*.json   (writes a .png next to each log)"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fleet.world.fleet_world import VEHICLE_SIZE
from fleet.world.stream import HARBOUR_X, Stream


def plot(path):
    log = json.loads(Path(path).read_text())
    stream, traj = Stream(log["layout"]), np.array(log["trajectory"])
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_facecolor("#cdd9b8")
    ax.fill_between(stream.xs, stream.south[:, 1], stream.north[:, 1], color="#dcecf5")
    ax.axvline(HARBOUR_X, color="green", linestyle="--", linewidth=1)
    for x, y, r in stream.rocks:
        ax.add_patch(plt.Circle((x, y), r, color="0.5"))
    for i in range(traj.shape[1]):
        line, = ax.plot(traj[:, i, 0], traj[:, i, 1], label=f"vehicle_{i}")
        ax.add_patch(plt.Circle(traj[-1, i], VEHICLE_SIZE, color=line.get_color()))
        if f"vehicle_{i}" in log["broken"]:
            ax.plot(*traj[-1, i], "kX", markersize=11)
        for call in log["calls"]:
            target = call.get("targets", {}).get(f"vehicle_{i}")
            if target:
                ax.plot(*target, "+", color=line.get_color(), markersize=9)
    m = log["metrics"]
    ax.set_title(f"{log['variant']} seed {log['seed']}: in harbour={m['arrived']} broken={m['broken']} steps={m['steps']}\n"
                 f"collisions={m['collisions']}  (+ = planner targets, X = broken)")
    ax.set_xlim(-1, 1), ax.set_ylim(-1, 1), ax.set_aspect("equal"), ax.legend(fontsize=8, loc="lower left")
    fig.savefig(Path(path).with_suffix(".png"), dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        plot(p)
