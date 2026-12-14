""" What the model is told about the map.  Run from the project root:  uv run python -m interesting_plots.model_view """
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fleet.world.fleet_world import parallel_env
from fleet.world.state import fleet_state

fig, axes = plt.subplots(2, 1, figsize=(16, 17))
for ax, (variant, title) in zip(axes, [("stream", "Development map"), ("stream_test", "Held-out map")]):
    env = parallel_env(variant=variant, seed=0); env.reset(seed=0)
    world = env.unwrapped.world
    s = fleet_state(world)
    xs = [p["x"] for p in s["banks"]]
    fine = np.linspace(-1, 1, 800)
    for side, sign, up in (("north", 1, 1), ("south", -1, -1)):
        ys = [p[side + "_y"] for p in s["banks"]]
        ax.plot(fine, world.stream.centre(fine) + sign * world.stream.half_height(fine), "--", color="#999",
                lw=1.2, label="real bank (not shown to the model)" if side == "north" else None)
        ax.plot(xs, ys, "o-", color="#8a5a1c", ms=6, lw=1.8, label="bank points sent to the model" if side == "north" else None)
        for i, (x, y) in enumerate(zip(xs, ys)):
            off = 9 if i % 2 == 0 else 22
            if i == len(xs) - 2: off = 34
            ax.annotate("(%.2f, %.2f)" % (x, y), (x, y), xytext=(0, up * off), textcoords="offset points",
                        ha="center", va="bottom" if up > 0 else "top", fontsize=8, color="#5a3a10")
    for r in s["rocks"]:
        ax.add_patch(plt.Circle(r["at"], r["radius"], color="#555"))
        ax.annotate("rock (%.2f, %.2f)\nr %.2f" % (*r["at"], r["radius"]), r["at"], xytext=(14, 0),
                    textcoords="offset points", va="center", fontsize=9)
    for name, b in s["vehicles"].items():
        ax.add_patch(plt.Circle(b["position"], s["vehicle_radius"], color="#2a6fdb", alpha=.8))
        ax.annotate(name[-1], b["position"], color="white", ha="center", va="center", fontsize=9, weight="bold")
    ax.axvline(s["harbour_starts_at_x"], color="#2a8f4a", lw=1.5, ls=":")
    ax.annotate("harbour x >= %.2f" % s["harbour_starts_at_x"], (s["harbour_starts_at_x"], 0.02),
                xycoords=("data", "axes fraction"), xytext=(5, 0), textcoords="offset points", color="#2a8f4a")
    ax.set_title("%s (%s, seed 0): what the model is told at the first command" % (title, variant), fontsize=13)
    ax.set_aspect("equal"); ax.set_xlim(-1.1, 1.1); ax.margins(y=0.14); ax.grid(alpha=.25)
    ax.set_xlabel("x (upstream ->)"); ax.set_ylabel("y (north ^)"); ax.legend(loc="upper left", fontsize=9)
fig.tight_layout()
fig.savefig("interesting_plots/model_view.png", dpi=110)
