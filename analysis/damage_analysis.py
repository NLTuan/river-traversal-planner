"""When and why boats get damaged, from the final-evaluation logs:  python -m analysis.damage_analysis

Prints the numbers of the report's damage section and draws its two figures.  report_data.py calls this too.

A contact is a run of damaging steps of one boat, separated from the next by more than QUIET steps without damage.
Its cause is whatever was nearest when it began.  It is "predictable" if the plan in force then had a checker fault
naming that boat."""
import glob, json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np

from fleet.planning.checker import check
from fleet.world.fleet_world import VEHICLE_SIZE
from fleet.world.stream import Stream

SETS = {"stream": "Dev", "stream_test": "Test"}
PLANNERS = {"llm": "Naive", "geometry_bestof": "Best"}
QUIET, EVERY = 3, 25
COLOURS = ["#257de0", "#f47230", "#008a17", "#6a4ce2"]
INK, MUTED, RED, WATER, ROCK = "#191919", "#666666", "#ec4647", "#dcecf8", "#7a5c3a"


def read(root, variant, planner, seed, trial=0):
    with open("%s/%s/%s/trial%d_seed%d.json" % (root, variant, planner, trial, seed)) as f:
        return json.load(f)


def call_in_force(log, step):
    """ index of the command whose targets the boats were following during the step that ended at `step` """
    found = None
    for k, call in enumerate(log["calls"]):
        if call["step"] <= step - 1 and "targets" in call:
            found = k
    return found


def cause_of(log, stream, step, boat):
    """ what boat number `boat` was closest to touching at `step` """
    frame = np.array(log["trajectory"][step])
    pos = frame[boat]
    gaps = {"bank": stream.nearest_bank(pos)[1] * (1 if stream.inside(pos) else -1) - VEHICLE_SIZE,
            "rock": min((np.linalg.norm(pos - (x, y)) - VEHICLE_SIZE - r for x, y, r in stream.rocks), default=9)}
    for other in range(len(frame)):
        if other == boat:
            continue
        kind = "wreck" if log["broken"].get("vehicle_%d" % other, 10**9) <= step else "boat"
        gaps[kind] = min(gaps.get(kind, 9), np.linalg.norm(pos - frame[other]) - 2 * VEHICLE_SIZE)
    return min(gaps, key=gaps.get)


def contacts(log):
    """ every damaging contact of a run, boat by boat """
    damage, stream = np.array(log["damage"]), Stream(log["layout"])
    gained = np.diff(damage, axis=0)
    faults, found = {}, []
    for boat in range(gained.shape[1]):
        name, last = "vehicle_%d" % boat, -99
        for t in np.where(gained[:, boat] > 0.001)[0]:
            if t - last > QUIET:
                step = int(t) + 1
                k = call_in_force(log, step)
                if k is not None and k not in faults:
                    faults[k] = check(log["calls"][k]["state"], log["calls"][k]["targets"])
                found.append(dict(boat=name, step=step, cause=cause_of(log, stream, step, boat), call=k,
                                  since=step - (log["calls"][k]["step"] if k is not None else 0),
                                  predicted=k is not None and any(name in f for f in faults[k]),
                                  first_command=k in (0, None)))
            last = t
    return found


def load(root, variant, planner):
    """ the runs of one planner on one map set, in a fixed order: [(seed, trial, log, contacts)] """
    runs = []
    for path in glob.glob("%s/%s/%s/*.json" % (root, variant, planner)):
        with open(path) as f:
            log = json.load(f)
        runs.append((log["seed"], log["trial"], log, contacts(log)))
    return sorted(runs, key=lambda r: r[:2])


def summarise(runs):
    events = [e for r in runs for e in r[3]]
    boat_steps = hit = hit_and_broke = 0
    early_damage = all_damage = 0.0
    for _, _, log, _ in runs:
        damage = np.array(log["damage"])
        gained = np.diff(damage, axis=0).clip(min=0)
        early_damage += gained[:EVERY].sum()
        all_damage += gained.sum()
        for boat in range(damage.shape[1]):
            name = "vehicle_%d" % boat
            ends = [x for x in (log["broken"].get(name), log["docked"].get(name)) if x is not None]
            boat_steps += min(ends + [len(damage) - 1])
            if (gained[:, boat] > 0.001).any():
                hit += 1
                hit_and_broke += name in log["broken"]
    share = lambda pred: 100 * sum(map(pred, events)) / len(events)
    since = [e["since"] for e in events]
    return {"FirstContacts": share(lambda e: e["first_command"]),
            "FirstDamage": 100 * early_damage / all_damage,
            "Predicted": share(lambda e: e["predicted"]),
            "Unpredicted": share(lambda e: not e["predicted"]),
            "BoatWreck": share(lambda e: e["cause"] in ("boat", "wreck")),
            "Rate": 100 * len(events) / boat_steps,
            "BreakIfHit": 100 * hit_and_broke / hit,
            "SinceBins": [sum(lo <= s < lo + 5 for s in since) for lo in range(0, 25, 5)]}


def macros(root="runs/final"):
    """ LaTeX macros such as \\anatNaiveDevPredicted, one per number quoted in the report """
    out = {}
    for variant, set_name in SETS.items():
        for planner, planner_name in PLANNERS.items():
            for key, value in summarise(load(root, variant, planner)).items():
                if key != "SinceBins":
                    out["anat%s%s%s" % (planner_name, set_name, key)] = "%.2f" % value if key == "Rate" else "%.0f" % value
    return out


def draw_map(ax, stream):
    ax.grid(False)
    for spine in ax.spines.values():                # a full frame, whatever style report_data has set
        spine.set_visible(True), spine.set_color(INK)
    ax.fill_between(stream.xs, stream.south[:, 1], stream.north[:, 1], color=WATER, zorder=0)
    for bank in (stream.south, stream.north):
        ax.plot(stream.xs, bank[:, 1], color=INK, lw=1.2)
    for x, y, r in stream.rocks:
        ax.add_patch(Circle((x, y), r, color=ROCK, zorder=4))


def legend(fig, extra=()):
    """ one key for both damage figures, so the panels need no text of their own """
    handles = [Line2D([], [], color=MUTED, ls="--", lw=1.4, label="planned path (straight to the target)"),
               Line2D([], [], color=MUTED, lw=2.6, label="path actually taken"),
               Line2D([], [], color=MUTED, marker="*", ls="", ms=11, label="target"),
               Line2D([], [], color=RED, marker="X", ls="", ms=11, mec="white", label="first damage"), *extra]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 4), frameon=False, fontsize=9)


def draw_plan(ax, start, target, colour):
    """ the straight line the controller steers along; it runs off the panel if the target is outside it """
    ax.plot(*zip(start, target), color=colour, lw=1.5, ls="--", zorder=3)
    ax.plot(*target, "*", color=colour, ms=13, mec=INK, mew=0.6, zorder=7)


def fig_first_command(root="runs/final", seed=5):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, (planner, title) in zip(axes, [("llm", "Naive LLM"), ("geometry_bestof", "Best variant")]):
        log = read(root, "stream", planner, seed)
        draw_map(ax, Stream(log["layout"]))
        track, damage, targets = np.array(log["trajectory"]), np.array(log["damage"]), log["calls"][0]["targets"]
        for boat in range(4):
            name, colour = "vehicle_%d" % boat, COLOURS[boat]
            path = track[:EVERY + 1, boat]
            ax.plot(path[:, 0], path[:, 1], color=colour, lw=2.6, zorder=5)
            ax.plot(*path[0], "o", color=colour, ms=8, mec="white", zorder=6)
            if targets.get(name) is not None:
                draw_plan(ax, path[0], targets[name], colour)
            hit = np.where(np.diff(damage[:EVERY + 1, boat]) > 0.001)[0]
            if len(hit):
                ax.plot(*track[hit[0] + 1, boat], "X", color=RED, ms=11, mec="white", mew=1, zorder=8)
        broke = sum(step <= EVERY for step in log["broken"].values())
        ax.set_title("%s: %d of 4 boats broken after 2.5 s" % (title, broke), fontsize=11, loc="center")
        ax.set_xlim(-1.0, 0.8), ax.set_ylim(-0.6, 0.6), ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([])
    legend(fig)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig("report/figures/fig_first_command.png", dpi=170)
    plt.close(fig)


def crossing(a, b, c, d):
    """ do the segments a-b and c-d cross? """
    side = lambda p, q, r: np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    return side(a, b, c) != side(a, b, d) and side(c, d, a) != side(c, d, b)


def off_plan(log, e):
    """ how far from its planned straight line the boat was when it was hit """
    track, boat, call = np.array(log["trajectory"]), int(e["boat"][-1]), log["calls"][e["call"]]
    start, end = track[call["step"], boat], np.array(call["targets"][e["boat"]])
    along = end - start
    t = np.clip(np.dot(track[e["step"], boat] - start, along) / max(np.dot(along, along), 1e-9), 0, 1)
    return float(np.linalg.norm(start + t * along - track[e["step"], boat]))


def rock_clearance(log, e):
    """ how close the planned straight line passes to the centre of a rock """
    call, boat = log["calls"][e["call"]], int(e["boat"][-1])
    start = np.array(log["trajectory"][call["step"]][boat])
    along = np.array(call["targets"][e["boat"]]) - start
    rocks = np.array(Stream(log["layout"]).rocks)[:, :2]
    t = np.clip((rocks - start) @ along / max(along @ along, 1e-9), 0, 1)
    return float(np.linalg.norm(start + t[:, None] * along - rocks, axis=1).min())


def partner(log, e):
    """ the other boat nearest to the one that was hit """
    frame, boat = np.array(log["trajectory"][e["step"]]), int(e["boat"][-1])
    return min((j for j in range(4) if j != boat), key=lambda j: np.linalg.norm(frame[j] - frame[boat]))


def plans_cross(log, e):
    track, boat, other = np.array(log["trajectory"]), int(e["boat"][-1]), partner(log, e)
    call = log["calls"][e["call"]]
    ends = [call["targets"].get("vehicle_%d" % j) for j in (boat, other)]
    return None not in ends and crossing(track[call["step"], boat], ends[0], track[call["step"], other], ends[1])


# title, planner, which contacts qualify; of those, the one that shows it most plainly (largest score) is drawn
CASES = [
    ("A. Two planned paths cross", "llm",
     lambda log, e: e["cause"] == "boat" and e["first_command"] and plans_cross(log, e),
     lambda log, e: e["step"]),
    ("B. The target is beyond a bend", "llm",
     lambda log, e: e["cause"] == "bank" and e["first_command"] and e["predicted"],
     off_plan),
    ("C. The planned path goes through a rock", "geometry_bestof",
     lambda log, e: e["cause"] == "rock" and e["predicted"],
     lambda log, e: -rock_clearance(log, e)),
    ("D. The plan is clear, but the boat drifts", "geometry_bestof",
     lambda log, e: e["cause"] == "bank" and not e["predicted"],
     off_plan),
]
HIT, OTHER = "#257de0", "#f47230"


def pick_cases(root="runs/final"):
    runs = {planner: load(root, "stream", planner) for planner in PLANNERS}
    for title, planner, wanted, score in CASES:
        matches = [(log, e) for _, _, log, found in runs[planner] for e in found
                   if e["call"] is not None and log["calls"][e["call"]]["targets"].get(e["boat"]) is not None
                   and wanted(log, e)]
        yield title, planner, *max(matches, key=lambda m: score(*m))


def fig_cases(root="runs/final"):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, (title, planner, log, e) in zip(axes.ravel(), pick_cases(root)):
        call, track, boat = log["calls"][e["call"]], np.array(log["trajectory"]), int(e["boat"][-1])
        first, last = call["step"], e["step"]
        draw_map(ax, Stream(log["layout"]))
        involved = [(boat, HIT)] + ([(partner(log, e), OTHER)] if e["cause"] == "boat" else [])
        for j in range(4):
            if j not in [i for i, _ in involved]:
                ax.add_patch(Circle(track[last, j], VEHICLE_SIZE, color="#b5b5b5", zorder=4))
        for j, colour in involved:
            ax.plot(track[first:last + 1, j, 0], track[first:last + 1, j, 1], color=colour, lw=2.8, zorder=6)
            ax.add_patch(Circle(track[first, j], VEHICLE_SIZE, fill=False, ec=colour, lw=1.5, zorder=5))
            ax.add_patch(Circle(track[last, j], VEHICLE_SIZE, color=colour, alpha=0.45, zorder=5))
            target = call["targets"].get("vehicle_%d" % j)
            if target is not None:
                draw_plan(ax, track[first, j], target, colour)
        ax.plot(*track[last, boat], "X", color=RED, ms=14, mec="white", mew=1.2, zorder=9)
        # show the whole plan: where the boats started, where they were sent and where the contact was
        seen = [track[t, j] for j, _ in involved for t in (first, last)]
        seen += [call["targets"]["vehicle_%d" % j] for j, _ in involved if call["targets"].get("vehicle_%d" % j)]
        low, high = np.min(seen, axis=0) - 0.12, np.max(seen, axis=0) + 0.12
        centre, width = (low + high) / 2, max(high[0] - low[0], (high[1] - low[1]) * 4 / 3, 0.8)
        ax.set_xlim(centre[0] - width / 2, centre[0] + width / 2)
        ax.set_ylim(centre[1] - width * 3 / 8, centre[1] + width * 3 / 8)
        ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(title, fontsize=11, loc="center", color=INK)
    legend(fig, [Line2D([], [], color=HIT, marker="o", ls="", ms=9, label="boat that was hit"),
                 Line2D([], [], color=OTHER, marker="o", ls="", ms=9, label="boat it met")])
    fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=2.5)
    fig.savefig("report/figures/fig_damage_cases.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    for variant in SETS:
        for planner in PLANNERS:
            print(variant, planner, {k: [int(x) for x in v] if k == "SinceBins" else round(float(v), 2)
                                     for k, v in summarise(load("runs/final", variant, planner)).items()})
    fig_first_command(), fig_cases()
    for title, planner, log, e in pick_cases():
        print(title, "|", planner, "seed", log["seed"], "trial", log["trial"], e["boat"], e["cause"], "step", e["step"], "predicted", e["predicted"])
