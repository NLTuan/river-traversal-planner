"""When and why boats get damaged, from the final-evaluation logs:  python damage_analysis.py

Prints the numbers of the report's damage section and draws its two figures.  report_data.py calls this too.

A contact is a run of damaging steps of one boat, separated from the next by more than QUIET steps without damage.
Its cause is whatever was nearest when it began.  It is "predictable" if the plan in force then had a checker fault
naming that boat."""
import glob, itertools, json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def fig_first_command(root="runs/final", seed=5):
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.4))
    for ax, (planner, title) in zip(axes, [("llm", "Naive LLM"), ("geometry_bestof", "+ geometry + checker + best of 3")]):
        log = read(root, "stream", planner, seed)
        draw_map(ax, Stream(log["layout"]))
        track, damage, targets = np.array(log["trajectory"]), np.array(log["damage"]), log["calls"][0]["targets"]
        for boat in range(4):
            name, colour = "vehicle_%d" % boat, COLOURS[boat]
            path = track[:EVERY + 1, boat]
            ax.plot(path[:, 0], path[:, 1], color=colour, lw=2, zorder=5)
            ax.plot(*path[0], "o", color=colour, ms=7, mec="white", zorder=6)
            ax.annotate(str(boat), path[0], (-3, 7), textcoords="offset points", fontsize=8, color=colour)
            if targets.get(name) is not None:
                ax.plot(*targets[name], "*", color=colour, ms=13, mec=INK, mew=0.7, zorder=7)
                ax.plot(*zip(path[0], targets[name]), color=colour, lw=1, ls=":", zorder=3)
            hit = np.where(np.diff(damage[:EVERY + 1, boat]) > 0.001)[0]
            if len(hit):
                ax.plot(*track[hit[0] + 1, boat], "X", color=RED, ms=11, mec="white", mew=1, zorder=8)
        broke = sum(step <= EVERY for step in log["broken"].values())
        ax.set_title("%s: %d boats broken by step 25 (2.5 s)" % (title, broke), fontsize=10, loc="left")
        ax.set_xlim(-1.0, 0.25), ax.set_ylim(-0.6, 0.6), ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([])
    fig.text(0.5, 0.005, "dots: start, stars and dotted lines: where the first command sent each boat, "
             "solid: the first 25 steps, X: first damage", ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig("report/figures/fig_first_command.png", dpi=170)
    plt.close(fig)


# title, planner, which contacts qualify, how many qualifying ones to pass over
CASES = [
    ("A  naive LLM: lead slot given to the boat at the back", "llm",
     lambda e: e["cause"] == "boat" and e["first_command"] and e["predicted"], 3),
    ("B  naive LLM: long hop across a bend", "llm",
     lambda e: e["cause"] == "bank" and e["first_command"] and e["predicted"], 6),
    ("C  best variant: a rock the plan passes through", "geometry_bestof",
     lambda e: e["cause"] == "rock" and e["predicted"] and e["call"] >= 1, 0),
    ("D  best variant: clean plan, boat pushed into the bank", "geometry_bestof",
     lambda e: e["cause"] == "bank" and not e["predicted"] and e["call"] >= 1, 2),
    ("E  best variant: running into a teammate's wreck", "geometry_bestof",
     lambda e: e["cause"] == "wreck" and e["call"] >= 1, 0),
    ("F  best variant: faults left in the plan that was carried out", "geometry_bestof",
     lambda e: e["cause"] == "boat" and e["first_command"] and e["predicted"], 1),
]


def fig_cases(root="runs/final"):
    runs = {planner: load(root, "stream", planner) for planner in PLANNERS}
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    for ax, (title, planner, wanted, skip) in zip(axes.ravel(), CASES):
        matches = ((seed, log, e) for seed, _, log, found in runs[planner] for e in found
                   if e["call"] is not None and wanted(e))
        seed, log, e = next(itertools.islice(matches, skip, None))
        call = log["calls"][e["call"]]
        track, boat = np.array(log["trajectory"]), int(e["boat"][-1])
        draw_map(ax, Stream(log["layout"]))
        for j in range(4):
            name, colour = "vehicle_%d" % j, COLOURS[j]
            first, last = call["step"], min(e["step"] + 2, len(track) - 1)
            ax.plot(track[first:last + 1, j, 0], track[first:last + 1, j, 1], color=colour, lw=2.2, zorder=5,
                    alpha=1 if j == boat else 0.75)
            ax.plot(*track[first, j], "o", color=colour, ms=7, mec="white", zorder=6)
            ax.annotate(str(j), track[first, j], (4, 5), textcoords="offset points", fontsize=8, color=colour)
            target = call["targets"].get(name)
            if target is not None:
                ax.plot(*zip(track[first, j], target), color=colour, lw=1, ls=":", zorder=3)
                ax.plot(*target, "*", color=colour, ms=11, mec=INK, mew=0.6, zorder=7)
            if log["broken"].get(name, 10**9) <= first:
                ax.plot(*track[first, j], "s", color="#999999", ms=9, mec=INK, zorder=6)
        centre = track[e["step"], boat]
        ax.plot(*centre, "X", color=RED, ms=13, mec="white", mew=1.1, zorder=9)
        ax.set_xlim(centre[0] - 0.42, centre[0] + 0.42), ax.set_ylim(centre[1] - 0.34, centre[1] + 0.34)
        ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([])
        mine = [f for f in check(call["state"], call["targets"]) if e["boat"] in f]
        said = mine[0][:62] + ("..." if len(mine[0]) > 62 else "") if mine else "nothing about this boat"
        number = sum("targets" in c for c in log["calls"][:e["call"]])
        note = "dev map, %s seed %d, command %d (step %d), contact at step %d\n%s hit: %s\nchecker on this plan: %s" % (
            {"llm": "naive LLM", "geometry_bestof": "geometry+best of 3"}[planner], seed, number, call["step"],
            e["step"], e["boat"], e["cause"], said)
        ax.set_title(title, fontsize=9.5, loc="left", color=INK)
        ax.text(0.01, 0.01, note, transform=ax.transAxes, fontsize=6.8, va="bottom", color="#333333",
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
    fig.text(0.5, 0.005, "dots: boats at the command, stars and dotted lines: targets, solid: paths until the contact, "
             "X: where the damaging contact happened, grey square: a wreck", ha="center", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig("report/figures/fig_damage_cases.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    for variant in SETS:
        for planner in PLANNERS:
            print(variant, planner, {k: [int(x) for x in v] if k == "SinceBins" else round(float(v), 2)
                                     for k, v in summarise(load("runs/final", variant, planner)).items()})
    fig_first_command(), fig_cases()
