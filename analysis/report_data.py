"""Builds every figure and table of the report from the run logs:  python -m analysis.report_data [--runs runs/final]

Writes report/figures/*.png and report/tables/*.tex.  All numbers in the report come from here.
Maps are the unit of analysis: the trials of one map are averaged first, then the mean and a 95% interval
(1.96 standard errors) are taken over maps."""
import argparse, csv, glob, json, os, sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

from fleet.world.stream import Stream, make_stream
from fleet.world.fleet_world import VEHICLE_SIZE
from analysis import damage_analysis
from fleet.planning.checker import check

# categorical slots in fixed order (validated default palette), plus a neutral for the hand-coded planners
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
                                                           "#008a17", "#6a4ce2", "#ec4647")
INK, MUTED, GRID, HAND = "#191919", "#666666", "#e3e3e3", "#8c8c8c"
SETS = ("stream", "stream_test")
SET_TITLE = {"stream": "development maps (\\texttt{stream})", "stream_test": "held-out maps (\\texttt{stream\\_test})"}
SET_PLAIN = {"stream": "development maps (stream)", "stream_test": "held-out maps (stream_test)"}
LABEL = {"llm": "Naive LLM (baseline)", "facts": "+ facts", "history": "+ history", "reasoning": "+ reasoning",
         "predict": "+ predict", "problems": "+ known problems", "checker": "+ checker", "problems_checker":
         "+ problems + checker", "geometry": "+ geometry", "bestof": "+ checker + best of 3",
         "geometry_checker": "+ geometry + checker", "geometry_bestof": "+ geometry + checker + best of 3",
         "geometry_sequential": "+ geometry + checker + one boat at a time",
         "geometry_bestof_separate": "+ geometry + checker + best of 3 + keep boats apart",
         "geometry_separate": "+ geometry + checker + keep boats apart",
         "potential": "Potential field", "potential_current": "Potential field (reads current)",
         "centreline": "Route follower (reads current)"}
LLM = ["llm", "facts", "history", "reasoning", "predict", "problems", "checker", "problems_checker", "geometry",
       "bestof", "geometry_checker", "geometry_bestof", "geometry_sequential",
       "geometry_bestof_separate", "geometry_separate"]
HANDCODED = ["centreline", "potential_current", "potential"]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "font.family": "DejaVu Sans"})


def load(root):
    """ data[set][planner][seed] -> list of run logs (one per trial) """
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for path in glob.glob(os.path.join(root, "*", "*", "*.json")):
        parts = path.split(os.sep)
        data[parts[-3]][parts[-2]][parts[-1].rsplit("_seed", 1)[-1][:-5]].append(json.load(open(path)))
    return data


def per_map(runs, fn):
    """ one number per map (trials averaged); maps where the measure does not exist are left out """
    out = {}
    for seed, logs in runs.items():
        values = [fn(l) for l in logs]
        values = [v for v in values if v is not None]
        if values:
            out[seed] = float(np.mean(values))
    return out


def ci(values):
    values = np.array(list(values), float)
    if len(values) < 2:
        return float(values.mean()) if len(values) else float("nan"), float("nan")
    return float(values.mean()), float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))


M = lambda key: (lambda l: l["metrics"][key])
vehicle_hits = lambda l: l["metrics"]["collisions"]["vehicle"]
wall_hits = lambda l: l["metrics"]["collisions"]["bank"] + l["metrics"]["collisions"]["rock"]
all_in = lambda l: float(l["metrics"]["success"])
llm_seconds = lambda l: sum(c.get("seconds", 0) for c in l["calls"])


def pm(mean, half, digits=2):
    return "%.*f \\pm %.*f" % (digits, mean, digits, half) if half == half else "%.*f" % (digits, mean)


def save(fig, name):
    fig.savefig(os.path.join("report/figures", name), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote figures/" + name)


# ---------------------------------------------------------------------------------------------------- tables
def main_table(data, name):
    rows = []
    for p in LLM + HANDCODED:
        runs = data[name][p]
        if not runs:
            continue
        cells = [pm(*ci(per_map(runs, M("arrived")).values()))]
        cells.append("%.0f" % (100 * np.mean(list(per_map(runs, all_in).values()))))
        cells.append("%.2f" % np.mean(list(per_map(runs, M("broken")).values())))
        fe = per_map(runs, M("formation_error"))
        cells.append("%.3f" % np.mean(list(fe.values())))
        cells.append("%.3f" % np.mean(list(per_map(runs, M("min_vehicle_gap")).values())))
        cells.append("%.1f" % np.mean(list(per_map(runs, vehicle_hits).values())))
        cells.append("%.1f" % np.mean(list(per_map(runs, wall_hits).values())))
        cells.append("%.1f" % np.mean(list(per_map(runs, M("near_misses")).values())))
        arr = per_map(runs, M("arrival_step"))
        cells.append("%.0f" % np.mean(list(arr.values())) if arr else "--")
        calls = np.mean(list(per_map(runs, M("llm_calls")).values()))
        cells.append("%.1f" % calls if p in LLM else "0")
        rows.append((p, cells))
    head = (r"\begin{tabular}{@{}l c r r r r r r r r r@{}}\toprule" "\n"
            r"Planner & Boats in (of 4) & All 4 in (\%) & Broken & Form.\ error & Min.\ boat gap & Boat hits & "
            r"Bank/rock hits & Near misses & Arrival step & LLM req. \\" "\n" r"\midrule" "\n")
    body = []
    for p, cells in rows:
        if p == HANDCODED[0]:
            body.append(r"\midrule")
        label = LABEL[p].replace("+", "{+}") if p in LLM else LABEL[p]
        body.append(label + " & $" + cells[0] + "$ & " + " & ".join(cells[1:]) + r" \\")
    open(f"report/tables/main_{name}.tex", "w").write(head + "\n".join(body) + "\n" + r"\bottomrule\end{tabular}" + "\n")


def paired_table(data):
    out = [r"\begin{tabular}{@{}l rrr rrr@{}}\toprule",
           r" & \multicolumn{3}{c}{Development maps} & \multicolumn{3}{c}{Held-out maps} \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
           r"Variant & $\Delta$ boats in & better & worse & $\Delta$ boats in & better & worse \\\midrule"]
    for p in LLM[1:]:
        cells = []
        for name in SETS:
            base, var = per_map(data[name]["llm"], M("arrived")), per_map(data[name][p], M("arrived"))
            d = np.array([var[s] - base[s] for s in base if s in var])
            mean, half = ci(d)
            cells += ["$%+.2f \\pm %.2f$" % (mean, half), str(int((d > 0).sum())), str(int((d < 0).sum()))]
        out.append(LABEL[p].replace("+", "{+}") + " & " + " & ".join(cells) + r" \\")
    open("report/tables/paired.tex", "w").write("\n".join(out) + "\n" + r"\bottomrule\end{tabular}" + "\n")


# ---------------------------------------------------------------------------------------------------- figures
def fig_main(data):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.6), sharey=True)
    order = LLM + HANDCODED[::-1]
    for ax, name in zip(axes, SETS):
        for i, p in enumerate(order):
            mean, half = ci(per_map(data[name][p], M("arrived")).values())
            colour = HAND if p in HANDCODED else BLUE if p == "llm" else ORANGE if p == "geometry_bestof" else "#9bbfe8"
            ax.barh(i, mean, xerr=half if half == half else 0, color=colour, height=0.62,
                    error_kw=dict(ecolor=INK, lw=1, capsize=2.5))
            ax.text(mean + (half if half == half else 0) + 0.06, i, "%.2f" % mean, va="center", fontsize=8.5, color=INK)
        ax.set_yticks(range(len(order)), [LABEL[p] for p in order]), ax.invert_yaxis()
        ax.set_xlim(0, 4.6), ax.set_xlabel("boats in the harbour (of 4)")
        ax.set_title(SET_PLAIN[name], fontsize=10.5, color=INK)
        ax.axhline(len(LLM) - 0.5, color=MUTED, lw=0.8, ls=":")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig_main.png")


def fig_paired(data):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    for ax, name in zip(axes, SETS):
        for i, p in enumerate(LLM[1:]):
            base, var = per_map(data[name]["llm"], M("arrived")), per_map(data[name][p], M("arrived"))
            mean, half = ci([var[s] - base[s] for s in base if s in var])
            sig = mean - half > 0
            ax.errorbar(mean, i, xerr=half, fmt="o", color=ORANGE if sig else BLUE, ecolor=ORANGE if sig else BLUE,
                        ms=6, capsize=3, lw=1.5, mec="white", mew=1.2)
        ax.axvline(0, color=INK, lw=1)
        ax.set_yticks(range(len(LLM) - 1), [LABEL[p] for p in LLM[1:]]), ax.invert_yaxis()
        ax.set_xlabel("change in boats in vs. naive LLM")
        ax.set_title(SET_PLAIN[name], fontsize=10.5), ax.grid(axis="y", visible=False)
    fig.text(0.5, -0.02, "orange: interval excludes zero; blue: it does not", ha="center", color=MUTED, fontsize=9)
    fig.tight_layout()
    save(fig, "fig_paired.png")


def fig_cost(data):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    offsets = {"llm": (8, -14, "left"), "geometry": (6, 8, "left"), "checker": (-6, -15, "right"),
               "geometry_checker": (-6, 9, "right"), "bestof": (6, -14, "left"), "geometry_bestof": (-8, 10, "right"),
               "geometry_sequential": (8, -6, "left"), "geometry_bestof_separate": (8, 8, "left"),
               "geometry_separate": (8, -14, "left")}
    for ax, name in zip(axes, SETS):
        for p in LLM:
            x = np.mean(list(per_map(data[name][p], M("llm_calls")).values()))
            y, h = ci(per_map(data[name][p], M("arrived")).values())
            c = BLUE if p == "llm" else ORANGE if p == "geometry_bestof" else "#9bbfe8"
            ax.errorbar(x, y, yerr=h, fmt="o", color=c, ecolor=c, ms=7, mec="white", mew=1.2, capsize=2.5, lw=1)
            if p in offsets:
                dx, dy, ha = offsets[p]
                text = {"geometry_sequential": "one boat\nat a time", "geometry_bestof_separate": "best of 3 +\nkeep apart",
                        "geometry_separate": "keep apart"}.get(p) or \
                    LABEL[p].replace(" (baseline)", "").replace("+ ", "").replace("checker", "check.")
                ax.annotate(text, (x, y), (dx, dy),
                            textcoords="offset points", fontsize=8, color=INK, ha=ha)
        for p, ls in (("potential", "--"), ("centreline", ":")):
            level = ci(per_map(data[name][p], M("arrived")).values())[0]
            ax.axhline(level, color=HAND, ls=ls, lw=1.2)
            ax.text(47, level + 0.06, LABEL[p] + " (no LLM)", ha="right", fontsize=8, color=MUTED)
        ax.set_xlim(0, 48), ax.set_ylim(-0.15, 4.3)
        ax.set_xlabel("LLM requests per run"), ax.set_title(SET_PLAIN[name], fontsize=10.5)
    axes[0].set_ylabel("boats in the harbour, of 4")
    fig.tight_layout()
    save(fig, "fig_cost.png")


def fig_survival(data):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    steps = np.arange(0, 301)
    series = [("llm", BLUE, "-", "Naive LLM"), ("checker", AQUA, "-", "+ checker"),
              ("geometry_bestof", ORANGE, "-", "+ geometry + checker + best of 3"), ("potential", HAND, "--", "Potential field")]
    for ax, name in zip(axes, SETS):
        for p, c, ls, label in series:
            lost = np.zeros(len(steps)); total = 0
            for logs in data[name][p].values():
                for l in logs:
                    total += 4
                    for s in l["broken"].values():
                        lost += steps >= s
            ax.plot(steps, 100 * lost / total, color=c, ls=ls, lw=2, label=label)
        ax.axvline(25, color=MUTED, lw=0.8, ls=":"), ax.text(27, 3, "first\ncommand", fontsize=8, color=MUTED)
        ax.set_xlabel("simulation step (0.1 s each)"), ax.set_title(SET_PLAIN[name], fontsize=10.5)
        ax.set_xlim(0, 300), ax.set_ylim(0, 100)
    axes[0].set_ylabel("boats broken so far (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    save(fig, "fig_survival.png")


def damage_causes(log):
    """ attributes each increase in a boat's damage to the nearest of: a bank, a rock, another boat """
    s = Stream(log["layout"]); T = np.array(log["trajectory"]); D = np.array(log["damage"]); out = defaultdict(float)
    for t, i in zip(*np.nonzero(np.diff(D, axis=0) > 1e-9)):
        pos = T[t + 1, i]
        gaps = {"bank": s.nearest_bank(pos)[1] - VEHICLE_SIZE,
                "rock": min((np.hypot(pos[0] - rx, pos[1] - ry) - r for rx, ry, r in s.rocks), default=9) - VEHICLE_SIZE,
                "boat": min(np.linalg.norm(pos - T[t + 1, j]) for j in range(T.shape[1]) if j != i) - 2 * VEHICLE_SIZE}
        out[min(gaps, key=gaps.get)] += np.diff(D, axis=0)[t, i]
    return out


def fig_causes(data):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    pick = [("llm", "Naive LLM"), ("checker", "+ checker"), ("geometry_bestof", "+ geometry + checker\n+ best of 3"),
            ("potential", "Potential field")]
    rows = {}
    for ax, name in zip(axes, SETS):
        for i, (p, label) in enumerate(pick):
            tot = defaultdict(float)
            for logs in data[name][p].values():
                for l in logs:
                    for k, v in damage_causes(l).items():
                        tot[k] += v
            n = sum(tot.values()) or 1
            rows[(name, p)] = {k: tot[k] / n for k in ("boat", "bank", "rock")}
            left = 0
            for k, c in (("boat", RED), ("bank", BLUE), ("rock", YELLOW)):
                w = 100 * tot[k] / n
                ax.barh(i, w, left=left, color=c, height=0.6, edgecolor="white", linewidth=1.5, label=("hit a " + k) if i == 0 else None)
                if w > 7:
                    ax.text(left + w / 2, i, "%.0f%%" % w, ha="center", va="center", fontsize=8.5, color="white" if k != "rock" else INK)
                left += w
        ax.set_yticks(range(len(pick)), [l for _, l in pick]), ax.invert_yaxis(), ax.set_xlim(0, 100)
        ax.set_xlabel("share of all damage (%)"), ax.set_title(SET_PLAIN[name], fontsize=10.5), ax.grid(axis="y", visible=False)
    axes[0].legend(frameon=False, ncol=3, fontsize=8.5, loc="lower left", bbox_to_anchor=(0.0, -0.5))
    fig.tight_layout()
    save(fig, "fig_causes.png")
    return rows


def fig_rate():
    rows = list(csv.DictReader(open("runs/rate_sweep.csv")))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    for ax, name in zip(axes, SETS):
        for p, c, label in (("potential", HAND, "Potential field"), ("potential_current", BLUE, "Potential field (reads current)")):
            r = [x for x in rows if x["variant"] == name and x["planner"] == p]
            xs = [int(x["replan_every"]) for x in r]; ys = np.array([float(x["arrived"]) for x in r]); hs = np.array([float(x["ci95"]) for x in r])
            ax.errorbar(range(len(xs)), ys, yerr=hs, color=c, marker="o", ms=6, mec="white", mew=1.2, capsize=3, lw=2, label=label)
        ax.set_xticks(range(4), ["1", "5", "10", "25"]), ax.set_ylim(0, 4.3)
        ax.set_xlabel("steps between commands (the LLM variants use 25)"), ax.set_title(SET_PLAIN[name], fontsize=10.5)
    axes[0].set_ylabel("boats in the harbour, of 4"), axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    save(fig, "fig_rate.png")


def draw_stream(ax, layout, seed_label):
    s = Stream(layout)
    ax.fill_between(s.xs, s.south[:, 1], s.north[:, 1], color="#dcecf8", zorder=0)
    ax.plot(s.xs, s.south[:, 1], color=INK, lw=1.3), ax.plot(s.xs, s.north[:, 1], color=INK, lw=1.3)
    for rx, ry, r in s.rocks:
        ax.add_patch(Circle((rx, ry), r, color="#7a5c3a", zorder=4))
    ax.axvspan(0.75, 1.0, color="#f6d9a8", alpha=0.8, zorder=1)
    ax.set_xlim(-1, 1), ax.set_ylim(-0.95, 0.95), ax.set_aspect("equal"), ax.grid(False)
    ax.set_xticks([]), ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
    return s


def fig_trajectories(data, name="stream"):
    """ one development map: where the boats went under the baseline, the best LLM variant and the potential field """
    best = None
    for seed in data[name]["llm"]:
        a = np.mean([l["metrics"]["arrived"] for l in data[name]["llm"][seed]])
        b = np.mean([l["metrics"]["arrived"] for l in data[name]["geometry_bestof"][seed]])
        c = np.mean([l["metrics"]["arrived"] for l in data[name]["potential"][seed]])
        if a <= 0.5 and 2 <= b <= 3.5 and c >= 3 and (best is None or b - a > best[0]):
            best = (b - a, seed)
    seed = best[1]
    fig, axes = plt.subplots(3, 1, figsize=(6.0, 6.6))
    cols = [BLUE, ORANGE, GREEN, VIOLET]
    for ax, (p, title) in zip(axes, [("llm", "Naive LLM"), ("geometry_bestof", "+ geometry + checker + best of 3"),
                                     ("potential", "Potential field (no LLM)")]):
        l = data[name][p][seed][0]
        draw_stream(ax, l["layout"], seed)
        T = np.array(l["trajectory"])
        for i in range(T.shape[1]):
            ax.plot(T[:, i, 0], T[:, i, 1], color=cols[i], lw=1.8, zorder=5)
            ax.plot(*T[0, i], "o", color=cols[i], ms=5, mec="white", zorder=6)
            name_i = "vehicle_%d" % i
            if name_i in l["broken"]:
                ax.plot(*T[min(l["broken"][name_i], len(T) - 1), i], "X", color=RED, ms=9, mec="white", mew=1, zorder=7)
        ax.set_title("%s: %d of 4 boats in" % (title, l["metrics"]["arrived"]), fontsize=10, loc="center")
    fig.tight_layout()
    save(fig, "fig_trajectories.png")
    return seed


def fig_current():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, v in zip(axes, SETS):
        s = make_stream(v, 3); L = s.layout
        draw_stream(ax, L, 3)
        X, Y, U, W, S = [], [], [], [], []
        for x in np.linspace(-0.95, 0.95, 20):
            for f in np.linspace(-0.8, 0.8, 5):
                y = s.centre(x) + f * s.half_height(x); c = s.current((x, y))
                X.append(x), Y.append(y), U.append(c[0]), W.append(c[1]), S.append(np.hypot(*c))
        q = ax.quiver(X, Y, U, W, S, cmap="viridis_r", angles="xy", scale_units="xy", scale=0.9, width=0.004, zorder=3)
        plt.colorbar(q, ax=ax, shrink=0.65, label="current speed")
        ax.set_title("%s, seed 3: flow %.2f, cross (%+.2f, %+.2f)" % (v.replace("_", "\\_") if False else v, L["flow"], *L["crosscurrent"]), fontsize=10)
    fig.tight_layout()
    save(fig, "fig_current.png")



# ---------------------------------------------------------------------------------------------------- extra numbers
PILOT_LABEL = {**LABEL, "review": "+ review (second call)", "predict_facts": "+ predict + facts", "context_reasoning": "+ facts + history + reasoning",
               "full": "+ facts + history + reasoning + review", "problems_reasoning": "+ known problems + reasoning",
               "current": "+ current readings", "geometry_current": "+ geometry + current readings",
               "geometry_bestof_current": "+ geometry + checker + best of 3 + current readings",
               "strategy": "+ strategy menu", "geometry_strategy": "+ geometry + strategy menu",
               "geometry_bestof_strategy": "+ geometry + checker + best of 3 + strategy menu",
               "geometry_bestof_formation": "+ geometry + checker + best of 3 + formation faults",
               "geometry_sequential_formation": "+ geometry + checker + one boat at a time + formation faults",
               "geometry_bestof5": "+ geometry + checker + best of 5",
               "cautious": "+ facts + geometry + checker + best of 3 + probe phase",
               "cautious_nofacts": "+ geometry + checker + best of 3 + probe phase",
               "geometry_repair": "+ geometry + checker + per-boat repair"}
PILOT_LABEL["geometry_bestof_separate"] = "+ geometry + checker + best of 3 + keep boats apart (pilot)"
PILOT_LABEL["geometry_separate"] = "+ geometry + checker + keep boats apart (pilot)"
PILOT_ORDER = ["llm", "facts", "history", "reasoning", "review", "predict", "predict_facts", "context_reasoning", "full", "problems",
               "problems_reasoning", "checker", "problems_checker", "geometry", "geometry_checker", "bestof", "geometry_bestof", "geometry_sequential",
               "geometry_bestof_formation", "geometry_sequential_formation", "geometry_bestof5",
               "cautious", "cautious_nofacts", "geometry_repair", "geometry_separate", "geometry_bestof_separate",
               "current", "geometry_current", "geometry_bestof_current", "strategy", "geometry_strategy", "geometry_bestof_strategy"]


def pilot_tables():
    """ the development pilots: one trial on development maps 100-119 (some only 100-109), never the final maps """
    pilot = {}
    for planner in os.listdir("runs/pilot2/stream"):
        runs = {}
        for f in glob.glob("runs/pilot2/stream/%s/*.json" % planner):
            runs[int(f.rsplit("seed", 1)[1][:3])] = json.load(open(f))["metrics"]
        pilot[planner] = runs
    rows = []
    for p in PILOT_ORDER:
        if p not in pilot or len(pilot[p]) < 10:
            continue
        seeds = sorted(pilot[p])
        base = np.mean([pilot["llm"][s]["arrived"] for s in seeds])
        rows.append("%s & %d & %.2f & %.2f & %.1f \\\\" % (PILOT_LABEL[p].replace("+", "{+}"), len(seeds),
                    np.mean([pilot[p][s]["arrived"] for s in seeds]), base, np.mean([pilot[p][s]["llm_calls"] for s in seeds])))
    open("report/tables/pilot.tex", "w").write(r"\begin{tabular}{@{}l r r r r@{}}\toprule" "\n"
        r"Variant & Maps & Boats in & Baseline, same maps & LLM req. \\\midrule" "\n" + "\n".join(rows) + "\n" r"\bottomrule\end{tabular}" "\n")
    rows = []
    for p, label in (("llm", "Naive LLM"), ("checker", "+ checker"), ("problems_checker", "+ known problems + checker")):
        runs = {}
        for f in glob.glob("runs/pilot_rate10/stream/%s/*.json" % p):
            runs[int(f.rsplit("seed", 1)[1][:3])] = json.load(open(f))["metrics"]
        if len(runs) >= 20 and p in pilot:
            s = range(100, 120)
            rows.append("%s & %.2f & %.2f & %.1f & %.1f \\\\" % (label.replace("+", "{+}"), np.mean([pilot[p][i]["arrived"] for i in s]),
                        np.mean([runs[i]["arrived"] for i in s]), np.mean([pilot[p][i]["llm_calls"] for i in s]), np.mean([runs[i]["llm_calls"] for i in s])))
    open("report/tables/pilot_rate.tex", "w").write(r"\begin{tabular}{@{}l r r r r@{}}\toprule" "\n"
        r"Variant & Boats in (25 steps) & Boats in (10 steps) & Req. (25) & Req. (10) \\\midrule" "\n" + "\n".join(rows) + "\n" r"\bottomrule\end{tabular}" "\n")


def command_numbers(data):
    """ how many boats are lost by the first commands, and what the commanded plans look like """
    out = {}
    tag = {"stream": "Dev", "stream_test": "Test"}
    who = {"llm": "Naive", "checker": "Checker", "geometry_bestof": "Best", "potential": "Potential"}
    for name in SETS:
        for p in who:
            total = lost = 0
            by = {25: 0, 50: 0, 75: 0}
            first_fault = first_n = 0
            reach, kinds = [], defaultdict(int)
            n_cmd = n_cmd_fault = 0
            for logs in data[name][p].values():
                for l in logs:
                    total += 4
                    for s in l["broken"].values():
                        for k in by:
                            by[k] += s <= k
                    for k, c in enumerate(l["calls"]):
                        if "targets" not in c:
                            continue
                        targets = {n: t for n, t in c["targets"].items() if t is not None}
                        faults = check(c["state"], targets)
                        n_cmd += 1; n_cmd_fault += bool(faults)
                        if k == 0:
                            first_n += 1; first_fault += bool(faults)
                        for n, t in targets.items():
                            if n in c["state"]["vehicles"] and c["state"]["vehicles"][n]["status"] == "sailing":
                                reach.append(np.linalg.norm(np.array(t) - np.array(c["state"]["vehicles"][n]["position"])))
                        for s in faults:
                            kinds["bank" if "bank" in s else "rock" if "rock" in s else "collide" if "collide" in s else "other"] += 1
            for k in by:
                out["broken%s%s%s" % (who[p], tag[name], {25: "One", 50: "Two", 75: "Three"}[k])] = "%.0f" % (100 * by[k] / total)
            if p != "potential":
                out["firstFault%s%s" % (who[p], tag[name])] = "%.0f" % (100 * first_fault / first_n)
                out["anyFault%s%s" % (who[p], tag[name])] = "%.0f" % (100 * n_cmd_fault / n_cmd)
                out["reach%s%s" % (who[p], tag[name])] = "%.2f" % np.mean(reach)
                for kind in ("bank", "rock", "collide"):
                    out["faults%s%s%s" % (kind.capitalize(), who[p], tag[name])] = kinds[kind]
    return out

# ---------------------------------------------------------------------------------------------------- checker validity
def checker_validity(data):
    """ Does a fault the checker reports predict damage in the next 25 steps?  Uses the naive baseline's own plans. """
    hit = {True: [0, 0], False: [0, 0]}      # flagged? -> [intervals with damage, intervals]
    covered = [0.0, 0.0]
    for name in SETS:
        for logs in data[name]["llm"].values():
            for l in logs:
                D = np.array(l["damage"])
                for k, c in enumerate(l["calls"]):
                    if "targets" not in c:
                        continue
                    targets = {n: t for n, t in c["targets"].items() if t is not None}
                    text = " ".join(check(c["state"], targets))
                    for n, boat in c["state"]["vehicles"].items():
                        if boat["status"] != "sailing":
                            continue
                        i = int(n.split("_")[1]); a, b = c["step"], min(c["step"] + 25, len(D) - 1)
                        gained = D[b, i] - D[a, i]
                        flagged = n in text
                        hit[flagged][0] += gained > 1e-9; hit[flagged][1] += 1
                        covered[0] += gained if flagged else 0; covered[1] += gained
    return hit, covered


def forward_plans(data):
    """ Is there always a plan with no faults at the start?  Everyone steps 0.1 forward from where they are. """
    free = total = 0
    for name in SETS:
        for logs in data[name]["llm"].values():
            state = logs[0]["calls"][0]["state"]
            targets = {n: [b["position"][0] + 0.1, b["position"][1]] for n, b in state["vehicles"].items() if b["status"] == "sailing"}
            total += 1; free += not check(state, targets)
    return free, total


def write_macros(extra):
    with open("report/tables/numbers.tex", "w") as f:
        for k, v in extra.items():
            f.write("\\newcommand{\\%s}{%s}\n" % (k, v))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/final")
    args = ap.parse_args()
    data = load(args.runs)
    os.makedirs("report/figures", exist_ok=True), os.makedirs("report/tables", exist_ok=True)
    for name in SETS:
        main_table(data, name)
    paired_table(data)
    fig_main(data), fig_paired(data), fig_cost(data), fig_survival(data), fig_rate(), fig_current()
    causes = fig_causes(data)
    seed = fig_trajectories(data)
    hit, covered = checker_validity(data)
    extra = {"trajectorySeed": seed,
             "flaggedDamaged": "%.0f" % (100 * hit[True][0] / hit[True][1]), "unflaggedDamaged": "%.0f" % (100 * hit[False][0] / hit[False][1]),
             "flaggedIntervals": hit[True][1], "unflaggedIntervals": hit[False][1],
             "damageCovered": "%.0f" % (100 * covered[0] / covered[1])}
    for (name, p), v in causes.items():
        extra["cause%s%s" % ("Dev" if name == "stream" else "Test", {"llm": "Naive", "checker": "Checker", "geometry_bestof": "Best", "potential": "Potential"}[p])] = \
            "boats %.0f\\%%, banks %.0f\\%%, rocks %.0f\\%%" % (100 * v["boat"], 100 * v["bank"], 100 * v["rock"])
    extra.update(command_numbers(data))
    free, total = forward_plans(data)
    extra["forwardFree"], extra["forwardTotal"] = free, total
    extra.update(damage_analysis.macros(args.runs))
    damage_analysis.fig_first_command(args.runs), damage_analysis.fig_cases(args.runs)
    pilot_tables()
    write_macros(extra)
    print(extra)
