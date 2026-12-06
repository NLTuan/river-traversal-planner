"""Looks for faults in proposed targets, the way a skipper would check a plan against the chart.

It only reports; it never changes a target or suggests one.  It uses what the planner is given (the chart, rocks and
boat positions) and assumes boats go straight, all at once and at the same speed.  It knows nothing about the water,
so a plan that passes can still fail.
"""
import numpy as np

REACH = 1.0             # how far along its path a boat could get before the next command


def check(fleet_state, targets):
    """ A list of sentences, one per fault found; empty if none. """
    radius = fleet_state["vehicle_radius"]
    harbour = fleet_state["harbour_starts_at_x"]
    xs = [p["x"] for p in fleet_state["banks"]]
    banks = {side: np.array([[p["x"], p[side + "_y"]] for p in fleet_state["banks"]]) for side in ("south", "north")}
    boats = fleet_state["vehicles"]
    sailing = [n for n, b in boats.items() if b["status"] == "sailing"]
    found, paths = [], {}

    for name, boat in boats.items():
        if boat["status"] == "in harbour":
            continue
        start = np.array(boat["position"], float)
        target = targets.get(name) if name in sailing else None
        if name in sailing and target is None:
            found.append("%s has no target, so it will stop paddling and drift." % name)
        end = start if target is None else np.array(target, float)
        length = float(np.linalg.norm(end - start))
        steps = np.linspace(0.0, REACH, 51)             # distance travelled
        share = np.minimum(steps, length) / max(length, 1e-9)
        paths[name] = start + share[:, None] * (end - start)

    for name in sailing:
        path = paths[name]
        path = path[np.cumsum(path[:, 0] >= harbour) == 0]       # a boat leaves play once in the harbour
        for side, sign in (("south", 1.0), ("north", -1.0)):
            line = banks[side]
            for point in path[1:]:
                beyond = sign * (point[1] - np.interp(point[0], xs, line[:, 1])) < 0
                if beyond or distance_to_line(point, line) < radius:
                    found.append("%s's path hits the %s bank near (%.2f, %.2f)." % (name, side, *point))
                    break
        others = [("a rock", np.array(r["at"]), r["radius"]) for r in fleet_state["rocks"]]
        for what, centre, size in others:
            if len(path) and np.linalg.norm(path - centre, axis=1).min() < radius + size:
                found.append("%s's path hits %s at (%.2f, %.2f)." % (name, what, *centre))

    names = list(paths)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if a not in sailing and b not in sailing:
                continue
            both = (paths[a][:, 0] < harbour) & (paths[b][:, 0] < harbour)
            gap = np.linalg.norm(paths[a] - paths[b], axis=1)
            # boats already close together only count if the plan brings them closer still
            close = both & (gap < 2 * radius) & (gap < gap[0] - 0.01)
            if close.any():
                where = paths[a][int(np.argmax(close))]
                wreck = " (a wreck)" if b not in sailing else " (a wreck)" if a not in sailing else ""
                found.append("%s and %s would collide near (%.2f, %.2f)%s." % (a, b, *where, wreck))
    return found


def distance_to_line(point, line):
    """ Distance from a point to a polyline. """
    start, along = line[:-1], np.diff(line, axis=0)
    t = np.clip(((point - start) * along).sum(axis=1) / (along ** 2).sum(axis=1), 0.0, 1.0)
    return float(np.linalg.norm(start + t[:, None] * along - point, axis=1).min())
