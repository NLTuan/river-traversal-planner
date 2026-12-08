"""Formation and safety measures, computed from a run log (so every planner is scored the same way)."""
import numpy as np
from fleet.world.fleet_world import VEHICLE_SIZE, FORMATION_SPACING
from fleet.world.stream import Stream

TOUCHING = 0.005        # gap (edge to surface) that counts as contact
NEAR_MISS = 0.03        # coming this close and leaving again without contact is a near miss


def formation_error(stream, positions):
    """ How far the boats are from single file: positions are those of the boats still sailing.

    Boats are ordered by how far up the stream they are, so whoever leads is the leader.  For each boat and the
    one ahead of it, the error combines the wrong spacing (along the stream) and the sideways offset between them.
    """
    mid = stream.centre(stream.xs)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(stream.xs), np.diff(mid)))])
    x, y = np.asarray(positions).T
    along = np.interp(x, stream.xs, arc)
    across = (y - stream.centre(x)) / np.hypot(1.0, stream.slope(x))
    order = np.argsort(-along)
    return float(np.hypot(-np.diff(along[order]) - FORMATION_SPACING, np.diff(across[order])).mean())


def score(log):
    stream = Stream(log["layout"])
    names = ["vehicle_%d" % i for i in range(len(log["trajectory"][0]))]
    left = {**log["docked"], **log["broken"]}               # name -> step it stopped sailing
    errors, near, closest = [], 0, {}                       # closest: pair or boat+obstacle -> smallest gap so far
    min_gap = {"vehicle": np.inf, "obstacle": np.inf}
    for step, frame in enumerate(np.array(log["trajectory"])):
        sailing = [i for i, n in enumerate(names) if step < left.get(n, np.inf)]
        if len(sailing) >= 2:
            errors.append(formation_error(stream, frame[sailing]))
        gaps = {}
        afloat = [i for i, n in enumerate(names) if step < log["docked"].get(n, np.inf)]     # wrecks stay
        for i in sailing:
            for j in afloat:
                if j != i:
                    gaps[("vehicle", frozenset((i, j)))] = np.linalg.norm(frame[i] - frame[j]) - 2 * VEHICLE_SIZE
            bank = stream.nearest_bank(frame[i])[1] * (1 if stream.inside(frame[i]) else -1)
            gaps[("obstacle", (i, "bank"))] = bank - VEHICLE_SIZE
            for k, (rx, ry, radius) in enumerate(stream.rocks):
                gaps[("obstacle", (i, k))] = np.linalg.norm(frame[i] - (rx, ry)) - VEHICLE_SIZE - radius
        for key, gap in gaps.items():
            min_gap[key[0]] = min(min_gap[key[0]], gap)
            if gap < NEAR_MISS:
                closest[key] = min(gap, closest.get(key, np.inf))
            elif key in closest and gap > NEAR_MISS + 0.01:
                near += closest.pop(key) > TOUCHING
    near += sum(gap > TOUCHING for gap in closest.values())
    return {
        "formation_error": round(float(np.mean(errors)), 3) if errors else None,
        "near_misses": int(near),
        "arrival_step": round(float(np.mean(list(log["docked"].values()))), 1) if log["docked"] else None,
        "min_vehicle_gap": round(float(max(min_gap["vehicle"], 0.0)), 3),
        "min_obstacle_gap": round(float(max(min_gap["obstacle"], 0.0)), 3),
    }
