"""Planners: the naive LLM baseline and two hand-coded ones that use no LLM (potential field, route follower).

Both take (mission, fleet_state) and return an object whose .targets maps boat names to points.
"""
import dspy
import numpy as np
from fleet.world.fleet_world import FORMATION_SPACING


class NextTargets(dspy.Signature):
    """Give each vehicle the point it should head for next in order to accomplish the mission."""
    mission: str = dspy.InputField()
    fleet_state: dict = dspy.InputField(desc="positions are (x, y), the world spans roughly -1 to 1 on each axis")
    targets: dict[str, tuple[float, float] | None] = dspy.OutputField(desc="vehicle name -> (x, y), or null for none")


_predict = dspy.Predict(NextTargets)


def naive_planner(mission, fleet_state):
    """ The baseline: no coaching on how boats behave, and nothing about the water current. """
    boats = {name: {k: v for k, v in boat.items() if k != "current_here"}
             for name, boat in fleet_state["vehicles"].items()}
    return _predict(mission=mission, fleet_state={**fleet_state, "vehicles": boats})


LOOKAHEAD = 0.25            # how far east of each boat its next point is
LANE = 0.08                 # boats keep this far either side of mid-stream
ROCK_BERTH = 0.13           # lanes closer than this to a rock are moved aside


def centreline_planner(mission, fleet_state):
    """ Two lanes either side of the middle of the charted banks, aimed upstream of the local current. """
    chart = fleet_state["banks"]
    xs = [p["x"] for p in chart]
    targets = {}
    for i, (name, boat) in enumerate(fleet_state["vehicles"].items()):
        if boat["status"] != "sailing":
            continue
        x = min(boat["position"][0] + LOOKAHEAD, 0.9)
        middle = np.interp(x, xs, [(p["south_y"] + p["north_y"]) / 2 for p in chart])
        y = middle + (LANE if i % 2 == 0 else -LANE)
        for rock in fleet_state["rocks"]:
            rx, ry = rock["at"]
            if boat["position"][0] - 0.1 < rx < x + 0.1 and abs(y - ry) < ROCK_BERTH:
                y = ry + (ROCK_BERTH if y >= ry else -ROCK_BERTH)
        cx, cy = boat["current_here"]
        targets[name] = (round(float(x - cx / 2), 3), round(float(y - cy / 2), 3))
    return dspy.Prediction(targets=targets)


LEAD_STEP = 0.2             # how far up the stream the leader aims
CATCH_UP = (0.05, 0.3)      # shortest and longest a follower aims ahead, to drop back or close up
CLOSE_GAIN = 1.0            # extra reach per unit the follower is behind its place
RANGE = 0.08                # obstacles push once their surface is this close to the boat's edge
PUSH = 0.12                 # displacement of the aim point by an obstacle that is touching


def potential_planner(mission, fleet_state, use_current=False):
    """ The classical baseline: a fixed single-file formation up the charted middle, with potential-field avoidance.

    Each boat is attracted to a point ahead on the middle line (further ahead the more it lags the boat in front)
    and pushed away by banks, rocks, wrecks and other boats.  Like the naive LLM it does not read the current,
    unless use_current is set.
    """
    chart = fleet_state["banks"]
    xs = [p["x"] for p in chart]
    south = [p["south_y"] for p in chart]
    north = [p["north_y"] for p in chart]
    size = fleet_state["vehicle_radius"]
    line = np.linspace(-1.0, 1.0, 201)
    mid = (np.interp(line, xs, south) + np.interp(line, xs, north)) / 2
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(line), np.diff(mid)))])
    boats = fleet_state["vehicles"]
    sailing = sorted((n for n, b in boats.items() if b["status"] == "sailing"),
                     key=lambda n: (-boats[n]["position"][0], n))
    targets = {}
    for place, name in enumerate(sailing):
        position = np.array(boats[name]["position"])
        along = np.interp(position[0], line, arc)
        reach = LEAD_STEP
        if place:
            ahead = np.interp(boats[sailing[place - 1]]["position"][0], line, arc)
            reach = np.clip(LEAD_STEP + CLOSE_GAIN * (ahead - FORMATION_SPACING - along), *CATCH_UP)
        x = np.interp(along + reach, arc, line)
        aim = np.array([x, np.interp(x, line, mid)])

        obstacles = [(np.array(r["at"]), r["radius"]) for r in fleet_state["rocks"]]
        obstacles += [(np.array(b["position"]), size) for n, b in boats.items()
                      if n != name and b["status"] != "in harbour"]
        for centre, radius in obstacles:
            away = position - centre
            dist = max(float(np.linalg.norm(away)), 1e-6)
            strength = max(0.0, 1.0 - (dist - size - radius) / RANGE)
            if not strength:
                continue
            push = PUSH * strength * away / dist
            if centre[0] > position[0]:             # in the way: step round it, on the roomier side ...
                push[0] = 0.0                       # ... without being held in front of it (a local minimum)
                room_north = np.interp(centre[0], xs, north) - centre[1]
                room_south = centre[1] - np.interp(centre[0], xs, south)
                push[1] += PUSH * strength * (1 if room_north > room_south else -1)
            aim = aim + push
        for edge, inward in ((south, 1.0), (north, -1.0)):
            gap = inward * (position[1] - np.interp(position[0], xs, edge)) - size
            aim[1] += inward * PUSH * max(0.0, 1.0 - gap / RANGE)
        if use_current:
            aim = aim - np.array(boats[name]["current_here"]) / 2
        targets[name] = (round(float(aim[0]), 3), round(float(aim[1]), 3))
    return dspy.Prediction(targets=targets)


potential_planner.every = 1         # a reactive controller: it runs every step, and costs nothing
