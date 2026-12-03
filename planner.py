"""Planners: the naive LLM baseline, and a hand-coded route follower that uses no LLM.

Both take (mission, fleet_state) and return an object whose .targets maps boat names to points.
"""
import dspy
import numpy as np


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
