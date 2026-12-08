"""What the planner is told about the world.

Known in advance (a river chart): the banks, the rocks and where the harbour starts.
Observed live: each boat's position, heading, damage and the current where it is.
Not given: the stream's centre line, the current anywhere a boat is not, or anything about the future.
"""
import numpy as np
from fleet.world.stream import HARBOUR_X

CHART_SPACING = 0.15        # distance between charted bank points along x


def fleet_state(world):
    """ A JSON-friendly summary of the boats and the chart. """
    def xy(point):
        return [round(float(c), 2) for c in point]

    boats = {}
    for v in world.agents:
        status = "broken" if v.name in world.broken else "in harbour" if v.name in world.docked else "sailing"
        boats[v.name] = {"position": xy(v.state.p_pos), "status": status}
        if status == "sailing":
            boats[v.name].update(heading_degrees=int(round(np.degrees(v.heading))) % 360,
                                 damage=round(float(v.damage), 2),
                                 current_here=xy(world.stream.current(v.state.p_pos)))
    chart = []
    for x in np.arange(-1.0, 1.0 + 1e-9, CHART_SPACING).tolist() + [1.0]:
        centre, half = world.stream.centre(x), world.stream.half_height(x)
        chart.append({"x": round(x, 2), "south_y": round(float(centre - half), 2),
                      "north_y": round(float(centre + half), 2)})
    return {
        "vehicle_radius": world.agents[0].size,
        "harbour_starts_at_x": HARBOUR_X,
        "vehicles": boats,
        "banks": chart,
        "rocks": [{"at": [x, y], "radius": r} for x, y, r in world.stream.rocks],
    }
