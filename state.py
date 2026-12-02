"""What the planner is told about the world.

This version reports EVERYTHING, including obstacles no vehicle has seen yet.  If your environment
has anything hidden, this is where you must hold it back until it has been observed.
"""


def fleet_state(world):
    """ A JSON-friendly summary of vehicles, obstacles and goals. """
    def xy(entity):
        return [round(float(c), 2) for c in entity.state.p_pos]

    state = {
        "vehicle_radius": world.agents[0].size,
        # a breakdown is only listed once it has happened
        "broken_down_vehicles": sorted(world.disabled),
        "vehicles": {v.name: xy(v) for v in world.agents},
        "obstacles": [{"at": xy(lm), "radius": lm.size} for lm in world.landmarks if lm.name.startswith("obstacle")],
        "goals": [xy(lm) for lm in world.landmarks if lm.name.startswith("goal")],
    }
    return state
