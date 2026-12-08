"""Low-level control: turns a target point into two paddle commands.  No planning, no avoidance."""
import numpy as np
from fleet.world.fleet_world import MAX_SPEED

APPROACH = 2.0      # wanted speed over ground per unit of distance to the target
TURN_GAIN = 1.5     # steering effort per radian of heading error


def paddles_toward(vehicle, target):
    """ (left, right) paddle commands in [-1, 1] that head for target as if the water were still.

    It is not told about the current: it re-aims from the boat's position every step, so boats follow
    curved paths and settle downstream of the target (by about |current| / APPROACH).
    """
    offset = np.asarray(target) - vehicle.state.p_pos
    distance = np.linalg.norm(offset)
    through_water = offset * min(APPROACH, 0.8 * MAX_SPEED / max(distance, 1e-9))
    speed = np.linalg.norm(through_water)
    if speed < 1e-6:
        return 0.0, 0.0
    error = np.arctan2(through_water[1], through_water[0]) - vehicle.heading
    error = np.arctan2(np.sin(error), np.cos(error))        # wrap to [-pi, pi]
    forward = speed / MAX_SPEED * max(0.0, np.cos(error))   # turn first, then go
    turn = np.clip(TURN_GAIN * error, -1.0, 1.0)            # positive = turn left
    left, right = np.clip([forward - turn, forward + turn], -1.0, 1.0)
    return float(left), float(right)
