"""Low-level control: turns a target point into an MPE2 action.  No planning, no avoidance."""
import numpy as np

GAIN = 3.0       # pull toward the target
DAMPING = 1.5    # resistance to current velocity, so vehicles stop instead of orbiting the target


def action_toward(vehicle, target):
    """ Continuous MPE2 action [no-op, left, right, down, up] steering vehicle toward target. """
    ux, uy = GAIN * (np.asarray(target) - vehicle.state.p_pos) - DAMPING * vehicle.state.p_vel
    return np.clip([0.0, -ux, ux, -uy, uy], 0.0, 1.0).astype(np.float32)
