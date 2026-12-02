"""The simulated world: vehicles, circular obstacles and goal markers, built on MPE2.

Each variant fixes the whole layout, so every run of a variant starts the same way.
"""
import numpy as np
from pettingzoo.utils.conversions import parallel_wrapper_fn
from mpe2._mpe_utils.core import Agent, Landmark, World
from mpe2._mpe_utils.scenario import BaseScenario
from mpe2._mpe_utils.simple_env import SimpleEnv, make_env

VEHICLE_SIZE = 0.05
GOAL_TOLERANCE = 0.05     # a goal counts as reached when a vehicle centre is this close
MAX_SPEED = 0.5           # units/s, i.e. 0.05 per step, so vehicles cannot jump through obstacles
BOUND = 1.0               # hard world boundary on both axes
CONTACT_RELEASE = 0.01    # a contact is over only once the gap exceeds this

# Positions are (x, y) in a world roughly 2 units across.  Obstacles are (x, y, radius).
VARIANTS = {
    "channel": {
        "mission": "Get the 3 vehicles through the gap in the wall, one goal per vehicle.",
        "starts": [(-0.8, -0.3), (-0.8, 0.0), (-0.8, 0.3)],
        "goals": [(0.8, -0.3), (0.8, 0.0), (0.8, 0.3)],
        "obstacles": [(0.0, y, 0.1) for y in (-0.9, -0.7, -0.5, -0.3, 0.3, 0.5, 0.7, 0.9)],
    },
    "islands": {
        "mission": "Send each of the 3 vehicles to a different goal without touching the islands.",
        "starts": [(-0.8, -0.6), (-0.8, 0.0), (-0.8, 0.6)],
        "goals": [(0.7, 0.6), (0.7, 0.0), (0.7, -0.6)],
        "obstacles": [(-0.3, 0.3, 0.15), (0.0, -0.3, 0.2), (0.3, 0.4, 0.12)],
    },
    # Developed on.  Breakwater at x=0 with a 0.3 wide gap (y 0.05 to 0.35) and an island behind it.
    "harbour": {
        "mission": "Move the whole fleet from the west side, through the gap in the breakwater, into the "
                   "goal area. No vessel may touch an obstacle or another vessel. A vessel may break down.",
        "starts": [(-0.75, -0.3), (-0.75, -0.1), (-0.75, 0.1), (-0.75, 0.3)],
        "goals": [(0.65, -0.1), (0.65, 0.1), (0.85, -0.1), (0.85, 0.1)],
        "goal_area": (0.75, 0.0, 0.25),
        "obstacles": ([(0.0, y, 0.1) for y in (-0.95, -0.77, -0.59, -0.41, -0.23, -0.05, 0.45, 0.63, 0.81, 0.99)]
                      + [(0.35, 0.1, 0.1)]),
        "dropout_window": (15, 35),
    },
    # HELD OUT: do not tune on this one.
    "archipelago": {
        "mission": "Move the whole fleet from the west side, between the islands, into the goal area. "
                   "No vessel may touch an obstacle or another vessel. A vessel may break down.",
        "starts": [(-0.8, 0.05), (-0.8, 0.25), (-0.8, -0.15), (-0.8, -0.35)],
        "goals": [(0.65, -0.5), (0.65, -0.3), (0.85, -0.5), (0.85, -0.3)],
        "goal_area": (0.75, -0.4, 0.25),
        "obstacles": [(-0.25, 0.45, 0.18), (-0.1, 0.0, 0.16), (-0.2, -0.55, 0.2),
                      (0.25, -0.3, 0.14), (0.3, 0.35, 0.15), (0.0, 0.85, 0.15)],
        "dropout_window": (15, 35),
    },
}


class SolidWorld(World):
    """MPE2 world with solid obstacles and boundary, a breakdown event and contact bookkeeping."""

    def step(self):
        self.t += 1
        if self.dropout and self.t == self.dropout[0]:
            broken = self.agents[self.dropout[1]]
            broken.movable, broken.color = False, np.array([0.9, 0.2, 0.2])
            broken.state.p_vel = np.zeros(self.dim_p)
            self.disabled.add(broken.name)
        super().step()
        touching = set()
        for v in self.agents:
            if not v.movable:
                continue
            for _ in range(3):      # repeat because breakwater circles overlap each other
                for o in self.landmarks:
                    if not o.name.startswith("obstacle"):
                        continue
                    delta = v.state.p_pos - o.state.p_pos
                    dist, reach = np.linalg.norm(delta), v.size + o.size
                    if dist < reach + CONTACT_RELEASE and (v.name, "obstacle") in self.touching:
                        touching.add((v.name, "obstacle"))      # still the same contact
                    if dist < reach - 1e-9:
                        normal = delta / dist if dist > 0 else np.array([-1.0, 0.0])
                        v.state.p_pos = o.state.p_pos + normal * reach
                        v.state.p_vel = v.state.p_vel - min(0.0, v.state.p_vel @ normal) * normal
                        touching.add((v.name, "obstacle"))
            limit = BOUND - v.size
            if (v.name, "boundary") in self.touching and np.abs(v.state.p_pos).max() > limit - CONTACT_RELEASE:
                touching.add((v.name, "boundary"))
            outside = np.abs(v.state.p_pos) > limit
            if outside.any():
                v.state.p_pos = np.clip(v.state.p_pos, -limit, limit)
                v.state.p_vel = np.where(outside, 0.0, v.state.p_vel)
                touching.add((v.name, "boundary"))
        for i, a in enumerate(self.agents):
            for b in self.agents[i + 1:]:
                dist = float(np.linalg.norm(a.state.p_pos - b.state.p_pos))
                self.min_separation = min(self.min_separation, dist)
                held = CONTACT_RELEASE if (a.name, b.name) in self.touching else 0.0
                if dist < a.size + b.size + held:
                    touching.add((a.name, b.name))
        # count each contact once, when it starts
        for pair in touching - self.touching:
            kind = pair[1] if pair[1] in ("obstacle", "boundary") else "vehicle"
            self.collisions[kind] += 1
        self.touching = touching

    def clear_log(self):
        self.t, self.disabled, self.touching = 0, set(), set()
        self.collisions = {"obstacle": 0, "boundary": 0, "vehicle": 0}
        self.min_separation = float("inf")


class FleetScenario(BaseScenario):
    def __init__(self, variant):
        self.variant = variant

    def make_world(self):
        world = SolidWorld()
        world.agents = [vehicle(i) for i in range(len(self.variant["starts"]))]
        world.landmarks = ([obstacle(i, r) for i, (_, _, r) in enumerate(self.variant["obstacles"])]
                           + [goal(i) for i in range(len(self.variant["goals"]))])
        return world

    def reset_world(self, world, np_random):
        world.clear_log()
        # which vessel breaks down, and when, depends only on the reset seed
        window = self.variant.get("dropout_window")
        world.dropout = (int(np_random.integers(*window)), int(np_random.integers(len(world.agents)))) if window else None
        for v in world.agents:
            v.movable, v.color = True, np.array([0.2, 0.4, 0.9])
        for v, start in zip(world.agents, self.variant["starts"]):
            v.state.p_pos = np.array(start, dtype=float)
            v.state.p_vel = np.zeros(world.dim_p)
            v.state.c = np.zeros(world.dim_c)
        places = [(x, y) for x, y, _ in self.variant["obstacles"]] + self.variant["goals"]
        for landmark, xy in zip(world.landmarks, places):
            landmark.state.p_pos = np.array(xy, dtype=float)
            landmark.state.p_vel = np.zeros(world.dim_p)

    def is_terminal(self, world):
        """ Goal area: every working vessel is inside it.  Otherwise: every goal has a vehicle on it. """
        if "goal_area" in self.variant:
            x, y, r = self.variant["goal_area"]
            return all(np.linalg.norm(v.state.p_pos - (x, y)) < r for v in world.agents if v.name not in world.disabled)
        goals = [lm for lm in world.landmarks if lm.name.startswith("goal")]
        return all(min(np.linalg.norm(v.state.p_pos - g.state.p_pos) for v in world.agents) < GOAL_TOLERANCE
                   for g in goals)

    # MPE2 requires these two, but nothing here learns from rewards or raw observations.
    def reward(self, agent, world):
        return 0.0

    def observation(self, agent, world):
        return np.concatenate([agent.state.p_pos, agent.state.p_vel])


def vehicle(i):
    v = Agent()
    v.name, v.size, v.silent, v.color = "vehicle_%d" % i, VEHICLE_SIZE, True, np.array([0.2, 0.4, 0.9])
    v.max_speed = MAX_SPEED
    return v


def obstacle(i, radius):
    o = Landmark()
    o.name, o.size, o.collide, o.color = "obstacle_%d" % i, radius, False, np.array([0.3, 0.3, 0.3])
    return o


def goal(i):
    g = Landmark()
    g.name, g.size, g.collide, g.color = "goal_%d" % i, GOAL_TOLERANCE, False, np.array([0.2, 0.8, 0.3])
    return g


class FleetEnv(SimpleEnv):
    def __init__(self, variant="channel", max_cycles=500, render_mode=None):
        scenario = FleetScenario(VARIANTS[variant])
        super().__init__(scenario=scenario, world=scenario.make_world(), max_cycles=max_cycles,
                         render_mode=render_mode, continuous_actions=True)


parallel_env = parallel_wrapper_fn(make_env(FleetEnv))
