"""The simulated world: paddle boats going up a winding stream, built on MPE2.

The stream (banks, rocks, current) comes from stream.py and is fixed by the reset seed.
Hard collisions damage boats; a boat with too much damage breaks and stays where it is as a wreck.
"""
import numpy as np
from pettingzoo.utils.conversions import parallel_wrapper_fn
from mpe2._mpe_utils.core import Agent, World
from mpe2._mpe_utils.scenario import BaseScenario
from mpe2._mpe_utils.simple_env import SimpleEnv, make_env
from fleet.world.stream import HARBOUR_X, VARIANTS, make_stream

FLEET_SIZE = 4
VEHICLE_SIZE = 0.05
MAX_SPEED = 0.5           # units/s through the water with both paddles full ahead
TURN_RATE = 3.0           # rad/s with the paddles full in opposite directions
RESPONSE = 0.4            # share of the gap to the commanded speed closed each step
BOUND = 1.0               # hard world boundary on both axes
CONTACT_RELEASE = 0.01    # a contact is over only once the gap exceeds this
SAFE_IMPACT = 0.08        # closing speed below which a bump does no damage
BREAKING_IMPACT = 0.35    # a single hit at this closing speed breaks a boat; damage 1.0 = broken
SCRAPE_DAMAGE = 0.3       # damage per second spent grinding against a bank or a rock
FORMATION_SPACING = 0.2   # wanted distance between neighbouring boats' centres in single file
# start places: (x, offset north of mid-stream), two abreast and two deep
STARTS = [(-0.85, 0.09), (-0.85, -0.09), (-0.70, 0.09), (-0.70, -0.09)]

MISSION = ("Bring as many of the %d boats as possible upstream (towards +x) into the harbour (x >= %.2f) of this "
           "winding stream. Travel in single file: one boat behind another, with about %.1f between neighbouring "
           "boats' centres; when a boat breaks or reaches the harbour, the others close up. Hitting a bank, a rock "
           "or another boat can damage a boat and break it."
           % (FLEET_SIZE, HARBOUR_X, FORMATION_SPACING))


class StreamWorld(World):
    """MPE2 world with solid banks and rocks, a current, collision damage and docking."""

    def step(self):
        self.t += 1
        super().step()
        afloat = [v for v in self.agents if v.name not in self.docked]      # wrecks are still in the way
        touching, impacts, grinding = set(), {}, set()

        def contact(key, speed):
            """ Notes an ongoing contact; speed is the closing speed, which only matters when it starts. """
            touching.add(key)
            if key not in self.touching:
                impacts[key] = max(speed, impacts.get(key, 0.0))

        def held(key):
            return CONTACT_RELEASE if key in self.touching else 0.0

        for i, a in enumerate(afloat):
            for b in afloat[i + 1:]:
                delta = a.state.p_pos - b.state.p_pos
                dist = float(np.linalg.norm(delta))
                self.min_separation = min(self.min_separation, dist)
                key, reach = (a.name, b.name), a.size + b.size
                normal = delta / dist if dist > 0 else np.array([0.0, 1.0])
                if dist < reach + held(key):
                    contact(key, float((b.state.p_vel - a.state.p_vel) @ normal))
                movers = int(a.movable) + int(b.movable)
                if reach > dist and movers:         # push apart (a wreck does not move)
                    push = normal * (reach - dist) / movers
                    if a.movable:
                        a.state.p_pos = a.state.p_pos + push
                    if b.movable:
                        b.state.p_pos = b.state.p_pos - push

        for v in afloat:
            if not v.movable:
                continue

            def block(key, surface_point, normal, gap, v=v):
                """ gap = distance from the boat's edge to the surface, negative when overlapping. """
                if gap >= held(key):
                    return
                contact(key, float(-(v.state.p_vel @ normal)))
                if gap < -1e-9:
                    grinding.add(v.name)
                    v.state.p_pos = surface_point + normal * (np.linalg.norm(v.state.p_pos - surface_point) + -gap)

            for rx, ry, radius in self.stream.rocks:
                delta = v.state.p_pos - (rx, ry)
                dist = float(np.linalg.norm(delta))
                normal = delta / dist if dist > 0 else np.array([-1.0, 0.0])
                block((v.name, "rock"), v.state.p_pos.copy(), normal, dist - v.size - radius)

            point, dist = self.stream.nearest_bank(v.state.p_pos)
            inside = self.stream.inside(v.state.p_pos)
            normal = (v.state.p_pos - point) / dist if dist > 0 else np.array([0.0, 1.0])
            if not inside:                          # went through the bank: the way out points back
                normal = -normal
            key = (v.name, "bank")
            if not inside or dist < v.size + held(key):
                contact(key, float(-(v.state.p_vel @ normal)))
                if not inside or dist < v.size:
                    grinding.add(v.name)
                    v.state.p_pos = point + normal * v.size
            v.state.p_pos = np.clip(v.state.p_pos, -BOUND + v.size, BOUND - v.size)

        self.touching = touching
        for key, speed in impacts.items():          # count each contact once, when it starts
            kind = key[1] if key[1] in ("bank", "rock") else "vehicle"
            self.collisions[kind] += 1
            harm = max(0.0, speed - SAFE_IMPACT) / (BREAKING_IMPACT - SAFE_IMPACT)
            for v in afloat:
                if v.name in key:
                    self.harm(v, harm)
        for v in afloat:
            if v.name in grinding:
                self.harm(v, SCRAPE_DAMAGE * self.dt)
        for v in self.agents:
            if v.movable and v.state.p_pos[0] >= HARBOUR_X:
                self.stop(v)
                self.docked[v.name] = self.t

    def harm(self, v, amount):
        if not v.movable or amount <= 0:
            return
        v.damage = min(1.0, v.damage + amount)
        if v.damage >= 1.0:
            self.stop(v)
            v.color = np.array([0.9, 0.2, 0.2])
            self.broken[v.name] = self.t

    def stop(self, v):
        v.movable = False
        v.state.p_vel = np.zeros(self.dim_p)
        v.paddles, v.speed = (0.0, 0.0), 0.0

    def integrate_state(self, p_force):
        """ Replaces MPE2's point-mass motion: two paddles set speed and turning, the current adds drift. """
        for v in self.agents:
            if not v.movable:
                continue
            left, right = np.clip(v.paddles, -1.0, 1.0)
            v.heading += (right - left) / 2 * TURN_RATE * self.dt
            v.speed += RESPONSE * ((left + right) / 2 * MAX_SPEED - v.speed)
            v.state.p_vel = (v.speed * np.array([np.cos(v.heading), np.sin(v.heading)])
                             + self.stream.current(v.state.p_pos))
            v.state.p_pos = v.state.p_pos + v.state.p_vel * self.dt

    def apply_environment_force(self, p_force):
        return p_force      # contacts are handled directly in step()

    def clear_log(self):
        self.t, self.docked, self.broken, self.touching = 0, {}, {}, set()      # name -> step it happened
        self.collisions = {"bank": 0, "rock": 0, "vehicle": 0}
        self.min_separation = float("inf")


class FleetScenario(BaseScenario):
    def __init__(self, variant):
        self.variant = variant

    def make_world(self):
        world = StreamWorld()
        world.agents = [vehicle(i) for i in range(FLEET_SIZE)]
        world.landmarks = []
        return world

    def reset_world(self, world, np_random):
        world.clear_log()
        world.stream = make_stream(self.variant, self.seed)
        for v, (x, offset) in zip(world.agents, STARTS):
            v.movable, v.color, v.damage = True, np.array([0.2, 0.4, 0.9]), 0.0
            v.heading = float(np.arctan(world.stream.slope(x)))          # facing upstream, at rest
            v.speed, v.paddles = 0.0, (0.0, 0.0)
            v.state.p_pos = np.array([x, world.stream.centre(x) + offset])
            v.state.p_vel = np.zeros(world.dim_p)
            v.state.c = np.zeros(world.dim_c)

    def is_terminal(self, world):
        """ Nothing left to do: every boat is either in the harbour or broken. """
        return len(world.docked) + len(world.broken) == len(world.agents)

    # MPE2 requires these two, but nothing here learns from rewards or raw observations.
    def reward(self, agent, world):
        return 0.0

    def observation(self, agent, world):
        return np.concatenate([agent.state.p_pos, agent.state.p_vel])


def vehicle(i):
    v = Agent()
    v.name, v.size, v.silent, v.color = "vehicle_%d" % i, VEHICLE_SIZE, True, np.array([0.2, 0.4, 0.9])
    return v


class FleetEnv(SimpleEnv):
    def __init__(self, variant="stream", seed=0, max_cycles=500, render_mode=None):
        assert variant in VARIANTS
        scenario = FleetScenario(variant)
        scenario.seed = seed
        super().__init__(scenario=scenario, world=scenario.make_world(), max_cycles=max_cycles,
                         render_mode=render_mode, continuous_actions=True)


parallel_env = parallel_wrapper_fn(make_env(FleetEnv))
