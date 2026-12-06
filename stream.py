"""Procedural winding stream: banks, rocks and the water current.  One seed gives one stream.

Boats travel upstream, from the west end (-x) to the harbour at the east end (+x).
"""
import numpy as np

HARBOUR_X = 0.75            # a boat whose centre gets this far east is safely in
BANK_SLOWDOWN = 0.6         # share of the stream's speed lost between mid-stream and the bank

# (low, high) ranges are drawn once per seed.  Widths are measured square to the flow.
# The current differs in every stream: how fast it runs downstream, and how hard and which way it pushes across.
VARIANTS = {
    # Developed on.
    "stream": {"amplitude": (0.18, 0.28), "wavelength": (1.8, 2.4), "wiggle": (0.02, 0.04),
               "half_width": 0.27, "width_swing": 0.07, "flow": (0.14, 0.28), "crosscurrent": (0.04, 0.14), "rocks": 2},
    # HELD OUT: sharper bends, tighter narrows, stronger water.  Do not tune on this one.
    "stream_test": {"amplitude": (0.28, 0.34), "wavelength": (1.6, 1.9), "wiggle": (0.02, 0.04),
                    "half_width": 0.26, "width_swing": 0.07, "flow": (0.16, 0.30), "crosscurrent": (0.06, 0.15), "rocks": 2},
}


class Stream:
    """ Built from a plain dict of numbers (the layout), which is also what gets logged for replays. """

    def __init__(self, layout):
        self.layout = layout
        self.rocks = [tuple(rock) for rock in layout["rocks"]]          # (x, y, radius)
        xs = np.linspace(-1.2, 1.2, 481)
        self.xs = xs
        self.south = np.stack([xs, self.centre(xs) - self.half_height(xs)], axis=1)
        self.north = np.stack([xs, self.centre(xs) + self.half_height(xs)], axis=1)

    def centre(self, x):
        """ A sine wave plus a smaller second harmonic, so the bends are not identical. """
        p, k = self.layout, 2 * np.pi / self.layout["wavelength"]
        return p["amplitude"] * np.sin(k * x + p["phase"]) + p["wiggle"] * np.sin(2 * k * x + p["wiggle_phase"])

    def slope(self, x):
        p, k = self.layout, 2 * np.pi / self.layout["wavelength"]
        return (p["amplitude"] * k * np.cos(k * x + p["phase"])
                + p["wiggle"] * 2 * k * np.cos(2 * k * x + p["wiggle_phase"]))

    def half_height(self, x):
        """ Half the north-south extent of the water at x (larger than the half width where the stream slants). """
        p = self.layout
        half = p["half_width"] + p["width_swing"] * np.sin(2 * np.pi * x / p["width_wavelength"] + p["width_phase"])
        return half * np.sqrt(1 + self.slope(x) ** 2)

    def current(self, position):
        """ Flows downstream along the bends, fastest mid-stream, plus a uniform crosscurrent. """
        x, y = position
        across = np.clip((y - self.centre(x)) / self.half_height(x), -1.0, 1.0)
        slope = self.slope(x)
        downstream = -np.array([1.0, slope]) / np.hypot(1.0, slope)
        return (self.layout["flow"] * (1 - BANK_SLOWDOWN * across ** 2) * downstream
                + np.array(self.layout["crosscurrent"]))

    def inside(self, position):
        x, y = position
        return abs(y - self.centre(x)) < self.half_height(x)

    def nearest_bank(self, position):
        """ The closest point on either bank and its distance. """
        points = np.concatenate([self.south, self.north])
        distances = np.linalg.norm(points - position, axis=1)
        i = int(distances.argmin())
        return points[i], float(distances[i])


def make_stream(variant, seed):
    p, rng = VARIANTS[variant], np.random.default_rng([seed, list(VARIANTS).index(variant)])
    angle = rng.uniform(0, 2 * np.pi)
    water = np.random.default_rng([seed, list(VARIANTS).index(variant), 1])     # separate, so maps don't change
    flow, cross = water.uniform(*p["flow"]), water.uniform(*p["crosscurrent"])
    layout = {
        "amplitude": rng.uniform(*p["amplitude"]), "wavelength": rng.uniform(*p["wavelength"]),
        "phase": rng.uniform(0, 2 * np.pi), "wiggle": rng.uniform(*p["wiggle"]),
        "wiggle_phase": rng.uniform(0, 2 * np.pi), "half_width": p["half_width"], "width_swing": p["width_swing"],
        "width_wavelength": rng.uniform(0.9, 1.4), "width_phase": rng.uniform(0, 2 * np.pi), "flow": flow,
        "crosscurrent": [cross * np.cos(angle), cross * np.sin(angle)], "rocks": [],
    }
    stream = Stream(layout)
    # rocks go only where the stream is wide enough to pass on both sides
    for x in rng.permutation(np.linspace(-0.4, 0.55, 40)):
        if len(layout["rocks"]) == p["rocks"]:
            break
        half_width = stream.half_height(x) / np.hypot(1.0, stream.slope(x))
        if half_width < 0.27 or any(abs(x - rock[0]) < 0.4 for rock in layout["rocks"]):
            continue
        y = stream.centre(x) + rng.uniform(-0.05, 0.05)
        layout["rocks"].append([round(float(x), 3), round(float(y), 3), 0.05])
    layout = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in layout.items()}
    layout["crosscurrent"] = [round(float(c), 4) for c in layout["crosscurrent"]]
    return Stream(layout)
