"""Stream display: banks, rocks, harbour, current streaks and boats.  Purely cosmetic, the physics is untouched.

Banks and rocks are drawn exactly where they collide and every hull fits inside the boat radius.
Oars reach outside that radius and are not solid.

Replay a logged run:   python -m fleet.view runs/stream_qwen3.6-35b-a3b_trial0_seed0.json
Save it as a GIF:      python -m fleet.view runs/stream_qwen3.6-35b-a3b_trial0_seed0.json --gif stream.gif
"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pygame
from fleet.world.fleet_world import VEHICLE_SIZE
from fleet.world.stream import BANK_SLOWDOWN, HARBOUR_X, Stream

SIZE = 800                      # pixels across the 2 x 2 world
SCALE = SIZE / 2.0
HULLS = [(240, 196, 25), (236, 112, 45), (235, 235, 235), (120, 205, 120), (190, 140, 220), (90, 200, 210)]


def px(point):
    return (int((point[0] + 1) * SCALE), int((1 - point[1]) * SCALE))


def background(stream):
    """ The parts that never move: land, water, banks, rocks and the harbour. """
    surface, rng = pygame.Surface((SIZE, SIZE)), random.Random(1)
    surface.fill((92, 128, 72))                                # land
    for _ in range(700):                                       # trees and bushes
        shade = rng.randrange(-18, 18)
        pygame.draw.circle(surface, (68 + shade, 108 + shade, 55 + shade),
                           (rng.randrange(SIZE), rng.randrange(SIZE)), rng.randrange(3, 10))
    south, north = [px(p) for p in stream.south], [px(p) for p in stream.north]
    for line in (south, north):                                # sand, outside the water
        pygame.draw.lines(surface, (214, 190, 138), False, line, 22)
    water = south + north[::-1]
    pygame.draw.polygon(surface, (22, 78, 116), water)
    for line in (south, north):
        pygame.draw.lines(surface, (235, 220, 175), False, line, 3)
    harbour = pygame.Surface((SIZE, SIZE), pygame.SRCALPHA)
    pygame.draw.polygon(harbour, (110, 220, 180, 70),
                        [px(p) for p in stream.south if p[0] >= HARBOUR_X]
                        + [px(p) for p in stream.north[::-1] if p[0] >= HARBOUR_X])
    surface.blit(harbour, (0, 0))
    centre, half = stream.centre(HARBOUR_X), stream.half_height(HARBOUR_X)
    for k, y in enumerate(np.linspace(centre - half, centre + half, 11)):        # buoy line
        pygame.draw.circle(surface, (255, 90, 70) if k % 2 else (250, 250, 250), px((HARBOUR_X, y)), 4)
    for x, y, r in stream.rocks:
        pygame.draw.circle(surface, (92, 96, 100), px((x, y)), int(r * SCALE))
        for _ in range(9):
            a, d = rng.uniform(0, math.tau), math.sqrt(rng.random()) * r * 0.6
            shade = rng.randrange(-22, 22)
            pygame.draw.circle(surface, (126 + shade, 128 + shade, 130 + shade),
                               px((x + d * math.cos(a), y + d * math.sin(a))), int(r * SCALE * 0.28))
    return surface


def paddle_colour(power):
    if abs(power) < 0.05:
        return (150, 160, 170)
    return (80, 220, 110) if power > 0 else (255, 150, 50)


class StreamView:
    def __init__(self, layout, window=True):
        pygame.init()
        self.screen = pygame.display.set_mode((SIZE, SIZE)) if window else pygame.Surface((SIZE, SIZE))
        if window:
            pygame.display.set_caption("Stream fleet")
        self.stream = Stream(layout)
        self.window, self.back = window, background(self.stream)
        self.font, self.clock = pygame.font.Font(None, 24), pygame.time.Clock()
        self.history = []

    def streaks(self, step):
        """ Short strokes carried along by the current: faster, longer and brighter mid-stream. """
        layer, rng = pygame.Surface((SIZE, SIZE), pygame.SRCALPHA), random.Random(2)
        for _ in range(230):
            x0, across, strength = rng.uniform(0, 2), rng.uniform(-0.88, 0.88), rng.random()
            speed = self.stream.layout["flow"] * (1 - BANK_SLOWDOWN * across ** 2)
            x = (x0 - speed * step * 0.1) % 2.0 - 1
            y = self.stream.centre(x) + across * self.stream.half_height(x)
            if any(math.dist((x, y), (rx, ry)) < r + 0.03 for rx, ry, r in self.stream.rocks):
                continue
            flow = self.stream.current((x, y)) * (0.25 + 0.35 * strength)
            pygame.draw.line(layer, (150, 210, 235, int(60 + 140 * strength)), px((x, y)),
                             px((x + flow[0], y + flow[1])), 1 + int(3 * strength))
        self.screen.blit(layer, (0, 0))

    def gauges(self, paddles):
        """ Corner panel: a left and a right bar per boat, up = paddling ahead, down = backing. """
        width, height, mid = 62 * len(paddles) + 12, 138, SIZE - 66
        panel = pygame.Surface((width, height), pygame.SRCALPHA)
        panel.fill((5, 20, 35, 200))
        self.screen.blit(panel, (SIZE - width - 8, SIZE - height - 8))

        def text(words, x, y, colour=(255, 255, 255)):
            image = self.font.render(words, True, colour)
            self.screen.blit(image, image.get_rect(center=(x, y)))

        for i, pair in enumerate(paddles):
            x = SIZE - width - 8 + 37 + 62 * i
            text("boat %d" % i, x, SIZE - 132, HULLS[i % len(HULLS)])
            pygame.draw.line(self.screen, (150, 160, 170), (x - 24, mid), (x + 24, mid), 1)
            for offset, label, power in zip((-12, 12), "LR", pair):
                size = int(40 * min(1.0, abs(power)))
                top = mid - size if power > 0 else mid
                pygame.draw.rect(self.screen, paddle_colour(power), (x + offset - 8, top, 16, size))
                text(label, x + offset, SIZE - 18)
        text("green: ahead   orange: backing", SIZE - width / 2 - 8, SIZE - height - 20)

    def draw(self, positions, headings, paddles, damage, targets=None, step=0, fps=10):
        """ positions, headings, paddles, damage: one per boat, in vehicle order.  damage 1.0 = broken. """
        self.history.append([tuple(float(c) for c in p) for p in positions])
        self.screen.blit(self.back, (0, 0))
        self.streaks(step)
        wake = pygame.Surface((SIZE, SIZE), pygame.SRCALPHA)
        recent = self.history[-25:]
        for i in range(len(positions)):
            for k in range(1, len(recent)):
                if math.dist(recent[k - 1][i], recent[k][i]) > 0.004:
                    pygame.draw.line(wake, (235, 250, 255, int(150 * k / len(recent))),
                                     px(recent[k - 1][i]), px(recent[k][i]), 1 + 5 * k // len(recent))
        self.screen.blit(wake, (0, 0))
        for i, position in enumerate(self.history[-1]):
            name, colour = "vehicle_%d" % i, HULLS[i % len(HULLS)]
            broken, docked = damage[i] >= 1.0, position[0] >= HARBOUR_X
            target = (targets or {}).get(name)
            if target is not None and not broken and not docked:     # where the planner is sending this boat
                tx, ty = px(target)
                pygame.draw.line(self.screen, colour, (tx - 5, ty - 5), (tx + 5, ty + 5), 2)
                pygame.draw.line(self.screen, colour, (tx - 5, ty + 5), (tx + 5, ty - 5), 2)
            h = headings[i]

            def at(forward, side, h=h, position=position):
                return px((position[0] + VEHICLE_SIZE * (forward * math.cos(h) - side * math.sin(h)),
                           position[1] + VEHICLE_SIZE * (forward * math.sin(h) + side * math.cos(h))))

            hull = [at(1.0, 0), at(0.4, 0.5), at(-0.8, 0.52), at(-0.8, -0.52), at(0.4, -0.5)]
            for side, power in zip((1, -1), paddles[i]):      # +1 is the left side of the boat
                reach = 0.9 + 0.8 * min(1.0, abs(power))          # a harder stroke reaches further out
                sweep = -0.7 * power                              # blade trails aft pushing ahead, leads when backing
                blade = at(sweep, side * reach)
                pygame.draw.line(self.screen, (235, 225, 200), at(0.0, side * 0.4), blade, 3)
                pygame.draw.circle(self.screen, paddle_colour(power), blade, 4 + int(4 * min(1.0, abs(power))))
            pygame.draw.polygon(self.screen, (170, 40, 40) if broken else colour, hull)
            pygame.draw.polygon(self.screen, (20, 30, 40), hull, 2)
            pygame.draw.circle(self.screen, (40, 55, 70), at(-0.2, 0), 5)
            lx, ly = px(position)
            label = self.font.render(str(i) + (" BROKEN" if broken else " in" if docked else ""), True, (255, 255, 255))
            self.screen.blit(label, (lx + 12, ly - 28))
            if 0 < damage[i] < 1:                              # health bar, shown once damaged
                pygame.draw.rect(self.screen, (60, 20, 20), (lx - 16, ly + 24, 32, 5))
                pygame.draw.rect(self.screen, (80, 220, 110) if damage[i] < 0.5 else (255, 150, 50),
                                 (lx - 16, ly + 24, int(32 * (1 - damage[i])), 5))
        self.gauges(paddles)
        arrived = sum(p[0] >= HARBOUR_X for p in self.history[-1])
        status = "step %d    in harbour %d/%d    broken %d    x = planner target" % (
            step, arrived, len(positions), sum(d >= 1.0 for d in damage))
        self.screen.blit(self.font.render(status, True, (255, 255, 255)), (10, 10))
        if self.window:
            pygame.event.pump()
            pygame.display.flip()
            self.clock.tick(fps)


def replay(path, gif=None, fps=10):
    log = json.loads(Path(path).read_text())
    view, frames, targets = StreamView(log["layout"], window=gif is None), [], {}
    calls = {c["step"]: c.get("targets") for c in log["calls"]}
    last = len(log["trajectory"]) - 1
    for step, positions in enumerate(log["trajectory"]):
        if calls.get(step) is not None:
            targets = calls[step]
        view.draw(positions, log["headings"][step], log["paddles"][min(step, len(log["paddles"]) - 1)],
                  log["damage"][step], targets, step, fps)
        if gif and (step % 2 == 0 or step == last):
            from PIL import Image
            data = pygame.image.tobytes(view.screen, "RGB")
            frames.append(Image.frombytes("RGB", (SIZE, SIZE), data).resize((600, 600)))
    if gif:
        frames[0].save(gif, save_all=True, append_images=frames[1:], duration=2000 // fps, loop=0)
        print("saved", gif)
    pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log")
    parser.add_argument("--gif")
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()
    replay(args.log, args.gif, args.fps)
