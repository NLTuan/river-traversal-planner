"""Side-by-side captioned replays of final-evaluation runs, for presenting the project:  python demo.py

Writes demo/NN_name.mp4 and .gif for each clip, demo/all.mp4 (the clips in a row) and demo/index.html (clips with the
full prompts).  Everything is replayed from the logs in runs/final, so no model is needed.  Needs ffmpeg."""
import glob, html, json, os, subprocess, textwrap

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import matplotlib
import pygame
from PIL import Image, ImageDraw, ImageFont

from fleet.planning.checker import check
from fleet.planning.method import PROBLEMS, REVISE, TASK
from view import SIZE, StreamView

# the naive planner's instruction, as in fleet/planning/baselines.py
NAIVE = "Give each vehicle the point it should head for next in order to accomplish the mission."
WIDTH, HEIGHT, PANEL = 1200, 700, (600, 450)
FPS, STRIDE, CARD_SECONDS, END_SECONDS = 15, 3, 6, 3
FONTS = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
BG, INK, MUTED, GOOD, BAD = (17, 24, 33), (240, 244, 248), (160, 172, 186), (96, 211, 130), (255, 110, 100)

NAMES = {"llm": "Naive LLM", "problems": "LLM told the known problems", "geometry_bestof": "LLM + geometry + checker + best of 3",
         "geometry_bestof_separate": "... + keep boats apart", "potential": "Potential field (no LLM)"}
SHORT = {"llm": "Mission + boat state. One request, four targets.",
         "problems": "Same, plus a written list of past failures (e.g. collisions).",
         "geometry_bestof": "Adds a view of banks and rocks; code checks 3 plans.",
         "geometry_bestof_separate": "Same, but a faulted boat is re-planned on its own.",
         "potential": "Hand-written rules, re-aimed every step. No prompt."}

CLIPS = [
    dict(name="baseline_vs_best", map=("stream", 11), planners=("llm", "geometry_bestof"),
         title="1. Same model, same map: naive prompt vs. checked plans",
         tested="Does handing geometry to code (a view of the map + a checker) help the same small model?",
         takeaway="All four arrive, against none. Average over 25 maps: 1.64 vs 0.32 boats."),
    dict(name="words_do_not_help", map=("stream", 12), planners=("problems", "geometry_bestof"),
         title="2. Telling the model about its failures is not enough",
         tested="Is a written warning enough, or does the plan need to be checked?",
         takeaway="The warning did not stop the crashes. Average over 25 maps: 0.44 vs 1.64 boats."),
    dict(name="keep_boats_apart", map=("stream", 17), planners=("geometry_bestof", "geometry_bestof_separate"),
         title="3. Repairing one boat at a time to keep boats apart",
         tested="Boats hitting each other is a leading cause of damage. Can a targeted repair remove it?",
         takeaway="A good case. Over 25 maps: fewer boat hits, but boats in is statistically tied."),
    dict(name="held_out_success", map=("stream_test", 0), planners=("llm", "geometry_bestof"),
         title="4. A held-out map: sharper bends, stronger current",
         tested="Does the method still work on a map recipe it was never developed on?",
         takeaway="It carries over here, but on average only 0.66 of 4 boats arrive on held-out maps."),
    dict(name="failure", map=("stream_test", 3), planners=("geometry_bestof", "potential"),
         title="5. Failure: the best LLM variant against simple hand-written rules",
         tested="How far is the LLM planner from a classical controller?",
         takeaway="The LLM loses every boat. Much of the gap is commanding every 2.5 s, not every step."),
]


def font(size, bold=False):
    return ImageFont.truetype(os.path.join(FONTS, "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size)


def write(draw, xy, words, size, colour=INK, bold=False, width=None, centre=False):
    """ text, wrapped to `width` characters; returns the y below it """
    x, y = xy
    for line in textwrap.wrap(words, width) if width else [words]:
        draw.text((x, y), line, font=font(size, bold), fill=colour, anchor="ma" if centre else "la")
        y += int(size * 1.4)
    return y


def load_log(variant, planner, seed):
    path = sorted(glob.glob("runs/final/%s/%s/*seed%d.json" % (variant, planner, seed)))[0]
    with open(path) as f:
        return json.load(f)


class Panel:
    """ one logged run, drawn step by step with the project's own viewer """

    def __init__(self, planner, log):
        self.planner, self.log, self.step, self.targets, self.note, self.command = planner, log, -1, {}, "", 0
        self.view = StreamView(log["layout"], window=False)
        self.view.gauges = lambda paddles: None
        self.calls = {c["step"]: c for c in log["calls"]}
        self.last = len(log["trajectory"]) - 1

    def advance(self, to):
        log = self.log
        while self.step < min(to, self.last):
            self.step += 1
            call = self.calls.get(self.step)
            if call and call.get("targets") is not None:
                self.targets, self.command = call["targets"], self.command + 1
                if self.planner != "potential":
                    faults = len(check(call["state"], call["targets"]))
                    self.note = "command %d: %s" % (self.command, "no faults the checker can see" if not faults else
                                                    "%d fault%s in this plan" % (faults, "s" * (faults > 1)))
            self.view.draw(log["trajectory"][self.step], log["headings"][self.step],
                           log["paddles"][min(self.step, len(log["paddles"]) - 1)], log["damage"][self.step],
                           self.targets, self.step)

    def image(self):
        data = pygame.image.tobytes(self.view.screen, "RGB")
        return Image.frombytes("RGB", (SIZE, SIZE), data).crop((0, 100, SIZE, 700)).resize(PANEL)


def card(clip):
    """ the opening still: what was tested and what each side was given """
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    y = write(draw, (60, 50), clip["title"], 32, bold=True, width=58)
    y = write(draw, (60, y + 20), "Tested: " + clip["tested"], 22, MUTED, width=85)
    mission = ("Mission given to every planner: bring as many of the 4 boats as possible upstream into the harbour, in "
               "single file about 0.2 apart; hitting a bank, rock or boat can break a boat.")
    y = write(draw, (60, y + 25), mission, 20, width=92)
    for side, planner in enumerate(clip["planners"]):
        x = 60 + side * 570
        below = write(draw, (x, y + 40), NAMES[planner], 23, bold=True, width=38)
        write(draw, (x, below + 10), SHORT[planner], 20, MUTED, width=44)
    write(draw, (60, 650), "x = where the planner is sending a boat.   Red hull = broken.", 18, MUTED)
    return image


def frame(clip, panels, finished):
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    write(draw, (20, 14), clip["title"], 26, bold=True)
    write(draw, (20, 56), "Tested: " + clip["tested"], 18, MUTED)
    for side, panel in enumerate(panels):
        x = side * PANEL[0]
        write(draw, (x + 300, 92), NAMES[panel.planner], 21, bold=True, centre=True)
        write(draw, (x + 300, 122), SHORT[panel.planner], 15, MUTED, centre=True)
        image.paste(panel.image(), (x, 150))
        arrived, broken = len(panel.log["docked"]), len(panel.log["broken"])
        now_in = sum(step <= panel.step for step in panel.log["docked"].values())
        now_broken = sum(step <= panel.step for step in panel.log["broken"].values())
        write(draw, (x + 300, 608), "in harbour %d   broken %d   t = %.1f s" % (now_in, now_broken, panel.step * 0.1), 19,
              GOOD if now_in else BAD if now_broken else INK, bold=True, centre=True)
        write(draw, (x + 300, 636), panel.note, 15, MUTED, centre=True)
        if finished:
            draw.rectangle((x + 150, 160, x + 450, 204), fill=BG)
            write(draw, (x + 300, 168), "%d of 4 in, %d broken" % (arrived, broken), 23,
                  GOOD if arrived >= 3 else BAD if arrived == 0 else INK, bold=True, centre=True)
    draw.line((600, 92, 600, 655), fill=(60, 72, 88), width=2)
    if finished:
        write(draw, (600, 668), clip["takeaway"], 20, bold=True, centre=True)
    return image


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def render(clip, stem):
    variant, seed = clip["map"]
    panels = [Panel(p, load_log(variant, p, seed)) for p in clip["planners"]]
    video = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                              "%dx%d" % (WIDTH, HEIGHT), "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt",
                              "yuv420p", "-crf", "23", stem + ".mp4"], stdin=subprocess.PIPE)
    put = lambda image, times=1: [video.stdin.write(image.tobytes()) for _ in range(times)]
    put(card(clip), CARD_SECONDS * FPS)
    end = max(p.last for p in panels)
    for step in list(range(0, end, STRIDE)) + [end]:
        for p in panels:
            p.advance(step)
        put(frame(clip, panels, False))
    put(frame(clip, panels, True), END_SECONDS * FPS)
    video.stdin.close()
    if video.wait():
        raise RuntimeError("ffmpeg failed on " + stem)
    ffmpeg("-i", stem + ".mp4", "-vf", "fps=10,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse",
           stem + ".gif")


def page(stems):
    prompts = [("Naive LLM (the whole instruction)", NAIVE),
               ("Improved variants (instruction)", TASK),
               ("Known problems, added in clip 2", PROBLEMS),
               ("Checker revision (instruction, with the faults found)", REVISE)]
    out = ["<!doctype html><meta charset=utf-8><title>LLM fleet demo</title><style>body{font:16px/1.5 sans-serif;"
           "max-width:980px;margin:auto;padding:20px}img{width:100%%}pre{white-space:pre-wrap;background:#f2f4f7;"
           "padding:12px}</style><h1>LLM-guided boat convoy: demo clips</h1>"]
    for clip, stem in zip(CLIPS, stems):
        out.append("<h2>%s</h2><p><b>Tested:</b> %s</p><ul>%s</ul><img src='%s.gif'><p><b>%s</b></p><p>Map: %s, seed %d."
                   " <a href='%s.mp4'>Video</a></p>" % (
                       html.escape(clip["title"]), html.escape(clip["tested"]),
                       "".join("<li><b>%s:</b> %s</li>" % (NAMES[p], SHORT[p]) for p in clip["planners"]),
                       os.path.basename(stem), html.escape(clip["takeaway"]), *clip["map"], os.path.basename(stem)))
    out.append("<h2>Prompts</h2>" + "".join("<h3>%s</h3><pre>%s</pre>" % (t, html.escape(p)) for t, p in prompts))
    with open("demo/index.html", "w") as f:
        f.write("".join(out))


if __name__ == "__main__":
    pygame.init()
    os.makedirs("demo", exist_ok=True)
    stems = []
    for number, clip in enumerate(CLIPS, 1):
        stems.append("demo/%02d_%s" % (number, clip["name"]))
        render(clip, stems[-1])
        print("saved", stems[-1])
    with open("demo/list.txt", "w") as f:
        f.write("".join("file '%s.mp4'\n" % os.path.basename(s) for s in stems))
    ffmpeg("-f", "concat", "-safe", "0", "-i", "demo/list.txt", "-c", "copy", "demo/all.mp4")
    os.remove("demo/list.txt")
    page(stems)
    print("saved demo/all.mp4 and demo/index.html")
