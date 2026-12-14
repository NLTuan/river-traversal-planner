"""Side-by-side captioned replays of final-evaluation runs, for presenting the project:  python -m analysis.demo

Writes demo/NN_name.mp4 for each clip (also .gif for the official ones), demo/all.mp4 (the official clips in a row) and
demo/index.html (all clips with the full prompts), and the same page for the web under docs/.  Everything is replayed
from the logs in runs/final and runs/pilot2, so no model is needed.  Needs ffmpeg."""
import glob, html, json, os, re, shutil, subprocess, textwrap

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import matplotlib
import pygame
from PIL import Image, ImageDraw, ImageFont

from fleet.planning.checker import check
from fleet.planning.method import PROBLEMS, REVISE, TASK
from fleet.view import SIZE, StreamView

# the naive planner's instruction, as in fleet/planning/baselines.py
NAIVE = "Give each vehicle the point it should head for next in order to accomplish the mission."
WIDTH, HEIGHT, PANEL = 1200, 700, (600, 450)
FPS, STRIDE, CARD_SECONDS, END_SECONDS = 11.25, 3, 11, 3      # 11.25 frames/s: boats move at 3.4x real time
FONTS = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
BG, INK, MUTED, GOOD, BAD = (17, 24, 33), (240, 244, 248), (160, 172, 186), (96, 211, 130), (255, 110, 100)

NAMES = {"llm": "Naive LLM", "problems": "LLM told the known problems", "geometry_bestof": "LLM + geometry + checker + best of 3",
         "geometry_bestof_separate": "... + keep boats apart", "potential": "Potential field (no LLM)"}
SHORT = {"llm": "Mission + boat state. One request, four targets.",
         "problems": "Same, plus a written list of past failures (e.g. collisions).",
         "geometry_bestof": "Adds a view of banks and rocks; code checks 3 plans.",
         "geometry_bestof_separate": "Same, but a faulted boat is re-planned on its own.",
         "potential": "Hand-written rules, re-aimed every step. No prompt."}

# what each side actually does, in a few lines each (shown on the opening card and on the page)
VIEW = ("Geometry view: code turns the map into facts for each boat: room to each bank, where the channel goes ahead, "
        "rocks ahead, teammates nearby. No advice, nothing about the current.")
CHECKER = ("Checker: code draws a straight line from each boat to its target and reports any that hits a bank or rock, "
           "or any two boats that would collide. It never says how to fix them; the model revises, up to twice.")
BEST3 = ("Best of 3: the model writes three separate plans; the one with the fewest reported faults is kept and revised.")
DETAIL = {
    "llm": ["Gets the mission, the chart of banks and rocks, and each boat's position, heading and damage.",
            "One request returns four target points, carried out as they are. Nothing checks them."],
    "problems": ["The naive planner plus a written list of how earlier missions failed, for example that boats "
                 "starting close together crossed paths.",
                 "Problems only, no remedies. Nothing checks the plan."],
    "geometry_bestof": [VIEW, CHECKER, BEST3],
    "geometry_bestof_separate": ["Geometry view, checker and best of 3 as on the left, with two changes.",
                                 "The checker also flags boats that would pass within 0.05 of touching.",
                                 "Repair: only the faulted boat is re-planned, with the others' targets held fixed, "
                                 "up to six times per command."],
    "potential": ["Classical rules, no language model: head up the middle in single file, and get pushed away from banks, "
                  "rocks and other boats.", "It re-aims every 0.1 s; the LLM planners only every 2.5 s."],
}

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

# Other things tried, each against a comparison, after the official clips.  (short name, one line, what it does)
MORE = {
    "facts": ("LLM + facts", "Told how commands are carried out.",
              ["The naive planner plus timing, how the autopilot steers and the top speed.", "Words only; nothing checks the plan."]),
    "history": ("LLM + history", "Told where recent commands got each boat.",
                ["The naive planner plus the results of its last three commands.", "Words only; nothing checks the plan."]),
    "reasoning": ("LLM + reasoning", "Asked to think before answering.",
                  ["The naive planner, asked to reason about movement and teamwork first.", "Words only; nothing checks the plan."]),
    "predict": ("LLM + predict", "Says where each boat will end up, then sees.",
                ["The model predicts each boat's next position and is shown how wrong it was.", "Words only; nothing checks the plan."]),
    "review": ("LLM + self-review", "A second request looks for faults.",
               ["The naive planner, then the same model is asked to find and fix faults in its own targets.", "No code checks anything."]),
    "geometry": ("LLM + geometry only", "A view of banks and rocks per boat.", [VIEW, "Nothing checks the plan."]),
    "checker": ("LLM + checker only", "Code reports faults; the model revises.", [CHECKER]),
    "geometry_checker": ("LLM + geometry + checker", "One plan, checked and revised.", [VIEW, CHECKER]),
    "geometry_sequential": ("... one boat at a time", "One request per boat, lead boat first.",
                            ["Geometry view and checker, but each boat gets its own request and sees the targets already chosen.",
                             "The boats still move at the same time."]),
    "geometry_bestof_formation": ("... + formation faults", "The checker also faults poor single file.",
                                  ["The best variant, with targets that are not in single file about 0.2 apart also reported as faults.",
                                   "No fix is suggested."]),
    "cautious_nofacts": ("... + probe phase", "Plans every 0.5 s for the first 2.5 s.",
                         ["The best variant, called more often while the boats are still bunched.",
                          "After step 25 it commands every 2.5 s as usual."]),
    "geometry_bestof5": ("... best of 5", "Five plans instead of three.",
                         ["The best variant with five separate plans to choose from."]),
    "geometry_bestof_current": ("... + current readings", "Also told the water's velocity at each boat.",
                                ["The best variant plus a reading of the current where each boat is.",
                                 "Extra information the baseline does not get."]),
    "geometry_bestof_strategy": ("... + strategy menu", "Picks single file, staggered release or hold.",
                                 ["The best variant plus a short menu of named ways to organise the boats.",
                                  "The model chooses and carries it out itself."]),
}
for key, (name, short, detail) in MORE.items():
    NAMES[key], SHORT[key], DETAIL[key] = name, short, detail

# (name, root of the logs, variant compared against, variant tried, title, question, verdict)
BEST = "geometry_bestof"
EXTRAS = [
    ("facts", "final", "llm", "facts", "Telling it how commands work", "Does knowing how targets are carried out help?",
     "No clear gain."),
    ("history", "final", "llm", "history", "Showing it what happened before", "Can it learn from its last commands?",
     "No clear gain."),
    ("reasoning", "final", "llm", "reasoning", "Asking it to think first", "Does reasoning before answering help?",
     "No clear gain."),
    ("predict", "final", "llm", "predict", "Asking it to predict", "Does predicting where boats will end up help?",
     "Slightly higher, but within the uncertainty."),
    ("review", "pilot2", "llm", "review", "Letting it review itself", "Can the model catch its own mistakes?",
     "No clear gain, at twice the requests (pilot)."),
    ("geometry_vs_checker", "final", "geometry", "checker", "Geometry or checker alone", "Which piece helps by itself?",
     "Each helps a little; together they do more."),
    ("one_at_a_time", "final", "geometry_checker", "geometry_sequential", "Planning one boat at a time",
     "Is it easier to plan one boat at a time?", "No clear difference."),
    ("formation_faults", "pilot2", BEST, "geometry_bestof_formation", "Checking the formation",
     "Does reporting poor single file tighten the line?", "No gain (pilot)."),
    ("probe_phase", "pilot2", BEST, "cautious_nofacts", "Short cautious steps at the start",
     "Does planning more often at the start help?", "No gain, at higher cost (pilot)."),
    ("best_of_5", "pilot2", BEST, "geometry_bestof5", "Five plans instead of three", "Do more samples help?",
     "No gain, at more requests (pilot)."),
    ("current", "pilot2", BEST, "geometry_bestof_current", "Giving it the current", "Does knowing the water's push help?",
     "Within the uncertainty (pilot)."),
    ("strategy", "pilot2", BEST, "geometry_bestof_strategy", "A menu of strategies",
     "Does naming ways to organise the boats help?", "No gain (pilot)."),
]


def arrivals(root, planner):
    """ seed -> boats in on the stream maps, averaged over trials """
    found = {}
    for path in glob.glob("runs/%s/stream/%s/*.json" % (root, planner)):
        with open(path) as f:
            found.setdefault(int(re.search(r"seed(\d+)", path).group(1)), []).append(len(json.load(f)["docked"]))
    return {seed: sum(v) / len(v) for seed, v in found.items()}


def extra_clip(number, name, root, against, tried, title, tested, verdict):
    """ A clip on a typical map: the one where both sides' first trials are closest to their averages. """
    a, b = arrivals(root, against), arrivals(root, tried)
    seeds = sorted(set(a) & set(b))
    mean_a, mean_b = sum(a[s] for s in seeds) / len(seeds), sum(b[s] for s in seeds) / len(seeds)
    first = lambda planner, seed: len(load_log("stream", planner, seed, root)["docked"])
    seed = min(seeds, key=lambda s: (abs(first(against, s) - mean_a) + abs(first(tried, s) - mean_b), s))
    return dict(name=name, root=root, map=("stream", seed), planners=(against, tried),
                title="%d. %s" % (number, title), tested=tested,
                takeaway="%s Average over %d maps: %.2f vs %.2f boats." % (verdict, len(seeds), mean_a, mean_b))


def font(size, bold=False):
    return ImageFont.truetype(os.path.join(FONTS, "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size)


def write(draw, xy, words, size, colour=INK, bold=False, width=None, centre=False):
    """ text, wrapped to `width` characters; returns the y below it """
    x, y = xy
    for line in textwrap.wrap(words, width) if width else [words]:
        draw.text((x, y), line, font=font(size, bold), fill=colour, anchor="ma" if centre else "la")
        y += int(size * 1.4)
    return y


def load_log(variant, planner, seed, root="final"):
    path = sorted(glob.glob("runs/%s/%s/%s/*seed%d.json" % (root, variant, planner, seed)))[0]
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
        below = write(draw, (x, y + 30), NAMES[planner], 22, bold=True, width=40) + 8
        for point in DETAIL[planner]:
            below = write(draw, (x, below), point, 16, MUTED, width=56) + 9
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


def render(clip, stem, gif=True):
    variant, seed = clip["map"]
    panels = [Panel(p, load_log(variant, p, seed, clip.get("root", "final"))) for p in clip["planners"]]
    video = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                              "%dx%d" % (WIDTH, HEIGHT), "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt",
                              "yuv420p", "-crf", "23", stem + ".mp4"], stdin=subprocess.PIPE)
    put = lambda image, times=1: [video.stdin.write(image.tobytes()) for _ in range(times)]
    put(card(clip), round(CARD_SECONDS * FPS))
    end = max(p.last for p in panels)
    for step in list(range(0, end, STRIDE)) + [end]:
        for p in panels:
            p.advance(step)
        put(frame(clip, panels, False))
    put(frame(clip, panels, True), round(END_SECONDS * FPS))
    video.stdin.close()
    if video.wait():
        raise RuntimeError("ffmpeg failed on " + stem)
    if not gif:
        return
    ffmpeg("-i", stem + ".mp4", "-vf", "fps=10,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse",
           stem + ".gif")


def section(clip, stem, prefix):
    video = prefix + os.path.basename(stem) + ".mp4"
    sides = "".join("<li><b>%s</b><ul>%s</ul></li>" % (NAMES[p], "".join("<li>%s</li>" % html.escape(d) for d in DETAIL[p]))
                    for p in clip["planners"])
    return ("<h3>%s</h3><p><b>Tested:</b> %s</p><ul>%s</ul><video src='%s' controls muted loop playsinline "
            "preload=metadata></video><p><b>%s</b></p><p>Map: %s, seed %d.</p>" % (
                html.escape(clip["title"]), html.escape(clip["tested"]), sides, video, html.escape(clip["takeaway"]),
                *clip["map"]))


def page(path, official, others, prefix=""):
    prompts = [("Naive LLM (the whole instruction)", NAIVE),
               ("Improved variants (instruction)", TASK),
               ("Known problems, added in clip 2", PROBLEMS),
               ("Checker revision (instruction, with the faults found)", REVISE)]
    out = ["<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
           "<title>LLM fleet demo</title><style>body{font:16px/1.5 sans-serif;max-width:980px;margin:auto;padding:20px}"
           "video{width:100%}pre{white-space:pre-wrap;background:#f2f4f7;padding:12px}</style>"
           "<h1>LLM-guided boat convoy: demo clips</h1><h2>Main results</h2>"]
    out += [section(clip, stem, prefix) for clip, stem in official]
    out.append("<h2>Other things we tried</h2><p>Each map is chosen to be typical: the result shown is the closest to "
               "the average of the two planners compared, not a best case.  Clips marked (pilot) come from development "
               "runs on 10 or 20 maps with one trial each.</p>")
    out += [section(clip, stem, prefix) for clip, stem in others]
    out.append("<h2>Prompts</h2>" + "".join("<h3>%s</h3><pre>%s</pre>" % (t, html.escape(p)) for t, p in prompts))
    with open(path, "w") as f:
        f.write("".join(out))


if __name__ == "__main__":
    pygame.init()
    os.makedirs("demo", exist_ok=True), os.makedirs("docs/clips", exist_ok=True)
    clips = CLIPS + [extra_clip(len(CLIPS) + 1 + i, *extra) for i, extra in enumerate(EXTRAS)]
    done = []
    for number, clip in enumerate(clips, 1):
        stem = "demo/%02d_%s" % (number, clip["name"])
        render(clip, stem, gif=number <= len(CLIPS))
        shutil.copy(stem + ".mp4", "docs/clips/")
        done.append((clip, stem))
        print("saved", stem, clip["map"], clip["takeaway"], flush=True)
    with open("demo/list.txt", "w") as f:
        f.write("".join("file '%s.mp4'\n" % os.path.basename(stem) for _, stem in done[:len(CLIPS)]))
    ffmpeg("-f", "concat", "-safe", "0", "-i", "demo/list.txt", "-c", "copy", "demo/all.mp4")
    os.remove("demo/list.txt")
    page("demo/index.html", done[:len(CLIPS)], done[len(CLIPS):])
    page("docs/index.html", done[:len(CLIPS)], done[len(CLIPS):], "clips/")
    print("saved demo/index.html and docs/index.html")
