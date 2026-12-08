"""The improved LLM planner: the naive baseline's model and controller, plus eleven things that can be switched on.

facts      how commands are carried out (timing, the autopilot's limits, top speed)
history    where the last few commands actually got each boat
reasoning  the model reasons about movement and about the boats as a team before it gives targets
review     a second call to the same model looks for faults in the proposed targets and revises them
problems   a list of what went wrong in earlier development runs (the problems only, no remedies)
checker    code looks for colliding or blocked paths and the model revises its targets (the code suggests nothing)
samples    with the checker: the model writes several plans and the least faulted one is used (best of N)
geometry   a per-boat summary of the chart and teammates (room to banks, channel ahead, rocks ahead), no advice
strategy   a short list of named ways to organise the boats (single file, staggered release, hold); the model picks one
current    the speed and direction of the water at each sailing boat (a reading, no advice)
predict    the model says where each boat will be at the next command, then sees how wrong it was and adjusts

All of these variants are also told that the boats move at the same time.

Nothing here computes routes, offsets or corrections: all of that is left to the model.  The checker (checker.py)
computes faults in the model's plan, but not how to fix them.  Unless the current switch is on,
it is not given the water current (the baseline never is).
"""
import dspy
import numpy as np

from fleet.planning.checker import check
from fleet.world.fleet_world import FORMATION_SPACING

HISTORY = 3             # how many past commands the planner is shown
REVISIONS = 2           # how many times the model may revise targets the checker faults
SAMPLES = 3             # plans written per command by the best-of-N variant
REPAIRS = 6             # per-boat repairs allowed per command (each a call about one boat, the others' targets fixed)
MARGIN = 0.05           # with the margin switch, paths must also stay this far from touching
PROBE_EVERY, PROBE_UNTIL = 5, 25      # probe phase: a command every 5 steps until step 25, then the normal interval
LOOK_AHEAD = (0.25, 0.5, 0.75, 1.0)
NEARBY = 0.4            # teammates this close are listed in a boat's local view

OUTPUT = "vehicle name -> (x, y), or null for none"
STATE = "positions are (x, y), the world spans roughly -1 to 1 on each axis"
FACTS = ("New targets are asked for every %.1f seconds and replace the old ones.  Until then an autopilot on each boat "
         "heads straight for its target.  It does not avoid banks, rocks or other boats and does not allow for "
         "anything that pushes the boat off its line.  Top speed through the water is %.1f units per second.")
TASK = ("Give each vehicle the point it should head for next in order to accomplish the mission.  All vehicles move "
        "at the same time.")
# Compiled from failed runs on development maps.  Keep these as problems: no remedies, distances or routes.
PROBLEMS = """Seen in earlier missions of this kind, most of which failed:
- Many boats were damaged or broken before the second command: they start close together, and their paths to the first targets crossed or met.
- Collisions between boats did more damage than banks and rocks together.
- Boats sent to the same or nearly the same point ran into each other.
- Straight lines to distant targets often crossed a bank where the stream bends, or a rock.
- A boat sent behind or across a teammate ran into it.
- Boats often did not get to where they were sent by the next command."""
# A menu of named strategies the model may choose from and carry out itself.  Descriptions say what each one is, with
# no distances, offsets or routes.
STRATEGIES = """single file: the boats form one line along the stream.  The lead boat heads up the stream, and every other boat heads for the place of the boat directly ahead of it, so the line follows its leader.
staggered release: boats leave one at a time.  The lead boat advances while the others stay where they are until it has cleared them, then the next one goes.
hold: a boat that should stay put is given its own current position as its target.  A boat given no target stops paddling and drifts with the water.
Choose the strategy that suits the situation now; you may change strategy between commands, and mix them for different boats."""
USE_HISTORY = ("  The history shows what earlier commands actually did; use it to judge how the boats will really "
               "respond to the next one.")
THINK = ("  Plan the vehicles as one team.  Before giving targets, work out how far each can get before the next "
         "command, what could stop it ending up where it is sent, who leads and who follows, and where each "
         "teammate's path will take it.  Keep this under 200 words.")
REVISE = ("A check of your proposed targets against the chart and the boats' positions found the problems listed.  Give "
          "targets that avoid them and still accomplish the mission.  All vehicles move at the same time.  A target is "
          "only where a vehicle heads until the next command, not its final destination.")
EXPECT = ("  Also say where you expect each vehicle to actually be when targets are next asked for.  Compare your last "
          "expectations with where the vehicles really ended up, and adjust both your expectations and your targets.")
REVIEW = ("Check the proposed targets before they are carried out.  Look for any vehicle whose path to its target "
          "would hit a bank, a rock or another vehicle, vehicles sent to the same place or crossing paths, and "
          "anything against the mission.  All vehicles move at the same time.  A target is only where a vehicle heads "
          "until the next command, not its final destination.  Then give the targets to use, changing only what needs "
          "changing.")


def local_view(fleet_state):
    """ The chart and the other boats as seen from each sailing boat.  Only rearranges what the planner already has. """
    chart = fleet_state["banks"]
    xs = [p["x"] for p in chart]
    south = lambda x: float(np.interp(x, xs, [p["south_y"] for p in chart]))
    north = lambda x: float(np.interp(x, xs, [p["north_y"] for p in chart]))
    boats = fleet_state["vehicles"]
    view = {}
    for name, boat in boats.items():
        if boat["status"] != "sailing":
            continue
        x, y = boat["position"]
        near = {}
        for other, b in boats.items():
            if other != name and b["status"] != "in harbour":
                dx, dy = b["position"][0] - x, b["position"][1] - y
                if (dx ** 2 + dy ** 2) ** 0.5 < NEARBY:
                    near[other] = {"ahead_by": round(dx, 2), "north_by": round(dy, 2),
                                   "distance": round((dx ** 2 + dy ** 2) ** 0.5, 2),
                                   "status": b["status"]}
        view[name] = {
            "room_to_south_bank": round(y - south(x), 2), "room_to_north_bank": round(north(x) - y, 2),
            "channel_ahead [x, south_y, north_y]": [[round(min(x + d, 1.0), 2), round(south(min(x + d, 1.0)), 2),
                                                     round(north(min(x + d, 1.0)), 2)] for d in LOOK_AHEAD],
            "rocks_ahead": [{"at": r["at"], "ahead_by": round(r["at"][0] - x, 2),
                             "north_by": round(r["at"][1] - y, 2), "radius": r["radius"]}
                            for r in fleet_state["rocks"] if 0 < r["at"][0] - x < LOOK_AHEAD[-1] + 0.1],
            "teammates_nearby": near}
    return view


REPAIR_ONE = ("A check of the current targets found the problems listed for the vehicle named in `vehicle`.  Give that "
              "vehicle a new target that avoids them and still accomplishes the mission.  The other vehicles' targets, in "
              "`planned_so_far`, stay as they are.  All vehicles move at the same time.  A target is only where a vehicle "
              "heads until the next command, not its final destination.")
TASK_ONE = ("Give the vehicle named in `vehicle` the point it should head for next in order to accomplish the "
            "mission.  The vehicles are planned one at a time, from the one furthest up the stream; those already "
            "planned this command are listed with their targets, and the rest will be planned after this one.  All "
            "vehicles move at the same time.")


def signature(instructions, facts, history, extra_inputs=(), extra_outputs=(), predict=False, problems=False,
              geometry=False, current=False, strategy=False, no_strategy_output=False, single=False):
    fields = {"mission": (str, dspy.InputField())}
    if facts:
        fields["how_commands_work"] = (str, dspy.InputField())
    if problems:
        fields["known_problems"] = (str, dspy.InputField())
    if history:
        fields["history"] = (list, dspy.InputField(desc="earlier commands and their results, oldest first"))
    if predict:
        fields["last_expectation"] = (dict, dspy.InputField(
            desc="what you expected of the last command against what happened; empty on the first command"))
    fields["fleet_state"] = (dict, dspy.InputField(desc=STATE))
    if geometry:
        fields["local_view"] = (dict, dspy.InputField(
            desc="for each sailing vehicle: room to the banks, the channel ahead, rocks ahead and nearby vehicles, "
                 "worked out from the same chart and positions"))
    if strategy:
        fields["strategies"] = (str, dspy.InputField(desc="ways of organising the vehicles that you may use"))
    if current:
        fields["water_current"] = (dict, dspy.InputField(
            desc="for each sailing vehicle: the velocity (x, y) of the water at its position, which pushes it"))
    if single:
        fields["vehicle"] = (str, dspy.InputField(desc="the vehicle to give a target now"))
        fields["planned_so_far"] = (dict, dspy.InputField(desc="targets already chosen this command for the vehicles planned before this one"))
    for name, kind, desc in extra_inputs:
        fields[name] = (kind, dspy.InputField(desc=desc))
    for name, kind, desc in extra_outputs:
        fields[name] = (kind, dspy.OutputField(desc=desc))
    if strategy and not no_strategy_output:
        fields["strategy"] = (str, dspy.OutputField(desc="which strategy you are using for each vehicle, briefly"))
    if single:
        fields["target"] = (tuple[float, float] | None, dspy.OutputField(desc="(x, y) for this vehicle, or null for none"))
    else:
        fields["targets"] = (dict[str, tuple[float, float] | None], dspy.OutputField(desc=OUTPUT))
    if predict:
        fields["expected"] = (dict[str, tuple[float, float] | None], dspy.OutputField(
            desc="vehicle name -> (x, y) where it will be when targets are next asked for"))
    return dspy.Signature(fields, instructions)


class Planner:
    uses_llm = True

    def __init__(self, facts=False, history=False, reasoning=False, review=False, predict=False,
                 problems=False, checker=False, samples=1, geometry=False, current=False, strategy=False,
                 formation=False, sequential=False, probe=False, repair=False, margin=False, seconds_per_command=2.5,
                 top_speed=0.5):
        self.use_facts, self.use_history, self.review, self.predict = facts, history, review, predict
        self.problems, self.checker, self.samples, self.geometry = problems, checker, samples, geometry
        self.current, self.strategy, self.formation, self.sequential = current, strategy, formation, sequential
        self.probe, self.repair, self.margin = probe, repair, margin
        self.revise = dspy.Predict(signature(
            REVISE, facts, history, problems=problems, geometry=geometry, current=current, strategy=strategy, no_strategy_output=True, extra_inputs=[
                ("proposed_targets", dict, "the targets that were checked"),
                ("problems_found", list, "faults the check found")]))
        self.top_speed = top_speed
        self.set_interval(seconds_per_command)
        task = TASK + (USE_HISTORY if history else "") + (EXPECT if predict else "")
        if reasoning:
            self.plan = dspy.ChainOfThought(signature(task + THINK, facts, history, predict=predict, problems=problems,
                                                                geometry=geometry, current=current, strategy=strategy))
        else:
            self.plan = dspy.Predict(signature(task, facts, history, predict=predict, problems=problems,
                                                    geometry=geometry, current=current, strategy=strategy))
        if sequential:
            self.plan_one = dspy.Predict(signature(task.replace(TASK, TASK_ONE), facts, history, predict=predict,
                                                   problems=problems, geometry=geometry, current=current,
                                                   strategy=strategy, no_strategy_output=True, single=True))
        if repair:
            self.repair_one = dspy.Predict(signature(
                REPAIR_ONE, facts, history, problems=problems, geometry=geometry, current=current, strategy=strategy,
                no_strategy_output=True, single=True, extra_inputs=[
                    ("current_target", list, "where this vehicle is currently set to head"),
                    ("problems_found", list, "faults the check found involving this vehicle")]))
        self.check = dspy.Predict(signature(
            REVIEW, facts, history, extra_inputs=[("proposed_targets", dict, "the targets under review")],
            extra_outputs=[("problems", str, "what is wrong with the proposal, briefly")], problems=problems,
            geometry=geometry, current=current, strategy=strategy, no_strategy_output=True))
        self.reset()

    def set_interval(self, seconds):
        """ The time between commands, as stated to the model. """
        self.facts = FACTS % (seconds, self.top_speed)

    def reset(self):
        """ Forget everything: call before each run. """
        self.history, self.targets, self.expected, self.before = [], {}, {}, None

    def remember(self, boats):
        """ Records what the targets in force since the last call did to each boat. """
        if self.before is not None:
            entry = {}
            for name, boat in boats.items():
                old = self.before[name]
                if old["status"] != "sailing":
                    continue
                entry[name] = {"was_at": old["position"], "sent_to": self.targets.get(name),
                               "ended_at": boat["position"], "status": boat["status"]}
                if "damage" in boat:
                    entry[name]["damage_gained"] = round(boat["damage"] - old["damage"], 2)
                if self.expected.get(name) is not None:
                    entry[name]["expected_at"] = self.expected[name]
            self.history = (self.history + [entry])[-HISTORY:]
        self.before = boats

    def gap(self, step, normal):
        """ Steps until the next command: short at the start in the probe phase, otherwise the normal interval. """
        return PROBE_EVERY if self.probe and step < PROBE_UNTIL else normal

    def faults(self, state, targets):
        return check(state, targets, spacing=FORMATION_SPACING if self.formation else None,
                     margin=MARGIN if self.margin else 0.0)

    def repair_plan(self, inputs, targets, notes):
        """ Fix the plan one boat at a time: the boat with most faults is asked for a new target, the rest held fixed. """
        state = inputs["fleet_state"]
        boats = state["vehicles"]
        faults = self.faults(state, targets)
        notes["checks"] = [faults]
        best, fewest, tries = dict(targets), len(faults), {}
        for _ in range(REPAIRS):
            if not faults:
                break
            if self.margin:         # collisions between boats first
                pool = [f for f in faults if "collide" in f or "touching" in f] or faults
            else:
                pool = faults
            count = {n: sum(n in f for f in pool) for n in boats if boats[n]["status"] == "sailing" and tries.get(n, 0) < 2}
            count = {n: c for n, c in count.items() if c}
            if not count:
                break
            who = max(count, key=lambda n: (count[n], -boats[n]["position"][0]))
            tries[who] = tries.get(who, 0) + 1
            try:
                point = self.repair_one(**inputs, vehicle=who, current_target=list(targets[who]) if targets.get(who) else [],
                                        planned_so_far={n: p for n, p in targets.items() if n != who and p is not None},
                                        problems_found=[f for f in faults if who in f]).target
            except Exception as error:
                notes["revise_error"] = "%s: %s" % (type(error).__name__, str(error)[:200])
                break
            trial = {n: p for n, p in targets.items() if n != who}
            if point is not None:
                trial[who] = tuple(point)
            after = self.faults(state, trial)
            notes["checks"].append(after)
            if len(after) <= len(faults):
                targets, faults = trial, after
            if len(after) <= fewest:
                best, fewest = trial, len(after)
        return best

    def propose(self, inputs, config=None):
        """ One plan for all the boats; or, if sequential, one boat at a time with the earlier boats' targets shown. """
        extra = {"config": config} if config else {}
        if not self.sequential:
            return self.plan(**inputs, **extra)
        boats = inputs["fleet_state"]["vehicles"]
        order = sorted((n for n, b in boats.items() if b["status"] == "sailing"), key=lambda n: (-boats[n]["position"][0], n))
        planned = {}
        for name in order:
            point = self.plan_one(**inputs, vehicle=name, planned_so_far=dict(planned), **extra).target
            if point is not None:
                planned[name] = tuple(point)
        return dspy.Prediction(targets=planned)

    def __call__(self, mission, fleet_state):
        boats = {name: {k: v for k, v in boat.items() if k != "current_here"}
                 for name, boat in fleet_state["vehicles"].items()}
        water = {name: [round(float(c), 2) for c in boat["current_here"]]
                 for name, boat in fleet_state["vehicles"].items() if boat["status"] == "sailing"}
        self.remember(boats)
        inputs = {"mission": mission, "fleet_state": {**fleet_state, "vehicles": boats}}
        if self.use_facts:
            inputs["how_commands_work"] = self.facts
        if self.problems:
            inputs["known_problems"] = PROBLEMS
        if self.use_history:
            inputs["history"] = self.history
        if self.strategy:
            inputs["strategies"] = STRATEGIES
        if self.current:
            inputs["water_current"] = water
        if self.geometry:
            inputs["local_view"] = local_view(inputs["fleet_state"])
        if self.predict:
            inputs["last_expectation"] = self.history[-1] if self.expected else {}
        self.expected = {}          # stays empty if this call fails
        answer = self.propose(inputs)
        targets, notes = dict(answer.targets), {}
        if getattr(answer, "strategy", None):
            notes["strategy"] = str(answer.strategy)
        if getattr(answer, "reasoning", None):
            notes["reasoning"] = str(answer.reasoning)
        if self.predict:
            self.expected = notes["expected"] = dict(answer.expected)
        if self.review:
            notes["proposed"] = targets
            try:
                checked = self.check(**inputs, proposed_targets=targets)
                targets, notes["problems"] = dict(checked.targets), checked.problems
            except Exception as error:          # unusable review: carry out the proposal
                notes["review_error"] = "%s: %s" % (type(error).__name__, str(error)[:200])
        if self.checker:
            candidates = [targets]
            rollout = getattr(dspy.settings.lm, "kwargs", {}).get("rollout_id") or 0
            for k in range(1, self.samples):        # independent plans: a different cache slot each
                try:
                    candidates.append(dict(self.propose(inputs, {"rollout_id": rollout * 1000 + k}).targets))
                except Exception as error:
                    notes["sample_error"] = "%s: %s" % (type(error).__name__, str(error)[:200])
            faults = [self.faults(inputs["fleet_state"], t) for t in candidates]
            pick = min(range(len(faults)), key=lambda i: len(faults[i]))        # ties go to the earliest plan
            if self.samples > 1:
                notes["samples"] = [len(f) for f in faults]
            targets = candidates[pick]
            notes["proposed"], notes["checks"] = candidates[0], [faults[pick]]
            best, fewest = targets, len(faults[pick])
            if self.repair:
                notes["checks"] = [faults[pick]]
                best = self.repair_plan(inputs, targets, notes)
                notes["checks"] = notes["checks"] or [faults[pick]]
                fewest = -1
            while not self.repair and notes["checks"][-1] and len(notes["checks"]) <= REVISIONS:
                try:
                    targets = dict(self.revise(**inputs, proposed_targets=targets,
                                               problems_found=notes["checks"][-1]).targets)
                except Exception as error:      # unusable revision: carry out what we have
                    notes["revise_error"] = "%s: %s" % (type(error).__name__, str(error)[:200])
                    break
                notes["checks"].append(self.faults(inputs["fleet_state"], targets))
                if len(notes["checks"][-1]) <= fewest:
                    best, fewest = targets, len(notes["checks"][-1])
            targets = best          # revisions can make things worse: use the model's least faulted attempt
        self.targets = {name: point for name, point in targets.items() if point is not None}
        return dspy.Prediction(targets=targets, notes=notes)
