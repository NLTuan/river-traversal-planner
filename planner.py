"""The naive LLM planner (the baseline): one call, current state in, one target per vehicle out."""
import dspy


class NextTargets(dspy.Signature):
    """Give each vehicle the point it should head for next in order to accomplish the mission."""
    mission: str = dspy.InputField()
    fleet_state: dict = dspy.InputField(desc="positions are (x, y), the world spans roughly -1 to 1 on each axis")
    targets: dict[str, tuple[float, float]] = dspy.OutputField(desc="vehicle name -> (x, y)")


naive_planner = dspy.Predict(NextTargets)
