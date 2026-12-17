"""Read the default RoboReward five-grade score from a RoboRubric prefix."""

from math import isclose, isfinite

from training.robometer_client import ROBOMETER_REWARD_FORMULA, PrefixRewardClient


# Match RoboRubric 2529c0c benchmarking/model_clients/roborubric.py.
ROBOREWARD_SPEC = {
    "type": "score",
    "instructions": (
        "Given the task, assign a discrete progress score reward (1,2,3,4,5) "
        "for the robot in the video.\n"
        "Rubric for end-of-episode progress "
        "(judge only the final state without time limits):"
    ),
    "criteria": {
        "1": (
            "1 - No Success: Final state shows no goal-relevant change "
            "for the command."
        ),
        "2": (
            "2 - Minimal Progress: Final state shows a small but "
            "insufficient change toward the goal."
        ),
        "3": (
            "3 - Partial Completion: The final state shows good progress "
            "toward the goal but violates "
            "more than one requirement or a major requirement."
        ),
        "4": (
            "4 - Near Completion: Final state is correct in region and "
            "intent but misses a single minor requirement."
        ),
        "5": "5 - Perfect Completion: Final state satisfies all requirements.",
    },
}
QUESTION_ID = "progress"
STATE_PREFIX = "Task: "
SCORE_TEMPERATURE = 1.0
SCORE_LEGEND = {
    str(index): text for index, text in enumerate(ROBOREWARD_SPEC["criteria"].values())
}
SCORE_WEIGHTS = {key: int(key) / 4 for key in SCORE_LEGEND}


def roborubric_reward_config(model_id):
    """Record the reward semantics needed to decide replay compatibility."""
    return {
        "mode": "roborubric",
        "model_id": model_id,
        "formula": ROBOMETER_REWARD_FORMULA,
        "state_prefix": STATE_PREFIX,
        "question_id": QUESTION_ID,
        "question": ROBOREWARD_SPEC,
        "legend": SCORE_LEGEND,
        "temperature": SCORE_TEMPERATURE,
        "think_mode": "never",
        "weights": SCORE_WEIGHTS,
    }


class RoboRubricClient(PrefixRewardClient):
    """Score the last real frame in the complete ordered image prefix."""

    service_name = "RoboRubric"
    route = "/v1/systemone"
    requires_echo = False

    def check_health(self, health):
        super().check_health(health)
        if health.get("capability") != "systemone":
            raise ValueError("expected the systemone capability")
        temperatures = health.get("temperature_by_type")
        if not isinstance(temperatures, dict):
            raise ValueError("expected an object in temperature_by_type")
        score_temperature = temperatures.get("score")
        if type(score_temperature) not in (int, float) or score_temperature != SCORE_TEMPERATURE:
            raise ValueError(f"expected numeric score temperature {SCORE_TEMPERATURE}, got {score_temperature!r}")

    def request_fields(self, task, images):
        # The systemone score route uses the default no-thinking candidate readout.
        return {
            "state": STATE_PREFIX + task,
            "questions": {QUESTION_ID: ROBOREWARD_SPEC},
            "images": images,
        }

    def parse_score(self, result, image_count):
        """Use explicit zero-based keys to compute normalized expected progress."""
        answer = result["answers"][QUESTION_ID]
        legend, probabilities = answer["legend"], answer["probabilities"]
        if answer["type"] != "score" or legend != SCORE_LEGEND:
            raise ValueError("unexpected RoboReward score legend")
        if (
            not isinstance(probabilities, dict)
            or probabilities.keys() != SCORE_LEGEND.keys()
            or any(type(value) not in (int, float) or not 0 <= value <= 1 or not isfinite(value)
                   for value in probabilities.values())
            or not isclose(sum(probabilities.values()), 1.0, rel_tol=0, abs_tol=1e-6)
        ):
            raise ValueError("expected five normalized RoboReward probabilities")
        return {
            "legend": legend,
            "probabilities": probabilities,
            "raw_score": answer["score"],
            "progress": sum(SCORE_WEIGHTS[key] * probabilities[key] for key in SCORE_LEGEND),
        }
