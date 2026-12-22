"""Score RoboRubric prefixes with the default or instruction-specific rubric."""

import json
from math import isclose, isfinite
from pathlib import Path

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
CUSTOM_RUBRIC_INSTRUCTIONS = (
    "Given the task, assign a discrete progress score reward for the robot in the video."
)
QUESTION_ID = "progress"
STATE_PREFIX = "Task: "
SCORE_TEMPERATURE = 1.0
SCORE_LEGEND = {
    str(index): text for index, text in enumerate(ROBOREWARD_SPEC["criteria"].values())
}
SCORE_WEIGHTS = {key: int(key) / 4 for key in SCORE_LEGEND}


def load_roborubric_rubric(path, robocasa_env_name, possible_instructions):
    """Select one matching task and normalize every exact prompt before sampling."""
    def reject_constant(value):
        raise ValueError(f"Nonstandard JSON constant: {value}")

    # Select the task without conflating duplicate JSONL entries.
    path = Path(path)
    if path.suffix not in (".json", ".jsonl"):
        raise ValueError("Expected a .json or .jsonl rubric file")
    with path.open(encoding="utf-8") as handle:
        records = (
            [json.load(handle, parse_constant=reject_constant)]
            if path.suffix == ".json"
            else [json.loads(line, parse_constant=reject_constant) for line in handle]
        )
    matches = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Expected a rubric JSON object")
        name = record.get("robocasa_env_name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Expected a nonempty robocasa_env_name")
        if name == robocasa_env_name:
            matches.append(record)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one rubric for {robocasa_env_name!r}, got {len(matches)}")
    record = matches[0]
    for field in ("method", "task_id"):
        if field == "task_id" and field not in record:
            continue
        if not isinstance(record.get(field), str) or not record[field].strip():
            raise ValueError(f"Expected a nonempty string for {field}")

    # Preserve verbatim instruction keys and descriptions in the replay contract.
    rubrics = record.get("rubrics_by_instruction")
    if not isinstance(rubrics, dict) or not rubrics:
        raise ValueError("Expected nonempty rubrics_by_instruction")
    normalized = {}
    for instruction, rubric in sorted(rubrics.items()):
        if not instruction.strip() or not isinstance(rubric, dict):
            raise ValueError(f"Invalid rubric entry for {instruction!r}")
        goal, levels = rubric.get("goal"), rubric.get("levels")
        if not isinstance(goal, str) or not goal.strip() or not isinstance(levels, list) or len(levels) < 2:
            raise ValueError(f"Expected a goal and at least two levels for {instruction!r}")
        criteria = {}
        for level, item in enumerate(levels, start=1):
            if (
                not isinstance(item, dict)
                or type(item.get("level")) is not int
                or item["level"] != level
                or not isinstance(item.get("description"), str)
                or not item["description"].strip()
            ):
                raise ValueError(f"Invalid level {level} for {instruction!r}")
            criteria[str(level)] = f"{level} - {item['description']}"
        normalized[instruction] = {
            "goal": goal,
            "question": {
                "type": "score",
                "instructions": CUSTOM_RUBRIC_INSTRUCTIONS,
                "criteria": criteria,
            },
            "legend": {str(i): text for i, text in enumerate(criteria.values())},
            "weights": {str(i): i / (len(levels) - 1) for i in range(len(levels))},
        }

    # Reject missing legal prompts before opening environments or contacting the service.
    if possible_instructions is not None:
        missing = possible_instructions - normalized.keys()
        if missing:
            raise ValueError(f"Missing rubric instructions: {sorted(missing)}")

    # Accept provenance inside the object or as individual top-level fields.
    provenance = record.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ValueError("Expected provenance to be a JSON object")
    for field in ("positive_rollout_id", "negative_rollout_id", "template", "offline_scoring_summary"):
        if field in record:
            if field in provenance and provenance[field] != record[field]:
                raise ValueError(f"Conflicting provenance for {field}")
            provenance[field] = record[field]
    json.dumps(provenance, allow_nan=False)
    return {
        "robocasa_env_name": robocasa_env_name,
        "task_id": record.get("task_id"),
        "method": record["method"],
        "normalized_rubrics": normalized,
        "provenance": provenance,
    }


def roborubric_reward_config(model_id, custom_rubric=None, synthesis_fields=None):
    """Record the reward semantics needed to decide replay compatibility."""
    if custom_rubric is not None:
        return {
            "mode": "roborubric",
            "rubric_mode": "custom_rubric",
            "model_id": model_id,
            "formula": ROBOMETER_REWARD_FORMULA,
            "state_prefix": STATE_PREFIX,
            "question_id": QUESTION_ID,
            "instructions": CUSTOM_RUBRIC_INSTRUCTIONS,
            "temperature": SCORE_TEMPERATURE,
            "think_mode": "never",
            "robocasa_env_name": custom_rubric["robocasa_env_name"],
            "task_id": custom_rubric["task_id"],
            "method": custom_rubric["method"],
            "rubrics_by_instruction": custom_rubric["normalized_rubrics"],
            "provenance": custom_rubric["provenance"],
            **(synthesis_fields or {}),
        }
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
        **(synthesis_fields or {}),
    }


class RoboRubricClient(PrefixRewardClient):
    """Score the last real frame in the complete ordered image prefix."""

    service_name = "RoboRubric"
    route = "/v1/systemone"
    requires_echo = False

    def __init__(self, url, model_id, timeout, workers, *, record_dir=None, custom_rubric=None):
        self._specs_by_instruction = None if custom_rubric is None else custom_rubric["normalized_rubrics"]
        super().__init__(url, model_id, timeout, workers, record_dir=record_dir)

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
        # Never share a mutable current question across concurrent workers.
        question = ROBOREWARD_SPEC
        if self._specs_by_instruction is not None:
            if task not in self._specs_by_instruction:
                raise ValueError(f"Unknown task instruction for custom rubric: {task!r}")
            question = self._specs_by_instruction[task]["question"]
        return {
            "state": STATE_PREFIX + task,
            "questions": {QUESTION_ID: question},
            "images": images,
        }

    def parse_score(self, result, image_count, task=None):
        """Use explicit zero-based keys to compute normalized expected progress."""
        expected, weights = SCORE_LEGEND, SCORE_WEIGHTS
        if self._specs_by_instruction is not None:
            if task not in self._specs_by_instruction:
                raise ValueError(f"Unknown task instruction for custom rubric: {task!r}")
            spec = self._specs_by_instruction[task]
            expected, weights = spec["legend"], spec["weights"]
        answer = result["answers"][QUESTION_ID]
        legend, probabilities = answer["legend"], answer["probabilities"]
        if answer["type"] != "score" or legend != expected:
            raise ValueError("unexpected RoboReward score legend")
        if (
            not isinstance(probabilities, dict)
            or probabilities.keys() != expected.keys()
            or any(type(value) not in (int, float) or not 0 <= value <= 1 or not isfinite(value)
                   for value in probabilities.values())
            or not isclose(sum(probabilities.values()), 1.0, rel_tol=0, abs_tol=1e-6)
        ):
            raise ValueError(f"expected {len(expected)} normalized RoboReward probabilities")
        score = {
            "legend": legend,
            "probabilities": probabilities,
            "raw_score": answer["score"],
            "progress": sum(weights[key] * probabilities[key] for key in expected),
        }
        if self._specs_by_instruction is not None:
            score["num_levels"] = len(expected)
        return score
