"""Enumerate native target prompts for BC export and static rubric coverage."""

from types import SimpleNamespace

from robocasa.models.objects.kitchen_object_utils import OBJ_CATEGORIES
from robocasa.utils import object_utils as ou


def _counter_to_cabinet_instructions():
    # Match sample_kitchen_object_helper across the two default registries.
    for category, registries in OBJ_CATEGORIES.items():
        candidates = [registries[key] for key in ("objaverse", "lightwheel") if key in registries]
        if not candidates or not all(item.graspable is True for item in candidates):
            continue
        env = SimpleNamespace(object_cfgs=[{"name": "obj", "info": {"cat": category}}])
        yield f"Pick the {ou.get_obj_lang(env)} from the counter and place it in the cabinet."


_INSTRUCTION_ENUMERATORS = {
    "OpenStandMixerHead": ["Open the stand mixer head."],
    "TurnOnElectricKettle": ["Press down the lever to turn on the electric kettle."],
    "PickPlaceToasterToCounter": ["Place the toasted item on a plate."],
    "OpenDrawer": [f"Open the {side} drawer." for side in ("left", "right")],
    "PickPlaceCounterToCabinet": _counter_to_cabinet_instructions,
}


def supports_instruction_enumeration(robocasa_env_name):
    return robocasa_env_name in _INSTRUCTION_ENUMERATORS


def enumerate_possible_instructions(robocasa_env_name):
    """Return sorted, unique prompts or reject tasks without a complete enumerator."""
    if not supports_instruction_enumeration(robocasa_env_name):
        raise ValueError(f"Register an instruction enumerator for {robocasa_env_name!r} first")
    source = _INSTRUCTION_ENUMERATORS[robocasa_env_name]
    return sorted(set(source() if callable(source) else source))
