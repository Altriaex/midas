"""Create native RoboCasa target environments in Tianshou subprocesses."""

import os
from functools import partial

import gymnasium
from robocasa.wrappers import gym_wrapper  # noqa: F401 - register RoboCasa environments
from tianshou.env import SubprocVectorEnv

from midas.utils.reproducibility import seed_process


def make_robocasa_target_env(
    env_name: str, seed: int, track_control_camera_renders: bool = False
) -> gymnasium.Env:
    """Create the native target simulator without an external reset controller."""
    seed_process(seed)
    # Release the old OSMesa context before reset creates a new framebuffer.
    renderer_options = {"renderer": "mujoco"} if os.environ.get("MUJOCO_GL") == "osmesa" else {}
    return gymnasium.make(
        f"robocasa/{env_name}",
        split="target",
        seed=seed,
        track_control_camera_renders=track_control_camera_renders,
        **renderer_options,
    )


def make_robocasa_target_vector_env(
    env_name: str, seed: int, num_envs: int
) -> SubprocVectorEnv:
    """Create target workers with native resets and the same seed."""
    make_worker = partial(make_robocasa_target_env, env_name, seed)
    return SubprocVectorEnv([make_worker] * num_envs)
