"""Construct synchronous RoboCasa workers with independent RNG and camera tracking."""

import os
from functools import partial
from typing import NamedTuple

import gymnasium
import robocasa.wrappers.gym_wrapper  # Register the RoboCasa Gym environments.
from tianshou.env import SubprocVectorEnv

from midas.utils.reproducibility import (
    capture_environment_rng_state,
    capture_process_rng_state,
    restore_environment_rng_state,
    restore_process_rng_state,
    seed_process,
)
from training.robocasa_eval_reset import RoboCasaEvalResetController


class _CameraStep(NamedTuple):
    action: dict
    render_cameras: bool


class _WorkerRNG(gymnasium.Wrapper):
    def __init__(self, env, profile_cameras=False, terminate_on_success=True):
        super().__init__(env)
        self.profile_cameras = profile_cameras
        self.terminate_on_success = terminate_on_success
        self.control_step_rgb_bytes = 0

    @property
    def midas_rng_state(self):
        return {
            "environment": capture_environment_rng_state(self.env),
            "process": capture_process_rng_state(),
        }

    def reset(self, **kwargs):
        pending = vars(self.unwrapped).pop("_midas_pending_rng_state", None)
        if pending is not None:
            restore_environment_rng_state(self.env, pending["environment"])
            restore_process_rng_state(pending["process"])
        self.control_step_rgb_bytes = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        render_cameras = True
        if isinstance(action, _CameraStep):
            render_cameras = action.render_cameras
            self.unwrapped.capture_control_step_images = render_cameras
            try:
                result = self.env.step(action.action)
            finally:
                self.unwrapped.capture_control_step_images = True
        else:
            result = self.env.step(action)

        if self.profile_cameras:
            obs, _, done, truncated, info = result
            terminal = done or truncated or (self.terminate_on_success and info.get("success", False))
            if terminal and not render_cameras:
                self.unwrapped.capture_terminal_camera_images(obs)
            image_keys = [name for name in obs if name.startswith("video.")]
            if render_cameras or terminal:
                self.control_step_rgb_bytes += sum(obs[name].nbytes for name in image_keys)
            else:
                for name in image_keys:
                    del obs[name]
        return result

    @property
    def midas_camera_metrics(self):
        return self.unwrapped.control_step_camera_renders, self.control_step_rgb_bytes


class RoboCasaVectorEnv(SubprocVectorEnv):
    def __init__(self, env_fns, camera_mode=None):
        self.camera_mode = camera_mode
        super().__init__(env_fns)

    def step(self, action, id=None, render_cameras=True):
        if self.camera_mode == "on_query":
            action = [_CameraStep(control, render_cameras) for control in action]
        return super().step(action, id=id)

    def camera_metrics(self):
        if self.camera_mode is None:
            return None
        records = self.get_env_attr("midas_camera_metrics")
        return {
            "mode": self.camera_mode,
            "camera_images": sum(images for images, _ in records),
            "rgb_bytes": sum(nbytes for _, nbytes in records),
        }

    def get_worker_rng_states(self):
        return self.get_env_attr("midas_rng_state")

    def set_worker_rng_states(self, states):
        for index, state in zip(range(len(self)), states, strict=True):
            self.set_env_attr("_midas_pending_rng_state", state, id=index)


def make_robocasa_env(env_name, env_kwargs, reset_kwargs, *, seed, track_control_camera_renders):
    """Create a fixed-scene environment with its own exact-replay controller."""
    controller = RoboCasaEvalResetController(**reset_kwargs, rng_seed=seed)
    return gymnasium.make(
        f"robocasa/{env_name}",
        **env_kwargs,
        seed=seed,
        eval_reset_controller=controller,
        track_control_camera_renders=track_control_camera_renders,
    )


def _make_worker(make_env, seed, egl_device_id, profile_cameras, terminate_on_success=True):
    if egl_device_id is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = egl_device_id
    seed_process(seed)
    env = make_env(seed=seed, track_control_camera_renders=profile_cameras)
    if egl_device_id is not None:
        print(f"[RoboCasa EGL worker] seed={seed} pid={os.getpid()} egl_device={egl_device_id}", flush=True)
    return _WorkerRNG(env, profile_cameras=profile_cameras, terminate_on_success=terminate_on_success)


def make_robocasa_vector_env(make_env, seed, num_envs, terminate_on_success=True):
    """Create synchronous workers with one training seed per worker."""
    configured_devices = os.environ.get("MIDAS_ROBOCASA_EGL_DEVICES")
    egl_devices = [None]
    if configured_devices is not None:
        egl_devices = [device.strip() for device in configured_devices.split(",")]
        if any(not device.isascii() or not device.isdigit() for device in egl_devices):
            raise ValueError("MIDAS_ROBOCASA_EGL_DEVICES must list comma-separated non-negative EGL device IDs")
    camera_mode = os.environ.get("MIDAS_ROBOCASA_CAMERA_MODE")
    if camera_mode not in (None, "every_step", "on_query"):
        raise ValueError("MIDAS_ROBOCASA_CAMERA_MODE must be every_step or on_query")
    factories = [
        partial(
            _make_worker,
            make_env,
            seed + index,
            egl_device_id=egl_devices[index % len(egl_devices)],
            profile_cameras=camera_mode is not None,
            terminate_on_success=terminate_on_success,
        )
        for index in range(num_envs)
    ]
    return RoboCasaVectorEnv(factories, camera_mode=camera_mode)
