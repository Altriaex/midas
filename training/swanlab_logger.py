"""Optional native SwanLab tracking (cloud or offline) for MiDAS RL."""

import importlib
import json
import os
from pathlib import Path

import numpy as np


def resolve_swanlab_mode(mode=None):
    """Resolve and validate the SwanLab tracking mode."""
    raw = mode if mode is not None else os.environ.get("SWANLAB_MODE", "cloud")
    normalized = str(raw).strip().lower()
    if normalized == "online":
        normalized = "cloud"
    if normalized not in {"cloud", "offline"}:
        raise ValueError(
            f"Unsupported SwanLab mode {raw!r}; expected 'cloud' or 'offline'"
        )
    return normalized


class SwanLabLogger:
    """Keep a SwanLab run attached in cloud mode or persist local offline backups."""

    wandb_logging = False

    def __init__(self, project, workspace, name, config, log_dir, run_id=None, mode=None):
        sdk = importlib.import_module("swanlab")
        resolved_mode = resolve_swanlab_mode(mode)
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        init_kwargs = {
            "project": project,
            "workspace": workspace or None,
            "experiment_name": name,
            "config": json.loads(json.dumps(config, default=str)),
            "logdir": str(log_dir),
            "mode": resolved_mode,
        }
        if resolved_mode == "cloud":
            init_kwargs["id"] = run_id
            init_kwargs["resume"] = "must" if run_id else "never"
        else:
            init_kwargs["id"] = None
            init_kwargs["resume"] = "never"

        self.run = sdk.init(**init_kwargs)
        self.mode = self.run.mode
        if resolved_mode == "cloud":
            if self.run.mode != "cloud" or not self.run.id:
                raise RuntimeError(
                    f"SwanLab started in {self.run.mode!r}; an online run ID is required"
                )
            self.swanlab_run_id = self.run.id
            print(f"SwanLab online run: {sdk.get_url()}", flush=True)
        else:
            if self.run.mode != "offline":
                raise RuntimeError(
                    f"SwanLab started in {self.run.mode!r}; offline mode was requested"
                )
            self.swanlab_run_id = None
            run_dir = getattr(getattr(self.run, "public", None), "run_dir", None) or str(log_dir)
            print(f"SwanLab offline run: {run_dir}", flush=True)

    def log(self, metrics, step=None):
        """Convert device-fetched scalar arrays to SDK scalar values."""
        scalars = {}
        for key, value in metrics.items():
            if isinstance(value, str):
                scalars[key] = value
            else:
                array = np.asarray(value)
                if array.ndim == 0 and array.dtype.kind in "biuf":
                    scalars[key] = array.item()
        if scalars:
            self.run.log(scalars, step=step)

    def log_histogram(self, name, values, step):
        """Record comparable scalar statistics for tensor-valued diagnostics."""
        values = np.asarray(values)
        self.log({
            f"{name}/mean": values.mean(),
            f"{name}/std": values.std(),
            f"{name}/min": values.min(),
            f"{name}/max": values.max(),
        }, step=step)

    def finish(self):
        self.run.finish()
