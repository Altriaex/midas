"""Score complete RoboCasa observation prefixes over RoboMeter's HTTP API."""

import base64
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from io import BytesIO
from itertools import count
import json
from math import isfinite
import time
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

from PIL import Image


ROBOMETER_REWARD_FORMULA = "r_env + p_k"


def _encode_left_view(observation, position):
    """Encode the original RGB observation at a recorded environment step."""
    try:
        image = Image.fromarray(observation["video.robot0_agentview_left"])
        with BytesIO() as buffer:
            image.save(buffer, format="PNG")
            png_finished_at = time.monotonic()
            encoded = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
            return encoded, png_finished_at, time.monotonic()
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise ValueError(f"RoboMeter {position}: cannot encode real left camera observation: {exc}") from exc


class RoboMeterTrajectory:
    """Own one worker's prefix history and the futures in action-block order."""

    def __init__(self, client, trajectory_id, task, observation):
        self.client = client
        self.trajectory_id = trajectory_id
        self.task = task
        initial, _, _ = _encode_left_view(observation, f"{trajectory_id}/b0/s0")
        self.images = [initial]
        self.scores = []
        self.recorded_images = None
        self.termination = None
        self.closed = False

    def record(
        self, observation, env_step, final=False, *,
        frame_received=None, termination=None,
    ):
        """Append a block endpoint and submit its complete prefix."""
        if self.closed:
            raise RuntimeError(f"RoboMeter trajectory already closed: {self.trajectory_id}")
        block = len(self.scores) + 1
        request_id = f"{self.trajectory_id}/b{block}/s{env_step}"
        if frame_received is None:
            frame_received = time.monotonic()
        encode_started = time.monotonic()
        image, png_finished, base64_finished = _encode_left_view(observation, request_id)
        self.images.append(image)
        prefix = self.images.copy()
        self.scores.append(self.client.executor.submit(
            self.client.score, self.task, prefix, request_id, env_step,
            timing={
                "frame_received_at": frame_received,
                "encode_started_at": encode_started,
                "png_finished_at": png_finished,
                "base64_finished_at": base64_finished,
                "submitted_at": time.monotonic(),
            },
        ))
        if final:
            if self.client.record_dir is not None:
                self.recorded_images = self.images
                self.termination = termination
            self.images = []
            self.closed = True

    def results(self):
        """Wait for the original responses in action-block order."""
        if not self.closed:
            raise RuntimeError(f"RoboMeter trajectory has no final observation: {self.trajectory_id}")
        return [future.result() for future in self.scores]


class RoboMeterClient:
    """Train-process HTTP client with one shared executor across all workers."""

    def __init__(self, url, model_id, timeout, workers, *, record_dir=None):
        self.record_dir = record_dir
        self.url = url.rstrip("/")
        self.model_id = model_id
        self.timeout = timeout
        self.run_id = uuid4().hex
        self.batches = count()
        self.opener = build_opener(ProxyHandler({}))
        try:
            with self.opener.open(f"{self.url}/health", timeout=timeout) as response:
                health = json.load(response)
            if not isinstance(health, dict) or health.get("ready") is not True:
                raise ValueError("service did not report ready=true")
            if health.get("model") != model_id:
                raise ValueError(f"expected model {model_id!r}, got {health.get('model')!r}")
        except (OSError, HTTPException, ValueError) as exc:
            raise RuntimeError(f"RoboMeter GET {self.url}/health: {exc}") from exc
        print(f"[MIDAS RoboMeter health] {json.dumps(health)}", flush=True)
        print(f"[MIDAS RoboMeter client] request_workers={workers}", flush=True)
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="robometer")

    def open_trajectory(self, batch, worker, task, observation):
        trajectory_id = f"{self.run_id}/batch{batch}/worker{worker}"
        return RoboMeterTrajectory(self, trajectory_id, task, observation)

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)

    def score(self, task, images, request_id, env_step, *, timing=None):
        """Return progress in original prefix coordinates."""
        worker_started = time.monotonic()
        image_count = len(images)
        body = json.dumps({"task": task, "images": images}).encode("utf-8")
        serialized = time.monotonic()
        request = Request(
            f"{self.url}/v1/reward", data=body,
            headers={"Content-Type": "application/json", "X-Request-ID": request_id},
        )
        cutoff_frame = image_count - 1
        started = time.monotonic()
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                result = json.load(response)
                response_id = response.headers.get("X-Request-ID")
            finished = time.monotonic()
            if response_id != request_id:
                raise ValueError(f"response X-Request-ID differs from the request: {response_id!r}")
            if not isinstance(result, dict) or result.get("model") != self.model_id:
                reported_model = result.get("model") if isinstance(result, dict) else None
                raise ValueError(f"expected model {self.model_id!r}, got {reported_model!r}")

            # The service may return a subsampled curve in original request coordinates.
            points = result.get("points")
            if not isinstance(points, list):
                raise ValueError("expected a list of progress points")
            progress_by_index = {}
            for point in points:
                if not isinstance(point, dict) or "frame_index" not in point or "progress" not in point:
                    raise ValueError("malformed progress point")
                index, progress = point["frame_index"], point["progress"]
                if type(index) is not int or not 0 <= index < image_count:
                    raise ValueError(f"invalid frame index {index!r}")
                if index in progress_by_index:
                    raise ValueError(f"duplicate frame index {index}")
                if type(progress) not in (int, float) or not 0 <= progress <= 1 or not isfinite(progress):
                    raise ValueError(f"invalid progress at frame {index}: {progress!r}")
                progress_by_index[index] = progress
            if cutoff_frame not in progress_by_index:
                raise ValueError(f"missing last-frame progress at index {cutoff_frame}")
        except (OSError, HTTPException, ValueError) as exc:
            raise RuntimeError(f"RoboMeter {request_id}: {exc}") from exc

        return {
            "request_id": request_id,
            "env_step": env_step,
            "image_count": image_count,
            "wire_image_count": image_count,
            "frame_index": cutoff_frame,
            "progress": float(progress_by_index[cutoff_frame]),
            "request_bytes": len(body),
            "http_seconds": finished - started,
            "http_finished_at": finished,
            **(timing or {}),
            "worker_started_at": worker_started,
            "serialized_at": serialized,
            "http_started_at": started,
            "score_ready_at": time.monotonic(),
        }
