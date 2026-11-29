"""Asynchronous incremental reward transport for the RoboCasa sampler."""

import asyncio
from dataclasses import dataclass
import io
from itertools import count
import logging
from threading import Thread
import time
from uuid import uuid4

import grpc
from PIL import Image

from training import reward_pb2 as rpc


LOG = logging.getLogger(__name__)
CONTROL_HZ = 20  # The RoboCasa control loop used by the vector collector.


@dataclass(frozen=True)
class ScoreResult:
    reply: rpc.ScoreReply
    rpc_ms: float


@dataclass(frozen=True)
class UploadTiming:
    message_bytes: int
    encode_ms: float
    rpc_ms: float


class RewardTrajectory:
    """Sampler-owned trajectory handle, with ordered uploads and independent scores."""

    def __init__(self, client, trajectory_id, task, observation):
        self.client = client
        self.trajectory_id = trajectory_id
        self.cameras = tuple(key for key in observation if key.startswith("video."))
        self.uploads = []
        self.scores = []
        self.close_future = None
        self.upload = client.submit(client.call("OpenTrajectory", rpc.OpenRequest(
            trajectory_id=trajectory_id, task=task, cameras=self.cameras,
        )))
        self._append(observation, env_step=0)

    def _append(self, observation, env_step):
        # Vector observations are owned by the sampler. Keep the raw arrays until the PNG upload.
        images = {key: observation[key] for key in self.cameras}
        self.upload = self.client.submit(self.client.append(
            self.upload, self.trajectory_id, len(self.uploads), env_step, images,
        ))
        self.uploads.append(self.upload)

    def record(self, observation, env_step, final=False):
        """Upload the observation after a block, then request that block's score."""
        if self.close_future is not None:
            raise RuntimeError(f"trajectory already closed: {self.trajectory_id}")
        block_index = len(self.scores)
        cutoff_frame = len(self.uploads)
        self._append(observation, env_step)
        position = rpc.ScoreRequest(
            request_id=f"{self.trajectory_id}/{block_index}", trajectory_id=self.trajectory_id,
            block_index=block_index, cutoff_frame=cutoff_frame, env_step=env_step,
        )
        self.scores.append(self.client.submit(self.client.score(self.upload, position)))
        if final:
            self.close_future = self.client.submit(self.client.finish(
                self.upload,
                rpc.CloseRequest(
                    trajectory_id=self.trajectory_id, cutoff_frame=cutoff_frame,
                    env_step=env_step, block_count=block_index + 1,
                ),
            ))

    def results(self):
        """Wait for closure and return the original scores in action-block order."""
        if self.close_future is None:
            raise RuntimeError(f"trajectory has no final observation: {self.trajectory_id}")
        self.close_future.result()
        scores = [future.result() for future in self.scores]
        self.client.trajectories.pop(self.trajectory_id, None)
        return scores

    async def abort(self):
        # Let the last in-flight append settle before aborting the receiver history.
        try:
            await asyncio.wrap_future(self.upload)
        except Exception:
            LOG.debug("Upload failed while aborting %s", self.trajectory_id, exc_info=True)
        for score in self.scores:
            score.cancel()
        if self.close_future is not None:
            self.close_future.cancel()
        await self.client.call("CloseTrajectory", rpc.CloseRequest(trajectory_id=self.trajectory_id, abort=True))


class RewardClient:
    """One background asyncio event loop and a reused gRPC channel per sampler."""

    def __init__(self, address, timeout):
        self.timeout = timeout
        self.run_id = uuid4().hex
        self.batches = count()
        self.trajectories = {}
        self.loop = asyncio.new_event_loop()
        self.thread = Thread(target=self.loop.run_forever, name="midas-reward-client")
        self.thread.start()
        try:
            self.channel, self.calls = self.submit(self._connect(address)).result()
        except BaseException:
            self._stop()
            raise

    async def _connect(self, address):
        channel = grpc.aio.insecure_channel(address)
        descriptor = rpc.DESCRIPTOR.services_by_name["RewardService"]
        calls = {
            method.name: channel.unary_unary(
                f"/{descriptor.full_name}/{method.name}",
                request_serializer=getattr(rpc, method.input_type.name).SerializeToString,
                response_deserializer=getattr(rpc, method.output_type.name).FromString,
            )
            for method in descriptor.methods
        }
        return channel, calls

    def submit(self, operation):
        return asyncio.run_coroutine_threadsafe(operation, self.loop)

    async def call(self, method, request):
        return await self.calls[method](request, timeout=self.timeout)

    def open_trajectory(self, batch, slot, task, observation):
        trajectory_id = f"{self.run_id}/{batch}/{slot}"
        trajectory = RewardTrajectory(self, trajectory_id, task, observation)
        self.trajectories[trajectory_id] = trajectory
        return trajectory

    async def append(self, previous, trajectory_id, frame_index, env_step, images):
        await asyncio.wrap_future(previous)

        encode_started = time.perf_counter()
        encoded = {}
        for camera, image in images.items():
            # RoboCasa provides each raw camera image as [height, width, RGB].
            buffer = io.BytesIO()
            Image.fromarray(image).save(buffer, format="PNG")
            encoded[camera] = buffer.getvalue()
        request = rpc.AppendRequest(trajectory_id=trajectory_id, frames=[rpc.Frame(
            index=frame_index, env_step=env_step, sim_time=env_step / CONTROL_HZ, images=encoded,
        )])
        encode_ms = (time.perf_counter() - encode_started) * 1000
        rpc_started = time.perf_counter()
        await self.call("AppendFrames", request)
        return UploadTiming(request.ByteSize(), encode_ms, (time.perf_counter() - rpc_started) * 1000)

    async def score(self, upload, position):
        await asyncio.wrap_future(upload)
        started = time.perf_counter()
        reply = await self.call("ScorePrefix", position)
        if reply.position != position:
            raise RuntimeError(f"Reward response identity does not match {position.request_id}")
        return ScoreResult(reply, (time.perf_counter() - started) * 1000)

    async def finish(self, upload, request):
        await asyncio.wrap_future(upload)
        await self.call("CloseTrajectory", request)

    async def _disconnect(self):
        try:
            outcomes = await asyncio.gather(
                *(trajectory.abort() for trajectory in self.trajectories.values()), return_exceptions=True,
            )
            for trajectory_id, outcome in zip(self.trajectories, outcomes, strict=True):
                if isinstance(outcome, BaseException):
                    LOG.warning("Could not abort reward trajectory %s: %s", trajectory_id, outcome)
        finally:
            await self.channel.close()

    def _stop(self):
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()
        self.loop.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            if exc_type is None:
                for trajectory in list(self.trajectories.values()):
                    trajectory.results()
        finally:
            try:
                self.submit(self._disconnect()).result()
            finally:
                self._stop()
