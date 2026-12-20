"""Evaluate the official RoboCasa pi0.5 policy across native target workers."""

import argparse
import csv
import json
import multiprocessing
from dataclasses import dataclass, field
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from robocasa.utils.dataset_registry_utils import get_task_horizon
from robocasa.utils.env_utils import convert_action

from midas.utils.general_utils import AttrDict
from midas.utils.reproducibility import EVAL_SEED_OFFSET
from training.evaluation.robocasa_official_policy import (
    OFFICIAL_POLICY_CONFIG,
    create_official_policy,
)
from training.robocasa_instructions import enumerate_possible_instructions
from training.robocasa_target_vector_env import make_robocasa_target_vector_env
from training.train_utils_sim import obs_to_pi_zero_input


CHUNK_LEN = 5
ACTION_DIM = 12
VIDEO_CAMERA = "video.robot0_agentview_left"


@dataclass
class _Episode:
    rollout_id: int
    observation: dict
    reset_info: dict
    task_description: str
    steps: int = 0
    total_reward: float = 0.0
    highest_reward: float = float("-inf")
    base_norms: list[float] = field(default_factory=list)
    clipping_rates: list[float] = field(default_factory=list)
    frames: list[np.ndarray] = field(default_factory=list)


def evaluate(env, policy, variant, videos_dir):
    """Batch policy queries while tracking rollouts independently by worker ID."""
    # Keep raw [height, width, RGB] observations separate from policy resizing.
    def record_frame(episode):
        frame = np.ascontiguousarray(episode.observation[VIDEO_CAMERA])
        if frame.shape != (256, 256, 3) or frame.dtype != np.uint8:
            raise ValueError(f"Expected 256x256 RGB uint8, got {frame.shape} {frame.dtype}")
        episode.frames.append(frame)

    rows = []
    base_norms = []
    clipping_rates = []
    active = {}
    available_workers = list(range(len(env)))
    next_rollout_id = 0
    logged_batch_sizes = set()

    while len(rows) < variant.eval_episodes:
        # Start only the rollouts still needed and reset just their assigned workers.
        start_workers = available_workers[: variant.eval_episodes - next_rollout_id]
        if start_workers:
            observations, infos = env.reset(id=start_workers)
            for worker_id, obs, info in zip(start_workers, observations, infos, strict=True):
                prompt = obs["annotation.human.task_description"]
                if prompt not in variant.possible_instructions:
                    raise ValueError(f"Unexpected instruction for {variant.robocasa_env_name}: {prompt!r}")
                active[worker_id] = _Episode(
                    next_rollout_id, obs, info, prompt
                )
                next_rollout_id += 1

        # Query all active workers once. The model returns [workers, 50, action_dim].
        stepping_workers = list(active)
        inputs = [
            obs_to_pi_zero_input(active[worker].observation, variant) for worker in stepping_workers
        ]
        batch_size = len(stepping_workers)
        if batch_size not in logged_batch_sizes:
            print(f"[Eval] policy batch size: {batch_size}", flush=True)
            logged_batch_sizes.add(batch_size)
        chunks = policy.infer_batch(inputs)["actions"][:, :CHUNK_LEN, :ACTION_DIM]
        expected_shape = (batch_size, CHUNK_LEN, ACTION_DIM)
        if chunks.shape != expected_shape or not np.all(np.isfinite(chunks)):
            raise ValueError(
                f"Expected finite actions with shape {expected_shape}, got {chunks.shape}"
            )

        # Keep the existing per-query statistics for the five-action prefix.
        actions = {}
        for worker_id, chunk in zip(stepping_workers, chunks, strict=True):
            clipped_chunk = np.clip(chunk, -1.0, 1.0)
            actions[worker_id] = clipped_chunk
            base_norm = float(np.linalg.norm(chunk))
            clipping_rate = float(np.mean(np.abs(clipped_chunk) > 0.999))
            active[worker_id].base_norms.append(base_norm)
            active[worker_id].clipping_rates.append(clipping_rate)
            base_norms.append(base_norm)
            clipping_rates.append(clipping_rate)

        # Advance one control step at a time and remove terminated workers from the chunk.
        available_workers = []
        for action_index in range(CHUNK_LEN):
            if not stepping_workers:
                break
            if videos_dir is not None:
                for worker_id in stepping_workers:
                    record_frame(active[worker_id])
            controls = [
                convert_action(actions[worker][action_index]) for worker in stepping_workers
            ]
            step_result = env.step(controls, id=stepping_workers)
            for worker_id, obs, reward, terminated, truncated, info in zip(
                stepping_workers, *step_result, strict=True
            ):
                episode = active[worker_id]
                episode.observation = obs
                episode.steps += 1
                episode.total_reward += float(reward)
                episode.highest_reward = max(episode.highest_reward, float(reward))
                success = bool(info.get("success", False))
                if not (success or terminated or truncated or episode.steps == variant.horizon):
                    continue

                # The last step has no next iteration to record its real endpoint.
                relative_path = ""
                if videos_dir is not None:
                    record_frame(episode)
                    if len(episode.frames) != episode.steps + 1:
                        raise ValueError(f"Incomplete frame sequence for rollout {episode.rollout_id}")
                    variant.video_resolution = list(episode.frames[0].shape[:2])
                    video_path = videos_dir / f"rollout_{episode.rollout_id:04d}.mp4"
                    imageio.mimwrite(video_path, episode.frames, fps=variant.eval_video_fps)
                    relative_path = str(video_path.relative_to(variant.output_dir))

                # Settle this rollout before offering the worker another episode.
                rows.append(
                    {
                        "rollout_id": episode.rollout_id,
                        "init_state_index": episode.reset_info.get("episode_id", ""),
                        "is_success": int(success),
                        "episode_return": episode.total_reward,
                        "episode_len": episode.steps,
                        "highest_reward": episode.highest_reward,
                        "delta_norm_mean": 0.0,
                        "base_norm_mean": float(np.mean(episode.base_norms)),
                        "clipping_rate_mean": float(np.mean(episode.clipping_rates)),
                        "task_description": episode.task_description,
                        "reset_mode": episode.reset_info.get("reset_mode", "random"),
                        "video_path": relative_path,
                        "frame_count": len(episode.frames),
                    }
                )
                print(
                    f"Rollout {episode.rollout_id}: worker {worker_id}, "
                    f"steps={episode.steps}, return={episode.total_reward}, Success: {success}",
                    flush=True,
                )
                del active[worker_id]
                available_workers.append(worker_id)
            stepping_workers = [worker for worker in stepping_workers if worker in active]

    rows.sort(key=lambda row: row["rollout_id"])
    return rows, base_norms, clipping_rates


def write_summary(variant, rows, base_norms, clipping_rates):
    """Write the established MiDAS CSV and JSON results in rollout order."""
    success_rate = float(np.mean([row["is_success"] for row in rows]))
    avg_return = float(np.mean([row["episode_return"] for row in rows]))
    avg_episode_len = float(np.mean([row["episode_len"] for row in rows]))
    summary_path = variant.output_dir / "summary.csv"
    with summary_path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(
            {
                "rollout_id": "AGGREGATE",
                "init_state_index": "",
                "is_success": success_rate,
                "episode_return": avg_return,
                "episode_len": avg_episode_len,
                "highest_reward": float(np.mean([row["highest_reward"] for row in rows])),
                "delta_norm_mean": 0.0,
                "base_norm_mean": float(np.mean(base_norms)),
                "clipping_rate_mean": float(np.mean(clipping_rates)),
            }
        )

    # Publish the complete instruction space alongside the sampled prompts.
    prompts = variant.possible_instructions
    source = f"{variant.robocasa_env_name}.get_ep_meta"
    if variant.robocasa_env_name == "PickPlaceCounterToCabinet":
        source = (
            "robocasa.models.objects.kitchen_object_utils.OBJ_CATEGORIES "
            "(objaverse+lightwheel, graspable=True) + OU.get_obj_lang"
        )
    instructions_path = variant.output_dir / "possible_instructions.json"
    with instructions_path.open("x", encoding="utf-8") as handle:
        json.dump({
            "robocasa_env_name": variant.robocasa_env_name,
            "split": "target",
            "instruction_type": "dynamic" if len(prompts) > 1 else "static",
            "count": len(prompts),
            "source": source,
            "instructions": prompts,
        }, handle, indent=2)
        handle.write("\n")

    metadata = {
        "seed": variant.seed,
        "chunk_len": CHUNK_LEN,
        "action_dim": ACTION_DIM,
        "horizon": variant.horizon,
        "fps": variant.eval_video_fps,
        "video_camera": VIDEO_CAMERA,
        "video_resolution": variant.video_resolution,
        "includes_terminal_frame": True,
        "possible_instructions_file": instructions_path.name,
        "possible_instructions": prompts,
        "rollouts": [
            {
                "rollout_id": row["rollout_id"],
                "is_success": bool(row["is_success"]),
                "episode_len": row["episode_len"],
                "episode_return": row["episode_return"],
                "task_description": row["task_description"],
                "video_path": row["video_path"],
                "frame_count": row["frame_count"],
            }
            for row in rows
        ],
        "checkpoint": variant.pi_05_ckpt_dir,
        "eval_base_only": True,
        "pi_05_config": OFFICIAL_POLICY_CONFIG,
        "eval_seed": variant.eval_seed,
        "pi_05_ckpt_dir": variant.pi_05_ckpt_dir,
        "env": variant.env,
        "robocasa_env_name": variant.robocasa_env_name,
        "suite": None,
        "task_id": None,
        "task_name": None,
        "task_description": rows[-1]["task_description"],
        "suite_manifest": None,
        "episodes": len(rows),
        "success_rate": success_rate,
        "average_return": avg_return,
        "average_episode_len": avg_episode_len,
        "position_perturbation": {"radius": 0.0, "objects": []},
        "robocasa_eval_setup": {"reset_mode": "random"},
    }
    with (variant.output_dir / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
        handle.write("\n")
    print(f"[Eval] summary: {summary_path}")
    print(f"Success rate: {success_rate}\nAverage return: {avg_return}")


if __name__ == "__main__":
    # Parse the rollout count and actual worker count independently.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robocasa_env_name", required=True, help="Registered RoboCasa task name.")
    parser.add_argument("--pi_05_ckpt_dir", required=True, help="Official 75000 path.")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--eval_episodes", "--num_evals", type=int, required=True, help="Total rollouts."
    )
    parser.add_argument("--robocasa_num_envs", type=int, required=True, help="Number of workers.")
    parser.add_argument("--output_dir", required=True, help="Results directory for this run.")
    parser.add_argument("--save_eval_videos", type=int, default=1, help="Set to 0 to skip MP4s.")
    parser.add_argument("--eval_video_fps", type=int, default=20)
    args = parser.parse_args()
    if args.eval_episodes <= 0:
        parser.error("--eval_episodes/--num_evals must be greater than zero")
    if args.robocasa_num_envs <= 0:
        parser.error("--robocasa_num_envs must be greater than zero")
    if not args.pi_05_ckpt_dir:
        parser.error("--pi_05_ckpt_dir must specify a checkpoint directory")
    if not args.output_dir:
        parser.error("--output_dir must specify an evaluation results directory")

    # Resolve the required paths and protect results from previous evaluations.
    checkpoint_dir = Path(args.pi_05_ckpt_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if (
        (output_dir / "summary.csv").exists()
        or (output_dir / "summary.json").exists()
        or (output_dir / "possible_instructions.json").exists()
        or any((output_dir / "videos").glob("rollout_*.mp4"))
    ):
        parser.error("--output_dir already contains evaluation results; specify a new directory")

    # Start simulator subprocesses independently of the parent model's GPU runtime.
    possible_instructions = enumerate_possible_instructions(args.robocasa_env_name)
    multiprocessing.set_start_method("spawn")
    eval_seed = args.seed + EVAL_SEED_OFFSET
    env = make_robocasa_target_vector_env(args.robocasa_env_name, eval_seed, args.robocasa_num_envs)
    try:
        # Scale the legacy task horizon and fix the official observation settings.
        variant = AttrDict(
            env="robocasa",
            robocasa_env_name=args.robocasa_env_name,
            robocasa_use_right_view=True,
            possible_instructions=possible_instructions,
            seed=args.seed,
            video_resolution=None,
            pi_05_ckpt_dir=str(checkpoint_dir),
            eval_seed=eval_seed,
            eval_episodes=args.eval_episodes,
            horizon=int(get_task_horizon(args.robocasa_env_name) * 1.5),
            output_dir=output_dir,
            eval_video_fps=args.eval_video_fps,
        )

        # Load one frozen policy for all workers and prepare the output directory.
        policy = create_official_policy(checkpoint_dir, eval_seed)
        output_dir.mkdir(parents=True, exist_ok=True)
        videos_dir = output_dir / "videos" if args.save_eval_videos else None
        if videos_dir is not None:
            videos_dir.mkdir(exist_ok=True)

        # Evaluate exactly the requested episodes and write the shared result format.
        print(
            f"[Eval] {len(env)} workers, query frequency: {CHUNK_LEN}, horizon: {variant.horizon}"
        )
        rows, base_norms, clipping_rates = evaluate(env, policy, variant, videos_dir)
        write_summary(variant, rows, base_norms, clipping_rates)
    finally:
        env.close()
