"""Command-line launcher for MIDAS simulation training."""

from __future__ import annotations

import argparse
import multiprocessing
from math import isfinite
from urllib.parse import urlsplit

from midas.utils.launch_util import parse_training_args
from training.reward_synthesis import (
    REWARD_SYNTHESIS_ADDITIVE,
    REWARD_SYNTHESIS_CHOICES,
    REWARD_SYNTHESIS_PROGRESS_ONLY,
    REWARD_SYNTHESIS_SHIFTED_PBRS,
    SHIFTED_PBRS_ALPHA,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train MIDAS in simulation")
    parser.add_argument("--algo", default="midas", choices=["midas"])
    parser.add_argument("--env", default="libero", choices=["libero", "robocasa", "cartpole"])
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--launch_group_id", default="")
    parser.add_argument("--prefix", default="")
    parser.add_argument("--suffix", default="")
    parser.add_argument("--exp_name", default="")
    parser.add_argument("--wandb_project", default="midas")
    parser.add_argument("--wandb", default=0, type=int, help="Enable Weights & Biases logging")
    parser.add_argument("--eval_only", default=0, type=int)
    parser.add_argument(
        "--eval_base_only",
        default=0,
        type=int,
        choices=[0, 1],
        help=(
            "Evaluate only the frozen OpenPI/BC policy from --pi_05_ckpt_dir. "
            "Implies --eval_only=1 and skips MIDAS construction and restoration."
        ),
    )
    parser.add_argument(
        "--eval_episodes",
        "--num_evals",
        dest="eval_episodes",
        default=10,
        type=int,
        help="Number of evaluation rollouts.",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Evaluation artifact directory (summary.csv and videos/).",
    )
    parser.add_argument(
        "--save_eval_videos",
        default=1,
        type=int,
        help="Save every evaluation rollout as an MP4 when --output_dir is set.",
    )
    parser.add_argument("--eval_video_fps", default=20, type=int)
    parser.add_argument(
        "--round_robin_init_states",
        default=1,
        type=int,
        help="Cycle through fixed LIBERO init states; 0 samples them reproducibly.",
    )
    parser.add_argument(
        "--pos_perturb_radius",
        default=0.0,
        type=float,
        help="LIBERO object XY perturbation radius in metres; 0 disables it.",
    )
    parser.add_argument(
        "--pos_perturb_objects",
        default="",
        help="Comma-separated LIBERO object names, or 'auto' for known tasks.",
    )
    parser.add_argument(
        "--pos_perturb_settle_secs",
        default=5.0,
        type=float,
        help="MuJoCo settle time after position/yaw perturbation.",
    )
    parser.add_argument("--log_interval", default=1000, type=int)
    parser.add_argument("--eval_interval", default=5000, type=int)
    parser.add_argument("--checkpoint_interval", default=-1, type=int)
    parser.add_argument("--keep_checkpoint_interval", default=None, type=int)
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument("--max_steps", default=1_000_000, type=int)
    parser.add_argument(
        "--robocasa_max_online_chunks",
        type=int,
        help="Stop after the vector batch that reaches this many online action chunks.",
    )
    parser.add_argument("--start_online_updates", default=1000, type=int)
    parser.add_argument("--multi_grad_step", default=1, type=int)
    parser.add_argument("--num_online_gradsteps_batch", default=-1, type=int)
    parser.add_argument("--resize_image", default=224, type=int)
    parser.add_argument("--query_freq", default=5, type=int)
    parser.add_argument(
        "--action_dim",
        default=-1,
        type=int,
        help=(
            "Residual-policy action dimension. Values greater than zero override "
            "the environment action dimension; executed actions are zero-padded "
            "back to the full environment dimension."
        ),
    )
    parser.add_argument("--add_states", default=1, type=int)
    parser.add_argument(
        "--restore_checkpoint_path",
        "--checkpoint_dir",
        dest="restore_checkpoint_path",
        default=None,
        help="MIDAS run directory or a specific checkpoint directory.",
    )
    parser.add_argument("--resume_dir", default=None)

    parser.add_argument("--pi_05_config", default="")
    parser.add_argument("--pi_05_ckpt_dir", default="")
    parser.add_argument("--reward_type", default="sparse", choices=["sparse", "dense", "robometer", "roborubric"])
    parser.add_argument(
        "--reward_synthesis",
        default=REWARD_SYNTHESIS_ADDITIVE,
        choices=list(REWARD_SYNTHESIS_CHOICES),
        help="Chunk reward synthesis mode for prefix reward models (default: %(default)s)",
    )
    parser.add_argument(
        "--reward_shaping_alpha",
        type=float,
        default=SHIFTED_PBRS_ALPHA,
        help="Potential scaling factor alpha for --reward_synthesis shifted_pbrs (default: %(default)s)",
    )
    parser.add_argument("--robometer_url", help="Base HTTP URL for RoboMeter")
    parser.add_argument("--robometer_model_id", help="Expected model identifier returned by RoboMeter")
    parser.add_argument("--robometer_timeout_s", type=float, default=300.0,
                        help="RoboMeter HTTP timeout in seconds (default: %(default)s)")
    parser.add_argument("--robometer_request_workers", type=int, help="RoboMeter request threads, defaulting to the number of environments")
    parser.add_argument("--robometer_record_dir", help="Write original RoboMeter inputs and timing to this directory")
    parser.add_argument("--roborubric_url", help="Base HTTP URL for RoboRubric")
    parser.add_argument("--roborubric_model_id", help="Expected model identifier returned by RoboRubric")
    parser.add_argument("--roborubric_rubric_path", default=None,
                        help="Optional task-level static rubric JSON/JSONL for RoboRubric")
    parser.add_argument("--roborubric_timeout_s", type=float, default=300.0,
                        help="RoboRubric HTTP timeout in seconds")
    parser.add_argument("--roborubric_request_workers", type=int,
                        help="RoboRubric request threads, defaulting to the number of environments")
    parser.add_argument("--roborubric_record_dir", help="Write original RoboRubric inputs and timing to this directory")
    parser.add_argument("--residual_alpha", default=0.1, type=float)
    parser.add_argument("--chunk_len", default=5, type=int)
    parser.add_argument("--use_zero_residual_initially", default=1, type=int)
    parser.add_argument("--predict_a_exec", default=0, type=int)
    parser.add_argument("--learn_std", default=1, type=int)
    parser.add_argument("--requery_base_policy", default=1, type=int)

    parser.add_argument("--midas_num_samples", default=16, type=int)
    parser.add_argument("--midas_num_elites", default=4, type=int)
    parser.add_argument("--midas_num_grad_steps", default=5, type=int)
    parser.add_argument("--midas_step_size", default=0.01, type=float)
    parser.add_argument(
        "--midas_use_trust_region",
        default=0,
        type=int,
        help="Enable actor-target trust-region clipping (intended for real-world training)",
    )
    parser.add_argument("--midas_a_star_delta_clip_norm", nargs="+", type=float)
    parser.add_argument("--b_o_n", default=1, type=int)
    parser.add_argument("--grad_a_q", default=1, type=int)
    parser.add_argument("--max_grad_norm", default=1.0, type=float)
    parser.add_argument("--use_huber_loss", default=0, type=int)
    parser.add_argument("--huber_delta", default=1.0, type=float)
    parser.add_argument("--num_critic_updates", default=2, type=int)
    parser.add_argument("--num_actor_updates", default=4, type=int)

    parser.add_argument("--bc_reg_coeff", default=0.0, type=float)
    parser.add_argument("--bc_on_success_only", default=0, type=int)
    parser.add_argument("--success_buffer_ratio", type=float)
    parser.add_argument("--success_buffer_min_size", default=100, type=int)
    parser.add_argument("--bc_warmup_steps", default=0, type=int)
    parser.add_argument("--bc_warmup_num_critic_updates", default=10, type=int)
    parser.add_argument("--bc_warmup_num_actor_updates", default=1, type=int)
    parser.add_argument("--demo_hdf5_path", default="")
    parser.add_argument("--num_demos", default=-1, type=int)
    parser.add_argument("--demo_buffer_path", default="")
    parser.add_argument(
        "--robocasa_skip_demo_preload",
        action="store_true",
        help="Start a fresh RoboCasa run without seeding replay from demonstrations.",
    )
    parser.add_argument("--demo_bc_warmup_utd", default=-1, type=int)

    parser.add_argument("--use_vlm_embedding", default=0, type=int)
    parser.add_argument("--freeze_vision_encoder", default=0, type=int)
    parser.add_argument("--vlm_embedding_dim", default=2048, type=int)
    parser.add_argument("--vlm_seq_len", default=16, type=int)
    parser.add_argument("--vlm_base_config", default=None)

    parser.add_argument("--task_suite_name", default="libero_10")
    parser.add_argument("--task_id", default=8, type=int)
    parser.add_argument(
        "--libero_task",
        default="",
        help="Task name override; when set, it is resolved within the selected suite.",
    )
    parser.add_argument("--suite_manifest", default=None)
    parser.add_argument("--robocasa_env_name", default="")
    parser.add_argument("--robocasa_num_envs", type=int, default=0)
    parser.add_argument("--robocasa_group_updates", action="store_true")
    parser.add_argument("--robocasa_split", default="target")
    parser.add_argument(
        "--robocasa_native_target",
        action="store_true",
        help="Use native RoboCasa target resets and the official frozen policy without demonstrations.",
    )
    parser.add_argument(
        "--robocasa_eval_reset_config",
        default=None,
        help="OpenPI task configuration supplying the shared RoboCasa evaluation reset distribution.",
    )
    parser.add_argument(
        "--robocasa_eval_official_policy",
        action="store_true",
        help="Use the official RoboCasa checkpoint as the frozen policy for training or evaluation.",
    )
    parser.add_argument("--robocasa_horizon_scale", default=1.5, type=float)
    parser.add_argument("--robocasa_horizon_cap", default=0, type=int)
    parser.add_argument("--robocasa_use_right_view", default=0, type=int)
    parser.add_argument(
        "--robocasa_eval_robot_pose_noise",
        default=None,
        type=float,
        help="Override the OpenPI config's RoboCasa evaluation robot-pose noise.",
    )
    parser.add_argument(
        "--robocasa_eval_object_pose_noise",
        default=None,
        type=float,
        help="Override the OpenPI config's RoboCasa evaluation object XY noise (metres).",
    )
    parser.add_argument(
        "--robocasa_eval_object_ori_noise",
        default=None,
        type=float,
        help="Override the OpenPI config's RoboCasa evaluation object yaw noise (radians).",
    )
    parser.add_argument("--cartpole_horizon", default=100, type=int)

    parser.add_argument("--actor_arch", default="tanh_gaussian", choices=["tanh_gaussian", "mip"])
    parser.add_argument("--critic_arch", default="mlp_ensemble", choices=["mlp_ensemble", "mip_ensemble"])
    parser.add_argument("--mip_t_star", default=0.9, type=float)
    parser.add_argument("--mip_noise_std", default=0.01, type=float)
    parser.add_argument("--mip_use_film", default=0, type=int)
    parser.add_argument("--mip_q_noise_scale", default=1.0, type=float)
    return parser


def parse_args(argv: list[str] | None = None):
    train_kwargs = dict(
        actor_lr=1e-4,
        critic_lr=3e-4,
        hidden_dims=(256, 256, 256),
        cnn_features=(64, 64, 64, 64),
        cnn_strides=(2, 1, 1, 1),
        cnn_padding="VALID",
        latent_dim=200,
        discount=0.999,
        tau=0.005,
        critic_reduction="mean",
        dropout_rate=0.0,
        aug_next=True,
        color_jitter=True,
        use_bottleneck=True,
        encoder_type="small",
        encoder_norm="group",
        use_spatial_softmax=True,
        softmax_temperature=-1.0,
        num_qs=10,
        action_magnitude=1.0,
        num_cameras=1,
        critic_pop_base_actions=True,
        actor_pop_base_actions=False,
    )
    parser = build_parser()
    if argv is not None:
        parser.parse_args = lambda: argparse.ArgumentParser.parse_args(parser, argv)
    variant, _ = parse_training_args(train_kwargs, parser)

    for key in (
        "add_states",
        "use_zero_residual_initially",
        "predict_a_exec",
        "learn_std",
        "requery_base_policy",
        "b_o_n",
        "grad_a_q",
        "midas_use_trust_region",
        "use_huber_loss",
        "bc_on_success_only",
        "use_vlm_embedding",
        "freeze_vision_encoder",
        "wandb",
        "eval_only",
        "eval_base_only",
        "save_eval_videos",
        "round_robin_init_states",
        "mip_use_film",
        "robocasa_use_right_view",
    ):
        variant[key] = bool(variant[key])

    # Only prefix reward models supply the progress sequence for shaping.
    if not isfinite(variant.reward_shaping_alpha) or variant.reward_shaping_alpha <= 0.0:
        parser.error("--reward_shaping_alpha must be finite and > 0")
    if variant.reward_synthesis != REWARD_SYNTHESIS_ADDITIVE:
        if variant.reward_type not in {"robometer", "roborubric"}:
            parser.error(f"--reward_synthesis {variant.reward_synthesis} requires --reward_type robometer or roborubric")
    if variant.reward_synthesis == REWARD_SYNTHESIS_SHIFTED_PBRS:
        if not isfinite(variant.discount) or not 0.0 < variant.discount <= 1.0:
            parser.error("--reward_synthesis shifted_pbrs requires 0 < --discount <= 1")
    elif variant.reward_shaping_alpha != SHIFTED_PBRS_ALPHA:
        parser.error("--reward_shaping_alpha requires --reward_synthesis shifted_pbrs")

    # Require explicit opt-out of success replay only for model-only training.
    if variant.reward_synthesis == REWARD_SYNTHESIS_PROGRESS_ONLY:
        ratio = variant.success_buffer_ratio
        if ratio is None or not isfinite(ratio) or ratio != 0.0:
            parser.error("--reward_synthesis progress_only requires --success_buffer_ratio 0")
        if variant.bc_reg_coeff > 0.0 and variant.bc_on_success_only:
            parser.error("--reward_synthesis progress_only forbids --bc_on_success_only 1 when --bc_reg_coeff > 0")
    elif variant.success_buffer_ratio is None:
        variant.success_buffer_ratio = 0.0

    if variant.roborubric_rubric_path is not None:
        if variant.reward_type != "roborubric":
            parser.error("--roborubric_rubric_path requires --reward_type roborubric")
        if not variant.roborubric_rubric_path.strip():
            parser.error("--roborubric_rubric_path must be non-empty")
    if variant.demo_bc_warmup_utd <= 0:
        variant.demo_bc_warmup_utd = variant.multi_grad_step
    if variant.eval_base_only:
        variant.eval_only = True
        if variant.restore_checkpoint_path or variant.resume_dir:
            parser.error(
                "--eval_base_only cannot be combined with --restore_checkpoint_path/"
                "--checkpoint_dir or --resume_dir; use --pi_05_ckpt_dir for the BC checkpoint"
            )
        if not 0 < variant.query_freq <= variant.chunk_len:
            parser.error("--eval_base_only requires 0 < --query_freq <= --chunk_len")
    if variant.resume_dir and variant.restore_checkpoint_path:
        parser.error("--resume_dir and --restore_checkpoint_path are mutually exclusive")
    if variant.robocasa_native_target:
        if variant.env != "robocasa" or variant.robocasa_split != "target":
            parser.error("--robocasa_native_target requires RoboCasa with --robocasa_split target")
        if variant.robocasa_eval_reset_config:
            parser.error("--robocasa_native_target uses native resets without --robocasa_eval_reset_config")
        if variant.action_dim > 0 and variant.action_dim not in (7, 12):
            parser.error("--robocasa_native_target supports action dimensions 7 and 12")
        if not variant.eval_only and variant.robocasa_num_envs < 2:
            parser.error("--robocasa_native_target training requires at least two online RoboCasa workers")
        variant.robocasa_eval_official_policy = True
        variant.robocasa_use_right_view = True
    official_midas = variant.robocasa_eval_official_policy and not variant.eval_base_only
    if variant.robocasa_eval_official_policy and variant.env != "robocasa":
        parser.error("--robocasa_eval_official_policy requires RoboCasa")
    if official_midas and (
        not variant.use_vlm_embedding or variant.vlm_embedding_dim != 1024 or variant.vlm_base_config
    ):
        parser.error(
            "Official RoboCasa MiDAS requires --use_vlm_embedding 1 "
            "--vlm_embedding_dim 1024 from the same frozen policy"
        )
    if variant.env != "cartpole" and not variant.robocasa_native_target and not variant.pi_05_config:
        parser.error("--pi_05_config is required for LIBERO and RoboCasa")
    if variant.env != "cartpole" and not variant.pi_05_ckpt_dir:
        parser.error("--pi_05_ckpt_dir is required for LIBERO and RoboCasa")
    if variant.env == "robocasa" and not variant.robocasa_env_name:
        parser.error("--robocasa_env_name is required for RoboCasa")
    for model in ("robometer", "roborubric"):
        workers = getattr(variant, f"{model}_request_workers")
        if variant.reward_type != model:
            if workers is not None or getattr(variant, f"{model}_record_dir") is not None:
                parser.error(f"{model} request options require --reward_type {model}")
            continue
        if (
            not variant.robocasa_native_target or variant.eval_only or variant.predict_a_exec
            or variant.action_dim != 7
        ):
            parser.error(f"--reward_type {model} requires native RoboCasa seven-dimensional residual training")
        endpoint = getattr(variant, f"{model}_url")
        model_id = getattr(variant, f"{model}_model_id")
        if not endpoint or not model_id:
            parser.error(f"{model} requires --{model}_url and --{model}_model_id")
        try:
            url = urlsplit(endpoint)
            valid_url = (
                url.scheme == "http" and url.hostname and url.username is None
                and url.path in ("", "/") and not url.query and not url.fragment
                and (url.port is None or url.port > 0)
            )
        except ValueError:
            valid_url = False
        if not valid_url:
            parser.error(f"--{model}_url must be a base HTTP URL, such as http://127.0.0.1:8001")
        if not model_id.strip():
            parser.error(f"--{model}_model_id must be non-empty")
        timeout = getattr(variant, f"{model}_timeout_s")
        if not isfinite(timeout) or timeout <= 0:
            parser.error(f"--{model}_timeout_s must be finite and positive")
        if workers is not None and workers < 1:
            parser.error(f"--{model}_request_workers must be positive")
    if variant.robocasa_num_envs:
        if variant.env != "robocasa" or variant.eval_only or variant.robocasa_num_envs < 2:
            parser.error("--robocasa_num_envs requires at least two online RoboCasa workers")
        if not (
            (official_midas or 0 < variant.query_freq == variant.chunk_len)
            and variant.requery_base_policy and variant.use_vlm_embedding
            and not variant.actor_pop_base_actions and not variant.vlm_base_config
            and variant.reward_type in {"sparse", "robometer", "roborubric"}
        ):
            parser.error("Vector RoboCasa requires fresh action chunks, VLM features and sparse, RoboMeter or RoboRubric rewards")
        if not variant.predict_a_exec and not (variant.robocasa_native_target and variant.action_dim == 7):
            parser.error("Vector RoboCasa residuals require --robocasa_native_target with --action_dim 7")
    if variant.robocasa_group_updates and not variant.robocasa_num_envs:
        parser.error("Grouped updates require vector RoboCasa training")
    if variant.robocasa_group_updates and (
        min(variant.num_critic_updates, variant.num_actor_updates, variant.eval_interval) < 1
        or (
            variant.bc_warmup_steps > 0
            and min(variant.bc_warmup_num_critic_updates, variant.bc_warmup_num_actor_updates) < 1
        )
    ):
        parser.error("Grouped updates require positive update counts and evaluation interval")
    if variant.robocasa_max_online_chunks is not None:
        if not variant.robocasa_num_envs:
            parser.error("--robocasa_max_online_chunks requires vector RoboCasa training")
        if variant.robocasa_max_online_chunks <= 0:
            parser.error("--robocasa_max_online_chunks must be positive")
    if variant.eval_only and not variant.eval_base_only and not variant.restore_checkpoint_path:
        parser.error("--restore_checkpoint_path is required with --eval_only")
    if variant.eval_episodes <= 0:
        parser.error("--eval_episodes/--num_evals must be greater than zero")
    if variant.robocasa_eval_reset_config and (variant.env != "robocasa" or not variant.eval_only):
        parser.error("--robocasa_eval_reset_config requires RoboCasa evaluation")
    if variant.pos_perturb_radius < 0:
        parser.error("--pos_perturb_radius cannot be negative")
    if variant.pos_perturb_radius and variant.env != "libero":
        parser.error("--pos_perturb_radius is supported only for LIBERO")
    for noise_name in (
        "robocasa_eval_robot_pose_noise",
        "robocasa_eval_object_pose_noise",
        "robocasa_eval_object_ori_noise",
    ):
        noise_value = getattr(variant, noise_name)
        if noise_value is not None and noise_value < 0:
            parser.error(f"--{noise_name} cannot be negative")
    if (
        not variant.eval_base_only
        and variant.midas_use_trust_region
        and variant.midas_a_star_delta_clip_norm is None
    ):
        parser.error(
            "--midas_a_star_delta_clip_norm is required when "
            "--midas_use_trust_region=1"
        )
    if not official_midas and not variant.requery_base_policy and variant.chunk_len % variant.query_freq:
        parser.error("--chunk_len must be divisible by --query_freq")
    return variant


def main(argv: list[str] | None = None) -> None:
    variant = parse_args(argv)
    if variant.robocasa_num_envs:
        multiprocessing.set_start_method("spawn")
    from training.train_sim import main_residual

    main_residual(variant)


if __name__ == "__main__":
    main()
