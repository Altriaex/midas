"""Training utilities for MIDAS in simulation.

This module implements the MIDAS training loop where:
- A frozen base policy (Pi-0.5) produces base action chunks
- SAC predicts residual actions in environment action space
- Executed actions are: a_exec = clip(base_action + alpha * delta, -1, 1)

The key difference from DSRL-pi is that SAC operates in env action space,
not diffusion noise space.
"""

import csv
import json
import os
import time
from pathlib import Path
from typing import Optional
from tqdm import tqdm
import numpy as np
import wandb
import jax
import jax.numpy as jnp
from openpi_client import image_tools
import math
import PIL
from midas.data.dataset import concat_recursive
from midas.utils.resume import gc_old_snapshots
from midas.utils.reproducibility import (
    EVAL_SEED_OFFSET,
    capture_component_rng_state,
    capture_process_rng_state,
    capture_training_rng_state,
    encode_rng_state,
    restore_component_rng_state,
    restore_process_rng_state,
    seed_component,
    seed_environment,
    seed_process,
)
from midas.utils.snapshots import (
    SnapshotState,
    _atomic_save,
    _maybe_save_buffer_delta,
    _seed_snapshot_state_from_resume,
    write_json_manifest,
)
from flax.core import frozen_dict
from training.reward_synthesis import (
    REWARD_SYNTHESIS_ADDITIVE,
    SHIFTED_PBRS_ALPHA,
    synthesize_chunk_rewards,
    uses_simulator_termination,
)


def _zero_pad_actions(actions, env_action_dim):
    """Pad a reduced action with trailing zeros for the full environment."""
    actions = np.asarray(actions)
    if actions.shape[-1] == env_action_dim:
        return actions
    if actions.shape[-1] > env_action_dim:
        raise ValueError(
            f"Action dimension {actions.shape[-1]} exceeds environment action "
            f"dimension {env_action_dim}"
        )
    padded = np.zeros(actions.shape[:-1] + (env_action_dim,), dtype=actions.dtype)
    padded[..., :actions.shape[-1]] = actions
    return padded


def _save_resume_snapshot(variant, agent, online_replay_buffer, success_replay_buffer,
                          wandb_logger, step, total_env_steps,
                          snapshot_state: SnapshotState, env=None, agent_dp=None, *,
                          checkpoint_index=None, milestone_index=None, final_checkpoint=False,
                          total_online_chunks=None):
    """Persist agent ckpt + replay-buffer deltas + train_state JSON for pre-emption resume.

    Layout under ``variant.outputdir``:
        checkpoint<step>/                                  (Orbax — atomic tmp-dir + rename internally)
        replay_buffer/online/<lo>_<hi>.pkl                 (global delta pool; atomic .tmp + rename;
        replay_buffer/success/<lo>_<hi>.pkl                  cumulative chain across all saves)
        train_state/<step>.json                            (manifest with cumulative delta files and
                                                            reproducibility state; written LAST)

    The strict write order makes resume robust to mid-save pre-emption:
    ``resolve_resume`` keys off ``train_state/<step>.json``, which is renamed
    into place only after every delta listed in the manifest is on disk.
    """
    save_dir = variant.outputdir
    # For vector snapshots only the manifest-based cleanup may prune model files.
    # Flax retains every positive step with a spacing of one, even before the new manifest is durable.
    model_keep_spacing = 1 if checkpoint_index is not None or final_checkpoint else variant.checkpoint_interval
    agent.save_checkpoint(save_dir, step, model_keep_spacing)

    _maybe_save_buffer_delta(online_replay_buffer, 'online', save_dir, snapshot_state.online)
    _maybe_save_buffer_delta(success_replay_buffer, 'success', save_dir, snapshot_state.success)

    ts_dir = os.path.join(save_dir, 'train_state')
    os.makedirs(ts_dir, exist_ok=True)
    wandb_run_id = wandb.run.id if (wandb_logger.wandb_logging and wandb.run is not None) else None
    launch_group_id = variant.get('launch_group_id', '')
    group_name = f"{variant.prefix}_{launch_group_id}" if launch_group_id else ''
    reproducibility_state = capture_training_rng_state(
        env=env,
        base_policy=agent_dp,
        replay_buffer=online_replay_buffer,
        success_replay_buffer=success_replay_buffer,
    )
    train_state = {
        'step': int(step),
        'total_env_steps': int(total_env_steps),
        'exp_name': os.path.basename(save_dir.rstrip('/')),
        'wandb_run_id': wandb_run_id,
        'group_name': group_name,
        'format_version': 3,
        'reproducibility_state': encode_rng_state(reproducibility_state),
        'online': {
            'traj_count': int(online_replay_buffer._traj_counter),
            'size': int(online_replay_buffer.size),
            'delta_files': list(snapshot_state.online.prev_delta_files),
        },
        'success': {
            'traj_count': int(success_replay_buffer._traj_counter) if success_replay_buffer is not None else 0,
            'size': int(success_replay_buffer.size) if success_replay_buffer is not None else 0,
            'delta_files': list(snapshot_state.success.prev_delta_files),
        },
    }

    if variant.get("reward_config") is not None:
        train_state["reward_config"] = variant.reward_config
    if variant.get("reward_type") == "roborubric":
        train_state.update(task=variant.robocasa_env_name, seed=variant.seed)
    if total_online_chunks is not None:
        train_state['total_online_chunks'] = int(total_online_chunks)
    if checkpoint_index is not None:
        train_state['checkpoint_index'] = int(checkpoint_index)
    if milestone_index is not None:
        train_state['checkpoint_milestone'] = int(milestone_index)
    if final_checkpoint:
        train_state['final_checkpoint'] = True

    swanlab_run_id = getattr(wandb_logger, 'swanlab_run_id', None)
    if swanlab_run_id:
        train_state['swanlab_run_id'] = swanlab_run_id

    def _write_json(p):
        with open(p, 'w') as f:
            json.dump(train_state, f, indent=2)

    # The agent checkpoint write is async (Orbax AsyncCheckpointer). Block
    # here so the train_state JSON marker — which downstream resume keys off
    # to mean "this snapshot is complete and durable" — is only renamed into
    # place after the checkpoint files actually finish writing.
    agent.wait_for_checkpoints()
    _atomic_save(_write_json, os.path.join(ts_dir, f'{step}.json'))

    gc_old_snapshots(save_dir, current_step=step,
                     keep_every_n=variant.get('keep_checkpoint_interval', None))


def _quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def obs_to_img(obs, variant):
    """Convert raw observation to resized image for DSRL actor/critic."""
    if variant.env == 'libero':
        curr_image = obs["agentview_image"][::-1, ::-1]
    elif variant.env == 'robocasa':
        curr_image = obs["video.robot0_agentview_left"]
    elif variant.env == 'cartpole':
        curr_image = obs["image"]
    else:
        raise NotImplementedError(f"Unknown env: {variant.env}")
    if variant.resize_image > 0:
        curr_image = np.array(PIL.Image.fromarray(curr_image).resize((variant.resize_image, variant.resize_image)))
    return curr_image


def obs_to_pi_zero_input(obs, variant):
    """Convert raw observation to Pi-0/Pi-0.5 input format."""
    if variant.env == 'libero':
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        img = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(img, 224, 224)
        )
        wrist_img = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(wrist_img, 224, 224)
        )
        
        obs_pi_zero = {
            "observation/image": img,
            "observation/wrist_image": wrist_img,
            "observation/state": np.concatenate(
                (
                    obs["robot0_eef_pos"],
                    _quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                )
            ),
            "prompt": str(variant.task_description),
        }
    elif variant.env == 'robocasa':
        img = np.ascontiguousarray(obs["video.robot0_agentview_left"])
        wrist_img = np.ascontiguousarray(obs["video.robot0_eye_in_hand"])
        prompt = obs.get("annotation.human.task_description")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("RoboCasa observation requires a nonempty natural-language task description")
        img = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(img, 224, 224)
        )
        wrist_img = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(wrist_img, 224, 224)
        )
        state = np.concatenate((
            obs["state.end_effector_position_relative"],
            obs["state.end_effector_rotation_relative"],
            obs["state.base_position"],
            obs["state.base_rotation"],
            obs["state.gripper_qpos"],
        ), axis=0)
        obs_pi_zero = {
            "observation/image": img,
            "observation/wrist_image": wrist_img,
            "observation/state": state,
            "prompt": prompt,
        }
        if variant.get("robocasa_use_right_view", False):
            right_img = np.ascontiguousarray(obs["video.robot0_agentview_right"])
            obs_pi_zero["observation/image_right"] = image_tools.convert_to_uint8(
                image_tools.resize_with_pad(right_img, 224, 224)
            )
    elif variant.env == 'cartpole':
        # CartPole uses ZeroBasePolicy, so this is never actually called
        # for inference, but we define it for consistency
        obs_pi_zero = {
            "state": obs["state"],
            "image": obs["image"],
        }
    else:
        raise NotImplementedError(f"Unknown env: {variant.env}")
    return obs_pi_zero


def obs_to_qpos(obs, variant):
    """Extract qpos (proprioceptive state) from observation."""
    if variant.env == 'libero':
        qpos = np.concatenate(
            (
                obs["robot0_eef_pos"],
                _quat2axisangle(obs["robot0_eef_quat"]),
                obs["robot0_gripper_qpos"],
            )
        )
    elif variant.env == 'robocasa':
        qpos = np.concatenate((
            obs["state.end_effector_position_relative"],
            obs["state.end_effector_rotation_relative"],
            obs["state.base_position"],
            obs["state.base_rotation"],
            obs["state.gripper_qpos"],
        ), axis=0)
    elif variant.env == 'cartpole':
        qpos = obs["state"]
    else:
        raise NotImplementedError(f"Unknown env: {variant.env}")
    return qpos



def _compute_mc_returns(rewards, gamma):
    """Discounted Monte-Carlo return-to-go for one trajectory's query-level rewards.

    ``mc[t] = rewards[t] + gamma * mc[t+1]`` with ``mc[T-1] = rewards[T-1]``. This
    is a pure within-trajectory return with no bootstrap past truncation.
    """
    rewards = np.asarray(rewards, dtype=np.float32)
    mc = np.zeros_like(rewards)
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        running = rewards[t] + gamma * running
        mc[t] = running
    return mc


def _sample_actor_batch(
    replay_buffer, success_replay_buffer,
    batch_size, success_buffer_ratio,
    success_buffer_min_size, use_success_buffer,
    shard_fn=None,
    *, include_pixels=True,
):
    """Sample a batch for actor updates, optionally mixing in success buffer data.
    
    If success buffer is enabled and has enough data, composes the batch as:
        - (1 - success_buffer_ratio) * batch_size samples from main buffer
        - success_buffer_ratio * batch_size samples from success buffer
    Otherwise, samples entirely from the main buffer.
    
    Args:
        replay_buffer: Main replay buffer (all data).
        success_replay_buffer: Success-only replay buffer (may be None).
        batch_size: Total batch size.
        success_buffer_ratio: Fraction of batch from success buffer (e.g., 0.2).
        success_buffer_min_size: Minimum samples in success buffer before using it.
        use_success_buffer: Whether success buffer mixing is enabled.
        shard_fn: Optional function to shard batch across devices.
        
    Returns:
        FrozenDict batch for actor update.
    """
    # Check if success buffer is ready
    success_buffer_ready = (
        use_success_buffer
        and success_replay_buffer is not None
        and len(success_replay_buffer) >= success_buffer_min_size
    )
    
    sample_options = {} if include_pixels else {"include_pixels": False}
    if success_buffer_ready:
        success_batch_size = max(1, int(batch_size * success_buffer_ratio))
        main_batch_size = batch_size - success_batch_size
        
        main_batch = replay_buffer.sample(main_batch_size, **sample_options)
        success_batch = success_replay_buffer.sample(success_batch_size, **sample_options)
        
        # Concatenate: concat_recursive handles nested dicts
        mixed = concat_recursive([main_batch, success_batch])
        batch = frozen_dict.freeze(mixed)
    else:
        batch = replay_buffer.sample(batch_size, **sample_options)
    
    if shard_fn is not None:
        batch = shard_fn(batch)
    
    return batch


def _grouped_rollout_metrics(variant, agent, start_step, num_steps, sample_mixed, sample_bc, eval_interval):
    """Stage half a rollout at a time, respecting optimizer and evaluation boundaries."""
    end = start_step + num_steps
    midpoint = start_step + (num_steps + 1) // 2
    step = start_step
    while step < end:
        in_bc_warmup = step < variant.bc_warmup_steps
        group_end = midpoint if step < midpoint else end
        if eval_interval:
            group_end = min(group_end, (step // eval_interval + 1) * eval_interval)
        if in_bc_warmup:
            group_end = min(group_end, variant.bc_warmup_steps)
            critic_updates = variant.bc_warmup_num_critic_updates
            actor_updates = variant.bc_warmup_num_actor_updates
            sample_actor = sample_bc
        else:
            critic_updates = variant.num_critic_updates
            actor_updates = variant.num_actor_updates
            sample_actor = sample_mixed

        # Stage the current segment in [learner step, update, batch, ...] order.
        chunks = group_end - step
        first = sample_mixed()
        critic_batches = jax.tree.map(
            lambda value: np.empty((chunks, critic_updates, *value.shape), dtype=value.dtype), first,
        )
        actor_batches = jax.tree.map(
            lambda value: np.empty((chunks, actor_updates, *value.shape), dtype=value.dtype), first,
        )
        for chunk in range(chunks):
            for count, batches, sample in (
                (critic_updates, critic_batches, sample_mixed),
                (actor_updates, actor_batches, sample_actor),
            ):
                for index in range(count):
                    batch = first if chunk == 0 and batches is critic_batches and index == 0 else sample()
                    jax.tree.map(
                        lambda destination, value: np.copyto(destination[chunk, index], value),
                        batches, batch,
                    )

        reward_type = variant.get("reward_type")
        if step == start_step and reward_type in {"robometer", "roborubric"}:
            # Log the existing draw and its staged [batch] slice without advancing the replay RNG.
            service_name = "RoboMeter" if reward_type == "robometer" else "RoboRubric"
            print(f"[MIDAS {service_name} critic batch] " + json.dumps({
                "learner_step": step,
                "sampled_rewards": first["rewards"].tolist(),
                "staged_rewards": critic_batches["rewards"][0, 0].tolist(),
            }), flush=True)

        # Release staged inputs before preparing the next segment.
        del first, batch, batches
        metrics = agent.update_rollout((critic_batches, actor_batches), in_bc_warmup=in_bc_warmup)
        del critic_batches, actor_batches
        for index in range(chunks):
            yield jax.tree.map(lambda values: values[index], metrics)
        del metrics
        step = group_end


def trajwise_alternating_training_loop_residual(
    variant, agent, env, eval_env, online_replay_buffer, replay_buffer, wandb_logger,
    perform_control_evals=True, shard_fn=None, agent_dp=None, success_replay_buffer=None,
    agent_vlm=None, start_step=0, start_total_env_steps=0,
    snapshot_state: Optional[SnapshotState] = None,
    collect_batch=None, start_online_chunks=0,
):
    """Main training loop for MIDAS.
    
    Args:
        variant: Training configuration.
        agent: MIDAS agent (MidasLearner).
        env: Training environment.
        eval_env: Evaluation environment.
        online_replay_buffer: Replay buffer for online data.
        replay_buffer: Main replay buffer (same as online for pure online RL).
        wandb_logger: WandB logger.
        perform_control_evals: Whether to run policy evaluations.
        shard_fn: Function to shard batches across devices.
        agent_dp: Frozen base policy (Pi-0.5 / Pi-0).
        success_replay_buffer: Optional separate buffer for successful trajectories.
    """
    # Success buffer configuration
    success_buffer_ratio = variant.get('success_buffer_ratio', 0.0)
    success_buffer_min_size = variant.get('success_buffer_min_size', 100)
    use_success_buffer = (success_replay_buffer is not None and success_buffer_ratio > 0.0)
    
    if use_success_buffer:
        # Compute split sizes for mixed actor batches
        success_batch_size = max(1, int(variant.batch_size * success_buffer_ratio))
        main_batch_size = variant.batch_size - success_batch_size
        print(f'[Success Buffer] Enabled: ratio={success_buffer_ratio}, '
              f'main_batch={main_batch_size}, success_batch={success_batch_size}, '
              f'min_size={success_buffer_min_size}')

    total_env_steps = start_total_env_steps
    total_online_chunks = start_online_chunks
    online_chunk_limit = variant.get('robocasa_max_online_chunks', None)
    native_target = variant.get('robocasa_native_target', False)
    reward_type = variant.get("reward_type")
    use_http_reward = reward_type in {"robometer", "roborubric"}

    i = start_step

    # Derive the last scheduled learner evaluation from the nominal update budget.
    last_scheduled_eval_step = 0
    if online_chunk_limit is not None and native_target and perform_control_evals and variant.eval_interval > 0:
        nominal_update_steps = online_chunk_limit * variant.multi_grad_step
        last_scheduled_eval_step = nominal_update_steps - nominal_update_steps % variant.eval_interval

    def online_collection_finished():
        return online_chunk_limit is not None and total_online_chunks >= online_chunk_limit

    def training_finished():
        if online_chunk_limit is None:
            return i > variant.max_steps
        # Small collection-only runs may finish before replay is ready for learning.
        return online_collection_finished() and (
            i >= last_scheduled_eval_step or len(online_replay_buffer) <= variant.start_online_updates
        )

    is_resumed = start_step > 0 or start_total_env_steps > 0
    if snapshot_state is None:
        snapshot_state = SnapshotState()
    if is_resumed:
        print(f'[Resume] start_step={start_step}, start_total_env_steps={start_total_env_steps}')
    # BC warmup configuration
    bc_warmup_steps = variant.get('bc_warmup_steps', 0)
    bc_warmup_num_critic_updates = variant.get('bc_warmup_num_critic_updates', 10)
    bc_warmup_num_actor_updates = variant.get('bc_warmup_num_actor_updates', 1)
    if bc_warmup_steps > 0:
        print(f'[BC Warmup] Enabled: warmup_steps={bc_warmup_steps}, '
              f'critic_updates={bc_warmup_num_critic_updates}, '
              f'actor_updates={bc_warmup_num_actor_updates}')
    
    if not (native_target and is_resumed):
        wandb_logger.log({'num_online_samples': 0}, step=i)
        wandb_logger.log({'num_online_trajs': 0}, step=i)
        wandb_logger.log({'env_steps': 0}, step=i)

    # Demo BC warmup: if buffer was pre-seeded with demo data, run BC updates
    # over all demo transitions before any online collection.
    # Skipped on resume — the restored `i` already accounts for these steps.
    demo_buffer_size = len(replay_buffer)
    num_critic_updates = getattr(variant, 'num_critic_updates', 1)
    num_actor_updates = getattr(variant, 'num_actor_updates', 1)
    demo_bc_steps = 0
    if not is_resumed and demo_buffer_size > 0:
        demo_bc_utd = variant.demo_bc_warmup_utd
        demo_bc_steps = demo_buffer_size * demo_bc_utd
        print(f'[Demo BC Warmup] Buffer has {demo_buffer_size} demo transitions, '
              f'running {demo_bc_steps} BC grad steps '
              f'(UTD={demo_bc_utd}, '
              f'critic_updates={bc_warmup_num_critic_updates}, '
              f'actor_updates={bc_warmup_num_actor_updates})')
        for step in tqdm(range(demo_bc_steps), desc='demo BC warmup'):
            critic_info = {}
            for _ in range(bc_warmup_num_critic_updates):
                batch = replay_buffer.sample(variant.batch_size)
                if shard_fn is not None:
                    batch = shard_fn(batch)
                critic_info = agent.update_critic(batch)

            actor_info = {}
            for _ in range(bc_warmup_num_actor_updates):
                actor_batch = replay_buffer.sample(variant.batch_size)
                if shard_fn is not None:
                    actor_batch = shard_fn(actor_batch)
                actor_info = agent.update_actor_bc(actor_batch)

            if step % variant.log_interval == 0:
                combined_info = {**critic_info, **actor_info}
                combined_info = {k: jax.device_get(v) for k, v in combined_info.items()}
                for k, v in combined_info.items():
                    if hasattr(v, 'ndim') and v.ndim == 0:
                        wandb_logger.log({f'demo_bc_warmup/{k}': v}, step=step)
                    elif not hasattr(v, 'ndim'):
                        wandb_logger.log({f'demo_bc_warmup/{k}': v}, step=step)
        print(f'[Demo BC Warmup] Complete.')
        i += demo_bc_steps

    checkpoint_interval = variant.checkpoint_interval
    keep_interval = variant.get('keep_checkpoint_interval', None)
    milestone_spacing = keep_interval // checkpoint_interval if keep_interval and checkpoint_interval > 0 else None
    last_eval_step = None
    if native_target and perform_control_evals and not is_resumed:
        print('Performing evaluation for initial checkpoint...')
        perform_control_eval_residual(agent, eval_env, i, variant, wandb_logger, agent_dp)
        last_eval_step = i

    # A resumed run starts at the saved batch boundary, including every threshold it crossed.
    last_checkpoint_index = i // checkpoint_interval if checkpoint_interval > 0 else 0
    if collect_batch is not None and not is_resumed and training_finished():
        _save_resume_snapshot(
            variant, agent, online_replay_buffer, success_replay_buffer,
            wandb_logger, step=i, total_env_steps=total_env_steps,
            snapshot_state=snapshot_state, env=env, agent_dp=agent_dp,
            checkpoint_index=last_checkpoint_index or None, final_checkpoint=True,
            total_online_chunks=total_online_chunks,
        )

    grouped_updates = variant.get("robocasa_group_updates", False)
    if grouped_updates:
        def sample_mixed():
            return _sample_actor_batch(
                replay_buffer, success_replay_buffer, variant.batch_size,
                success_buffer_ratio, success_buffer_min_size, use_success_buffer,
                include_pixels=False,
            )

        def sample_bc():
            return replay_buffer.sample(variant.batch_size, include_pixels=False)

    vector_batches = 0
    vector_update_seen = False
    progress_total, progress_start = variant.max_steps, i
    if online_chunk_limit is not None:
        progress_total, progress_start = online_chunk_limit, total_online_chunks
    with tqdm(total=progress_total, initial=progress_start) as pbar:
        while not training_finished():
            cycle_started = time.monotonic()
            collecting = not online_collection_finished()
            if not collecting:
                # A restored run can finish its scheduled updates from replay alone.
                trajectories = []
            elif collect_batch is None:
                trajectories = [collect_traj_residual(variant, agent, env, i, agent_dp, agent_vlm=agent_vlm)]
            else:
                trajectories = collect_batch(variant, agent, env, i, agent_dp)
            collection_finished = time.monotonic()
            rollout_seconds = collection_finished - cycle_started

            # Resolve every trajectory before changing rewards or inserting a single transition.
            if use_http_reward and collecting:
                waiting_started = time.monotonic()
                histories = [traj.pop("reward_scores") for traj in trajectories]
                client = histories[0].client
                pending_at_collection_end = sum(
                    not future.done() for history in histories for future in history.scores
                )
                try:
                    scored_trajectories = [history.results() for history in histories]
                    for history, scores, traj in zip(histories, scored_trajectories, trajectories, strict=True):
                        if len(scores) != len(traj["actions"]):
                            raise ValueError(
                                f"{history.trajectory_id}: {len(scores)} scores for {len(traj['actions'])} blocks"
                            )
                        for block, score in enumerate(scores, start=1):
                            env_step = min(block * variant.query_freq, traj["env_steps"])
                            request_id = f"{history.trajectory_id}/b{block}/s{env_step}"
                            if (
                                score["request_id"] != request_id or score["model"] != client.model_id
                                or score["frame_index"] != block or score["env_step"] != env_step
                                or score["image_count"] != block + 1
                            ):
                                raise ValueError(f"{request_id}: score coordinates differ from the collected block")
                except (RuntimeError, ValueError) as exc:
                    requests = [future for history in histories for future in history.scores]
                    settled = [future for future in requests if future.done() and not future.cancelled()]
                    errors = [str(future.exception()) for future in settled if future.exception() is not None]
                    print(f"[MIDAS {client.service_name} rejected batch] " + json.dumps({
                        "task": variant.robocasa_env_name_resolved,
                        "requests": len(requests),
                        "valid_responses": len(settled) - len(errors),
                        "failed_responses": len(errors),
                        "pending_responses": len(requests) - len(settled),
                        "errors": errors or [str(exc)],
                        "online_replay_size": len(online_replay_buffer),
                        "success_replay_size": len(success_replay_buffer) if success_replay_buffer is not None else 0,
                        "total_online_chunks": total_online_chunks,
                        "learner_step": i,
                    }), flush=True)
                    raise
                reward_finished = time.monotonic()
                wait_seconds = reward_finished - waiting_started

                # Combine [block] scores only after validating the entire batch.
                reward_synthesis = variant.get("reward_synthesis", REWARD_SYNTHESIS_ADDITIVE)
                shaping_alpha = variant.get("reward_shaping_alpha", SHIFTED_PBRS_ALPHA)
                block_discount = variant.discount ** variant.query_freq
                for scores, traj in zip(scored_trajectories, trajectories, strict=True):
                    progress = np.asarray([score["progress"] for score in scores])
                    base_rewards = traj["rewards"]
                    synthesized_rewards, prev_progress, shaping_rewards = synthesize_chunk_rewards(
                        base_rewards,
                        traj["masks"],
                        progress,
                        synthesis=reward_synthesis,
                        block_discount=block_discount,
                        shaping_alpha=shaping_alpha,
                    )
                    traj["rewards"] = synthesized_rewards
                    for block, score in enumerate(scores):
                        score["prev_progress"] = float(prev_progress[block])
                        score["shaping_reward"] = float(shaping_rewards[block])
                        score["base_reward"] = float(base_rewards[block])
                        score["reward"] = float(traj["rewards"][block])
                        score["mask"] = float(traj["masks"][block])
                if client.record_dir is not None:
                    record_path = Path(client.record_dir) / f"{client.run_id}-batch{vector_batches}.json"
                    write_json_manifest({
                        "task_name": variant.robocasa_env_name_resolved,
                        "seed": variant.seed,
                        "batch": vector_batches,
                        "batch_started_at": cycle_started,
                        "collection_finished_at": collection_finished,
                        "trajectories": [
                            {
                                "trajectory_id": history.trajectory_id,
                                "worker": worker,
                                "task": history.task,
                                "images": history.recorded_images,
                                "termination": history.termination,
                                "blocks": scores,
                            }
                            for worker, (history, scores) in enumerate(
                                zip(histories, scored_trajectories, strict=True)
                            )
                        ],
                    }, record_path)

            insertion_started = time.monotonic()
            for worker, traj in enumerate(trajectories):
                if use_http_reward:
                    online_start = len(online_replay_buffer)
                    success_start = len(success_replay_buffer) if success_replay_buffer is not None else None
                add_online_data_to_buffer_residual(variant, traj, online_replay_buffer, success_replay_buffer)
                if use_http_reward:
                    online_end = len(online_replay_buffer)
                    online_slice = slice(online_start, online_end)
                    success_range = None
                    if success_start is not None and len(success_replay_buffer) > success_start:
                        success_end = len(success_replay_buffer)
                        success_range = [success_start, success_end]
                        success_rewards = success_replay_buffer.data["rewards"][success_start:success_end].tolist()
                    else:
                        success_rewards = [None] * (online_end - online_start)
                    for score, reward, mc_return, success_reward in zip(
                        scored_trajectories[worker],
                        online_replay_buffer.data["rewards"][online_slice],
                        online_replay_buffer.data["mc_returns"][online_slice],
                        success_rewards,
                        strict=True,
                    ):
                        score["replay_reward"] = float(reward)
                        score["mc_return"] = float(mc_return)
                        score["success_replay_reward"] = success_reward
                    print(f"[MIDAS {client.service_name} trajectory] " + json.dumps({
                        "task": variant.robocasa_env_name_resolved,
                        "instruction": histories[worker].task,
                        "worker": worker,
                        "success": traj["is_success"],
                        "ever_success": traj["ever_success"],
                        "env_return": traj["episode_return"],
                        "training_return": float(traj["rewards"].sum()),
                        "replay_range": [online_start, online_end],
                        "success_replay_range": success_range,
                        "blocks": scored_trajectories[worker],
                    }), flush=True)
            if use_http_reward and collecting:
                del histories, history
            replay_inserted = time.monotonic()
            insertion_seconds = replay_inserted - insertion_started
            batch_env_steps = sum(traj['env_steps'] for traj in trajectories)
            batch_transitions = sum(len(traj["rewards"]) for traj in trajectories)
            if collect_batch is not None and total_online_chunks is not None:
                total_online_chunks += batch_transitions
            total_env_steps += batch_env_steps
            total_trajectories = online_replay_buffer._traj_counter
            print('online buffer timesteps length:', len(online_replay_buffer))
            print('online buffer num traj:', total_trajectories)
            if success_replay_buffer is not None:
                print('success buffer timesteps length:', len(success_replay_buffer))
            print('total env steps:', total_env_steps)
            
            if collect_batch is None and variant.get("num_online_gradsteps_batch", -1) > 0:
                num_gradsteps = variant.num_online_gradsteps_batch
            else:
                num_gradsteps = batch_transitions * variant.multi_grad_step
            if online_collection_finished():
                # Finish the last scheduled evaluation without collecting extra samples.
                num_gradsteps = max(num_gradsteps, last_scheduled_eval_step - i)
            before_updates = i
            critic_updates = actor_updates = 0
            eval_seconds = 0.0
            updates_started = time.monotonic()

            # UTD ratios: num_critic_updates and num_actor_updates per collected step
            num_critic_updates = getattr(variant, 'num_critic_updates', 1)
            num_actor_updates = getattr(variant, 'num_actor_updates', 1)

            if len(online_replay_buffer) > variant.start_online_updates:
                # Evaluate the untrained residual before the first update.
                if not native_target and i == demo_bc_steps:
                    print('Performing evaluation for initial checkpoint...')
                    if perform_control_evals:
                        eval_started = time.monotonic()
                        perform_control_eval_residual(agent, eval_env, i, variant, wandb_logger, agent_dp, agent_vlm=agent_vlm)
                        eval_seconds += time.monotonic() - eval_started

                if grouped_updates:
                    group_metrics = _grouped_rollout_metrics(
                        variant, agent, i, num_gradsteps, sample_mixed, sample_bc,
                        variant.eval_interval if perform_control_evals else None,
                    )

                for _ in tqdm(range(num_gradsteps), desc='gradsteps', leave=False):
                    # Determine if we're in BC warmup phase
                    in_bc_warmup = (bc_warmup_steps > 0 and i < bc_warmup_steps)

                    # Select update ratios based on phase
                    if in_bc_warmup:
                        curr_num_critic_updates = bc_warmup_num_critic_updates
                        curr_num_actor_updates = bc_warmup_num_actor_updates
                    else:
                        curr_num_critic_updates = num_critic_updates
                        curr_num_actor_updates = num_actor_updates

                    if grouped_updates:
                        critic_info, actor_info = next(group_metrics)
                    else:
                        current_ratio = success_buffer_ratio

                        # Critic updates: always TD learning (aggressive during warmup)
                        critic_info = {}
                        for _ in range(curr_num_critic_updates):
                            critic_batch = _sample_actor_batch(
                                    replay_buffer, success_replay_buffer,
                                    variant.batch_size, current_ratio,
                                    success_buffer_min_size, use_success_buffer,
                                    shard_fn,
                                )
                            critic_info = agent.update_critic(critic_batch)

                        # Actor updates: BC during warmup, RL after
                        actor_info = {}
                        if in_bc_warmup:
                            # BC warmup: distill base policy actions via MSE
                            for _ in range(curr_num_actor_updates):
                                # Sample synchronously so the replay RNG state in a
                                # checkpoint identifies the exact next batch. The
                                # old prefetch iterator kept two already-sampled
                                # batches in an uncheckpointed host queue.
                                actor_batch = replay_buffer.sample(variant.batch_size)
                                if shard_fn is not None:
                                    actor_batch = shard_fn(actor_batch)
                                actor_info = agent.update_actor_bc(actor_batch)
                        else:
                            # MIDAS is trained off-policy from the replay buffers.
                            for _ in range(curr_num_actor_updates):
                                actor_batch = _sample_actor_batch(
                                    replay_buffer, success_replay_buffer,
                                    variant.batch_size, current_ratio,
                                    success_buffer_min_size, use_success_buffer,
                                    shard_fn,
                                )
                                actor_info = agent.update_actor(actor_batch)

                    # Combine info for logging
                    update_info = {**critic_info, **actor_info}
                    update_info['residual/alpha'] = float(agent._residual_alpha)
                    update_info['algo'] = agent.algo
                    update_info['bc_warmup/is_warmup'] = 1.0 if in_bc_warmup else 0.0
                    
                    # Log phase transition
                    if bc_warmup_steps > 0 and i == bc_warmup_steps:
                        print(f'\n{"="*60}')
                        print(f'[BC Warmup -> RL] Transitioning at step {i}')
                        print(f'{"="*60}\n')

                    critic_updates += curr_num_critic_updates
                    actor_updates += curr_num_actor_updates
                    if online_chunk_limit is None:
                        pbar.update()
                    i += 1

                    if i % variant.log_interval == 0:
                        # Only the keys actually consumed by the wandb logging
                        # branches below are worth pulling off device. Anything
                        # with ndim > 2 would be device_get'd and then silently
                        # dropped, which is wasted host sync inside the gradient
                        # loop.
                        def _is_logged(v):
                            if not hasattr(v, 'ndim'):
                                return True
                            return v.ndim <= 2
                        update_info = {
                            k: jax.device_get(v)
                            for k, v in update_info.items() if _is_logged(v)
                        }
                        for k, v in update_info.items():
                            if hasattr(v, 'ndim'):
                                if v.ndim == 0:
                                    wandb_logger.log({f'training/{k}': v}, step=i)
                                elif v.ndim <= 2:
                                    wandb_logger.log_histogram(f'training/{k}', v, i)
                            else:
                                # Scalar value (e.g., residual_alpha)
                                wandb_logger.log({f'training/{k}': v}, step=i)
                        
                        replay_metrics = {
                            'replay_buffer_size': len(online_replay_buffer),
                            'success_buffer_size': len(success_replay_buffer) if success_replay_buffer is not None else 0,
                            'success_buffer_active': float(
                                use_success_buffer 
                                and success_replay_buffer is not None 
                                and len(success_replay_buffer) >= success_buffer_min_size
                            ),
                        }
                        if collecting:
                            replay_metrics.update({
                                'episode_return (exploration)': np.mean([traj['episode_return'] for traj in trajectories]),
                                'is_success (exploration)': np.mean([
                                    traj.get('ever_success', traj['is_success']) for traj in trajectories
                                ]),
                            })
                        wandb_logger.log(replay_metrics, i)

                    if i % variant.eval_interval == 0:
                        wandb_logger.log({'num_online_samples': len(online_replay_buffer)}, step=i)
                        wandb_logger.log({'num_online_trajs': total_trajectories}, step=i)
                        wandb_logger.log({'env_steps': total_env_steps}, step=i)
                        if perform_control_evals:
                            eval_started = time.monotonic()
                            perform_control_eval_residual(agent, eval_env, i, variant, wandb_logger, agent_dp, agent_vlm=agent_vlm)
                            eval_seconds += time.monotonic() - eval_started
                            last_eval_step = i

                    if collect_batch is None and variant.checkpoint_interval != -1 and i % variant.checkpoint_interval == 0:
                        _save_resume_snapshot(
                            variant, agent, online_replay_buffer, success_replay_buffer,
                            wandb_logger, step=i, total_env_steps=total_env_steps,
                            snapshot_state=snapshot_state,
                            env=env, agent_dp=agent_dp,
                        )

            if collect_batch is not None:
                if i > before_updates:
                    jax.block_until_ready((critic_info, actor_info))
                if online_chunk_limit is not None:
                    pbar.update(batch_transitions)
                update_seconds = time.monotonic() - updates_started - eval_seconds
                snapshot_seconds = 0.0
                checkpoint_index = i // checkpoint_interval if checkpoint_interval > 0 else 0
                final_checkpoint = training_finished()
                if checkpoint_index > last_checkpoint_index or final_checkpoint:
                    # A completed batch can cover several thresholds with one durable snapshot.
                    milestone_index = None
                    if milestone_spacing is not None:
                        reached_milestone = checkpoint_index // milestone_spacing * milestone_spacing
                        if reached_milestone > last_checkpoint_index:
                            milestone_index = reached_milestone
                    snapshot_started = time.monotonic()
                    _save_resume_snapshot(
                        variant, agent, online_replay_buffer, success_replay_buffer,
                        wandb_logger, step=i, total_env_steps=total_env_steps,
                        snapshot_state=snapshot_state, env=env, agent_dp=agent_dp,
                        checkpoint_index=checkpoint_index or None,
                        milestone_index=milestone_index, final_checkpoint=final_checkpoint,
                        total_online_chunks=total_online_chunks,
                    )
                    last_checkpoint_index = checkpoint_index
                    snapshot_seconds = time.monotonic() - snapshot_started
                cycle_finished = time.monotonic()
                record = {
                    "batch": vector_batches,
                    "cycle_started_at": cycle_started,
                    "collection_finished_at": collection_finished,
                    "replay_inserted_at": replay_inserted,
                    "cycle_finished_at": cycle_finished,
                    "first_collection": collecting and vector_batches == 0,
                    "first_update": i > before_updates and not vector_update_seen,
                    "trajectories": len(trajectories),
                    "env_steps": batch_env_steps,
                    "transitions": batch_transitions,
                    "total_online_chunks": total_online_chunks,
                    "update_start": before_updates,
                    "update_end": i,
                    "critic_updates": critic_updates,
                    "actor_updates": actor_updates,
                    "rollout_seconds": rollout_seconds,
                    "insertion_seconds": insertion_seconds,
                    "update_seconds": update_seconds,
                    "evaluation_seconds": eval_seconds,
                    "snapshot_seconds": snapshot_seconds,
                    "cycle_seconds": cycle_finished - cycle_started,
                }
                if use_http_reward and collecting:
                    scores = [score for trajectory in scored_trajectories for score in trajectory]
                    progress = [score["progress"] for score in scores]
                    latency = [score["http_seconds"] for score in scores]
                    score_stages = (
                        ("png", "encode_started_at", "png_finished_at"),
                        ("base64", "png_finished_at", "base64_finished_at"),
                        ("queue", "submitted_at", "worker_started_at"),
                        ("serialize", "worker_started_at", "serialized_at"),
                        ("result", "submitted_at", "score_ready_at"),
                    )
                    for stage, start_field, end_field in score_stages:
                        samples = [score[end_field] - score[start_field] for score in scores]
                        for percentile, duration in zip((50, 95, 99), np.percentile(samples, [50, 95, 99])):
                            record[f"reward_{stage}_p{percentile}_seconds"] = float(duration)
                    record.update({
                        "reward_requests": len(scores),
                        "reward_valid_responses": len(scores),
                        "reward_failed_responses": 0,
                        "reward_request_bytes": sum(score["request_bytes"] for score in scores),
                        "reward_http_p50_seconds": float(np.percentile(latency, 50)),
                        "reward_http_p95_seconds": float(np.percentile(latency, 95)),
                        "reward_http_p99_seconds": float(np.percentile(latency, 99)),
                        "reward_wait_seconds": wait_seconds,
                        "reward_finished_at": reward_finished,
                        "reward_pending_at_collection_end": pending_at_collection_end,
                        "reward_progress_mean": float(np.mean(progress)),
                        "reward_shaping_mean": float(np.mean([score["shaping_reward"] for score in scores])),
                        "reward_progress_min": min(progress),
                        "reward_progress_max": max(progress),
                        "reward_base_mean": float(np.mean([score["base_reward"] for score in scores])),
                        "reward_combined_mean": float(np.mean([score["reward"] for score in scores])),
                        "reward_training_return_mean": float(np.mean([traj["rewards"].sum() for traj in trajectories])),
                        "reward_env_return_mean": float(np.mean([traj["episode_return"] for traj in trajectories])),
                        "block_throughput": batch_transitions / record["cycle_seconds"],
                        "reward_request_throughput": len(scores) / record["cycle_seconds"],
                    })
                    wandb_logger.log({
                        f"{reward_type}/{key.removeprefix('reward_')}": value
                        for key, value in record.items()
                        if key.startswith("reward_") or key == "block_throughput"
                    }, step=i)
                print("[MIDAS vector cycle] " + json.dumps(record), flush=True)
                vector_batches += 1
                vector_update_seen |= i > before_updates

    # Save the final vector snapshot before evaluating so an interrupted evaluation can resume.
    if native_target and perform_control_evals:
        perform_control_eval_residual(
            agent, eval_env, i, variant, wandb_logger, agent_dp, final_checkpoint=True,
            reuse_completed=i == last_eval_step or (is_resumed and i == start_step),
        )


def add_online_data_to_buffer_residual(variant, traj, online_replay_buffer, success_replay_buffer=None):
    """Add collected trajectory to replay buffer for MIDAS.
    
    Stores:
        - observations with 'base_action' (chunk from frozen policy)
        - actions = delta_actions (residual) or a_exec (if predict_a_exec=True)
        - rewards, masks, discount
        - success_flag: 1.0 if this episode was successful, 0.0 otherwise
        - old_log_probs: log probability of the action under the behavior policy
    
    If success_replay_buffer is provided and the trajectory was successful,
    transitions are also added to the success buffer.
    """
    discount_horizon = variant.query_freq
    actions = np.array(traj['actions'])  # (B, query_freq, action_dim) - delta or a_exec depending on predict_a_exec
    base_actions = np.array(traj['base_actions'])  # (B, chunk_len, action_dim)
    episode_len = len(actions)
    rewards = np.array(traj['rewards'])
    masks = np.array(traj['masks'])
    is_success = float(traj['is_success'])
    old_log_probs = np.array(traj.get('old_log_probs', np.zeros(episode_len)))

    # Preserve return-to-go in the common replay schema for checkpoint parity.
    gamma_q = variant.discount ** discount_horizon
    mc_returns = _compute_mc_returns(rewards, gamma_q)

    for t in range(episode_len):
        obs = traj['observations'][t]
        next_obs = traj['observations'][t + 1]
        
        # Remove batch dimension
        obs = {k: v[0] for k, v in obs.items()}
        next_obs = {k: v[0] for k, v in next_obs.items()}
        
        # Add base_action to observations (with trailing dimension)
        obs['base_action'] = base_actions[t][..., np.newaxis]  # (chunk_len, action_dim, 1)
        if t < episode_len - 1:
            next_obs['base_action'] = base_actions[t + 1][..., np.newaxis]
        # The terminal observation already contains its own policy context.
        
        if not variant.add_states:
            obs.pop('state', None)
            next_obs.pop('state', None)
        
        insert_dict = dict(
            observations=obs,
            next_observations=next_obs,
            actions=actions[t],  # delta_action or a_exec (depending on predict_a_exec)
            next_actions=actions[t + 1] if t < episode_len - 1 else actions[t],
            rewards=rewards[t],
            masks=masks[t],
            discount=variant.discount ** discount_horizon,
            success_flag=is_success,
            old_log_probs=old_log_probs[t],
            mc_returns=mc_returns[t],
        )
        online_replay_buffer.insert(insert_dict)

        if success_replay_buffer is not None and is_success > 0.5:
            success_replay_buffer.insert(insert_dict)

    online_replay_buffer.increment_traj_counter()
    if success_replay_buffer is not None and is_success > 0.5:
        success_replay_buffer.increment_traj_counter()


def _sparse_chunk_rewards(query_steps, is_success):
    """Preserve MiDAS rewards and bootstrap masks at query boundaries."""
    rewards = -np.ones(query_steps)
    masks = np.ones(query_steps)
    if is_success:
        rewards[-1] = 0
        masks[-1] = 0
    return rewards, masks


def collect_robocasa_vector_batch(
    variant, agent, env, i, agent_dp, convert_action, reward_client=None,
):
    """Collect one episode per worker with an optional raw-score handle per trajectory."""
    count = len(env)
    active = list(range(count))
    reset_started = time.monotonic()
    observations, reset_info = env.reset()
    reset_seconds = time.monotonic() - reset_started
    reward_batch = next(reward_client.batches) if reward_client is not None else None
    print(f"[Vector RoboCasa] initial episodes={[info.get('episode_id') for info in reset_info]} "
          f"reset_seconds={reset_seconds:.6f}")
    terminate_on_success = uses_simulator_termination(
        variant.get("reward_synthesis", REWARD_SYNTHESIS_ADDITIVE)
    )
    trajectories = [
        dict(
            observations=[], actions=[], base_actions=[], episode_return=0.0, env_steps=0,
            is_success=False, ever_success=False,
        )
        for _ in range(count)
    ]
    query_freq = variant.query_freq
    preserve_base_tail = (
        variant.get("robocasa_native_target", False) and variant.action_dim < variant.env_action_dim
    )
    use_action_expert_embedding = variant.get("vlm_embedding_dim", 2048) == 1024
    force_zero = (i == 0 and variant.use_zero_residual_initially) or i < variant.bc_warmup_steps
    predict_a_exec = variant.predict_a_exec
    residual_alpha = 0.0 if predict_a_exec else float(agent._residual_alpha)
    policy_seconds = 0.0
    started = time.monotonic()

    for step in range(variant.max_timesteps):
        if step % query_freq == 0:
            # Keep a static policy batch to avoid recompiling as workers finish.
            # Completed slots supply their final observation and are never stepped again.
            policy_input = [obs_to_pi_zero_input(obs, variant) for obs in observations]
            if step == 0 and reward_client is not None:
                # Start one scoring history per worker from the same reset observation and task.
                for j in active:
                    trajectories[j]["reward_scores"] = reward_client.open_trajectory(
                        reward_batch, j, policy_input[j]["prompt"], observations[j],
                    )
            if use_action_expert_embedding:
                query_started = time.monotonic()
                policy_output = agent_dp.infer_batch(
                    policy_input, return_action_expert_embedding=True,
                    action_expert_horizon=query_freq,
                )
                policy_seconds += time.monotonic() - query_started
                embeddings = policy_output["action_expert_embedding"]  # [worker, width]
            else:
                policy_output = agent_dp.infer_batch(policy_input, return_vlm_embedding=True)
                embeddings = policy_output["vlm_embedding"].mean(axis=1)  # [worker, width]
            # Keep the full policy chunk [worker, step, env action dim] for execution.
            policy_chunks = policy_output["actions"][:, :query_freq, :variant.env_action_dim]
            base_chunks = policy_chunks[..., :variant.action_dim]
            actor_obs = [
                _robocasa_chunk_observation(variant, observations[j], base_chunks[j], embeddings[j])
                for j in range(count)
            ]
            # Keep replay in the actor's output space [worker, step, learned action dim].
            if force_zero:
                actor_chunks = base_chunks if predict_a_exec else np.zeros_like(base_chunks)
            else:
                actor_chunks = agent.eval_actions(concat_recursive(actor_obs))
                actor_chunks = actor_chunks.reshape(count, query_freq, variant.action_dim)
                actor_chunks = np.nan_to_num(actor_chunks, nan=0.0, posinf=0.0, neginf=0.0)
            if predict_a_exec:
                action_chunks = np.clip(actor_chunks, -1.0, 1.0)
                replay_chunks = action_chunks
            else:
                replay_chunks = actor_chunks
                action_chunks = np.clip(base_chunks + residual_alpha * replay_chunks, -1.0, 1.0)

            # Compose the full environment action from the same policy query.
            if preserve_base_tail:
                base_tail = np.clip(policy_chunks[..., variant.action_dim:], -1.0, 1.0)
                env_action_chunks = np.concatenate((action_chunks, base_tail), axis=-1)
            else:
                env_action_chunks = _zero_pad_actions(action_chunks, variant.env_action_dim)
            for j in active:
                traj = trajectories[j]
                traj["observations"].append(actor_obs[j])
                traj["actions"].append(replay_chunks[j])
                traj["base_actions"].append(base_chunks[j])

        # Tianshou does not auto-reset. Store each terminal observation before dropping its ID.
        actions = [convert_action(env_action_chunks[j, step % query_freq]) for j in active]
        chunk_end = (step + 1) % query_freq == 0 or step + 1 == variant.max_timesteps
        next_obs, rewards, terminated, truncated, infos = env.step(
            actions,
            id=active,
            render_cameras=chunk_end,
        )
        frame_received = time.monotonic() if reward_client is not None else None
        remaining = []
        for j, observation, reward, term, trunc, info in zip(
            active, next_obs, rewards, terminated, truncated, infos, strict=True
        ):
            if info["env_id"] != j:
                raise RuntimeError(f"RoboCasa step returned slot {info['env_id']} for worker {j}")
            traj = trajectories[j]
            observations[j] = observation
            traj["episode_return"] += float(reward)
            traj["env_steps"] += 1
            # Keep observed success separate from the training label and stopping rule.
            step_success = bool(info.get("success", False))
            traj["ever_success"] = traj["ever_success"] or step_success
            if terminate_on_success:
                traj["is_success"] = step_success
                finished = term or trunc or step_success
            else:
                finished = term or trunc
            if not finished:
                remaining.append(j)
            if reward_client is None or not (chunk_end or finished):
                continue
            final = finished or step + 1 == variant.max_timesteps
            history = traj["reward_scores"]
            termination = None
            if final and reward_client.record_dir is not None:
                if traj["is_success"]:
                    termination = "success"
                elif term:
                    termination = "terminated"
                elif trunc:
                    termination = "truncated"
                else:
                    termination = "horizon"
            history.record(
                observation, traj["env_steps"], final=final,
                frame_received=frame_received, termination=termination,
            )
        active = remaining
        if not active:
            break

    # Query each terminal frame for its matching action chunk and embedding.
    final_inputs = [obs_to_pi_zero_input(obs, variant) for obs in observations]
    if use_action_expert_embedding:
        terminal_started = time.monotonic()
        final_output = agent_dp.infer_batch(
            final_inputs, return_action_expert_embedding=True, action_expert_horizon=query_freq
        )
        final_embeddings = final_output["action_expert_embedding"]
        print(f"[RoboCasa action expert] embedding_dim={final_embeddings.shape[1]} "
              f"policy_queries={step // query_freq + 1} policy_seconds={policy_seconds:.3f} "
              f"terminal_policy_seconds={time.monotonic() - terminal_started:.3f}")
    else:
        final_output = agent_dp.infer_batch(final_inputs, return_vlm_embedding=True)
        final_embeddings = final_output["vlm_embedding"].mean(axis=1)
    final_base_chunks = final_output["actions"][:, :query_freq, :variant.action_dim]
    for j, traj in enumerate(trajectories):
        traj["observations"].append(_robocasa_chunk_observation(
            variant, observations[j], final_base_chunks[j], final_embeddings[j]
        ))
        if terminate_on_success:
            traj["rewards"], traj["masks"] = _sparse_chunk_rewards(len(traj["actions"]), traj["is_success"])
        else:
            # Keep [block] rewards neutral until scoring and bootstrap every real next observation.
            query_steps = len(traj["actions"])
            traj["rewards"] = np.zeros(query_steps, dtype=np.float64)
            traj["masks"] = np.ones(query_steps, dtype=np.float64)
    steps = sum(traj["env_steps"] for traj in trajectories)
    chunks = sum(len(traj["rewards"]) for traj in trajectories)
    print(f"[Vector RoboCasa] trajectories={count} env_steps={steps} chunks={chunks} "
          f"sample_seconds={time.monotonic() - started:.3f}")
    camera_metrics = env.camera_metrics()
    if camera_metrics is not None:
        print("[MIDAS camera metrics] " + json.dumps(camera_metrics), flush=True)
    return trajectories


def _robocasa_chunk_observation(variant, observation, base_chunk, embedding):
    # Replay uses the same feature field for prefix and action expert embeddings [1, width, 1].
    result = {
        "pixels": obs_to_img(observation, variant)[np.newaxis, ..., np.newaxis],
        "vlm_embedding": embedding[np.newaxis, ..., np.newaxis],
        "base_action": base_chunk[np.newaxis, ..., np.newaxis],
    }
    if variant.add_states:
        result["state"] = obs_to_qpos(observation, variant)[np.newaxis, ..., np.newaxis]
    return result


def collect_traj_residual(variant, agent, env, i, agent_dp=None, agent_vlm=None):
    """Collect a trajectory using MIDAS.
    
    At each query step:
    1. Query frozen Pi-0.5 (with internal random noise) -> base_actions
    2. Build MIDAS observation with base_action
    3. SAC samples delta_actions (residual)
    4. Execute: a_exec = clip(base_actions + alpha * delta_actions, -1, 1)
    
    When requery_base_policy=False, the base policy is queried only every
    chunk_len steps.  The resulting chunk is cached, and the residual policy
    is invoked every query_freq steps on the appropriate slice of the cached
    chunk (chunk_len must be divisible by query_freq).
    
    Args:
        variant: Training configuration (must have residual_alpha).
        agent: MIDAS agent.
        env: Environment.
        i: Current training step (for exploration strategy).
        agent_dp: Frozen base policy (Pi-0.5).
        
    Returns:
        Trajectory dict with observations, base_actions, actions (delta), rewards, etc.
    """
    query_frequency = variant.query_freq
    env_action_dim = variant.get('env_action_dim', variant.action_dim)
    max_timesteps = variant.max_timesteps
    env_max_reward = variant.env_max_reward
    residual_alpha =  float(agent._residual_alpha)
    chunk_len = variant.chunk_len  # e.g., 10 for Pi-0.5
    predict_a_exec = variant.get('predict_a_exec', False)
    use_vlm_embedding = variant.get('use_vlm_embedding', False)
    use_action_expert_embedding = (
        variant.env == 'robocasa' and use_vlm_embedding and variant.get('vlm_embedding_dim', 2048) == 1024
    )
    # VLM mode and cached-feature mode are mutually exclusive in encode():
    # PixelMultiplexer prioritizes vlm_embedding and silently ignores
    # pixel_features. Suppress the cache compute under VLM mode so we don't
    # burn an extra encoder forward per rollout step for output that's
    # never read.
    cache_pixel_features = (
        variant.get('freeze_vision_encoder', False) and not use_vlm_embedding
    )
    is_mip_actor = variant.get('actor_arch', 'tanh_gaussian') == 'mip'
    requery_base_policy = variant.get('requery_base_policy', True)
    if use_action_expert_embedding and not requery_base_policy and query_frequency != chunk_len:
        raise ValueError('Action expert features require fresh Pi-0.5 actions at each decision')
    actor_pop_base_actions = variant.get('actor_pop_base_actions', False)
    critic_pop_base_actions = variant.get('critic_pop_base_actions', True)
    skip_infer = actor_pop_base_actions and critic_pop_base_actions

    # Flag to control initial exploration behavior
    use_zero_residual_initially = variant.get('use_zero_residual_initially', True)
    
    # BC warmup: force zero residual for ALL trajectories during warmup
    bc_warmup_steps = variant.get('bc_warmup_steps', 0)
    in_bc_warmup = (bc_warmup_steps > 0 and i < bc_warmup_steps)
    force_zero_residual = (i == 0 and use_zero_residual_initially) or in_bc_warmup

    if 'libero' in variant.env:
        obs = env.reset()
    elif variant.env == 'robocasa':
        obs, _ = env.reset()
    elif variant.env == 'cartpole':
        obs = env.reset()

    image_list = []  # for visualization
    rewards = []
    action_list = []  # delta actions
    base_action_list = []  # base actions from Pi-0.5
    obs_list = []
    old_log_probs_list = []  # retained as zeros for checkpoint schema compatibility
    
    # Cached base actions for requery_base_policy=False mode.
    # When requery_base_policy=True this is refreshed every query_freq (== every residual query).
    cached_base_actions = None  # (chunk_len, action_dim)
    vlm_hidden_state = None  # (W,) — populated per-step when use_vlm_embedding=True

    for t in tqdm(range(max_timesteps)):
        curr_image = obs_to_img(obs, variant)
        qpos = obs_to_qpos(obs, variant)

        # -----------------------------------------------------------------
        # Step A: Decide whether to (re-)query the base policy this timestep
        # -----------------------------------------------------------------
        need_base_query = False
        if requery_base_policy:
            # Original behaviour: query base policy at every residual query step
            need_base_query = (t % query_frequency == 0)
        else:
            # Cached mode: query base policy only every chunk_len steps
            need_base_query = (t % chunk_len == 0)

        if need_base_query:
            assert agent_dp is not None, "Frozen base policy (agent_dp) is required for MIDAS"
            obs_pi_zero = obs_to_pi_zero_input(obs, variant)
            vlm_source = agent_vlm or agent_dp
            if use_action_expert_embedding:
                infer_result = agent_dp.infer(
                    obs_pi_zero, return_action_expert_embedding=True,
                    action_expert_horizon=query_frequency,
                )
                cached_base_actions = infer_result["actions"][:chunk_len, :variant.action_dim]
                vlm_hidden_state = infer_result["action_expert_embedding"]
            elif skip_infer and not force_zero_residual:
                # After BC warmup: both actor and critic pop base actions, so only
                # need VLM embedding (no base action generation via infer()).
                cached_base_actions = np.zeros((chunk_len, variant.action_dim))
                if use_vlm_embedding:
                    vlm_hs = vlm_source.get_prefix_rep(obs_pi_zero)
                    vlm_hs = vlm_hs[0]  # hidden_state; kv_cache not used
                    if vlm_hs.ndim == 3 and vlm_hs.shape[0] == 1:
                        vlm_hs = vlm_hs[0]  # (S, W)
                    vlm_hidden_state = np.mean(vlm_hs, axis=0)  # Mean-pool → (W,)
            else:
                # When agent_vlm is set, get VLM embeddings from it separately
                return_vlm = use_vlm_embedding and agent_vlm is None
                infer_result = agent_dp.infer(obs_pi_zero, return_vlm_embedding=return_vlm)
                cached_base_actions = infer_result["actions"][
                    :chunk_len, :variant.action_dim
                ]  # (chunk_len, residual_action_dim)
                if use_vlm_embedding:
                    if agent_vlm is not None:
                        vlm_hs = vlm_source.get_prefix_rep(obs_pi_zero)
                        vlm_hs = vlm_hs[0]
                    else:
                        vlm_hs = infer_result["vlm_embedding"][0]  # hidden_state from (hidden_state, kv_cache)
                    if vlm_hs.ndim == 3 and vlm_hs.shape[0] == 1:
                        vlm_hs = vlm_hs[0]  # (S, W)
                    vlm_hidden_state = np.mean(vlm_hs, axis=0)  # Mean-pool → (W,)

        # -----------------------------------------------------------------
        # Step B: At every query_freq boundary, invoke the residual policy
        # -----------------------------------------------------------------
        if t % query_frequency == 0:
            assert cached_base_actions is not None, (
                "Base policy must be queried before the residual can act"
            )
            
            # Determine which slice of the cached chunk to use for composition.
            # When requery_base_policy=True  → always slice [0 : query_freq] (fresh chunk each time)
            # When requery_base_policy=False → slice depends on position within the cached chunk
            if requery_base_policy:
                slice_start = 0
            else:
                slice_start = (t % chunk_len)  # e.g., 0, query_freq, 2*query_freq, ...
            slice_end = slice_start + query_frequency
            base_actions_slice = cached_base_actions[slice_start:slice_end]  # (query_freq, action_dim)
            
            # Build MIDAS observation — always uses the full cached chunk as context
            base_actions = cached_base_actions  # alias for readability
            
            # VLM embedding: reuse from infer() if base was queried this step,
            # otherwise get a fresh one via get_prefix_rep() (cheap, no action generation)
            if use_vlm_embedding:
                if not need_base_query:
                    # Intermediate query_freq boundary (requery_base_policy=False):
                    # infer() was not called, so get fresh VLM for current obs
                    obs_pi_zero_vlm = obs_to_pi_zero_input(obs, variant)
                    vlm_hs = vlm_source.get_prefix_rep(obs_pi_zero_vlm)  # (hidden_state, kv_cache)
                    vlm_hs = vlm_hs[0]  # hidden_state; kv_cache not used for SAC input
                    if vlm_hs.ndim == 3 and vlm_hs.shape[0] == 1:
                        vlm_hs = vlm_hs[0]  # (S, W)
                    vlm_hidden_state = np.mean(vlm_hs, axis=0)  # Mean-pool → (W,)
                # else: vlm_hidden_state was already set in Step A from infer()
                obs_dict = {
                    'pixels': curr_image[np.newaxis, ..., np.newaxis],
                    'vlm_embedding': vlm_hidden_state[np.newaxis, ..., np.newaxis],  # (1, W, 1)
                    'base_action': base_actions[np.newaxis, ..., np.newaxis],
                }
                if variant.add_states:
                    obs_dict['state'] = qpos[np.newaxis, ..., np.newaxis]
            elif variant.add_states:
                obs_dict = {
                    'pixels': curr_image[np.newaxis, ..., np.newaxis],
                    'state': qpos[np.newaxis, ..., np.newaxis],
                    'base_action': base_actions[np.newaxis, ..., np.newaxis],  # (1, chunk_len, action_dim, 1)
                }
            else:
                obs_dict = {
                    'pixels': curr_image[np.newaxis, ..., np.newaxis],
                    'base_action': base_actions[np.newaxis, ..., np.newaxis],
                }

            if cache_pixel_features:
                # Cache the frozen encoder's output once per residual query so
                # the train graph can read pre-computed features and skip the
                # full encoder forward. Stored shape mirrors the VLM-embedding
                # convention: (1, D, 1) at rollout time → squeezed to (B, D)
                # inside ``PixelMultiplexer.encode``.
                feat = agent.compute_pixel_features(obs_dict['pixels'])
                obs_dict['pixel_features'] = np.asarray(feat)[..., np.newaxis]

            # Sample actions from SAC
            if force_zero_residual:
                # Zero residual: evaluate base policy (used for first traj or BC warmup)
                delta_actions = np.zeros((query_frequency, variant.action_dim))
                
                if in_bc_warmup:
                    log_prob = 0.0
                    if t == 0:
                        print(f"[BC warmup] Forcing zero residual (log_prob={log_prob:.4f})")
                else:
                    log_prob = 0.0
                    if t == 0:
                        print(f"[t={t}] Using zero residual (initial eval) (log_prob={log_prob:.4f})")
                
                # Compose executed action (base only)
                actions = np.clip(base_actions_slice, -1.0, 1.0)
            else:
                # Use deterministic (mode) actions for rollouts.
                # Exploration comes from the stochastic base policy, not from
                # sampling noise in the residual — sampling adds jitter.
                actions_flat = agent.eval_actions(obs_dict)
                log_prob = 0.0
                raw_actions = np.reshape(actions_flat, (query_frequency, variant.action_dim))
                
                # NaN guard: if action contains NaN/Inf, replace with zeros
                if not np.all(np.isfinite(raw_actions)):
                    print(f"[WARNING] NaN/Inf detected in actions at t={t}, replacing with zeros")
                    raw_actions = np.nan_to_num(raw_actions, nan=0.0, posinf=0.0, neginf=0.0)
                    log_prob = 0.0  # invalidated by NaN replacement
                
                if predict_a_exec:
                    # Actor predicts a_exec directly
                    actions = np.clip(raw_actions, -1.0, 1.0)
                    delta_actions = raw_actions  # store raw actor output (which IS a_exec)
                else:
                    # Original: actor predicts delta, compose a_exec
                    delta_actions = raw_actions
                    actions = np.clip(base_actions_slice + residual_alpha * delta_actions, -1.0, 1.0)
            
            # Store for replay buffer
            if predict_a_exec:
                action_list.append(actions)  # Store a_exec
            else:
                action_list.append(delta_actions)  # Store residual
            base_action_list.append(base_actions)  # Store full cached chunk for replay
            obs_list.append(obs_dict)
            old_log_probs_list.append(log_prob)  # Store log_prob from behavior policy
            
            # Log residual stats occasionally
            if t == 0:
                if predict_a_exec:
                    delta_from_base = actions - base_actions_slice
                    delta_norm = np.linalg.norm(delta_from_base)
                else:
                    delta_norm = np.linalg.norm(delta_actions)
                base_norm = np.linalg.norm(base_actions)
                print(f"[t={t}] base_norm={base_norm:.4f}, delta_norm={delta_norm:.4f}, alpha={residual_alpha}, predict_a_exec={predict_a_exec}, requery_base_policy={requery_base_policy}")
     
        action_t = actions[t % query_frequency]
        action_t_env = _zero_pad_actions(action_t, env_action_dim)

        if 'libero' in variant.env:
            obs, reward, done, _ = env.step(action_t_env)
        elif variant.env == 'robocasa':
            from robocasa.utils.env_utils import convert_action
            env_action = convert_action(action_t_env)
            obs, reward, terminated, truncated, info = env.step(env_action)
            done = terminated or truncated or bool(info.get("success", False))
        elif variant.env == 'cartpole':
            obs, reward, done, info = env.step(action_t_env)

        rewards.append(reward)
        image_list.append(curr_image)
        if done:
            break

    # Add last observation
    curr_image = obs_to_img(obs, variant)
    qpos = obs_to_qpos(obs, variant)
    
    # Keep the RoboCasa terminal action context aligned with its observation.
    if variant.env == 'robocasa':
        obs_pi_zero = obs_to_pi_zero_input(obs, variant)
        final_output = agent_dp.infer(
            obs_pi_zero,
            return_vlm_embedding=use_vlm_embedding and agent_vlm is None and not use_action_expert_embedding,
            return_action_expert_embedding=use_action_expert_embedding,
            action_expert_horizon=query_frequency,
        )
        last_base_action = final_output["actions"][:chunk_len, :variant.action_dim]
    else:
        last_base_action = base_action_list[-1]
    if use_vlm_embedding:
        if use_action_expert_embedding:
            vlm_hidden_state = final_output["action_expert_embedding"]
        else:
            if variant.env == 'robocasa' and agent_vlm is None:
                vlm_hidden_state, _ = final_output["vlm_embedding"]
            else:
                obs_pi_zero = obs_to_pi_zero_input(obs, variant)
                vlm_hidden_state, _ = (agent_vlm or agent_dp).get_prefix_rep(obs_pi_zero)
            if vlm_hidden_state.ndim == 3 and vlm_hidden_state.shape[0] == 1:
                vlm_hidden_state = vlm_hidden_state[0]
            vlm_hidden_state = np.mean(vlm_hidden_state, axis=0)  # [width]
        obs_dict = {
            'pixels': curr_image[np.newaxis, ..., np.newaxis],
            'vlm_embedding': vlm_hidden_state[np.newaxis, ..., np.newaxis],  # (1, W, 1)
            'base_action': last_base_action[np.newaxis, ..., np.newaxis],
        }
        if variant.add_states:
            obs_dict['state'] = qpos[np.newaxis, ..., np.newaxis]
    else:
        obs_dict = {
            'pixels': curr_image[np.newaxis, ..., np.newaxis],
            'state': qpos[np.newaxis, ..., np.newaxis],
            'base_action': last_base_action[np.newaxis, ..., np.newaxis],
        }
    if not variant.add_states:
        obs_dict.pop('state', None)
    if cache_pixel_features:
        feat = agent.compute_pixel_features(obs_dict['pixels'])
        obs_dict['pixel_features'] = np.asarray(feat)[..., np.newaxis]
    obs_list.append(obs_dict)
    image_list.append(curr_image)
    
    # Per episode stats
    rewards = np.array(rewards)
    episode_return = np.sum(rewards[rewards != None])
    if variant.env == 'cartpole':
        # CartPole: success if most recent info shows success (pole was upright)
        is_success = bool(info.get('success', 0))
    elif variant.env == 'robocasa':
        is_success = bool(info.get("success", False))
    else:
        is_success = (reward == env_max_reward)
    print(f'Rollout Done: {episode_return=}, Success: {is_success}')
    
    reward_type = variant.get('reward_type', 'sparse')
    query_steps = len(action_list)
    if reward_type == 'dense':
        # Keep raw environment rewards; set terminal mask on done
        rewards = np.array(rewards, dtype=np.float32)
        if is_success:
            masks = np.concatenate([np.ones(query_steps - 1), [0]])
        else:
            masks = np.ones(query_steps)
    else:
        rewards, masks = _sparse_chunk_rewards(query_steps, is_success)

    return {
        'observations': obs_list,
        'actions': action_list,  # delta actions (if predict_a_exec=False) or a_exec (if predict_a_exec=True)
        'base_actions': base_action_list,  # base actions from Pi-0.5
        'rewards': rewards,
        'masks': masks,
        'is_success': is_success,
        'episode_return': episode_return,
        'images': image_list,
        'env_steps': t + 1,
        'old_log_probs': old_log_probs_list,  # log probs from behavior policy
    }


def perform_control_eval_residual(
    agent, env, i, variant, wandb_logger, agent_dp=None, agent_vlm=None, **evaluation_options,
):
    """Run evaluation on an isolated, repeatable random stream.

    The frozen policy is intentionally shared with training because loading a
    second VLA model can exceed GPU memory. Its RNG and all process-global RNGs
    are restored afterward, so changing evaluation cadence cannot change later
    training samples or base actions.
    """

    process_state = capture_process_rng_state()
    policy_state = capture_component_rng_state(agent_dp)
    vlm_policy_state = (
        capture_component_rng_state(agent_vlm)
        if agent_vlm is not None and agent_vlm is not agent_dp
        else None
    )
    eval_seed = int(variant.seed) + EVAL_SEED_OFFSET
    try:
        seed_process(eval_seed)
        seed_environment(env, eval_seed)
        seed_component(agent_dp, eval_seed)
        if agent_vlm is not None and agent_vlm is not agent_dp:
            seed_component(agent_vlm, eval_seed + 2)
        return _perform_control_eval_residual(
            agent, env, i, variant, wandb_logger, agent_dp, agent_vlm, **evaluation_options,
        )
    finally:
        if agent_vlm is not None and agent_vlm is not agent_dp:
            restore_component_rng_state(agent_vlm, vlm_policy_state)
        restore_component_rng_state(agent_dp, policy_state)
        restore_process_rng_state(process_state)


def _perform_control_eval_residual(
    agent, env, i, variant, wandb_logger, agent_dp=None, agent_vlm=None,
    final_checkpoint=False, reuse_completed=False,
):
    """Evaluate MIDAS or, with eval_base_only, the frozen base policy alone.
    
    Uses the same logic as collect_traj_residual but without exploration noise.
    When requery_base_policy=False, the base policy is queried every chunk_len
    steps and the cached chunk is sliced for each query_freq window.
    """
    eval_base_only = variant.get('eval_base_only', False)
    query_frequency = variant.query_freq
    env_action_dim = variant.get('env_action_dim', variant.action_dim)
    preserve_base_tail = (
        variant.get("robocasa_native_target", False) and variant.action_dim < env_action_dim
    )
    print(f'[Eval] query frequency: {query_frequency}')
    max_timesteps = variant.max_timesteps
    env_max_reward = variant.env_max_reward
    residual_alpha = 0.0 if eval_base_only else float(agent._residual_alpha)
    chunk_len = variant.chunk_len
    predict_a_exec = variant.get('predict_a_exec', False)
    use_vlm_embedding = not eval_base_only and variant.get('use_vlm_embedding', False)
    use_action_expert_embedding = (
        variant.env == 'robocasa' and use_vlm_embedding and variant.get('vlm_embedding_dim', 2048) == 1024
    )
    cache_pixel_features = (
        not eval_base_only
        and variant.get('freeze_vision_encoder', False) and not use_vlm_embedding
    )
    requery_base_policy = variant.get('requery_base_policy', True)
    if use_action_expert_embedding and not requery_base_policy and query_frequency != chunk_len:
        raise ValueError('Action expert features require fresh Pi-0.5 actions at each decision')
    actor_pop_base_actions = variant.get('actor_pop_base_actions', False)
    critic_pop_base_actions = variant.get('critic_pop_base_actions', True)
    skip_infer = (
        not eval_base_only and not preserve_base_tail
        and actor_pop_base_actions and critic_pop_base_actions
    )

    native_training = variant.get("robocasa_native_target", False) and not variant.get("eval_only", False)
    if native_training:
        output_dir = Path(variant.outputdir) / "eval" / variant.robocasa_env_name_resolved / f"step_{i}"
    else:
        output_dir = Path(variant.output_dir).expanduser() if variant.get("output_dir") else None

    checkpoint = None
    if final_checkpoint:
        checkpoint = str(Path(variant.outputdir) / f"checkpoint{i}")
        summary = output_dir / "summary.json"
        if reuse_completed and summary.is_file() and (output_dir / "summary.csv").is_file():
            with summary.open(encoding="utf-8") as handle:
                completed = json.load(handle)
            if completed.get("learner_step") == i and completed["episodes"] == variant.eval_episodes:
                if completed.get("checkpoint") != checkpoint:
                    completed["checkpoint"] = checkpoint
                    write_json_manifest(completed, summary)
                print(f"[Eval] Final checkpoint at learner step {i} uses completed results in {output_dir}")
                return
        print(f"[Eval] Evaluating final checkpoint at learner step {i}")

    videos_dir = output_dir / 'videos' if output_dir is not None else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        if variant.get('save_eval_videos', True):
            videos_dir.mkdir(parents=True, exist_ok=True)

    init_state_rng = np.random.RandomState(variant.seed)
    perturb_rng = None
    perturb_objects = None
    if variant.env == 'libero' and variant.get('pos_perturb_radius', 0.0) > 0:
        from training.evaluation.position_perturbation import get_perturb_objects

        object_spec = variant.get('pos_perturb_objects', '')
        if not object_spec or object_spec == 'auto':
            perturb_objects = get_perturb_objects(variant.libero_task_name)
        else:
            perturb_objects = [name.strip() for name in object_spec.split(',') if name.strip()]
        if not perturb_objects:
            raise ValueError('--pos_perturb_objects did not contain any object names')
        perturb_rng = np.random.RandomState(variant.seed + 999)
        print(
            f"[Eval] position perturbation: radius={variant.pos_perturb_radius}m, "
            f"objects={perturb_objects}"
        )

    episode_returns = []
    highest_rewards = []
    success_rates = []
    episode_lens = []

    # Track residual statistics across evaluation
    all_delta_norms = []
    all_base_norms = []
    all_clipping_rates = []
    episode_rows = []

    # Track at most one video per eval: the first successful rollout, or the
    # last rollout if none succeed.
    first_success_video = None
    first_success_rollout_id = None
    last_video = None
    last_rollout_id = None

    for rollout_id in range(variant.eval_episodes):
        if 'libero' in variant.env:
            obs = env.reset()
            init_states = variant.get("eval_init_states", None)
            if init_states is not None:
                if variant.get('round_robin_init_states', True):
                    init_index = rollout_id % len(init_states)
                else:
                    init_index = init_state_rng.randint(len(init_states))
                init_state = init_states[init_index]
                obs = env.set_init_state(init_state)
            else:
                init_index = None
            if perturb_rng is not None:
                from training.evaluation.position_perturbation import perturb_object_positions

                obs = perturb_object_positions(
                    env,
                    object_names=perturb_objects,
                    radius=variant.pos_perturb_radius,
                    rng=perturb_rng,
                    settle_secs=variant.get('pos_perturb_settle_secs', 5.0),
                )
        elif variant.env == 'robocasa':
            obs, reset_info = env.reset()
            variant.task_description = obs['annotation.human.task_description']
            init_index = reset_info.get('episode_id')
        elif variant.env == 'cartpole':
            obs = env.reset()
            init_index = None

        image_list = []
        rewards = []
        rollout_delta_norms = []
        rollout_base_norms = []
        rollout_clipping_rates = []
        
        # Cached base actions for requery_base_policy=False mode
        cached_base_actions = None
        vlm_hidden_state = None
        
        for t in tqdm(range(max_timesteps)):
            curr_image = obs_to_img(obs, variant)

            # -----------------------------------------------------------
            # Step A: Decide whether to (re-)query the base policy
            # -----------------------------------------------------------
            need_base_query = False
            if requery_base_policy:
                need_base_query = (t % query_frequency == 0)
            else:
                need_base_query = (t % chunk_len == 0)

            if need_base_query:
                assert agent_dp is not None
                vlm_source = agent_vlm or agent_dp
                if not eval_base_only:
                    qpos = obs_to_qpos(obs, variant)
                obs_pi_zero = obs_to_pi_zero_input(obs, variant)
                if use_action_expert_embedding:
                    infer_result = agent_dp.infer(
                        obs_pi_zero, return_action_expert_embedding=True,
                        action_expert_horizon=query_frequency,
                    )
                    cached_base_actions = infer_result["actions"][:chunk_len, :variant.action_dim]
                    vlm_hidden_state = infer_result["action_expert_embedding"]
                elif skip_infer and i != 0:
                    # After initial eval: only need VLM embedding, no base actions
                    cached_base_actions = np.zeros((chunk_len, variant.action_dim))
                    if use_vlm_embedding:
                        vlm_hs = vlm_source.get_prefix_rep(obs_pi_zero)
                        vlm_hs = vlm_hs[0]
                        if vlm_hs.ndim == 3 and vlm_hs.shape[0] == 1:
                            vlm_hs = vlm_hs[0]
                        vlm_hidden_state = np.mean(vlm_hs, axis=0)
                else:
                    return_vlm = use_vlm_embedding and agent_vlm is None
                    infer_result = agent_dp.infer(obs_pi_zero, return_vlm_embedding=return_vlm)
                    cached_base_actions = infer_result["actions"][
                        :chunk_len, :variant.action_dim
                    ]
                    if eval_base_only:
                        expected_shape = (chunk_len, variant.action_dim)
                        if cached_base_actions.shape != expected_shape:
                            raise ValueError(
                                f"Base policy returned action chunk {cached_base_actions.shape}; "
                                f"expected at least {expected_shape}. Check --chunk_len and --action_dim."
                            )
                        if not np.all(np.isfinite(cached_base_actions)):
                            raise ValueError('Base policy returned NaN/Inf actions')
                    if use_vlm_embedding:
                        if agent_vlm is not None:
                            vlm_hs = vlm_source.get_prefix_rep(obs_pi_zero)
                            vlm_hs = vlm_hs[0]
                        else:
                            vlm_hs = infer_result["vlm_embedding"][0]
                        if vlm_hs.ndim == 3 and vlm_hs.shape[0] == 1:
                            vlm_hs = vlm_hs[0]
                        vlm_hidden_state = np.mean(vlm_hs, axis=0)

            # -----------------------------------------------------------
            # Step B: At every query_freq boundary, invoke residual policy
            # -----------------------------------------------------------
            if t % query_frequency == 0:
                assert cached_base_actions is not None
                # Need qpos for obs_dict even if base wasn't re-queried this step
                if not eval_base_only and not need_base_query:
                    qpos = obs_to_qpos(obs, variant)
                
                # Determine which slice of the cached chunk to use
                if requery_base_policy:
                    slice_start = 0
                else:
                    slice_start = (t % chunk_len)
                slice_end = slice_start + query_frequency
                base_actions_slice = cached_base_actions[slice_start:slice_end]
                
                base_actions = cached_base_actions  # alias for obs building
                
                # VLM embedding: reuse from infer() if base was queried this step,
                # otherwise get a fresh one via get_prefix_rep() (cheap, no action generation)
                if use_vlm_embedding:
                    if not need_base_query:
                        # Intermediate query_freq boundary (requery_base_policy=False):
                        # infer() was not called, so get fresh VLM for current obs
                        obs_pi_zero_vlm = obs_to_pi_zero_input(obs, variant)
                        vlm_hs = vlm_source.get_prefix_rep(obs_pi_zero_vlm)  # (hidden_state, kv_cache)
                        vlm_hs = vlm_hs[0]  # hidden_state; kv_cache not used for SAC input
                        if vlm_hs.ndim == 3 and vlm_hs.shape[0] == 1:
                            vlm_hs = vlm_hs[0]  # (S, W)
                        vlm_hidden_state = np.mean(vlm_hs, axis=0)  # Mean-pool → (W,)
                    # else: vlm_hidden_state was already set in Step A from infer()
                    obs_dict = {
                        'pixels': curr_image[np.newaxis, ..., np.newaxis],
                        'vlm_embedding': vlm_hidden_state[np.newaxis, ..., np.newaxis],  # (1, W, 1)
                        'base_action': base_actions[np.newaxis, ..., np.newaxis],
                    }
                    if variant.add_states:
                        obs_dict['state'] = qpos[np.newaxis, ..., np.newaxis]
                elif not eval_base_only and variant.add_states:
                    obs_dict = {
                        'pixels': curr_image[np.newaxis, ..., np.newaxis],
                        'state': qpos[np.newaxis, ..., np.newaxis],
                        'base_action': base_actions[np.newaxis, ..., np.newaxis],
                    }
                elif not eval_base_only:
                    obs_dict = {
                        'pixels': curr_image[np.newaxis, ..., np.newaxis],
                        'base_action': base_actions[np.newaxis, ..., np.newaxis],
                    }

                if cache_pixel_features:
                    # Same caching path as the training rollout — required so
                    # eval-time obs structure matches what the agent traced
                    # against during training (cached-feature branch).
                    feat = agent.compute_pixel_features(obs_dict['pixels'])
                    obs_dict['pixel_features'] = np.asarray(feat)[..., np.newaxis]

                if eval_base_only or i == 0:
                    # Base-only or initial evaluation executes the base chunk.
                    delta_actions = np.zeros((query_frequency, variant.action_dim))
                    actions = np.clip(base_actions_slice, -1.0, 1.0)
                else:
                    # SAC samples residual (deterministic: use mean)
                    actions_flat = agent.eval_actions(obs_dict)  # Use eval_actions for deterministic
                    raw_actions = np.reshape(actions_flat, (query_frequency, variant.action_dim))
                    
                    # NaN guard: if action contains NaN/Inf, replace with zeros
                    if not np.all(np.isfinite(raw_actions)):
                        print(f"[WARNING] NaN/Inf detected in eval actions at t={t}, replacing with zeros")
                        raw_actions = np.nan_to_num(raw_actions, nan=0.0, posinf=0.0, neginf=0.0)
                    
                    if predict_a_exec:
                        # Actor predicts a_exec directly
                        actions = np.clip(raw_actions, -1.0, 1.0)
                        delta_actions = actions - base_actions_slice
                    else:
                        # Original: actor predicts delta, compose a_exec
                        delta_actions = raw_actions
                        actions = np.clip(base_actions_slice + residual_alpha * delta_actions, -1.0, 1.0)
                
                # Compose the [step, env action dim] chunk from the same policy query.
                if preserve_base_tail:
                    base_tail = infer_result["actions"][slice_start:slice_end, variant.action_dim:env_action_dim]
                    env_actions = np.concatenate((actions, np.clip(base_tail, -1.0, 1.0)), axis=-1)
                else:
                    env_actions = _zero_pad_actions(actions, env_action_dim)

                # Track statistics
                delta_norm = np.linalg.norm(delta_actions.flatten())
                base_norm = np.linalg.norm(base_actions.flatten())
                clipping_rate = np.mean(np.abs(actions) > 0.999)
                all_delta_norms.append(delta_norm)
                all_base_norms.append(base_norm)
                all_clipping_rates.append(clipping_rate)
                rollout_delta_norms.append(delta_norm)
                rollout_base_norms.append(base_norm)
                rollout_clipping_rates.append(clipping_rate)
              
            action_t_env = env_actions[t % query_frequency]

            if 'libero' in variant.env:
                obs, reward, done, _ = env.step(action_t_env)
            elif variant.env == 'robocasa':
                from robocasa.utils.env_utils import convert_action
                env_action = convert_action(action_t_env)
                obs, reward, terminated, truncated, eval_info = env.step(env_action)
                done = terminated or truncated or bool(eval_info.get("success", False))
            elif variant.env == 'cartpole':
                obs, reward, done, eval_info = env.step(action_t_env)

            rewards.append(reward)
            image_list.append(curr_image)
            if done:
                break

        # Per episode stats
        episode_lens.append(t + 1)
        rewards = np.array(rewards)
        episode_return = np.sum(rewards)
        episode_returns.append(episode_return)
        episode_highest_reward = np.max(rewards)
        highest_rewards.append(episode_highest_reward)
        if variant.env == 'cartpole':
            is_success = bool(eval_info.get('success', 0))
        elif variant.env == 'robocasa':
            is_success = bool(eval_info.get("success", False))
        else:
            is_success = (reward == env_max_reward)
        success_rates.append(is_success)

        episode_rows.append({
            'rollout_id': rollout_id,
            'init_state_index': '' if init_index is None else init_index,
            'is_success': int(is_success),
            'episode_return': float(episode_return),
            'episode_len': t + 1,
            'highest_reward': float(episode_highest_reward),
            'delta_norm_mean': float(np.mean(rollout_delta_norms)),
            'base_norm_mean': float(np.mean(rollout_base_norms)),
            'clipping_rate_mean': float(np.mean(rollout_clipping_rates)),
        })
        if variant.env == 'robocasa':
            episode_rows[-1].update(
                task_description=variant.task_description,
                reset_mode=reset_info.get(
                    'reset_mode', variant.robocasa_eval_setup['reset_mode']
                    if variant.get('robocasa_native_target', False) else 'random',
                ),
            )
                
        print(f'Rollout {rollout_id}: {episode_return=}, Success: {is_success}')
        video = np.stack(image_list).transpose(0, 3, 1, 2)
        last_video = video
        last_rollout_id = rollout_id
        if is_success and first_success_video is None:
            first_success_video = video
            first_success_rollout_id = rollout_id
        if videos_dir is not None and variant.get('save_eval_videos', True):
            import imageio.v2 as imageio

            video_path = videos_dir / f'rollout_{rollout_id:04d}.mp4'
            imageio.mimwrite(video_path, image_list, fps=variant.eval_video_fps)
            print(f'[Eval] video: {video_path}')

    # Log a single video per eval: the first successful rollout if any,
    # otherwise the last rollout.
    if first_success_video is not None:
        sampled_video = first_success_video
        sampled_rollout_id = first_success_rollout_id
        sampled_is_success = True
    else:
        sampled_video = last_video
        sampled_rollout_id = last_rollout_id
        sampled_is_success = False
    if sampled_video is not None and wandb_logger.wandb_logging:
        wandb_logger.log({'eval_video/sample': wandb.Video(sampled_video, fps=50)}, step=i)
        wandb_logger.log({'eval_video/sample_rollout_id': sampled_rollout_id}, step=i)
        wandb_logger.log({'eval_video/sample_is_success': int(sampled_is_success)}, step=i)

    # Log aggregate statistics
    success_rate = np.mean(np.array(success_rates))
    avg_return = np.mean(episode_returns)
    avg_episode_len = np.mean(episode_lens)

    summary_str = f'\nSuccess rate: {success_rate}\nAverage return: {avg_return}\n\n'
    wandb_logger.log({'evaluation/avg_return': avg_return}, step=i)
    wandb_logger.log({'evaluation/success_rate': success_rate}, step=i)
    wandb_logger.log({'evaluation/avg_episode_len': avg_episode_len}, step=i)
    
    # Log residual-specific evaluation metrics
    wandb_logger.log({'evaluation/delta_norm_mean': np.mean(all_delta_norms)}, step=i)
    wandb_logger.log({'evaluation/delta_norm_std': np.std(all_delta_norms)}, step=i)
    wandb_logger.log({'evaluation/base_norm_mean': np.mean(all_base_norms)}, step=i)
    wandb_logger.log({'evaluation/clipping_rate_mean': np.mean(all_clipping_rates)}, step=i)
    
    for r in range(env_max_reward + 1):
        more_or_equal_r = (np.array(highest_rewards) >= r).sum()
        more_or_equal_r_rate = more_or_equal_r / variant.eval_episodes
        wandb_logger.log({f'evaluation/Reward >= {r}': more_or_equal_r_rate}, step=i)
        summary_str += f'Reward >= {r}: {more_or_equal_r}/{variant.eval_episodes} = {more_or_equal_r_rate*100}%\n'

    if output_dir is not None:
        summary_path = output_dir / 'summary.csv'
        fieldnames = list(episode_rows[0])
        with summary_path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(episode_rows)
            writer.writerow({
                'rollout_id': 'AGGREGATE',
                'init_state_index': '',
                'is_success': float(success_rate),
                'episode_return': float(avg_return),
                'episode_len': float(avg_episode_len),
                'highest_reward': float(np.mean(highest_rewards)),
                'delta_norm_mean': float(np.mean(all_delta_norms)),
                'base_norm_mean': float(np.mean(all_base_norms)),
                'clipping_rate_mean': float(np.mean(all_clipping_rates)),
            })
        metadata = {
            'checkpoint': str(
                variant.pi_05_ckpt_dir if eval_base_only else variant.restore_checkpoint_path
            ),
            'eval_base_only': bool(eval_base_only),
            'pi_05_config': variant.get('evaluation_policy_config', variant.get('pi_05_config')),
            'eval_seed': int(variant.seed) + EVAL_SEED_OFFSET,
            'pi_05_ckpt_dir': variant.get('pi_05_ckpt_dir'),
            'env': variant.env,
            'robocasa_env_name': variant.get('robocasa_env_name_resolved'),
            'suite': variant.get('task_suite_name_resolved', variant.get('task_suite_name')),
            'task_id': variant.get('task_id'),
            'task_name': variant.get('libero_task_name'),
            'task_description': variant.get('task_description'),
            'suite_manifest': variant.get('suite_manifest'),
            'episodes': variant.eval_episodes,
            'success_rate': float(success_rate),
            'average_return': float(avg_return),
            'average_episode_len': float(avg_episode_len),
            'position_perturbation': {
                'radius': float(variant.get('pos_perturb_radius', 0.0)),
                'objects': perturb_objects or [],
            },
        }
        if variant.env == 'robocasa':
            metadata['robocasa_eval_setup'] = variant.get('robocasa_eval_setup')
        if native_training:
            metadata.update(
                learner_step=i,
                policy='base' if i == 0 else 'actor',
                checkpoint=checkpoint,
            )
            write_json_manifest(metadata, output_dir / 'summary.json')
        else:
            with (output_dir / 'summary.json').open('w', encoding='utf-8') as handle:
                json.dump(metadata, handle, indent=2)
                handle.write('\n')
        print(f'[Eval] summary: {summary_path}')

    print(summary_str)
    return {
        'episodes': episode_rows,
        'success_rate': float(success_rate),
        'average_return': float(avg_return),
        'average_episode_len': float(avg_episode_len),
    }
