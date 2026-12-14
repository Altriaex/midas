# RoboCasa

Use the dedicated RoboCasa environment because its robosuite/MuJoCo versions
differ from LIBERO. After installing the profile, download assets once:

```bash
python robocasa/robocasa/scripts/download_kitchen_assets.py
```

`--robocasa_env_name` accepts a direct environment name or a registered
single-task set. If the selected OpenPI data config defines
`eval_init_mode="exact_state_replay"`, MIDAS builds and attaches the reset
controller from `training/robocasa_eval_reset.py`; evaluation then restores the
recorded simulator state and task metadata. Dataset and checkpoint paths come
from the OpenPI config/CLI and are never hard-coded.

Headless evaluation normally needs `MUJOCO_GL=egl`. Set
`MUJOCO_EGL_DEVICE_ID` when rendering and JAX should use different GPUs.

## Native target training and evaluation

From the MiDAS root, activate the RoboCasa profile and set the path to the
official RoboCasa `75000` checkpoint and a writable experiment root. Put the
pinned RoboCasa source on the import path, as the existing RoboCasa launch
scripts do. Set `MIDAS_SWANLAB_PROJECT` and authenticate SwanLab for formal
training.

```bash
export PYTHONPATH="$PWD/robocasa${PYTHONPATH:+:$PYTHONPATH}"
export MIDAS_EXP_DIR=/path/to/experiments
export MIDAS_SWANLAB_PROJECT=your-project
export MUJOCO_GL=egl
export MIDAS_ROBOCASA_CAMERA_MODE=on_query

common=(
  --env robocasa --robocasa_native_target --robocasa_split target
  --robocasa_env_name CloseFridge --pi_05_ckpt_dir /path/to/75000
  --query_freq 5 --action_dim 7 --use_vlm_embedding 1 --vlm_embedding_dim 1024
)

python -m training.launch_train_sim "${common[@]}" \
  --exp_name close-fridge-residual --robocasa_num_envs 8 \
  --robocasa_group_updates --robocasa_skip_demo_preload \
  --predict_a_exec 0 --residual_alpha 0.1
```

Use the experiment's own seed, budgets, update schedule, and checkpoint
intervals when reproducing a run. With seven learned dimensions,
`--predict_a_exec 1` selects direct actions and `--predict_a_exec 0` selects
residuals. Use a fresh run directory when changing the action mode. Both modes
retain the other five components of the frozen policy's action.

To resume training, repeat the original training command with
`--resume_dir "$MIDAS_EXP_DIR/close-fridge-residual"` in place of
`--exp_name close-fridge-residual`. The run directory supplies the learner,
replay, counters, and saved random states. Keep the action mode, model
arguments, and experiment root from the original run.

Evaluate a saved residual actor independently with the same model and action
arguments. Use the specific checkpoint directory produced by the run.

```bash
python -m training.launch_train_sim "${common[@]}" \
  --predict_a_exec 0 --residual_alpha 0.1 --eval_only 1 \
  --restore_checkpoint_path /path/to/run/checkpoint100000 \
  --output_dir /path/to/actor-eval
```

For a frozen-policy baseline, use `--eval_base_only 1` with the same
`common` arguments and a separate output directory.

## Optional reward client

The training and evaluation commands above use environment rewards. Python
callers can supply a `training.reward_client.RewardClient(address, timeout)`
to `collect_robocasa_vector_batch(..., reward_client=client)`. Own the client
with a `with` block and call each returned trajectory's
`trajectory["reward_scores"].results()` when the caller needs scores in
action-block order. Each handle starts with an initial frame and requests one
score after each executed block, including its actual terminal frame. Scores
and RPC errors are available through the handle. The sampler finishes without
waiting for them, and replay and policy updates still use environment rewards.

The Protobuf binding comes from MiDAS `5105571`, using the historical
`reward_service/reward.proto` from StartLux `b64959a`. Replies expose the
original `choice`, `raw_logprob`, or `progress` value. Use
`reply.WhichOneof("value")` to identify which field is present. The historical live
validation covered the ten-step pipeline. Live five-step scoring, a RoboRubric
adapter, training CLI and client lifecycle integration, camera and frame
selection, short prefixes, throughput, and conversion to training rewards
remain future work.
