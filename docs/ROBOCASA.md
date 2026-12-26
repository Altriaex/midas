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

## Frozen BC rollouts on guoxi-desktop-2

Use the mounted experiment share for a fresh output directory and all
caches. The existing BC environment supplies the RoboCasa interpreter,
tokenizer and FFmpeg. The launcher checks object XML write access, leaves
GPU memory for EGL and uses one worker to avoid duplicate reset streams.
Seed 0 maps to evaluation seed 1000003. The official policy replans every
five steps and executes all 12 action dimensions.

```bash
cd /home/bigai/Projects/jev-learning/midas-huawei-reward
root=/mnt/bigai_ml/zhangguoxi/experiments/midas/phase16_bc_rollouts_s0
bash deploy/local/collect_bc_rollouts.sh \
  --env_script /home/bigai/Projects/jev-learning/.bc/env.sh \
  --robocasa_env_name OpenDrawer --seed 0 --eval_episodes 50 \
  --pi_05_ckpt_dir /mnt/bigai_ml/zhangguoxi/models/robocasa_pi05/75000 \
  --output_dir "$root/OpenDrawer" --cache_dir "$root/.cache"
```

For a small check, set `--eval_episodes 2` and choose a separate output
directory. Check `exit-status` and `collect.log`. Each `video_path` in
`summary.csv` and `summary.json` points to a relative 256×256 left-view
MP4 at 20 FPS with one reset frame and one frame per step, including the
terminal observation. Skip the final CSV `AGGREGATE` row and read 0/1 as
failure/success. The sorted prompts in `possible_instructions.json` and
`summary.json` cover the whole task. These rollouts are for rubric
generation and never preload the training replay buffer.

## Single-GPU Lambda training with shared RoboRubric

Use the Lambda deployment checkout at
`/share/ml/zhangguoxi/jev-learning/midas-huawei-reward`. The Slurm job uses
the existing MiDAS Python runtime, OpenPI cache, official `75000` weights,
shared RoboCasa assets, and the submitting account's online SwanLab
authentication. It uses one GPU for JAX and EGL with eight training
environments.

The job must reach the shared RoboRubric HTTP endpoint from its compute
node. The model ID must match the `model` field in the service's health
and scoring responses. Each worker sends the reset frame and every real block-end
frame up to the current block. By default, MiDAS adds normalized five-grade expected
progress to the base reward only after receiving valid scores for the
whole batch.

```bash
cd /share/ml/zhangguoxi/jev-learning/midas-huawei-reward
args=(
  --robocasa_env_name OpenDrawer --seed 0 --reward_type roborubric
  --roborubric_url http://10.1.110.29:18201
  --roborubric_model_id RoboRubric-4B-1208-soup
  --roborubric_request_workers 8 --roborubric_timeout_s 300
)
bash deploy/lambda/submit.sh "${args[@]}" --exp_name rr4b-100k-OpenDrawer-s0
```

After the original job exits, resume from the same directory. MiDAS
selects a complete snapshot and restores the learner, both replay pools,
RNG state, online counters and online SwanLab run. Keep the original task,
seed, model and scoring semantics.

```bash
root=/share/ml/zhangguoxi/jev-learning/experiments/midas/phase15
bash deploy/lambda/submit.sh "${args[@]}" --resume_dir "$root/runs/rr4b-100k-OpenDrawer-s0"
```

For a seven-step integration run, use a fresh name and pass
`--robocasa_horizon_cap 7 --robocasa_max_online_chunks 1 --eval_episodes 1`.
This records one image sequence per trajectory for reconstruction of the
original scoring requests. Use a fresh run name and omit the overrides
when starting formal training.

Under `experiments/midas/phase15`, `submissions.tsv` maps jobs to runs.
`jobs/<job-id>/` contains the source copy, effective command, health JSON,
GPU samples, training log and process exit status. Slurm initialization
output is in `jobs/slurm-<job-id>.out`. Durable checkpoints, replay deltas
and snapshot manifests are in `runs/<run-name>/`. Use `sacct -j <job-id>`
to check scheduler termination.

### Task-specific static rubrics

Use the same `args` above for OpenDrawer. Supply a UTF-8 JSON object or
a JSONL file containing exactly one match for the resolved
`robocasa_env_name`. Each task needs a nonempty `method` such as
`symbolic_hard_neg_1p1n`. Map every legal prompt verbatim in
`rubrics_by_instruction` to a nonempty `goal` and two or more `levels`
with consecutive integer `level` values starting at 1 and nonempty
`description` strings. The loader rejects missing coverage before sampling.
An unknown prompt or invalid score rejects the entire batch. For K levels,
the expected progress uses zero-based weights from 0 to 1 in equal steps.

```bash
root=/share/ml/zhangguoxi/jev-learning/experiments/midas/phase16
name=rr4b-1p1n-100k-OpenDrawer-s0
bash deploy/lambda/submit.sh "${args[@]}" --exp_name "$name" \
  --roborubric_rubric_path "$root/rubrics/task_rubric.json" --time 24:00:00
```

The phase16 tree must grant all four project accounts inherited read and
write access. Submission records the original path in `rubric_source.txt`
and copies the rubric into the run. Each job reads its own archived copy.
Use the seven-step overrides above with a separate name for a short check.
After the job exits, explicitly pass the saved file to resume.

```bash
run="$root/runs/$name"
bash deploy/lambda/submit.sh "${args[@]}" --resume_dir "$run" \
  --roborubric_rubric_path "$run/rubric.json" --time 24:00:00
```

For JSONL use `rubric.jsonl`. Replay requires the same model, method, task,
normalized prompts, criteria and provenance in `reward_config`. File paths
may differ. With the default `--reward_synthesis additive`, five-grade runs
use `phase15` (`p15`) and custom rubrics use `phase16` (`p16`). Both retain
their original training commands and snapshot fields.

### Shifted potential rewards

For RoboRubric and RoboMeter, `additive` adds raw progress \(p_k\) to the
environment reward. Select `--reward_synthesis shifted_pbrs` to use
\(r_k=-m_k+\alpha((1-p_{k-1})-g m_k(1-p_k))\), with
\(g=\text{discount}^{\text{query\_freq}}\) and `--reward_shaping_alpha` defaulting
to `1.0`. Each trajectory
starts at \(p_0=0\) without a separate reset-frame request. Only true success
sets the bootstrap mask \(m_k\) to zero. A timeout keeps the mask at one and
uses the final progress score.

On Lambda, default shifted PBRS (`--reward_shaping_alpha 1`) uses `phase17`
(`p17`) for five-grade runs and `p17r` for custom rubrics; non-unit
`--reward_shaping_alpha` isolates into `p17a` (`p17ar` with a custom rubric).
Use the OpenDrawer `args` above and a fresh name. Run the
resume command only after the original job exits.

```bash
root=/share/ml/zhangguoxi/jev-learning/experiments/midas/phase17
name=rr4b-pbrs-100k-OpenDrawer-s0
bash deploy/lambda/submit.sh "${args[@]}" --reward_synthesis shifted_pbrs --exp_name "$name"
bash deploy/lambda/submit.sh "${args[@]}" --reward_synthesis shifted_pbrs --resume_dir "$root/runs/$name"
```

For a custom rubric, add `--roborubric_rubric_path` with the source file on
first submission and the archived file under `$root/runs/$name` on resume.
Keep `--reward_synthesis`, `--reward_shaping_alpha`, `--discount` and the execution horizon unchanged.
Lambda sets the discount to 0.999 and executes five steps per chunk.
Snapshots with different synthesis modes or shifted PBRS discounts or
horizons cannot share replay.

### Pure model dense progress rewards

For RoboMeter or RoboRubric, set `--reward_synthesis progress_only` and
`--success_buffer_ratio 0` together. Each chunk earns \(r_k = p_k - 1\) from
the model's normalized prefix score \(p_k\), including the final chunk.
RoboRubric supports both the default five grades and custom K-level rubrics.
Leave `--reward_shaping_alpha` at 1.

- Simulator success does not end training episodes or trigger extra camera
  renders. Collection continues until native termination, truncation or the
  time limit. Exploration logs report whether success ever occurred.
  Evaluation keeps its usual success criterion and early stopping.
- Every chunk has zero base reward and a bootstrap mask of one. The last
  chunk uses the actual final observation.
- Success replay is disabled and online replay stores a zero success flag.
  If `--bc_reg_coeff` is positive, set `--bc_on_success_only 0`.

On Lambda, reuse the OpenDrawer `args` above. The launcher defaults to a
success replay ratio of 0.20, so pass zero explicitly for both commands.
Start a fresh run under `p18` and wait for the job to exit before resuming.

```bash
root=/share/ml/zhangguoxi/jev-learning/experiments/midas/p18
name=rr4b-progress-100k-OpenDrawer-s0
progress=(--reward_synthesis progress_only --success_buffer_ratio 0)
bash deploy/lambda/submit.sh "${args[@]}" "${progress[@]}" --exp_name "$name"
bash deploy/lambda/submit.sh "${args[@]}" "${progress[@]}" --resume_dir "$root/runs/$name"
```

For custom rubrics, use `p18r` as the root and add
`--roborubric_rubric_path` with the source file for a new run and the
archived `rubric.json` or `rubric.jsonl` under `$root/runs/$name` on resume.
Both roots keep job socket paths short. Resume requires the same reward
contract and model. Snapshots from sparse, additive or shifted PBRS runs
and snapshots with success replay deltas are incompatible.

### Independent evaluation

For independent evaluation, use the allocated GPU and the source copy
from the training job. Set `training_job_id` to that job's Slurm ID,
`run_checkpoint` to the selected residual checkpoint directory, and
`eval_output_dir` to a fresh output directory. The example is for
`OpenDrawer`, seed 0. Use the task and seed of the saved run.

```bash
root=/share/ml/zhangguoxi/jev-learning/experiments/midas/phase15
runtime=/share/ml/zhangguoxi/startlux
source "$runtime/experiments/midas-lambda-prep/experiments.env"
cd "$root/jobs/${training_job_id:?Set the training job ID}/source"
export PYTHONPATH="$PWD/robocasa:$PWD/openpi/src:$PWD/openpi/packages/openpi-client/src:$PWD"
export JAX_PLATFORMS=cuda MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
export TMPDIR="${eval_output_dir:?Set a fresh evaluation directory}/t"
mkdir -p "$TMPDIR"

"$MIDAS_PYTHON_BIN" -m training.launch_train_sim \
  --env robocasa --robocasa_native_target --robocasa_split target \
  --robocasa_env_name OpenDrawer --seed 0 \
  --pi_05_ckpt_dir "$runtime/models/robocasa_pi05/75000" \
  --robocasa_horizon_scale 1.5 --robocasa_horizon_cap 0 --robocasa_use_right_view 1 \
  --query_freq 5 --chunk_len 5 --resize_image 100 --action_dim 7 \
  --hidden_dims 512 --encoder_type small --use_vlm_embedding 1 --vlm_embedding_dim 1024 \
  --predict_a_exec 0 --action_magnitude 1.0 --residual_alpha 0.1 --actor_pop_base_actions 0 \
  --midas_num_samples 16 --midas_num_elites 8 --midas_num_grad_steps 30 \
  --midas_step_size 0.001 --midas_use_trust_region 0 \
  --eval_only 1 --eval_episodes 50 --save_eval_videos 0 \
  --restore_checkpoint_path "${run_checkpoint:?Set the residual checkpoint directory}" \
  --output_dir "$eval_output_dir"
```

The evaluation environment renders every control step. It measures
RoboCasa success over 50 rollouts with the run's evaluation seed and
uses the default environment reward mode.

## PPU route A with task-specific RoboRubric rewards

Use the independent checkout below. Keep the checkout mounted by active
RoboMeter containers unchanged. Set `PPU_CARD` to an idle physical card,
`PPU_PORT` to the local eight-frame service port and `RUBRIC_JSON` to
the OpenDrawer JSON file described under [Task-specific static rubrics](#task-specific-static-rubrics).
Verify that `/health` reports a ready SystemOne model matching the ID
below, score temperature 1 and `implicit_image_max_frames=8`. The client
sends all endpoint frames. The service samples up to eight.

Choose a fresh run name unique across containers. Archive the dictionary
once and provide online SwanLab credentials in the run cache before launch.
Set `SWANLAB_NETRC` to the existing credential file.

```bash
cd /data/jev_learning/midas-huawei-reward
RUN_NAME=rr4b-1p1n-100k-OpenDrawer-s0
RUN_DIR=/data2/jev_learning/experiments/midas/$RUN_NAME
: "${PPU_CARD:?}" "${PPU_PORT:?}" "${RUBRIC_JSON:?}" "${SWANLAB_NETRC:?}"

mkdir "$RUN_DIR" || exit 1
install -Dm600 "$SWANLAB_NETRC" "$RUN_DIR/cache/.swanlab/.netrc" || exit 1
cp -- "$RUBRIC_JSON" "$RUN_DIR/rubric.json" || exit 1

common=(
  --env robocasa --robocasa_native_target
  --pi_05_ckpt_dir /models/75000 --robocasa_env_name OpenDrawer --robocasa_split target
  --robocasa_horizon_scale 1.5 --robocasa_horizon_cap 0 --robocasa_use_right_view 1
  --robocasa_num_envs 8 --robocasa_group_updates --robocasa_max_online_chunks 100000
  --robocasa_skip_demo_preload --query_freq 5 --chunk_len 5
  --seed 0 --batch_size 64
  --max_steps 2500000 --start_online_updates 500 --bc_warmup_steps 2000
  --eval_episodes 50 --save_eval_videos 0
  --bc_warmup_num_critic_updates 8 --bc_warmup_num_actor_updates 8
  --num_critic_updates 30 --num_actor_updates 10
  --eval_interval 25000 --log_interval 500
  --checkpoint_interval 20000 --keep_checkpoint_interval 100000
  --discount 0.999 --multi_grad_step 1 --action_dim 7
  --action_magnitude 1.0 --hidden_dims 512 --encoder_type small --residual_alpha 0.1
  --use_zero_residual_initially 1 --use_huber_loss 0 --bc_reg_coeff 0.0 --bc_on_success_only 1
  --success_buffer_ratio 0.20 --success_buffer_min_size 20 --predict_a_exec 0
  --midas_num_samples 16 --midas_num_elites 8 --midas_num_grad_steps 30
  --midas_step_size 0.001 --midas_use_trust_region 0 --tau 0.05
  --use_vlm_embedding 1 --vlm_embedding_dim 1024 --actor_pop_base_actions 0
  --reward_type roborubric --roborubric_url "http://127.0.0.1:$PPU_PORT"
  --roborubric_model_id RoboRubric-4B-1208-soup
  --roborubric_rubric_path /run/midas/rubric.json
  --roborubric_request_workers 8 --roborubric_timeout_s 300
)

bash deploy/ppu/run.sh rl "$RUN_DIR" "$PPU_CARD" -- "${common[@]}" --exp_name "$RUN_NAME"
```

For [shifted potential rewards](#shifted-potential-rewards), add
`--reward_synthesis shifted_pbrs` to `common` before starting a fresh run.
Keep this flag and `--discount 0.999` in `common` on resume. Omitting the
flag keeps the original additive recipe for either rubric format.

For [pure model dense progress rewards](#pure-model-dense-progress-rewards),
choose a fresh `RUN_NAME` and replace `--success_buffer_ratio 0.20` in
`common` with `--reward_synthesis progress_only --success_buffer_ratio 0`.
Keep both options on resume.

After the previous container exits, keep the same run directory and
`common` arguments, including the archived dictionary. Select an idle
card again. The launcher mounts the run directory at `/run/midas`.
Resume checks the dictionary contents and provenance against the snapshot.

```bash
bash deploy/ppu/run.sh rl "$RUN_DIR" "$PPU_CARD" -- "${common[@]}" \
  --resume_dir "/run/midas/experiments/$RUN_NAME"
```

For a short check, use a separate run name, set the horizon cap to 7,
the online chunk budget and evaluation episodes to 1, and set
`--start_online_updates 0` so each short batch advances the checkpoint
step. Add
`--roborubric_record_dir /run/midas/reward`. For a further batch set the
cumulative budget to the saved `total_online_chunks` plus one.

## RoboMeter rewards on PPU

The native target trainer defaults to `--reward_type sparse`. It can run
without a reward service. Native seven-dimensional residual runs can select
`--reward_type robometer` to score each chunk. The default `additive` mode
adds the predicted progress to the environment reward. The sampler sends
the initial left camera image and every actual chunk-end image to date.
When a chunk ends early, its request includes the final image from that step.
The whole collection batch must have valid scores before any of its
transitions enter replay.

Start the existing RoboRubric service on a separate PPU on the same host.
The RoboMeter-4B deployment uses the Alibaba Cloud vLLM SAIL image below.
Set `ROBORUBRIC_ROOT` to the deployed RoboRubric checkout, `REWARD_DIR` to
the writable runtime directory, `REWARD_WHEELS` to the directory with
`qwen_vl_utils-0.0.14` and the locked Linux x86-64 `av-19.0.2` wheel,
and `REWARD_CARD`, `REWARD_CPUS`, and `REWARD_MEMORY` to the reward service
allocation. The wheels install into the runtime directory.

```bash
reward_image=egslingjun-registry.cn-wulanchabu.cr.aliyuncs.com/egslingjun-tmp/vllm@sha256:cd8a4432dc1b6f9eeb6457d5de61c76281c3619568c4f9c9cee0b26da999a335
mkdir -p "$REWARD_DIR/tmp"
docker run --rm --network none --runtime runc --cpus 2 --memory 8g \
  --env TMPDIR=/run/reward/tmp \
  --mount "type=bind,src=$REWARD_DIR,dst=/run/reward" \
  --mount "type=bind,src=$REWARD_WHEELS,dst=/wheels,readonly" \
  --entrypoint bash "$reward_image" -lc '
    python -m pip install --no-deps --no-cache-dir --target /run/reward/python \
      /wheels/qwen_vl_utils-0.0.14-*.whl /wheels/av-19.0.2-cp312-abi3-manylinux_2_28_x86_64.whl
  '
```

Use a free host port and a model ID that identifies the local checkpoint
revision. The example memory utilization was validated on a dedicated 96 GiB
Zhenwu 810E. Mount the checkpoint and the source read-only and keep the
service bound to host loopback.

```bash
MODEL_ID=Robometer-4B-beef63bc
docker run --rm --init --runtime runc --network host \
  --cpuset-cpus "$REWARD_CPUS" --memory "$REWARD_MEMORY" --shm-size 8g \
  --device /dev/alixpu --device /dev/alixpu_ctl --device /dev/alixpu_sep \
  --device "/dev/alixpu_ppu$REWARD_CARD" \
  --env UMD_PLATFORM_TYPE=1 --env HGGC_DRIVER_CANDIDATE=UMD \
  --env VLLM_PLUGINS=ppu --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
  --env VLLM_NO_USAGE_STATS=1 --env TMPDIR=/run/reward/tmp \
  --mount "type=bind,src=$REWARD_DIR,dst=/run/reward" \
  --mount "type=bind,src=$ROBORUBRIC_ROOT,dst=/workspace/roborubric,readonly" \
  --mount type=bind,src=/data2/jev_learning/models/Robometer-4B,dst=/models/Robometer-4B,readonly \
  --workdir /workspace/roborubric --entrypoint bash "$reward_image" -lc '
    export PYTHONPATH="/run/reward/python${PYTHONPATH:+:$PYTHONPATH}"
    exec python -m deployment.robometer_vllm \
      --host 127.0.0.1 --port "$1" \
      --model /models/Robometer-4B --model-id "$2" \
      --dtype bfloat16 --enforce-eager --gpu-memory-utilization 0.85
  ' bash "$PORT" "$MODEL_ID"
```

Check `curl --fail "http://127.0.0.1:$PORT/health"` for readiness, the model ID,
and the checkpoint before sending a real image prefix to `POST /v1/reward`.
Use the same model ID in MiDAS. For the PPU launcher below, set `RUN_DIR` to a
directory under `/data2/jev_learning/experiments/midas/` and `PPU_CARD` to the
physical training card. The `rl` mode runs `python -u -m training.launch_train_sim`
with `--resize_image 100`, a 32-CPU quota without CPU pinning, 160 GiB of memory
and `LP_NUM_THREADS=8`. The resize applies to replay pixels and evaluation video
frames. Camera rendering, policy inputs and reward images retain their original
resolutions. Use the existing SwanLab online credentials in that container.
Export `MIDAS_SWANLAB_PROJECT` to override the default `midas-robocasa` project.

```bash
bash deploy/ppu/run.sh rl "$RUN_DIR" "$PPU_CARD" -- \
  --env robocasa --robocasa_native_target --robocasa_split target \
  --robocasa_env_name OpenStandMixerHead --seed 0 --pi_05_ckpt_dir /models/75000 \
  --query_freq 5 --action_dim 7 --predict_a_exec 0 --residual_alpha 0.1 \
  --use_vlm_embedding 1 --vlm_embedding_dim 1024 \
  --robocasa_num_envs 8 --robocasa_group_updates --robocasa_skip_demo_preload \
  --reward_type robometer --robometer_url "http://127.0.0.1:$PORT" \
  --robometer_model_id "$MODEL_ID" --robometer_timeout_s 300 \
  --exp_name mixer-robometer
```

To train with [shifted potential rewards](#shifted-potential-rewards), use a
fresh `RUN_DIR`, replace the experiment name with `mixer-robometer-pbrs` and
add `--reward_synthesis shifted_pbrs --discount 0.999` after `--`. Keep both
options when replacing `--exp_name mixer-robometer-pbrs` with
`--resume_dir /run/midas/experiments/mixer-robometer-pbrs`.

For [pure model dense progress rewards](#pure-model-dense-progress-rewards),
use a fresh `RUN_DIR`, set `--exp_name mixer-robometer-progress` and add
`--reward_synthesis progress_only --success_buffer_ratio 0` after `--`.
Keep both options when replacing `--exp_name mixer-robometer-progress` with
`--resume_dir /run/midas/experiments/mixer-robometer-progress`.

Use `--robometer_request_workers N` to set the HTTP worker count independently
of simulator workers. By default MiDAS uses one request worker per environment.
The HTTP timeout defaults to 300 seconds and can be set with
`--robometer_timeout_s`.
MiDAS requests one score per executed action chunk. The complete prefix
contains the reset frame and every chunk endpoint so far, including the
actual final frame of any chunk cut short. The RoboMeter service samples long
prefixes and reports progress in the original frame coordinates.
`--robometer_record_dir` saves the original encoded frames and request timings
for load replay.

For environment rewards, use `--reward_type sparse` and omit the
`--robometer_*` options. For a continuation, keep the same reward mode,
model ID and training settings. Use the same host `RUN_DIR` and replace
`--exp_name` with `--resume_dir /run/midas/experiments/mixer-robometer`.
MiDAS restores existing samples and begins scoring the next collection batch.
Switching reward mode or model requires a fresh run. For independent actor
evaluation, use the checkpoint as shown above and omit the training worker
and reward options. Evaluation reports the environment success rate.

## Historical gRPC reward client

For the historical gRPC transport, Python callers can supply a `training.reward_client.RewardClient(address, timeout)`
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
validation covered the ten-step pipeline. The HTTP trainer uses the separate
RoboMeter client described above.

## PPU deployment

Use the MiDAS `main` checkout at `/data/jev_learning/midas` on the PPU host.
Phase 11 starts at `fb9be80` with OpenPI `dde0bcd` and RoboCasa `dc14c02`.
Initialize only the RoboCasa and OpenPI submodules for this deployment. The
image uses the vendor Python 3.12 and JAX 0.5.3 stack, with CUDA 12 compatibility
libraries from the cached Sail 2.0.0 image. It loads MiDAS from the checkout.

```bash
git submodule update --init -- openpi robocasa
DOCKER_BUILDKIT=0 docker build --network host --memory 8g --cpu-quota 200000 \
  -t jev-midas:ppu211-jax053 -f deploy/ppu/Dockerfile deploy/ppu
```

If the PPU host times out during the PyTorch download, obtain the official
`torch-2.7.1+cpu-cp312-cp312-manylinux_2_28_x86_64.whl` on the evaluation
host and verify it against `locks/lock-robocasa.txt` before copying it to
the PPU. Put the wheel and `deploy/ppu/requirements.txt` in a separate
build context under `/data/jev_learning/preparation/`. Build from the
checkout with the same Dockerfile.

```bash
DOCKER_BUILDKIT=0 docker build --network host --memory 8g --cpu-quota 200000 \
  -t jev-midas:ppu211-jax053 -f deploy/ppu/Dockerfile \
  --build-arg TORCH_WHEEL_SPEC=/opt/midas-build/torch-2.7.1+cpu-cp312-cp312-manylinux_2_28_x86_64.whl \
  /data/jev_learning/preparation/midas-phase11-code/build-context
```

To reproduce the validated offline Python install, use the saved build context
at `/data/jev_learning/preparation/midas-phase11-code/build-context-wheels`.
It contains the 177 resolved wheels and the `requirements.txt` that points
the four vendor JAX references to their local files under `/opt/midas-build/`.
Run this command from the MiDAS checkout.

```bash
DOCKER_BUILDKIT=0 docker build --network host --memory 8g --cpu-quota 200000 \
  -t jev-midas:ppu211-jax053 -f deploy/ppu/Dockerfile \
  --build-arg TORCH_WHEEL_SPEC=/opt/midas-build/torch-2.7.1+cpu-cp312-cp312-manylinux_2_28_x86_64.whl \
  --build-arg PIP_NO_INDEX=1 \
  /data/jev_learning/preparation/midas-phase11-code/build-context-wheels
```

To recreate the context, resolve `deploy/ppu/requirements.txt` on a Linux
x86-64 Python 3.12 evaluation machine and collect the resolved wheels.
In the context's copy of `requirements.txt`, replace the four remote JAX
URLs with their exact local wheel paths under `file:///opt/midas-build/`.

### Materials

Download the following ModelScope files on the PPU host and check the transfer
report before running `deploy/ppu/prepare_assets.sh`. The paths are relative to
`/data2/jev_learning/`.

| ModelScope repository and revision | Files | Host location |
| --- | --- | --- |
| `altriaex/RoboCasa365-Assets` at `f9ebb296409b1be0c85c0a52c19fb013de216b97` | 23 files matching `archives/dc14c02/robocasa-assets-*-of-023.tar.zst` | `preparation/midas/archives/dc14c02/` |
| `altriaex/RoboCasa365-PI05` at `c30a3dc64624edd1e849904d48cb7cd7df672c3f` | 20 files under `75000/` | `models/RoboCasa365-PI05/75000/` |
| `keithyc/paligemma_tokenizer` | `tokenizer.model` | `preparation/midas/openpi-cache/big_vision/paligemma_tokenizer.model` |

```bash
bash deploy/ppu/prepare_assets.sh
```

Asset preparation keeps the 123,223 extracted files in `datasets/RoboCasa365-Assets/`.
It combines those files with the 211 tracked RoboCasa assets in
`preparation/midas/runtime-assets/dc14c02/`. The container writes temporary
scaled XMLs into the runtime copy, so the Docker user needs write permission
there. The prepare command reuses a complete extracted tree if runtime assembly
fails. Keep the published archive files for recovery.

### Launch and verify

Use a separate run directory for each invocation. The generic `cpu` and `ppu`
modes take an explicit CPU set and memory limit and use `LP_NUM_THREADS=1`.
The launcher forms the Docker container name `midas-<name>` using the last
component of the run directory as `<name>`. Concurrent runs on the same Docker
daemon need distinct final directory names. Include the task, method, seed,
or rerun identifier in the final component as needed. For example,
`group-a/seed-0` and `group-b/seed-0` both produce `midas-seed-0`.

The CPU mode runs offline with OSMesa and no PPU devices. The PPU mode adds one
explicit physical card, keeps OSMesa for rendering, and uses host networking for
later online training. Both modes use `NUMBA_OPT=0` on the PPU host. Numba
keeps JIT compilation enabled. The default optimization level and levels 1
and 2 caused a compiler crash with llvmlite 0.44.0 on this host. Check the
active containers and free resources before choosing a CPU set or card.
The IDs and limits below are examples.

The PPU launcher sets `IMAGEIO_FFMPEG_NO_PREVENT_SIGINT=1` so ImageIO
can save evaluation videos without a Python callback before FFmpeg starts.
Use `--save_eval_videos 0` to skip MP4 files while keeping evaluation metrics.

After asset assembly, run this check as the same host user who will launch
the simulation. The launcher uses that user's UID and GID inside the
container. The check reports the first object directory that user cannot
write to or traverse. RoboCasa needs both permissions to create and remove
temporary XML files beside its object models.

```bash
bash deploy/ppu/run.sh cpu /data2/jev_learning/experiments/midas/asset-permissions 232-233 8g -- \
  bash -ec '
    objects=robocasa/robocasa/models/assets/objects
    test -d "$objects"
    blocked=$(find -L "$objects" -type d \( ! -writable -o ! -executable \) -print -quit)
    if [[ -n "$blocked" ]]; then
        printf "Cannot write to or traverse %s\n" "$blocked" >&2
        exit 1
    fi
  '
```

```bash
bash deploy/ppu/run.sh cpu /data2/jev_learning/experiments/midas/renderer 232-233 8g -- \
  python -m unittest -v mujoco.renderer_test
bash deploy/ppu/run.sh ppu /data2/jev_learning/experiments/midas/ppu-devices 248-249 8g 9 -- \
  env XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.002 \
  python -c 'import jax; print(jax.devices())'
```

| Host location | Container location | Access |
| --- | --- | --- |
| `/data/jev_learning/midas/` | `/workspace/midas/` | Read-only |
| `preparation/midas/runtime-assets/dc14c02/` | `/workspace/midas/robocasa/robocasa/models/assets/` | Read-write |
| `models/RoboCasa365-PI05/75000/` | `/models/75000/` | Read-only |
| `preparation/midas/openpi-cache/` | `/cache/openpi/` | Read-write |
| The selected run directory | `/run/midas/` | Read-write |

The launcher puts experiment output, temporary files, caches and JAX compilation
artifacts under the run directory. The training entry point uses environment
rewards. The optional gRPC client can be imported from the image. For later
training, use `--pi_05_ckpt_dir /models/75000` with the native target commands
above and authenticate SwanLab in the run environment.
