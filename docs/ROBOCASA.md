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

Pass a separate run directory, CPU set and memory limit to each invocation.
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
