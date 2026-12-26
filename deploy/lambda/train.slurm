#!/usr/bin/env bash
set -euo pipefail

# Keep a durable training directory and a separate record for each allocation.
source_repo=$1
root=$2
mode=$3
run_name=$4
task=$5
seed=$6
export ROBORUBRIC_URL=$7
model=$8
workers=$9
timeout=${10}
horizon_cap=${11}
online_chunks=${12}
eval_episodes=${13}
warmup_steps=${14}
rubric_path=${15}
reward_synthesis=${16:-additive}
swanlab_mode=${17:-offline}
shaping_alpha=${18:-1}
success_buffer_ratio=${19:-0.20}
case "$reward_synthesis" in
    additive|shifted_pbrs|progress_only) ;;
    *) printf 'Choose --reward_synthesis additive, shifted_pbrs or progress_only.\n' >&2; exit 2 ;;
esac
case "$swanlab_mode" in
    offline|cloud) ;;
    *) printf 'Choose --swanlab_mode offline or cloud.\n' >&2; exit 2 ;;
esac
if [[ ! $shaping_alpha =~ ^[0-9]+(\.[0-9]+)?$ || ! $shaping_alpha =~ [1-9] ]]; then
    printf 'Set a positive finite --reward_shaping_alpha.\n' >&2
    exit 2
fi
# Accept decimal ratios in [0, 1] without rounding tiny nonzero values to zero.
if [[ ! $success_buffer_ratio =~ ^(0+(\.[0-9]+)?|0*1(\.0+)?)$ ]]; then
    printf 'Set --success_buffer_ratio to a decimal in [0, 1].\n' >&2
    exit 2
fi
if [[ $reward_synthesis == progress_only && $success_buffer_ratio =~ [1-9] ]]; then
    printf -- '--reward_synthesis progress_only requires --success_buffer_ratio 0.\n' >&2
    exit 2
fi
if [[ $reward_synthesis == progress_only ]] && ! awk -v a="$shaping_alpha" 'BEGIN { exit !(a + 0 == 1) }'; then
    printf -- '--reward_shaping_alpha requires --reward_synthesis shifted_pbrs.\n' >&2
    exit 2
fi

runtime=/share/ml/zhangguoxi/startlux
job_dir=$root/jobs/${SLURM_JOB_ID:?}
run_dir=$root/runs/$run_name
source_copy=$job_dir/source
transport=$runtime/experiments/midas-bc-paper/swanlab_api.py
checkpoint=$runtime/models/robocasa_pi05/75000
assets=$runtime/midas/robocasa/robocasa/models/assets
mkdir -p "$job_dir"
exec >> "$job_dir/train.log" 2>&1
monitor=
trap 'status=$?; if [[ -n $monitor ]]; then kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true; fi; printf "%s\n" "$status" > "$job_dir/exit-status"; exit "$status"' EXIT
trap 'exit 143' TERM
printf 'job=%s account=%s slurm_account=%s node=%s task=%s seed=%s mode=%s run=%s\n' \
    "$SLURM_JOB_ID" "$(id -un)" "$SLURM_JOB_ACCOUNT" "$(hostname)" "$task" "$seed" "$mode" "$run_dir"
exec 8<"$run_dir"
flock -n -x 8 || { printf 'Another job is writing %s\n' "$run_dir" >&2; exit 2; }

# Check connectivity from the allocated node before loading the policy.
printf 'Checking %s/health on %s\n' "${ROBORUBRIC_URL%/}" "$(hostname)"
curl --noproxy '*' -fsS --connect-timeout 10 --max-time 30 \
    "${ROBORUBRIC_URL%/}/health" -o "$job_dir/health.json"

# Snapshot the deployed sources and link the verified shared RoboCasa assets.
source_git=(git -c "safe.directory=$source_repo" -c "safe.directory=$source_repo/openpi"
    -c "safe.directory=$source_repo/robocasa" -C "$source_repo")
"${source_git[@]}" rev-parse HEAD > "$job_dir/source-version.txt"
"${source_git[@]}" submodule status openpi robocasa >> "$job_dir/source-version.txt"
"${source_git[@]}" status --short >> "$job_dir/source-version.txt"
mkdir -p "$source_copy" "$job_dir/t"
rsync -a --exclude='.git' --exclude='__pycache__' --exclude='.pytest_cache' \
    --exclude='/robocasa/robocasa/models/assets' \
    "$source_repo/training" "$source_repo/midas" "$source_repo/envs" \
    "$source_repo/openpi" "$source_repo/robocasa" "$source_copy/"
asset_link=$source_copy/robocasa/robocasa/models/assets
# A Slurm requeue can reuse this job's source directory.
if [[ -L "$asset_link" ]]; then
    if [[ $(readlink -- "$asset_link") != "$assets" ]]; then
        printf 'Unexpected RoboCasa asset link: %s\n' "$asset_link" >&2
        exit 2
    fi
else
    ln -sT -- "$assets" "$asset_link"
fi
test -r "$asset_link"
# RoboCasa creates and removes temporary XML beside each sampled model.xml.
blocked_object_dir=$(find -L "$asset_link/objects" -maxdepth 4 -type d \
    \( ! -executable -o \( ! -writable -exec test -f '{}/model.xml' \; \) \) -print -quit)
if [[ -n $blocked_object_dir ]]; then
    printf 'RoboCasa cannot create temporary XML in %s as %s\n' "$blocked_object_dir" "$(id -un)" >&2
    exit 2
fi
cd "$runtime"
source experiments/midas-lambda-prep/experiments.env

# Reuse the single-GPU policy, EGL, Python and online SwanLab environment.
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy __EGL_VENDOR_LIBRARY_DIRS
unset MIDAS_ROBOCASA_EGL_DEVICES
export MIDAS_REPO_DIR="$source_copy" MIDAS_EXP_DIR="$root/runs"
export PYTHONPATH="$MIDAS_REPO_DIR/robocasa:$MIDAS_REPO_DIR/openpi/src:$MIDAS_REPO_DIR/openpi/packages/openpi-client/src:$MIDAS_REPO_DIR:$runtime/midas-runtime/swanlab-0.7.20"
export MIDAS_SWANLAB_PROJECT=midas-robocasa SWANLAB_MODE="$swanlab_mode"
export MIDAS_SWANLAB_API_IP="${MIDAS_SWANLAB_API_IP:-221.204.163.72}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MIDAS_ROBOCASA_CAMERA_MODE=on_query MUJOCO_EGL_DEVICE_ID=0
export JAX_PLATFORMS=cuda XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$job_dir/t"
export JAX_COMPILATION_CACHE_DIR="$run_dir/jax-cache" XDG_CACHE_HOME="$run_dir/cache"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
mkdir -p "$JAX_COMPILATION_CACHE_DIR" "$NUMBA_CACHE_DIR"
# Resolve the UUID in the job's CUDA namespace for NVML device queries.
: "${CUDA_VISIBLE_DEVICES:?Slurm did not set CUDA_VISIBLE_DEVICES}"
gpu=$("$MIDAS_PYTHON_BIN" - <<'CUDA'
from ctypes import CDLL, byref, c_int, c_ubyte
from uuid import UUID

cuda = CDLL("libcuda.so.1")
count = c_int()
if cuda.cuInit(0) or cuda.cuDeviceGetCount(byref(count)):
    raise SystemExit("Could not enumerate Slurm-visible CUDA devices")
if count.value != 1:
    raise SystemExit(f"Expected exactly one Slurm-visible GPU, found {count.value}")
device = c_int()
raw_uuid = (c_ubyte * 16)()
if cuda.cuDeviceGet(byref(device), 0) or cuda.cuDeviceGetUuid(byref(raw_uuid), device):
    raise SystemExit("Could not resolve the Slurm-visible CUDA device UUID")
print(f"GPU-{UUID(bytes=bytes(raw_uuid))}")
CUDA
)
nvidia-smi -i "$gpu" --query-gpu=uuid,name,pci.bus_id,memory.total --format=csv,noheader
printf 'CUDA_VISIBLE_DEVICES=%s MUJOCO_EGL_DEVICE_ID=%s MUJOCO_GL=%s\n' \
    "$CUDA_VISIBLE_DEVICES" "$MUJOCO_EGL_DEVICE_ID" "$MUJOCO_GL"
nvidia-smi -i "$gpu" --query-gpu=timestamp,uuid,memory.used,utilization.gpu \
    --format=csv,noheader,nounits -l 5 >> "$job_dir/gpu.csv" &
monitor=$!

# Form one training command with the formal recipe and invocation-specific overrides.
if [[ $mode == resume ]]; then
    run_args=(--resume_dir "$run_dir")
else
    run_args=(--exp_name "$run_name")
fi
record_args=()
if (( horizon_cap == 7 )); then
    record_args=(--roborubric_record_dir "$job_dir/reward")
fi
cd "$MIDAS_REPO_DIR"
if [[ $swanlab_mode == cloud ]]; then
    python_entry=("$MIDAS_PYTHON_BIN" -u "$transport" training.launch_train_sim)
else
    python_entry=("$MIDAS_PYTHON_BIN" -u -m training.launch_train_sim)
fi
command=(
    "${python_entry[@]}"
    --env robocasa --robocasa_native_target
    --pi_05_ckpt_dir "$checkpoint" --robocasa_env_name "$task" --robocasa_split target
    --robocasa_horizon_scale 1.5 --robocasa_horizon_cap "$horizon_cap" --robocasa_use_right_view 1
    --robocasa_num_envs 8 --robocasa_group_updates --robocasa_max_online_chunks "$online_chunks"
    --robocasa_skip_demo_preload --query_freq 5 --chunk_len 5 "${run_args[@]}"
    --seed "$seed" --batch_size 64
    --max_steps 2500000 --start_online_updates 500 --bc_warmup_steps "$warmup_steps"
    --eval_episodes "$eval_episodes" --save_eval_videos 0
    --bc_warmup_num_critic_updates 8 --bc_warmup_num_actor_updates 8
    --num_critic_updates 30 --num_actor_updates 10
    --eval_interval 25000 --log_interval 500
    --checkpoint_interval 20000 --keep_checkpoint_interval 100000
    --discount 0.999 --multi_grad_step 1 --resize_image 100 --action_dim 7
    --action_magnitude 1.0 --hidden_dims 512 --encoder_type small --residual_alpha 0.1
    --use_zero_residual_initially 1 --use_huber_loss 0 --bc_reg_coeff 0.0 --bc_on_success_only 1
    --success_buffer_ratio "$success_buffer_ratio" --success_buffer_min_size 20 --predict_a_exec 0
    --midas_num_samples 16 --midas_num_elites 8 --midas_num_grad_steps 30
    --midas_step_size 0.001 --midas_use_trust_region 0 --tau 0.05
    --use_vlm_embedding 1 --vlm_embedding_dim 1024 --actor_pop_base_actions 0
    --reward_type roborubric --roborubric_url "$ROBORUBRIC_URL" --roborubric_model_id "$model"
    --roborubric_request_workers "$workers" --roborubric_timeout_s "$timeout" "${record_args[@]}"
)
# Read the same archived criteria that will be used to explain this job's scores.
if [[ -n $rubric_path ]]; then
    [[ -f $rubric_path && -r $rubric_path ]] || { printf 'Unreadable rubric: %s\n' "$rubric_path" >&2; exit 2; }
    archive=$job_dir/rubric.${rubric_path##*.}
    rm -f -- "$archive"
    cp -- "$rubric_path" "$archive"
    chmod u+w,a+r "$archive"
    command+=(--roborubric_rubric_path "$archive")
fi
if [[ $reward_synthesis != additive ]]; then
    command+=(--reward_synthesis "$reward_synthesis")
    if [[ $reward_synthesis == shifted_pbrs ]] && awk -v a="$shaping_alpha" 'BEGIN { exit !(a + 0 != 1) }'; then
        command+=(--reward_shaping_alpha "$shaping_alpha")
    fi
fi
printf '%q ' "${command[@]}" > "$job_dir/command.sh"
printf '\n' >> "$job_dir/command.sh"
"${command[@]}"
