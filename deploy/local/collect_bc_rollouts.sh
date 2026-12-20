#!/usr/bin/env bash
set -euo pipefail

# Require explicit rollout inputs and a single environment entry point.
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
env_script= python_bin= task= seed= episodes= checkpoint= output_dir= cache_dir= fps=20
while (( $# )); do
    if (( $# < 2 )) || [[ -z $2 || $2 == --* ]]; then
        printf 'Missing value for %s\n' "$1" >&2
        exit 2
    fi
    case "$1" in
        --env_script) env_script=$2 ;;
        --python_bin) python_bin=$2 ;;
        --robocasa_env_name) task=$2 ;;
        --seed) seed=$2 ;;
        --eval_episodes) episodes=$2 ;;
        --pi_05_ckpt_dir) checkpoint=$2 ;;
        --output_dir) output_dir=$2 ;;
        --cache_dir) cache_dir=$2 ;;
        --eval_video_fps) fps=$2 ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
    shift 2
done
: "${task:?Set --robocasa_env_name}" "${seed:?Set --seed}" "${episodes:?Set --eval_episodes}"
: "${checkpoint:?Set --pi_05_ckpt_dir}" "${output_dir:?Set --output_dir}" "${cache_dir:?Set --cache_dir}"
if [[ -n $env_script && -n $python_bin || -z $env_script && -z $python_bin ]]; then
    printf 'Supply exactly one of --env_script and --python_bin.\n' >&2
    exit 2
fi

# Resolve symlinks before creating output or caches on the shared mount.
mountpoint -q /mnt/bigai_ml || { echo 'Missing /mnt/bigai_ml mount' >&2; exit 2; }
root=/mnt/bigai_ml/zhangguoxi/experiments
output_dir=$(realpath -m -- "$output_dir")
cache_dir=$(realpath -m -- "$cache_dir")
if [[ $output_dir != "$root/"* || $cache_dir != "$root/"* ]]; then
    printf 'Set output and cache paths under %s.\n' "$root" >&2
    exit 2
fi
if [[ -e $output_dir/summary.csv || -e $output_dir/summary.json ||
      -e $output_dir/possible_instructions.json ]] || compgen -G "$output_dir/videos/rollout_*.mp4" >/dev/null; then
    printf 'Existing evaluation results in %s. Use a new directory.\n' "$output_dir" >&2
    exit 2
fi
mkdir -p "$output_dir" "$cache_dir"
for dir in "$output_dir" "$cache_dir"; do
    [[ -r $dir && -w $dir && -x $dir ]] || { echo "Cannot access $dir" >&2; exit 2; }
done
exec >> "$output_dir/collect.log" 2>&1
trap 'status=$?; echo "exit-status=$status"; echo "$status" > "$output_dir/exit-status"' EXIT
git -C "$repo_root" rev-parse HEAD
git -C "$repo_root" status --short

# Check the interpreter, policy and directories used for temporary object XML.
if [[ -n $env_script ]]; then
    [[ -f $env_script && -r $env_script ]] || { echo "Cannot read $env_script"; exit 2; }
    source "$env_script"
    python_bin=$(command -v python)
fi
python_bin=$(realpath -- "$python_bin")
[[ -f $python_bin && -r $python_bin && -x $python_bin ]] || { echo "Cannot run $python_bin"; exit 2; }
checkpoint=$(realpath -- "$checkpoint")
for dir in "$checkpoint" "$checkpoint/params" "$checkpoint/assets"; do
    [[ -d $dir && -r $dir && -x $dir ]] || { echo "Cannot read $dir"; exit 2; }
done
cd "$repo_root"
objects=robocasa/robocasa/models/assets/objects
[[ -d $objects && -n $(find -L "$objects" -mindepth 1 -maxdepth 1 -print -quit) ]] || {
    echo "Missing or empty object assets in $objects" >&2
    exit 2
}
blocked=$(find -L "$objects" -maxdepth 4 -type d \
    \( ! -executable -o \( ! -writable -exec test -f '{}/model.xml' \; \) \) -print -quit)
[[ -z $blocked ]] || { echo "Cannot create temporary object XML in $blocked"; exit 2; }

# Override local cache paths supplied by the existing BC environment.
export TMPDIR="$output_dir/.tmp" MIDAS_EXP_DIR="$output_dir"
export TMP="$TMPDIR" TEMP="$TMPDIR" PYTHONDONTWRITEBYTECODE=1
export JAX_COMPILATION_CACHE_DIR="$cache_dir/jax" XDG_CACHE_HOME="$cache_dir/xdg"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl"
tokenizer=big_vision/paligemma_tokenizer.model
mkdir -p "$TMPDIR" "$JAX_COMPILATION_CACHE_DIR" "$NUMBA_CACHE_DIR" "$XDG_CACHE_HOME/openpi/big_vision"
if [[ ! -e $XDG_CACHE_HOME/openpi/$tokenizer && -n ${OPENPI_DATA_HOME:-} ]]; then
    tokenizer_tmp=$(mktemp "$XDG_CACHE_HOME/openpi/$tokenizer.XXXXXX")
    if ! cp "$OPENPI_DATA_HOME/$tokenizer" "$tokenizer_tmp" ||
        ! mv -f -- "$tokenizer_tmp" "$XDG_CACHE_HOME/openpi/$tokenizer"; then
        rm -f -- "$tokenizer_tmp"
        exit 1
    fi
fi
export OPENPI_DATA_HOME="$XDG_CACHE_HOME/openpi"
printf 'TMPDIR=%s JAX_COMPILATION_CACHE_DIR=%s XDG_CACHE_HOME=%s NUMBA_CACHE_DIR=%s\n' \
    "$TMPDIR" "$JAX_COMPILATION_CACHE_DIR" "$XDG_CACHE_HOME" "$NUMBA_CACHE_DIR"

# Leave GPU memory for EGL and collect every control frame with one reset stream.
export PYTHONPATH="$repo_root/robocasa:$repo_root/openpi/src:$repo_root/openpi/packages/openpi-client/src:$repo_root"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
command=(
    "$python_bin" -m training.evaluation.evaluate_robocasa
    --robocasa_env_name "$task" --pi_05_ckpt_dir "$checkpoint" --seed "$seed"
    --eval_episodes "$episodes" --robocasa_num_envs 1 --output_dir "$output_dir"
    --eval_video_fps "$fps"
)
printf '%q ' "${command[@]}"
printf '\n'
"${command[@]}"
