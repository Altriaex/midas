#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 5 ]]; then
    printf 'Usage: %s rl RUN_DIR PPU_CARD -- TRAIN_ARG...\n' "$0" >&2
    printf '       %s cpu|ppu RUN_DIR CPU_SET MEMORY [PPU_CARD] -- COMMAND [ARG...]\n' "$0" >&2
    exit 2
fi
mode=$1
run_dir=$(realpath -m -- "$2")
shift 2

# RL workers share the host scheduler. Keep explicit CPU sets for generic commands.
if [[ $mode == rl ]]; then
    resource_args=(--cpus=32 --memory 160g --env LP_NUM_THREADS=8)
else
    resource_args=(--cpuset-cpus "$1" --memory "$2" --env LP_NUM_THREADS=1)
    shift 2
fi

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
data_root=/data2/jev_learning
preparation=$data_root/preparation/midas
case $run_dir in
    "$data_root"/experiments/midas/*) ;;
    *) printf 'RUN_DIR must be under %s/experiments/midas\n' "$data_root" >&2; exit 2 ;;
esac

# Keep rendering on the CPU and expose only the allocated computing device.
case $mode in
    cpu)
        device_args=(--network none --env JAX_PLATFORMS=cpu --env PJRT_DEVICE=)
        ;;
    ppu|rl)
        if [[ ! $1 =~ ^[0-9]+$ ]]; then
            printf 'PPU mode requires a physical card number\n' >&2
            exit 2
        fi
        device_args=(
            --network host
            --device /dev/alixpu --device /dev/alixpu_ctl --device /dev/alixpu_sep
            --device "/dev/alixpu_ppu$1"
            --env UMD_PLATFORM_TYPE=1 --env HGGC_DRIVER_CANDIDATE=UMD --env JAX_PLATFORMS=cuda
            # Start the evaluation encoder without a Python pre-exec callback.
            --env IMAGEIO_FFMPEG_NO_PREVENT_SIGINT=1
        )
        shift
        ;;
    *)
        printf 'Unknown MiDAS mode: %s\n' "$mode" >&2
        exit 2
        ;;
esac
if [[ $# -lt 2 || $1 != -- ]]; then
    printf 'Pass the command after --\n' >&2
    exit 2
fi
shift

if [[ $mode == rl ]]; then
    set -- env "MIDAS_SWANLAB_PROJECT=${MIDAS_SWANLAB_PROJECT:-midas-robocasa}" \
        "SWANLAB_MODE=${SWANLAB_MODE:-offline}" \
        python -u -m training.launch_train_sim --resize_image 100 "$@"
fi

# Keep the simulation writable and put caches and experiment output outside the checkout.
mkdir -p -- "$run_dir"/{experiments,tmp,cache,jax}
exec docker run --rm --init --runtime runc --name "midas-${run_dir##*/}" \
    --user "$(id -u):$(id -g)" "${resource_args[@]}" \
    "${device_args[@]}" --env NVIDIA_VISIBLE_DEVICES=void \
    --env MUJOCO_GL=osmesa --env PYOPENGL_PLATFORM=osmesa \
    --env MIDAS_ROBOCASA_CAMERA_MODE=on_query --env NUMBA_OPT=0 \
    --env OPENPI_DATA_HOME=/cache/openpi --env MIDAS_EXP_DIR=/run/midas/experiments \
    --env TMPDIR=/run/midas/tmp --env HOME=/run/midas/cache --env XDG_CACHE_HOME=/run/midas/cache \
    --env JAX_COMPILATION_CACHE_DIR=/run/midas/jax \
    --mount "type=bind,src=$repo_root,dst=/workspace/midas,readonly" \
    --mount "type=bind,src=$preparation/runtime-assets/dc14c02,dst=/workspace/midas/robocasa/robocasa/models/assets" \
    --mount "type=bind,src=$data_root/models/RoboCasa365-PI05/75000,dst=/models/75000,readonly" \
    --mount "type=bind,src=$preparation/openpi-cache,dst=/cache/openpi" \
    --mount "type=bind,src=$run_dir,dst=/run/midas" \
    --workdir /workspace/midas jev-midas:ppu211-jax053 \
    env -u MIDAS_ROBOCASA_EGL_DEVICES -u MUJOCO_EGL_DEVICE_ID "$@"
