#!/usr/bin/env bash
set -euo pipefail

# Parse one native task, an explicit service, and exactly one run selector.
source_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
reward_synthesis=additive shaping_alpha=1 success_buffer_ratio=0.20 rubric_path= swanlab_mode=${SWANLAB_MODE:-offline}
runtime=/share/ml/zhangguoxi/startlux
task= seed= reward_type= url= model= exp_name= resume_dir=
workers=8 timeout=300 horizon_cap=0 online_chunks=100000 eval_episodes=50 warmup_steps=2000 time_limit=20:00:00
while (( $# )); do
    if (( $# < 2 )) || [[ $2 == --* ]]; then
        printf 'Expected a value for %s\n' "$1" >&2
        exit 2
    fi
    case "$1" in
        --robocasa_env_name) task=$2 ;;
        --seed) seed=$2 ;;
        --reward_type) reward_type=$2 ;;
        --reward_synthesis) reward_synthesis=$2 ;;
        --reward_shaping_alpha) shaping_alpha=$2 ;;
        --success_buffer_ratio) success_buffer_ratio=$2 ;;
        --roborubric_url) url=$2 ;;
        --roborubric_model_id) model=$2 ;;
        --roborubric_rubric_path)
            [[ -f $2 && -r $2 ]] || { printf 'Unreadable rubric: %s\n' "$2" >&2; exit 2; }
            rubric_path=$(readlink -f -- "$2")
            case "$rubric_path" in
                *.json|*.jsonl) ;;
                *) printf 'Expected a .json or .jsonl rubric file.\n' >&2; exit 2 ;;
            esac
            ;;
        --roborubric_request_workers) workers=$2 ;;
        --roborubric_timeout_s) timeout=$2 ;;
        --exp_name) exp_name=$2 ;;
        --resume_dir) resume_dir=$2 ;;
        --robocasa_horizon_cap) horizon_cap=$2 ;;
        --robocasa_max_online_chunks) online_chunks=$2 ;;
        --eval_episodes) eval_episodes=$2 ;;
        --bc_warmup_steps) warmup_steps=$2 ;;
        --time) time_limit=$2 ;;
        --swanlab_mode) swanlab_mode=$2 ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
    shift 2
done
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

alpha_is_unit=0
if awk -v a="$shaping_alpha" 'BEGIN { exit !(a + 0 == 1) }'; then
    alpha_is_unit=1
fi
if [[ $reward_synthesis != shifted_pbrs && $alpha_is_unit -eq 0 ]]; then
    printf -- '--reward_shaping_alpha requires --reward_synthesis shifted_pbrs.\n' >&2
    exit 2
fi

# Select the run tree after parsing synthesis, alpha and rubric options.
if [[ $reward_synthesis == progress_only && -n $rubric_path ]]; then
    root=/share/ml/zhangguoxi/jev-learning/experiments/midas/p18r
    prefix=p18r
elif [[ $reward_synthesis == progress_only ]]; then
    root=/share/ml/zhangguoxi/jev-learning/experiments/midas/p18
    prefix=p18
elif [[ $reward_synthesis == shifted_pbrs && $alpha_is_unit -eq 0 && -n $rubric_path ]]; then
    root=/share/ml/zhangguoxi/jev-learning/experiments/midas/p17ar
    prefix=p17ar
elif [[ $reward_synthesis == shifted_pbrs && $alpha_is_unit -eq 0 ]]; then
    root=/share/ml/zhangguoxi/jev-learning/experiments/midas/p17a
    prefix=p17a
elif [[ $reward_synthesis == shifted_pbrs && -n $rubric_path ]]; then
    root=/share/ml/zhangguoxi/jev-learning/experiments/midas/p17r
    prefix=p17r
elif [[ $reward_synthesis == shifted_pbrs ]]; then
    root=/share/ml/zhangguoxi/jev-learning/experiments/midas/phase17
    prefix=p17
elif [[ -n $rubric_path ]]; then
    root=/share/ml/zhangguoxi/jev-learning/experiments/midas/phase16
    prefix=p16
else
    root=/share/ml/zhangguoxi/jev-learning/experiments/midas/phase15
    prefix=p15
fi

case "$task" in
    OpenStandMixerHead|TurnOnElectricKettle|PickPlaceToasterToCounter|OpenDrawer|PickPlaceCounterToCabinet|CoffeeSetupMug|OpenCabinet|TurnOffStove|CloseToasterOvenDoor) ;;
    *) printf 'Choose a supported Atomic-Seen training task.\n' >&2; exit 2 ;;
esac
if [[ ! $seed =~ ^[0-4]$ || $reward_type != roborubric ||
      ! $url =~ ^http://([a-zA-Z0-9.-]+|\[[a-fA-F0-9:]+\])(:[0-9]+)?/?$ ||
      ! $model =~ ^[a-zA-Z0-9._/-]+$ ]]; then
    printf 'Set seed (0–4), --reward_type roborubric, a bare HTTP service URL, and model ID.\n' >&2
    exit 2
fi
if [[ ! $workers =~ ^[1-9][0-9]*$ || ! $timeout =~ ^[0-9]+(\.[0-9]+)?$ ||
      ! $timeout =~ [1-9] || ! $horizon_cap =~ ^(0|7)$ ||
      ! $online_chunks =~ ^[1-9][0-9]*$ || ! $eval_episodes =~ ^[1-9][0-9]*$ ||
      ! $warmup_steps =~ ^[0-9]+$ ]]; then
    printf 'Invalid request settings or short-run training overrides.\n' >&2
    exit 2
fi
if [[ -n $exp_name && -z $resume_dir ]]; then
    mode=new
    run_name=$exp_name
elif [[ -z $exp_name && -n $resume_dir ]]; then
    mode=resume
    run_name=${resume_dir##*/}
    if [[ $resume_dir != "$root/runs/$run_name" ]]; then
        printf 'Resume from an absolute run directory under %s/runs.\n' "$root" >&2
        exit 2
    fi
else
    printf 'Supply exactly one of --exp_name and --resume_dir.\n' >&2
    exit 2
fi
if [[ ! $run_name =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ || ${#run_name} -gt 80 ]]; then
    printf 'Use a run name of at most 80 letters, digits, dots, underscores or hyphens.\n' >&2
    exit 2
fi

# Verify the job account can use the pinned runtime, inputs and online logger.
account=$(id -un)
case "$account" in
    zhangguoxi|chenyiyang|liuxiaopeng1|chenpeixin) ;;
    *) printf 'Unrecognized Lambda project account: %s\n' "$account" >&2; exit 2 ;;
esac
if [[ $swanlab_mode == cloud ]]; then
    if [[ -z ${SWANLAB_API_KEY:-} ]] && ! grep -qi 'api\.swanlab\.cn' "$HOME/.swanlab/.netrc"; then
        printf 'Authenticate SwanLab online for the submitting account.\n' >&2
        exit 2
    fi
    [[ -r $runtime/experiments/midas-bc-paper/swanlab_api.py ]] || {
        printf 'Missing or unreadable: %s\n' "$runtime/experiments/midas-bc-paper/swanlab_api.py" >&2
        exit 2
    }
fi
for path in "$runtime/experiments/midas-lambda-prep/experiments.env" \
    "$runtime/midas-runtime/openpi-cache" "$runtime/midas-runtime/python/bin/python" \
    "$runtime/models/robocasa_pi05/75000" "$runtime/midas/robocasa/robocasa/models/assets" \
    "$source_repo/openpi/src/openpi" "$source_repo/robocasa/robocasa"; do
    [[ -r $path ]] || { printf 'Missing or unreadable: %s\n' "$path" >&2; exit 2; }
done

# Serialize queue inspection and submission so only one job can own a run.
mkdir -p "$root/jobs" "$root/runs"
exec 9<"$root"
flock -x 9
: >> "$root/submissions.tsv"
queue=$(squeue -h -u zhangguoxi,chenyiyang,liuxiaopeng1,chenpeixin -o '%i|%u|%T|%j')
job_name=$prefix-$run_name
if printf '%s\n' "$queue" | awk -F'|' -v name="$job_name" '$4 == name {found=1} END {exit !found}'; then
    printf 'A job already owns run %s.\n' "$run_name" >&2
    exit 2
fi
count=$(printf '%s\n' "$queue" | awk -F'|' -v account="$account" '$2 == account {count++} END {print count+0}')
if (( count >= 4 )); then
    printf 'No submission slot for %s.\n' "$account" >&2
    exit 2
fi
run_dir=$root/runs/$run_name
if [[ $mode == new ]]; then
    mkdir "$run_dir"
    # Freeze the selected file before queueing the new run.
    if [[ -n $rubric_path ]]; then
        archive=$run_dir/rubric.${rubric_path##*.}
        cp -- "$rubric_path" "$archive"
        chmod u+w,a+r "$archive"
        printf '%s\n' "$rubric_path" > "$run_dir/rubric_source.txt"
        chmod a+r "$run_dir/rubric_source.txt"
        rubric_path=$archive
    fi
elif ! compgen -G "$run_dir/train_state/*.json" >/dev/null; then
    printf 'No snapshot manifest in %s.\n' "$run_dir" >&2
    exit 2
fi

# Request the same single-GPU allocation for all reward modes.
if ! job_id=$(sbatch --parsable --account=research --partition=DGX,HGX --qos=lv0b \
    --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=16 --mem=100G --time="$time_limit" \
    --exclude=hgx-hyperplane01,hgx-hyperplane07,dgx-hyperplane13 --open-mode=append --export=ALL \
    --chdir="$source_repo" --job-name="$job_name" --output="$root/jobs/slurm-%j.out" \
    "$source_repo/deploy/lambda/train.slurm" "$source_repo" "$root" "$mode" "$run_name" \
    "$task" "$seed" "$url" "$model" "$workers" "$timeout" "$horizon_cap" \
    "$online_chunks" "$eval_episodes" "$warmup_steps" "$rubric_path" "$reward_synthesis" "$swanlab_mode" "$shaping_alpha" \
    "$success_buffer_ratio"); then
    if [[ $mode == new ]]; then
        if [[ -n $rubric_path ]]; then
            rm -f -- "$archive" "$run_dir/rubric_source.txt"
        fi
        rmdir "$run_dir"
    fi
    exit 1
fi
job_id=${job_id%%;*}
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$job_id" "$account" "$mode" "$task" "$seed" "$run_name" "$(date -Is)" >> "$root/submissions.tsv"
printf '%s\n' "$job_id"
