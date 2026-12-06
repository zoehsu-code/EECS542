#!/usr/bin/env bash
#SBATCH --job-name=eecs542-flow
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
set -eo pipefail
project="$1"; method="$2"; checkout="$3"; env="$4"; data="$5"; root="$6"
iterations="$7"; warmup="$8"; split="$9"; shape="${10}"; source_data="${11}"
if [[ "$method" == teacher_m3 ]]; then
    # One allocation: shared teacher first, then the unregularized continuation.
    bash "$project/great_lakes/flow_job.sbatch" "$project" teacher "$checkout" "$env" "$data" "$root" \
        "${TEACHER_ITERATIONS:?Missing teacher iteration budget}" "$warmup" "$split" "$shape" "$source_data"
    exec bash "$project/great_lakes/flow_job.sbatch" "$project" m3 "$checkout" "$env" "$data" "$root" \
        "$iterations" "$warmup" "$split" "$shape" "$source_data"
fi
source "$env"
set -u
export PYTHONUNBUFFERED=1
cd "$project"
options=()
case "$method" in
    teacher) train_method=m3 ;;
    m3|m4)
        train_method="$method"
        options+=(--base-run "$root/teacher")
        if [[ "$method" == m4 ]]; then options+=(--fm-weight "${FM_WEIGHT:-0.01}"); fi ;;
    m2)
        train_method=m2
        if [[ -n "${RM_CONFIG:-}" ]]; then options+=(--rm-config "$RM_CONFIG"); fi ;;
    m1) train_method=m1 ;;
    *) echo "Unknown stage: $method" >&2; exit 2 ;;
esac
if [[ "$method" == teacher ]]; then
    options+=(--width "${ODE_WIDTH:-64}" --intervals "${ODE_INTERVALS:-8}")
fi
trap 'echo "Stage failed: $method ($root)" >&2' ERR
trainer=flow_matched/train.py
if [[ "$train_method" == m3 || "$train_method" == m4 ]]; then
    trainer=flow_matched/resume_stage.py
    if [[ -n "${ODE_VELOCITY_ARCH:-}" ]]; then options+=(--velocity-architecture "$ODE_VELOCITY_ARCH"); fi
    options+=(--checkpoint-every "${CHECKPOINT_EVERY:-1000}")
fi
python "$trainer" "$train_method" "$checkout" "$data" "$root/$method" \
    --iterations "$iterations" --warmup "$warmup" "${options[@]}"
if [[ "$method" == teacher ]]; then exit 0; fi
if [[ -n "$shape" ]]; then
    python flow_matched/dycheck.py export "$checkout" "$source_data" "$data" "$root/$method" \
        "$root/$method/results" --iteration "$iterations"
    (
        cd "$shape"
        PYTHONPATH="$shape${PYTHONPATH:+:$PYTHONPATH}" python scripts/evaluate_iphone.py \
            --data_dir "$source_data" --result_dir "$root/$method" --seq_names "$(basename "$source_data")"
    ) | tee "$root/$method/metrics.txt"
else
    python flow_matched/evaluate_existing.py "$checkout" "$data" "$root/$method" \
        --iteration "$iterations" --split "$split"
fi

# Fixed budgets evaluate existing weights only; no retraining and no GT FM targets.
if [[ ( "$method" == m3 || "$method" == m4 ) && -z "$shape" && "${SOLVER_SWEEP:-1}" == 1 ]]; then
    python flow_matched/sweep.py "$checkout" "$data" "$root/$method" "$root/$method/sweep" \
        --iteration "$iterations" --split "$split" --solver "${EVAL_SOLVER:-euler}" \
        --reference-steps "${REFERENCE_STEPS:-512}" --timing-repeats "${TIMING_REPEATS:-3}"
fi
