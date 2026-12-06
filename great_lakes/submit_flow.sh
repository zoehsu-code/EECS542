#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 6 || $# -gt 8 ]]; then
    echo "Usage: bash great_lakes/submit_flow.sh ACCOUNT D3G_CHECKOUT RM_CHECKOUT ENV_SCRIPT DATASET RUN_ROOT [BASE_ITER] [FINAL_ITER]" >&2
    exit 2
fi
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
account="$1"
d3g="$(cd "$2" && pwd)"
rm="$(cd "$3" && pwd)"
environment="$(cd "$(dirname "$4")" && pwd)/$(basename "$4")"
input="$(cd "$5" && pwd)"
base="${7:-8000}"
final="${8:-10000}"
warmup="${WARMUP:-3000}"
split="${EVAL_SPLIT:-test}"
shape=""
if [[ -n "${SHAPE_OF_MOTION:-}" ]]; then shape="$(cd "$SHAPE_OF_MOTION" && pwd)"; fi
[[ -r "$environment" && -r "$d3g/train.py" ]]
if [[ "${ODE_ONLY:-0}" != 1 ]]; then [[ -r "$rm/rematching/arguments.conf" ]]; fi
[[ "$base" =~ ^[0-9]+$ && "$final" =~ ^[0-9]+$ && "$warmup" =~ ^[0-9]+$ ]]
(( 0 <= warmup && warmup < base && base < final ))
[[ "$split" == val || "$split" == test ]]
if [[ -z "$shape" ]]; then
    [[ -r "$input/transforms_train.json" && -r "$input/transforms_test.json" ]]
    [[ -r "$input/transforms_$split.json" ]]
fi
command -v sbatch >/dev/null
mkdir -p "$6"
if [[ -n "${RESUME_RUN:-}" ]]; then
    root="$(cd "$RESUME_RUN" && pwd)"
    [[ -d "$root/data" && -r "$root/launch.env" ]] || exit 1
else
    root="$(mktemp -d "$(cd "$6" && pwd)/flow_XXXXXXXX")"
fi
data="$root/data"
printf 'Run directory: %s\n' "$root"
if [[ -n "${RESUME_RUN:-}" ]]; then
    : # Keep the original run-local dataset and all completed model stages.
elif [[ -n "$shape" ]]; then
    (set +u; source "$environment"; python "$project/flow_matched/dycheck.py" prepare "$shape" "$input" "$data")
else
    mkdir "$data"
    for item in "$input"/*; do
        if [[ "$(basename "$item")" == points3d.ply ]]; then cp "$item" "$data/"; else ln -s "$item" "$data/"; fi
    done
fi

if [[ ! -e "$root/launch.env" ]]; then
    (umask 077
     for key in account d3g rm environment input base final warmup split; do
         printf '%s=%q\n' "$key" "${!key}"
     done
     for key in ODE_ONLY ODE_TWO_JOBS FM_WEIGHT ODE_WIDTH ODE_INTERVALS ODE_VELOCITY_ARCH CHECKPOINT_EVERY SOLVER_SWEEP EVAL_SOLVER REFERENCE_STEPS TIMING_REPEATS; do
         if [[ -n "${!key:-}" ]]; then printf 'export %s=%q\n' "$key" "${!key}"; fi
     done) > "$root/launch.env"
fi

submit() {
    local method="$1" checkout="$2" env="$3" iterations="$4" dependency="$5" job
    local opts=(--parsable --account="$account" --time="${FLOW_TIME_LIMIT:-03:00:00}" --output="$root/$method-%j.log")
    if [[ -n "$dependency" ]]; then opts+=(--dependency="afterok:$dependency"); fi
    job="$(sbatch "${opts[@]}" "$project/great_lakes/flow_job.sbatch" "$project" \
        "$method" "$checkout" "$env" "$data" "$root" "$iterations" "$warmup" "$split" "$shape" "$input")"
    job="${job%%;*}"
    [[ "$job" =~ ^[0-9]+$ ]]
    printf '%s %s\n' "$method" "$job" >> "$root/jobs.tsv"
    printf '%s\n' "$job"
}

# In ODE-only runs the teacher initializes points3d.ply before either branch.
if [[ "${ODE_ONLY:-0}" == 1 && "${ODE_TWO_JOBS:-0}" == 1 ]]; then
    export TEACHER_ITERATIONS="$base"
    first="$(submit teacher_m3 "$d3g" "$environment" "$final" '')"
    second="$(submit m4 "$d3g" "$environment" "$final" "$first")"
    printf 'Teacher + M3: %s\nM4: %s\n' "$first" "$second"
    exit 0
fi
if [[ "${ODE_ONLY:-0}" == 1 ]]; then
    teacher="$(submit teacher "$d3g" "$environment" "$base" '')"
    m3="$(submit m3 "$d3g" "$environment" "$final" "$teacher")"
    m4="$(submit m4 "$d3g" "$environment" "$final" "$teacher")"
    printf 'Teacher: %s\nM3: %s\nM4: %s\n' "$teacher" "$m3" "$m4"
    exit 0
fi

# M1 creates the shared upstream points3d.ply before any other process can read it.
m1="$(submit m1 "$d3g" "$environment" "$final" '')"
printf 'M1: %s\n' "$m1"
rm_environment="$environment"
if [[ -n "${RM_ENV_SCRIPT:-}" ]]; then
    rm_environment="$(cd "$(dirname "$RM_ENV_SCRIPT")" && pwd)/$(basename "$RM_ENV_SCRIPT")"
    [[ -r "$rm_environment" ]]
fi
m2="$(submit m2 "$rm" "$rm_environment" "$final" "$m1")"
teacher="$(submit teacher "$d3g" "$environment" "$base" "$m1")"
m3="$(submit m3 "$d3g" "$environment" "$final" "$teacher")"
m4="$(submit m4 "$d3g" "$environment" "$final" "$teacher")"
printf 'M2: %s\nTeacher: %s\nM3: %s\nM4: %s\n' "$m2" "$teacher" "$m3" "$m4"
