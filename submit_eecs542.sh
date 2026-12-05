#!/usr/bin/env bash
# Run on a Great Lakes login node, using existing, built D3G/ReMatching environments.
set -eo pipefail
mode="${1:-smoke}"
case "$mode" in smoke|pilot) ;; *) echo 'Usage: bash submit_eecs542.sh [smoke|pilot]' >&2; exit 2;; esac
source_repo="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source_commit="$(git -C "$source_repo" rev-parse HEAD)"
export ACCOUNT="${EECS542_ACCOUNT:-cse584w26_class}"
export SCRATCH="${EECS542_SCRATCH:-/scratch/cse584w26_class_root/cse584w26_class/$USER}"
if [[ ! -d "$SCRATCH" || ! -w "$SCRATCH" ]]; then
    echo "Personal Scratch is missing or not writable: $SCRATCH" >&2; exit 1
fi
work="$SCRATCH/eecs542"
mkdir -p "$work/config" "$work/code" "$work/data" "$work/runs" "$work/logs"
config="$work/config/environments.sh"
if [[ -f "$config" ]]; then source "$config"; fi
if [[ -z "${D3G_CHECKOUT:-}" ]]; then read -r -p 'Absolute path to built, pinned D3G checkout: ' D3G_CHECKOUT; fi
if [[ -z "${RM_CHECKOUT:-}" ]]; then read -r -p 'Absolute path to built official ReMatching checkout: ' RM_CHECKOUT; fi
if [[ -z "${ENV_SCRIPT:-}" ]]; then read -r -p 'Absolute path to D3G environment activation .sh: ' ENV_SCRIPT; fi
if [[ -z "${RM_ENV_SCRIPT:-}" ]]; then
    read -r -p 'ReMatching environment activation .sh (Enter = same environment): ' RM_ENV_SCRIPT
    RM_ENV_SCRIPT="${RM_ENV_SCRIPT:-$ENV_SCRIPT}"
fi
for source_path in "$D3G_CHECKOUT" "$RM_CHECKOUT" "$ENV_SCRIPT" "$RM_ENV_SCRIPT"; do
    [[ "$source_path" == /* ]] || { echo "Use absolute paths: $source_path" >&2; exit 1; }
done
[[ -r "$D3G_CHECKOUT/train.py" && -r "$RM_CHECKOUT/train.py" && -r "$RM_CHECKOUT/rematching/arguments.conf" ]] || {
    echo 'Missing upstream training code/config. Build the upstream checkouts first.' >&2; exit 1;
}
[[ -r "$ENV_SCRIPT" && -r "$RM_ENV_SCRIPT" ]] || { echo 'Environment scripts missing.' >&2; exit 1; }
pin=ac423728df780ee57a82025a6d7c4c7312fdf9bb
[[ "$(git -C "$D3G_CHECKOUT" rev-parse HEAD)" == "$pin" ]] || {
    echo "D3G checkout must be pinned to $pin. Existing checkout was not modified." >&2; exit 1;
}
export D3G_CHECKOUT RM_CHECKOUT ENV_SCRIPT RM_ENV_SCRIPT
(umask 077; for variable in D3G_CHECKOUT RM_CHECKOUT ENV_SCRIPT RM_ENV_SCRIPT; do
    printf 'export %s=%q\n' "$variable" "${!variable}"
done > "$config")
# Require a successful smoke pipeline before spending the pilot training budget.
if [[ "$mode" == pilot ]]; then
    [[ -r "$work/logs/latest-smoke.txt" ]] || { echo 'Run smoke mode first.' >&2; exit 1; }
    smoke_root="$(awk '/^Run directory: / {print $3; exit}' "$work/logs/latest-smoke.txt")"
    for method in m1 m2 m3 m4; do
        [[ -s "$smoke_root/$method/evaluation/metrics.json" ]] || {
            echo "Smoke evaluation incomplete: $method. Check its Slurm log." >&2; exit 1;
        }
    done
    for method in m3 m4; do
        [[ -r "$smoke_root/$method/sweep/budgets.csv" ]] && \
        [[ "$(wc -l < "$smoke_root/$method/sweep/budgets.csv")" -eq 7 ]] || {
            echo "Smoke solver sweep incomplete: $method" >&2; exit 1;
        }
    done
fi
# Fresh immutable code snapshot, including removal of the superseded experiment.
project="$(mktemp -d "$work/code/run_XXXXXXXX")"
git clone --no-hardlinks --no-checkout "$source_repo" "$project"
git -C "$project" checkout --detach "$source_commit"
cd "$project"
# Keep preflight and training on the same explicitly requested GPU architecture.
export SBATCH_PARTITION="${EECS542_PARTITION:-spgpu}"
export SBATCH_GRES="${EECS542_GRES:-gpu:a40:1}"
if [[ "$mode" == smoke ]]; then
    export SBATCH_TIMELIMIT="${EECS542_WALLTIME:-00:30:00}"
else
    export SBATCH_TIMELIMIT="${EECS542_WALLTIME:-03:00:00}"
fi
export ODE_WIDTH=64 ODE_INTERVALS=8 FM_WEIGHT=0.01
export EVAL_SPLIT=test SOLVER_SWEEP=1 EVAL_SOLVER=euler
export REFERENCE_STEPS=512 TIMING_REPEATS=3
unset SHAPE_OF_MOTION
preflight="$project/preflight.sbatch"
cat > "$preflight" <<'PREFLIGHT'
#!/usr/bin/env bash
set -eo pipefail
cd "$1"
# Each environment runs in its own subshell; compiled extensions must be built already.
export PYTHONUNBUFFERED=1
for method in d3g rematching; do
    (
        if [[ "$method" == d3g ]]; then source "$ENV_SCRIPT"; checkout="$D3G_CHECKOUT";
        else source "$RM_ENV_SCRIPT"; checkout="$RM_CHECKOUT"; fi
        python -u flow_matched/check_cuda.py "$checkout"
    )
done
source "$ENV_SCRIPT"
python flow_matched/check.py
python -m unittest discover -s tests -v
PREFLIGHT
if [[ "$mode" == smoke ]]; then
    printf '\nGPU preflight: waits for queue/start/completion; no training on login node.\n'
    sbatch --wait --account="$ACCOUNT" --partition="$SBATCH_PARTITION" --gres="$SBATCH_GRES" \
        --cpus-per-task=4 --mem=32G --time=00:20:00 --job-name=eecs542-check \
        --output="$work/logs/preflight-%j.log" "$preflight" "$project"
else
    # The completed smoke was already checked above. Do not repeat GPU preflight.
    [[ "$ENV_SCRIPT" == "$RM_ENV_SCRIPT" ]] || {
        echo 'Pilot requires the same validated unified environment for both checkouts.' >&2; exit 1;
    }
    (source "$ENV_SCRIPT"; test -f "$CONDA_PREFIX/.eecs542-validated") || {
        echo 'Unified environment validation marker missing. Complete setup_unified_env.sh first.' >&2; exit 1;
    }
    printf '\nReusing validated unified environment and completed smoke; no new GPU preflight.\n'
fi
log="$work/logs/${mode}-$(date +%Y%m%d-%H%M%S).txt"
if [[ "$mode" == smoke ]]; then
    # Keep the one-sequence smoke workflow and latest-smoke.txt format unchanged.
    data="$(mktemp -d "$work/data/sphere_XXXXXXXX")/scene"
    (source "$ENV_SCRIPT"; python experiments/generate_spotted_sphere.py "$data" --motion rotation --frames 60)
    export WARMUP=5
    bash great_lakes/submit_flow.sh "$ACCOUNT" "$D3G_CHECKOUT" "$RM_CHECKOUT" \
        "$ENV_SCRIPT" "$data" "$work/runs" 10 12 | tee "$log"
else
    export WARMUP=3000
    bash great_lakes/submit_pilot_suite.sh "$ACCOUNT" "$D3G_CHECKOUT" "$RM_CHECKOUT" \
        "$ENV_SCRIPT" "$work/runs" 8000 10000 | tee "$log"
fi
cp "$log" "$work/logs/latest-$mode.txt"
printf '\nSubmission recorded in: %s\n' "$log"
printf 'Monitor: squeue -u %s\n' "$USER"
printf 'Per-job logs, models, predictions, evaluations and sweeps are under the printed run directories.\n'
printf 'Smoke verifies one sequence. Pilot covers rotation, translation, oscillation and curved motion at 8000/10000 iterations (one seed, no Hook).\n'
