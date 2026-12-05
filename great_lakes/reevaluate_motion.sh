#!/usr/bin/env bash
# Evaluation only: preserve trained weights, RGB, timings and original metrics.
set -eo pipefail
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="${EECS542_SCRATCH:-/scratch/cse584w26_class_root/cse584w26_class/$USER}/eecs542"
source "$work/config/environments.sh"
if [[ "${1:-}" == --worker ]]; then
    suite="$2"
    # Slurm executes a spool copy; BASH_SOURCE is not the checkout location.
    project="${3:?Missing immutable project directory}"
    [[ -r "$project/flow_matched/reevaluate_motion.py" ]] || {
        echo "Project snapshot missing: $project" >&2; exit 1;
    }
    source "$ENV_SCRIPT"
    cd "$project"
    python flow_matched/check_cuda.py "$D3G_CHECKOUT"
    while IFS=$'\t' read -r motion run; do
        [[ "$motion" == motion ]] && continue
        for method in m1 m2 m3 m4; do
            checkout="$D3G_CHECKOUT"
            [[ "$method" != m2 ]] || checkout="$RM_CHECKOUT"
            python flow_matched/reevaluate_motion.py "$checkout" "$run/data" "$run/$method" "$run/$method/motion_fix_v2"
        done
    done < "$suite/runs.tsv"
    runs=()
    while IFS=$'\t' read -r motion run; do
        [[ "$motion" == motion ]] || runs+=("$run")
    done < "$suite/runs.tsv"
    python flow_matched/summarize.py "${runs[@]}" --output "$suite/motion_fix_v2_summary" --plots
    exit
fi
suite="${1:-$(awk '/^Suite directory: / {print $3; exit}' "$work/logs/latest-pilot.txt")}"
[[ -r "$suite/runs.tsv" ]] || { echo "Missing suite index: $suite/runs.tsv" >&2; exit 1; }
# Lightweight file checks only on the login node; all CUDA work is queued.
while IFS=$'\t' read -r motion run; do
    [[ "$motion" == motion ]] && continue
    for method in m1 m2 m3 m4; do
        [[ -r "$run/$method/evaluation/metrics.json" && ! -e "$run/$method/motion_fix_v2" ]] || {
            echo "Original evaluation incomplete or correction already exists: $run/$method" >&2; exit 1;
        }
        if [[ "$method" == m3 || "$method" == m4 ]]; then
            for steps in 001 002 005 010 020 050; do
                [[ -r "$run/$method/sweep/euler_$steps/evaluation/metrics.json" ]] || {
                    echo "Finish the original Euler sweep first: $run/$method" >&2; exit 1;
                }
            done
        fi
    done
done < "$suite/runs.tsv"
mkdir -p "$work/code"
snapshot="$(mktemp -d "$work/code/motion_fix_XXXXXXXX")"
git clone --no-hardlinks "$project" "$snapshot"
git -C "$snapshot" checkout --detach "$(git -C "$project" rev-parse HEAD)"
job=$(sbatch --parsable --account="${EECS542_ACCOUNT:-cse584w26_class}" --partition=spgpu \
    --gres=gpu:a40:1 --cpus-per-task=4 --mem=32G --time=02:00:00 \
    --job-name=eecs542-motion-fix --output="$suite/motion-fix-%j.log" \
    "$snapshot/great_lakes/reevaluate_motion.sh" --worker "$suite" "$snapshot")
printf 'Evaluation-only job: %s\nLog: %s/motion-fix-%s.log\nSummary: %s/motion_fix_v2_summary/metrics.csv\n' "$job" "$suite" "$job" "$suite"
