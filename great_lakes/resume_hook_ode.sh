#!/usr/bin/env bash
# Resubmit the same two-stage Hook run, retaining full recovery checkpoints.
set -eo pipefail
[[ $# == 1 ]] || { echo 'Usage: bash great_lakes/resume_hook_ode.sh ABSOLUTE_RUN_DIRECTORY' >&2; exit 2; }
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
root="$(cd "$1" && pwd)"
[[ -r "$root/launch.env" && -r "$root/jobs.tsv" ]] || {
    echo 'This run lacks saved launch settings. Inspect it before migrating to recovery support.' >&2; exit 1;
}
# Do not duplicate pending or running work. DependencyNeverSatisfied jobs must be
# cancelled explicitly by the user before requesting replacement jobs.
queue=$(squeue -h -u "$USER" -o '%i')
while read -r stage job; do
    if printf '%s\n' "$queue" | awk -v id="$job" '$1==id {found=1} END {exit !found}'; then
        echo "Job $job ($stage) is still queued/running. Do not submit duplicates; inspect it first." >&2
        exit 1
    fi
done < "$root/jobs.tsv"
# Trusted run-local file written with shell-escaped values by submit_flow.sh.
source "$root/launch.env"
[[ "${ODE_ONLY:-0}" == 1 && "${ODE_TWO_JOBS:-0}" == 1 ]] || {
    echo 'Expected a two-job ODE-only run.' >&2; exit 1;
}
work="${EECS542_SCRATCH:-/scratch/cse584w26_class_root/cse584w26_class/$USER}/eecs542"
mkdir -p "$work/code" "$work/logs"
snapshot="$(mktemp -d "$work/code/hook_resume_XXXXXXXX")"
git clone --no-hardlinks "$project" "$snapshot"
git -C "$snapshot" checkout --detach "$(git -C "$project" rev-parse HEAD)"
export RESUME_RUN="$root" FLOW_TIME_LIMIT="${HOOK_TIME_LIMIT:-08:00:00}" WARMUP="$warmup" EVAL_SPLIT="$split"
unset SHAPE_OF_MOTION
bash "$snapshot/great_lakes/submit_flow.sh" "$account" "$d3g" "$rm" "$environment" \
    "$input" "$(dirname "$root")" "$base" "$final" | tee "$work/logs/hook-resume-$(date +%Y%m%d-%H%M%S).txt"
