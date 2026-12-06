#!/usr/bin/env bash
# Two fresh native D3G runs; old experiment branches and outputs are untouched.
set -eo pipefail
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="${EECS542_SCRATCH:-/scratch/cse584w26_class_root/cse584w26_class/$USER}/eecs542"
source "$work/config/environments.sh"
dataset="${1:-/home/$USER/Deformable-3D-Gaussians/data/hook}"
[[ -r "$ENV_SCRIPT" && -r "$dataset/transforms_train.json" && -r "$dataset/transforms_test.json" ]] || exit 1
git -C "$project" merge-base --is-ancestor ac423728df780ee57a82025a6d7c4c7312fdf9bb HEAD
mkdir -p "$work/code" "$work/runs/d3g_ode_only"
snapshot="$(mktemp -d "$work/code/d3g_ode_only_XXXXXXXX")"
git clone --no-hardlinks "$project" "$snapshot"
git -C "$snapshot" checkout --detach "$(git -C "$project" rev-parse HEAD)"
root="$(mktemp -d "$work/runs/d3g_ode_only/hook_XXXXXXXX")"
mkdir "$root/data"
for item in "$dataset"/*; do
    if [[ "$(basename "$item")" == points3d.ply ]]; then cp "$item" "$root/data/";
    else ln -s "$item" "$root/data/"; fi
done
printf 'Run directory: %s\n' "$root"
first=$(sbatch --parsable --account="${EECS542_ACCOUNT:-cse584w26_class}" \
    --output="$root/ode-%j.log" "$snapshot/ode_only/job.sbatch" \
    "$snapshot" "$ENV_SCRIPT" "$root/data" "$root" ode)
first="${first%%;*}"
second=$(sbatch --parsable --account="${EECS542_ACCOUNT:-cse584w26_class}" \
    --dependency="afterok:$first" --output="$root/ode_fm-%j.log" "$snapshot/ode_only/job.sbatch" \
    "$snapshot" "$ENV_SCRIPT" "$root/data" "$root" ode_fm)
second="${second%%;*}"
printf 'ode %s\node_fm %s\n' "$first" "$second" > "$root/jobs.tsv"
printf 'ODE: %s\nODE+FM: %s\nEach starts from the original seed and trains 40k; max 8h per job.\n' "$first" "$second"
printf 'Native metrics: RUN/ode/results.json and RUN/ode_fm/results.json\n'
printf 'Videos: RUN/MODE/fixed_video/video.mp4 (one fixed camera per mode)\n'
