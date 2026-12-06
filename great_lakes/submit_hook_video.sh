#!/usr/bin/env bash
# Render only, using completed 40k checkpoints; no training.
set -eo pipefail
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="${EECS542_SCRATCH:-/scratch/cse584w26_class_root/cse584w26_class/$USER}/eecs542"
source "$work/config/environments.sh"
run="${1:-$(awk '/^Run directory: / {print $3; exit}' "$work/logs/latest-hook-ode.txt")}"
for method in m3 m4; do
    [[ -r "$run/$method/point_cloud/iteration_40000/point_cloud.ply" && \
       -r "$run/$method/deform/iteration_40000/deform.pth" ]] || {
        echo "Missing 40k checkpoint: $run/$method" >&2; exit 1;
    }
done
mkdir -p "$work/code"
snapshot="$(mktemp -d "$work/code/hook_fixed_video_XXXXXXXX")"
git clone --no-hardlinks "$project" "$snapshot"
git -C "$snapshot" checkout --detach "$(git -C "$project" rev-parse HEAD)"
# Reserve a unique parent but leave the output directory for the renderer.
parent="$(mktemp -d "$run/fixed_video_XXXXXXXX")"
output="$parent/hook-fixed-camera"
job=$(sbatch --parsable --account="${EECS542_ACCOUNT:-cse584w26_class}" \
    --output="$parent/render-%j.log" "$snapshot/great_lakes/render_hook_video.sbatch" \
    "$snapshot" "$D3G_CHECKOUT" "$ENV_SCRIPT" "$run" "$output")
printf 'Render-only job: %s\nLog: %s/render-%s.log\nVideo: %s/comparison.mp4\n' "$job" "$parent" "$job" "$output"
