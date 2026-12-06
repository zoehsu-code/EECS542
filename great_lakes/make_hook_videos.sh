#!/usr/bin/env bash
# Three-column GT/M3/M4 videos from existing Hook test predictions.
set -eo pipefail
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="${EECS542_SCRATCH:-/scratch/cse584w26_class_root/cse584w26_class/$USER}/eecs542"
source "$work/config/environments.sh"
source "$ENV_SCRIPT"
run="${1:-$(awk '/^Run directory: / {print $3; exit}' "$work/logs/latest-hook-ode.txt")}"
[[ -r "$run/m3/prediction/frames.json" && -r "$run/m4/prediction/frames.json" ]] || {
    echo "Missing Hook prediction manifests in $run" >&2; exit 1;
}
output="${2:-$run/videos_$(date +%Y%m%d-%H%M%S)}"
python "$project/flow_matched/make_videos.py" --run "$run" --scene hook \
    --methods m3 m4 --output "$output" --fps "${VIDEO_FPS:-10}"
