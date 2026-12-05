#!/usr/bin/env bash
# CPU encoding of saved test images only.
set -eo pipefail
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="${EECS542_SCRATCH:-/scratch/cse584w26_class_root/cse584w26_class/$USER}/eecs542"
source "$work/config/environments.sh"
source "$ENV_SCRIPT"
suite="${1:-$(awk '/^Suite directory: / {print $3; exit}' "$work/logs/latest-pilot.txt")}"
output="${2:-$suite/videos_$(date +%Y%m%d-%H%M%S)}"
python "$project/flow_matched/make_videos.py" "$suite" --output "$output" --fps "${VIDEO_FPS:-10}"
