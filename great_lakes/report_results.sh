#!/usr/bin/env bash
# CPU plotting only: no sbatch, CUDA execution, or training.
set -eo pipefail
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="${EECS542_SCRATCH:-/scratch/cse584w26_class_root/cse584w26_class/$USER}/eecs542"
source "$work/config/environments.sh"
source "$ENV_SCRIPT"
suite="${1:-$(awk '/^Suite directory: / {print $3; exit}' "$work/logs/latest-pilot.txt")}"
output="${2:-$suite/report_$(date +%Y%m%d-%H%M%S)}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/eecs542-matplotlib-$USER"
python "$project/flow_matched/report_results.py" "$suite" --output "$output"
