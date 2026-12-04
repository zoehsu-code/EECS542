#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "Usage: bash run.sh D3G_CHECKOUT DATASET OUTPUT_DIR [ITERATIONS]" >&2
    exit 2
fi

scripts="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
checkout="$(cd "$1" && pwd)"
dataset="$(cd "$2" && pwd)"
mkdir -p "$3"
output="$(cd "$3" && pwd)"
iterations="${4:-5000}"
if [[ -e "$output/cfg_args" ]]; then
    echo "Choose a fresh output directory for this run." >&2
    exit 2
fi

cd "$checkout"
python train.py -s "$dataset" -m "$output" --eval --is_blender \
    --iterations "$iterations" --save_iterations "$iterations"
python render.py -m "$output" --iteration "$iterations" --skip_train
python "$scripts/evaluate.py" "$output/test/ours_$iterations" "$dataset" "$output/evaluation"
