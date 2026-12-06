#!/usr/bin/env bash
#SBATCH --job-name=hook-fixed-video
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -eo pipefail
project="$1"; checkout="$2"; environment="$3"; run="$4"; output="$5"
source "$environment"
python "$project/flow_matched/render_fixed_video.py" "$checkout" "$run" "$output" \
    --iteration 40000 --frames 120 --fps 24
# Each render gets a run-specific archive; never reuse a global old package.
python "$project/flow_matched/package_fixed_video.py" "$run" --folder "$output"
