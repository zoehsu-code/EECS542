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
# One convenient download, without changing original evaluations or weights.
work="${EECS542_SCRATCH:-/scratch/cse584w26_class_root/cse584w26_class/$USER}/eecs542"
tar --exclude='*/rgb' -cf "$work/hook-fixed-camera-videos.tar.tmp" -C "$(dirname "$output")" "$(basename "$output")"
mv "$work/hook-fixed-camera-videos.tar.tmp" "$work/hook-fixed-camera-videos.tar"
printf 'Download archive: %s/hook-fixed-camera-videos.tar\n' "$work"
