#!/usr/bin/env bash
#SBATCH --job-name=eecs542-sphere
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-2%1
#SBATCH --output=slurm-%A_%a.out

set -eo pipefail
if [[ $# -ne 6 ]]; then
    echo "Expected project, D3G, environment script, run root, iterations, start." >&2
    exit 2
fi
PROJECT="$1"
CHECKOUT="$2"
ENVIRONMENT="$3"
RUN_ROOT="$4"
ITERATIONS="$5"
START="$6"
source "$ENVIRONMENT"
set -u

groups=(d3g rematching rematching_pact)
labels=("D3G baseline" "D3G + ReMatching" "D3G + ReMatching + PACT")
group="${groups[$SLURM_ARRAY_TASK_ID]}"
run="$RUN_ROOT/$group"
data="$run/data"
mkdir -p "$RUN_ROOT"
mkdir "$run"

cd "$PROJECT"
python -c 'import numpy, PIL, imageio, imageio_ffmpeg, torch; assert torch.cuda.is_available(), "CUDA GPU required"'
python baselines/d3g/generate_spotted_sphere.py "$data"
python experiments/spotted_sphere_pipeline/train.py "$CHECKOUT" "$data" "$run/model" "$group" \
    --iterations "$ITERATIONS" --start "$START"
(
    cd "$CHECKOUT"
    python render.py -m "$run/model" --iteration "$ITERATIONS" --skip_train
)
python baselines/d3g/evaluate.py "$run/model/test/ours_$ITERATIONS" "$data" "$run/evaluation" \
    --label "${labels[$SLURM_ARRAY_TASK_ID]}"
