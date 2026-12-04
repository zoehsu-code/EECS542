#!/usr/bin/env bash
# Source on Great Lakes; reuses the existing CUDA 11.6 / PyTorch 1.13.1 environment.
module load cuda/11.6.2
source /sw/pkgs/arc/python3.11-anaconda/2024.02-1/etc/profile.d/conda.sh
conda activate deformable_gaussian_env
eecs542_python_lib="$(python -c 'import sys; print("python%d.%d" % sys.version_info[:2])')"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/$eecs542_python_lib/site-packages/torch/lib:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
unset eecs542_python_lib

# Optional tested overlay built without modifying this Conda environment.
if [[ "${EECS542_IGNORE_RASTERIZER_OVERLAY:-0}" != 1 ]]; then
    eecs542_overlay_config="${SCRATCH:-/scratch/cse584w26_class_root/cse584w26_class/$USER}/eecs542/config/rasterizer-d3g.sh"
    if [[ -r "$eecs542_overlay_config" ]]; then source "$eecs542_overlay_config"; fi
    unset eecs542_overlay_config
fi
