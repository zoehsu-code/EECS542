#!/usr/bin/env bash
# One environment and one pair of compiled extensions for M1, M2, teacher, M3, M4.
module load cuda/11.6.2
source /sw/pkgs/arc/python3.11-anaconda/2024.02-1/etc/profile.d/conda.sh
export SCRATCH="${EECS542_SCRATCH:-${SCRATCH:-/scratch/cse584w26_class_root/cse584w26_class/$USER}}"
conda activate "$SCRATCH/eecs542/envs/eecs542"
# Prevent old user packages or separate rasterizer overlays from masking this environment.
export PYTHONNOUSERSITE=1
unset PYTHONPATH
export TORCH_HOME="$SCRATCH/eecs542/cache/torch"
eecs542_python_lib="$(python -c 'import sys; print("python%d.%d" % sys.version_info[:2])')"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/$eecs542_python_lib/site-packages/torch/lib:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
unset eecs542_python_lib
