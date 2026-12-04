#!/usr/bin/env bash
# Install a separate shared environment, then compile/validate extensions on a GPU.
set -eo pipefail
if [[ "${1:-}" == --worker ]]; then
    build="$2"; project="$3"
    source "$project/great_lakes/unified_env.sh"
    export PYTHONUNBUFFERED=1 MAX_JOBS=4
    export TORCH_CUDA_ARCH_LIST='7.0;8.0;8.6'
    python -m pip install --no-deps --no-build-isolation "$build/simple-knn" "$build/rasterizer"
    # Separate processes avoid cross-imports between upstream repositories.
    python -u "$project/flow_matched/check_cuda.py" "$D3G_CHECKOUT"
    python -u "$project/flow_matched/check_cuda.py" "$RM_CHECKOUT"
    cd "$project"
    python -m unittest discover -s tests -v
    python flow_matched/check.py
    python -m pip freeze > "$build/packages.txt"
    # Publish shared activation only after BOTH renderers and core tests pass.
    config="$SCRATCH/eecs542/config/environments.sh"
    (umask 077
     printf 'export D3G_CHECKOUT=%q\nexport RM_CHECKOUT=%q\n' "$D3G_CHECKOUT" "$RM_CHECKOUT"
     printf 'export ENV_SCRIPT=%q\nexport RM_ENV_SCRIPT=%q\n' \
        "$project/great_lakes/unified_env.sh" "$project/great_lakes/unified_env.sh"
    ) > "$build/environments.sh"
    cp "$build/environments.sh" "$config"
    touch "$CONDA_PREFIX/.eecs542-validated"
    echo "Shared environment passed both upstream GPU checks: $CONDA_PREFIX"
    exit 0
fi
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SCRATCH="${EECS542_SCRATCH:-/scratch/cse584w26_class_root/cse584w26_class/$USER}"
export ACCOUNT="${EECS542_ACCOUNT:-cse584w26_class}"
[[ -d "$SCRATCH" && -w "$SCRATCH" ]] || { echo "Scratch not writable: $SCRATCH" >&2; exit 1; }
work="$SCRATCH/eecs542"
mkdir -p "$work/config" "$work/envs" "$work/cache/conda" "$work/cache/pip" "$work/cache/torch" "$work/extensions" "$work/logs"
if [[ -r "$work/config/environments.sh" ]]; then source "$work/config/environments.sh"; fi
export D3G_CHECKOUT="${D3G_CHECKOUT:-/home/$USER/Deformable-3D-Gaussians-sphere}"
export RM_CHECKOUT="${RM_CHECKOUT:-/home/$USER/ReMatchingDynamicReconstructionFlow}"
[[ "$(git -C "$D3G_CHECKOUT" rev-parse HEAD)" == ac423728df780ee57a82025a6d7c4c7312fdf9bb ]] || {
    echo 'D3G checkout is not the pinned experiment version.' >&2; exit 1;
}
for checkout in "$D3G_CHECKOUT" "$RM_CHECKOUT"; do
    [[ "$(git -C "$checkout" ls-tree HEAD submodules/depth-diff-gaussian-rasterization | awk '{print $3}')" == d595eacabe86334988cd4273e0aaa07858b5ad2e ]] || {
        echo "Unexpected rasterizer pin in $checkout" >&2; exit 1;
    }
done
export CONDA_PKGS_DIRS="$work/cache/conda" PIP_CACHE_DIR="$work/cache/pip"
export PIP_DISABLE_PIP_VERSION_CHECK=1
source /sw/pkgs/arc/python3.11-anaconda/2024.02-1/etc/profile.d/conda.sh
prefix="$work/envs/eecs542"
if [[ ! -d "$prefix" ]]; then
    conda create --yes --prefix "$prefix" python=3.9 pip
    touch "$prefix/.eecs542-created"
elif [[ ! -f "$prefix/.eecs542-created" ]]; then
    echo "Existing environment was not created by this script; leaving it untouched: $prefix" >&2
    exit 1
fi
if [[ -f "$prefix/.eecs542-validated" ]]; then
    echo "Shared environment already validated: $prefix"
    echo 'Use bash submit_eecs542.sh smoke.'
    exit 0
fi
source "$project/great_lakes/unified_env.sh"
python -m pip install 'pip==24.0' 'setuptools==68.2.2' 'wheel==0.41.3'
python -m pip install 'torch==1.13.1+cu116' 'torchvision==0.14.1+cu116' \
    --extra-index-url https://download.pytorch.org/whl/cu116
python -m pip install -r "$project/great_lakes/requirements-unified.txt"
python -m pip check
# Download/cache VGG weights on the login node before the offline GPU build.
python -c 'import lpips; lpips.LPIPS(net="vgg").eval()'
build="$(mktemp -d "$work/extensions/unified_XXXXXXXX")"
git clone https://github.com/ingra14m/diff-gaussian-rasterization-extentions "$build/rasterizer"
git -C "$build/rasterizer" checkout --detach d595eacabe86334988cd4273e0aaa07858b5ad2e
git -C "$build/rasterizer" submodule update --init --recursive
# Prefer the exact existing KNN git object, without copying stale build artifacts.
mkdir "$build/simple-knn"
knn="$D3G_CHECKOUT/submodules/simple-knn"
if [[ -d "$knn" ]] && [[ "$(git -C "$knn" rev-parse HEAD)" == 44f764299fa305faf6ec5ebd99939e0508331503 ]]; then
    git -C "$knn" archive 44f764299fa305faf6ec5ebd99939e0508331503 | tar -x -C "$build/simple-knn"
else
    git clone https://gitlab.inria.fr/bkerbl/simple-knn.git "$build/knn-git"
    git -C "$build/knn-git" archive 44f764299fa305faf6ec5ebd99939e0508331503 | tar -x -C "$build/simple-knn"
fi
cp "$project/great_lakes/setup_unified_env.sh" "$build/setup.sbatch"
# Snapshot validation code and activation script, so pending jobs use this revision.
git clone --no-hardlinks --no-checkout "$project" "$build/project"
git -C "$build/project" checkout --detach "$(git -C "$project" rev-parse HEAD)"
printf '\nGPU build log: %s/logs/setup-unified-JOBID.log\n' "$work"
sbatch --wait --account="$ACCOUNT" --partition="${EECS542_PARTITION:-spgpu}" \
    --gres="${EECS542_GRES:-gpu:a40:1}" --cpus-per-task=4 --mem=32G \
    --time=01:00:00 --job-name=eecs542-env --output="$work/logs/setup-unified-%j.log" \
    "$build/setup.sbatch" --worker "$build" "$build/project"
echo 'All four methods now use the same validated environment and rasterizer.'
echo 'Next: bash submit_eecs542.sh smoke'
