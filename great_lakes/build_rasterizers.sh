#!/usr/bin/env bash
# Build pinned rasterizers into isolated Scratch overlays, leaving Conda packages intact.
set -eo pipefail
script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
if [[ "${1:-}" != --worker ]]; then
    project="$(cd "$(dirname "$script")/.." && pwd)"
    export SCRATCH="${EECS542_SCRATCH:-/scratch/cse584w26_class_root/cse584w26_class/$USER}"
    export ACCOUNT="${EECS542_ACCOUNT:-cse584w26_class}"
    work="$SCRATCH/eecs542"
    [[ -w "$SCRATCH" ]] || { echo "Scratch not writable: $SCRATCH" >&2; exit 1; }
    [[ -r "$work/config/environments.sh" ]] || { echo 'Run the smoke launcher once to save environment paths.' >&2; exit 1; }
    source "$work/config/environments.sh"
    export D3G_CHECKOUT RM_CHECKOUT ENV_SCRIPT RM_ENV_SCRIPT
    pin=d595eacabe86334988cd4273e0aaa07858b5ad2e
    for checkout in "$D3G_CHECKOUT" "$RM_CHECKOUT"; do
        actual="$(git -C "$checkout" ls-tree HEAD submodules/depth-diff-gaussian-rasterization | awk '{print $3}')"
        [[ "$actual" == "$pin" ]] || { echo "Unexpected rasterizer pin in $checkout: $actual" >&2; exit 1; }
    done
    mkdir -p "$work/extensions" "$work/logs"
    build="$(mktemp -d "$work/extensions/build_XXXXXXXX")"
    # Download on the login node; compilation happens only in the GPU job.
    git clone https://github.com/ingra14m/diff-gaussian-rasterization-extentions "$build/source"
    git -C "$build/source" checkout --detach "$pin"
    git -C "$build/source" submodule update --init --recursive
    cp "$script" "$build/build.sbatch"
    printf 'Build directory: %s\nBuild logs: %s/logs/build-rasterizers-JOBID.log\n' "$build" "$work"
    sbatch --wait --account="$ACCOUNT" --partition="${EECS542_PARTITION:-spgpu}" \
        --gres="${EECS542_GRES:-gpu:a40:1}" --cpus-per-task=4 --mem=32G \
        --time=01:00:00 --job-name=eecs542-build \
        --output="$work/logs/build-rasterizers-%j.log" \
        "$build/build.sbatch" --worker "$build" "$project"
    echo 'Both isolated rasterizers passed GPU checks. Pull the latest code, then retry smoke.'
    exit 0
fi
build="$2"; project="$3"
export PYTHONUNBUFFERED=1
export MAX_JOBS=4
# Compile for V100, A100 and A40 rather than relying on the build node alone.
export TORCH_CUDA_ARCH_LIST='7.0;8.0;8.6'
for method in d3g rematching; do
    (
        # Do not load a previous overlay while building its replacement.
        export EECS542_IGNORE_RASTERIZER_OVERLAY=1
        if [[ "$method" == d3g ]]; then source "$ENV_SCRIPT"; checkout="$D3G_CHECKOUT";
        else source "$RM_ENV_SCRIPT"; checkout="$RM_CHECKOUT"; fi
        cp -a "$build/source" "$build/source-$method"
        overlay="$build/$method/python"
        mkdir -p "$overlay"
        python -m pip install --no-deps --no-build-isolation \
            --target "$overlay" "$build/source-$method"
        export PYTHONPATH="$overlay${PYTHONPATH:+:$PYTHONPATH}"
        cd "$project"
        python -u flow_matched/check_cuda.py "$checkout"
        # Activate only after this environment's actual GPU test succeeds.
        activation="$SCRATCH/eecs542/config/rasterizer-$method.sh"
        (umask 077; printf 'export PYTHONPATH=%q"${PYTHONPATH:+:$PYTHONPATH}"\n' "$overlay" > "$activation")
        echo "Validated $method overlay: $overlay"
    )
done
