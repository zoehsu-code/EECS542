#!/usr/bin/env bash
# Run on a Great Lakes login node, using existing, built D3G/ReMatching environments.
set -eo pipefail
mode="${1:-smoke}"
case "$mode" in smoke|pilot) ;; *) echo 'Usage: bash submit_eecs542.sh [smoke|pilot]' >&2; exit 2;; esac
source_repo="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source_commit="$(git -C "$source_repo" rev-parse HEAD)"
export ACCOUNT="${EECS542_ACCOUNT:-cse584w26_class}"
export SCRATCH="${EECS542_SCRATCH:-/scratch/cse584w26_class_root/cse584w26_class/$USER}"
if [[ ! -d "$SCRATCH" || ! -w "$SCRATCH" ]]; then
    echo "Personal Scratch is missing or not writable: $SCRATCH" >&2; exit 1
fi
work="$SCRATCH/eecs542"
mkdir -p "$work/config" "$work/code" "$work/data" "$work/runs" "$work/logs"
config="$work/config/environments.sh"
if [[ -f "$config" ]]; then source "$config"; fi
if [[ -z "${D3G_CHECKOUT:-}" ]]; then read -r -p 'Absolute path to built, pinned D3G checkout: ' D3G_CHECKOUT; fi
if [[ -z "${RM_CHECKOUT:-}" ]]; then read -r -p 'Absolute path to built official ReMatching checkout: ' RM_CHECKOUT; fi
if [[ -z "${ENV_SCRIPT:-}" ]]; then read -r -p 'Absolute path to D3G environment activation .sh: ' ENV_SCRIPT; fi
if [[ -z "${RM_ENV_SCRIPT:-}" ]]; then
    read -r -p 'ReMatching environment activation .sh (Enter = same environment): ' RM_ENV_SCRIPT
    RM_ENV_SCRIPT="${RM_ENV_SCRIPT:-$ENV_SCRIPT}"
fi
for source_path in "$D3G_CHECKOUT" "$RM_CHECKOUT" "$ENV_SCRIPT" "$RM_ENV_SCRIPT"; do
    [[ "$source_path" == /* ]] || { echo "Use absolute paths: $source_path" >&2; exit 1; }
done
[[ -r "$D3G_CHECKOUT/train.py" && -r "$RM_CHECKOUT/train.py" && -r "$RM_CHECKOUT/rematching/arguments.conf" ]] || {
    echo 'Missing upstream training code/config. Build the upstream checkouts first.' >&2; exit 1;
}
[[ -r "$ENV_SCRIPT" && -r "$RM_ENV_SCRIPT" ]] || { echo 'Environment scripts missing.' >&2; exit 1; }
pin=ac423728df780ee57a82025a6d7c4c7312fdf9bb
[[ "$(git -C "$D3G_CHECKOUT" rev-parse HEAD)" == "$pin" ]] || {
    echo "D3G checkout must be pinned to $pin. Existing checkout was not modified." >&2; exit 1;
}
export D3G_CHECKOUT RM_CHECKOUT ENV_SCRIPT RM_ENV_SCRIPT
(umask 077; for variable in D3G_CHECKOUT RM_CHECKOUT ENV_SCRIPT RM_ENV_SCRIPT; do
    printf 'export %s=%q\n' "$variable" "${!variable}"
done > "$config")
# Require a successful smoke pipeline before spending the pilot training budget.
if [[ "$mode" == pilot ]]; then
    [[ -r "$work/logs/latest-smoke.txt" ]] || { echo 'Run smoke mode first.' >&2; exit 1; }
    smoke_root="$(awk '/^Run directory: / {print $3; exit}' "$work/logs/latest-smoke.txt")"
    for method in m1 m2 m3 m4; do
        [[ -s "$smoke_root/$method/evaluation/metrics.json" ]] || {
            echo "Smoke evaluation incomplete: $method. Check its Slurm log." >&2; exit 1;
        }
    done
    for method in m3 m4; do
        [[ -r "$smoke_root/$method/sweep/budgets.csv" ]] && \
        [[ "$(wc -l < "$smoke_root/$method/sweep/budgets.csv")" -eq 7 ]] || {
            echo "Smoke solver sweep incomplete: $method" >&2; exit 1;
        }
    done
fi
# Fresh immutable code snapshot, including removal of the superseded experiment.
project="$(mktemp -d "$work/code/run_XXXXXXXX")"
git clone --no-hardlinks --no-checkout "$source_repo" "$project"
git -C "$project" checkout --detach "$source_commit"
cd "$project"
# Environment variables override the repository's older 8-hour SBATCH directive.
# Great Lakes gpu currently has a 2-hour walltime limit per job.
export SBATCH_PARTITION=gpu
export SBATCH_TIMELIMIT=02:00:00
export ODE_WIDTH=64 ODE_INTERVALS=8 FM_WEIGHT=0.01
export EVAL_SPLIT=test SOLVER_SWEEP=1 EVAL_SOLVER=euler
export REFERENCE_STEPS=512 TIMING_REPEATS=3
unset SHAPE_OF_MOTION
preflight="$work/config/preflight.sbatch"
cat > "$preflight" <<'PREFLIGHT'
#!/usr/bin/env bash
set -eo pipefail
cd "$1"
# Each environment runs in its own subshell; compiled extensions must be built already.
for method in d3g rematching; do
    (
        if [[ "$method" == d3g ]]; then source "$ENV_SCRIPT"; checkout="$D3G_CHECKOUT";
        else source "$RM_ENV_SCRIPT"; checkout="$RM_CHECKOUT"; fi
        python - "$checkout" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import numpy, PIL, torch, torchvision, lpips
import gaussian_renderer
from scene import DeformModel, GaussianModel
assert torch.cuda.is_available(), 'CUDA unavailable in allocated GPU job'
x = torch.ones(8, device='cuda')
assert x.sum().item() == 8
print('GPU:', torch.cuda.get_device_name(0), 'PyTorch:', torch.__version__)
# Warm/cache standard evaluation weights before any training jobs are queued.
lpips.LPIPS(net='vgg').cuda().eval()
print('Upstream imports, CUDA and LPIPS weights ready:', sys.argv[1])
PY
    )
done
source "$ENV_SCRIPT"
python flow_matched/check.py
python -m unittest discover -s tests -v
PREFLIGHT
printf '\nGPU preflight: waits for queue/start/completion; no training on login node.\n'
sbatch --wait --account="$ACCOUNT" --partition=gpu --gres=gpu:1 \
    --cpus-per-task=4 --mem=32G --time=00:20:00 --job-name=eecs542-check \
    --output="$work/logs/preflight-%j.log" "$preflight" "$project"
# Use a fresh dataset per submission to avoid concurrent modification.
data="$(mktemp -d "$work/data/sphere_XXXXXXXX")"
# The generator requires a destination that does not yet exist.
data="$data/scene"
(source "$ENV_SCRIPT"; python experiments/generate_spotted_sphere.py "$data" --motion rotation --frames 60)
if [[ "$mode" == smoke ]]; then
    export WARMUP=5
    base_iterations=10; final_iterations=12
else
    export WARMUP=3000
    base_iterations=5000; final_iterations=6000
fi
log="$work/logs/${mode}-$(date +%Y%m%d-%H%M%S).txt"
bash great_lakes/submit_flow.sh "$ACCOUNT" "$D3G_CHECKOUT" "$RM_CHECKOUT" \
    "$ENV_SCRIPT" "$data" "$work/runs" "$base_iterations" "$final_iterations" | tee "$log"
cp "$log" "$work/logs/latest-$mode.txt"
printf '\nSubmission recorded in: %s\n' "$log"
printf 'Monitor: squeue -u %s\n' "$USER"
printf 'Per-job logs, models, predictions, evaluations and sweeps are under the printed run directory.\n'
printf 'Smoke verifies plumbing only. Pilot is a 5000/6000-iteration initial experiment, not a converged result.\n'
