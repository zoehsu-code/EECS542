#!/usr/bin/env bash
# Only a Hook ODE teacher and the controlled M3/M4 continuation branches.
set -eo pipefail
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="${EECS542_SCRATCH:-/scratch/cse584w26_class_root/cse584w26_class/$USER}/eecs542"
source "$work/config/environments.sh"
dataset="${1:-/home/$USER/Deformable-3D-Gaussians/data/hook}"
[[ -r "$dataset/transforms_train.json" && -r "$dataset/transforms_test.json" ]] || {
    echo "Hook train/test files not found: $dataset" >&2; exit 1;
}
[[ -r "$D3G_CHECKOUT/train.py" && -r "$ENV_SCRIPT" ]] || exit 1
command -v sbatch >/dev/null
mkdir -p "$work/code" "$work/logs" "$work/runs/hook"
snapshot="$(mktemp -d "$work/code/hook_ode_XXXXXXXX")"
git clone --no-hardlinks "$project" "$snapshot"
git -C "$snapshot" checkout --detach "$(git -C "$project" rev-parse HEAD)"
export ODE_ONLY=1 ODE_TWO_JOBS=1 WARMUP=3000 EVAL_SPLIT=test SOLVER_SWEEP=1
export FLOW_TIME_LIMIT="${HOOK_TIME_LIMIT:-08:00:00}"
unset SHAPE_OF_MOTION
log="$work/logs/hook-ode-$(date +%Y%m%d-%H%M%S).txt"
# The unused ReMatching path is the same existing directory; no RM environment is needed.
bash "$snapshot/great_lakes/submit_flow.sh" "${EECS542_ACCOUNT:-cse584w26_class}" \
    "$D3G_CHECKOUT" "$D3G_CHECKOUT" "$ENV_SCRIPT" "$dataset" "$work/runs/hook" 30000 40000 | tee "$log"
cp "$log" "$work/logs/latest-hook-ode.txt"
printf 'Submission log: %s\nTwo jobs: teacher+M3, then M4. No new baseline or smoke jobs.\n' "$log"
