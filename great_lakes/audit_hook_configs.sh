#!/usr/bin/env bash
# Read-only CPU audit; no Slurm submission or model/data changes.
set -eo pipefail
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="${EECS542_SCRATCH:-/scratch/cse584w26_class_root/cse584w26_class/$USER}/eecs542"
source "$work/config/environments.sh"
source "$ENV_SCRIPT"
run="${1:-$(awk '/^Run directory: / {print $3; exit}' "$work/logs/latest-hook-ode.txt")}"
extra=()
[[ ! -d "/home/$USER/Deformable-3D-Gaussians" ]] || extra+=(--extra-checkout "/home/$USER/Deformable-3D-Gaussians")
python "$project/flow_matched/audit_configs.py" "$D3G_CHECKOUT" "$RM_CHECKOUT" "$run" \
    "${extra[@]}" --output "$run/config-audit-$(date +%Y%m%d-%H%M%S).json"
