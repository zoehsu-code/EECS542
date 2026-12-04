#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 || $# -gt 6 ]]; then
    echo "Usage: bash great_lakes/submit.sh ACCOUNT D3G_CHECKOUT ENV_SCRIPT RUN_ROOT [ITERATIONS] [LOSS_START]" >&2
    exit 2
fi
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
checkout="$(cd "$2" && pwd)"
environment="$(cd "$(dirname "$3")" && pwd)/$(basename "$3")"
[[ -r "$environment" ]]
mkdir -p "$4"
run_root="$(cd "$4" && pwd)/sphere_$(date +%Y%m%d_%H%M%S)_$$"
mkdir "$run_root"

sbatch --account="$1" --output="$run_root/slurm-%A_%a.out" "$project/great_lakes/spot_array.sbatch" \
    "$project" "$checkout" "$environment" "$run_root" "${5:-5000}" "${6:-3500}"
printf 'Outputs: %s\n' "$run_root"
