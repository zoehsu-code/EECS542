#!/usr/bin/env bash
# New experiment only: D3G's original shared PE backbone predicts ODE velocity.
set -eo pipefail
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ODE_VELOCITY_ARCH=d3g_shared ODE_WIDTH=256
printf 'New Hook architecture: D3G shared D=8/W=256 positional/time encoding.\n'
printf 'Teacher must be retrained; old compact checkpoints are retained.\n'
bash "$project/great_lakes/submit_hook_ode.sh" "$@"
