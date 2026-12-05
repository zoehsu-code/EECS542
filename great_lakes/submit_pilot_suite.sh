#!/usr/bin/env bash
# Submit all four agreed synthetic motions, each with its own teacher and M1-M4.
set -euo pipefail
if [[ $# -lt 5 || $# -gt 7 ]]; then
    echo 'Usage: bash great_lakes/submit_pilot_suite.sh ACCOUNT D3G_CHECKOUT RM_CHECKOUT ENV_SCRIPT RUN_ROOT [BASE_ITER] [FINAL_ITER]' >&2
    exit 2
fi
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
account="$1"; d3g="$2"; rm="$3"; environment="$4"; destination="$5"
base="${6:-8000}"; final="${7:-10000}"; warmup="${WARMUP:-3000}"
[[ "$base" =~ ^[0-9]+$ && "$final" =~ ^[0-9]+$ && "$warmup" =~ ^[0-9]+$ ]]
(( 0 <= warmup && warmup < base && base < final ))
[[ -r "$d3g/train.py" && -r "$rm/rematching/arguments.conf" && -r "$environment" ]]
command -v sbatch >/dev/null
mkdir -p "$destination"
suite="$(mktemp -d "$(cd "$destination" && pwd)/pilot_suite_XXXXXXXX")"
mkdir "$suite/datasets"
printf 'Suite directory: %s\n' "$suite"
printf 'motion\trun_directory\n' > "$suite/runs.tsv"
# Save the complete planned scope before submitting any work.
(
    set +u
    source "$environment"
    python - "$suite" "$base" "$final" "$warmup" <<'PY'
import json, sys
from pathlib import Path
suite = Path(sys.argv[1])
(suite / 'suite.json').write_text(json.dumps({
    'motions': ['rotation', 'translation', 'oscillation', 'curved'],
    'frequency': 1.0, 'amplitude': 0.22, 'frames_per_sequence': 60, 'seed': 0,
    'methods': ['m1', 'm2', 'm3', 'm4'], 'teacher_per_motion': True,
    'teacher_iterations': int(sys.argv[2]), 'final_iterations': int(sys.argv[3]),
    'warmup': int(sys.argv[4]), 'solver_steps': [1, 2, 5, 10, 20, 50],
    'status': 'submission_plan_not_results'
}, indent=2) + '\n')
PY
)
for motion in rotation translation oscillation curved; do
    dataset="$suite/datasets/$motion"
    (
        set +u
        source "$environment"
        python "$project/experiments/generate_spotted_sphere.py" "$dataset" \
            --motion "$motion" --frequency 1 --amplitude 0.22 --frames 60
    )
    case_root="$suite/$motion"
    mkdir "$case_root"
    printf '\nMotion: %s\n' "$motion"
    # Failures stop further submissions; keep each partial submission log/jobs.tsv.
    bash "$project/great_lakes/submit_flow.sh" "$account" "$d3g" "$rm" \
        "$environment" "$dataset" "$case_root" "$base" "$final" | tee "$case_root/submission.txt"
    run="$(awk '/^Run directory: / {print $3; exit}' "$case_root/submission.txt")"
    [[ -n "$run" && -r "$run/jobs.tsv" ]]
    printf '%s\t%s\n' "$motion" "$run" >> "$suite/runs.tsv"
done
printf '\nSubmitted four motion sequences, each with five stages (20 jobs).\n'
printf 'Suite index: %s/runs.tsv\n' "$suite"
printf 'Jobs are queued, not completed. Compare results only after their evaluations finish.\n'
