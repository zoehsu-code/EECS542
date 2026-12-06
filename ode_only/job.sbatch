#!/usr/bin/env bash
#SBATCH --job-name=d3g-position-ode
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
set -eo pipefail
project="$1"; activation="$2"; data="$3"; root="$4"; mode="$5"
source "$activation"
cd "$project"
export D3G_POSITION_MODE="$mode" D3G_INITIAL_CONDITION="${D3G_INITIAL_CONDITION:-learned}"
export D3G_ODE_INTERVALS="${D3G_ODE_INTERVALS:-8}"
if [[ "$mode" == ode_fm ]]; then
    export D3G_FM_TEACHER="$root/ode" D3G_FM_TEACHER_ITERATION=30000 D3G_FM_START=30000
fi
model="$root/$mode"
mkdir "$model"
python - "$model" "$project" <<'PY'
import json,os,subprocess,sys
from pathlib import Path
(Path(sys.argv[1])/'experiment.json').write_text(json.dumps({
 'project_commit':subprocess.check_output(['git','-C',sys.argv[2],'rev-parse','HEAD'],text=True).strip(),
 'upstream_commit':'ac423728df780ee57a82025a6d7c4c7312fdf9bb',
 'environment':{k:v for k,v in os.environ.items() if k.startswith('D3G_')},
 'iterations':40000, 'seed':'upstream safe_state(0)',
 'native_training_loop':True, 'teacher_fork_or_optimizer_reset':False},indent=2)+'\n')
PY
# Original D3G parser/defaults: do not override density, reset, LR, save/test schedule.
python train.py -s "$data" -m "$model" --eval --is_blender -r 1 --iterations 40000
python render.py -m "$model" --iteration 40000 --skip_train --mode render
python metrics.py -m "$model"
# Upstream metrics.py catches exceptions; explicitly verify the resulting file.
python - "$model" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])/'results.json'
r=json.loads(p.read_text())
if not r or not all(all(k in row for k in ['PSNR','SSIM','LPIPS']) for row in r.values()):
 raise RuntimeError('Native metric computation did not complete')
print('Native metrics:',r)
PY
python ode_only/fixed_video.py --model "$model" --iteration 40000
