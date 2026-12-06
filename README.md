# EECS 542 · Neural ODE and Local Flow Matching

This repository implements the four-method comparison below. Train all methods
on RGB reconstruction, then evaluate held-out reconstruction, motion fidelity,
temporal trajectory accuracy and numerical integration efficiency. Local FM
endpoints come exclusively from a frozen M3 teacher. Ground-truth motion is
reserved for independent evaluation.

Run commands from the repository root. GPU training and rendering require
Great Lakes or another CUDA machine; CPU tests validate the core components.

## Correction for motion metrics exported before `direct_attributes_v2`

The pinned D3G and ReMatching Python renderers ignore `override_color`. Earlier
coordinate exports therefore rendered learned RGB instead of 3D attributes,
producing constant tracks and identical displacement/velocity errors across
methods. **Those historical motion metrics are invalid.** RGB reconstruction,
training checkpoints, solver NFE, timings and integration errors are unaffected.
The corrected exporter passes signed coordinates directly to the same installed
rasterizer; it does not change training, datasets or the RGB renderer.

For an already completed four-motion pilot, pull this branch and submit only
motion re-evaluation (no retraining, RGB rerender, or dense RK4 recomputation):

```bash
git pull --ff-only origin feature/local-fm-evaluation
bash great_lakes/reevaluate_motion.sh
# Or specify a particular pilot_suite directory as the first argument.
```

This queues one A40 job using existing environment configuration and all 16
trained models. All six Euler budgets must already be complete. The script
retains original outputs and writes each model's corrected tracks/metrics to
`motion_fix_v2/`, corrected budget tables to `motion_fix_v2/budgets.csv`, and the
combined table to `SUITE/motion_fix_v2_summary/metrics.csv`. Its log is
`SUITE/motion-fix-JOBID.log`. Summarization prefers corrected metrics when
available. Verify `motion_export_version=direct_attributes_v2` before using
motion results. Correction directories must not already exist; partial failures
are preserved for inspection, rather than overwritten. GPU execution of the
correction must be verified on Great Lakes; local tests cover the explicit
attribute API and regression against an ignored RGB override.

| ID | Training | Implementation |
| --- | --- | --- |
| M1 | D3G RGB objective | Pinned upstream D3G |
| M2 | RGB plus ReMatching | Official NVIDIA checkout and its selected HOCON file |
| M3 | RGB objective with physical-time Neural ODE | Upstream renderer and rotation/scale heads, new velocity MLP for centers |
| M4 | Same M3 plus Local FM | Frozen M3 endpoints and secant-velocity matching at sampled physical times |

M3 and M4 restore the same teacher checkpoint, including Gaussian state, velocity and rotation/scale weights, and both optimizers. Densification and pruning are disabled in both fine-tuning branches. Pseudo-targets are computed on demand from the frozen teacher and a cloned set of canonical centers using only adjacent distinct training timestamps. True sphere tracks and iPhone keypoints are only read by inference/evaluation. RK2 midpoint integration uses a shared physical-time grid with a partial terminal step, on timestamps in [0,1]. Velocity MLP width 64 and eight integration intervals are starting points for the GPU pilot. M3 and M4 share the same architecture and integration settings. The upstream D3G checkpoint cannot serve as the M3 teacher.

## One shared environment for M1–M4 (recommended)

All four methods can use one identical software environment and one identical
rasterizer build. The official repositories inspected here share rasterizer pin
`d595eacabe86334988cd4273e0aaa07858b5ad2e`. The shared setup uses Python 3.9,
PyTorch 1.13.1+cu116, torchvision 0.14.1+cu116, CUDA toolkit 11.6.2, pinned
shared dependencies, and simple-knn pin `44f764299fa305faf6ec5ebd99939e0508331503`.
The new environment lives at `$SCRATCH/eecs542/envs/eecs542`. Existing Conda
environments are not changed or used as package overlays by this setup.

From the updated cloned repository on a login node:

```bash
bash great_lakes/setup_unified_env.sh
# Only after setup reports successful GPU validation:
bash submit_eecs542.sh smoke
```

Python packages and extension sources are downloaded on the login node. Both
CUDA extensions are compiled once in an A40 GPU job, with architectures 7.0,
8.0 and 8.6. Separate validation processes test the D3G and ReMatching checkouts
using the SAME environment and SAME compiled packages, then run CPU regression
checks. Successful setup writes BOTH `ENV_SCRIPT` and `RM_ENV_SCRIPT` to the same
`great_lakes/unified_env.sh` inside a frozen code snapshot. Future smoke/pilot
submissions use that saved configuration automatically.

Conda/Pip/VGG caches are placed under `$SCRATCH/eecs542/cache/`. Setup logs are
`$SCRATCH/eecs542/logs/setup-unified-JOBID.log`; the build directory archives
`packages.txt` with the installed versions. Setup aborts instead of overwriting
an unrelated existing environment at the target path. A failed setup can be
retried if the prefix was created by this script. CUDA build compatibility and
end-to-end training still require actual remote execution; these installation
commands have not been run on the user's Great Lakes account by the assistant.

## Clone and submit on Great Lakes

This launcher uses the existing CSE584 account and your personal Scratch directory.
Clone on a Great Lakes login node, then run the small end-to-end smoke pipeline:

```bash
git clone --branch feature/local-fm-evaluation https://github.com/zoehsu-code/EECS542.git
cd EECS542
bash great_lakes/setup_unified_env.sh
bash submit_eecs542.sh smoke
```

The shared setup installs a new environment, builds both CUDA extensions once,
and saves one activation script for all methods only after validation. It uses
the known upstream paths below (or the saved checkout paths). If you skip this
setup, the launcher asks for absolute paths to your **already built** pinned D3G and official
ReMatching checkouts and the shell scripts that activate their CUDA environments.
Press Enter at the ReMatching environment prompt only if it shares the D3G environment.
It saves these paths in `$SCRATCH/eecs542/config/environments.sh`. It does not install
or compile upstream dependencies. Missing code, an incorrect D3G revision or failed
GPU preflight stops the submission. The preflight waits for a GPU allocation and
executes simple-knn and rasterizer forward/backward kernels, and checks LPIPS weights and CPU regression tests.

After the smoke jobs finish successfully, launch the four-motion 8000/10000-iteration pilot:

```bash
bash submit_eecs542.sh pilot
squeue -u "$USER"
```

Pilot mode first checks that all four smoke evaluations and both six-budget sweeps
are complete. Smoke uses warmup/base/final iterations 5/10/12 and is a pipeline
check, not a model-quality experiment. Pilot now generates rotation, translation,
oscillation and curved motion, with one independent five-stage experiment per
motion (20 training-stage jobs total, no repeated smoke or GPU preflight). A teacher is
trained separately for each motion. Each sequence uses 60 frames, seed 0 and the
same split scheme; oscillation and circular translation use one cycle per sequence.
The new multi-motion orchestration has been tested with simulated Slurm submission,
not run on Great Lakes by the assistant.

By default the account is `cse584w26_class` and the personal Scratch directory is
`/scratch/cse584w26_class_root/cse584w26_class/$USER`. That directory must already
exist and be writable. To use another assigned account and location, explicitly
set `EECS542_ACCOUNT` and `EECS542_SCRATCH` before invoking the launcher.

The launcher creates fresh datasets, run directories, logs and immutable code
snapshots under `$SCRATCH/eecs542/{data,runs,logs,code,config}`. It copies the cloned
repository's current **committed** version into the snapshot; local uncommitted
edits are not included. Submission output prints the exact run directory and job
IDs. Jobs use the `spgpu` partition and explicitly request `gpu:a40:1` for both
preflight and training. Smoke jobs request 30 minutes each; pilot jobs request
three hours each. Pilot reuses the successful smoke outputs and the validated
unified environment marker; it does not queue another GPU preflight.
`EECS542_PARTITION`, `EECS542_GRES` and `EECS542_WALLTIME`
allow explicit overrides; the selected GPU must be supported by the compiled
CUDA extensions in both environments. Pilot runtime remains to be
measured; a job reaching its limit will stop. Do not treat submission as completion.

## Confirmed batch: four motions, one seed, 10000 iterations

The agreed batch contains exactly four synthetic motions × one seed × five
training stages = 20 jobs. It does not include Hook, DyCheck, extra frequencies
or seed repeats. Each case uses a separately trained M3 teacher at iteration
8000; M1/M2 reach 10000, and M3/M4 continue from the same case's teacher to
10000. Warmup remains 3000. The FM continuation budget is therefore 2000 steps.
Every final method gets image/motion evaluation, and M3/M4 get all six solver
budgets automatically; these inference budgets do not retrain the models.

```bash
git pull --ff-only origin feature/local-fm-evaluation
bash submit_eecs542.sh pilot
```

This command reuses completed smoke output and the unified environment validation
marker, with no new smoke or GPU preflight job. An absent marker or incomplete
smoke fails before training submission. Already submitted older runs are not
cancelled or changed, so check the queue before submitting this batch again.
One seed provides a first comparison, without a claim about seed-to-seed variance.

## Four-motion pilot outputs

The pilot prints `Suite directory:` and creates a fresh directory such as:

```text
$SCRATCH/eecs542/runs/pilot_suite_XXXXXXXX/
├── suite.json                 # planned motions, training budgets and solver steps
├── runs.tsv                   # motion → actual run directory
├── datasets/
│   ├── rotation/
│   ├── translation/
│   ├── oscillation/
│   └── curved/
├── rotation/flow_XXXXXXXX/     # m1, m2, teacher, m3, m4 and jobs.tsv
├── translation/flow_XXXXXXXX/
├── oscillation/flow_XXXXXXXX/
└── curved/flow_XXXXXXXX/
```

Rotation is self-rotation around the fixed sphere center. Translation moves the
center along a straight line. Oscillation moves the center back and forth.
Curved motion moves the center around a circle in the XY plane without self-rotation.
Every case runs the same reconstruction/motion evaluation and both ODE solver
sweeps. Models and GT remain separate across cases. Each case has a `submission.txt`
log; `runs.tsv` preserves all fully submitted cases if a later submission fails.
A failed submission stops further cases and does not automatically retry or
cancel jobs already submitted; inspect their individual `jobs.tsv` files first.
Existing single-sequence runs are never overwritten or automatically cancelled.

After all jobs have completed, summarize all four cases (run from the repository
root in the shared environment):

```bash
ROOT=/scratch/cse584w26_class_root/cse584w26_class/$USER/eecs542
SUITE=$(awk '/^Suite directory: / {print $3; exit}' "$ROOT/logs/latest-pilot.txt")
source great_lakes/unified_env.sh
mapfile -t RUNS < <(tail -n +2 "$SUITE/runs.tsv" | cut -f2)
python flow_matched/summarize.py "${RUNS[@]}" --output "$SUITE/tables" --plots
```

Each method retains its own evaluation files; each M3/M4 has `sweep/budgets.csv`.
The suite remains a one-seed pilot, not a claim of convergence or statistical
significance. Older single-rotation pilot commands submitted before this change
continue their original scope; pulling new code does not modify queued jobs.

## Alternative: existing separate Great Lakes environments

The Python 3.7.16 / PyTorch 1.13.1+cu116 environments reported for this setup
can be checked before considering an upgrade. The code uses checkpoint APIs
already present in PyTorch 1.13.1. Core tests passed locally with PyTorch 1.13.1
on Python 3.9, and source syntax was checked against Python 3.7. Actual Python
3.7 execution and CUDA extensions still require the remote preflight; they have
not been verified locally.

The supplied activation scripts reuse `deformable_gaussian_env` for D3G and
`rematching` for official M2, loading CUDA 11.6.2 and the known Great Lakes Conda
installation. They derive the Torch library directory from the active Python
version. From the cloned repository root, use:

```bash
export D3G_CHECKOUT=/home/xvming/Deformable-3D-Gaussians-sphere
export RM_CHECKOUT=/home/xvming/ReMatchingDynamicReconstructionFlow
export ENV_SCRIPT="$PWD/great_lakes/d3g_env.sh"
export RM_ENV_SCRIPT="$PWD/great_lakes/rematching_env.sh"
bash submit_eecs542.sh smoke
```

These existing environments must contain compatible torchvision, NumPy, Pillow
(with `Image.Resampling`, version 9.1+), LPIPS and upstream dependencies. The
launcher does not upgrade or rebuild them. GPU preflight executes simple-knn
and a 32-Gaussian rasterizer forward/backward pass in each environment before
submitting training. Import success alone does not establish GPU compatibility.
A `cudaErrorNoKernelImageForDevice` error means that a compiled extension cannot
execute on the allocated GPU architecture. An A40 allocation may reuse the old
builds; if it fails too, rebuild the extensions for the selected architecture in
a separate environment. The new GPU preflight itself still needs remote execution.

## Dataset coverage and current submission scope

| Data | Available evaluation | Included by the one-command launcher? |
| --- | --- | --- |
| Generated spotted sphere, rotation | RGB plus four fixed-ID metric 3D landmarks per frame | Yes: smoke and pilot |
| Generated sphere, translation | Same metrics | Yes: pilot |
| Generated sphere, oscillation | Same metrics; configurable frequency | Yes: pilot at frequency 1 |
| Generated sphere, curved motion | Same metrics; configurable frequency | Yes: pilot at frequency 1 |
| Existing Hook scene | Held-out RGB; GT 3D motion only if separately supplied in the expected format | Not downloaded or submitted by the launcher; use the standalone workflow |
| Preprocessed DyCheck/iPhone scene | Separate official RGB/keypoint evaluator | Adapter only; requires external preprocessed files, Shape of Motion checkout and GPU verification |

The default generated sequence contains 60 RGB images at 256×256: 21 train,
20 validation and 19 test frames. Timestamps 0 and 1 are in training; intermediate
frames are interleaved across the splits. `landmarks.json` contains the true 3D
positions and visibility of red/blue/green/orange spots. These annotations never
supply FM endpoints. The camera is fixed, and the four landmark tracks are sparse,
not dense scene motion; single-view geometry and reference-binding ambiguity
limit what this experiment alone can establish. No full D-NeRF or DyCheck dataset
is bundled in this repository. The launcher generates sphere data locally.

The current pilot plans all four motion types with one seed each. Additional
frequencies, repeated seeds, Hook and DyCheck are not automatically included.
Use the generator plus standalone submitter for additional frequencies or an
existing Hook scene. Submission plans are not completed benchmark results.

## Great Lakes

Use a CUDA environment with PyTorch 1.13.1 or newer, torchvision, NumPy, Pillow, LPIPS, upstream D3G Python dependencies and its compiled rasterizer and nearest-neighbor extensions. The official M2 checkout also requires its upstream dependencies including PyHOCON. Use `RM_ENV_SCRIPT` if that checkout uses a separate tested environment. LPIPS VGG weights must be cached or downloadable on the compute nodes. Configure the Slurm partition, memory and walltime in `great_lakes/flow_job.sbatch` for your allocation.

```bash
git clone --recursive https://github.com/ingra14m/Deformable-3D-Gaussians.git "$D3G_CHECKOUT"
git -C "$D3G_CHECKOUT" checkout ac423728df780ee57a82025a6d7c4c7312fdf9bb
git -C "$D3G_CHECKOUT" submodule update --init --recursive
git clone --recursive https://github.com/nv-tlabs/ReMatchingDynamicReconstructionFlow.git "$RM_CHECKOUT"
# Build the CUDA extensions for each checkout in its intended environment.
source "$ENV_SCRIPT"
python flow_matched/check.py
python experiments/generate_spotted_sphere.py "$SCRATCH/eecs542_sphere"
bash great_lakes/submit_flow.sh "$ACCOUNT" "$D3G_CHECKOUT" "$RM_CHECKOUT" \
  "$ENV_SCRIPT" "$SCRATCH/eecs542_sphere" "$SCRATCH/eecs542_runs" 8000 10000
```

The submitter stages each dataset under a fresh run directory. M1 prepares the shared initial point cloud. M2 and the M3 teacher depend on M1, and final M3/M4 depend on the teacher. Each final method gets the same total number of training iterations. A short smoke run can use `WARMUP=5` and base/final iterations `10 12` to exercise the pipeline before the 5K/6K pilot. Set `ODE_WIDTH`, `ODE_INTERVALS` and `FM_WEIGHT` before submission if needed. For M2, leave the official config in place or supply the exact config used on Great Lakes via `RM_CONFIG=/absolute/path/to/arguments.conf`. The run archives the effective file and checkout revision. The default released config observed during implementation uses `P1_P4`; inspect your archived `rematching.conf` before reporting the prior.

For Hook, replace the dataset argument with the existing Hook scene directory. Use `EVAL_SPLIT=val` for the 20-frame Hook validation setup. Training uses the train split and prediction labels the evaluated split explicitly. Use one run directory per sphere motion and frequency. The generator supports `--motion rotation|translation|oscillation|curved`, `--frequency` (cycles per sequence), `--frames`, and `--amplitude`. For example:

```bash
python experiments/generate_spotted_sphere.py "$SCRATCH/sphere_f4" --motion oscillation --frequency 4
```

## Experiment stages and standalone commands

1. Generate or prepare the dataset, keeping train/validation/test splits separate.
2. Train M1 and official M2 with the same total iteration budget. Run M1 first
   to initialize the shared dataset point cloud.
3. Train the M3 teacher to the base iteration.
4. Continue M3 and M4 from that same checkpoint to the final iteration. M4 adds
   Local FM using adjacent training timestamps from the frozen teacher.
5. Render and score all four final checkpoints on the designated held-out split.
6. Sweep the trained M3/M4 checkpoints at the six solver budgets, then compare
   motion and reconstruction at equal NFE and NFE at a fixed motion threshold.

For the commands below, set `DATA` to the prepared dataset and `RUN` to a fresh
experiment directory. Set `D3G_CHECKOUT`, `RM_CHECKOUT` and `ENV_SCRIPT` as in
the Great Lakes setup. The 8000/10000 iteration values are pilot settings.

```bash
source "$ENV_SCRIPT"
python flow_matched/train.py m1 "$D3G_CHECKOUT" "$DATA" "$RUN/m1" --iterations 10000
# Use RM_ENV_SCRIPT here if M2 requires its own environment.
python flow_matched/train.py m2 "$RM_CHECKOUT" "$DATA" "$RUN/m2" --iterations 10000
python flow_matched/train.py m3 "$D3G_CHECKOUT" "$DATA" "$RUN/teacher" --iterations 8000
python flow_matched/train.py m3 "$D3G_CHECKOUT" "$DATA" "$RUN/m3" --iterations 10000 --base-run "$RUN/teacher"
python flow_matched/train.py m4 "$D3G_CHECKOUT" "$DATA" "$RUN/m4" --iterations 10000 --base-run "$RUN/teacher"
python flow_matched/predict.py "$D3G_CHECKOUT" "$DATA" "$RUN/m4" "$RUN/m4/prediction" --iteration 10000 --diagnostics
python flow_matched/evaluate.py "$D3G_CHECKOUT" "$DATA" "$RUN/m4/prediction" "$RUN/m4/evaluation"
```

Repeat prediction and evaluation for `m1`, `m2`, `m3`, and `m4`; use `RM_CHECKOUT` for M2 and `D3G_CHECKOUT` for the other methods. Run the summarizer after all four evaluations complete. Baseline weights and Gaussian checkpoint iterations must match when predicting. Prediction stores paired images, an explicit frame manifest and, for the sphere, fixed-reference 3D tracks. Reference queries use source-frame alpha compositing of the target Gaussian centers, normalized by source opacity on the sphere. The reference binding error is reported separately. `evaluate.py` writes PSNR, SSIM, and VGG LPIPS, per-frame RGB scores, and sphere 3D EPE per point-time plus its mean. Local path length ratio is an ODE diagnostic computed on deterministic sampled Gaussian identities, with near-zero chords excluded and counted. Held-out trajectory RMSE and finite-difference velocity RMSE use the same fixed identities (definitions below).

### One DyCheck scene

Use a Shape of Motion checkout and one preprocessed iPhone scene containing official split JSONs, calibrated COLMAP cameras, metric scale, RGB, depth, co-visibility masks and point annotations. Ensure the evaluation environment also has the official Shape of Motion dependencies. Set `SHAPE_OF_MOTION=/absolute/path/to/shape-of-motion` and pass the iPhone scene as the dataset argument of `submit_flow.sh`. The submitter uses `dycheck.py prepare` to stage the calibrated data, then exports the official `results/rgb` and `results/keypoints.npz` format and calls the official `scripts/evaluate_iphone.py`. If preparation reports missing calibrated cameras or annotations, use a scene with the corresponding official preprocessing outputs. The end-to-end iPhone adapter requires verification on an actual scene with CUDA. The official evaluator's extra 2D metrics are supplementary.

## Verification boundary

CPU checks cover constant-field integration, secant targets, teacher detachment, gradients through reconstruction-side integration and Local FM, pixel lookup, and synthetic 3D EPE. This implementation needs an actual Great Lakes GPU run to validate the rasterizer path, peak memory, training convergence, and the iPhone evaluator. Run outputs are created by the jobs.


## Step-budget evaluation and metric definitions

The agreed experiment keeps M1 D3G, M2 official ReMatching, M3 Neural ODE, and
M4 Neural ODE + Local FM. The training solver remains midpoint on a shared physical-time grid. Solver overrides are evaluation
only and do not change checkpoint weights.

```bash
# Run once for each trained m3 and m4 branch, using separate fresh outputs.
python flow_matched/sweep.py "$D3G_CHECKOUT" "$DATA" "$RUN/m3" "$RUN/m3/sweep" \
  --iteration 10000 --split test --solver euler --steps 1 2 5 10 20 50
python flow_matched/sweep.py "$D3G_CHECKOUT" "$DATA" "$RUN/m4" "$RUN/m4/sweep" \
  --iteration 10000 --split test --solver euler --steps 1 2 5 10 20 50
```

`great_lakes/flow_job.sbatch` now performs these sweeps for M3/M4 on the standard
RGB/landmark dataset path. Set `SOLVER_SWEEP=0` to omit it, or `EVAL_SOLVER=midpoint`
(or `rk4`) to change the evaluation solver. `REFERENCE_STEPS` (default 512) and
`TIMING_REPEATS` (default 3) control reference resolution and timing repeats.
The official DyCheck adapter retains its separate evaluator; step sweeps on that
path are not wired into Slurm. Arbitrary real scenes without metric 3D annotations
cannot provide these GT motion scores.

Each budget directory contains prediction images, fixed-ID tracks when available,
`efficiency.json`, and image/track evaluation files. `budgets.csv` preserves every
completed budget; failed commands stop the sweep without inventing rows. Fresh
output directories prevent overwriting earlier results. `summarize.py` includes
the new motion and efficiency fields for standard per-method evaluations.

| Metric | Definition and scope |
| --- | --- |
| `3d_epe` | Mean Euclidean **position** error, retained for compatibility with existing outputs. Includes reference binding bias. |
| `displacement_3d_epe` | Mean Euclidean error of displacement from the fixed training reference; only reference-visible identities are evaluated. |
| `trajectory_rmse` | Square root of mean squared Euclidean position error over visible held-out point-times; an accuracy measure, not proof of smoothness. |
| `velocity_rmse` | Root mean squared Euclidean error of secant velocities between consecutive held-out timestamps, divided by actual normalized time difference. Both endpoints must be visible; gaps are not bridged. Not instantaneous analytic velocity. |
| `reference_binding_epe` | Position error at the fixed training reference, reported separately. |
| PSNR / SSIM / `lpips_vgg` | Paired held-out RGB. Standard VGG LPIPS now uses `normalize=True` for RGB in [0,1]. Older flow scores used unnormalized input; rerun all four groups before comparison. |
| `mean_nfe` | Measured velocity-network forward calls per canonical-to-target query, averaged over frames/repeats. One call evaluates all Gaussian centers. Not a count of per-point calls. Null for M1/M2. |
| `mean_deformation_seconds` | Wall time for deformation, with CUDA synchronization around each query. |
| `mean_inference_seconds` | Deformation plus rendering wall time after warmup. Excludes loading, saving, tracking, reference computations and diagnostics; records device and per-repeat samples. |
| `integration_rmse` | Euclidean position RMSE on deterministic Gaussian identities versus the **same learned field** integrated with dense RK4. No ground truth involved. |
| `reference_convergence_rmse` | Difference between RK4 references at N and 2N steps; report it with integration error and increase N if it is material. It is a convergence diagnostic, not a certified error bound. |

An exact budget means N steps per query from canonical time 0 to the requested
time, including non-grid timestamps. NFE is N for Euler, 2N for midpoint, 4N for
RK4, except zero-duration queries use zero calls. Default prediction without
overrides preserves the training integration grid. Reference error uses up to
256 evenly spaced canonical Gaussian identities, with N=512 and 2N=1024 by
default. Missing motion annotations or valid velocity pairs produce missing/null
values, never zero-error claims. All motion distances use the dataset coordinate
units; velocity uses those units per normalized sequence time.

M4 logs raw FM loss, reconstruction loss, weight, iteration and sampled training
interval to `fm_loss.jsonl`. Its endpoints use a deep-copied, frozen M3 velocity
field and a detached cloned canonical cloud, unaffected by student updates.
The checkpoint optimizers and weights are shared by the controlled M3/M4
branches; each branch then uses its own output directory. Ground truth is read
only by prediction/evaluation, never by the FM objective.

Compare motion and reconstruction at equal NFE, and the smallest measured NFE
meeting a **predeclared** motion-error threshold. Do not infer improved efficiency
from identical fixed-step NFE or lower integration error alone. Report all budgets,
seeds, GT fidelity and reference-convergence diagnostics, including negative results.
Choose settings on validation and reserve test for final reporting. Straightness
is supplementary: making a path straighter does not establish true motion accuracy.

## Compare the completed runs

```bash
python flow_matched/summarize.py "$RUN" --output "$RUN/tables" --plots
```

The summary includes the four standard evaluations. Each ODE branch also has
its own `sweep/budgets.csv` for comparing all six integration budgets. No result
files are included in this repository; these files are produced by actual runs.

## Reproducible CPU verification

```bash
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
python flow_matched/check.py
# Also verifies that all guarded training patches apply to the pinned source:
D3G_CHECKOUT=/path/to/pinned/D3G python -m unittest discover -s tests -v
```

These tests exercise actual solver execution/NFE at all six budgets, nonzero
partial intervals, nonlinear-field convergence, gradients, frozen teacher
isolation, physical secant targets, nonuniform timestamps, binding bias and
visibility gaps. The optional upstream test compiles the patched pinned trainer.
It does not execute CUDA training or rendering. No GPU quality, speedup, or FM
improvement result has been produced by this implementation.


## Additional review fixes and remaining checks

Matched M3/M4 continuation now reconstructs the per-Gaussian radius buffer that
upstream PLY loading omits, because the upstream loop accesses it even when
pruning is disabled. Prediction restores the saved SH degree for ODE checkpoints
and the verified upstream 1000-step schedule for M1/M2, preventing a short smoke
checkpoint from being evaluated with untrained higher-order SH coefficients.
Each trainer requests an ephemeral GUI port to avoid collisions on shared GPU
nodes. Preflight scripts live inside their unique code snapshots, so concurrent
submissions cannot overwrite each other's pending preflight file. The GPU
preflight also validates the guarded ODE source adapter, exercises its CUDA
gradient path, and checks the selected official M2 prior imports and config API.

CPU regression checks cover the continuation buffer, teacher isolation, SH degree
restoration and all four synthetic motion generators. End-to-end training,
checkpoint save/reload, RGB evaluation, all solver budgets, actual GPU memory and
runtime, and DyCheck still require successful remote jobs. A40 selection alone
does not certify existing compiled kernels. Baseline training retains the official
upstream save/update behavior (including saving before the final optimizer step);
ODE checkpoints are saved after their update. Iteration labels therefore should
not be interpreted as an exact equality of optimizer-step counts across baselines
and ODE models.


## Alternative: repair separate environments with isolated rasterizers

If preflight reports `forward() got an unexpected keyword argument
'means2D_densify'`, the installed `diff_gaussian_rasterization` package does not
match the renderer. Both inspected upstream repositories pin rasterizer commit
`d595eacabe86334988cd4273e0aaa07858b5ad2e`, whose interface includes that argument.
After pulling the latest branch, use:

```bash
bash great_lakes/build_rasterizers.sh
# After the build job and both GPU checks succeed:
bash submit_eecs542.sh smoke
```

The repair script checks the upstream gitlink pins, downloads their exact
rasterizer source plus GLM submodule on the login node, then requests an A40 job
to compile separately in the existing D3G and ReMatching environments. It uses
`pip --target` with no dependency installation; existing Conda packages and
upstream checkouts are not changed. Fresh overlays live under
`$SCRATCH/eecs542/extensions/build_XXXXXXXX/`. CUDA targets are 7.0, 8.0 and 8.6.
Each overlay is activated through a small config file only after its GPU checks
pass. The supplied environment scripts load those configs automatically in
future jobs. Do not remove the overlay directory while it is in use. Build
logs are `$SCRATCH/eecs542/logs/build-rasterizers-JOBID.log`. Actual remote
compilation and successful GPU validation are still required; syntax checks
alone cannot establish that a build works.

## Inspect the completed pilot without additional GPU jobs

After motion correction completes, generate a CPU-only report from saved files:

```bash
git pull --ff-only origin feature/local-fm-evaluation
bash great_lakes/report_results.sh
# Optional explicit paths:
# bash great_lakes/report_results.sh /absolute/pilot_suite_directory /absolute/new_report_directory
```

The command prints the report directory. It includes:

- `standard_metrics.csv`: reconstruction, motion, recorded solver/timing and stage training metrics.
- `budgets.csv`: all corrected Euler budgets for M3/M4 across the suite, including SSIM, LPIPS, NFE, inference time, integration and reference convergence errors.
- `motion_diagnostics.csv`: predicted/GT displacement RMS, their ratio, and a static-motion EPE baseline on exactly the same visible landmark pairs.
- `MOTION_trajectories.png`: M1–M4 predicted and GT XYZ displacement, relative to each model's recorded reference.
- `MOTION_images.png`: existing GT and M1–M4 RGB predictions at three matched test frames.
- `MOTION_budgets.png`: six panels comparing PSNR, LPIPS, motion errors, numerical integration errors and inference time against measured NFE.

This reads existing results; it does not train, re-render, or submit jobs. It requires
NumPy, Pillow and Matplotlib in the configured environment. Output directories must
be new. A low motion amplitude ratio is a diagnostic of the queried tracks, not
proof that color or scale changes explain the reconstruction. These plots do not
independently verify the exporter, camera conventions, or true 3D identifiability.
Use the original binding errors and numerical reference convergence differences
when interpreting results. Training stage timings exclude the shared teacher cost.

## Dynamic reconstruction videos from existing test predictions

```bash
bash great_lakes/make_videos.sh
# Optional: bash great_lakes/make_videos.sh /absolute/pilot_suite /absolute/new_video_directory
```

CPU-only encoding uses the existing shared environment's Pillow and
imageio-ffmpeg packages. For each motion the printed output directory contains
`comparison.mp4` (GT/M1/M2/M3/M4 side by side), `comparison.gif`, and individual
`gt.mp4`, `m1.mp4` through `m4.mp4`. Frames are synchronized by recorded frame
identity and timestamp, not export order. Comparison videos label the method,
checkpoint iteration, and normalized time. `manifest.json` records the sources.

These videos use the 19 existing held-out test frames, without interpolation or
new rendering. They show the current trained reconstruction, not a denser
continuous-time evaluation. Playback defaults to 10 FPS (`VIDEO_FPS=5 bash
great_lakes/make_videos.sh` for slower playback); this is not inference FPS.
The jump on replay is a sequence boundary, not a measured temporal artifact.
Original model outputs are preserved. Output directories must be new.

## Hook: run only the ODE comparison using existing baseline experiments

```bash
bash great_lakes/submit_hook_ode.sh
# Optional first argument: absolute Hook dataset directory.
```

The default input is `/home/$USER/Deformable-3D-Gaussians/data/hook`.
This uses saved Great Lakes environment configuration and an immutable project
snapshot, submits only two GPU jobs, and does not submit M1/M2 or smoke jobs:
ODE teacher to 30,000 iterations, then independent M3 and M4 continuations to
40,000 cumulative iterations (10,000 additional each). The first job trains the teacher then M3; the second trains M4 from the same
teacher and depends on successful completion of the first job. The teacher initializes the run-local point cloud before
branches start. Standard reconstruction evaluation and six Euler budgets follow
each branch. Hook does not provide our synthetic landmark GT, so GT 3D motion
metrics are unavailable. Hook requests eight hours per job (the first job shares that limit across teacher, M3 and evaluation) via an explicit sbatch override; actual
runtime is not yet measured. Set HOOK_TIME_LIMIT to override this request if
your account has a different limit. Other submit_flow callers retain three hours
unless FLOW_TIME_LIMIT is set. Controlled ODE stages now save periodic recovery snapshots; resubmission is explicit, not automatic.

`logs/latest-hook-ode.txt` records the new run directory and two job IDs.
The original dataset and historical baseline outputs are retained. Existing
baseline runs are not automatically discovered or declared comparable: confirm
train/test split, resolution, iteration budget, renderer and other settings
before using them in the final comparison. Branch stage timings exclude teacher
training cost. This script queues work; submission is not a completed result.


## Recover Hook training after interruption

Pull the current feature branch **before submitting a new Hook run**. Teacher,
M3 and M4 save a full recovery snapshot every 1,000 optimizer steps and at the
final step. `CHECKPOINT_EVERY` can override the interval. Recovery files are
`RUN/STAGE/recovery/step_XXXXXXXXX.pth`; the newest two complete files are kept.
Writes use a temporary file, flush/fsync, and atomic rename. Interrupted temporary
files are ignored; an unreadable latest snapshot falls back to the previous one.
The run's final PLY/deformation/optimizer exports remain compatible with inference.

Snapshots preserve Gaussian parameters, Adam moments and current learning rates,
active SH degree, densification gradient/count/radius buffers, iteration number,
Python/NumPy/Torch/CUDA RNG states, remaining camera sampling order, FM sampling
RNG, and (for M4) the ORIGINAL frozen teacher parameters and canonical centers.
M4 restoration does not turn the interrupted student into a new teacher.
Resume configuration must match the original run. The CPU regression compares
continuous training with interrupted/restored training, including real Adam
updates and the next sampled data; CUDA/rasterizer bitwise reproducibility is not
claimed. Full GPU interruption/resume has not been tested locally.

First submission stays the same (two eight-hour jobs):

```bash
bash great_lakes/submit_hook_ode.sh
```

After a timeout/failure, inspect the existing jobs, then resubmit the SAME run:

```bash
bash great_lakes/resume_hook_ode.sh /absolute/path/to/hook/flow_XXXXXXXX
```

This reads `RUN/launch.env`, freezes the updated source snapshot, and resubmits
the two-job dependency chain into the original run directory. It refuses to
submit if any previously recorded job is still queued/running. If a downstream
job remains pending with `DependencyNeverSatisfied`, explicitly cancel that
specific job before resubmission. Never cancel an unrelated job. The new first
job recovers the teacher, then M3; the second recovers M4. Completed training
stages do not perform additional optimizer steps. Standard evaluation and sweep
budgets already completed are reused; partial evaluations are archived and redone.
Stage locks prevent simultaneous training writers. There is no automatic requeue.

Progress since the last completed snapshot may be lost (normally fewer than
1,000 steps). If interrupted before the first snapshot, startup files are retained
under a timestamped sibling directory and that stage restarts from its original
initialization/teacher. Snapshot write time and disk capacity still matter.
Recorded accumulated training time excludes work lost after the last snapshot;
Slurm accounting is the source for total allocation consumption.

Already submitted jobs run their frozen OLD code: pulling does not retrofit
checkpoints into them. Older interrupted runs without `launch.env` cannot be
resumed by this command; inspect their saved exports before migrating. Historical
final-only completed checkpoints can be reused, but have no periodic recovery.

## Hook GT/M3/M4 videos

```bash
bash great_lakes/make_hook_videos.sh
# Or: bash great_lakes/make_hook_videos.sh /absolute/Hook_run /absolute/new_video_directory
```

This uses `logs/latest-hook-ode.txt` by default and encodes existing predictions
on CPU, with no training or new rendering. `OUTPUT/hook/comparison.mp4` and
`comparison.gif` show three synchronized columns: GT, M3, M4. Individual
`gt.mp4`, `m3.mp4`, `m4.mp4` and a source manifest are also written. It does not
require the old baseline predictions. Download the printed output directory to
view locally. Presentation defaults to 10 FPS (`VIDEO_FPS` overrides it).
Hook test views may vary in camera pose and have nonuniform timestamps: this is
an ordered test-view comparison, not a newly rendered fixed-camera trajectory.
Each frame is matched across methods by identity and time and labeled accordingly.

## Fixed-camera Hook motion video (use this to inspect continuous dynamics)

The earlier `make_hook_videos.sh` is a montage of saved test views. When their
camera poses change, that montage jumps between views and is unsuitable for
judging fixed-camera motion continuity. Use this render-only GPU job instead:

```bash
bash great_lakes/submit_hook_video.sh
# Optional first argument: the exact completed Hook run directory.
```

This submits one A40 job with a one-hour time limit, using existing 40k M3/M4
weights. It does not train. One deterministic test camera near t=0.5 is selected
and reused for ALL 120 frames and both models. Intrinsics, extrinsics and
projection are checked identical across models; only the deformation query time
changes, sampled densely over the training time range. No image interpolation or
camera orbit is introduced. Playback is 24 FPS, a presentation setting.

The printed directory contains two-column `comparison.mp4`, a smaller GIF preview,
individual `m3.mp4`/`m4.mp4`, camera/time manifests, saved rendered PNG frames, and
`reference_gt.png`. That GT image is a single observation at its recorded time,
not a dynamic fixed-camera ground-truth sequence. No such GT video is fabricated.
Camera jumps are removed by construction, but model motion artifacts may remain;
this command cannot guarantee a correct reconstruction.

On successful completion the job prints a source-validated, run-specific archive
path under the selected run, named `hook-fixed-camera-RUN_ID-RENDER_ID.tar`.
The archive includes videos, preview and metadata but excludes the large rendered
PNG folders. The old shared `hook-fixed-camera-videos.tar` path is obsolete: it
can still contain an earlier experiment and must not be used for new comparisons. All training and evaluation files and
the previous montage are retained. The CPU tests validate a constant camera and
ordered 120-frame time queries; actual checkpoint rendering must run on CUDA.

## Audit baseline configuration before attributing the Hook quality gap

```bash
bash great_lakes/audit_hook_configs.sh
```

This read-only CPU command prints a short summary and writes a timestamped JSON
report into the completed Hook run. It reads current D3G/ReMatching revisions,
tracked modifications, hashes of key source files, AST-extracted defaults, saved
teacher/M3/M4 settings, final Gaussian counts, recent weighted FM loss scales,
and deformation-network parameter differences. It also searches shallow `output`
folders for historical Hook baseline `cfg_args`, including the separate original
`/home/$USER/Deformable-3D-Gaussians` checkout when present. It never executes the
configuration text and does not train, change weights, or alter launch settings.

Confirmed source-level differences in the inspected checkouts:

- D3G `ac423728...` and ReMatching `2ac04cd...` share optimization defaults,
  deformation network, dataset reader and RGB renderer. The wrapper explicitly
  passes eval/Blender flags, overriding their differing flag defaults. ReMatching
  adds its released P1_P4 prior, default weight 0.001, and uses a CPU KDTree
  implementation of initial nearest-neighbor scale estimation.
- The ODE position path uses an 8,835-parameter velocity MLP (three hidden layers,
  width 64, raw xyz/time) instead of the shared 8-layer width-256, position/time-
  encoded deformation backbone's position output. ODE still retains that large
  backbone for rotation/scale: its TOTAL model is not 60 times smaller.
- Our wrapper extends teacher densification from the upstream default 15k to its
  full 30k budget. Opacity resets consequently continue through 27k rather than
  stopping after 12k. M3/M4 disable densification in the 30k-to-40k continuation.
  This is an additional training difference, not a property of Neural ODE.
- Deformation/velocity learning rate follows the same 40k decay: approximately
  8e-4 initially, 7.57e-6 at 30k, and 1.6e-6 at 40k. FM begins only at 30k,
  without restarting that schedule. This could limit adaptation, but is not
  evidence by itself that FM gradients are ineffective.
- ODE positions are anchored at t0=0: predicted position offset is exactly zero
  there; direct D3G/ReMatching offsets have no equivalent enforced condition.

These are confounds and diagnostic hypotheses, not proof of the artifact cause.
M3/M4 share most settings, making their FM ablation more controlled than the
comparison with baseline architectures. Existing historical baseline runs cannot
be declared matched from source defaults alone: upstream `cfg_args` records data
arguments, NOT optimization overrides, seed, or installed rasterizer provenance.
No training hyperparameters are changed by this audit. Review the saved run and
old launch scripts before deciding which controlled follow-up, if any, to run.

## D3G-matched center-motion network (new experiment)

```bash
bash great_lakes/submit_hook_d3g_velocity.sh
```

This creates a NEW Hook run, using the same two eight-hour allocations and
30k-teacher/40k-final budgets. It sets `ODE_VELOCITY_ARCH=d3g_shared` and width
256. The velocity field reuses the pinned D3G network's actual 8-layer width-256
modules, xyz positional encoding (10 bands), Blender time encoding (6 bands),
time MLP, ReLU and skip connection, and original position output head and
initialization. The same trunk remains shared with rotation/scale heads, as in
D3G. Modules are aliased, optimizer parameters are deduplicated: total deformation
parameters remain 522,280, rather than adding a second independently sized MLP.
The center-motion path has 520,481 parameters versus the old compact field's
8,835. Each stage records actual counts in `model_summary.json` and its log.

The semantic difference is intentional: that position head now represents
VELOCITY evaluated along the ODE trajectory; D3G predicts a direct displacement.
ODE integration, canonical t0=0 anchoring and numerical cost remain different.
This does NOT make all method/training configurations identical. Densification
remains 30k for the teacher, FM starts at 30k with the existing decayed schedule,
and the previous audit findings still apply to those choices. This experiment
changes network architecture only; no quality improvement is claimed in advance.
The larger per-NFE network may require more GPU time and memory.

Old compact checkpoints remain supported: an `ode.json` without an architecture
key keeps the old 64-width implementation. The ordinary submit_hook_ode command
retains its old default. New D3G-shared models write an explicit architecture key;
training, frozen-teacher continuation, recovery, inference and video loading all
use it. Frozen teachers are independent deep copies despite the student trunk
sharing. Architecture mismatch with a teacher is rejected. Do not resume a
compact run into the new architecture: train a new teacher and retain the old
outputs. No baseline retraining is submitted by this command.

CPU tests use the actual pinned D3G network to verify exact forward equality,
parameter identities/counts, gradients through ODE integration, frozen-teacher
independence and checkpoint round trips. These do not substitute for a completed
new-architecture GPU training result.


## Verify that a downloaded video belongs to the intended experiment

Folder names on your laptop do not establish video provenance. Check
`manifest.json: source_run`. For the large D3G-shared Hook experiment discussed
in this project, the expected run is `flow_eROaP0BH`; `flow_kike2JcZ` is the old
compact experiment. The previous globally reused archive name allowed a
successful download to return OLD results before a new render finished.

To package an already completed correct render, without training or rendering:

```bash
python flow_matched/package_fixed_video.py /absolute/path/to/flow_eROaP0BH
```

The CPU-only command searches only this run's render directories, verifies the
source run, 40k iteration, fixed-camera type and completed output files, then
prints an archive path and Mac download command. If no completed matching render
exists, it fails rather than falling back to another run. New render jobs use the
same check automatically. Archive filenames and their top-level folder contain
the run ID; the archive name also contains the unique render ID. Newly rendered
video headers include run ID and architecture, and manifests record both model
configs. Existing original videos, metadata, model weights and evaluation results
are retained. Repackaging a valid existing render does not add labels to old frames.
