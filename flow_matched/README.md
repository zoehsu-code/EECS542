# EECS 542 · Physical-time Local Flow Matching

| ID | Training | Implementation |
| --- | --- | --- |
| M1 | D3G RGB objective | Pinned upstream D3G |
| M2 | RGB plus ReMatching | Official NVIDIA checkout and its selected HOCON file |
| M3 | RGB objective with physical-time Neural ODE | Upstream renderer and rotation/scale heads, new velocity MLP for centers |
| M4 | Same M3 plus Local FM | Frozen M3 endpoints and secant-velocity matching at sampled physical times |

M3 and M4 restore the same teacher checkpoint, including Gaussian state, velocity and rotation/scale weights, and both optimizers. Densification and pruning are disabled in both fine-tuning branches. Pseudo-targets are computed on demand from the frozen teacher and a cloned set of canonical centers using only adjacent distinct training timestamps. True sphere tracks and iPhone keypoints are only read by inference/evaluation. RK2 midpoint integration uses a shared physical-time grid with a partial terminal step, on timestamps in [0,1]. Velocity MLP width 64 and eight integration intervals are starting points for the GPU pilot. M3 and M4 share the same architecture and integration settings. The upstream D3G checkpoint cannot serve as the M3 teacher.

## Great Lakes

Use a CUDA environment with PyTorch 2.x, torchvision, NumPy, Pillow, LPIPS, upstream D3G Python dependencies and its compiled rasterizer and nearest-neighbor extensions. The official M2 checkout also requires its upstream dependencies including PyHOCON. Use `RM_ENV_SCRIPT` if that checkout uses a separate tested environment. LPIPS VGG weights must be cached or downloadable on the compute nodes. Configure the Slurm partition, memory and walltime in `great_lakes/flow_job.sbatch` for your allocation.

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
  "$ENV_SCRIPT" "$SCRATCH/eecs542_sphere" "$SCRATCH/eecs542_runs" 5000 6000
```

The submitter stages each dataset under a fresh run directory. M1 prepares the shared initial point cloud. M2 and the M3 teacher depend on M1, and final M3/M4 depend on the teacher. Each final method gets the same total number of training iterations. A short smoke run can use `WARMUP=5` and base/final iterations `10 12` to exercise the pipeline before the 5K/6K pilot. Set `ODE_WIDTH`, `ODE_INTERVALS` and `FM_WEIGHT` before submission if needed. For M2, leave the official config in place or supply the exact config used on Great Lakes via `RM_CONFIG=/absolute/path/to/arguments.conf`. The run archives the effective file and checkout revision. The default released config observed during implementation uses `P1_P4`; inspect your archived `rematching.conf` before reporting the prior. The earlier simplified rigid loss and PACT scripts are separate from this workflow.

For Hook, replace the dataset argument with the existing Hook scene directory. Use `EVAL_SPLIT=val` for the 20-frame Hook validation setup. Training uses the train split and prediction labels the evaluated split explicitly. Use one run directory per sphere motion and frequency. The generator supports `--motion rotation|translation|oscillation|curved`, `--frequency` (cycles per sequence), `--frames`, and `--amplitude`. For example:

```bash
python experiments/generate_spotted_sphere.py "$SCRATCH/sphere_f4" --motion oscillation --frequency 4
```

## Standalone commands and outputs

```bash
python flow_matched/train.py m3 "$D3G_CHECKOUT" "$DATA" "$RUN/teacher" --iterations 5000
python flow_matched/train.py m3 "$D3G_CHECKOUT" "$DATA" "$RUN/m3" --iterations 6000 --base-run "$RUN/teacher"
python flow_matched/train.py m4 "$D3G_CHECKOUT" "$DATA" "$RUN/m4" --iterations 6000 --base-run "$RUN/teacher"
python flow_matched/predict.py "$D3G_CHECKOUT" "$DATA" "$RUN/m4" "$RUN/m4/prediction" --iteration 6000 --diagnostics
python flow_matched/evaluate.py "$D3G_CHECKOUT" "$DATA" "$RUN/m4/prediction" "$RUN/m4/evaluation"
python flow_matched/summarize.py "$RUN" --output "$RUN/tables" --plots
```

M1/M2 can be started with the corresponding checkout and method in `train.py`. Baseline weights and Gaussian checkpoint iterations must match when predicting. Prediction stores paired images, an explicit frame manifest and, for the sphere, fixed-reference 3D tracks. Reference queries use source-frame alpha compositing of the target Gaussian centers, normalized by source opacity on the sphere. The reference binding error is reported separately. `evaluate.py` writes PSNR, SSIM, and VGG LPIPS, per-frame RGB scores, and sphere 3D EPE per point-time plus its mean. Local path length ratio is an ODE diagnostic computed on deterministic sampled Gaussian identities, with near-zero chords excluded and counted. Temporal Consistency remains an open evaluation item.

### One DyCheck scene

Use a Shape of Motion checkout and one preprocessed iPhone scene containing official split JSONs, calibrated COLMAP cameras, metric scale, RGB, depth, co-visibility masks and point annotations. Ensure the evaluation environment also has the official Shape of Motion dependencies. Set `SHAPE_OF_MOTION=/absolute/path/to/shape-of-motion` and pass the iPhone scene as the dataset argument of `submit_flow.sh`. The submitter uses `dycheck.py prepare` to stage the calibrated data, then exports the official `results/rgb` and `results/keypoints.npz` format and calls the official `scripts/evaluate_iphone.py`. If preparation reports missing calibrated cameras or annotations, use a scene with the corresponding official preprocessing outputs. The end-to-end iPhone adapter requires verification on an actual scene with CUDA. The official evaluator's extra 2D metrics are supplementary.

## Verification boundary

CPU checks cover constant-field integration, secant targets, teacher detachment, gradients through reconstruction-side integration and Local FM, pixel lookup, and synthetic 3D EPE. This implementation needs an actual Great Lakes GPU run to validate the rasterizer path, peak memory, training convergence, and the iPhone evaluator. Run outputs are created by the jobs.
