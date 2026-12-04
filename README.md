# EECS 542 | Dynamic reconstruction experiments

The current four-method experiment is documented in [Neural ODE and Local FM](flow_matched/README.md): preserved D3G and official ReMatching, matched ODE branches, held-out motion/reconstruction metrics, and measured solver-budget sweeps. CPU regression tests are in `tests/`. GPU experiments have not been run here.

The original PACT experiment is preserved below for reference. Its simplified rigid prior is distinct from the official M2 ReMatching run.

## Original spotted-sphere drift experiment

| Array task | Group | Loss after the common warm-up |
|---|---|---|
| 0 | D3G baseline | RGB |
| 1 | D3G + ReMatching baseline | RGB + rigid velocity residual |
| 2 | D3G + ReMatching + PACT | RGB + the same rigid residual + landmark reprojection |

ReMatching is implemented here as the Gaussian-center rigid least-squares term from [ReMatching, Eq. 9](https://arxiv.org/abs/2411.00705). This variant uses finite differences, checks up to 2,048 Gaussians at the sampled training timestamp, and averages their squared residuals. The paper's additional image-space term and other priors are outside this comparison. PACT uses only the visible red and blue training annotations. It binds them once using approximate front-to-back contributions from projected Gaussian footprints, and reuses the IDs and weights throughout training. The RGB-only group and both regularized groups use the same settings. Densification ends when the extra losses start, after the default D3G warm-up. A common unit scene extent handles the single fixed camera.

## Submit on Great Lakes

Unzip this package. Use the existing D3G Hook environment with its compiled CUDA extensions. Point `D3G_CHECKOUT` at an upstream checkout pinned to `ac423728df780ee57a82025a6d7c4c7312fdf9bb` with submodules initialized. If your working Hook checkout differs, create a separate checkout and build its extensions using the upstream [D3G setup](https://github.com/ingra14m/Deformable-3D-Gaussians). The scripts leave the upstream files untouched.

In the commands below, set `ACCOUNT`, `D3G_CHECKOUT`, and `ENV_SCRIPT` to your Slurm account, absolute D3G path, and a shell script containing the module loads and environment activation from your Hook job. Source that same script to install the evaluation dependencies before submission.

```bash
source "$ENV_SCRIPT"
python -m pip install -r baselines/d3g/requirements.txt
bash great_lakes/submit.sh "$ACCOUNT" "$D3G_CHECKOUT" "$ENV_SCRIPT" \
  "$SCRATCH/eecs542_runs" 5000 3500
```

The array allocates one GPU for each run and runs one task at a time. It generates identical dataset splits separately in each task to avoid concurrent writes. Modify the partition, GPU type, or walltime in `great_lakes/spot_array.sbatch` if required by your allocation. Check jobs with `squeue -u "$USER"`.

## Read the outputs

The submit command prints the run directory. Each group writes a training log, model, and `evaluation/comparison.mp4`, `evaluation/metrics.json`, and `evaluation/per_frame.csv`. The evaluator compares rendered color centroids to GT image centroids in 19 held-out test frames. It reports per-color pixel error and missed detections alongside PSNR. Red/blue received direct PACT coordinates during training. Green/orange measure transfer to spots without direct coordinate supervision. Reference-frame binding errors are printed in the PACT log. The upstream runner reads train and test splits. The generated validation split is reserved and is not used by the default command. Default weights are 0.001 for ReMatching and 0.01 for PACT and should be treated as initial settings.

First run 5K to check the full pipeline. For a longer experiment, pass the same final iteration and loss start for all three groups and adjust walltime. Keep the test split untouched when choosing settings.

## Current Flow-Matched Deformation experiments

See [Physical-time Local Flow Matching](flow_matched/README.md) for the M1–M4 training, prediction, evaluation, and Great Lakes workflow.
