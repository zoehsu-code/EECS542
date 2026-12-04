# Neural ODE and Local Flow Matching

See the [repository experiment guide](../README.md) for the M1–M4 methods,
frozen-teacher training stages, Great Lakes submission, held-out metrics,
solver-budget sweeps, output files and CPU verification commands.

Implementation entry points:

| File | Purpose |
| --- | --- |
| `train.py` | M1/M2 training and matched M3/M4 continuations |
| `model.py` | Velocity field, ODE solvers and frozen-teacher Local FM |
| `predict.py` | Held-out rendering and fixed-identity tracks |
| `evaluate.py` | Reconstruction and ground-truth motion metrics |
| `efficiency.py` | Measured NFE/timing and numerical references |
| `sweep.py` | Evaluation across solver step budgets |
| `summarize.py` | Completed-run tables and plots |
| `dycheck.py` | Supplementary calibrated iPhone evaluation adapter |
| `check.py` | CPU sanity checks |
