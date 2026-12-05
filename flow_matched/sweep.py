"""Evaluate a trained M3/M4 checkpoint at exact solver step budgets; never train."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys

from common import read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "dataset", "run", "output"):
        parser.add_argument(name, type=lambda p: Path(p).resolve())
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--solver", choices=["euler", "midpoint", "rk4"], default="euler")
    parser.add_argument("--steps", nargs="+", type=int, default=[1, 2, 5, 10, 20, 50])
    parser.add_argument("--reference-steps", type=int, default=512)
    parser.add_argument("--reference-samples", type=int, default=256)
    parser.add_argument("--timing-repeats", type=int, default=3)
    args = parser.parse_args()
    if min(*args.steps, args.reference_steps, args.reference_samples, args.timing_repeats) < 1 or len(set(args.steps)) != len(args.steps):
        parser.error("Positive unique step budgets and positive reference/repeat counts required.")
    metadata = read(args.run / "run.json")
    if metadata["method"] not in ("m3", "m4") or not (args.run / "ode.json").is_file():
        parser.error("Sweep requires a trained ODE run.")
    args.output.mkdir(parents=True, exist_ok=True)
    specification = {'iteration': args.iteration, 'split': args.split, 'solver': args.solver,
                     'steps': args.steps, 'reference_steps': args.reference_steps,
                     'reference_samples': args.reference_samples, 'timing_repeats': args.timing_repeats}
    specification_file = args.output / 'sweep.json'
    if specification_file.is_file() and read(specification_file) != specification:
        parser.error('Existing sweep has different settings; use a new output directory.')
    from recovery import atomic_json
    atomic_json(specification_file, specification)
    scripts = Path(__file__).resolve().parent
    fields = ["method", "solver", "steps", "split", "psnr_db", "ssim", "lpips_vgg", "3d_epe",
              "displacement_3d_epe", "trajectory_rmse", "velocity_rmse", "mean_nfe",
              "mean_deformation_seconds", "mean_inference_seconds", "integration_rmse", "reference_convergence_rmse"]
    # Persist each completed budget even if a later GPU job fails.
    with (args.output / "budgets.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fields, extrasaction="ignore")
        writer.writeheader()
        for steps in args.steps:
            destination = args.output / f"{args.solver}_{steps:03d}"
            prediction, evaluation = destination / "prediction", destination / "evaluation"
            from evaluate_existing import archive, completed_metrics
            if completed_metrics(evaluation / 'metrics.json') is None:
                archive(destination)
                subprocess.run([sys.executable, str(scripts / "predict.py"), str(args.checkout),
                    str(args.dataset), str(args.run), str(prediction), "--iteration", str(args.iteration),
                    "--split", args.split, "--solver", args.solver, "--steps", str(steps),
                    "--reference-steps", str(args.reference_steps), "--reference-samples", str(args.reference_samples),
                    "--timing-repeats", str(args.timing_repeats)], check=True)
                subprocess.run([sys.executable, str(scripts / "evaluate.py"), str(args.checkout),
                    str(args.dataset), str(prediction), str(evaluation)], check=True)
            metrics = read(evaluation / "metrics.json")
            settings = metrics['efficiency']['solver_config']
            if (metrics['iteration'] != args.iteration or metrics['split'] != args.split
                    or settings['method'] != args.solver or settings['intervals'] != steps):
                raise ValueError('Existing budget uses different checkpoint/split/solver settings')
            writer.writerow({**metrics, **metrics["efficiency"], "method": metadata["method"],
                             "solver": args.solver, "steps": steps})
            file.flush()


if __name__ == "__main__":
    main()
