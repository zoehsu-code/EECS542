"""Combine Great Lakes run directories into experiment tables and motion plots."""
import argparse
import csv
from pathlib import Path

from common import read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    fields = ["run", "scene", "motion", "frequency", "method", "split", "frames", "psnr_db",
              "ssim", "lpips_vgg", "3d_epe", "displacement_3d_epe", "trajectory_rmse", "velocity_rmse",
              "mean_nfe", "mean_inference_seconds", "mean_deformation_seconds", "integration_rmse",
              "reference_convergence_rmse", "reference_binding_epe", "mean_path_length_ratio",
              "training_seconds", "peak_cuda_allocated_bytes", "motion_export_version"]
    rows = []
    for root in args.runs:
        motion_file = root / "data/motion.json"
        motion = read(motion_file) if motion_file.is_file() else {}
        for method in ("m1", "m2", "m3", "m4"):
            run = root / method
            result = run / "motion_fix_v2/standard/metrics.json"
            if not result.is_file():
                result = run / "evaluation/metrics.json"
            if not result.is_file():
                print(f"Pending or unavailable: {result}")
                continue
            values = read(result)
            runtime = read(run / "runtime.json") if (run / "runtime.json").is_file() else {}
            rows.append({"run": root.name, "scene": (root / "data").name if motion else root.name,
                         "method": method, **motion, **values, **values.get("diagnostics", {}),
                         **runtime, **values.get("efficiency", {}), "frames": values["frames"]})
    if not rows:
        raise ValueError("No completed image/track evaluations in the supplied run directories.")
    with (args.output / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    if args.plots:
        plot(args, rows)


def plot(args, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from collections import defaultdict

    for index, root in enumerate(args.runs, start=1):
        figure, axis = plt.subplots()
        for method in ("m1", "m2", "m3", "m4"):
            source = root / method / "motion_fix_v2/standard/tracks.csv"
            if not source.is_file():
                source = root / method / "evaluation/tracks.csv"
            if not source.is_file():
                continue
            by_time = defaultdict(list)
            with source.open() as file:
                for row in csv.DictReader(file):
                    by_time[float(row["time"])].append(float(row["3d_epe"]))
            stamps = sorted(by_time)
            axis.plot(stamps, [sum(by_time[t]) / len(by_time[t]) for t in stamps], label=method.upper())
        if axis.lines:
            axis.set(xlabel="Normalized physical time", ylabel="3D EPE (sphere radii)")
            axis.legend()
            figure.savefig(args.output / f"run_{index:02d}_3d_epe.png", dpi=180, bbox_inches="tight")
        plt.close(figure)
    for key, label in (("3d_epe", "3D EPE (sphere radii)"), ("psnr_db", "PSNR (dB)")):
        figure, axis = plt.subplots()
        by_group = defaultdict(list)
        for row in rows:
            if row.get("frequency") is not None and isinstance(row.get(key), (float, int)):
                by_group[row["motion"], row["method"], row["split"]].append((row["frequency"], row[key]))
        for (motion, method, split), pairs in by_group.items():
            values = sorted(pairs)
            axis.plot(*zip(*values), marker="o", label=f"{motion} {method.upper()} {split}")
        if axis.lines:
            axis.set(xlabel="Cycles per sequence", ylabel=label)
            axis.legend()
            figure.savefig(args.output / f"{key}_by_frequency.png", dpi=180, bbox_inches="tight")
        plt.close(figure)


if __name__ == "__main__":
    main()
