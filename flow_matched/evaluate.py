"""Score held-out RGB and fixed-identity 3D tracks."""
import argparse
import csv
import math
from pathlib import Path

from common import dump, read


def evaluate_tracks(dataset, prediction, expected_split, frames):
    metadata = read(dataset / "landmarks.json")
    landmarks = {Path(row["file_path"]).stem: row for row in metadata}
    ids = prediction["ids"]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected unique fixed track IDs.")
    if [track["name"] for track in prediction["tracks"]] != [f["name"] for f in frames]:
        raise ValueError("Track predictions do not match the frame manifest.")
    errors = []

    def distances(name, xyz, split, time=None):
        row = landmarks[name]
        if row["split"] != split or (time is not None and not math.isclose(row["time"], time, abs_tol=1e-6)):
            raise ValueError(f"Mismatched split or timestamp for {name}.")
        points = {p["id"]: p for p in row["points"]}
        if len(xyz) != len(ids):
            raise ValueError(f"Incomplete predictions for {name}.")
        for key, position in zip(ids, xyz):
            if len(position) != 3 or not all(math.isfinite(v) for v in position):
                raise ValueError(f"Invalid 3D prediction for {name}/{key}.")
            point = points[key]
            if point["visible"]:
                yield (name, row["time"], key, *position, *point["xyz"], math.sqrt(sum((a - b) ** 2 for a, b in zip(position, point["xyz"]))))

    for track in prediction["tracks"]:
        errors.extend(distances(track["name"], track["xyz"], expected_split, track["time"]))
    initial = list(distances(prediction["reference"], prediction["reference_xyz"], "train"))
    if not errors or not initial:
        raise ValueError("No valid held-out tracks or reference bindings.")
    # Fixed identities and visibility at both ends; never bridge an invisible gap.
    reference_gt = {p["id"]: p for p in landmarks[prediction["reference"]]["points"]}
    reference_pred = dict(zip(ids, prediction["reference_xyz"]))
    displacement_errors = []
    for name, _, key, *values in errors:
        pred, truth = values[:3], values[3:6]
        if reference_gt[key]["visible"]:
            displacement_errors.append(sum(((pred[d] - reference_pred[key][d]) -
                                           (truth[d] - reference_gt[key]["xyz"][d])) ** 2
                                          for d in range(3)))
    ordered = sorted(prediction["tracks"], key=lambda row: row["time"])
    velocity_errors = []
    for left, right in zip(ordered, ordered[1:]):
        dt = right["time"] - left["time"]
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Track timestamps must be finite and distinct.")
        gt_left = {p["id"]: p for p in landmarks[left["name"]]["points"]}
        gt_right = {p["id"]: p for p in landmarks[right["name"]]["points"]}
        for key, x, y in zip(ids, left["xyz"], right["xyz"]):
            if gt_left[key]["visible"] and gt_right[key]["visible"]:
                velocity_errors.append(sum((((y[d] - x[d]) -
                    (gt_right[key]["xyz"][d] - gt_left[key]["xyz"][d])) / dt) ** 2 for d in range(3)))
    return {"3d_epe": sum(row[-1] for row in errors) / len(errors),
            "displacement_3d_epe": (sum(math.sqrt(e) for e in displacement_errors) /
                                     len(displacement_errors)) if displacement_errors else None,
            "trajectory_rmse": math.sqrt(sum(row[-1] ** 2 for row in errors) / len(errors)),
            "velocity_rmse": math.sqrt(sum(velocity_errors) / len(velocity_errors)) if velocity_errors else None,
            "valid_velocity_pairs": len(velocity_errors),
            "valid_point_times": len(errors),
            "reference_binding_epe": sum(row[-1] for row in initial) / len(initial)}, errors


def evaluate_images(checkout, prediction, frames, device):
    import sys
    import lpips
    import numpy as np
    from PIL import Image
    import torch
    sys.path.insert(0, str(checkout))
    from utils.loss_utils import ssim

    def load(path):
        with Image.open(path) as image:
            return torch.from_numpy(np.array(image.convert("RGB"), dtype=np.float32)).permute(2, 0, 1)[None].to(device) / 255

    model = lpips.LPIPS(net="vgg").to(device).eval()
    rows = []
    with torch.no_grad():
        for frame in frames:
            name = frame["filename"]
            rendered = load(prediction / "rgb" / name)
            truth = load(prediction / "gt" / name)
            if rendered.shape != truth.shape:
                raise ValueError(f"Mismatched image shapes for {name}.")
            mse = (rendered - truth).square().mean().item()
            # Standard LPIPS normalizes [0,1] RGB to [-1,1].
            rows.append((frame["name"], frame["time"], -10 * math.log10(mse) if mse else math.inf,
                         ssim(rendered, truth).item(), model(rendered, truth, normalize=True).item()))
    return rows


def write_csv(path, header, rows):
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "dataset", "prediction", "output"):
        parser.add_argument(name, type=lambda p: Path(p).resolve())
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    manifest = read(args.prediction / "frames.json")
    frames = manifest["frames"]
    if not frames or len({f["filename"] for f in frames}) != len(frames):
        raise ValueError("Empty or duplicate prediction manifest.")
    metadata = read(args.dataset / f"transforms_{manifest['split']}.json")["frames"]
    from math import isclose
    expected = sorted((Path(f["file_path"]).stem, f["time"]) for f in metadata)
    actual = sorted((f["name"], f["time"]) for f in frames)
    if len(expected) != len(actual) or any(a != b or not isclose(t, u, abs_tol=1e-6)
                                           for (a, t), (b, u) in zip(expected, actual)):
        raise ValueError("Prediction does not cover the designated dataset split.")
    rows = evaluate_images(args.checkout, args.prediction, frames, args.device)
    metrics = {"split": manifest["split"], "frames": len(rows), "iteration": manifest["iteration"]}
    for index, name in enumerate(("psnr_db", "ssim", "lpips_vgg"), start=2):
        value = sum(row[index] for row in rows) / len(rows)
        metrics[name] = "Infinity" if value == math.inf else value
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "image_metrics.csv", ["frame", "time", "PSNR", "SSIM", "LPIPS"], rows)
    tracks = args.prediction / "tracks.json"
    if tracks.exists():
        prediction = read(tracks)
        motion, track_rows = evaluate_tracks(args.dataset, prediction, manifest["split"], frames)
        metrics["motion_export_version"] = prediction.get("attribute_renderer", "legacy_unverified")
        metrics.update(motion)
        write_csv(args.output / "tracks.csv", ["frame", "time", "id", "pred_x", "pred_y", "pred_z",
                   "gt_x", "gt_y", "gt_z", "3d_epe"], track_rows)
    efficiency = args.prediction / "efficiency.json"
    if efficiency.exists():
        metrics["efficiency"] = read(efficiency)
    diagnostics = args.prediction / "diagnostics.json"
    if diagnostics.exists():
        metrics["diagnostics"] = read(diagnostics)
    dump(args.output / "metrics.json", metrics)
    print(metrics)


if __name__ == "__main__":
    main()
