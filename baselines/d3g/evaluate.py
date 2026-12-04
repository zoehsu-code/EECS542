"""Score paired D3G renders and export a frame-by-frame comparison MP4."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from generate_spotted_sphere import SPOTS


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def detect_spots(rgb):
    colors = rgb.astype(np.float32)
    total = colors.sum(axis=2)
    chroma = colors / np.maximum(total[..., None], 1)
    palette = np.array([spot[3] for spot in SPOTS], dtype=np.float32)
    palette /= palette.sum(axis=1, keepdims=True)
    distances = np.linalg.norm(chroma[..., None, :] - palette, axis=-1)
    nearest = distances.argmin(axis=-1)
    colored = (np.ptp(colors, axis=2) >= 35) & (total >= 100)
    centers = {}
    for index, (name, *_) in enumerate(SPOTS):
        y, x = np.nonzero(colored & (nearest == index) & (distances[..., index] <= 0.16))
        centers[name] = (x.mean(), y.mean()) if len(x) >= 8 else None
    return centers


def compare(run, data, output, fps, label):
    references = {path.name: path for path in (run / "gt").glob("*.png")}
    renders = {path.name: path for path in (run / "renders").glob("*.png")}
    if not references or references.keys() != renders.keys():
        raise ValueError("Expected a nonempty set of matched PNGs in gt/ and renders/.")

    landmarks = json.loads((data / "landmarks.json").read_text())
    test_frames = [frame for frame in landmarks if frame["split"] == "test"]
    frame_by_pixels = {
        read_rgb(data / frame["file_path"]).tobytes(): frame for frame in test_frames
    }
    paired = []
    for name, path in references.items():
        reference = read_rgb(path)
        metadata = frame_by_pixels.get(reference.tobytes())
        if metadata is None:
            raise ValueError(f"{name} does not match a dataset test frame. Check split and rendering settings.")
        paired.append((metadata["frame"], metadata["time"], name, reference))
    if len({pair[0] for pair in paired}) != len(test_frames) or len(paired) != len(test_frames):
        raise ValueError("Expected exactly one render for every dataset test frame.")

    output.mkdir(parents=True, exist_ok=True)
    errors = defaultdict(list)
    frame_psnr = []
    rows = []
    with imageio.get_writer(output / "comparison.mp4", fps=fps, codec="libx264",
                            macro_block_size=2) as video:
        for frame, time, name, gt in sorted(paired):
            pred = read_rgb(renders[name])
            if pred.shape != gt.shape:
                raise ValueError(f"Image sizes differ for {name}.")
            mse = np.mean(((pred.astype(float) - gt) / 255) ** 2)
            frame_psnr.append(float(-10 * np.log10(mse)) if mse else None)
            gt_points, pred_points = detect_spots(gt), detect_spots(pred)
            for spot, target in gt_points.items():
                if target is None:
                    raise ValueError(f"Reference spot {spot} could not be detected in frame {frame}.")
                prediction = pred_points[spot]
                error = None if prediction is None else float(np.linalg.norm(np.subtract(prediction, target)))
                errors[spot].append(error)
                rows.append([frame, time, name, spot, *target,
                             *(prediction if prediction is not None else (None, None)), error])
            height, width = gt.shape[:2]
            canvas = Image.new("RGB", (2 * width, height + 24))
            canvas.paste(Image.fromarray(gt), (0, 24))
            canvas.paste(Image.fromarray(pred), (width, 24))
            draw = ImageDraw.Draw(canvas)
            draw.text((6, 5), f"Ground truth | frame {frame}", fill="white")
            draw.text((width + 6, 5), label, fill="white")
            video.append_data(np.asarray(canvas))

    with (output / "per_frame.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "time", "render_file", "spot", "gt_x", "gt_y",
                         "pred_x", "pred_y", "error_px"])
        writer.writerows(rows)

    spot_metrics = {}
    for spot, values in errors.items():
        detected = [value for value in values if value is not None]
        spot_metrics[spot] = {
            "mean_detected_error_px": float(np.mean(detected)) if detected else None,
            "detected": len(detected),
            "missed": len(values) - len(detected),
            "miss_rate": 1 - len(detected) / len(values),
        }
    report = {
        "method": label,
        "frames": len(paired),
        "mean_psnr_db": float(np.mean(frame_psnr)) if all(p is not None for p in frame_psnr) else None,
        "exact_match_frames": frame_psnr.count(None),
        "spots": spot_metrics,
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("render_dir", type=Path, help="D3G test/ours_ITERATION directory")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--label", default="D3G baseline")
    args = parser.parse_args()
    compare(args.render_dir, args.dataset, args.output, args.fps, args.label)
