"""Generate a D-NeRF-style spotted sphere with exact landmark annotations."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 256
FOCAL = 280.0
DISTANCE = 3.4
SPOTS = [
    ("red", -0.33, 0.27, (191, 38, 42)),
    ("blue", 0.29, 0.32, (36, 85, 184)),
    ("green", -0.25, -0.31, (28, 135, 62)),
    ("orange", 0.36, -0.22, (227, 125, 24)),
]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def generate(destination, motion="rotation", frequency=1.0, frame_count=60, amplitude=0.22):
    if frame_count < 7 or not 0 < amplitude <= 0.35:
        raise ValueError("Require at least 7 frames and 0 < amplitude <= 0.35.")
    if motion in ("oscillation", "curved") and not 0 < frequency < (frame_count - 1) / 6:
        raise ValueError("Use a positive frequency below the training-frame Nyquist rate.")
    destination.mkdir(parents=True)
    for split in ("train", "val", "test"):
        (destination / split).mkdir()

    # Blender camera at +Z looking down -Z. Supersample for clean spot edges.
    pixels = (np.arange(SIZE * 2) + 0.5) / 2 - SIZE / 2
    u, v = np.meshgrid(pixels / FOCAL, -pixels / FOCAL)
    ray_length_sq = u**2 + v**2 + 1
    camera = np.eye(4)
    camera[2, 3] = DISTANCE
    frames = {split: [] for split in ("train", "val", "test")}
    landmarks = []
    for index in range(frame_count):
        time = index / (frame_count - 1)
        split = "train" if index % 3 == 0 or index == frame_count - 1 else ("val" if index % 3 == 1 else "test")
        center = np.zeros(3)
        phase = 2 * np.pi * frequency * time
        if motion == "translation":
            center[0] = amplitude * (2 * time - 1)
        elif motion == "oscillation":
            center[0] = amplitude * np.sin(phase)
        elif motion == "curved":
            center[:2] = amplitude * np.array([np.cos(phase), np.sin(phase)])
        along_ray = DISTANCE + center[0] * u + center[1] * v
        discriminant = along_ray**2 - ray_length_sq * (DISTANCE**2 + center @ center - 1)
        hit = discriminant >= 0
        depth = (along_ray - np.sqrt(np.maximum(discriminant, 0))) / ray_length_sq
        surface = np.stack((depth * u, depth * v, DISTANCE - depth), axis=-1) - center
        illumination = 0.62 + 0.38 * np.clip(surface @ np.array([-0.35, 0.46, 0.81]), 0, 1)
        angle = np.deg2rad(-26 + 52 * time) if motion == "rotation" else 0.0
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        rgb = np.full((*hit.shape, 3), 242, dtype=np.uint8)
        points = []
        for spot_index, (name, x, y, color) in enumerate(SPOTS):
            normal = rotation @ np.array([x, y, np.sqrt(1 - x*x - y*y)])
            point = center + normal
            rgb[hit & (surface @ normal >= np.cos(0.105))] = color
            px = SIZE / 2 + FOCAL * point[0] / (DISTANCE - point[2])
            py = SIZE / 2 - FOCAL * point[1] / (DISTANCE - point[2])
            points.append({"id": name, "xyz": point.tolist(), "xy": [px, py],
                           "visible": bool(normal @ (camera[:3, 3] - center) > 1),
                           "pact_train": split == "train" and spot_index < 2})
        rgb = (rgb * illumination[..., None]).clip(0, 255).astype(np.uint8)
        rgb[~hit] = 0
        stem = f"./{split}/r_{index:03d}"
        Image.fromarray(rgb).resize((SIZE, SIZE), Image.Resampling.BOX).save(destination / (stem + ".png"))
        frames[split].append({"file_path": stem, "time": time, "transform_matrix": camera.tolist()})
        landmarks.append({"frame": index, "split": split, "time": time,
                          "file_path": stem + ".png", "points": points})
    for split, records in frames.items():
        write_json(destination / f"transforms_{split}.json",
                   {"camera_angle_x": float(2 * np.arctan(SIZE / (2 * FOCAL))), "frames": records})
    write_json(destination / "landmarks.json", landmarks)
    write_json(destination / "motion.json", {"motion": motion, "frequency": frequency if motion in
               ("oscillation", "curved") else None, "frames": frame_count, "amplitude": amplitude})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--motion", choices=["rotation", "translation", "oscillation", "curved"],
                        default="rotation")
    parser.add_argument("--frequency", type=float, default=1.0, help="Cycles per normalized sequence.")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--amplitude", type=float, default=0.22)
    args = parser.parse_args()
    generate(args.destination, args.motion, args.frequency, args.frames, args.amplitude)
