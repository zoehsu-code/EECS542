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


def generate(destination):
    destination.mkdir(parents=True)
    for split in ("train", "val", "test"):
        (destination / split).mkdir()

    # Blender camera at +Z looking down -Z. Supersample for clean spot edges.
    pixels = (np.arange(SIZE * 2) + 0.5) / 2 - SIZE / 2
    u, v = np.meshgrid(pixels / FOCAL, -pixels / FOCAL)
    ray_length_sq = u**2 + v**2 + 1
    discriminant = DISTANCE**2 - ray_length_sq * (DISTANCE**2 - 1)
    hit = discriminant >= 0
    depth = (DISTANCE - np.sqrt(np.maximum(discriminant, 0))) / ray_length_sq
    surface = np.stack((depth * u, depth * v, DISTANCE - depth), axis=-1)
    illumination = 0.62 + 0.38 * np.clip(surface @ np.array([-0.35, 0.46, 0.81]), 0, 1)
    camera = np.eye(4)
    camera[2, 3] = DISTANCE
    frames = {split: [] for split in ("train", "val", "test")}
    landmarks = []
    for index in range(60):
        time = index / 59
        split = "train" if index % 3 == 0 or index == 59 else ("val" if index % 3 == 1 else "test")
        angle = np.deg2rad(-26 + 52 * time)
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        rgb = np.full((*hit.shape, 3), 242, dtype=np.uint8)
        points = []
        for spot_index, (name, x, y, color) in enumerate(SPOTS):
            point = rotation @ np.array([x, y, np.sqrt(1 - x*x - y*y)])
            rgb[hit & (surface @ point >= np.cos(0.105))] = color
            px = SIZE / 2 + FOCAL * point[0] / (DISTANCE - point[2])
            py = SIZE / 2 - FOCAL * point[1] / (DISTANCE - point[2])
            points.append({"id": name, "xyz": point.tolist(), "xy": [px, py],
                           "visible": bool(DISTANCE * point[2] > 1),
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    generate(parser.parse_args().destination)
