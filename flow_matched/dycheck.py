"""Prepare a Shape of Motion iPhone scene and export its official evaluator format."""
import argparse
import math
from pathlib import Path
import sys

from common import dump, open_model, read
from predict import attributes, pose, sample_pixels


def prepare(args):
    import numpy as np
    from PIL import Image
    sys.path.insert(0, str(args.shape))
    from flow3d.data.colmap import get_colmap_camera_params

    train = read(args.source / "splits/train.json")
    val = read(args.source / "splits/val.json")
    if not train["frame_names"] or not val["frame_names"]:
        raise ValueError("A DyCheck scene needs both official train and validation views.")
    all_times = sorted(set(train["time_ids"]))
    start, stop = all_times[0], all_times[-1]
    if start == stop:
        raise ValueError("Single-time scene.")
    transforms = {}
    calibration = {}
    args.dataset.mkdir(parents=True, exist_ok=False)
    (args.dataset / "rgb").symlink_to(args.source / "rgb/1x", target_is_directory=True)
    cameras = str(args.source / "flow3d_preprocessed/colmap/sparse")
    for name, split in (("train", train), ("test", val)):
        names = split["frame_names"]
        if len(names) != len(split["time_ids"]):
            raise ValueError(f"Incomplete time metadata in {name}.")
        ks, w2cs = get_colmap_camera_params(cameras, [frame + ".png" for frame in names])
        scale = float(np.load(args.source / "flow3d_preprocessed/colmap/scale.npy").item())
        frames = []
        for frame_name, stamp, k, w2c in zip(names, split["time_ids"], ks, w2cs):
            if not start <= stamp <= stop:
                raise ValueError(f"DyCheck time {stamp} outside the official training span.")
            with Image.open(args.dataset / "rgb" / (frame_name + ".png")) as image:
                size = list(image.size)
            c2w = np.linalg.inv(w2c)
            c2w[:3, 3] *= scale
            w2c = np.linalg.inv(c2w)
            k = k[:3, :3]
            if abs(k[0, 1]) > 1e-6 or abs(k[1, 0]) > 1e-6:
                raise ValueError("Skewed intrinsics are unsupported by this rasterizer adapter.")
            calibration[frame_name] = {"K": k.tolist(), "w2c": w2c.tolist(), "size": size}
            frames.append({"file_path": "rgb/" + frame_name, "time": (stamp - start) / (stop - start),
                           "transform_matrix": (c2w @ np.diag([1, -1, -1, 1])).tolist()})
        angle = 2 * math.atan(size[0] / (2 * k[0, 0]))
        transforms[name] = {"camera_angle_x": angle, "frames": frames}
    for split, data in transforms.items():
        dump(args.dataset / f"transforms_{split}.json", data)
    dump(args.dataset / "calibration.json", calibration)


def export(args):
    import numpy as np
    import torch
    from torchvision.utils import save_image
    from itertools import product

    with torch.no_grad():
        scene, cloud, deform, pipe, bg = open_model(args.checkout, args.dataset, args.run, args.iteration)
        from gaussian_renderer import render
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "rgb").mkdir()
        for camera in scene.getTestCameras():
            offsets = pose(deform, cloud, camera.fid.item())
            save_image(render(camera, cloud, pipe, bg, *offsets)["render"],
                       args.output / "rgb" / (camera.image_name + ".png"))

        train = read(args.source / "splits/train.json")["frame_names"]
        camera_by_name = {cam.image_name: cam for cam in scene.getTrainCameras()}
        calibration = read(args.dataset / "calibration.json")
        paths = sorted((args.source / "keypoint/2x/train").glob("0_*.json"))
        if not paths:
            raise ValueError("Missing official query annotations.")
        names = [train[int(path.stem.split("_")[1])] for path in paths]
        cameras = [camera_by_name[name] for name in names]
        keypoints = [cloud.get_xyz.new_tensor(read(path)) for path in paths]
        centers = []
        depths = []
        for camera in cameras:
            offsets = pose(deform, cloud, camera.fid.item())
            centers.append(cloud.get_xyz + offsets[0])
            depth_colors = (centers[-1] @ camera.world_view_transform[:3, 2]
                            + camera.world_view_transform[3, 2])
            depth_image = attributes(camera, cloud, pipe, bg, offsets, depth_colors[:, None].expand(-1, 3))[0]
            alpha = attributes(camera, cloud, pipe, bg, offsets, torch.ones_like(centers[-1]))[0]
            depths.append((depth_image / alpha.clamp_min(1e-6)).cpu().numpy())
        tracks = []
        for source, target in product(range(len(cameras)), repeat=2):
            camera = cameras[source]
            offsets = pose(deform, cloud, camera.fid.item())
            target_transform = cameras[target].world_view_transform
            targets = centers[target] @ target_transform[:3, :3] + target_transform[3, :3]
            track_map = attributes(camera, cloud, pipe, bg, offsets, targets)
            pred = sample_pixels(track_map, keypoints[source][:, :2] * 2)
            inverse = target_transform.inverse()
            world = pred @ inverse[:3, :3] + inverse[3, :3]
            visible = (keypoints[source][:, 2] > 0.5) & (keypoints[target][:, 2] > 0.5)
            tracks.append(torch.where(visible[:, None], world, 0).cpu().numpy())
        np.savez(args.output / "keypoints.npz",
                 Ks=np.array([calibration[name]["K"] for name in names]),
                 w2cs=np.array([calibration[name]["w2c"] for name in names]),
                 pred_keypoints_3d=np.stack(tracks), pred_train_depths=np.stack(depths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="stage", required=True)
    for name, run in (("prepare", prepare), ("export", export)):
        sub = subs.add_parser(name)
        sub.set_defaults(run_stage=run)
        arguments = ("shape", "source", "dataset") if name == "prepare" else (
            "checkout", "source", "dataset", "run", "output")
        for argument in arguments:
            sub.add_argument(argument, type=lambda path: Path(path).resolve())
        if name == "export":
            sub.add_argument("--iteration", type=int, required=True)
    args = parser.parse_args()
    args.run_stage(args)


if __name__ == "__main__":
    main()
