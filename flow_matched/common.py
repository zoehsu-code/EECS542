"""Upstream checkout and scene adapters shared by training and inference."""
import json
import subprocess
import sys
from pathlib import Path

D3G_PIN = "ac423728df780ee57a82025a6d7c4c7312fdf9bb"


def revision(checkout):
    return subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()


def activate(checkout):
    sys.path.insert(0, str(checkout))
    from scene.dataset_readers import sceneLoadTypeCallbacks
    original = sceneLoadTypeCallbacks["Blender"]

    def read_blender(*args):
        info = original(*args)
        if info.nerf_normalization["radius"] < 1e-6:
            # The synthetic fixed-camera sequence has zero camera-center spread.
            info.nerf_normalization["radius"] = 1.0
        return info

    sceneLoadTypeCallbacks["Blender"] = read_blender


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def read(path):
    return json.loads(Path(path).read_text())


def checkpoint_sh_degree(run, iteration, maximum):
    """Preserve upstream's degree schedule when a PLY loader activates all SHs."""
    checkpoint = run / "checkpoint.json"
    if checkpoint.is_file():
        state = read(checkpoint)
        if state["iteration"] == iteration:
            return state["active_sh_degree"]
    # Both pinned D3G and official ReMatching promote SH once every 1000 steps.
    return min(maximum, iteration // 1000)


def open_model(checkout, dataset, run, iteration):
    """Load Gaussian PLY and model weights at the same explicit iteration."""
    import argparse
    import torch
    metadata = run / "run.json"
    if metadata.is_file() and read(metadata)["checkout_revision"] != revision(checkout):
        raise ValueError("Prediction checkout must match the training checkout revision.")
    activate(checkout)
    install_calibrated_cameras(dataset)
    from arguments import ModelParams, PipelineParams
    from scene import DeformModel, GaussianModel, Scene

    parser = argparse.ArgumentParser()
    mp = ModelParams(parser)
    pp = PipelineParams(parser)
    args = parser.parse_args(["-s", str(dataset), "-m", str(run), "--eval", "--is_blender", "-r", "1"])
    data = mp.extract(args)
    config_file = run / "ode.json"
    if config_file.is_file():
        from model import ode_deformer
        DeformModel = ode_deformer(DeformModel, read(config_file))
    cloud = GaussianModel(data.sh_degree)
    scene = Scene(data, cloud, load_iteration=iteration, shuffle=False)
    cloud.active_sh_degree = checkpoint_sh_degree(run, iteration, cloud.max_sh_degree)
    deform = DeformModel(data.is_blender, data.is_6dof)
    deform.load_weights(str(run), iteration)
    deform.deform.eval()
    background = torch.zeros(3, device="cuda")
    return scene, cloud, deform, pp.extract(args), background


def install_calibrated_cameras(dataset):
    """Attach explicit intrinsics and COLMAP world-to-camera matrices for DyCheck."""
    camera_file = dataset / "calibration.json"
    if not camera_file.is_file():
        return
    import math
    import scene
    original = scene.cameraList_from_camInfos
    calibration = read(camera_file)

    def calibrated(infos, scale, args):
        cameras = original(infos, scale, args)
        for camera in cameras:
            entry = calibration[camera.image_name]
            width, height = camera.image_width, camera.image_height
            if [width, height] != entry["size"]:
                raise ValueError("DyCheck calibrated images must use original resolution.")
            device_matrix = camera.world_view_transform
            k = device_matrix.new_tensor(entry["K"])
            camera.FoVx = 2 * math.atan(width / (2 * k[0, 0].item()))
            camera.FoVy = 2 * math.atan(height / (2 * k[1, 1].item()))
            projection = camera.projection_matrix.T.clone()
            projection[0, 0] = 2 * k[0, 0] / width
            projection[1, 1] = 2 * k[1, 1] / height
            # The CUDA rasterizer maps NDC back to pixel-center coordinates.
            projection[0, 2] = (2 * k[0, 2] + 1) / width - 1
            projection[1, 2] = (2 * k[1, 2] + 1) / height - 1
            camera.world_view_transform = device_matrix.new_tensor(entry["w2c"]).T.contiguous()
            camera.projection_matrix = projection.T.contiguous()
            camera.full_proj_transform = camera.world_view_transform @ camera.projection_matrix
            camera.camera_center = camera.world_view_transform.inverse()[3, :3]
        return cameras

    scene.cameraList_from_camInfos = calibrated
