"""Render paired RGB images and export fixed-query 3D tracks."""
import argparse
import math
from pathlib import Path

from common import dump, open_model, read


def sample_pixels(image, xy):
    import torch.nn.functional as F
    height, width = image.shape[-2:]
    grid = 2 * xy / xy.new_tensor([width - 1, height - 1]) - 1
    return F.grid_sample(image[None], grid[None, None], align_corners=True)[0, :, 0].T


def attributes(camera, cloud, pipe, bg, offsets, colors):
    """Render explicit attributes, bypassing upstream's ignored override_color.

    The pinned upstream renderer initializes colors_precomp=None and tests that
    variable rather than override_color, so its override branch is unreachable.
    Use the SAME rasterizer and geometry, passing attributes explicitly as RGB.
    Signed coordinates must not be clamped or saved through an image encoder.
    """
    import torch
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    xyz = cloud.get_xyz
    if colors.shape != xyz.shape:
        raise ValueError("Attribute colors must have shape [number of Gaussians, 3].")
    settings = GaussianRasterizationSettings(
        image_height=int(camera.image_height), image_width=int(camera.image_width),
        tanfovx=math.tan(camera.FoVx * .5), tanfovy=math.tan(camera.FoVy * .5),
        bg=bg, scale_modifier=1., viewmatrix=camera.world_view_transform,
        projmatrix=camera.full_proj_transform, sh_degree=cloud.active_sh_degree,
        campos=camera.camera_center, prefiltered=False, debug=pipe.debug)
    rasterizer = GaussianRasterizer(raster_settings=settings)
    cov = cloud.get_covariance(1.) if pipe.compute_cov3D_python else None
    scales = None if cov is not None else cloud.get_scaling + offsets[2]
    rotations = None if cov is not None else cloud.get_rotation + offsets[1]
    screen = torch.zeros_like(xyz, requires_grad=True)
    return rasterizer(means3D=xyz + offsets[0], means2D=screen,
        means2D_densify=torch.zeros_like(xyz, requires_grad=True), shs=None,
        colors_precomp=colors.contiguous(), opacities=cloud.get_opacity,
        scales=scales, rotations=rotations, cov3D_precomp=cov)[0]


def pose(deform, cloud, t):
    xyz = cloud.get_xyz
    return deform.step(xyz.detach(), xyz.new_full((len(xyz), 1), t))


def sphere_tracks(dataset, output, scene, cloud, deform, pipe, bg, frames):
    import torch
    landmarks = read(dataset / "landmarks.json")
    refs = {Path(r["file_path"]).stem: r for r in landmarks if r["split"] == "train"}
    reference = min((cam for cam in scene.getTrainCameras() if cam.image_name in refs),
                    key=lambda cam: (abs(cam.fid.item() - 0.5), cam.image_name))
    row = refs[reference.image_name]
    points = [point for point in row["points"] if point["visible"]]
    if not points:
        raise ValueError("No visible reference landmarks.")
    xyz = cloud.get_xyz
    # Synthetic xy uses image corners as the origin. grid_sample uses pixel centers.
    xy = xyz.new_tensor([point["xy"] for point in points]) - 0.5
    offsets = pose(deform, cloud, reference.fid.item())
    alpha = sample_pixels(attributes(reference, cloud, pipe, bg, offsets, torch.ones_like(xyz)), xy)[:, :1]
    if (alpha <= 1e-6).any():
        raise ValueError("A reference query does not intersect the model; 3D EPE is undefined.")

    def query(centers):
        return (sample_pixels(attributes(reference, cloud, pipe, bg, offsets, centers), xy) / alpha).tolist()

    tracked = [{"name": frame["name"], "time": frame["time"],
                "xyz": query(xyz + pose(deform, cloud, frame["time"])[0])} for frame in frames]
    dump(output / "tracks.json", {"attribute_renderer": "direct_attributes_v2",
                                   "reference": reference.image_name,
                                   "ids": [point["id"] for point in points],
                                   "reference_xyz": query(xyz + offsets[0]), "tracks": tracked})


def straightness(scene, cloud, deform):
    import torch
    times = sorted({float(cam.fid.item()) for cam in scene.getTrainCameras()})
    xyz = cloud.get_xyz
    generator = torch.Generator(device="cuda").manual_seed(542)
    ids = torch.randperm(len(xyz), generator=generator, device="cuda")[:256]
    state = xyz[ids]
    ratios = []
    small = 0
    # Sample actual model rollouts, including both endpoints, on a fixed grid.
    for a, b in zip(times, times[1:]):
        count = max(8, math.ceil((b - a) * 32))
        times_to_sample = [a + (b - a) * j / count for j in range(count)] + [b]
        path = torch.stack([deform.positions(state, stamp) for stamp in times_to_sample])
        lengths = (path[1:] - path[:-1]).norm(dim=-1).sum(dim=0)
        chord = (path[-1] - path[0]).norm(dim=-1)
        keep = chord > 1e-5
        small += int((~keep).sum())
        ratios.extend((lengths[keep] / chord[keep]).tolist())
    return {"mean_path_length_ratio": sum(ratios) / len(ratios) if ratios else None,
            "valid_intervals": len(ratios), "near_zero_chord_intervals": small,
            "gaussians": len(ids), "chord_threshold": 1e-5}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "dataset", "run", "output"):
        parser.add_argument(name, type=lambda p: Path(p).resolve())
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--split", choices=["test", "val"], default="test")
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--solver", choices=["euler", "midpoint", "rk4"])
    parser.add_argument("--steps", type=int, help="Exact steps per canonical-to-target query.")
    parser.add_argument("--reference-steps", type=int, default=512)
    parser.add_argument("--reference-samples", type=int, default=256)
    parser.add_argument("--timing-repeats", type=int, default=3)
    args = parser.parse_args()
    if (args.steps is None) != (args.solver is None):
        parser.error("Supply --solver and --steps together.")
    if min(args.steps if args.steps is not None else 1, args.reference_steps, args.reference_samples, args.timing_repeats) < 1:
        parser.error("Step, sample and repeat counts must be positive.")
    from torchvision.utils import save_image
    import torch
    with torch.no_grad():
        scene, cloud, deform, pipe, bg = open_model(args.checkout, args.dataset, args.run, args.iteration)
        from gaussian_renderer import render
        from efficiency import FieldCalls, integration_reference, timed_call
        is_ode = hasattr(deform, "positions")
        if args.steps is not None:
            if not is_ode:
                raise ValueError("Solver overrides require an ODE checkpoint.")
            deform.solver_config.update(method=args.solver, intervals=args.steps, exact_steps=True)
        target = args.output
        target.mkdir(parents=True, exist_ok=False)
        (target / "rgb").mkdir()
        (target / "gt").mkdir()
        if args.split == "val":
            from arguments import ModelParams
            from scene.dataset_readers import readCamerasFromTransforms
            from utils.camera_utils import cameraList_from_camInfos
            config_parser = argparse.ArgumentParser()
            model = ModelParams(config_parser)
            config = model.extract(config_parser.parse_args(["-r", "1"]))
            cams = cameraList_from_camInfos(
                readCamerasFromTransforms(str(args.dataset), "transforms_val.json", False), 1.0, config)
        else:
            cams = scene.getTestCameras()
        if not cams:
            raise ValueError("No evaluation cameras.")
        manifest = []
        efficiency_rows = []
        # Warm the actual deformation and renderer before collecting measurements.
        warm = cams[0]
        render(warm, cloud, pipe, bg, *pose(deform, cloud, float(warm.fid.item())))
        for i, camera in enumerate(cams):
            t = float(camera.fid.item())
            measurements = []
            for _ in range(args.timing_repeats):
                counter = FieldCalls(deform.deform.velocity) if is_ode else None
                try:
                    offsets, deformation_seconds = timed_call(lambda: pose(deform, cloud, t), cloud.get_xyz.device)
                finally:
                    if counter is not None:
                        counter.close()
                rgb, render_seconds = timed_call(
                    lambda: render(camera, cloud, pipe, bg, *offsets)["render"], cloud.get_xyz.device)
                measurements.append({"nfe": counter.count if counter else None,
                                     "deformation_seconds": deformation_seconds,
                                     "inference_seconds": deformation_seconds + render_seconds})
            efficiency_rows.append({"name": camera.image_name, "time": t, "repeats": measurements})
            filename = f"{i:05d}.png"
            save_image(rgb, target / "rgb" / filename)
            save_image(camera.original_image[:3], target / "gt" / filename)
            manifest.append({"name": camera.image_name, "time": t, "filename": filename})
        dump(target / "frames.json", {"split": args.split, "iteration": args.iteration, "frames": manifest})
        all_measurements = [m for row in efficiency_rows for m in row["repeats"]]
        efficiency = {"device": str(cloud.get_xyz.device), "timing_repeats": args.timing_repeats,
                      "timing_scope": "deformation plus render; excludes file IO, tracks, references and warmup",
                      "per_frame": efficiency_rows,
                      "mean_inference_seconds": sum(m["inference_seconds"] for m in all_measurements) / len(all_measurements),
                      "mean_deformation_seconds": sum(m["deformation_seconds"] for m in all_measurements) / len(all_measurements),
                      "mean_nfe": sum(m["nfe"] for m in all_measurements) / len(all_measurements) if is_ode else None}
        if is_ode:
            efficiency["solver_config"] = dict(deform.solver_config)
            efficiency.update(integration_reference(deform, cloud.get_xyz,
                [f["time"] for f in manifest], args.reference_steps, args.reference_samples))
        dump(target / "efficiency.json", efficiency)
        if (args.dataset / "landmarks.json").is_file():
            sphere_tracks(args.dataset, target, scene, cloud, deform, pipe, bg, manifest)
        if args.diagnostics and hasattr(deform, "positions"):
            dump(target / "diagnostics.json", straightness(scene, cloud, deform))


if __name__ == "__main__":
    main()
