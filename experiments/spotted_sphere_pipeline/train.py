"""Run pinned upstream D3G with the common sphere setup and optional loss hooks."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
PIN = "ac423728df780ee57a82025a6d7c4c7312fdf9bb"


def adapt(source):
    changes = [
        ("        loss.backward()", """        if iteration >= experiment.start:
            loss = loss + experiment.extra_loss(
                scene, viewpoint_cam, gaussians, deform, d_xyz, pipe, background, render, iteration
            )
        loss.backward()"""),
    ]
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f"Unsupported upstream train.py, expected one occurrence of {old!r}")
        source = source.replace(old, new)
    return source


class Experiment:
    def __init__(self, args):
        self.args = args
        self.start = args.start
        self.pact = None

    def extra_loss(self, scene, camera, gaussians, deform, displacement, pipe, background, render, iteration):
        xyz = gaussians.get_xyz
        result = xyz.new_zeros(())
        if self.args.group == "d3g":
            return result
        from rigid import center_loss
        result = result + self.args.rm_weight * center_loss(deform, xyz, camera.fid)
        if self.args.group != "rematching_pact":
            return result
        if self.pact is None:
            import torch
            from anchors import PACT
            self.pact = PACT(self.args.dataset)
            with torch.no_grad():
                reference = min(
                    (cam for cam in scene.getTrainCameras() if cam.image_name in self.pact.targets),
                    key=lambda cam: abs(cam.fid.item() - 0.5),
                )
                t = reference.fid.reshape(1, 1).expand(len(xyz), -1)
                dx, dr, ds = deform.step(xyz.detach(), t)
                reference_render = render(reference, gaussians, pipe, background, dx, dr, ds, False)
                self.pact.bind(reference, xyz + dx, gaussians.get_opacity, reference_render["radii"])
        return result + self.args.pact_weight * self.pact.loss(camera, xyz + displacement)


def main():
    import subprocess
    parser = argparse.ArgumentParser()
    parser.add_argument("checkout", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("group", choices=["d3g", "rematching", "rematching_pact"])
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--start", type=int, default=3500)
    parser.add_argument("--rm-weight", type=float, default=0.001)
    parser.add_argument("--pact-weight", type=float, default=0.01)
    args = parser.parse_args()
    if not 3000 <= args.start < args.iterations:
        parser.error("Require 3000 <= --start < --iterations.")
    actual = subprocess.check_output(["git", "-C", str(args.checkout), "rev-parse", "HEAD"], text=True).strip()
    if actual != PIN:
        parser.error(f"Expected upstream D3G commit {PIN}, got {actual}.")
    script = args.checkout / "train.py"
    code = compile(adapt(script.read_text()), str(script), "exec")
    sys.path[:0] = [str(args.checkout), str(ROOT / "baselines/rematching"), str(ROOT / "methods/pact")]
    from scene.dataset_readers import sceneLoadTypeCallbacks
    original = sceneLoadTypeCallbacks["Blender"]

    def read_sphere(*values):
        scene = original(*values)
        # A single fixed camera gives zero camera-center spread. Supply a common
        # scene extent in dataset units for upstream clone/prune thresholds.
        if scene.nerf_normalization["radius"] < 1e-6:
            scene.nerf_normalization["radius"] = 1.0
        return scene

    sceneLoadTypeCallbacks["Blender"] = read_sphere
    sys.argv = [str(script), "-s", str(args.dataset), "-m", str(args.output),
                "--eval", "--is_blender", "--iterations", str(args.iterations),
                "--save_iterations", str(args.iterations), "--test_iterations", "-1",
                "--densify_until_iter", str(args.start)]
    exec(code, {"__name__": "__main__", "__file__": str(script), "experiment": Experiment(args)})


if __name__ == "__main__":
    main()
