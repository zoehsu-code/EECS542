"""Train M1, official M2, or the shared-M3 / controlled M3-M4 branches."""
import argparse
import os
from pathlib import Path
import random
import shutil
import sys
import time

from common import D3G_PIN, activate, dump, install_calibrated_cameras, read, revision


def replace_once(code, old, new):
    if code.count(old) != 1:
        raise RuntimeError(f"Unsupported upstream training API: {old!r}")
    return code.replace(old, new)


def controlled_source(code):
    changes = [
        ("    scene = Scene(dataset, gaussians)", 
         "    scene = Scene(dataset, gaussians, load_iteration=experiment.load_iteration, shuffle=False)"),
        ("    gaussians.training_setup(opt)", 
         "    gaussians.training_setup(opt)\n    experiment.restore(dataset, gaussians, deform, scene, opt)"),
        ("    viewpoint_stack = None", "    viewpoint_stack = getattr(experiment, 'restored_cameras', None)"),
        ("    for iteration in range(1, opt.iterations + 1):",
         "    for iteration in range(experiment.start + 1, opt.iterations + 1):"),
        ("        loss.backward()",
         "        loss = experiment.loss(loss, gaussians, deform)\n        loss.backward()"),
        ("""            if iteration in saving_iterations:
                print("\\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)
                deform.save_weights(args.model_path, iteration)

""", ""),
        ("            if iteration < opt.iterations:\n                gaussians.optimizer.step()",
         "            if iteration <= opt.iterations:\n                gaussians.optimizer.step()"),
        ("                deform.update_learning_rate(iteration)",
         "                deform.update_learning_rate(iteration)\n"
         "            if iteration in saving_iterations or iteration % experiment.args.checkpoint_every == 0:\n"
         "                experiment.save(dataset, gaussians, deform, scene, iteration, viewpoint_stack)"),
    ]
    for old, new in changes:
        code = replace_once(code, old, new)
    return code


class Experiment:
    def __init__(self, args):
        import torch
        self.args = args
        self.start = 0
        self.load_iteration = None
        self.generator = torch.Generator(device="cuda").manual_seed(args.seed + 313)
        self.teacher = None
        self.clock_start = time.perf_counter()
        self.previous_seconds = 0.
        self.identity = {k: str(getattr(args, k)) for k in
            ('method', 'dataset', 'checkout', 'iterations', 'warmup', 'seed', 'base_run',
             'fm_weight', 'fm_samples', 'densify_until')}
        self.identity['ode_config'] = args.ode_config
        self.resume_state = None
        if args.resume:
            from recovery import latest
            self.resume_state = latest(args.output)
            if self.resume_state is not None:
                if self.resume_state['identity'] != self.identity:
                    raise ValueError('Resume configuration differs from the checkpoint.')
                self.start = self.resume_state['iteration']
                self.previous_seconds = self.resume_state['training_seconds']
                return
            raise ValueError('No complete recovery checkpoint; refuse to overwrite this run.')
        if args.base_run:
            self.start = read(args.base_run / "checkpoint.json")["iteration"]
            self.load_iteration = self.start
            if self.start >= args.iterations:
                raise ValueError("Final iteration must exceed the common checkpoint iteration.")
            target = args.output / "point_cloud" / f"iteration_{self.start}"
            shutil.copytree(args.base_run / "point_cloud" / target.name, target)

    def restore(self, dataset, cloud, deform, scene, opt=None):
        import torch
        times = sorted({float(camera.fid.item()) for camera in scene.getTrainCameras()})
        if not times or times[0] < 0 or times[-1] > 1:
            raise ValueError("Expected normalized physical timestamps within [0,1].")
        self.times = times
        if hasattr(deform.deform, 'parameters'):
            summary = {'velocity_architecture': self.args.ode_config.get('velocity_architecture', 'compact'),
                       'velocity_parameters': sum(p.numel() for p in deform.deform.velocity.parameters()),
                       'total_deformation_parameters': sum(p.numel() for p in deform.deform.parameters())}
            dump(self.args.output / 'model_summary.json', summary)
            print('ODE architecture:', summary, flush=True)
        if getattr(self, 'resume_state', None) is not None:
            from recovery import restore
            restore(self, cloud, deform, opt, scene)
            self.resume_state = None  # Release the CPU snapshot after GPU state is restored.
            # Recreate final inference exports if timeout interrupted their write.
            if self.start == self.args.iterations:
                self.export(dataset, cloud, deform, scene, self.start)
            return
        if not self.args.base_run:
            return
        base = self.args.base_run
        deform.load_weights(str(base), self.start)
        state = torch.load(base / "optimizer.pth", map_location="cpu")
        cloud.optimizer.load_state_dict(state["cloud"])
        deform.optimizer.load_state_dict(state["deform"])
        cloud.active_sh_degree = state["sh_degree"]
        # Upstream load_ply leaves this buffer empty, but the loop still updates
        # it even with densification disabled in the matched continuations.
        cloud.max_radii2D = cloud.get_xyz.new_zeros(len(cloud.get_xyz))
        if self.args.method == "m4":
            from model import frozen_teacher
            self.teacher, self.teacher_xyz = frozen_teacher(deform.deform.velocity, cloud.get_xyz)
            if len(times) < 2:
                raise ValueError("Local FM requires at least two distinct training timestamps.")

    def loss(self, reconstruction, cloud, deform):
        if self.teacher is None:
            return reconstruction
        import torch
        from model import integrate, local_fm_loss
        config = self.args.ode_config
        k = int(torch.randint(len(self.times) - 1, (), device="cuda", generator=self.generator))
        a, b = self.times[k:k + 2]
        ids = torch.randint(len(self.teacher_xyz), (self.args.fm_samples,), device="cuda",
                            generator=self.generator)
        with torch.no_grad():
            reference = self.teacher_xyz[ids]
            x_a = integrate(self.teacher, reference, config["t0"], a, config["intervals"])
            x_b = integrate(self.teacher, reference, config["t0"], b, config["intervals"])
            alpha = torch.rand((len(ids), 1), device="cuda", generator=self.generator)
        fm = local_fm_loss(deform.deform.velocity, x_a, x_b, a, b, alpha)
        self.last_fm = float(fm.detach())
        self.loss_calls = getattr(self, "loss_calls", 0) + 1
        import json
        with (self.args.output / "fm_loss.jsonl").open("a") as file:
            file.write(json.dumps({"iteration": self.start + self.loss_calls,
                                   "fm_loss": self.last_fm,
                                   "reconstruction_loss": float(reconstruction.detach()),
                                   "weight": self.args.fm_weight, "t_start": a, "t_end": b}) + "\n")
        return reconstruction + self.args.fm_weight * fm

    def elapsed(self):
        return self.previous_seconds + time.perf_counter() - self.clock_start

    def save(self, dataset, cloud, deform, scene, iteration, cameras=None):
        from recovery import save
        save(self, cloud, deform, iteration, cameras)
        if iteration == self.args.iterations:
            self.export(dataset, cloud, deform, scene, iteration)

    def export(self, dataset, cloud, deform, scene, iteration):
        import torch
        scene.save(iteration)
        deform.save_weights(dataset.model_path, iteration)
        torch.save({"cloud": cloud.optimizer.state_dict(), "deform": deform.optimizer.state_dict(),
                    "sh_degree": cloud.active_sh_degree}, self.args.output / "optimizer.pth")
        dump(self.args.output / "checkpoint.json",
             {"iteration": iteration, "active_sh_degree": cloud.active_sh_degree,
              "last_fm_loss": getattr(self, "last_fm", None)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["m1", "m2", "m3", "m4"])
    parser.add_argument("checkout", type=lambda x: Path(x).resolve())
    parser.add_argument("dataset", type=lambda x: Path(x).resolve())
    parser.add_argument("output", type=lambda x: Path(x).resolve())
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=3000)
    parser.add_argument("--densify-until", type=int)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--base-run", type=lambda x: Path(x).resolve())
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--velocity-architecture", choices=["compact", "d3g_shared"])
    parser.add_argument("--intervals", type=int, default=8)
    parser.add_argument("--fm-weight", type=float, default=0.01)
    parser.add_argument("--fm-samples", type=int, default=2048)
    parser.add_argument("--rm-config", type=lambda x: Path(x).resolve())
    args = parser.parse_args()
    inherited = read(args.base_run / 'ode.json') if args.base_run else None
    if inherited is not None:
        architecture = inherited.get('velocity_architecture', 'compact')
        if args.velocity_architecture is not None and args.velocity_architecture != architecture:
            parser.error('Velocity architecture must match the frozen teacher.')
        args.velocity_architecture = architecture
    else:
        args.velocity_architecture = args.velocity_architecture or 'compact'
    if args.velocity_architecture == 'd3g_shared':
        args.width = 256
    if not 0 <= args.warmup < args.iterations or min(args.width, args.intervals, args.fm_samples) < 1:
        parser.error("Require 0 <= warmup < iterations and positive width, intervals and FM sample count.")
    if args.method == "m4" and (args.base_run is None or args.fm_weight <= 0):
        parser.error("M4 requires a common M3 --base-run and positive FM weight.")
    if args.base_run and args.method not in ("m3", "m4"):
        parser.error("Only the controlled ODE branches accept --base-run.")

    source_revision = revision(args.checkout)
    if args.method != "m2" and source_revision != D3G_PIN:
        parser.error(f"Expected D3G {D3G_PIN}, got {source_revision}.")
    if args.checkpoint_every < 1:
        parser.error('--checkpoint-every must be positive.')
    if args.resume and args.method not in ('m3', 'm4'):
        parser.error('Full recovery is implemented only for controlled ODE training.')
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        parser.error('Use a fresh run directory, or --resume for a controlled ODE recovery.')
    if args.resume:
        old = read(args.output / 'run.json')
        old.setdefault('velocity_architecture', 'compact')
        expected = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                    if k not in ('resume', 'checkpoint_every')}
        if any(old.get(k) != value for k, value in expected.items()):
            parser.error('Resume options differ from the original run.json.')
    import numpy as np
    import torch
    if not torch.cuda.is_available():
        parser.error("Training requires CUDA and the compiled upstream extensions.")
    config = {"width": args.width, "intervals": args.intervals, "t0": 0.0}
    if args.velocity_architecture == 'd3g_shared':
        config['velocity_architecture'] = 'd3g_shared'
    if args.base_run:
        config = inherited
        metadata = read(args.base_run / "run.json")
        if metadata["checkout_revision"] != source_revision:
            parser.error("Teacher and student must use the same upstream revision.")
        if metadata["method"] != "m3" or metadata["base_run"] is not None:
            parser.error("--base-run must be an original M3 teacher run.")
        expected = {"dataset": str(args.dataset), "warmup": args.warmup, "seed": args.seed}
        for key, value in expected.items():
            if metadata[key] != value:
                parser.error(f"Branch {key} must match its base checkpoint.")
    args.ode_config = config
    args.output.mkdir(parents=True, exist_ok=True)
    dump(args.output / "run.json", {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                                   "checkout_revision": source_revision})
    activate(args.checkout)
    install_calibrated_cameras(args.dataset)
    import scene
    from utils import general_utils
    original_safe_state = general_utils.safe_state

    def seed_state(quiet):
        original_safe_state(quiet)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    general_utils.safe_state = seed_state
    script = args.checkout / "train.py"
    source = script.read_text()
    globals_ = {"__name__": "__main__", "__file__": str(script)}
    extra = []
    if args.method in ("m3", "m4"):
        from model import ode_deformer
        dump(args.output / "ode.json", config)
        scene.DeformModel = ode_deformer(scene.DeformModel, config)
        source = controlled_source(source)
        globals_["experiment"] = Experiment(args)
        extra += ["--densify_until_iter", str(0 if args.base_run else
                  (args.densify_until if args.densify_until is not None else args.iterations))]
    if args.method == "m2":
        config_file = args.rm_config or args.checkout / "rematching" / "arguments.conf"
        shutil.copyfile(config_file, args.output / "rematching.conf")
        source = replace_once(source, '"./rematching/arguments.conf"', repr(str(args.output / "rematching.conf")))
    os.chdir(args.checkout)
    sys.argv = [str(script), "-s", str(args.dataset), "-m", str(args.output), "--eval",
                "--is_blender", "-r", "1", "--iterations", str(args.iterations),
                "--warm_up", str(args.warmup), "--save_iterations", str(args.iterations),
                "--test_iterations", "-1", "--port", "0", *extra]
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    exec(compile(source, str(script), "exec"), globals_)
    torch.cuda.synchronize()
    seconds = globals_["experiment"].elapsed() if args.method in ('m3', 'm4') else time.perf_counter() - started
    dump(args.output / "runtime.json", {"training_seconds": seconds,
                                        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()})


if __name__ == "__main__":
    main()
