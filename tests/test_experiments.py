"""CPU regression tests; no rasterizer, external datasets, or LPIPS downloads."""
import math
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flow_matched"))
import torch
from common import dump, checkpoint_sh_degree
from efficiency import FieldCalls, integration_reference
from evaluate import evaluate_tracks
from model import VelocityField, frozen_teacher, integrate, local_fm_loss
from train import controlled_source, Experiment


class SolverTests(unittest.TestCase):
    def test_exact_budget_nfe_and_zero_time(self):
        class Constant(torch.nn.Module):
            def forward(self, x, t):
                return torch.ones_like(x)
        field = Constant()
        for method, multiplier in [("euler", 1), ("midpoint", 2), ("rk4", 4)]:
            for budget in [1, 2, 5, 10, 20, 50]:
                counter = FieldCalls(field)
                result = integrate(field, torch.zeros(4, 3), 0, .53, budget,
                                   method=method, exact_steps=True)
                self.assertEqual(counter.count, budget * multiplier)
                torch.testing.assert_close(result, torch.full((4, 3), .53))
                counter.close()
            counter = FieldCalls(field)
            integrate(field, torch.zeros(1, 3), .2, .2, 10, method=method)
            self.assertEqual(counter.count, 0)
            counter.close()

    def test_partial_grid_and_reverse_rejection(self):
        field = lambda x, t: torch.ones_like(x)
        torch.testing.assert_close(integrate(field, torch.zeros(1, 3), .19, .53, 8),
                                   torch.full((1, 3), .34))
        for start, end, steps in [(1, 0, 2), (0, 1, 0), (0, float('nan'), 2), (0, 1, 1.5)]:
            with self.assertRaises(ValueError):
                integrate(field, torch.zeros(1, 3), start, end, steps)

    def test_curved_field_convergence(self):
        def rotation(x, t):
            return torch.stack((-x[:, 1], x[:, 0], x[:, 2] * 0), -1)
        x = torch.tensor([[1., 0., 0.]], dtype=torch.float64)
        truth = torch.tensor([[math.cos(1), math.sin(1), 0.]], dtype=x.dtype)
        for method in ["euler", "midpoint", "rk4"]:
            coarse = integrate(rotation, x, 0, 1, 2, method=method, exact_steps=True)
            fine = integrate(rotation, x, 0, 1, 20, method=method, exact_steps=True)
            self.assertLess((fine-truth).norm(), (coarse-truth).norm())

    def test_numerical_reference_uses_same_field(self):
        field = lambda x, t: x
        config = {"t0": 0.}
        deform = SimpleNamespace(solver_config=config, deform=SimpleNamespace(velocity=field),
            positions=lambda x, t: integrate(field, x, 0, t, 1, method="euler", exact_steps=True))
        result = integration_reference(deform, torch.ones(3, 3, dtype=torch.float64), [.5, 1.], 32, 2)
        self.assertGreater(result['integration_rmse'], .1)
        self.assertLess(result['reference_convergence_rmse'], 1e-6)
        self.assertEqual(result['reference_samples'], 2)

    def test_reconstruction_gradient_checkpointed(self):
        field = VelocityField(8)
        integrate(field, torch.zeros(2, 3), 0, .5, 4, checkpoint_steps=True).sum().backward()
        self.assertGreater(field.network[-1].bias.grad.norm(), 0)


class TeacherTests(unittest.TestCase):
    def test_secant_uses_physical_time_and_detaches(self):
        a = torch.zeros(2, 3, requires_grad=True)
        b = torch.ones(2, 3, requires_grad=True)
        exact = lambda x, t: torch.full_like(x, 4.)
        self.assertEqual(local_fm_loss(exact, a, b, .25, .5, torch.tensor([[.2], [.8]])).item(), 0.)
        student = VelocityField(8)
        local_fm_loss(student, a, b, .25, .5, torch.full((2, 1), .5)).backward()
        self.assertIsNone(a.grad)
        self.assertIsNone(b.grad)
        self.assertGreater(student.network[-1].bias.grad.norm(), 0)
        with self.assertRaises(ValueError):
            local_fm_loss(student, a, b, .5, .5, .5)

    def test_teacher_and_centers_do_not_follow_student_updates(self):
        student = VelocityField(8)
        xyz = torch.zeros(2, 3, requires_grad=True)
        teacher, canonical = frozen_teacher(student, xyz)
        before = {k: v.clone() for k, v in teacher.state_dict().items()}
        optimizer = torch.optim.SGD(student.parameters(), lr=.1)
        start = integrate(teacher, canonical, 0, .2, 4)
        end = integrate(teacher, canonical, 0, .4, 4)
        (local_fm_loss(student, start, end + 1, .2, .4, .5)).backward()
        optimizer.step()
        with torch.no_grad():
            xyz.add_(10)
        self.assertFalse(teacher.training)
        self.assertFalse(canonical.requires_grad)
        self.assertEqual(canonical.sum(), 0)
        for key, value in teacher.state_dict().items():
            torch.testing.assert_close(value, before[key])
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in teacher.parameters()))


class MotionTests(unittest.TestCase):
    def score(self, offset=0, slope=0, invisible=False):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            times = [0., .2, .7, 1.]
            rows = []
            for index, t in enumerate(times):
                rows.append({"file_path": f"r{index}.png", "split": "train" if index == 0 else "test",
                             "time": t, "points": [{"id": "p", "xyz": [2*t, 0, 0],
                             "visible": not(invisible and index == 2)}]})
            dump(data / 'landmarks.json', rows)
            tracks = [{"name": f"r{i}", "time": t, "xyz": [[2*t+offset+slope*t, 0, 0]]}
                      for i, t in enumerate(times) if i]
            pred = {"ids": ["p"], "reference": "r0", "reference_xyz": [[offset, 0, 0]], "tracks": tracks}
            return evaluate_tracks(data, pred, "test", tracks)[0]

    def test_motion_scoring_without_python38_math_dist(self):
        # Python 3.7 does not expose math.dist; no scoring path may require it.
        with mock.patch.object(math, "dist", create=True,
                               side_effect=AssertionError("math.dist is unavailable on Python 3.7")):
            result = self.score(offset=2)
        self.assertEqual(result["3d_epe"], 2)
        self.assertEqual(result["trajectory_rmse"], 2)
        self.assertAlmostEqual(result["displacement_3d_epe"], 0)

    def test_perfect_trajectory(self):
        result = self.score()
        for metric in ['3d_epe', 'displacement_3d_epe', 'trajectory_rmse', 'velocity_rmse']:
            self.assertEqual(result[metric], 0)

    def test_binding_bias_separate_from_displacement(self):
        result = self.score(offset=1)
        self.assertEqual(result['3d_epe'], 1)
        self.assertEqual(result['trajectory_rmse'], 1)
        self.assertAlmostEqual(result['displacement_3d_epe'], 0)
        self.assertAlmostEqual(result['velocity_rmse'], 0)

    def test_nonuniform_time_velocity(self):
        result = self.score(slope=3)
        self.assertAlmostEqual(result['velocity_rmse'], 3)
        self.assertAlmostEqual(result['trajectory_rmse'], math.sqrt(sum((3*t)**2 for t in [.2,.7,1])/3))

    def test_visibility_gap_not_bridged(self):
        result = self.score(invisible=True)
        self.assertIsNone(result['velocity_rmse'])
        self.assertEqual(result['valid_velocity_pairs'], 0)
        self.assertEqual(result['valid_point_times'], 2)


class CheckpointTests(unittest.TestCase):
    def test_sh_degree_uses_saved_state_or_upstream_schedule(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            self.assertEqual(checkpoint_sh_degree(run, 12, 3), 0)
            self.assertEqual(checkpoint_sh_degree(run, 1999, 3), 1)
            self.assertEqual(checkpoint_sh_degree(run, 6000, 3), 3)
            dump(run / "checkpoint.json", {"iteration": 12, "active_sh_degree": 2})
            self.assertEqual(checkpoint_sh_degree(run, 12, 3), 2)

    def test_matched_branches_restore_radius_buffer_and_isolated_teacher(self):
        for method in ("m3", "m4"):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as folder:
                base = Path(folder)
                state = {"cloud": {}, "deform": {}, "sh_degree": 1}
                torch.save(state, base / "optimizer.pth")
                cloud = SimpleNamespace(get_xyz=torch.zeros(5, 3),
                    optimizer=mock.Mock(), max_radii2D=torch.empty(0), active_sh_degree=3)
                field = VelocityField(8)
                deform = SimpleNamespace(deform=SimpleNamespace(velocity=field),
                    optimizer=mock.Mock(), load_weights=mock.Mock())
                scene = SimpleNamespace(getTrainCameras=lambda: [
                    SimpleNamespace(fid=torch.tensor(t)) for t in [0., .5, 1.]])
                experiment = Experiment.__new__(Experiment)
                experiment.args = SimpleNamespace(base_run=base, method=method)
                experiment.start, experiment.teacher = 10, None
                experiment.restore(None, cloud, deform, scene)
                self.assertEqual(cloud.active_sh_degree, 1)
                self.assertEqual(tuple(cloud.max_radii2D.shape), (5,))
                # The upstream training loop performs this even when pruning is off.
                visible = torch.tensor([True, False, True, True, False])
                cloud.max_radii2D[visible] = torch.maximum(cloud.max_radii2D[visible], torch.ones(3))
                if method == "m4":
                    self.assertTrue(all(not p.requires_grad for p in experiment.teacher.parameters()))
                    self.assertNotEqual(experiment.teacher_xyz.data_ptr(), cloud.get_xyz.data_ptr())
                else:
                    self.assertIsNone(experiment.teacher)


class DatasetTests(unittest.TestCase):
    def test_all_four_sphere_motions_have_disjoint_splits_and_metric_tracks(self):
        import importlib.util
        script = Path(__file__).resolve().parents[1] / "experiments/generate_spotted_sphere.py"
        spec = importlib.util.spec_from_file_location("sphere_generator", script)
        generator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(generator)
        from common import read
        with tempfile.TemporaryDirectory() as folder:
            for motion in ["rotation", "translation", "oscillation", "curved"]:
                destination = Path(folder) / motion
                generator.generate(destination, motion=motion, frequency=.5, frame_count=7)
                frames = [read(destination / ("transforms_" + split + ".json"))["frames"]
                          for split in ["train", "val", "test"]]
                names = [{r["file_path"] for r in rows} for rows in frames]
                self.assertFalse(names[0] & names[1] or names[0] & names[2] or names[1] & names[2])
                self.assertEqual([len(rows) for rows in frames], [3, 2, 2])
                truth = read(destination / "landmarks.json")
                self.assertEqual(len(truth), 7)
                self.assertTrue(all(len(row["points"]) == 4 for row in truth))
                self.assertTrue(all(len(point["xyz"]) == 3 for row in truth for point in row["points"]))


class RasterizerInterfaceTests(unittest.TestCase):
    def test_rejects_installed_package_without_densification_gradient_input(self):
        from check_cuda import require_rasterizer_interface
        class OldRasterizer:
            def forward(self, means3D, means2D, opacities):
                pass
        with self.assertRaisesRegex(RuntimeError, 'means2D_densify'):
            require_rasterizer_interface(SimpleNamespace(GaussianRasterizer=OldRasterizer))

    def test_accepts_pinned_rasterizer_interface(self):
        from check_cuda import require_rasterizer_interface
        class PinnedRasterizer:
            def forward(self, means3D, means2D, means2D_densify, opacities):
                pass
        require_rasterizer_interface(SimpleNamespace(GaussianRasterizer=PinnedRasterizer))


class PilotSuiteTests(unittest.TestCase):
    def test_four_motions_have_separate_teacher_dependency_graphs(self):
        import csv
        import json
        import subprocess
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fakebin = root / 'bin'
            fakebin.mkdir()
            calls = root / 'calls.json'
            sbatch = fakebin / 'sbatch'
            sbatch.write_text('#!' + sys.executable + '\n' +
                'import json, os, sys\n' +
                'from pathlib import Path\n' +
                'path = Path(os.environ["EECS542_TEST_CALLS"])\n' +
                'rows = json.loads(path.read_text()) if path.exists() else []\n' +
                'rows.append(sys.argv[1:])\n' +
                'path.write_text(json.dumps(rows))\n' +
                'print(1000 + len(rows))\n')
            sbatch.chmod(0o755)
            d3g, rm = root / 'd3g', root / 'rm'
            d3g.mkdir()
            (rm / 'rematching').mkdir(parents=True)
            (d3g / 'train.py').touch()
            (rm / 'rematching/arguments.conf').touch()
            activation = root / 'activate.sh'
            activation.write_text('# Test environment already active.\n')
            output = root / 'runs'
            project = Path(__file__).resolve().parents[1]
            env = dict(os.environ)
            env.update(PATH=str(fakebin) + os.pathsep + str(Path(sys.executable).parent) +
                       os.pathsep + env.get('PATH', ''), WARMUP='3000', EVAL_SPLIT='test',
                       EECS542_TEST_CALLS=str(calls))
            env.pop('SHAPE_OF_MOTION', None)
            env.pop('RM_ENV_SCRIPT', None)
            result = subprocess.run(['bash', str(project / 'great_lakes/submit_pilot_suite.sh'),
                'test_account', str(d3g), str(rm), str(activation), str(output)],
                env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            suite = next(output.glob('pilot_suite_*'))
            with (suite / 'runs.tsv').open() as file:
                rows = list(csv.DictReader(file, delimiter='\t'))
            motions = ['rotation', 'translation', 'oscillation', 'curved']
            self.assertEqual([row['motion'] for row in rows], motions)
            commands = json.loads(calls.read_text())
            self.assertEqual(len(commands), 20)
            for index, row in enumerate(rows):
                run = Path(row['run_directory'])
                jobs = [line.split() for line in (run / 'jobs.tsv').read_text().splitlines()]
                self.assertEqual([job[0] for job in jobs], ['m1', 'm2', 'teacher', 'm3', 'm4'])
                motion = json.loads((run / 'data/motion.json').read_text())
                self.assertEqual(motion['motion'], row['motion'])
                self.assertEqual(motion['frames'], 60)
                for stage, command in enumerate(commands[index*5:index*5+5]):
                    dependencies = [arg for arg in command if arg.startswith('--dependency=')]
                    expected = [] if stage == 0 else ['--dependency=afterok:' +
                               jobs[0 if stage in (1, 2) else 2][1]]
                    self.assertEqual(dependencies, expected)
                    payload = command[command.index(str(project / 'great_lakes/flow_job.sbatch')) + 1:]
                    self.assertEqual(payload[5], str(run))
                    self.assertEqual(payload[6], '8000' if stage == 2 else '10000')
                    self.assertEqual(payload[7], '3000')


class PilotReuseTests(unittest.TestCase):
    def test_pilot_reuses_validated_environment_without_submitting_preflight(self):
        import subprocess
        script = (Path(__file__).resolve().parents[1] / 'submit_eecs542.sh').read_text()
        start = script.index('if [[ "$mode" == smoke ]]; then\n    printf')
        code = script[start:script.index('log="$work/logs/', start)]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            activation = root / 'activate.sh'
            activation.write_text('export CONDA_PREFIX="$(dirname "${BASH_SOURCE[0]}")"\n')
            marker = root / '.eecs542-validated'
            marker.touch()
            wrapper = ('set -e; mode=pilot; ENV_SCRIPT="$1"; RM_ENV_SCRIPT="$1"; '
                       'sbatch() { echo UNEXPECTED_GPU_SUBMISSION; return 99; }; '
                       'source /dev/stdin')
            result = subprocess.run(['bash', '-c', wrapper, '_', str(activation)],
                input=code, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('no new GPU preflight', result.stdout)
            self.assertNotIn('UNEXPECTED_GPU_SUBMISSION', result.stdout)
            marker.unlink()
            result = subprocess.run(['bash', '-c', wrapper, '_', str(activation)],
                input=code, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('validation marker missing', result.stderr)


@contextmanager
def attribute_modules(modules):
    # patch.dict(sys.modules) restores the entire registry, removing unrelated
    # modules lazily imported by modern torch.assert_close inside this scope.
    # Native Torch libraries survive that removal and cannot be registered twice.
    missing = object()
    previous = {name: sys.modules.get(name, missing) for name in modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


class AttributeExportTests(unittest.TestCase):
    def test_explicit_signed_attributes_and_motion_bypass_ignored_rgb_override(self):
        from predict import attributes, sample_pixels
        calls = []
        class Settings:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)
        class Rasterizer:
            def __init__(self, raster_settings):
                self.settings = raster_settings
            def __call__(self, **kwargs):
                calls.append(kwargs)
                colors = kwargs['colors_precomp']
                weights = kwargs['opacities']
                image = (colors * weights).sum(0)[:, None, None].expand(3, 2, 2)
                return image, None, None
        module = SimpleNamespace(GaussianRasterizationSettings=Settings, GaussianRasterizer=Rasterizer)
        # The old implementation silently returned learned RGB for every attribute.
        ignored_override = mock.Mock(return_value={'render': torch.full((3, 2, 2), .7)})
        upstream = SimpleNamespace(render=ignored_override)
        cloud = SimpleNamespace(get_xyz=torch.tensor([[-1., .2, .4], [1., .6, .8]]),
            get_opacity=torch.tensor([[.2], [.3]]), get_scaling=torch.ones(2, 3),
            get_rotation=torch.zeros(2, 4), active_sh_degree=0,
            get_covariance=mock.Mock(return_value=torch.ones(2, 6)))
        camera = SimpleNamespace(image_height=2, image_width=2, FoVx=1., FoVy=1.,
            world_view_transform=torch.eye(4), full_proj_transform=torch.eye(4), camera_center=torch.zeros(3))
        pipe = SimpleNamespace(debug=False, compute_cov3D_python=False)
        with attribute_modules({'diff_gaussian_rasterization': module, 'gaussian_renderer': upstream}):
            alpha = attributes(camera, cloud, pipe, torch.zeros(3), (0., 0., 0.), torch.ones(2, 3))
            signed = torch.tensor([-2., .25, 1.5])
            image = attributes(camera, cloud, pipe, torch.zeros(3), (0., 0., 0.), signed.expand(2, 3))
            # Emulate an unrelated lazy import performed by torch assertions.
            lazy_name = '_eecs542_lazy_import_regression'
            self.addCleanup(sys.modules.pop, lazy_name, None)
            lazy_module = SimpleNamespace()
            sys.modules[lazy_name] = lazy_module
            torch.testing.assert_close(image, alpha * signed[:, None, None])
            before = attributes(camera, cloud, pipe, torch.zeros(3), (0., 0., 0.), cloud.get_xyz)
            shift = torch.tensor([.7, -.4, .2])
            after = attributes(camera, cloud, pipe, torch.zeros(3), (0., 0., 0.), cloud.get_xyz + shift)
            query = torch.tensor([[0., 0.]])
            actual_shift = sample_pixels((after - before) / alpha, query)[0]
            torch.testing.assert_close(actual_shift, shift)
            pipe.compute_cov3D_python = True
            attributes(camera, cloud, pipe, torch.zeros(3), (0., 0., 0.), cloud.get_xyz)
        self.assertIs(sys.modules[lazy_name], lazy_module)
        ignored_override.assert_not_called()
        self.assertIsNone(calls[-1]['scales'])
        self.assertIsNone(calls[-1]['rotations'])
        self.assertIsNotNone(calls[-1]['cov3D_precomp'])
        self.assertTrue(all(call['shs'] is None for call in calls))


class AdapterTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('D3G_CHECKOUT'), 'set D3G_CHECKOUT to validate pinned upstream adapter')
    def test_pinned_training_source(self):
        source = Path(os.environ['D3G_CHECKOUT'], 'train.py').read_text()
        changed = controlled_source(source)
        compile(changed, 'patched_train.py', 'exec')
        self.assertIn('experiment.loss(loss, gaussians, deform)', changed)
        self.assertIn('experiment.restore(dataset, gaussians, deform, scene, opt)', changed)
        self.assertLess(changed.index('gaussians.optimizer.step()'), changed.index('experiment.save('))


if __name__ == '__main__':
    unittest.main()
