"""Interrupted-vs-continuous training equivalence, using real CPU Adam state."""
from copy import deepcopy
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'flow_matched'))
import recovery


class Cloud:
    def __init__(self, count=3):
        for name in recovery.PARAMETERS:
            setattr(self, name, torch.nn.Parameter(torch.randn(count, 3)))
        self.training_setup(None)
        self.max_radii2D = torch.arange(count, dtype=torch.float32)
        self.active_sh_degree = 2
        self.spatial_lr_scale = 5

    @property
    def get_xyz(self):
        return self._xyz

    def training_setup(self, opt):
        self.optimizer = torch.optim.Adam([getattr(self, k) for k in recovery.PARAMETERS], lr=.017)
        self.xyz_gradient_accum = torch.ones(len(self.get_xyz), 1)
        self.denom = torch.ones(len(self.get_xyz), 1) * 2


def components(root, count=3):
    cloud = Cloud(count)
    network = torch.nn.Module()
    network.add_module('velocity', torch.nn.Linear(3, 3))
    deform = SimpleNamespace(deform=network, optimizer=torch.optim.Adam(network.parameters(), lr=.023))
    teacher = deepcopy(network.velocity).eval().requires_grad_(False)
    experiment = SimpleNamespace(args=SimpleNamespace(output=root, method='m4'), identity={'method':'m4'},
        generator=torch.Generator().manual_seed(98), teacher=teacher,
        teacher_xyz=torch.randn(3, 3), elapsed=lambda: 42.)
    scene = SimpleNamespace(getTrainCameras=lambda: [SimpleNamespace(image_name=str(i)) for i in range(5)])
    return experiment, cloud, deform, scene


def step(experiment, cloud, deform, cameras, scene):
    if not cameras:
        cameras = scene.getTrainCameras().copy()
    camera = cameras.pop(random.randrange(len(cameras)))
    noise = np.random.random() + torch.rand(()).item() + torch.rand((), generator=experiment.generator).item()
    target = float(camera.image_name) + noise
    loss = sum((getattr(cloud, k) - target).square().sum() for k in recovery.PARAMETERS)
    loss = loss + deform.deform.velocity(cloud.get_xyz).square().sum()
    loss.backward()
    cloud.optimizer.step(); deform.optimizer.step()
    cloud.optimizer.zero_grad(set_to_none=True); deform.optimizer.zero_grad(set_to_none=True)
    cloud.xyz_gradient_accum += noise
    cloud.denom += 1
    cloud.max_radii2D += .1
    return cameras


class RecoveryTests(unittest.TestCase):
    def test_adam_rng_camera_buffers_and_original_teacher_resume_exactly(self):
        random.seed(14); np.random.seed(14); torch.manual_seed(14)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            experiment, cloud, deform, scene = components(root)
            original_teacher = deepcopy(experiment.teacher.state_dict())
            original_xyz = experiment.teacher_xyz.clone()
            cameras = None
            for _ in range(4):
                cameras = step(experiment, cloud, deform, cameras, scene)
            # Different current LR must survive instead of optimizer setup defaults.
            cloud.optimizer.param_groups[0]['lr'] = .003
            recovery.save(experiment, cloud, deform, 4, cameras)
            for _ in range(3):
                cameras = step(experiment, cloud, deform, cameras, scene)
            expected_params = {k: getattr(cloud, k).clone() for k in recovery.PARAMETERS}
            expected_network = deepcopy(deform.deform.state_dict())
            expected_buffers = {k: getattr(cloud, k).clone() for k in recovery.BUFFERS}
            # Simulate restart with a different initial point count and consumed RNG.
            restarted, new_cloud, new_deform, new_scene = components(root, count=1)
            restarted.resume_state = recovery.latest(root)
            recovery.restore(restarted, new_cloud, new_deform, None, new_scene)
            self.assertEqual(new_cloud.optimizer.param_groups[0]['lr'], .003)
            self.assertEqual(new_cloud.active_sh_degree, 2)
            self.assertFalse(restarted.teacher.training)
            self.assertTrue(all(not p.requires_grad for p in restarted.teacher.parameters()))
            for key, value in original_teacher.items():
                torch.testing.assert_close(restarted.teacher.state_dict()[key], value, rtol=0, atol=0)
            torch.testing.assert_close(restarted.teacher_xyz, original_xyz, rtol=0, atol=0)
            cameras = restarted.restored_cameras
            for _ in range(3):
                cameras = step(restarted, new_cloud, new_deform, cameras, new_scene)
            for key, value in expected_params.items():
                torch.testing.assert_close(getattr(new_cloud, key), value, rtol=0, atol=0)
            for key, value in expected_network.items():
                torch.testing.assert_close(new_deform.deform.state_dict()[key], value, rtol=0, atol=0)
            for key, value in expected_buffers.items():
                torch.testing.assert_close(getattr(new_cloud, key), value, rtol=0, atol=0)

    def test_interrupted_write_keeps_previous_and_two_snapshot_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            experiment, cloud, deform, scene = components(root)
            recovery.save(experiment, cloud, deform, 1000, None)
            with mock.patch.object(recovery.torch, 'save', side_effect=OSError('disk interrupted')):
                with self.assertRaises(OSError):
                    recovery.save(experiment, cloud, deform, 2000, None)
            self.assertEqual(recovery.latest(root)['iteration'], 1000)
            recovery.save(experiment, cloud, deform, 2000, None)
            recovery.save(experiment, cloud, deform, 3000, None)
            self.assertEqual(len(list((root/'recovery').glob('step_*.pth'))), 2)
            (root/'recovery/step_000003000.pth').write_bytes(b'broken')
            self.assertEqual(recovery.latest(root)['iteration'], 2000)

    def test_resume_evaluation_skips_completed_budgets_and_preserves_partial(self):
        import json
        import sweep
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run, output = root/'run', root/'sweep'
            run.mkdir(); output.mkdir()
            (run/'run.json').write_text(json.dumps({'method': 'm3'}))
            (run/'ode.json').write_text('{}')
            for n in [1, 2]:
                (output/f'euler_{n:03d}/evaluation').mkdir(parents=True)
            def metrics(n):
                return {'iteration': 40000, 'split': 'test', 'efficiency': {
                    'solver_config': {'method': 'euler', 'intervals': n}, 'mean_nfe': n}}
            (output/'euler_001/evaluation/metrics.json').write_text(json.dumps(metrics(1)))
            (output/'euler_002/evaluation/metrics.json').write_text('{')
            calls = []
            def execute(command, check):
                calls.append(command)
                if command[1].endswith('evaluate.py'):
                    target = Path(command[-1]); target.mkdir(parents=True)
                    (target/'metrics.json').write_text(json.dumps(metrics(2)))
            argv = ['sweep.py', str(root), str(root), str(run), str(output),
                    '--iteration', '40000', '--steps', '1', '2']
            with mock.patch.object(sys, 'argv', argv), mock.patch.object(sweep.subprocess, 'run', side_effect=execute):
                sweep.main()
            self.assertEqual(len(calls), 2)  # Only the interrupted budget is redone.
            self.assertTrue(list(output.glob('euler_002.interrupted-*')))
            self.assertEqual(len((output/'budgets.csv').read_text().splitlines()), 3)

    def test_resume_stage_normalizes_scratch_symlinks_before_identity_check(self):
        import json
        import resume_stage
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            real = root/'gpfs'; real.mkdir()
            alias = root/'scratch'; alias.symlink_to(real, target_is_directory=True)
            run = real/'teacher'; run.mkdir()
            (run/'run.json').write_text(json.dumps({'method': 'm3', 'checkout': str(real),
                'dataset': str(real), 'iterations': 30000}))
            argv = ['resume_stage.py', 'm3', str(alias), str(alias), str(alias/'teacher'),
                    '--iterations', '30000']
            with mock.patch.object(sys, 'argv', argv), \
                 mock.patch.object(resume_stage, 'latest', return_value={'iteration': 1000}), \
                 mock.patch.object(resume_stage.subprocess, 'run') as execute:
                resume_stage.main()
            command = execute.call_args[0][0]
            self.assertIn('--resume', command)
            self.assertEqual(command[3:6], [str(real), str(real), str(run)])
