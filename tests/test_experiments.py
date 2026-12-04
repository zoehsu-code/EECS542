"""CPU regression tests; no rasterizer, external datasets, or LPIPS downloads."""
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flow_matched"))
import torch
from common import dump
from efficiency import FieldCalls, integration_reference
from evaluate import evaluate_tracks
from model import VelocityField, frozen_teacher, integrate, local_fm_loss
from train import controlled_source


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


class AdapterTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('D3G_CHECKOUT'), 'set D3G_CHECKOUT to validate pinned upstream adapter')
    def test_pinned_training_source(self):
        source = Path(os.environ['D3G_CHECKOUT'], 'train.py').read_text()
        changed = controlled_source(source)
        compile(changed, 'patched_train.py', 'exec')
        self.assertIn('experiment.loss(loss, gaussians, deform)', changed)
        self.assertIn('experiment.restore(dataset, gaussians, deform, scene)', changed)
        self.assertLess(changed.index('gaussians.optimizer.step()'), changed.index('experiment.save('))


if __name__ == '__main__':
    unittest.main()
