from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'flow_matched'))
import render_fixed_video as video


class FixedCameraVideoTests(unittest.TestCase):
    def test_only_time_changes_camera_and_render_order_are_fixed(self):
        camera = SimpleNamespace(world_view_transform=torch.eye(4), full_proj_transform=torch.eye(4),
                                 fid=torch.tensor([.5]))
        transform = camera.world_view_transform.clone()
        calls, saved = [], []
        def render(actual_camera, cloud, pipe, bg, *offsets):
            self.assertIs(actual_camera, camera)
            calls.append(offsets[0])
            return {'render': offsets[0]}
        times = video.time_grid(0., .99, 120)
        with mock.patch.object(video, 'pose', side_effect=lambda deform, cloud, t: (t, 0, 0)) as pose:
            video.render_sequence(camera, None, None, None, None, times, render,
                                  lambda i, t, image: saved.append((i, t, image)))
        self.assertEqual(len(saved), 120)
        self.assertEqual(calls, times)
        self.assertEqual(saved[-1], (119, .99, .99))
        torch.testing.assert_close(camera.world_view_transform, transform)
        self.assertEqual(float(camera.fid), .5)
        self.assertEqual(pose.call_count, 120)

    def test_camera_choice_is_deterministic_and_same_name_reused(self):
        cameras = [SimpleNamespace(image_name='right', fid=torch.tensor([.8])),
                   SimpleNamespace(image_name='middle', fid=torch.tensor([.49]))]
        scene = SimpleNamespace(getTestCameras=lambda: cameras)
        self.assertEqual(video.select_camera(scene).image_name, 'middle')
        self.assertIs(video.select_camera(scene, 'right'), cameras[0])
        with self.assertRaises(ValueError):
            video.select_camera(scene, 'missing')
        with self.assertRaises(ValueError):
            video.time_grid(1., 0., 120)
