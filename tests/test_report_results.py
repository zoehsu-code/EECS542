import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'flow_matched'))
from report_results import displacement_series, motion_diagnostics


class ReportTests(unittest.TestCase):
    def test_static_prediction_and_visibility_use_same_fixed_ids(self):
        landmarks = [
            {'file_path': 'train/ref', 'points': [
                {'id': 'a', 'xyz': [2, 0, 0], 'visible': True},
                {'id': 'b', 'xyz': [9, 0, 0], 'visible': False}]},
            {'file_path': 'test/next', 'points': [
                {'id': 'b', 'xyz': [99, 0, 0], 'visible': True},
                {'id': 'a', 'xyz': [5, 0, 0], 'visible': True}]}]
        tracks = {'reference': 'ref', 'ids': ['a', 'b'],
                  'reference_xyz': [[20, 0, 0], [0, 0, 0]],
                  'tracks': [{'name': 'next', 'time': 1, 'xyz': [[20, 0, 0], [0, 0, 0]]}]}
        series = displacement_series(tracks, landmarks)
        result = motion_diagnostics(series)
        self.assertEqual(result['valid_reference_target_pairs'], 1)
        self.assertEqual(result['motion_amplitude_ratio'], 0)
        self.assertEqual(result['static_displacement_epe'], 3)
        tracks['tracks'][0]['xyz'][0] = [23, 0, 0]
        result = motion_diagnostics(displacement_series(tracks, landmarks))
        self.assertEqual(result['motion_amplitude_ratio'], 1)
