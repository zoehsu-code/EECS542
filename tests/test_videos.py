import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'flow_matched'))
from make_videos import aligned_frames


class VideoTests(unittest.TestCase):
    def test_aligns_saved_filenames_by_identity_and_rejects_time_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            for method in ('m1', 'm2', 'm3', 'm4'):
                prediction = run / method / 'prediction'
                prediction.mkdir(parents=True)
                frames = [{'name': 'later', 'time': .5, 'filename': '00000.png'},
                          {'name': 'early', 'time': 0., 'filename': '00001.png'}]
                if method == 'm2':
                    frames = [{'name': 'early', 'time': 0., 'filename': '00000.png'},
                              {'name': 'later', 'time': .5, 'filename': '00001.png'}]
                (prediction / 'frames.json').write_text(json.dumps({'split': 'test', 'frames': frames}))
            ordered, maps, _ = aligned_frames(run)
            self.assertEqual(ordered[0]['name'], 'early')
            self.assertEqual(maps['m1']['early']['filename'], '00001.png')
            self.assertEqual(maps['m2']['early']['filename'], '00000.png')
            path = run / 'm4/prediction/frames.json'
            manifest = json.loads(path.read_text())
            manifest['frames'][0]['time'] = .6
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'timestamps'):
                aligned_frames(run)
