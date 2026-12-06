import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'flow_matched'))
from package_fixed_video import REQUIRED, package


class VideoPackageTests(unittest.TestCase):
    def test_wrong_run_rejected_and_correct_archive_is_unique_and_verified(self):
        with tempfile.TemporaryDirectory() as temporary:
            run=Path(temporary)/'flow_new'
            folder=run/'fixed_video_unique/hook-fixed-camera';folder.mkdir(parents=True)
            for name in REQUIRED:
                (folder/name).write_bytes(b'fixture')
            manifest=folder/'manifest.json'
            metadata={'source_run':str(run.parent/'flow_old'),'iteration':40000,
                      'type':'fixed_camera_dense_time_render'}
            manifest.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError,'Wrong source run'):
                package(run,folder)
            metadata['source_run']=str(run.resolve())
            manifest.write_text(json.dumps(metadata))
            archive=package(run)
            self.assertIn('flow_new',archive.name)
            self.assertIn('fixed_video_unique',archive.name)
            with tarfile.open(archive) as stream:
                saved=json.load(stream.extractfile('hook-fixed-camera-flow_new/manifest.json'))
                self.assertEqual(saved,metadata)
            self.assertEqual(package(run,folder),archive)
            (folder/'m4.mp4').unlink()
            with self.assertRaisesRegex(ValueError,'Incomplete'):
                package(run,folder)
