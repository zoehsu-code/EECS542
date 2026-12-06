import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]

class SubmissionTests(unittest.TestCase):
 def test_native_jobs_staging_and_dependency_without_gpu_submission(self):
  with tempfile.TemporaryDirectory() as temporary:
   root=Path(temporary);work=root/'eecs542';config=work/'config';config.mkdir(parents=True)
   activation=root/'activation.sh';activation.touch()
   (config/'environments.sh').write_text('ENV_SCRIPT="'+str(activation)+'"\n')
   data=root/'hook';data.mkdir()
   for split in ['train','test']:(data/('transforms_'+split+'.json')).write_text('{}')
   (data/'points3d.ply').write_text('original point cloud')
   binary=root/'bin';binary.mkdir();log=root/'calls'
   stub=binary/'sbatch';stub.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$MOCK_LOG"\necho $((500 + $(wc -l < "$MOCK_LOG")))\n');stub.chmod(0o755)
   env=dict(os.environ,EECS542_SCRATCH=str(root),PATH=str(binary)+':'+os.environ['PATH'],MOCK_LOG=str(log))
   result=subprocess.run(['bash',str(ROOT/'ode_only/submit_hook.sh'),str(data)],env=env,text=True,
                         stdout=subprocess.PIPE,stderr=subprocess.PIPE)
   self.assertEqual(result.returncode,0,result.stdout+result.stderr)
   lines=log.read_text().splitlines();self.assertEqual(len(lines),2)
   self.assertTrue(lines[0].endswith(' ode'))
   self.assertTrue(lines[1].endswith(' ode_fm'))
   self.assertNotIn('--dependency',lines[0]);self.assertIn('--dependency=afterok:501',lines[1])
   run=next((work/'runs/d3g_ode_only').iterdir())
   self.assertEqual((run/'data/points3d.ply').read_text(),'original point cloud')
   self.assertFalse((run/'data/points3d.ply').is_symlink())
   self.assertEqual((run/'jobs.tsv').read_text(),'ode 501\node_fm 502\n')
