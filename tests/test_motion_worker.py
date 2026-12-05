"""Exercise the actual batch script after Slurm relocates it to its spool."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class MotionWorkerTests(unittest.TestCase):
    def test_worker_uses_explicit_snapshot_after_slurm_relocation(self):
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / 'eecs542/config'
            config.mkdir(parents=True)
            activation = root / 'activate.sh'
            activation.write_text('python() {\n'
                '  [[ "$PWD" == "$EXPECTED_PROJECT" ]] || return 91\n'
                '  [[ -r "$1" ]] || return 92\n'
                '  printf "%s\\n" "$1" >> "$CALL_LOG"\n}\n')
            (config / 'environments.sh').write_text(
                'ENV_SCRIPT="' + str(activation) + '"\nD3G_CHECKOUT=/unused\nRM_CHECKOUT=/unused\n')
            suite = root / 'suite'
            suite.mkdir()
            (suite / 'runs.tsv').write_text('motion\trun_directory\nrotation\t/fake/run\n')
            spool = root / 'slurm/spool'
            spool.mkdir(parents=True)
            script = spool / 'slurm_script'
            shutil.copyfile(project / 'great_lakes/reevaluate_motion.sh', script)
            log = root / 'calls'
            environment = dict(os.environ, EECS542_SCRATCH=str(root),
                               EXPECTED_PROJECT=str(project), CALL_LOG=str(log))
            result = subprocess.run(['bash', str(script), '--worker', str(suite), str(project)],
                env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            calls = log.read_text().splitlines()
            self.assertEqual(calls.count('flow_matched/reevaluate_motion.py'), 4)
            self.assertEqual(calls[-1], 'flow_matched/summarize.py')
