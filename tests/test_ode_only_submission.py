import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class ODEOnlySubmissionTests(unittest.TestCase):
    def test_submits_only_teacher_then_two_branches(self):
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkout = root / 'checkout'; checkout.mkdir()
            (checkout / 'train.py').touch()
            dataset = root / 'hook'; dataset.mkdir()
            for name in ('train', 'test'):
                (dataset / ('transforms_' + name + '.json')).write_text('{}')
            activation = root / 'env.sh'; activation.touch()
            binary = root / 'bin'; binary.mkdir()
            log = root / 'submissions'
            stub = binary / 'sbatch'
            stub.write_text('#!/usr/bin/env bash\n'
                'printf "%s\\n" "$*" >> "$MOCK_LOG"\n'
                'echo $((700 + $(wc -l < "$MOCK_LOG")))\n')
            stub.chmod(0o755)
            result = subprocess.run(['bash', str(project / 'great_lakes/submit_flow.sh'),
                'test_account', str(checkout), str(checkout), str(activation),
                str(dataset), str(root / 'runs'), '30000', '40000'],
                env=dict(os.environ, ODE_ONLY='1', FLOW_TIME_LIMIT='08:00:00', PATH=str(binary)+':'+os.environ['PATH'], MOCK_LOG=str(log)),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            rows = log.read_text().splitlines()
            self.assertEqual(len(rows), 3)
            self.assertTrue(all('--time=08:00:00' in row for row in rows))
            self.assertNotIn('--dependency', rows[0])
            self.assertIn(' teacher ', rows[0])
            self.assertIn(' 30000 ', rows[0])
            for method, row in zip(('m3', 'm4'), rows[1:]):
                self.assertIn('--dependency=afterok:701', row)
                self.assertIn(' '+method+' ', row)
                self.assertIn(' 40000 ', row)
            run = next((root / 'runs').iterdir())
            self.assertEqual([r.split()[0] for r in (run/'jobs.tsv').read_text().splitlines()],
                             ['teacher', 'm3', 'm4'])
            log.unlink()
            result = subprocess.run(['bash', str(project / 'great_lakes/submit_flow.sh'),
                'test_account', str(checkout), str(checkout), str(activation),
                str(dataset), str(root / 'two_runs'), '30000', '40000'],
                env=dict(os.environ, ODE_ONLY='1', ODE_TWO_JOBS='1', FLOW_TIME_LIMIT='08:00:00',
                         PATH=str(binary)+':'+os.environ['PATH'], MOCK_LOG=str(log)),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            rows = log.read_text().splitlines()
            self.assertEqual(len(rows), 2)
            self.assertIn(' teacher_m3 ', rows[0])
            self.assertNotIn('--dependency', rows[0])
            self.assertIn(' m4 ', rows[1])
            self.assertIn('--dependency=afterok:701', rows[1])
            self.assertTrue(all('--time=08:00:00' in row for row in rows))

            # Re-submit into the SAME run, preserving data and prior job records.
            two_run = next((root / 'two_runs').iterdir())
            self.assertTrue((two_run / 'launch.env').is_file())
            (two_run / 'data/retained_marker').touch()
            log.unlink()
            result = subprocess.run(['bash', str(project / 'great_lakes/submit_flow.sh'),
                'test_account', str(checkout), str(checkout), str(activation),
                str(dataset), str(root / 'two_runs'), '30000', '40000'],
                env=dict(os.environ, ODE_ONLY='1', ODE_TWO_JOBS='1', RESUME_RUN=str(two_run),
                         FLOW_TIME_LIMIT='08:00:00', PATH=str(binary)+':'+os.environ['PATH'], MOCK_LOG=str(log)),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(len(list((root / 'two_runs').iterdir())), 1)
            self.assertTrue((two_run / 'data/retained_marker').exists())
            self.assertEqual(len((two_run / 'jobs.tsv').read_text().splitlines()), 4)
