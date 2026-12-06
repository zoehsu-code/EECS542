from pathlib import Path
import json
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'flow_matched'))
from audit_configs import defaults, namespace, stage, vertex_count


class ConfigAuditTests(unittest.TestCase):
    def test_reads_literals_without_importing_or_executing_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'arguments.py'
            source.write_text("raise RuntimeError('must not execute')\nclass OptimizationParams:\n"
                "    def __init__(self, parser):\n        self.iterations = 40_000\n"
                "        self.densify_until_iter = 15_000\n        self._resolution = -1\n")
            result = defaults(source, 'OptimizationParams')
            self.assertEqual(result['densify_until_iter'], 15000)
            self.assertEqual(result['resolution'], -1)
            config = root/'cfg_args'
            config.write_text("Namespace(source_path='/data/hook', eval=True, resolution=1)")
            self.assertEqual(namespace(config)['source_path'], '/data/hook')
            config.write_text("Namespace(source_path=__import__('os').system('false'))")
            with self.assertRaises(ValueError):
                namespace(config)

    def test_effective_teacher_and_branch_densification_are_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, iterations, base in [('teacher',30000,None), ('m4',40000,'/teacher')]:
                path = root/name; path.mkdir()
                (path/'run.json').write_text(json.dumps({'method': 'm4' if base else 'm3',
                    'iterations': iterations, 'warmup': 3000, 'base_run': base, 'densify_until': None}))
                settings = stage(path, {'densify_until_iter':15000})
                self.assertEqual(settings['effective_optimization_inferred_from_wrapper_and_current_checkout']
                                 ['densify_until_iter'], 0 if base else 30000)
            ply = root/'sample.ply'
            ply.write_bytes(b'ply\nformat binary_little_endian 1.0\nelement vertex 123\nend_header\n')
            self.assertEqual(vertex_count(ply), 123)
