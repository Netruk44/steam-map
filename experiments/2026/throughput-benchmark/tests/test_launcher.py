"""Exercise the shell launcher without loading models or creating environments."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class LauncherTests(unittest.TestCase):
    def run_launcher(self, backend, overrides):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copyfile(ROOT / 'run.sh', root / 'run.sh')
            stub = root / 'fake-python'
            stub.write_text(f'#!{sys.executable}\n'
                'import json, os, sys\n'
                'with open(os.environ["BENCHMARK_TEST_LOG"], "a") as out:\n'
                '    out.write(json.dumps(sys.argv[1:]) + "\\n")\n')
            stub.chmod(0o755)
            for environment in ['.venv-segment', '.venv-embed']:
                executable = root / environment / 'bin/python'
                executable.parent.mkdir(parents=True)
                executable.symlink_to(stub)
            env = os.environ.copy()
            for name in ['SEGMENT_MODEL', 'EMBED_MODEL', 'SEGMENT_QUANTIZATION', 'EMBED_BATCH_SIZE', 'EMBED_DTYPE', 'REQUIRE_OPTIMIZED_KERNELS']:
                env.pop(name, None)
            env.update(overrides)
            log = root / 'calls.jsonl'
            env['BENCHMARK_TEST_LOG'] = str(log)
            result = subprocess.run(['/bin/bash', 'run.sh', backend, 'baseline', '--limit', '8'],
                                    cwd=root, env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual(len(calls), 3)
            self.assertEqual(calls[0][:3], ['-u', 'benchmark.py', 'segment'])
            self.assertEqual(calls[1][:3], ['-u', 'benchmark.py', 'embed'])
            self.assertEqual(calls[2], ['compare.py', 'outputs/baseline'])
            self.assertEqual(calls[0][-2:], ['--limit', '8'])
            self.assertEqual(calls[1][-2:], ['--limit', '8'])
            self.assertEqual(calls[0][calls[0].index('--backend') + 1], 'mlx' if backend == 'mac' else 'cuda')
            self.assertEqual(calls[1][calls[1].index('--device') + 1], 'mps' if backend == 'mac' else 'cuda')
            return calls

    def test_no_optional_model_overrides(self):
        for backend in ['mac', 'cuda']:
            with self.subTest(backend=backend):
                calls = self.run_launcher(backend, {})
                self.assertNotIn('--model', calls[0])
                self.assertNotIn('--model', calls[1])

    def test_optional_paths_remain_single_literal_arguments(self):
        overrides = {'SEGMENT_MODEL': '/models/segment path/$(literal)',
                     'EMBED_MODEL': '/models/embedding path/with spaces'}
        for backend in ['mac', 'cuda']:
            with self.subTest(backend=backend):
                calls = self.run_launcher(backend, overrides)
                self.assertEqual(calls[0][calls[0].index('--model') + 1], overrides['SEGMENT_MODEL'])
                self.assertEqual(calls[1][calls[1].index('--model') + 1], overrides['EMBED_MODEL'])

    def test_kernel_requirement_forwarded_to_segmentation_only(self):
        calls = self.run_launcher('cuda', {'REQUIRE_OPTIMIZED_KERNELS': '1'})
        self.assertIn('--require-optimized-kernels', calls[0])
        self.assertNotIn('--require-optimized-kernels', calls[1])


if __name__ == '__main__':
    unittest.main()
