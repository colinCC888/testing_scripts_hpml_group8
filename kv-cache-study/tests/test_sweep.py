"""Offline integration tests; fake CLI output is NOT Gemma performance data."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location("benchmark_sweep", ROOT / "benchmark_sweep.py")
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)

FAKE = r'''
import sys
args=sys.argv[1:]
if '--help' in args:
 print(' '.join('--backend --prefill-tokens --decode-tokens --max-num-tokens --cache --ringbuffers-local-attention --speculative-decoding --runs --cpu-thread-count'.split()))
 sys.exit(0)
def arg(k):
 return next(a.split('=',1)[1] for a in args if a.startswith(k+'='))
p=int(arg('--prefill-tokens')); d=int(arg('--decode-tokens')); k=int(arg('--max-num-tokens'))
backend=arg('--backend')
if p==777:
 print('failure',file=sys.stderr);sys.exit(3)
print('Backend                    :',backend)
print('Number of tokens in prefill:',p)
print('Number of tokens in decode :',d)
print('Max number of tokens       :',k)
print('Cache                      : disk')
print('Speculative decoding       : false')
print('Running warmup..')
print('Running iteration 1 of 1..')
print('----- Results -----')
print('Prefill speed:        %.2f tokens/s' % (115.0 + p/50))
print('Decode speed:         %.2f tokens/s' % (9.0-0.0002*k))
print('Init time:            0.7002 s')
print('Time to first token:  %.4f s' % (0.9+p/128))
'''


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.model = self.path / 'model.litertlm'
        self.model.write_bytes(b'placeholder')
        self.fake = self.path / 'fake_benchmark.py'
        self.fake.write_text(FAKE)
        self.output = self.path / 'out'
        self.base = ['--model', str(self.model), '--output', str(self.output),
                     '--command', f'{sys.executable} {self.fake}',
                     '--prefill', '128', '--decode', '16', '64',
                     '--kv-cache', '256', '512', '--threads', '4', '--repeats', '2']

    def test_plan_skips_invalid_combinations(self):
        parser = b.args_parser()
        a = parser.parse_args(self.base + ['--prefill', '128', '256', '--decode', '64', '128'])
        spec = b.make_spec(a)
        plan, skipped = b.make_plan(spec)
        self.assertGreater(len(skipped), 0)
        self.assertTrue(all(t['prefill_tokens'] + t['decode_tokens'] <= t['max_num_tokens'] for t in plan))
        self.assertEqual(len({t['trial_id'] for t in plan}), len(plan))

    def test_batch_gt_one_is_rejected(self):
        parser = b.args_parser()
        with self.assertRaisesRegex(ValueError, 'no request-batch-size flag'):
            b.make_spec(parser.parse_args(self.base + ['--batch-sizes', '1', '2']))

    def test_dry_run_no_io(self):
        self.assertEqual(b.main(self.base + ['--dry-run']), 0)
        self.assertFalse(self.output.exists())

    def test_checkpoint_resume_and_analysis(self):
        self.assertEqual(b.main(self.base + ['--max-trials', '2']), 0)
        first = json.loads((self.output / 'status.json').read_text())
        self.assertEqual(first['completed_trials'], 2)
        self.assertEqual(first['pending_trials'], 6)
        self.assertEqual(b.main(self.base), 0)
        end = json.loads((self.output / 'status.json').read_text())
        self.assertEqual((end['successful_trials'], end['pending_trials']), (8, 0))
        self.assertEqual(b.main(self.base), 0)
        self.assertEqual(json.loads((self.output / 'status.json').read_text())['successful_trials'], 8)
        p = subprocess.run([sys.executable, str(ROOT / 'analyze_sweep.py'), '--results', str(self.output)],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        analysis = (self.output / 'analysis.md').read_text()
        self.assertIn('KV-cache capacity', analysis)
        self.assertIn('TTFT', analysis)
        self.assertIn('No sufficiently repeated 4096-referenced comparisons', analysis)
        self.assertIn('capacity', analysis.lower())

    def test_plan_mismatch_refused(self):
        self.assertEqual(b.main(self.base + ['--max-trials', '1']), 0)
        self.assertEqual(b.main(self.base + ['--prefill', '256']), 1)

    def test_failed_trials_log_and_retry(self):
        failed_args = ['--model', str(self.model), '--output', str(self.output),
                       '--command', f'{sys.executable} {self.fake}',
                       '--prefill', '777', '--decode', '16', '--kv-cache', '1024',
                       '--threads', '4', '--repeats', '1']
        self.assertEqual(b.main(failed_args), 2)
        state = json.loads((self.output / 'status.json').read_text())
        self.assertEqual(state['failed_trials'], 1)
        record = next((self.output / 'trials').glob('*/record.json'))
        self.assertEqual(json.loads(record.read_text())['status'], 'error')
        self.assertEqual(b.main(failed_args + ['--rerun-failed']), 2)


if __name__ == '__main__':
    unittest.main()
