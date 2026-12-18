import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from .analyze import analyze, load
from .benchmark import plan
from .inputs import RESULTS, manifest


class ReproductionTests(unittest.TestCase):
    def test_order(self):
        for study, count in [('kv', 400), ('final', 1000), ('q3', 1600)]:
            path = RESULTS / (study + '.csv')
            if study == 'kv':
                path = RESULTS.parents[1] / 'kv-cache-study/translation/requests.csv'
            with path.open() as f:
                seen = {(int(r['block']), r['arm'], r['direction'], r['id'])
                        for r in csv.DictReader(f)}
            rows = manifest('q3' if study == 'q3' else 'ted')
            expected = {(block, arm, r['direction'], r['id'])
                        for block, arm, batch in plan(study, rows) for r in batch}
            self.assertEqual(len(expected), count)
            self.assertEqual(seen, expected)

    def test_published_results(self):
        for study, strings in [('q3', ['2.179 s', '7.186 s', '196.55 ms/round']),
                               ('final', ['28.97%', '15.32%', '4.10%', '4.57%',
                                          '[4.22, 4.44]', '[4.60, 4.83]'])]:
            stream = io.StringIO()
            with redirect_stdout(stream):
                analyze(study, RESULTS / (study + '.csv'))
            for expected in strings:
                self.assertIn(expected, stream.getvalue())

    def test_mismatch_and_incomplete_arm_rejected(self):
        lines = (RESULTS / 'final.csv').read_text().splitlines()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'bad.csv'
            path.write_text('\n'.join(lines[:-1]))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                load('final', path)
            digest = lines[1].split(',')[lines[0].split(',').index('output_sha256')]
            lines[1] = lines[1].replace(digest, '0'*64)
            path.write_text('\n'.join(lines))
            with self.assertRaisesRegex(ValueError, "output changed"):
                load('final', path)


if __name__ == '__main__':
    unittest.main()
