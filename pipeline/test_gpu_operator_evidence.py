import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pipeline.gpu_operator_evidence import summarize


class OperatorEvidenceTest(unittest.TestCase):
    def test_does_not_invent_operator_or_shapes(self):
        report = {'jobs': [{'association': {'cfg5': 123, 'pid': 7},
                            'shader_identity': 'abcd', 'pipeline_identity': 'beef'}]}
        evidence = summarize(report, 123)
        self.assertEqual(evidence['matched_jobs'], 1)
        self.assertIsNone(evidence['model_operator'])
        self.assertIsNone(evidence['weight_shapes'])
        self.assertIsNone(evidence['quantization_format'])
        self.assertEqual(evidence['shader_modules'][0]['status'], 'same_run_spirv_unavailable')

    def test_spirv_requires_successful_matching_pid_and_size(self):
        report = {'jobs': [{'association': {'cfg5': 123, 'pid': 7},
                            'shader_identity': 'abcd', 'pipeline_identity': None}]}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'abcd.spv').write_bytes(b'spirv')
            wrong = ['HPML_V3DV_SPIRV pid=8 shader=abcd bytes=5 written=5 closed=0']
            self.assertEqual(summarize(report, 123, wrong, tmp)['shader_modules'][0]['status'],
                             'same_run_spirv_unavailable')
            lines = ['HPML_V3DV_SPIRV pid=7 shader=abcd bytes=5 written=5 closed=0']
            with patch('pipeline.gpu_operator_evidence.subprocess.run', return_value=Mock(stdout='OpExecutionMode %main LocalSize 32 1 1')):
                result = summarize(report, 123, lines, tmp)
            self.assertEqual(result['shader_modules'][0]['spirv_local_size'], [32, 1, 1])
