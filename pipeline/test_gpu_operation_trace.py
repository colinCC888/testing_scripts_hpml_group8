import hashlib
from pathlib import Path
import tempfile
import unittest

from pipeline.gpu_operation_trace import LABELS, blob, fields, packet, trace_packets, uint, write_trace


class OperationTraceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.trace = self.root / 'input.pftrace'
        self.output = self.root / 'output.pftrace'
        # Two minimal ftrace events, one for each endpoint.
        bundle = blob(2, uint(1, 100)) + blob(2, uint(1, 200))
        self.trace.write_bytes(packet(blob(1, bundle)))
        self.shader = next(iter(LABELS))
        self.report = {
            'trace_sha256': hashlib.sha256(self.trace.read_bytes()).hexdigest(),
            'loss_stats': [], 'mesa_key_mapping': {},
            'jobs': [{'submit_ts': 100, 'irq_ts': 200, 'device': 0, 'seqno': 7,
                      'shader_identity': self.shader, 'pipeline_identity': 'abc',
                      'shader_mapping_status': 'mesa_keys_observed_job_link_unconfirmed',
                      'association': {'confidence': 'thread_and_fence_chain', 'cfg5': 3}}],
        }
        self.report['mesa_key_mapping'] = {'status': 'diagnostic_only', 'jobs_by_status': {'mesa_keys_observed_job_link_unconfirmed': 1}}

    def test_writes_inferred_label_with_original_packet(self):
        self.assertEqual(write_trace(self.trace, self.output, self.report, 6), 1)
        with self.output.open('rb') as f:
            payloads = [payload for _, payload in trace_packets(f)]
        self.assertEqual(len(payloads), 4)  # descriptor, begin, end, original
        self.assertIn(LABELS[self.shader].encode(), self.output.read_bytes())
        self.assertIn(b'inferred, not confirmed', self.output.read_bytes())
        self.assertIn(self.trace.read_bytes(), self.output.read_bytes())

    def test_wrong_trace_and_existing_output_are_rejected(self):
        self.output.write_bytes(b'keep')
        with self.assertRaises(FileExistsError):
            write_trace(self.trace, self.output, self.report, 6)
        self.assertEqual(self.output.read_bytes(), b'keep')
        self.output.unlink()
        self.report['trace_sha256'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'does not match'):
            write_trace(self.trace, self.output, self.report, 6)
        self.assertFalse(self.output.exists())

    def test_missing_endpoint_removes_only_created_output(self):
        self.report['jobs'][0]['irq_ts'] = 300
        with self.assertRaisesRegex(ValueError, 'not found'):
            write_trace(self.trace, self.output, self.report, 6)
        self.assertFalse(self.output.exists())

    def test_unknown_or_ambiguous_shader_has_no_operation_name(self):
        self.report['jobs'][0]['association']['confidence'] = 'limited'
        write_trace(self.trace, self.output, self.report, 6)
        self.assertNotIn(LABELS[self.shader].encode(), self.output.read_bytes())
        self.assertIn(b'association unknown', self.output.read_bytes())

    def test_no_mesa_keys_cannot_produce_labeled_trace(self):
        self.report['mesa_key_mapping'] = {'status': 'diagnostic_only', 'jobs_by_status': {}}
        with self.assertRaisesRegex(ValueError, 'No matching same-run Mesa shader keys'):
            write_trace(self.trace, self.output, self.report, 6)
        self.assertFalse(self.output.exists())

    def test_lossy_trace_cannot_produce_labels(self):
        self.report['loss_stats'] = [{'name': 'data_loss', 'value': 1}]
        with self.assertRaisesRegex(ValueError, 'data loss'):
            write_trace(self.trace, self.output, self.report, 6)
        self.assertFalse(self.output.exists())

    def test_skipped_cpu_sample_does_not_block_gpu_labels(self):
        self.report['loss_stats'] = [{'name': 'perf_samples_skipped', 'value': 1}]
        self.assertEqual(write_trace(self.trace, self.output, self.report, 6), 1)
