import unittest
from pipeline.gpu_vulkan_evidence import fnv1a64, summarize


class VulkanEvidenceTest(unittest.TestCase):
    def test_reports_fingerprint_matches_without_asserting_identity(self):
        shader = b'test shader'
        rows = [{'shader_hash': fnv1a64(shader), 'label': '', 'phase': 'decode',
                 'grid': [2048, 1, 1], 'duration_ns': 500000000},
                {'shader_hash': '0', 'label': 'other', 'phase': 'decode'}]
        result = summarize(rows, shader)
        self.assertEqual(result['dispatch_count'], 2)
        self.assertEqual(len(result['matching_fnv64_dispatches']), 1)
        self.assertEqual(result['nonempty_labels'], {'other': 1})
        self.assertEqual(result['gpu_clock_domain'], 'uncalibrated')
        self.assertIn('does not detect collisions', result['limitations'][0])

    def test_compares_recorded_module_with_reference(self):
        import tempfile
        from pathlib import Path
        shader = b'shader'
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / (fnv1a64(shader) + '.spv')).write_bytes(shader)
            evidence = summarize([], shader, directory)['recorded_spirv']
            self.assertTrue(evidence['byte_equal_to_reference'])
            self.assertTrue(evidence['fnv64_matches_filename'])

    def test_known_fnv_vector(self):
        self.assertEqual(fnv1a64(b'hello'), 'a430d84680aabd0b')
