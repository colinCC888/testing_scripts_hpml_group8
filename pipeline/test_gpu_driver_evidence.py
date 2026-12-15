import unittest
from pipeline.gpu_driver_evidence import extract


class DriverEvidenceTest(unittest.TestCase):
    def test_only_same_process_pipeline_is_joined(self):
        lines = ['HPML_V3DV_PIPELINE pid=1 pipeline=abcd shader=1234\n',
                 'HPML_V3DV_CSD pid=1 cfg5=11111111 cfg6=22222222 pipeline=abcd local=32,1,1 groups=2048,1,1 base=0,0,0 kind=direct\n',
                 'HPML_V3DV_CSD pid=2 cfg5=11111111 cfg6=22222222 pipeline=abcd local=32,1,1 groups=2,1,1 base=0,0,0 kind=direct\n']
        result = extract(lines, '1234')
        self.assertEqual(len(result['dispatch_records']), 1)
        self.assertEqual(result['dispatch_records'][0]['record']['group_count'], [2048, 1, 1])

    def test_indirect_template_is_not_reported_as_actual(self):
        lines = ['HPML_V3DV_PIPELINE pid=1 pipeline=abcd shader=1234\n',
                 'HPML_V3DV_CSD pid=1 cfg5=11111111 cfg6=22222222 pipeline=abcd local=32,1,1 groups=1,1,1 base=0,0,0 kind=indirect_template\n']
        self.assertIsNone(extract(lines, '1234')['dispatch_records'][0]['record']['group_count'])
