import unittest
from pipeline.gpu_shader_map import analyze


def event(name, ts, utid=1, **fields):
    return dict(name=name, ts=str(ts), utid=str(utid), tid=str(utid), pid='1',
                dev=fields.get('dev', '0'), seqno=fields.get('seqno', '[NULL]'),
                cfg5=fields.get('cfg5', '[NULL]'), cfg6=fields.get('cfg6', '[NULL]'),
                queue=fields.get('queue', '[NULL]'), client=fields.get('client', '[NULL]'),
                context=fields.get('context', '[NULL]'), fence=fields.get('fence', '[NULL]'))


def chain(cfg='1025118208'):
    return [event('v3d_submit_csd_ioctl', 10, cfg5=cfg, cfg6='42'),
            event('drm_sched_job_queue', 20, queue='v3d_csd', dev='v3d', client='5', context='3', fence='4'),
            event('drm_sched_job_run', 30, utid=2, queue='v3d_csd', dev='v3d', client='5', context='3', fence='4'),
            event('v3d_submit_csd', 40, utid=2, seqno='7'),
            event('v3d_csd_irq', 540, utid=3, seqno='7')]


class ShaderMapTest(unittest.TestCase):
    def test_chain_is_not_claimed_as_verified_shader(self):
        result = analyze(chain(), threshold_ns=400, loss_stats=[])
        self.assertEqual(result['paired_jobs'], 1)
        self.assertEqual(result['associated_jobs'], 1)
        self.assertEqual(result['slow_jobs'][0]['association']['confidence'], 'thread_and_fence_chain')
        self.assertEqual(result['slow_jobs'][0]['association']['status'], 'unconfirmed')
        self.assertIsNone(result['slow_jobs'][0]['shader_identity'])
        self.assertIsNone(result['slow_jobs'][0]['model_operation'])

    def test_failed_ioctl_before_next_does_not_steal_job(self):
        events = [event('v3d_submit_csd_ioctl', 1, cfg5='999')] + chain()
        result = analyze(events, threshold_ns=0, loss_stats=[])
        self.assertEqual(result['event_counts']['ioctls_without_one_csd_queue'], 1)
        self.assertEqual(result['slow_jobs'][0]['association']['cfg5'], 1025118208)

    def test_thread_and_run_mismatch_are_not_mapped(self):
        events = chain()
        events[1]['utid'] = '9'
        result = analyze(events, threshold_ns=0, loss_stats=[])
        self.assertEqual(result['associated_jobs'], 0)
        self.assertEqual(result['slow_jobs'][0]['association']['confidence'], 'unmatched')

    def test_reused_sequence_is_not_mapped(self):
        events = chain() + [event('v3d_submit_csd', 600, utid=2, seqno='7'),
                            event('v3d_csd_irq', 700, utid=3, seqno='7')]
        result = analyze(events, threshold_ns=0, loss_stats=[])
        self.assertEqual(result['associated_jobs'], 0)
        self.assertEqual(result['event_counts']['reused_hardware_sequences'], 1)

    def test_loss_reduces_confidence(self):
        result = analyze(chain(), threshold_ns=0, loss_stats=[{'name': 'lost'}])
        self.assertEqual(result['slow_jobs'][0]['association']['confidence'], 'limited')

    def test_skipped_cpu_sample_does_not_weaken_gpu_event_chain(self):
        warning = [{'name': 'perf_samples_skipped', 'value': '1'}]
        result = analyze(chain(), threshold_ns=0, loss_stats=warning)
        self.assertEqual(result['loss_stats'], warning)
        self.assertEqual(result['slow_jobs'][0]['association']['confidence'], 'thread_and_fence_chain')

class MesaLogTest(unittest.TestCase):
    def test_direct_dispatch_dimensions_require_unique_configuration(self):
        from pipeline.gpu_shader_map import attach_mesa_log
        report = analyze(chain(), threshold_ns=0, loss_stats=[])
        cfg5 = report['jobs'][0]['association']['cfg5']
        lines = ['HPML_V3DV_PIPELINE pid=1 pipeline=abcd shader=1234\n',
                 f'HPML_V3DV_CSD pid=1 cfg5={cfg5:08x} cfg6=0000002a pipeline=abcd local=32,1,1 groups=5,6,7 base=0,0,0 kind=direct\n']
        result = attach_mesa_log(report, lines)
        self.assertEqual(result['jobs'][0]['dispatch']['local_size'], [32, 1, 1])
        self.assertEqual(result['jobs'][0]['dispatch']['group_count'], [5, 6, 7])
        lines.append(lines[1].replace('groups=5,6,7', 'groups=8,6,7'))
        result = attach_mesa_log(report, lines)
        self.assertEqual(result['jobs'][0]['dispatch']['status'], 'ambiguous_reused_configuration')

    def test_indirect_template_does_not_report_runtime_dispatch(self):
        from pipeline.gpu_shader_map import attach_mesa_log
        report = analyze(chain(), threshold_ns=0, loss_stats=[])
        cfg5 = report['jobs'][0]['association']['cfg5']
        lines = ['HPML_V3DV_PIPELINE pid=1 pipeline=abcd shader=1234\n',
                 f'HPML_V3DV_CSD pid=1 cfg5={cfg5:08x} cfg6=0000002a pipeline=abcd local=32,1,1 groups=1,1,1 base=0,0,0 kind=indirect_template\n']
        result = attach_mesa_log(report, lines)
        self.assertIsNone(result['jobs'][0]['dispatch']['group_count'])
    def test_maps_keys_but_does_not_claim_verified_job(self):
        from pipeline.gpu_shader_map import attach_mesa_log
        report = analyze(chain(), threshold_ns=0, loss_stats=[])
        lines = ['HPML_V3DV_PIPELINE pid=1 pipeline=abcd shader=1234\n',
                 'HPML_V3DV_CSD pid=1 cfg5=3d1a1000 cfg6=0000002a pipeline=abcd\n']
        # The synthetic ioctl uses the same raw cfg5 value.
        report['jobs'][0]['association']['cfg5'] = int('3d1a1000', 16)
        result = attach_mesa_log(report, lines)
        self.assertEqual(result['jobs'][0]['shader_identity'], '1234')
        self.assertEqual(result['jobs'][0]['association']['status'], 'unconfirmed')
        self.assertEqual(result['jobs'][0]['shader_mapping_status'], 'mesa_keys_observed_job_link_unconfirmed')

    def test_reused_address_with_different_keys_is_ambiguous(self):
        from pipeline.gpu_shader_map import attach_mesa_log
        report = analyze(chain(), threshold_ns=0, loss_stats=[])
        cfg = report['jobs'][0]['association']['cfg5']
        lines = [f'HPML_V3DV_CSD pid=1 cfg5={cfg:08x} cfg6=0000002a pipeline=abcd\n',
                 f'HPML_V3DV_CSD pid=1 cfg5={cfg:08x} cfg6=0000002a pipeline=bbbb\n']
        attach_mesa_log(report, lines)
        self.assertEqual(report['jobs'][0]['shader_mapping_status'], 'ambiguous_cfg5')
        self.assertIsNone(report['jobs'][0]['shader_identity'])
