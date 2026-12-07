import tempfile
import unittest
from pathlib import Path

from .capture import Capture, gpu_busy, trace_config


def request(rid, start, first, end, scored=True):
    return {'request_id': rid, 'scored': scored, 'start_ns': start, 'first_text_ns': first, 'end_ns': end}


class GpuBusyTest(unittest.TestCase):
    def test_busy_time_is_split_into_prefill_and_decode(self):
        jobs = [(0, 10), (20, 30), (60, 80)]
        rows, overall = gpu_busy(jobs, [request('a', 0, 40, 100)])
        self.assertEqual(rows['a'], {'gpu_busy_pct': 40.0, 'gpu_jobs': 3,
                                     'gpu_prefill_busy_pct': 50.0, 'gpu_decode_busy_pct': round(100 * 20 / 60, 3)})
        self.assertEqual(overall['gpu_busy_pct'], 40.0)

    def test_jobs_are_clipped_to_the_window_and_offset_applied(self):
        rows, _ = gpu_busy([(1005, 1015)], [request('a', 0, None, 10)], offset_ns=1000)
        self.assertEqual(rows['a']['gpu_busy_pct'], 50.0)
        self.assertNotIn('gpu_prefill_busy_pct', rows['a'])

    def test_overlapping_jobs_are_not_double_counted(self):
        rows, _ = gpu_busy([(0, 30), (20, 50)], [request('a', 0, None, 100)])
        self.assertEqual(rows['a']['gpu_busy_pct'], 50.0)

    def test_warmups_are_excluded_from_the_overall_figure(self):
        jobs = [(0, 10)]
        _, overall = gpu_busy(jobs, [request('w', 0, None, 10, scored=False), request('a', 20, None, 30)])
        self.assertEqual(overall['gpu_busy_pct'], 0.0)


class TraceConfigTest(unittest.TestCase):
    def test_only_available_events_and_monotonic_clock(self):
        config = trace_config([42], {'v3d:v3d_submit_csd', 'v3d:v3d_csd_irq', 'gpu_scheduler:drm_run_job'})
        self.assertIn('ftrace_events: "v3d/v3d_submit_csd"', config)
        self.assertIn('ftrace_events: "gpu_scheduler/drm_run_job"', config)
        self.assertNotIn('v3d_submit_cl', config)
        self.assertIn('primary_trace_clock: BUILTIN_CLOCK_MONOTONIC', config)
        self.assertIn('target_pid: 42', config)


class FakeQueryCapture(Capture):
    responses = {
        'GROUP BY name': [{'name': 'v3d_submit_csd', 'count': '2'}, {'name': 'v3d_csd_irq', 'count': '2'},
                          {'name': 'drm_run_job', 'count': '2'}],
        'GROUP BY p.pid': [{'pid': '42', 'process': 'litert-lm', 'count': '2'}],
        'perf_sample': [{'count': '7'}],
        'FROM stats': [],
        "GLOB 'request:*'": [{'name': 'request:a', 'ts': '1000'}],
        'EXTRACT_ARG': [],
        'LEAD(ts)': [{'start': '1000', 'end': '1050'}],
    }

    def query(self, sql):
        return next(rows for key, rows in self.responses.items() if key in sql)


class ValidateTest(unittest.TestCase):
    def make(self, out, backend='gpu'):
        capture = FakeQueryCapture(out, {'mode': 'trace'}, backend, lambda *a, **k: None)
        capture.processor = 'trace_processor_shell'
        capture.native_pids = [42]
        capture.requests = [request('a', 0, 50, 100)]
        return capture

    def test_cpu_trials_do_not_request_a_trace(self):
        with tempfile.TemporaryDirectory() as out:
            self.assertEqual(self.make(out, 'cpu').validate()['status'], 'not_requested')

    def test_complete_trace_reports_attribution_and_busy_time(self):
        with tempfile.TemporaryDirectory() as out:
            (Path(out) / 'trace.perfetto-trace').write_bytes(b'x')
            result = self.make(out).validate()
        self.assertEqual(result['status'], 'complete', result['errors'])
        self.assertEqual(result['checks']['gpu_litert_attribution'], 'confirmed')
        self.assertEqual(result['checks']['clock_offset_ns'], 1000)
        self.assertEqual(result['requests']['a']['gpu_busy_pct'], 50.0)
        self.assertEqual(result['gpu_prefill_busy_pct'], 100.0)
        self.assertEqual(result['checks']['gpu_job_pairing'], 'adjacent_events')

    def test_missing_trace_after_skip_is_reported_as_skipped(self):
        with tempfile.TemporaryDirectory() as out:
            capture = self.make(out)
            capture.skipped.append('sudo unavailable')
            self.assertEqual(capture.validate()['status'], 'skipped')


if __name__ == '__main__':
    unittest.main()
