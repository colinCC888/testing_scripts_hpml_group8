import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pipeline.profiling import Capture, trace_config


class TraceConfigTest(unittest.TestCase):
    def test_v3d_scheduler_capture_includes_csd_and_reset_events(self):
        config = trace_config(gpu_scheduler=True)
        self.assertIn('fill_policy: RING_BUFFER', config)

        for event in (
            'gpu_scheduler/drm_sched_job',
            'gpu_scheduler/drm_run_job',
            'gpu_scheduler/drm_sched_process_job',
            'v3d/v3d_submit_cl',
            'v3d/v3d_rcl_irq',
            'gpu_scheduler/drm_sched_job_queue',
            'gpu_scheduler/drm_sched_job_run',
            'gpu_scheduler/drm_sched_job_done',
            'v3d/v3d_submit_csd',
            'v3d/v3d_csd_irq',
            'v3d/v3d_reset_begin',
            'v3d/v3d_reset_end',
        ):
            with self.subTest(event=event):
                self.assertIn(f'ftrace_events: "{event}"', config)

    def test_v3d_events_are_not_enabled_for_non_gpu_capture(self):
        config = trace_config()

        self.assertNotIn('gpu_scheduler/drm_sched_job_queue', config)
        self.assertNotIn('v3d/v3d_submit_csd', config)

    def test_cpu_sampling_is_limited_to_the_server_process_tree(self):
        config = trace_config(native_pids=[321, 123], cpu_sample_frequency_hz=49)

        self.assertIn('name: "linux.perf"', config)
        self.assertIn('frequency: 49 timestamp_clock: PERF_CLOCK_MONOTONIC', config)
        self.assertIn('target_pid: 123 target_pid: 321', config)
        self.assertIn('user_frames: UNWIND_DWARF', config)


class RequestPhaseMarkersTest(unittest.TestCase):
    def test_client_phase_proxies_split_at_first_text(self):
        with tempfile.TemporaryDirectory() as directory:
            capture = Capture(directory, {'mode': 'local'}, 'cpu', lambda *_args, **_kwargs: None)
            first_text_ns = 200

            with capture.request_span('trial:dataset:example'):
                capture.first_text('trial:dataset:example', first_text_ns)

            markers = {marker['name']: marker for marker in capture.markers}
            prefill = markers['phase_proxy:prefill:trial:dataset:example']
            decode = markers['phase_proxy:decode:trial:dataset:example']
            self.assertEqual(prefill['end_monotonic_ns'], first_text_ns)
            self.assertEqual(decode['start_monotonic_ns'], first_text_ns)
            self.assertIn('pipeline:request:trial:dataset:example', markers)


class CaptureWithoutTraceProcessorTest(unittest.TestCase):
    def test_missing_processor_does_not_disable_trace_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / 'trace_marker'
            marker.touch()
            capture = Capture(
                directory,
                {
                    'mode': 'trace',
                    'tracebox': 'tracebox',
                    'trace_processor': 'trace_processor_shell',
                    'trace_marker': str(marker),
                },
                'gpu',
                lambda *_args, **_kwargs: None,
            )

            def resolve_executable(value):
                if value == 'tracebox':
                    return '/usr/bin/tracebox'
                raise ValueError(f'Executable unavailable: {value}')

            with patch.object(Capture, '_gpu_preflight'), \
                    patch('pipeline.profiling.Path.home', return_value=Path(directory)), \
                    patch('pipeline.profiling.platform.system', return_value='Linux'), \
                    patch('pipeline.profiling.executable', side_effect=resolve_executable):
                capture.preflight()

            self.assertTrue(capture.tracing)
            self.assertIsNone(capture.processor)
            self.assertIn('trace_processor_shell', capture.processor_unavailable_reason)

    def test_raw_trace_is_reported_as_captured_but_unvalidated(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'trace.perfetto-trace').write_bytes(b'trace')
            capture = Capture(
                directory,
                {'mode': 'trace'},
                'gpu',
                lambda *_args, **_kwargs: None,
            )
            capture.processor_unavailable_reason = 'trace_processor_shell unavailable'

            result = capture.validate()

            self.assertEqual(result['status'], 'captured_unvalidated')
            self.assertEqual(result['scope'],
                             'raw Perfetto capture; SQL validation and summaries unavailable')


class CaptureWithoutTraceMarkerTest(unittest.TestCase):
    def test_marker_probe_permission_error_does_not_skip_native_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / 'trace_marker'
            emitted = []
            capture = Capture(
                directory,
                {
                    'mode': 'trace',
                    'tracebox': 'tracebox',
                    'trace_processor': 'trace_processor_shell',
                    'trace_marker': str(marker),
                },
                'gpu',
                lambda event, **fields: emitted.append((event, fields)),
            )
            original_exists = Path.exists

            def deny_marker_probe(path):
                if path == marker:
                    raise PermissionError(f'permission denied: {path}')
                return original_exists(path)

            def resolve_executable(value):
                if value == 'tracebox':
                    return '/usr/bin/tracebox'
                raise ValueError(f'Executable unavailable: {value}')

            with patch.object(Capture, '_gpu_preflight'), \
                    patch('pipeline.profiling.Path.home', return_value=Path(directory)), \
                    patch('pipeline.profiling.platform.system', return_value='Linux'), \
                    patch('pipeline.profiling.executable', side_effect=resolve_executable), \
                    patch.object(Path, 'exists', new=deny_marker_probe):
                capture.preflight()

            self.assertTrue(capture.tracing)
            self.assertIsNone(capture.marker_path)
            self.assertIn('PermissionError', capture.marker_unavailable_reason)
            events = [event for event, _ in emitted]
            self.assertIn('trace_markers_unavailable', events)
            self.assertNotIn('profiling_skipped', events)

    def test_marker_open_permission_error_does_not_skip_capture_startup(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / 'trace_marker'
            marker.touch()
            emitted = []
            capture = Capture(
                directory,
                {'mode': 'trace', 'trace_marker': str(marker)},
                'gpu',
                lambda event, **fields: emitted.append((event, fields)),
            )
            process = Mock()
            process.pid = 123
            process.poll.return_value = None
            capture.marker_path = marker
            capture.tracebox = '/usr/bin/tracebox'
            capture.preflight = Mock()
            capture.monitor.__enter__ = Mock(return_value=capture.monitor)
            capture._start = Mock(return_value=process)

            original_open = Path.open

            def deny_marker(path, *args, **kwargs):
                if path == marker:
                    raise PermissionError('permission denied')
                return original_open(path, *args, **kwargs)

            capture._process_tree_pids = Mock(return_value=[123])
            with patch.object(Path, 'open', new=deny_marker), \
                    patch('pipeline.profiling.os.pipe', return_value=(10, 11)), \
                    patch('pipeline.profiling.os.close'), \
                    patch('pipeline.profiling.os.read', return_value=b'\x00'), \
                    patch('pipeline.profiling.select.select', return_value=([10], [], [])):
                capture.__enter__()
                self.assertIsNone(capture.trace)
                capture.start_trace(process.pid)

            self.assertTrue(capture.tracing)
            self.assertIsNotNone(capture.trace)
            self.assertIsNone(capture.marker_file)
            self.assertIn('PermissionError', capture.marker_unavailable_reason)
            events = [event for event, _ in emitted]
            self.assertIn('trace_markers_unavailable', events)
            self.assertIn('capture_ready', events)
            self.assertNotIn('profiling_skipped', events)
            capture.log.close()

    def test_marker_open_permission_error_keeps_native_capture_enabled(self):
        with tempfile.TemporaryDirectory() as directory:
            capture = Capture(directory, {'mode': 'trace'}, 'gpu', lambda *_args, **_kwargs: None)
            capture.marker_path = Path(directory) / 'trace_marker'

            with patch.object(Path, 'open', side_effect=PermissionError('permission denied')):
                capture._open_marker()

            self.assertTrue(capture.tracing)
            self.assertIsNone(capture.marker_file)
            self.assertIn('PermissionError', capture.marker_unavailable_reason)

    def test_missing_trace_marker_keeps_raw_gpu_capture_available(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / 'trace_marker'
            emitted = []
            capture = Capture(
                directory,
                {
                    'mode': 'trace',
                    'tracebox': 'tracebox',
                    'trace_processor': 'trace_processor_shell',
                    'trace_marker': str(marker),
                },
                'gpu',
                lambda event, **fields: emitted.append((event, fields)),
            )

            def resolve_executable(value):
                if value == 'tracebox':
                    return '/usr/bin/tracebox'
                raise ValueError(f'Executable unavailable: {value}')

            with patch.object(Capture, '_gpu_preflight'), \
                    patch('pipeline.profiling.Path.home', return_value=Path(directory)), \
                    patch('pipeline.profiling.platform.system', return_value='Linux'), \
                    patch('pipeline.profiling.executable', side_effect=resolve_executable):
                capture.preflight()

            self.assertTrue(capture.tracing)
            self.assertIsNone(capture.marker_path)
            self.assertIn('trace_marker', capture.marker_unavailable_reason)
            self.assertIn('trace_markers_unavailable', [event for event, _ in emitted])

            (Path(directory) / 'trace.perfetto-trace').write_bytes(b'trace')
            result = capture.validate()

            self.assertEqual(result['status'], 'captured_unvalidated')
            self.assertIn('trace_marker', result['validation_skipped_reason'])
            self.assertIn('trace_processor_shell', result['validation_skipped_reason'])


class GpuValidationTest(unittest.TestCase):
    def test_skipped_cpu_sample_preserves_gpu_checks_and_warning(self):
        for include_gpu, other_loss, expected in [(True, False, 'captured_unvalidated'),
                                                  (False, False, 'failed'),
                                                  (True, True, 'failed')]:
            with self.subTest(include_gpu=include_gpu, other_loss=other_loss), tempfile.TemporaryDirectory() as directory:
                (Path(directory) / 'trace.perfetto-trace').write_bytes(b'trace')
                capture = Capture(directory, {'mode': 'trace'}, 'gpu', lambda *a, **k: None)
                capture.processor = 'processor'
                capture.marker_unavailable_reason = 'no marker'
                capture.native_pids = [123]
                def query(sql):
                    if 'FROM perf_sample' in sql:
                        return [{'count': '10', 'callstacks': '10'}]
                    if 'FROM sched JOIN' in sql:
                        return [{'count': '10'}]
                    if 'FROM stats' in sql:
                        return [{'name': 'perf_samples_skipped', 'value': '1'}] + ([{'name': 'ftrace_lost', 'value': '1'}] if other_loss else [])
                    if 'GROUP BY name' in sql and include_gpu:
                        return [{'name': name, 'count': '1'} for name in ('v3d_submit_csd', 'v3d_csd_irq', 'drm_sched_job_queue')]
                    if 'AS request_events' in sql and include_gpu:
                        return [{'pid': '123', 'count': '1'}]
                    return []
                capture.query = query
                result = capture.validate()
                self.assertEqual(result['status'], expected)
                self.assertIn('unvalidated', result['checks']['cpu_process_coverage'])

    def test_cpu_activity_cannot_mask_zero_gpu_jobs_without_markers(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'trace.perfetto-trace').write_bytes(b'trace')
            capture = Capture(directory, {'mode': 'trace'}, 'gpu', lambda *a, **k: None)
            capture.processor = 'processor'
            capture.marker_unavailable_reason = 'no marker'
            capture.native_pids = [123]
            def query(sql):
                if 'FROM perf_sample' in sql:
                    return [{'count': '10', 'callstacks': '10'}]
                if 'FROM sched JOIN' in sql:
                    return [{'count': '10'}]
                return []
            capture.query = query
            result = capture.validate()
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(result['checks']['v3d_csd_submit_events'], 0)
            self.assertTrue(any('CSD' in error for error in result['errors']))


class CaptureGpuPreflightTest(unittest.TestCase):
    def test_selects_only_supported_events_and_uses_privileged_tracebox(self):
        with tempfile.TemporaryDirectory() as directory:
            capture = Capture(directory, {'mode': 'trace'}, 'gpu', lambda *a, **k: None)
            available = 'v3d:v3d_submit_csd\nv3d:v3d_csd_irq\ngpu_scheduler:drm_sched_job\n'
            with patch('pipeline.profiling.os.geteuid', return_value=1000), \
                 patch('pipeline.profiling.executable', return_value='/usr/bin/sudo'), \
                 patch('pipeline.profiling.subprocess.run', side_effect=[
                     Mock(returncode=0, stdout=available), Mock(returncode=0)]):
                capture._gpu_preflight()
            config = trace_config(gpu_scheduler=True, available_gpu_events=capture.available_gpu_events)
            self.assertEqual(capture.trace_prefix, ['/usr/bin/sudo', '-n'])
            self.assertIn('gpu_scheduler/drm_sched_job', config)
            self.assertNotIn('gpu_scheduler/drm_run_job', config)
            self.assertNotIn('v3d/v3d_bcl_irq', config)

    def test_permission_failure_is_not_a_successful_preflight(self):
        with tempfile.TemporaryDirectory() as directory:
            capture = Capture(directory, {'mode': 'trace'}, 'gpu', lambda *a, **k: None)
            with patch('pipeline.profiling.os.geteuid', return_value=1000), \
                 patch('pipeline.profiling.executable', return_value='/usr/bin/sudo'), \
                 patch('pipeline.profiling.subprocess.run', return_value=Mock(returncode=1)):
                with self.assertRaisesRegex(RuntimeError, 'tracefs access'):
                    capture._gpu_preflight()



class CpuProfilingRegressionTest(unittest.TestCase):
    def test_cpu_capture_matches_origin_main_source(self):
        import hashlib
        # Snapshot of origin/main:pipeline/profiling.py at c2d9c6c.
        expected = 'ab7aaad56796f8a337ba4a85a3fc92df1e40ead04f3b40a3145407d5aef055b1'
        source = (Path(__file__).parent / 'cpu_profiling_main.py').read_bytes()
        self.assertEqual(hashlib.sha256(source).hexdigest(), expected)

    def test_cpu_full_launch_wraps_server_in_main_perf_command(self):
        from pipeline.cpu_profiling_main import Capture as MainCapture
        with tempfile.TemporaryDirectory() as directory:
            capture = MainCapture(directory, {'mode': 'full'}, 'cpu', lambda *a, **k: None)
            capture.perf = '/usr/bin/perf'
            command = capture.server_command(['litert-lm', 'serve'])
            self.assertEqual(command, ['/usr/bin/perf', 'record', '-e', 'cycles:u', '-F', '99',
                '--call-graph', 'dwarf,8192', '--clockid', 'mono', '--sample-cpu',
                '--switch-events', '--timestamp', '-o', str((Path(directory) / 'perf.data').resolve()),
                '--', 'litert-lm', 'serve'])

    def test_cpu_capture_selection_uses_main(self):
        import ast
        tree = ast.parse((Path(__file__).parent / '__main__.py').read_text())
        assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id == 'capture_class'
                                  for t in node.targets))
        self.assertEqual(ast.unparse(assignment.value), 'Capture if gpu_trace else MainCapture')

class GpuTraceOwnershipTest(unittest.TestCase):
    def test_trace_is_created_by_user_before_privileged_tracebox(self):
        with tempfile.TemporaryDirectory() as directory:
            capture = Capture(directory, {'mode': 'trace'}, 'gpu', lambda *a, **k: None)
            capture.tracebox = '/usr/bin/tracebox'
            capture.trace_prefix = ['/usr/bin/sudo', '-n']
            capture.marker_path = None
            capture._process_tree_pids = Mock(return_value=[123])
            process = Mock(pid=456)
            process.poll.return_value = None
            path = Path(directory) / 'trace.perfetto-trace'
            def start(command, **kwargs):
                self.assertTrue(path.is_file())
                self.assertEqual(path.stat().st_uid, __import__('os').getuid())
                return process
            capture._start = Mock(side_effect=start)
            with patch('pipeline.profiling.os.pipe', return_value=(10, 11)), \
                 patch('pipeline.profiling.os.close'), \
                 patch('pipeline.profiling.os.read', return_value=b'\x00'), \
                 patch('pipeline.profiling.select.select', return_value=([10], [], [])):
                capture.start_trace(123)
            self.assertTrue(capture.trace_active)

    def test_cached_trace_processor_is_discovered_for_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / '.local/share/perfetto/prebuilts'
            cache.mkdir(parents=True)
            processor = cache / 'trace_processor_shell-version'
            processor.write_text('')
            processor.chmod(0o755)
            capture = Capture(directory, {'mode': 'trace'}, 'gpu', lambda *a, **k: None)
            def resolve(value):
                if value == 'tracebox':
                    return '/usr/bin/tracebox'
                raise ValueError('not on PATH')
            with patch.object(Capture, '_gpu_preflight'), \
                 patch('pipeline.profiling.Path.home', return_value=Path(directory)), \
                 patch('pipeline.profiling.platform.system', return_value='Linux'), \
                 patch('pipeline.profiling.executable', side_effect=resolve):
                capture.preflight()
            self.assertEqual(capture.processor, str(processor))

class GpuAttributionQueryTest(unittest.TestCase):
    def test_request_overlap_uses_recorded_windows_and_attributes_ioctl(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'trace.perfetto-trace').write_bytes(b'trace')
            capture = Capture(directory, {'mode': 'trace'}, 'gpu', lambda *a, **k: None)
            capture.processor = 'processor'
            capture.marker_unavailable_reason = 'no marker'
            capture.native_pids = [123]
            statements = []
            def query(sql):
                statements.append(sql)
                if 'FROM slice WHERE' in sql:
                    return [{'name': 'pipeline:request:test', 'ts': '100', 'dur': '50'}]
                if 'FROM sched JOIN' in sql:
                    return [{'count': '1'}]
                if 'FROM perf_sample' in sql:
                    return [{'count': '1', 'callstacks': '1'}]
                if 'GROUP BY name' in sql:
                    return [{'name': name, 'count': '1'} for name in
                            ('v3d_submit_csd', 'v3d_csd_irq', 'drm_sched_job_run')]
                if 'AS request_events' in sql:
                    return [{'pid': '123', 'count': '1', 'request_events': '1'}]
                return []
            capture.query = query
            checks = capture.validate()['checks']
            self.assertEqual(checks['gpu_litert_attribution'], 'confirmed')
            sql = next(q for q in statements if 'AS request_events' in q)
            self.assertIn('(e.ts >= 100 AND e.ts < 150)', sql)
            self.assertNotIn('EXISTS', sql)

class GpuVulkanEnvironmentTest(unittest.TestCase):
    def test_v3d_trace_selects_broadcom_and_logs_override(self):
        with tempfile.TemporaryDirectory() as directory:
            events = []
            capture = Capture(directory, {'mode': 'trace'}, 'gpu',
                              lambda event, **fields: events.append((event, fields)))
            with patch('pipeline.profiling.os.environ', {}), patch.object(Path, 'is_file', return_value=True):
                env = capture.server_environment()
            self.assertEqual(env['V3D_WEBGPU_OVERRIDE'], '1')
            self.assertEqual(env['VK_DRIVER_FILES'], '/usr/share/vulkan/icd.d/broadcom_icd.json')
            self.assertEqual(events[0][0], 'gpu_vulkan_environment')

    def test_explicit_vulkan_settings_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            capture = Capture(directory, {'mode': 'trace'}, 'gpu', lambda *a, **k: None)
            with patch('pipeline.profiling.os.environ', {'VK_ICD_FILENAMES': '/custom/icd.json',
                                                         'V3D_WEBGPU_OVERRIDE': '0'}):
                env = capture.server_environment()
            self.assertEqual(env['VK_ICD_FILENAMES'], '/custom/icd.json')
            self.assertNotIn('VK_DRIVER_FILES', env)
            self.assertEqual(env['V3D_WEBGPU_OVERRIDE'], '0')

    def test_non_v3d_and_disabled_tracing_are_unchanged(self):
        for backend, settings in [('cpu', {'mode': 'trace'}),
                                  ('gpu', {'mode': 'local'}),
                                  ('gpu', {'mode': 'trace', 'gpu_vendor': 'nvidia'})]:
            with self.subTest(backend=backend, settings=settings), tempfile.TemporaryDirectory() as directory:
                capture = Capture(directory, settings, backend, lambda *a, **k: None)
                with patch('pipeline.profiling.os.environ', {}):
                    self.assertEqual(capture.server_environment(), {})
