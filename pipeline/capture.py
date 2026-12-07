"""Per-trial measurement: telemetry for every trial, a V3D Perfetto trace for GPU trials.

GPU tracing never stops a trial. If any tracing step fails, the reason is recorded
and inference continues with telemetry and client timings only.

GPU trace flow:
  1. The server starts stopped (SIGSTOP), so tracing begins before model loading.
  2. tracebox (via `sudo -n`) records V3D/DRM-scheduler ftrace events plus CPU
     callstack samples of the server process tree, in CLOCK_MONOTONIC time.
  3. Each request is marked (request / prefill / decode) in trace_marker when it
     is writable, and always recorded in memory with monotonic timestamps.
  4. After the run, trace_processor checks the trace and computes how much of
     each request window the GPU was executing compute (CSD) jobs.
"""
import bisect
import contextlib
import csv
import io
import os
import platform
import select
import shutil
import signal
import statistics
import subprocess
import time
from pathlib import Path

from .telemetry import Telemetry

GPU_SCHEDULER_EVENTS = ('drm_sched_job', 'drm_run_job', 'drm_sched_process_job',
                        'drm_sched_job_queue', 'drm_sched_job_run', 'drm_sched_job_done')
V3D_CSD_EVENTS = ('v3d_submit_csd', 'v3d_csd_irq')
V3D_OTHER_EVENTS = ('v3d_submit_csd_ioctl', 'v3d_submit_cl', 'v3d_rcl_irq', 'v3d_bcl_irq',
                    'v3d_cache_clean_begin', 'v3d_cache_clean_end', 'v3d_reset_begin', 'v3d_reset_end')
BROADCOM_ICD = Path('/usr/share/vulkan/icd.d/broadcom_icd.json')


def executable(value):
    resolved = shutil.which(str(value))
    if not resolved:
        raise ValueError(f'Executable unavailable: {value}')
    return resolved


def find_trace_processor(name):
    try:
        return executable(name)
    except ValueError:
        # Perfetto's launcher caches versioned binaries without adding them to PATH.
        cached = sorted((Path.home() / '.local/share/perfetto/prebuilts').glob('trace_processor_shell-*'))
        return next((str(p) for p in reversed(cached) if p.is_file() and os.access(p, os.X_OK)), None)


def trace_config(native_pids, available_events, buffer_kb=131072, cpu_sample_frequency_hz=49):
    """Stream to disk until SIGINT. Timestamps use CLOCK_MONOTONIC to match the client."""
    events = ['sched/sched_switch', 'sched/sched_waking', 'sched/sched_process_fork',
              'sched/sched_process_exec', 'sched/sched_process_exit', 'task/task_newtask',
              'task/task_rename', 'power/cpu_frequency', 'power/cpu_idle', 'ftrace/print']
    events += [f'gpu_scheduler/{e}' for e in GPU_SCHEDULER_EVENTS if f'gpu_scheduler:{e}' in available_events]
    events += [f'v3d/{e}' for e in (*V3D_CSD_EVENTS, *V3D_OTHER_EVENTS) if f'v3d:{e}' in available_events]
    pids = sorted({int(pid) for pid in native_pids})
    if not pids or any(pid <= 0 for pid in pids):
        raise ValueError('CPU sampling needs positive server PIDs')
    if type(cpu_sample_frequency_hz) is not int or not 1 <= cpu_sample_frequency_hz <= 200:
        raise ValueError('cpu_sample_frequency_hz must be an integer from 1 to 200')
    ftrace = '\n'.join(f'  ftrace_events: "{event}"' for event in events)
    targets = ' '.join(f'target_pid: {pid}' for pid in pids)
    return f'''write_into_file: true
file_write_period_ms: 1000
flush_period_ms: 1000
buffers {{ size_kb: {buffer_kb} fill_policy: RING_BUFFER }}
builtin_data_sources {{ primary_trace_clock: BUILTIN_CLOCK_MONOTONIC }}
data_sources {{ config {{ name: "linux.ftrace" ftrace_config {{
{ftrace}
}} }} }}
data_sources {{ config {{ name: "linux.process_stats" process_stats_config {{
  scan_all_processes_on_start: true
  proc_stats_poll_ms: 1000
}} }} }}
data_sources {{ config {{ name: "linux.perf" perf_event_config {{
  timebase {{ frequency: {cpu_sample_frequency_hz} timestamp_clock: PERF_CLOCK_MONOTONIC }}
  callstack_sampling {{
    scope {{ {targets} }}
    user_frames: UNWIND_DWARF
  }}
}} }} }}
'''


def busy_in_window(intervals, ends, start, end):
    """Busy nanoseconds and job count of sorted, non-overlapping intervals within [start, end)."""
    busy = jobs = 0
    index = bisect.bisect_right(ends, start)
    while index < len(intervals) and intervals[index][0] < end:
        left, right = max(intervals[index][0], start), min(intervals[index][1], end)
        if left < right:
            busy += right - left
            jobs += 1
        index += 1
    return busy, jobs


def gpu_busy(intervals, requests, offset_ns=0):
    """Per-request GPU busy % overall, before first text (prefill) and after it (decode).

    "Busy" means a V3D compute job was in flight (submit-to-IRQ). That includes
    job setup and completion latency, not only shader execution.
    """
    merged = []
    for start, stop in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], stop)
        elif stop > start:
            merged.append([start, stop])
    intervals = [tuple(interval) for interval in merged]
    ends = [stop for _, stop in intervals]
    rows = {}
    totals = {'all': [0, 0], 'prefill': [0, 0], 'decode': [0, 0]}
    for request in requests:
        start, end = request['start_ns'] + offset_ns, request['end_ns'] + offset_ns
        first = request['first_text_ns']
        first = min(max(first + offset_ns, start), end) if first is not None else None
        row = {}
        windows = {'all': (start, end)}
        if first is not None:
            windows.update(prefill=(start, first), decode=(first, end))
        for phase, (left, right) in windows.items():
            busy, jobs = busy_in_window(intervals, ends, left, right)
            key = 'gpu_busy_pct' if phase == 'all' else f'gpu_{phase}_busy_pct'
            row[key] = round(100 * busy / (right - left), 3) if right > left else None
            if phase == 'all':
                row['gpu_jobs'] = jobs
            if request.get('scored', True):
                totals[phase][0] += busy
                totals[phase][1] += right - left
        rows[request['request_id']] = row
    overall = {('gpu_busy_pct' if phase == 'all' else f'gpu_{phase}_busy_pct'):
               (round(100 * busy / span, 3) if span else None)
               for phase, (busy, span) in totals.items()}
    return rows, overall


class Capture:
    def __init__(self, out, profiling, backend, emit, interval=2.0):
        self.out = Path(out)
        self.settings = profiling
        self.emit = emit
        self.gpu = backend == 'gpu'
        self.requested = self.gpu and profiling.get('mode', 'trace') in ('trace', 'full')
        self.tracing = self.requested
        self.telemetry = Telemetry(out, interval)
        self.trace_path = self.out / 'trace.perfetto-trace'
        self.timeout = profiling.get('startup_timeout_seconds', 30)
        self.stop_timeout = profiling.get('stop_timeout_seconds', 30)
        self.skipped = []
        self.stop_errors = []
        self.requests = []
        self.native_pids = []
        self.available_events = set()
        self.sudo = []
        self.tracebox = self.processor = self.marker_path = None
        self.trace = self.marker = self.log = None
        self._current = None
        self._paused_launch = False

    # ----- lifecycle -------------------------------------------------------
    def __enter__(self):
        self.log = (self.out / 'profiler.log').open('w')
        if self.tracing:
            self._preflight()
        self.telemetry.__enter__()
        return self

    def __exit__(self, *exc):
        self.stop_trace()
        self.telemetry.__exit__(None, None, None)
        self.log.close()
        return False

    def _disable(self, reason):
        self.tracing = False
        self.skipped.append(reason)
        self.emit('gpu_trace_skipped', reason=reason)

    def _preflight(self):
        try:
            if platform.system() != 'Linux':
                raise RuntimeError('V3D tracing requires Linux')
            self.tracebox = executable(self.settings.get('tracebox', 'tracebox'))
            self.sudo = [] if os.geteuid() == 0 else [executable('sudo'), '-n']
            probe = subprocess.run(self.sudo + ['cat', '/sys/kernel/tracing/available_events'],
                                   capture_output=True, text=True, timeout=10)
            if probe.returncode:
                raise RuntimeError('Root tracefs access unavailable; run `sudo -v` before starting')
            self.available_events = set(probe.stdout.split())
            if not {f'v3d:{e}' for e in V3D_CSD_EVENTS} <= self.available_events:
                raise RuntimeError('V3D CSD tracepoints are unavailable in this kernel')
            self.processor = find_trace_processor(self.settings.get('trace_processor', 'trace_processor_shell'))
            if not self.processor:
                self.emit('trace_analysis_unavailable', reason='trace_processor_shell not found')
            configured = self.settings.get('trace_marker')
            candidates = [Path(configured)] if configured else [
                Path('/sys/kernel/tracing/trace_marker'), Path('/sys/kernel/debug/tracing/trace_marker')]
            self.marker_path = next((p for p in candidates if os.access(p, os.W_OK)), None)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            self._disable(f'{type(exc).__name__}: {exc}')

    # ----- server integration ---------------------------------------------
    def server_command(self, native):
        """When tracing, start the server stopped so tracing covers model loading."""
        if not self.tracing:
            return list(native)
        self._paused_launch = True
        return ['/bin/sh', '-c', 'kill -STOP $$; exec "$@"', 'trace-launch', *native]

    def server_environment(self):
        """Use the Broadcom V3D Vulkan driver for every GPU trial, traced or not."""
        env = dict(os.environ)
        if self.gpu:
            env.setdefault('V3D_WEBGPU_OVERRIDE', '1')
            if not env.get('VK_DRIVER_FILES') and not env.get('VK_ICD_FILENAMES') and BROADCOM_ICD.is_file():
                env['VK_DRIVER_FILES'] = str(BROADCOM_ICD)
            self.emit('gpu_vulkan_environment', v3d_webgpu_override=env.get('V3D_WEBGPU_OVERRIDE'),
                      vk_driver_files=env.get('VK_DRIVER_FILES'), vk_icd_filenames=env.get('VK_ICD_FILENAMES'))
        return env

    def attach(self, process):
        self.telemetry.pid = process.pid
        self.emit('server_launched', pid=process.pid)
        if not self._paused_launch:
            return
        import psutil
        try:
            deadline = time.monotonic() + self.timeout
            while psutil.Process(process.pid).status() != psutil.STATUS_STOPPED:
                if process.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError('Server did not pause before trace startup')
                time.sleep(0.01)
            self.start_trace(process.pid)
        except (RuntimeError, psutil.Error) as exc:
            self._disable(f'{type(exc).__name__}: {exc}')
        finally:
            os.kill(process.pid, signal.SIGCONT)

    def add_native_pids(self, pids):
        self.native_pids = sorted(set(self.native_pids) | set(pids))

    def check_health(self):
        if self.trace is not None and self.trace.poll() is not None:
            code = self.trace.returncode
            self.stop_trace()
            self._disable(f'tracebox exited early ({code})')

    # ----- trace start / stop ---------------------------------------------
    def start_trace(self, server_pid):
        if not self.tracing:
            return
        import psutil
        try:
            root = psutil.Process(server_pid)
            self.native_pids = sorted({root.pid, *(c.pid for c in root.children(recursive=True))})
            config = self.out / 'perfetto.cfg'
            config.write_text(trace_config(
                self.native_pids, self.available_events,
                buffer_kb=self.settings.get('buffer_kb', 131072),
                cpu_sample_frequency_hz=self.settings.get('cpu_sample_frequency_hz', 49)))
            # tracebox runs as root; create the output first so this user can read it.
            self.trace_path.touch(exist_ok=False)
            reader, writer = os.pipe()
            try:
                # sudo closes extra descriptors, so readiness is reported on stdout.
                self.trace = subprocess.Popen(
                    self.sudo + [self.tracebox, '--txt', '-c', str(config.resolve()),
                                 '-o', str(self.trace_path.resolve()), '--notify-fd', '1'],
                    stdout=writer, stderr=self.log, start_new_session=True)
                os.close(writer)
                writer = None
                if not select.select([reader], [], [], self.timeout)[0]:
                    raise TimeoutError('Perfetto data sources did not become ready')
                if os.read(reader, 1) != b'\x00':
                    raise RuntimeError('Perfetto data sources did not acknowledge readiness')
            finally:
                os.close(reader)
                if writer is not None:
                    os.close(writer)
            if self.marker_path:
                self.marker = self.marker_path.open('w', buffering=1)
            self.emit('gpu_trace_ready', tracebox_pid=self.trace.pid, native_pids=self.native_pids,
                      request_markers=self.marker is not None)
        except (OSError, RuntimeError, TimeoutError, ValueError, psutil.Error) as exc:
            self.stop_trace()
            self._disable(f'{type(exc).__name__}: {exc}')

    def stop_trace(self):
        """Flush the trace. Call before server shutdown so the trace covers inference only."""
        if self.marker:
            with contextlib.suppress(OSError):
                self.marker.close()
            self.marker = None
        process, self.trace = self.trace, None
        if process is None:
            return
        try:
            if process.poll() is not None:
                self.stop_errors.append(f'tracebox exited before stop ({process.returncode})')
            else:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=self.stop_timeout)
                except subprocess.TimeoutExpired:
                    self.stop_errors.append('tracebox did not finalize before timeout')
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
        except Exception as exc:
            self.stop_errors.append(f'tracebox cleanup: {exc}')
        self.emit('gpu_trace_stopped', errors=self.stop_errors)

    # ----- request markers --------------------------------------------------
    def _mark(self, text):
        if self.marker:
            try:
                self.marker.write(text + '\n')
            except OSError as exc:
                self.marker = None
                self.emit('trace_markers_unavailable', reason=f'{type(exc).__name__}: {exc}')

    @contextlib.contextmanager
    def request_span(self, request_id, scored=True):
        """Record one request window; split into prefill/decode at the first streamed text."""
        self.check_health()
        pid = os.getpid()
        record = {'request_id': request_id, 'scored': scored, 'start_ns': time.monotonic_ns(),
                  'first_text_ns': None, 'end_ns': None}
        self._current = record
        self._mark(f'B|{pid}|request:{request_id}')
        self._mark(f'B|{pid}|prefill:{request_id}')
        try:
            yield record
        finally:
            self._mark('E')
            self._mark('E')
            record['end_ns'] = time.monotonic_ns()
            self._current = None
            self.requests.append(record)

    def first_text(self, timestamp_ns):
        record = self._current
        if record and record['first_text_ns'] is None:
            record['first_text_ns'] = timestamp_ns
            self._mark('E')
            self._mark(f'B|{os.getpid()}|decode:{record["request_id"]}')

    # ----- analysis ----------------------------------------------------------
    def query(self, sql):
        result = subprocess.run([self.processor, '-Q', sql, str(self.trace_path)],
                                capture_output=True, text=True, timeout=300)
        with (self.out / 'profiler.log').open('a') as log:
            log.write(f'\nSQL: {sql}\n{result.stderr}')
        if result.returncode:
            raise RuntimeError('trace_processor failed: ' + result.stderr[-2000:])
        return list(csv.DictReader(io.StringIO(result.stdout)))

    def validate(self):
        """Summarize the GPU trace. Status: not_requested, skipped, captured_unvalidated, complete, failed."""
        result = {'status': 'not_requested', 'skipped_reasons': list(self.skipped),
                  'errors': list(self.stop_errors), 'warnings': [], 'checks': {}, 'requests': {},
                  'native_pids': self.native_pids}
        if not self.requested:
            return result
        size = self.trace_path.stat().st_size if self.trace_path.is_file() else 0
        result['checks']['trace_bytes'] = size
        if not size:
            result['status'] = 'skipped' if self.skipped else 'failed'
            return result
        if self.skipped:
            result['warnings'].append('Trace stopped early: ' + '; '.join(self.skipped))
        if not self.processor:
            result['status'] = 'captured_unvalidated'
            result['warnings'].append('trace_processor_shell not found; trace was not analysed')
            return result
        try:
            self._analyse(result)
        except Exception as exc:
            result['errors'].append(f'Trace analysis failed: {exc}')
        result['status'] = 'failed' if result['errors'] else 'complete'
        return result

    def _analyse(self, result):
        checks, errors, warnings = result['checks'], result['errors'], result['warnings']
        names = ', '.join(f"'{n}'" for n in (*GPU_SCHEDULER_EVENTS, *V3D_CSD_EVENTS, *V3D_OTHER_EVENTS))
        counts = {row['name']: int(row['count']) for row in self.query(
            f'SELECT name, COUNT(*) AS count FROM ftrace_event WHERE name IN ({names}) GROUP BY name')}
        checks['gpu_event_counts'] = counts
        checks['v3d_csd_submit_events'] = counts.get('v3d_submit_csd', 0)
        checks['v3d_csd_irq_events'] = counts.get('v3d_csd_irq', 0)
        checks['gpu_scheduler_events'] = sum(counts.get(n, 0) for n in GPU_SCHEDULER_EVENTS)
        checks['v3d_reset_events'] = counts.get('v3d_reset_begin', 0)
        if not checks['v3d_csd_submit_events'] or not checks['v3d_csd_irq_events']:
            errors.append('No V3D compute jobs captured; the server may have fallen back to CPU')
        if checks['v3d_reset_events']:
            warnings.append(f"V3D GPU reset {checks['v3d_reset_events']} time(s) during the trace")

        pids = ','.join(str(int(p)) for p in self.native_pids) or '-1'
        submitters = self.query(
            "SELECT p.pid, p.name AS process, COUNT(*) AS count FROM ftrace_event e "
            "JOIN thread t USING (utid) JOIN process p USING (upid) "
            "WHERE e.name IN ('v3d_submit_csd_ioctl', 'v3d_submit_csd') AND p.pid IS NOT NULL "
            "GROUP BY p.pid, p.name ORDER BY count DESC")
        attributed = [row for row in submitters if int(row['pid']) in self.native_pids]
        checks['v3d_submitters'] = submitters
        checks['gpu_litert_attribution'] = 'confirmed' if attributed else 'unconfirmed'
        if not attributed:
            errors.append('GPU submissions could not be attributed to the LiteRT-LM server')

        samples = self.query('SELECT COUNT(*) AS count FROM perf_sample JOIN thread USING (utid) '
                             f'JOIN process USING (upid) WHERE process.pid IN ({pids})')
        checks['server_cpu_samples'] = int(samples[0]['count'])
        if not checks['server_cpu_samples']:
            warnings.append('No CPU callstack samples of the server were captured')
        loss = self.query("SELECT name, value FROM stats WHERE value > 0 AND (severity IN ('error', 'data_loss') "
                          "OR name GLOB '*overrun*' OR name GLOB '*dropped*' OR name GLOB '*chunks_discarded*')")
        checks['loss_or_error_stats'] = loss
        if loss:
            warnings.append('Trace reports data loss or parser errors; see checks.loss_or_error_stats')

        # The trace clock is CLOCK_MONOTONIC. When markers were written, measure the
        # residual offset between trace and client timestamps instead of assuming zero.
        offset, checks['clock_mapping'] = 0, 'primary_trace_clock_monotonic'
        marked = {row['name'][len('request:'):]: int(row['ts']) for row in self.query(
            "SELECT name, ts FROM slice WHERE name GLOB 'request:*'")}
        deltas = [marked[r['request_id']] - r['start_ns'] for r in self.requests if r['request_id'] in marked]
        checks['request_markers'] = len(deltas)
        if deltas:
            offset = int(statistics.median(deltas))
            checks['clock_mapping'] = 'request_markers'
            checks['clock_offset_ns'] = offset
            if max(deltas) - min(deltas) > 50_000_000:
                warnings.append('Request markers disagree on the trace clock offset by more than 50 ms')

        # Pair each CSD submit with its completion IRQ by sequence number when the
        # kernel records one; otherwise pair adjacent events (the V3D CSD queue runs
        # one job at a time, and v3d_submit_csd fires when the job starts on hardware).
        seqno = "COALESCE(EXTRACT_ARG(arg_set_id, 'seqno'), EXTRACT_ARG(arg_set_id, 'args.seqno'))"
        jobs = self.query(
            f"SELECT s.ts AS start, MIN(i.ts) AS end FROM "
            f"(SELECT ts, {seqno} AS seqno FROM ftrace_event WHERE name = 'v3d_submit_csd') s "
            f"JOIN (SELECT ts, {seqno} AS seqno FROM ftrace_event WHERE name = 'v3d_csd_irq') i "
            f"ON i.seqno = s.seqno AND i.ts >= s.ts WHERE s.seqno IS NOT NULL GROUP BY s.ts")
        checks['gpu_job_pairing'] = 'seqno'
        if not jobs:
            jobs = self.query(
                "SELECT ts AS start, next_ts AS end FROM ("
                "  SELECT ts, name, LEAD(ts) OVER (ORDER BY ts) AS next_ts, LEAD(name) OVER (ORDER BY ts) AS next_name"
                "  FROM ftrace_event WHERE name IN ('v3d_submit_csd', 'v3d_csd_irq'))"
                " WHERE name = 'v3d_submit_csd' AND next_name = 'v3d_csd_irq'")
            checks['gpu_job_pairing'] = 'adjacent_events'
        intervals = [(int(row['start']), int(row['end'])) for row in jobs]
        checks['v3d_csd_jobs_paired'] = len(intervals)
        result['requests'], overall = gpu_busy(intervals, self.requests, offset)
        result.update(overall)
