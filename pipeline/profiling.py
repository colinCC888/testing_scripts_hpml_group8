"""Low overhead native Pi inference telemetry. No fake measurements.

If an external *calibrated, system-input* power meter is available, pass an
executable --power-command that emits a numeric measurement in watts. The
result is sampled and integrated, otherwise energy and power remain null.
"""
import csv
import json
import math
import shlex
import subprocess
import threading
import time
from pathlib import Path

from .nvidia import GPU_FIELDS, NvidiaGPU

FIELDS = ('timestamp_unix','monotonic_ns','cpu_temp_c','system_cpu_percent','system_ram_used_mb',
          'system_ram_available_mb','process_tree_rss_mb','process_cpu_percent',
          'cpu_frequency_mhz','measured_power_watts') + GPU_FIELDS


def thermal_c():
    try: return int(Path('/sys/class/thermal/thermal_zone0/temp').read_text().strip())/1000
    except (OSError, ValueError): return None


def throttling():
    try:
        p = subprocess.run(['vcgencmd', 'get_throttled'], capture_output=True,text=True,timeout=3)
        raw = p.stdout.strip() or p.stderr.strip()
        if p.returncode: return {'raw':raw,'currently_throttled':None}
        bits = int(raw.split('0x',1)[1],16)
        return {'raw':raw,'currently_throttled':bool(bits&0xf),
                'has_ever_throttled':bool(bits&0xf0000)}
    except (OSError,ValueError,IndexError,subprocess.TimeoutExpired):
        return {'raw':None,'currently_throttled':None}


def power_watts(command):
    if not command: return None
    try:
        p=subprocess.run(shlex.split(command),capture_output=True,text=True,timeout=2)
        value=float(p.stdout.strip())
        return value if p.returncode == 0 and math.isfinite(value) and value >= 0 else None
    except (ValueError,OSError,subprocess.TimeoutExpired):
        return None


class DeviceMonitor:
    """Sample system metrics and native model server process-tree RSS.

    RSS is approximate and can double-count shared mapping; CPU percentages
    are sampled at whole-system level. GPU counters come only from NVML when
    nvidia_gpu is an index; other GPUs (e.g. Pi V3D) are not sampled here.
    Only writes power/energy if an explicitly supplied calibrated meter is read.
    """
    def __init__(self,outdir,pid=None,interval=2.0,power_command=None,nvidia_gpu=None):
        if interval <= 0: raise ValueError('interval must be positive')
        self.outdir=Path(outdir)
        self.pid=pid
        self.interval=interval
        self.power_command=power_command
        self.nvidia_gpu=nvidia_gpu
        self.gpu_device=self.gpu_info=self._gpu_energy_start=None
        self._stop=threading.Event()
        self._thread=None
        self._values=[]
        self._power_series=[]
        self._writer=None
        self._samplefile=None
        self.start_throttling=None
        self.end_throttling=None
        self.errors=[]
        self._process_cache={}

    def __enter__(self):
        import psutil
        self.outdir.mkdir(parents=True,exist_ok=True)
        self.start_throttling=throttling()
        if self.nvidia_gpu is not None:
            self.gpu_device=NvidiaGPU(self.nvidia_gpu)
            self.gpu_info=self.gpu_device.info()
            self._gpu_energy_start=self.gpu_device.energy_joules()
        self._samplefile=(self.outdir/'telemetry.csv').open('w',encoding='utf-8',newline='')
        self._writer=csv.DictWriter(self._samplefile,fieldnames=FIELDS)
        self._writer.writeheader()
        psutil.cpu_percent(interval=None)
        self._stop.clear()
        self._thread=threading.Thread(target=self._sample_loop,daemon=True)
        self._thread.start()
        return self

    def _sample_loop(self):
        try:
            self._collect_samples()
        except Exception as exc:
            self.errors.append(str(exc))

    def _collect_samples(self):
        import psutil
        while not self._stop.is_set():
            vm=psutil.virtual_memory()
            try:
                freq=psutil.cpu_freq()
            except (OSError,NotImplementedError):
                freq=None
            rss=proc_cpu=None
            alive=set()
            if self.pid is not None:
                try:
                    root=psutil.Process(self.pid)
                    procs=[root]+root.children(recursive=True)
                    rss=sum(p.memory_info().rss for p in procs if p.is_running()) /1e6
                    alive = {p.pid for p in procs}
                    self._process_cache = {pid:p for pid,p in self._process_cache.items() if pid in alive}
                    proc_cpu = 0
                    for process in procs:
                        cached = self._process_cache.setdefault(process.pid, process)
                        proc_cpu += cached.cpu_percent(interval=None)
                except (psutil.NoSuchProcess,psutil.AccessDenied,psutil.ZombieProcess):
                    pass
            tick=time.time()
            watt=power_watts(self.power_command)
            rec={'timestamp_unix':tick,'monotonic_ns':time.monotonic_ns(),'cpu_temp_c':thermal_c(),
                 'system_cpu_percent':psutil.cpu_percent(interval=None),
                 'system_ram_used_mb':vm.used/1e6,
                 'system_ram_available_mb':vm.available/1e6,
                 'process_tree_rss_mb':rss,'process_cpu_percent':proc_cpu,
                 'cpu_frequency_mhz':freq.current if freq else None,
                 'measured_power_watts':watt}
            rec.update(self.gpu_device.sample(alive) if self.gpu_device else dict.fromkeys(GPU_FIELDS))
            self._writer.writerow(rec)
            self._samplefile.flush()
            self._values.append(rec)
            if watt is not None: self._power_series.append((tick,watt))
            self._stop.wait(self.interval)

    def __exit__(self,exc_type,exc,tb):
        self._stop.set()
        if self._thread is not None: self._thread.join(timeout=self.interval+5)
        if self._samplefile is not None: self._samplefile.close()
        self.end_throttling=throttling()
        duration=(self._values[-1]['timestamp_unix'] - self._values[0]['timestamp_unix']) if len(self._values)>1 else None
        result={'errors':self.errors,'sample_count':len(self._values),'sample_interval_seconds':self.interval,
                'sampling_duration_seconds':duration,
                'throttling_before':self.start_throttling,
                'throttling_after':self.end_throttling,
                'rss_scope':'model server process + descendants; RSS may double-count shared pages',
                'cpu_utilization_scope':'system-wide; does not measure GPU activity',
                'power_source':self.power_command,
                'power_watts_mean':None,'energy_joules':None,
                'energy_reason':'No calibrated power command provided' if not self.power_command else None}
        for field in FIELDS[2:]:
            vals=[x[field] for x in self._values if x[field] is not None]
            result[field+'_max']=round(max(vals),3) if vals else None
            result[field+'_mean']=round(sum(vals)/len(vals),3) if vals else None
        if self.power_command:
            if len(self._values)<2 or len(self._power_series)!=len(self._values):
                result['energy_reason']='Missing meter readings; refusing partial/inaccurate energy integration'
            else:
                joules=sum((b[0]-a[0])*(a[1]+b[1])/2
                           for a,b in zip(self._power_series,self._power_series[1:]))
                result['energy_joules']=round(joules,3)
                result['power_watts_mean']=result['measured_power_watts_mean']
        result.update(gpu=self.gpu_info,gpu_energy_joules=None,gpu_memory_increase_mb_max=None,
                      gpu_scope='NVML device-wide utilization/memory/power; GPU board only, not system power'
                      if self.gpu_device else 'No NVIDIA GPU sampling (profiling.gpu_vendor is not "nvidia")')
        if self.gpu_device:
            # First sample precedes server launch, so it is the pre-load baseline.
            used=[x['gpu_memory_used_mb'] for x in self._values if x['gpu_memory_used_mb'] is not None]
            if used: result['gpu_memory_increase_mb_max']=round(max(used)-used[0],3)
            end=self.gpu_device.energy_joules()
            if end is not None and self._gpu_energy_start is not None:
                result['gpu_energy_joules']=round(end-self._gpu_energy_start,3)
            self.gpu_device.close()
        (self.outdir/'telemetry_summary.json').write_text(json.dumps(result,indent=2)+'\n')
        return False


# Capture ownership is deliberately explicit: Python owns tracebox and producers;
# the server session owns perf and its native descendants.
import contextlib
import io
import os
import platform
import select
import shutil
import signal


def executable(value):
    resolved = shutil.which(str(value))
    if not resolved:
        raise ValueError(f'Executable unavailable: {value}')
    return resolved


GPU_SCHEDULER_EVENTS = ('drm_sched_job_queue', 'drm_sched_job_run', 'drm_sched_job_done')


def trace_config(gpu=False, buffer_kb=65536, *, gpu_scheduler=False):
    """Stream to disk without a fixed duration. SIGINT ends and flushes the session."""
    sources = '''
write_into_file: true
file_write_period_ms: 1000
flush_period_ms: 1000
buffers { size_kb: %d fill_policy: DISCARD }
data_sources { config { name: "linux.ftrace" ftrace_config {
  ftrace_events: "sched/sched_switch"
  ftrace_events: "sched/sched_waking"
  ftrace_events: "sched/sched_process_fork"
  ftrace_events: "sched/sched_process_exec"
  ftrace_events: "sched/sched_process_exit"
  ftrace_events: "task/task_newtask"
  ftrace_events: "task/task_rename"
  ftrace_events: "power/cpu_frequency"
  ftrace_events: "ftrace/print"
''' % buffer_kb
    if gpu_scheduler:
        for event in GPU_SCHEDULER_EVENTS:
            sources += f'  ftrace_events: "gpu_scheduler/{event}"\n'
    sources += '''
} } }
data_sources { config { name: "linux.process_stats" process_stats_config {
  scan_all_processes_on_start: true
  proc_stats_poll_ms: 1000
} } }
'''
    if gpu:
        sources += '''
data_sources { config { name: "gpu.counters.v3d" } }
data_sources { config { name: "gpu.renderstages.broadcom" } }
'''
    return sources


class Capture:
    """Own telemetry, Perfetto, markers and validation for one real inference trial.

    No privilege changes: tools and trace_marker must already be accessible.
    `server_command()` wraps the actual native command in perf, preserving inherit.
    """
    def __init__(self, out, settings, backend, emit, interval=2, power_command=None):
        self.out = Path(out)
        self.settings = settings
        self.mode = settings.get('mode', 'full')
        self.full = self.mode == 'full'
        self.tracing = self.mode in ('trace', 'full')
        self.requested_mode = self.mode
        self.profiling_skipped = []
        # Native GPU tracing (Mesa/V3D, perfetto gpu.counters) exists only on the Pi's V3D GPU.
        # NVIDIA has no equivalent here; it gets NVML telemetry through DeviceMonitor instead.
        self.gpu_vendor = settings.get('gpu_vendor', 'v3d')
        self.v3d_gpu = backend == 'gpu' and self.gpu_vendor == 'v3d'
        self.emit = emit
        nvidia = settings.get('nvidia_gpu_index', 0) if self.gpu_vendor == 'nvidia' else None
        self.monitor = DeviceMonitor(out, interval=interval, power_command=power_command, nvidia_gpu=nvidia)
        self.trace = self.producer = self.marker_file = self.log = None
        self.started = False
        self.markers = []
        self.errors = []
        self.commands = []
        self.native_pids = []
        self.perf_process = None
        self.result = {'status': 'not_started', 'mode': self.mode}
        self.timeout = settings.get('startup_timeout_seconds', 30)
        self.stop_timeout = settings.get('stop_timeout_seconds', 30)

    def preflight(self):
        if not self.tracing:
            return
        try:
            if platform.system() != 'Linux':
                raise RuntimeError(f'{self.mode.capitalize()} profiling requires Linux')
            if self.full:
                self.perf = executable(self.settings.get('perf', 'perf'))
            self.tracebox = executable(self.settings.get('tracebox', 'tracebox'))
            self.processor = executable(self.settings.get('trace_processor', 'trace_processor_shell'))
            configured = self.settings.get('trace_marker')
            candidates = [Path(configured)] if configured else [
                Path('/sys/kernel/tracing/trace_marker'), Path('/sys/kernel/debug/tracing/trace_marker')]
            self.marker_path = next((p for p in candidates if p.exists() and os.access(p, os.W_OK)), None)
            if self.marker_path is None:
                raise RuntimeError('No writable trace_marker')
            if self.full and self.v3d_gpu:
                mesa = self.settings.get('mesa_build')
                if not mesa:
                    raise ValueError('GPU full profiling requires profiling.mesa_build')
                self.meson = executable('meson')
                self.pps = executable(Path(mesa)/'src/tool/pps/pps-producer')
        except (OSError, RuntimeError, ValueError) as exc:
            self._disable(f'{type(exc).__name__}: {exc}')

    def _disable(self, reason):
        """Disable optional native capture while keeping inference and telemetry alive."""
        if reason not in self.profiling_skipped:
            self.profiling_skipped.append(reason)
        self.tracing = False
        self.full = False
        self.mode = 'local'
        self.emit('profiling_skipped', requested_mode=self.requested_mode, reason=reason)

    def _start(self, command, **kwargs):
        self.commands.append(command)
        self.emit('profiler_launch', command=command)
        return subprocess.Popen(command, stdout=self.log, stderr=self.log,
                                start_new_session=True, **kwargs)

    def __enter__(self):
        self.preflight()
        try:
            self.log = (self.out/'profiler.log').open('w')
            try:
                self.monitor.__enter__()
            except (OSError, RuntimeError, ValueError) as exc:
                self._disable(f'Telemetry unavailable: {type(exc).__name__}: {exc}')
                return self
            self.started = True
            if not self.tracing:
                return self
            try:
                self.marker_file = self.marker_path.open('w', buffering=1)
                if self.full and self.v3d_gpu:
                    env = dict(os.environ, V3D_DS_COUNTER='cycle-count,CLE-bin-thread-active-cycles,QPU-total-uniform-cache-hit')
                    self.producer = self._start([self.pps], env=env)
                config = self.out/'perfetto.cfg'
                config.write_text(trace_config(
                    self.full and self.v3d_gpu, self.settings.get('buffer_kb', 65536),
                    gpu_scheduler=self.mode == 'trace' and self.v3d_gpu,
                ))
                reader, writer = os.pipe()
                try:
                    self.trace = self._start([self.tracebox, '--system-sockets', '--txt',
                        '-c', str(config.resolve()), '-o', str((self.out/'trace.perfetto-trace').resolve()),
                        '--notify-fd', str(writer)], pass_fds=(writer,))
                    os.close(writer)
                    writer = None
                    if not select.select([reader], [], [], self.timeout)[0]:
                        raise TimeoutError('Perfetto data-source readiness timed out')
                    if os.read(reader, 1) != b'\x00':
                        raise RuntimeError('Perfetto data sources did not acknowledge readiness')
                finally:
                    os.close(reader)
                    if writer is not None:
                        os.close(writer)
            except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
                self._stop('Perfetto', self.trace)
                self.trace = None
                self._stop('Mesa producer', self.producer)
                self.producer = None
                if self.marker_file:
                    self.marker_file.close()
                    self.marker_file = None
                self._disable(f'{type(exc).__name__}: {exc}')
                return self
            self.check_health()
            self.emit('capture_ready', pid=self.trace.pid, clock='monotonic',
                      marker_path=str(self.marker_path))
            return self
        except BaseException:
            self.close()
            raise

    def server_command(self, native):
        """perf runs the server from exec, including model loading and inherited workers."""
        command = list(native)
        if self.full and self.v3d_gpu:
            command = [self.meson, 'devenv', '-C', self.settings['mesa_build'], '--'] + command
        if self.full:
            command = [self.perf, 'record', '-e', 'cycles:u', '-F', '99',
                       '--call-graph', 'dwarf,8192', '--clockid', 'mono', '--sample-cpu',
                       '--switch-events', '--timestamp', '-o', str((self.out/'perf.data').resolve()), '--'] + command
        self.commands.append(command)
        return command

    def server_environment(self):
        env = dict(os.environ)
        if self.full and self.v3d_gpu:
            env['MESA_GPU_TRACES'] = 'perfetto'
            if self.settings.get('gpu_icd'):
                env['VK_ICD_FILENAMES'] = self.settings['gpu_icd']
        return env

    def attach(self, process):
        self.perf_process = process
        self.monitor.pid = process.pid
        self.emit('server_launched', wrapper_pid=process.pid)

    def check_health(self):
        if self.monitor.errors:
            self._disable('Telemetry sampling failed: ' + '; '.join(self.monitor.errors))
            return
        for label, process in (('Perfetto', self.trace), ('Mesa producer', self.producer)):
            if process is not None and process.poll() is not None:
                self._stop(label, process)
                if label == 'Perfetto':
                    self.trace = None
                else:
                    self.producer = None
                self._disable(f'{label} exited prematurely ({process.returncode})')

    @contextlib.contextmanager
    def span(self, name):
        """Atrace-style spans appear in Perfetto with precisely the saved request IDs."""
        if any(c in name for c in '|\n\r') or len(name.encode()) > 900:
            raise ValueError('Unsafe trace marker name')
        self.check_health()
        start = time.monotonic_ns()
        if self.marker_file:
            self.marker_file.write(f'B|{os.getpid()}|{name}\n')
            self.marker_file.flush()
        self.emit('span_start', name=name)
        try:
            yield
        finally:
            if self.marker_file:
                self.marker_file.write('E\n')
                self.marker_file.flush()
            self.markers.append({'name':name, 'start_monotonic_ns':start,
                                 'end_monotonic_ns':time.monotonic_ns()})
            self.emit('span_end', name=name)

    def first_text(self, request_id, timestamp):
        self.emit('first_text', request_id=request_id, monotonic_ns=timestamp)
        with self.span(f'first_text:{request_id}'):
            pass

    def _stop(self, label, process):
        if process is None:
            return
        premature = process.poll() is not None
        if premature:
            self.errors.append(f'{label} exited before requested stop ({process.returncode})')
        else:
            # Signal the consumer first; its child services must remain alive to flush.
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=self.stop_timeout)
            except subprocess.TimeoutExpired:
                self.errors.append(f'{label} did not finalize before timeout')
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
        elif not premature and process.returncode != 0:
            self.errors.append(f'{label} finalization exit {process.returncode}')
        # Do not leave owned tracebox service children or Mesa helpers running.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def close(self):
        for label, process in (('Perfetto', self.trace), ('Mesa producer', self.producer)):
            try:
                self._stop(label, process)
            except Exception as exc:
                self.errors.append(f'{label} cleanup: {exc}')
        if self.errors and self.tracing:
            self._disable('Profiler finalization failed: ' + '; '.join(self.errors))
            self.errors.clear()
        self.trace = self.producer = None
        if self.marker_file:
            self.marker_file.close()
            self.marker_file = None
        if self.started:
            self.monitor.__exit__(None,None,None)
            self.started = False
            if self.monitor.errors and not self.profiling_skipped:
                self._disable('Telemetry sampling failed: ' + '; '.join(self.monitor.errors))
        if self.log:
            self.log.close()
            self.log = None
        if self.mode == 'local':
            events = [{'name':m['name'], 'cat':'pipeline', 'ph':'X', 'pid':os.getpid(), 'tid':1,
                       'ts':m['start_monotonic_ns']/1000,
                       'dur':(m['end_monotonic_ns']-m['start_monotonic_ns'])/1000}
                      for m in self.markers]
            (self.out/'trace.json').write_text(json.dumps({
                'traceEvents':events, 'displayTimeUnit':'ms',
                'metadata':{'scope':'client/lifecycle spans only; no native stacks or GPU events'}}))
        if self.profiling_skipped:
            self.result = {'status': 'skipped', 'mode': self.requested_mode,
                           'fallback': 'local', 'reasons': self.profiling_skipped}
        self.emit('capture_finalized', errors=self.errors)

    def __exit__(self, *exc):
        self.close()
        return False

    def query(self, sql):
        """Use the stable legacy query-string interface (CSV on stdout)."""
        result = subprocess.run([self.processor, '-Q', sql, str(self.out/'trace.perfetto-trace')],
                                capture_output=True, text=True, timeout=120)
        with (self.out/'profiler.log').open('a') as log:
            log.write('\nSQL: '+sql+'\n'+result.stderr)
        if result.returncode:
            raise RuntimeError('Trace analysis failed: '+result.stderr[-2000:])
        return list(csv.DictReader(io.StringIO(result.stdout)))

    def validate(self):
        """Require recorded spans, native scheduling/stacks and loss diagnostics."""
        if not self.tracing:
            self.result = {'status':'skipped' if self.profiling_skipped else 'complete',
                           'mode':self.requested_mode,
                           'fallback':'local' if self.profiling_skipped else None,
                           'profiling_skipped':list(self.profiling_skipped),
                           'scope':'client spans and telemetry; no native profiling',
                           'markers':self.markers}
            return self.result
        checks = {}
        try:
            required_files = ('perf.data', 'trace.perfetto-trace') if self.full else ('trace.perfetto-trace',)
            for filename in required_files:
                path = self.out/filename
                if not path.exists() or path.stat().st_size == 0:
                    raise RuntimeError(f'Missing/empty {filename}')
            spans = self.query("SELECT name, ts, dur FROM slice WHERE name GLOB 'pipeline:*' OR name GLOB 'first_text:*'")
            recorded = {}
            for row in spans:
                recorded.setdefault(row['name'],[]).append(row)
            missing = [m['name'] for m in self.markers if len(recorded.get(m['name'],[])) != 1
                       or int(recorded[m['name']][0]['dur']) < 0]
            checks['missing_or_duplicate_spans'] = missing
            if missing:
                self.errors.append('Incomplete trace markers: '+', '.join(missing[:5]))
            # A common offset maps CLOCK_MONOTONIC client records into trace time.
            offsets = [int(recorded[m['name']][0]['ts'])-m['start_monotonic_ns']
                       for m in self.markers if len(recorded.get(m['name'],[])) == 1]
            checks['clock_offset_ns'] = sorted(offsets)[len(offsets)//2] if offsets else None
            checks['clock_offset_spread_ns'] = max(offsets)-min(offsets) if offsets else None
            if not offsets or checks['clock_offset_spread_ns'] > 50_000_000:
                self.errors.append('Could not establish consistent trace/client clock mapping')
            pids = ','.join(str(int(p)) for p in self.native_pids) or '-1'
            scheduled = self.query(f'SELECT COUNT(*) AS count FROM sched JOIN thread USING(utid) JOIN process USING(upid) WHERE process.pid IN ({pids})')
            checks['native_scheduling_slices'] = int(scheduled[0]['count'])
            if not checks['native_scheduling_slices']:
                self.errors.append('No scheduling records for the verified native model processes')
            loss = self.query("SELECT name, value FROM stats WHERE value > 0 AND (severity IN ('error','data_loss') OR name GLOB '*overrun*delta' OR name GLOB '*dropped*delta' OR name GLOB '*chunks_overwritten*' OR name GLOB '*chunks_discarded*')")
            checks['loss_or_error_stats'] = loss
            if loss:
                self.errors.append('Trace reports loss/parser errors; see validation stats')
            if self.full:
                report = subprocess.run([self.perf,'report','--stdio','--no-children', '--call-graph','none',
                    '--show-nr-samples','--show-total-period','--fields','overhead,sample,period,dso,symbol',
                    '--percent-limit','0','-i',str(self.out/'perf.data')],capture_output=True,text=True,timeout=120)
                (self.out/'perf_report.txt').write_text(report.stdout+'\n'+report.stderr)
                checks['perf_report_returncode'] = report.returncode
                checks['unknown_symbol_lines'] = sum('[unknown]' in line for line in report.stdout.splitlines())
                if report.returncode or 'Total Lost Samples: 0' not in report.stdout:
                    self.errors.append('perf report failed or does not establish zero lost samples')
                sample_lines = [line for line in report.stdout.splitlines() if '%' in line and not line.lstrip().startswith('#')]
                if not sample_lines or not any('[unknown]' not in line for line in sample_lines):
                    self.errors.append('No usable native symbol samples in perf report')
            if self.full and self.v3d_gpu:
                stages = self.query('SELECT COUNT(*) AS count FROM gpu_slice')
                counters = self.query('SELECT COUNT(*) AS count FROM counter JOIN gpu_counter_track ON counter.track_id = gpu_counter_track.id')
                checks['gpu_stages'] = int(stages[0]['count'])
                checks['gpu_counter_samples'] = int(counters[0]['count'])
                if not checks['gpu_stages'] or not checks['gpu_counter_samples']:
                    self.errors.append('Required GPU stage/counter activity was not captured')
            if self.mode == 'trace' and self.v3d_gpu:
                events = ', '.join(f"'{name}'" for name in GPU_SCHEDULER_EVENTS)
                scheduler = self.query(f'SELECT COUNT(*) AS count FROM ftrace_event WHERE name IN ({events})')
                checks['kernel_gpu_scheduler_events'] = int(scheduler[0]['count'])
                if not checks['kernel_gpu_scheduler_events']:
                    self.errors.append('No kernel GPU scheduler activity was captured')
        except Exception as exc:
            self.errors.append(str(exc))
        self.result = {'status':'complete' if not self.errors else 'failed', 'mode':self.mode,
                       'checks':checks, 'errors':list(self.errors),
                       'commands':self.commands, 'markers':self.markers,
                       'native_pids':self.native_pids}
        return self.result
