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


# Capture owns the tracebox, Mesa and perf sampling processes; server PIDs are
# scoped into their configs only after the managed server is ready.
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


GPU_SCHEDULER_EVENTS = ('drm_sched_job', 'drm_run_job', 'drm_sched_process_job',
                        'drm_sched_job_queue', 'drm_sched_job_run', 'drm_sched_job_done')
V3D_COMPUTE_EVENTS = ('v3d_submit_csd', 'v3d_csd_irq')
V3D_RESET_EVENTS = ('v3d_reset_begin', 'v3d_reset_end')
V3D_RENDER_EVENTS = ('v3d_submit_cl', 'v3d_rcl_irq', 'v3d_bcl_irq',
                     'v3d_submit_csd_ioctl', 'v3d_cache_clean_begin', 'v3d_cache_clean_end')


def trace_config(gpu=False, buffer_kb=65536, *, gpu_scheduler=False, native_pids=(),
                 cpu_sample_frequency_hz=49, available_gpu_events=None):
    """Stream to disk without a fixed duration. SIGINT ends and flushes the session."""
    sources = '''
write_into_file: true
file_write_period_ms: 1000
flush_period_ms: 1000
buffers { size_kb: %d fill_policy: %s }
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
''' % (buffer_kb, 'RING_BUFFER' if gpu_scheduler else 'DISCARD')
    if gpu_scheduler:
        sources += '  ftrace_events: "power/cpu_idle"\n'
        for event in GPU_SCHEDULER_EVENTS:
            if available_gpu_events is None or f'gpu_scheduler:{event}' in available_gpu_events:
                sources += f'  ftrace_events: "gpu_scheduler/{event}"\n'
        for event in (*V3D_COMPUTE_EVENTS, *V3D_RENDER_EVENTS, *V3D_RESET_EVENTS):
            if available_gpu_events is None or f'v3d:{event}' in available_gpu_events:
                sources += f'  ftrace_events: "v3d/{event}"\n'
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
    if native_pids:
        pids = sorted({int(pid) for pid in native_pids})
        if any(pid <= 0 for pid in pids):
            raise ValueError('Native profiling PIDs must be positive')
        if type(cpu_sample_frequency_hz) is not int or not 1 <= cpu_sample_frequency_hz <= 200:
            raise ValueError('cpu_sample_frequency_hz must be an integer from 1 to 200')
        sources += f'''
data_sources {{ config {{ name: "linux.perf" perf_event_config {{
  timebase {{ frequency: {cpu_sample_frequency_hz} timestamp_clock: PERF_CLOCK_MONOTONIC }}
  callstack_sampling {{
    scope {{ {' '.join(f'target_pid: {pid}' for pid in pids)} }}
    user_frames: UNWIND_DWARF
  }}
}} }} }}
'''
    return sources


class Capture:
    """Own telemetry, Perfetto, markers and validation for one real inference trial.

    No privilege changes: tools and trace_marker must already be accessible.
    Native profilers attach to the managed server process tree at inference start.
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
        self.gpu_trace = self.v3d_gpu and self.tracing
        self.emit = emit
        nvidia = settings.get('nvidia_gpu_index', 0) if self.gpu_vendor == 'nvidia' else None
        self.monitor = DeviceMonitor(out, interval=interval, power_command=power_command, nvidia_gpu=nvidia)
        self.trace = self.producer = self.marker_file = self.log = None
        self.processor = None
        self.processor_unavailable_reason = None
        self.marker_unavailable_reason = None
        self.started = False
        self.trace_active = False
        self.markers = []
        self.errors = []
        self.commands = []
        self.native_pids = []
        self.available_gpu_events = None
        self.trace_prefix = []
        self.cpu_profiler = None
        self._active_phase = None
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
            if self.v3d_gpu:
                self._gpu_preflight()
            try:
                self.processor = executable(self.settings.get('trace_processor', 'trace_processor_shell'))
            except ValueError as exc:
                # Perfetto's launcher caches versioned binaries without adding them to PATH.
                cached = []
                if self.v3d_gpu and self.settings.get('trace_processor', 'trace_processor_shell') == 'trace_processor_shell':
                    cached = sorted((Path.home() / '.local/share/perfetto/prebuilts').glob('trace_processor_shell-*'))
                self.processor = next((str(p) for p in reversed(cached) if p.is_file() and os.access(p, os.X_OK)), None)
                if self.processor:
                    self.emit('trace_processor_selected', path=self.processor)
                else:
                    self.processor_unavailable_reason = str(exc)
                    self.emit('trace_analysis_unavailable', reason=self.processor_unavailable_reason)
            configured = self.settings.get('trace_marker')
            candidates = [Path(configured)] if configured else [
                Path('/sys/kernel/tracing/trace_marker'), Path('/sys/kernel/debug/tracing/trace_marker')]
            self.marker_path = None
            marker_errors = []
            for candidate in candidates:
                try:
                    if candidate.exists() and os.access(candidate, os.W_OK):
                        self.marker_path = candidate
                        break
                except OSError as exc:
                    marker_errors.append(f'{type(exc).__name__}: {exc}')
            if self.marker_path is None:
                self._disable_markers('; '.join(marker_errors) or 'No writable trace_marker')
            if self.full and self.v3d_gpu:
                mesa = self.settings.get('mesa_build')
                if not mesa:
                    raise ValueError('GPU full profiling requires profiling.mesa_build')
                self.meson = executable('meson')
                self.pps = executable(Path(mesa)/'src/tool/pps/pps-producer')
        except (OSError, RuntimeError, ValueError) as exc:
            self._disable(f'{type(exc).__name__}: {exc}')

    def _gpu_preflight(self):
        self.trace_prefix = [] if os.geteuid() == 0 else [executable('sudo'), '-n']
        probe = subprocess.run(self.trace_prefix + ['cat', '/sys/kernel/tracing/available_events'],
                               capture_output=True, text=True, timeout=10)
        writable = subprocess.run(self.trace_prefix + ['test', '-w', '/sys/kernel/tracing/tracing_on'],
                                  capture_output=True, text=True, timeout=10)
        if probe.returncode or writable.returncode:
            raise RuntimeError('Root tracefs access unavailable; authorize sudo before starting capture')
        self.available_gpu_events = set(probe.stdout.split())
        required = {f'v3d:{name}' for name in V3D_COMPUTE_EVENTS}
        if not required <= self.available_gpu_events or not any(
            f'gpu_scheduler:{name}' in self.available_gpu_events for name in GPU_SCHEDULER_EVENTS
        ):
            raise RuntimeError('Required V3D CSD or DRM scheduler tracepoints unavailable')
        self.emit('gpu_tracepoint_preflight', enabled=sorted(self.available_gpu_events.intersection(
            {f'gpu_scheduler:{n}' for n in GPU_SCHEDULER_EVENTS} |
            {f'v3d:{n}' for n in (*V3D_COMPUTE_EVENTS, *V3D_RENDER_EVENTS, *V3D_RESET_EVENTS)})))

    def _disable_markers(self, reason):
        self.marker_path = None
        self.marker_file = None
        self.marker_unavailable_reason = reason
        self.emit('trace_markers_unavailable', reason=reason)

    def _open_marker(self):
        if self.marker_path is None:
            return
        try:
            self.marker_file = self.marker_path.open('w', buffering=1)
        except OSError as exc:
            self._disable_markers(f'{type(exc).__name__}: {exc}')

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
        stdout = kwargs.pop('stdout', self.log)
        return subprocess.Popen(command, stdout=stdout, stderr=self.log,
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
            return self
        except BaseException:
            self.close()
            raise

    def _process_tree_pids(self, pid):
        import psutil
        try:
            root = psutil.Process(int(pid))
            return sorted({root.pid, *(child.pid for child in root.children(recursive=True))})
        except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
            raise RuntimeError(f'Cannot enumerate LiteRT-LM process tree for PID {pid}: {exc}') from exc

    def start_trace(self, server_pid):
        """Start recording for the server process."""
        if not self.tracing or self.trace_active:
            return
        try:
            self.native_pids = self._process_tree_pids(server_pid)
            self._open_marker()
            if self.full and self.v3d_gpu:
                env = dict(os.environ, V3D_DS_COUNTER='cycle-count,CLE-bin-thread-active-cycles,QPU-total-uniform-cache-hit')
                self.producer = self._start([self.pps], env=env)
            config = self.out/'perfetto.cfg'
            config.write_text(trace_config(
                self.full and self.v3d_gpu, self.settings.get('buffer_kb', 131072 if self.v3d_gpu else 65536),
                gpu_scheduler=self.v3d_gpu, native_pids=self.native_pids,
                cpu_sample_frequency_hz=self.settings.get('cpu_sample_frequency_hz', 49),
                available_gpu_events=self.available_gpu_events,
            ))
            # tracebox runs as root and creates output mode 0600. Precreate it as
            # the pipeline user so hashing, validation and W&B can read it.
            if self.v3d_gpu:
                (self.out/'trace.perfetto-trace').touch(exist_ok=False)
            reader, writer = os.pipe()
            try:
                if self.v3d_gpu:
                    sockets = ['--system-sockets'] if self.full else []
                    self.trace = self._start(self.trace_prefix + [self.tracebox, *sockets, '--txt',
                        '-c', str(config.resolve()), '-o', str((self.out/'trace.perfetto-trace').resolve()),
                        '--notify-fd', '1'], stdout=writer)
                else:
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
            if self.full:
                pids = ','.join(str(pid) for pid in self.native_pids)
                command = [self.perf, 'record', '-e', 'cycles:u', '-F', '49',
                           '--call-graph', 'dwarf,8192', '--clockid', 'mono', '--sample-cpu',
                           '--switch-events', '--timestamp', '-o',
                           str((self.out/'perf.data').resolve()), '-p', pids, '--inherit']
                self.cpu_profiler = self._start(command)
            self.trace_active = True
            self.check_health()
            if self.trace_active:
                self.emit('capture_ready', pid=self.trace.pid, native_pids=self.native_pids,
                          clock='monotonic',
                          marker_path=str(self.marker_path) if self.marker_file else None,
                          request_markers_available=self.marker_file is not None)
        except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
            self.stop_trace()
            self._disable(f'{type(exc).__name__}: {exc}')

    def stop_trace(self):
        """Flush the inference-only trace before server shutdown."""
        self.trace_active = False
        if self.marker_file:
            self.marker_file.close()
            self.marker_file = None
        for label, process in (('CPU profiler', self.cpu_profiler),
                               ('Perfetto', self.trace), ('Mesa producer', self.producer)):
            try:
                self._stop(label, process)
            except Exception as exc:
                self.errors.append(f'{label} cleanup: {exc}')
        self.cpu_profiler = self.trace = self.producer = None
        if self.errors and self.tracing:
            self._disable('Profiler finalization failed: ' + '; '.join(self.errors))
            self.errors.clear()

    def server_command(self, native):
        """Apply the optional Mesa environment wrapper without changing server behavior."""
        command = list(native)
        if self.full and self.v3d_gpu:
            command = [self.meson, 'devenv', '-C', self.settings['mesa_build'], '--'] + command
        if self.v3d_gpu and self.tracing:
            command = ['/bin/sh', '-c', 'kill -STOP $$; exec "$@"', 'trace-launch'] + command
        self.commands.append(command)
        return command

    def server_environment(self):
        env = dict(os.environ)
        if self.full and self.v3d_gpu:
            env['MESA_GPU_TRACES'] = 'perfetto'
            if self.settings.get('gpu_icd'):
                env['VK_ICD_FILENAMES'] = self.settings['gpu_icd']
        if self.gpu_trace and self.tracing:
            env.setdefault('V3D_WEBGPU_OVERRIDE', '1')
            broadcom_icd = Path('/usr/share/vulkan/icd.d/broadcom_icd.json')
            if not env.get('VK_DRIVER_FILES') and not env.get('VK_ICD_FILENAMES') and broadcom_icd.is_file():
                env['VK_DRIVER_FILES'] = str(broadcom_icd)
            self.emit('gpu_vulkan_environment',
                      v3d_webgpu_override=env.get('V3D_WEBGPU_OVERRIDE'),
                      vk_driver_files=env.get('VK_DRIVER_FILES'),
                      vk_icd_filenames=env.get('VK_ICD_FILENAMES'))
        return env

    def attach(self, process):
        self.monitor.pid = process.pid
        self.emit('server_launched', pid=process.pid)
        if self.v3d_gpu and self.tracing:
            import psutil
            try:
                deadline = time.monotonic() + self.timeout
                child = psutil.Process(process.pid)
                while child.status() != psutil.STATUS_STOPPED:
                    if process.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError('Server did not stop before trace startup')
                    time.sleep(0.01)
                self.start_trace(process.pid)
            finally:
                os.kill(process.pid, signal.SIGCONT)

    def check_health(self):
        if self.monitor.errors:
            self._disable('Telemetry sampling failed: ' + '; '.join(self.monitor.errors))
            self.stop_trace()
            return
        for label, process in (('CPU profiler', self.cpu_profiler),
                               ('Perfetto', self.trace), ('Mesa producer', self.producer)):
            if process is not None and process.poll() is not None:
                self._stop(label, process)
                if label == 'CPU profiler':
                    self.cpu_profiler = None
                elif label == 'Perfetto':
                    self.trace = None
                else:
                    self.producer = None
                self._disable(f'{label} exited prematurely ({process.returncode})')
                self.stop_trace()
                return

    @contextlib.contextmanager
    def span(self, name):
        """Atrace-style spans appear in Perfetto with precisely the saved request IDs."""
        if any(c in name for c in '|\n\r') or len(name.encode()) > 900:
            raise ValueError('Unsafe trace marker name')
        self.check_health()
        start = time.monotonic_ns()
        marker_started = bool(self.marker_file)
        tracing_started = self.trace_active
        if marker_started:
            self.marker_file.write(f'B|{os.getpid()}|{name}\n')
            self.marker_file.flush()
        self.emit('span_start', name=name)
        try:
            yield
        finally:
            if self.marker_file and (not self.gpu_trace or marker_started):
                self.marker_file.write('E\n')
                self.marker_file.flush()
            if (self.trace_active and (not self.gpu_trace or tracing_started)) or not self.tracing:
                self.markers.append({'name':name, 'start_monotonic_ns':start,
                                     'end_monotonic_ns':time.monotonic_ns()})
            self.emit('span_end', name=name)

    def _begin_phase(self, name, start_ns):
        if self.marker_file:
            self.marker_file.write(f'B|{os.getpid()}|{name}\n')
            self.marker_file.flush()
        self._active_phase = {'name': name, 'start_monotonic_ns': start_ns}
        self.emit('phase_proxy_start', name=name, monotonic_ns=start_ns)

    def _end_phase(self, end_ns):
        phase = self._active_phase
        if phase is None:
            return
        if self.marker_file:
            self.marker_file.write('E\n')
            self.marker_file.flush()
        if self.trace_active or not self.tracing:
            self.markers.append({**phase, 'end_monotonic_ns': end_ns})
        self.emit('phase_proxy_end', name=phase['name'], monotonic_ns=end_ns)
        self._active_phase = None

    @contextlib.contextmanager
    def request_span(self, request_id, *, scored=True):
        """Mark client-observed prefill/first-text/decode boundaries, not engine phases."""
        marker = f'pipeline:request:{request_id}' if scored else f'pipeline:{request_id}'
        with self.span(marker):
            self._begin_phase(f'phase_proxy:prefill:{request_id}', time.monotonic_ns())
            try:
                yield
            finally:
                self._end_phase(time.monotonic_ns())

    def first_text(self, request_id, timestamp):
        self.emit('first_text', request_id=request_id, monotonic_ns=timestamp)
        if self._active_phase and self._active_phase['name'] == f'phase_proxy:prefill:{request_id}':
            self._end_phase(timestamp)
        with self.span(f'first_text:{request_id}'):
            pass
        if self.trace_active or not self.tracing:
            self._begin_phase(f'phase_proxy:decode:{request_id}', timestamp)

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
        self.stop_trace()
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
        if self.processor is None:
            raise RuntimeError('trace_processor_shell is unavailable; SQL analysis was not performed')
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
        if self.marker_unavailable_reason and (not self.v3d_gpu or self.processor is None):
            required_files = ('perf.data', 'trace.perfetto-trace') if self.full else ('trace.perfetto-trace',)
            checks = {}
            missing = []
            for name in required_files:
                path = self.out/name
                size = path.stat().st_size if path.is_file() else 0
                checks[f'{name.replace(".", "_")}_bytes'] = size
                if size == 0:
                    missing.append(name)
            if missing:
                self.result = {
                    'status': 'failed', 'mode': self.mode, 'checks': checks,
                    'errors': [f'Missing/empty {name}' for name in missing],
                    'commands': self.commands, 'markers': self.markers,
                    'native_pids': self.native_pids,
                }
                return self.result
            reasons = [self.marker_unavailable_reason]
            if self.processor_unavailable_reason:
                reasons.append(self.processor_unavailable_reason)
            self.result = {
                'status': 'captured_unvalidated', 'mode': self.mode, 'checks': checks,
                'errors': [],
                'validation_skipped_reason': '; '.join(reasons),
                'scope': 'raw Perfetto capture; request markers and SQL validation unavailable',
                'commands': self.commands, 'markers': self.markers,
                'native_pids': self.native_pids,
            }
            return self.result
        if self.processor is None:
            required_files = ('perf.data', 'trace.perfetto-trace') if self.full else ('trace.perfetto-trace',)
            checks = {}
            missing = []
            for name in required_files:
                path = self.out/name
                size = path.stat().st_size if path.is_file() else 0
                checks[f'{name.replace(".", "_")}_bytes'] = size
                if size == 0:
                    missing.append(name)
            if missing:
                self.result = {
                    'status': 'failed', 'mode': self.mode, 'checks': checks,
                    'errors': [f'Missing/empty {name}' for name in missing],
                    'commands': self.commands, 'markers': self.markers,
                    'native_pids': self.native_pids,
                }
                return self.result
            self.result = {
                'status': 'captured_unvalidated', 'mode': self.mode, 'checks': checks,
                'errors': [],
                'validation_skipped_reason': self.processor_unavailable_reason,
                'scope': 'raw Perfetto capture; SQL validation and summaries unavailable',
                'commands': self.commands, 'markers': self.markers,
                'native_pids': self.native_pids,
            }
            return self.result
        checks = {}
        try:
            required_files = ('perf.data', 'trace.perfetto-trace') if self.full else ('trace.perfetto-trace',)
            for filename in required_files:
                path = self.out/filename
                if not path.exists() or path.stat().st_size == 0:
                    raise RuntimeError(f'Missing/empty {filename}')
            spans = self.query("SELECT name, ts, dur FROM slice WHERE name GLOB 'pipeline:*' "
                               "OR name GLOB 'first_text:*' OR name GLOB 'phase_proxy:*'")
            recorded = {}
            for row in spans:
                recorded.setdefault(row['name'],[]).append(row)
            missing = [m['name'] for m in self.markers if len(recorded.get(m['name'],[])) != 1
                       or int(recorded[m['name']][0]['dur']) < 0]
            checks['missing_or_duplicate_spans'] = missing
            checks['request_spans'] = sum(name.startswith('pipeline:request:') for name in recorded)
            checks['ttft_markers'] = sum(name.startswith('first_text:') for name in recorded)
            checks['phase_proxy_spans'] = sum(name.startswith('phase_proxy:') for name in recorded)
            if missing and (not self.v3d_gpu or not self.marker_unavailable_reason):
                self.errors.append('Incomplete trace markers: '+', '.join(missing[:5]))
            if (not self.v3d_gpu or not self.marker_unavailable_reason) and (not checks['request_spans'] or not checks['ttft_markers'] or not checks['phase_proxy_spans']):
                self.errors.append('Inference request, TTFT, or phase proxy markers are missing')
            # A common offset maps CLOCK_MONOTONIC client records into trace time.
            offsets = [int(recorded[m['name']][0]['ts'])-m['start_monotonic_ns']
                       for m in self.markers if len(recorded.get(m['name'],[])) == 1]
            checks['clock_offset_ns'] = sorted(offsets)[len(offsets)//2] if offsets else None
            checks['clock_offset_spread_ns'] = max(offsets)-min(offsets) if offsets else None
            if (not self.v3d_gpu or not self.marker_unavailable_reason) and (not offsets or checks['clock_offset_spread_ns'] > 50_000_000):
                self.errors.append('Could not establish consistent trace/client clock mapping')
            pids = ','.join(str(int(p)) for p in self.native_pids) or '-1'
            scheduled = self.query(f'SELECT COUNT(*) AS count FROM sched JOIN thread USING(utid) JOIN process USING(upid) WHERE process.pid IN ({pids})')
            checks['native_scheduling_slices'] = int(scheduled[0]['count'])
            if not checks['native_scheduling_slices']:
                self.errors.append('No scheduling records for the verified native model processes')
            samples = self.query(
                f'SELECT COUNT(*) AS count, COUNT(s.callsite_id) AS callstacks '
                f'FROM perf_sample s JOIN thread USING (utid) JOIN process USING (upid) '
                f'WHERE process.pid IN ({pids})'
            )
            checks['native_cpu_samples'] = int(samples[0]['count'])
            checks['native_cpu_callstack_samples'] = int(samples[0]['callstacks'])
            if not checks['native_cpu_samples'] or not checks['native_cpu_callstack_samples']:
                self.errors.append('No process-scoped CPU callstack samples were captured')
            loss = self.query("SELECT name, value FROM stats WHERE value > 0 AND (severity IN ('error','data_loss') OR name GLOB '*overrun*delta' OR name GLOB '*dropped*delta' OR name GLOB '*chunks_overwritten*' OR name GLOB '*chunks_discarded*')")
            checks['loss_or_error_stats'] = loss
            cpu_sampling_warnings = [row for row in loss if row['name'] == 'perf_samples_skipped'] if self.v3d_gpu else []
            blocking_loss = [row for row in loss if row not in cpu_sampling_warnings]
            if cpu_sampling_warnings:
                checks['cpu_sampling_warnings'] = cpu_sampling_warnings
                checks['cpu_process_coverage'] = 'unvalidated; skipped samples can leave a process absent'
            if blocking_loss:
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
                    self.errors.append('Mesa stage/counter data missing; producer connectivity is unverified')
            if self.v3d_gpu:
                event_names = (*GPU_SCHEDULER_EVENTS, *V3D_COMPUTE_EVENTS, *V3D_RENDER_EVENTS, *V3D_RESET_EVENTS)
                events = ', '.join(f"'{name}'" for name in event_names)
                rows = self.query(
                    f'SELECT name, COUNT(*) AS count FROM ftrace_event '
                    f'WHERE name IN ({events}) GROUP BY name'
                )
                counts = {row['name']: int(row['count']) for row in rows}
                checks['gpu_event_counts'] = counts
                checks['kernel_gpu_scheduler_events'] = sum(
                    counts.get(name, 0) for name in GPU_SCHEDULER_EVENTS
                )
                checks['v3d_csd_submit_events'] = counts.get(V3D_COMPUTE_EVENTS[0], 0)
                checks['v3d_csd_irq_events'] = counts.get(V3D_COMPUTE_EVENTS[1], 0)
                checks['v3d_reset_events'] = sum(counts.get(name, 0) for name in V3D_RESET_EVENTS)
                # Expand the small set of request windows into timestamp predicates.
                # A correlated lookup into slice for every event is prohibitively
                # expensive on traces with hundreds of thousands of GPU jobs.
                windows = [(int(row['ts']), int(row['ts']) + int(row['dur']))
                           for row in spans
                           if (row['name'].startswith('pipeline:request:') or
                               ':warmup:' in row['name'] and row['name'].startswith('pipeline:'))
                           and int(row['dur']) >= 0]
                overlap = ' OR '.join(f'(e.ts >= {start} AND e.ts < {end})'
                                      for start, end in windows) or '0'
                submitters = self.query(f"""SELECT e.name AS event, t.tid, t.name AS thread, p.pid,
                    p.name AS process, COUNT(*) AS count, MIN(e.ts) AS first_ts, MAX(e.ts) AS last_ts,
                    SUM(CASE WHEN {overlap} THEN 1 ELSE 0 END) AS request_events
                    FROM ftrace_event e LEFT JOIN thread t ON e.utid = t.utid
                    LEFT JOIN process p ON t.upid = p.upid
                    WHERE e.name IN ('v3d_submit_csd', 'v3d_submit_csd_ioctl')
                    GROUP BY e.name, t.tid, t.name, p.pid, p.name ORDER BY count DESC""")
                checks['v3d_submitters'] = submitters
                checks['gpu_events_captured'] = bool(checks['v3d_csd_submit_events'] and
                                                      checks['v3d_csd_irq_events'] and
                                                      checks['kernel_gpu_scheduler_events'])
                # The trace covers server initialization through the last request.
                # Match process IDs directly; do not infer client ownership from event order.
                attributed = [row for row in submitters if row.get('pid') and
                              int(row['pid']) in self.native_pids and int(row['count']) > 0]
                checks['gpu_litert_attribution'] = 'confirmed' if attributed else 'unconfirmed'
                checks['gpu_attributed_submitters'] = attributed
                if not attributed:
                    self.errors.append('GPU submissions could not be attributed to the LiteRT-LM process tree')
                if not checks['kernel_gpu_scheduler_events']:
                    self.errors.append('No kernel GPU scheduler activity was captured')
                if not checks['v3d_csd_submit_events'] or not checks['v3d_csd_irq_events']:
                    self.errors.append('V3D CSD submit/IRQ tracepoints are missing')
        except Exception as exc:
            self.errors.append(str(exc))
        self.result = {'status':('failed' if self.errors else 'captured_unvalidated' if self.v3d_gpu and (self.marker_unavailable_reason or checks.get('cpu_sampling_warnings')) else 'complete'), 'mode':self.mode,
                       'checks':checks, 'errors':list(self.errors),
                       'commands':self.commands, 'markers':self.markers,
                       'native_pids':self.native_pids}
        if self.v3d_gpu and checks.get('cpu_sampling_warnings'):
            reasons = ([self.marker_unavailable_reason] if self.marker_unavailable_reason else [])
            reasons.append('Skipped CPU perf samples may leave a process absent; CPU process coverage is unvalidated')
            self.result['validation_skipped_reason'] = '; '.join(reasons)
        return self.result
