"""Background sampling of Pi temperature, CPU use and server memory during a trial."""
import csv
import json
import subprocess
import threading
import time
from pathlib import Path

FIELDS = ('timestamp_unix', 'monotonic_ns', 'cpu_temp_c', 'cpu_frequency_mhz', 'system_cpu_percent',
          'process_cpu_percent', 'process_tree_rss_mb', 'system_ram_used_mb')
SUMMARY_FIELDS = FIELDS[2:]


def cpu_temp_c():
    try:
        return int(Path('/sys/class/thermal/thermal_zone0/temp').read_text().strip()) / 1000
    except (OSError, ValueError):
        return None


def throttling():
    """Decode `vcgencmd get_throttled`; None values when the tool is unavailable."""
    try:
        result = subprocess.run(['vcgencmd', 'get_throttled'], capture_output=True, text=True, timeout=3)
        bits = int(result.stdout.strip().split('0x', 1)[1], 16)
        return {'raw': result.stdout.strip(), 'currently_throttled': bool(bits & 0xf),
                'has_ever_throttled': bool(bits & 0xf0000)}
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return {'raw': None, 'currently_throttled': None, 'has_ever_throttled': None}


class Telemetry:
    """Write telemetry.csv while running and telemetry_summary.json on exit.

    Set `pid` once the server starts to include its process tree. CPU percent
    for the process tree is summed across processes (400% = four busy cores).
    """

    def __init__(self, outdir, interval=2.0):
        self.outdir = Path(outdir)
        self.interval = interval
        self.pid = None
        self.errors = []
        self.samples = []
        self.summary = {}
        self._stop = threading.Event()
        self._thread = None
        self._processes = {}

    def __enter__(self):
        import psutil
        self._throttling_before = throttling()
        self._file = (self.outdir / 'telemetry.csv').open('w', newline='', encoding='utf-8')
        self._writer = csv.DictWriter(self._file, fieldnames=FIELDS)
        self._writer.writeheader()
        psutil.cpu_percent(interval=None)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self):
        try:
            while not self._stop.is_set():
                self._sample()
                self._stop.wait(self.interval)
        except Exception as exc:
            self.errors.append(f'Telemetry sampling failed: {type(exc).__name__}: {exc}')

    def _sample(self):
        import psutil
        rss = process_cpu = None
        if self.pid is not None:
            try:
                root = psutil.Process(self.pid)
                processes = [root, *root.children(recursive=True)]
                alive = {p.pid for p in processes}
                self._processes = {pid: p for pid, p in self._processes.items() if pid in alive}
                rss = sum(p.memory_info().rss for p in processes) / 1e6
                process_cpu = sum(self._processes.setdefault(p.pid, p).cpu_percent(interval=None)
                                  for p in processes)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                pass
        try:
            frequency = psutil.cpu_freq()
        except (OSError, NotImplementedError):
            frequency = None
        row = {'timestamp_unix': time.time(), 'monotonic_ns': time.monotonic_ns(),
               'cpu_temp_c': cpu_temp_c(),
               'cpu_frequency_mhz': frequency.current if frequency else None,
               'system_cpu_percent': psutil.cpu_percent(interval=None),
               'process_cpu_percent': process_cpu, 'process_tree_rss_mb': rss,
               'system_ram_used_mb': psutil.virtual_memory().used / 1e6}
        self._writer.writerow(row)
        self._file.flush()
        self.samples.append(row)

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval + 5)
        self._file.close()
        summary = {'sample_count': len(self.samples), 'interval_seconds': self.interval,
                   'throttling_before': self._throttling_before, 'throttling_after': throttling(),
                   'errors': self.errors}
        for field in SUMMARY_FIELDS:
            values = [row[field] for row in self.samples if row[field] is not None]
            summary[f'{field}_max'] = round(max(values), 3) if values else None
            summary[f'{field}_mean'] = round(sum(values) / len(values), 3) if values else None
        self.summary = summary
        (self.outdir / 'telemetry_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        return False
