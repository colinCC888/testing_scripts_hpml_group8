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

FIELDS = ('timestamp_unix','cpu_temp_c','system_cpu_percent','system_ram_used_mb',
          'system_ram_available_mb','process_tree_rss_mb','process_cpu_percent',
          'cpu_frequency_mhz','measured_power_watts')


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
    are sampled at whole-system level. Does NOT measure GPU utilization.
    Only writes power/energy if an explicitly supplied calibrated meter is read.
    """
    def __init__(self,outdir,pid=None,interval=2.0,power_command=None):
        if interval <= 0: raise ValueError('interval must be positive')
        self.outdir=Path(outdir)
        self.pid=pid
        self.interval=interval
        self.power_command=power_command
        self._stop=threading.Event()
        self._thread=None
        self._values=[]
        self._power_series=[]
        self._writer=None
        self._samplefile=None
        self.start_throttling=None
        self.end_throttling=None

    def __enter__(self):
        import psutil
        self.outdir.mkdir(parents=True,exist_ok=True)
        self.start_throttling=throttling()
        self._samplefile=(self.outdir/'device_samples.csv').open('w',encoding='utf-8',newline='')
        self._writer=csv.DictWriter(self._samplefile,fieldnames=FIELDS)
        self._writer.writeheader()
        psutil.cpu_percent(interval=None)
        self._stop.clear()
        self._thread=threading.Thread(target=self._sample_loop,daemon=True)
        self._thread.start()
        return self

    def _sample_loop(self):
        import psutil
        while not self._stop.is_set():
            vm=psutil.virtual_memory()
            freq=psutil.cpu_freq()
            rss=proc_cpu=None
            if self.pid is not None:
                try:
                    root=psutil.Process(self.pid)
                    procs=[root]+root.children(recursive=True)
                    rss=sum(p.memory_info().rss for p in procs if p.is_running()) /1e6
                    proc_cpu=sum(p.cpu_percent(interval=None) for p in procs if p.is_running())
                except (psutil.NoSuchProcess,psutil.AccessDenied,psutil.ZombieProcess):
                    pass
            tick=time.time()
            watt=power_watts(self.power_command)
            rec={'timestamp_unix':tick,'cpu_temp_c':thermal_c(),
                 'system_cpu_percent':psutil.cpu_percent(interval=None),
                 'system_ram_used_mb':vm.used/1e6,
                 'system_ram_available_mb':vm.available/1e6,
                 'process_tree_rss_mb':rss,'process_cpu_percent':proc_cpu,
                 'cpu_frequency_mhz':freq.current if freq else None,
                 'measured_power_watts':watt}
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
        result={'sample_count':len(self._values),'sample_interval_seconds':self.interval,
                'sampling_duration_seconds':duration,
                'throttling_before':self.start_throttling,
                'throttling_after':self.end_throttling,
                'rss_scope':'model server process + descendants; RSS may double-count shared pages',
                'cpu_utilization_scope':'system-wide; does not measure GPU activity',
                'power_source':self.power_command,
                'power_watts_mean':None,'energy_joules':None,
                'energy_reason':'No calibrated power command provided' if not self.power_command else None}
        for field in FIELDS[1:]:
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
        (self.outdir/'device_summary.json').write_text(json.dumps(result,indent=2)+'\n')
        return False
