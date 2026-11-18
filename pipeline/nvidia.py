"""NVIDIA GPU telemetry through NVML (nvidia-ml-py), sampled by DeviceMonitor.

LiteRT-LM reaches NVIDIA GPUs through Vulkan, not CUDA. NVML gives device-wide
counters only; native GPU tracing exists only for the Pi V3D path in profiling.py.
"""

GPU_FIELDS = ('gpu_util_percent','gpu_memory_used_mb','gpu_power_watts','gpu_temp_c',
              'gpu_sm_clock_mhz','process_tree_gpu_memory_mb')
# LiteRT-LM's GPU weights alone exceed this; less suggests a silent CPU fallback.
GPU_IN_USE_MB = 256


class NvidiaGPU:
    """NVML counters for one NVIDIA GPU, indexed as NVML enumerates devices.

    Utilization is device-wide (fraction of time any kernel ran), not SM occupancy.
    Process memory covers compute and graphics (Vulkan) clients; in containers NVML
    may report host PIDs, so it can be null while device memory still rises.
    """
    def __init__(self,index):
        try:
            import pynvml
            pynvml.nvmlInit()
            self.handle=pynvml.nvmlDeviceGetHandleByIndex(index)
        except Exception as exc:
            raise RuntimeError(f'profiling.gpu_vendor "nvidia" needs nvidia-ml-py and a visible NVIDIA GPU {index}: {exc}')
        self.nvml=pynvml
        self.index=index

    def _read(self,fn,*args):
        try: return fn(self.handle,*args)
        except self.nvml.NVMLError: return None

    def info(self):
        n=self.nvml
        text=lambda v: v.decode() if isinstance(v,bytes) else v
        try: driver=text(n.nvmlSystemGetDriverVersion())
        except n.NVMLError: driver=None
        mem=self._read(n.nvmlDeviceGetMemoryInfo)
        return {'index':self.index,'name':text(self._read(n.nvmlDeviceGetName)),'driver':driver,
                'memory_total_mb':round(mem.total/1e6,1) if mem else None}

    def energy_joules(self):
        """Cumulative board energy since driver load (Volta+), or None."""
        mj=self._read(self.nvml.nvmlDeviceGetTotalEnergyConsumption)
        return mj/1000 if mj is not None else None

    def sample(self,pids):
        n=self.nvml
        util=self._read(n.nvmlDeviceGetUtilizationRates)
        mem=self._read(n.nvmlDeviceGetMemoryInfo)
        power=self._read(n.nvmlDeviceGetPowerUsage)
        held={}
        for fn in (n.nvmlDeviceGetComputeRunningProcesses,n.nvmlDeviceGetGraphicsRunningProcesses):
            for p in self._read(fn) or []:
                if p.pid in pids and p.usedGpuMemory is not None:
                    held[p.pid]=max(held.get(p.pid,0),p.usedGpuMemory)
        return {'gpu_util_percent':util.gpu if util else None,
                'gpu_memory_used_mb':mem.used/1e6 if mem else None,
                'gpu_power_watts':power/1000 if power is not None else None,
                'gpu_temp_c':self._read(n.nvmlDeviceGetTemperature,n.NVML_TEMPERATURE_GPU),
                'gpu_sm_clock_mhz':self._read(n.nvmlDeviceGetClockInfo,n.NVML_CLOCK_SM),
                'process_tree_gpu_memory_mb':sum(held.values())/1e6 if held else None}

    def close(self):
        try: self.nvml.nvmlShutdown()
        except self.nvml.NVMLError: pass


def gpu_use_evidence(telemetry):
    """Describe NVML evidence that the server used the GPU, or None if there is none.

    Memory held or allocated on the device shows the engine placed work there; it
    does not show which operations ran on the GPU.
    """
    held=telemetry.get('process_tree_gpu_memory_mb_max')
    if held and held >= GPU_IN_USE_MB:
        return f'NVML: server process tree held {held} MB GPU memory'
    rise=telemetry.get('gpu_memory_increase_mb_max')
    if rise and rise >= GPU_IN_USE_MB:
        return f'NVML: device memory rose {rise} MB above the pre-launch baseline (device-wide)'
    return None
