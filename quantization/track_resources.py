"""Run a command and record how long it took and what it used: CPU, RAM, disk, network.

Results go to Weights & Biases (one run per stage, time series + summary) and to a local CSV,
so the numbers survive even without W&B. Used by colab_quantize.ipynb; works on the Pi too.

What is measured
  wall_s              elapsed time of the command
  cpu_user_s/sys_s    CPU time of the command and all its children (from the kernel, exact)
  avg_cores           cpu_total_s / wall_s  (how many cores it kept busy on average)
  peak_rss_gb         peak resident memory of the largest process in the tree (kernel, exact)
  peak_tree_rss_gb    peak of the summed RSS of all processes (sampled every --interval s)
  peak_sys_ram_gb     peak RAM in use on the whole machine (sampled)
  disk_*              disk space used at start / end / peak, and bytes read/written
  net_*               bytes received / sent (model download, uploads)
  output_gb           size of --output (file or folder) when the command ends

Python:
    from track_resources import run_tracked
    summary, run = run_tracked(["bash", "export_float.sh", "/content/float"],
                               stage="export_float", job_type="export", output="/content/float")
CLI:
    python track_resources.py --stage export_float --job-type export --output out/float -- \\
        bash export_float.sh out/float
"""

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import threading
import time
from importlib import metadata

import psutil

GB = 1e9


def _size(path):
    if not path or not os.path.exists(path):
        return None
    if os.path.isfile(path):
        return os.path.getsize(path)
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)


def _io():
    d, n = psutil.disk_io_counters(), psutil.net_io_counters()
    return (d.read_bytes if d else 0, d.write_bytes if d else 0, n.bytes_recv, n.bytes_sent)


def machine_info():
    info = {"host_cpu_cores": os.cpu_count(), "host_ram_gb": round(psutil.virtual_memory().total / GB, 1),
            "python": platform.python_version(), "platform": platform.platform()}
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                info["host_cpu_model"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    for pkg in ("litert-torch-nightly", "litert-torch", "litert-quantizer", "ai-edge-quantizer-nightly",
                "torch", "transformers", "huggingface_hub"):
        try:
            info[f"pkg_{pkg}"] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return info


class _Sampler(threading.Thread):
    """Samples the process tree and the machine every `interval` seconds."""

    def __init__(self, pid, interval, disk_path, t0, io0, on_sample):
        super().__init__(daemon=True)
        self.pid, self.interval, self.disk_path = pid, interval, disk_path
        self.t0, self.io0, self.on_sample = t0, io0, on_sample
        self.stop_event = threading.Event()
        self.procs = {}
        self.samples = []

    def _tree(self):
        try:
            root = psutil.Process(self.pid)
            alive = [root] + root.children(recursive=True)
        except psutil.NoSuchProcess:
            return []
        out = []
        for p in alive:
            cached = self.procs.setdefault(p.pid, p)   # reuse objects so cpu_percent has a baseline
            out.append(cached)
        return out

    def sample(self):
        cpu = rss = 0.0
        tree = self._tree()
        for p in tree:
            try:
                cpu += p.cpu_percent(None)
                rss += p.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        vm = psutil.virtual_memory()
        r, w, rx, tx = _io()
        s = {"res/elapsed_s": round(time.time() - self.t0, 1),
             "res/tree_cpu_pct": round(cpu, 1),
             "res/tree_cores": round(cpu / 100, 2),
             "res/tree_rss_gb": round(rss / GB, 3),
             "res/tree_nproc": len(tree),
             "res/sys_cpu_pct": psutil.cpu_percent(None),
             "res/sys_ram_used_gb": round((vm.total - vm.available) / GB, 3),
             "res/sys_ram_pct": vm.percent,
             "res/disk_used_gb": round(psutil.disk_usage(self.disk_path).used / GB, 3),
             "res/disk_read_gb": round((r - self.io0[0]) / GB, 3),
             "res/disk_write_gb": round((w - self.io0[1]) / GB, 3),
             "res/net_recv_gb": round((rx - self.io0[2]) / GB, 3),
             "res/net_sent_gb": round((tx - self.io0[3]) / GB, 3)}
        self.samples.append(s)
        self.on_sample(s)

    def run(self):
        psutil.cpu_percent(None)
        self._tree()
        for p in self.procs.values():
            try:
                p.cpu_percent(None)
            except psutil.Error:
                pass
        while not self.stop_event.wait(self.interval):
            self.sample()

    def stop(self):
        self.stop_event.set()
        self.join(timeout=self.interval + 5)
        self.sample()  # final point


def _start_wandb(use_wandb, project, entity, group, job_type, stage, config, mode):
    if not use_wandb:
        return None
    try:
        import wandb
    except ImportError:
        print("[track] wandb not installed; logging to CSV only")
        return None
    run = wandb.init(project=project, entity=entity, group=group, job_type=job_type, name=stage,
                     config=config, mode=mode)
    run.define_metric("res/elapsed_s")
    run.define_metric("res/*", step_metric="res/elapsed_s")
    return run


def run_tracked(cmd, stage, job_type="stage", config=None, output=None, log_path=None,
                csv_path="resource_log.csv", disk_path="/", interval=2.0, use_wandb=True,
                project="gemma4-e2b-quantization", entity="hpml-group-8", group="quantization",
                wandb_mode=None, finish=True):
    """Run `cmd`, stream its output, and record time/CPU/RAM/disk/network.

    Returns (summary dict, wandb run or None). With finish=False the W&B run stays open so the
    caller can add more summary fields (e.g. upload time) and must call run.finish() itself.
    """
    config = {**machine_info(), **(config or {}), "stage": stage, "cmd": " ".join(map(str, cmd))}
    run = _start_wandb(use_wandb, project, entity, group, job_type, stage, config, wandb_mode)

    disk0 = psutil.disk_usage(disk_path).used
    io0 = _io()
    t0 = time.time()
    proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    sampler = _Sampler(proc.pid, interval, disk_path, t0, io0,
                       on_sample=(run.log if run else (lambda s: None)))
    sampler.start()
    logf = open(log_path, "a", encoding="utf-8") if log_path else None
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
            if logf:
                logf.write(line)
    finally:
        if logf:
            logf.close()
    # wait4 gives exact CPU time and peak RSS for the child and everything it waited for.
    _, status, ru = os.wait4(proc.pid, 0)
    proc.returncode = os.waitstatus_to_exitcode(status)
    wall = time.time() - t0
    sampler.stop()

    samples = sampler.samples
    peak = lambda k: max((s[k] for s in samples), default=None)
    mean = lambda k: round(sum(s[k] for s in samples) / len(samples), 2) if samples else None
    maxrss = ru.ru_maxrss * (1 if sys.platform == "darwin" else 1024)   # Linux reports KB
    r, w, rx, tx = _io()
    disk1 = psutil.disk_usage(disk_path).used
    out_bytes = _size(output)
    cpu_total = ru.ru_utime + ru.ru_stime
    summary = {
        "stage": stage, "job_type": job_type, "returncode": proc.returncode,
        "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
        "wall_s": round(wall, 1), "wall_min": round(wall / 60, 2),
        "cpu_user_s": round(ru.ru_utime, 1), "cpu_sys_s": round(ru.ru_stime, 1),
        "cpu_total_s": round(cpu_total, 1), "avg_cores": round(cpu_total / wall, 2) if wall else None,
        "mean_tree_cpu_pct": mean("res/tree_cpu_pct"), "peak_tree_cpu_pct": peak("res/tree_cpu_pct"),
        "peak_rss_gb": round(maxrss / GB, 3), "peak_tree_rss_gb": peak("res/tree_rss_gb"),
        "peak_sys_ram_gb": peak("res/sys_ram_used_gb"), "peak_sys_ram_pct": peak("res/sys_ram_pct"),
        "disk_used_start_gb": round(disk0 / GB, 2), "disk_used_end_gb": round(disk1 / GB, 2),
        "disk_used_peak_gb": peak("res/disk_used_gb"), "disk_delta_gb": round((disk1 - disk0) / GB, 2),
        "disk_read_gb": round((r - io0[0]) / GB, 2), "disk_write_gb": round((w - io0[1]) / GB, 2),
        "net_recv_gb": round((rx - io0[2]) / GB, 2), "net_sent_gb": round((tx - io0[3]) / GB, 2),
        "output_gb": round(out_bytes / GB, 3) if out_bytes is not None else None,
        "host_cpu_cores": config.get("host_cpu_cores"), "host_ram_gb": config.get("host_ram_gb"),
    }
    for k, v in (config or {}).items():
        if k.startswith("variant") or k in ("recipe",):
            summary[k] = v

    if run:
        run.summary.update(summary)
        if finish:
            run.finish()
    if csv_path:
        append_csv(csv_path, summary)
    print(f"\n[track] {stage}: exit {proc.returncode}, {wall / 60:.1f} min, "
          f"{summary['avg_cores']} cores avg, peak RSS {summary['peak_rss_gb']} GB, "
          f"peak machine RAM {summary['peak_sys_ram_gb']} GB, disk {summary['disk_delta_gb']:+} GB")
    return summary, run


def append_csv(path, row):
    """Append a row; widen the header if new columns appear."""
    rows = []
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    rows.append(row)
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--job-type", default="stage")
    ap.add_argument("--output", help="file or folder whose size to record at the end")
    ap.add_argument("--log", help="also append the command output to this file")
    ap.add_argument("--csv", default="resource_log.csv")
    ap.add_argument("--disk-path", default="/")
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--config", default="{}", help="extra W&B config as JSON")
    ap.add_argument("--project", default="gemma4-e2b-quantization")
    ap.add_argument("--entity", default="hpml-group-8")
    ap.add_argument("--group", default="quantization")
    ap.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default=None)
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- command to run")
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        ap.error("give the command after --")
    summary, _ = run_tracked(cmd, a.stage, a.job_type, json.loads(a.config), a.output, a.log, a.csv,
                             a.disk_path, a.interval, not a.no_wandb, a.project, a.entity, a.group,
                             a.wandb_mode)
    sys.exit(summary["returncode"])


if __name__ == "__main__":
    main()
