#!/usr/bin/env python3
"""Linux process-tree and device telemetry for CPU inference measurements."""
import argparse
import csv
import datetime as dt
import json
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import threading
import time


def read_text(path):
    try:
        return Path(path).read_text().strip()
    except (OSError, PermissionError):
        return None


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def integer_file(path):
    text = read_text(path)
    return int(text) if text is not None else None


def cpu_times():
    result = {}
    for line in Path("/proc/stat").read_text().splitlines():
        fields = line.split()
        if fields and (fields[0] == "cpu" or re.fullmatch(r"cpu\d+", fields[0])):
            values = [int(value) for value in fields[1:9]]
            result[fields[0]] = (sum(values), values[3], values[4])
    return result


def memory_info():
    result = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        result[key] = int(value.split()[0]) * 1024
    return result


def swap_counts():
    values = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        key, value = line.split()
        if key in ("pswpin", "pswpout"):
            values[key] = int(value)
    return values


def process_stats():
    result = {}
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        text = read_text(path / "stat")
        if not text:
            continue
        try:
            fields = text[text.rfind(")") + 2:].split()
            result[int(path.name)] = {
                "ppid": int(fields[1]), "ticks": int(fields[11]) + int(fields[12]),
                "start_ticks": int(fields[19]), "rss_bytes": int(fields[21]) * PAGE_SIZE,
                "threads": int(fields[17]),
            }
        except (ValueError, IndexError):
            continue
    return result


def process_tree(stats, root_pid):
    if root_pid is None:
        return {}
    members = {root_pid}
    while True:
        additions = {pid for pid, item in stats.items() if item["ppid"] in members} - members
        if not additions:
            break
        members.update(additions)
    return {pid: stats[pid] for pid in members if pid in stats}


PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")
TICKS_PER_SECOND = os.sysconf("SC_CLK_TCK")
CORES = os.cpu_count()
GIB = 1024 ** 3


class Sampler:
    def __init__(self, interval, output):
        self.interval = interval
        self.output = output
        self.start = time.monotonic()
        self.lock = threading.Lock()
        self.state = {"run": 0, "phase": "idle_before", "pid": None}
        self.stop_event = threading.Event()
        self.events = []
        self.rows = []
        self.thread = threading.Thread(target=self.sample_loop, daemon=True)
        self.error = None

    def event(self, kind, run=0, phase=None, pid=None):
        now = time.monotonic() - self.start
        with self.lock:
            self.events.append({"t_seconds": now, "kind": kind, "run": run})
            if phase is not None:
                self.state = {"run": run, "phase": phase, "pid": pid}
        return now

    def sample_loop(self):
        previous_cpu = None
        previous_tree = {}
        previous_time = None
        writer = None
        deadline = time.monotonic()
        try:
            with self.output.open("w", newline="") as stream:
                while not self.stop_event.is_set():
                    now = time.monotonic()
                    with self.lock:
                        state = self.state.copy()
                    current_cpu = cpu_times()
                    mem = memory_info()
                    swap = swap_counts()
                    tree = process_tree(process_stats(), state["pid"])
                    row = {
                        "t_seconds": round(now - self.start, 5),
                        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                        "run": state["run"], "phase": state["phase"],
                        "benchmark_root_pid": state["pid"],
                        "benchmark_rss_gib": sum(item["rss_bytes"] for item in tree.values()) / GIB,
                        "system_available_gib": mem["MemAvailable"] / GIB,
                        "system_swap_used_mib": (mem["SwapTotal"] - mem["SwapFree"]) / 1024 ** 2,
                        "swap_in_pages_total": swap["pswpin"], "swap_out_pages_total": swap["pswpout"],
                        "temperature_c": integer_file("/sys/class/thermal/thermal_zone0/temp") / 1000,
                        "benchmark_threads": sum(item["threads"] for item in tree.values()),
                    }
                    frequencies = []
                    for core in range(CORES):
                        value = integer_file(f"/sys/devices/system/cpu/cpu{core}/cpufreq/scaling_cur_freq")
                        row[f"cpu{core}_frequency_ghz"] = value / 1e6 if value is not None else None
                        if value is not None:
                            frequencies.append(value / 1e6)
                    row["mean_cpu_frequency_ghz"] = statistics.mean(frequencies) if frequencies else None
                    for name, counters in current_cpu.items():
                        utilization = None
                        iowait = None
                        if previous_cpu and name in previous_cpu:
                            old = previous_cpu[name]
                            elapsed_ticks = counters[0] - old[0]
                            if elapsed_ticks > 0:
                                utilization = 100 * (elapsed_ticks - (counters[1] - old[1]) - (counters[2] - old[2])) / elapsed_ticks
                                iowait = 100 * (counters[2] - old[2]) / elapsed_ticks
                        row[f"{name}_busy_pct"] = utilization
                        if name == "cpu":
                            row["system_iowait_pct"] = iowait
                    model_cpu = None
                    if previous_time is not None:
                        ticks = 0
                        for pid, item in tree.items():
                            old = previous_tree.get(pid)
                            previous_ticks = old["ticks"] if old and old["start_ticks"] == item["start_ticks"] else 0
                            ticks += max(0, item["ticks"] - previous_ticks)
                        model_cpu = 100 * ticks / TICKS_PER_SECOND / (now - previous_time) / CORES
                    row["benchmark_cpu_pct_all_cores"] = model_cpu
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    self.rows.append(row)
                    previous_cpu, previous_tree, previous_time = current_cpu, tree, now
                    deadline += self.interval
                    self.stop_event.wait(max(0, deadline - time.monotonic()))
        except Exception as error:
            self.error = repr(error)


def native_metrics(text):
    patterns = {
        "prefill_tokens_per_s": r"Prefill speed:\s*([\d.]+)",
        "decode_tokens_per_s": r"Decode speed:\s*([\d.]+)",
        "init_seconds": r"Init time:\s*([\d.]+)",
        "ttft_seconds": r"Time to first token:\s*([\d.]+)",
    }
    return {key: float(match.group(1)) if (match := re.search(pattern, text)) else None
            for key, pattern in patterns.items()}
