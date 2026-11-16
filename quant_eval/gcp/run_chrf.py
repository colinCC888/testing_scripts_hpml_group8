#!/usr/bin/env python3
"""One-file chrF++ sweep for the Gemma 4 E2B quantized variants (vast.ai / any Linux box / Insomnia).

Does everything in one command:
  1. prepares the data exactly like sweep/prepare_datasets.py (same rows, same ids)
       IWSLT2017 test zh->en (first --limit-iwslt)  and  WMT24++ en->zh_CN (all 960 by default)
  2. downloads the official Google model and our variants from Hugging Face
  3. picks the backend: GPU (LiteRT-LM via Vulkan) if it works, else CPU, per model
  4. translates with the team's prompt (sweep/evaluate_translations.make_prompt), greedy, thinking off
  5. scores chrF++ (char_order=6, word_order=2, beta=2) and writes chrf_summary.csv with the delta
     vs the official model and a paired-bootstrap p-value

Resumable: every sentence is appended to OUT/<model>/<dataset>.jsonl; re-run the same command
after a crash or a lost instance and it continues where it stopped.

Also records, per sentence: latency, LiteRT-LM TTFT, prefill/decode tokens and tokens/s, output
tokens, truncation, and GPU energy (NVML). Per model: engine load time, peak VRAM, GPU util/power/temp,
process RAM and CPU. -> chrf_summary.csv (accuracy) + perf_summary.csv (speed/energy/memory on THIS
machine; not Pi numbers). Optional W&B logging with --wandb.

Quick start (Ubuntu with an NVIDIA GPU): see README.md next to this file.
    pip install litert-lm-api sacrebleu huggingface_hub pyarrow nvidia-ml-py psutil wandb
    python run_chrf.py --check   # is the GPU usable? (Vulkan) -- 1 minute
    python run_chrf.py           # full sweep -> chrf_out/chrf_summary.csv

Useful flags:
    --float                 also score the unquantized FP32 export
    --models g_mixed48 wo_w4   only these variants (the official model is always included)
    --backend cpu|gpu|auto  default auto (GPU, falling back to CPU)
    --gpu-activation float32   GPU math closest to the Pi's CPU (default: LiteRT-LM's choice)
    --calibrate             time 10 sentences per dataset, print the ETA, GPU-vs-CPU agreement, exit
    --summarize-only        rebuild the summaries from what is already on disk
    --wandb                 log to W&B (hpml-group-8 / gemma4-e2b-quantization, group gpu-chrf-sweep)
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

VARIANTS_REPO = "supmine/gemma4-e2b-quant-variants"
OFFICIAL_REPO, OFFICIAL_FILE = "litert-community/gemma-4-E2B-it-litert-lm", "gemma-4-E2B-it.litertlm"
DEFAULT_VARIANTS = ["g_mixed48", "dyn_w8", "wo_w4", "g_mixed48_b32", "g_mixed48_hr",
                    "dyn_w4_all", "wo_fp16", "dyn_w2_b32"]
DATASETS = ("iwslt2017", "wmt24pp")
BASELINE = "official"


# ----------------------------------------------------------------------------------------------
# Team code, copied verbatim from sweep/evaluate_translations.py and sweep/prepare_datasets.py
# so the numbers are comparable with the Pi runs. Do not change.
# ----------------------------------------------------------------------------------------------
def make_prompt(pair):
    src = 'Chinese' if pair['direction'] == 'zh-en' else 'English'
    dst = 'English' if pair['direction'] == 'zh-en' else 'Simplified Chinese'
    return (f'Translate the following {src} text into {dst}. '
            'Output only the translation, without explanation or quotation marks.\n\n'
            f'Text:\n{pair["source"]}')


def chrf_score(predictions, references):
    from sacrebleu.metrics import CHRF
    return CHRF(char_order=6, word_order=2, beta=2).corpus_score(predictions, [references]).score


def load_pairs(filename, limit=0):
    with Path(filename).open(encoding='utf-8') as f:
        pairs = [json.loads(line) for line in f if line.strip()]
    if limit > 0:
        pairs = pairs[:limit]
    if not pairs:
        raise ValueError(f'No examples in {filename}')
    return pairs


def _write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def _hash_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def prepare_data(output, split='test'):
    """Same output as sweep/prepare_datasets.py (IWSLT read from the refs/convert/parquet branch)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    api, output = HfApi(), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'datasets': {}}

    repo, rev = 'IWSLT/iwslt2017', 'refs/convert/parquet'
    cands = [f for f in api.list_repo_files(repo, repo_type='dataset', revision=rev)
             if f.startswith('iwslt2017-zh-en/') and f.endswith('.parquet')]
    files = sorted([f for f in cands if f'/{split}/' in f] or
                   [f for f in cands if f.endswith(f'/iwslt2017-{split}.parquet')])
    if not files:
        raise RuntimeError(f'No IWSLT {split} parquet files; seen: {cands[:12]}')
    rows = []
    for fn in files:
        local = hf_hub_download(repo_id=repo, repo_type='dataset', filename=fn, revision=rev)
        for rec in pq.read_table(local, columns=['translation']).to_pylist():
            t = rec.get('translation', rec)
            p = {'id': f'iwslt2017-{split}-{len(rows):06d}', 'dataset': 'iwslt2017', 'split': split,
                 'direction': 'zh-en', 'source': t['zh'], 'reference': t['en'], 'domain': 'ted'}
            if p['source'].strip() and p['reference'].strip():
                rows.append(p)
    ipath = output / f'iwslt2017_zh_en_{split}.jsonl'
    _write_jsonl(ipath, rows)
    manifest['datasets']['iwslt2017'] = {'repository': repo, 'revision': rev, 'files': files,
                                         'saved_rows': len(rows), 'path': ipath.name, 'sha256': _hash_file(ipath)}

    repo = 'google/wmt24pp'
    rev = api.dataset_info(repo).sha
    local = hf_hub_download(repo_id=repo, repo_type='dataset', filename='en-zh_CN.jsonl', revision=rev)
    rows, bad = [], 0
    for line in open(local, encoding='utf-8'):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get('is_bad_source', False):
            bad += 1
            continue
        p = {'id': str(r['segment_id']), 'dataset': 'wmt24pp', 'split': 'official', 'direction': 'en-zh',
             'source': r['source'], 'reference': r['target'], 'domain': r.get('domain', 'unknown'),
             'document_id': r.get('document_id'), 'is_bad_source': False}
        if p['source'].strip() and p['reference'].strip():
            rows.append(p)
    wpath = output / 'wmt24pp_en_zh_CN.jsonl'
    _write_jsonl(wpath, rows)
    manifest['datasets']['wmt24pp'] = {'repository': repo, 'revision': rev, 'filtered_bad_source': bad,
                                       'saved_rows': len(rows), 'path': wpath.name, 'sha256': _hash_file(wpath)}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest


# ----------------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------------
def download_models(variants, include_float, models_dir, include_official=True):
    from huggingface_hub import hf_hub_download, list_repo_files
    models = ([(BASELINE, hf_hub_download(OFFICIAL_REPO, OFFICIAL_FILE, local_dir=f"{models_dir}/official"))]
              if include_official else [])
    for v in variants:
        try:
            models.append((v, hf_hub_download(VARIANTS_REPO, f"variants/gemma4_e2b_{v}.litertlm",
                                              local_dir=models_dir)))
        except Exception as e:
            print(f"[skip] {v}: not downloadable ({type(e).__name__}: {e})")
    if include_float:
        fl = [f for f in list_repo_files(VARIANTS_REPO) if f.startswith("float/") and f.endswith(".litertlm")]
        if fl:
            models.append(("float_fp32", hf_hub_download(VARIANTS_REPO, fl[0], local_dir=models_dir)))
        else:
            print("[skip] float: no float/*.litertlm in the repo")
    for n, p in models:
        print(f"  {n:14s} {os.path.getsize(p) / 1e9:5.2f} GB  {p}")
    return models


class Translator:
    """One LiteRT-LM engine; a fresh conversation per sentence (no history carried over).

    The engine runs with enable_benchmark=True so every sentence also reports LiteRT-LM's own
    TTFT, prefill/decode token counts and tokens/s (does not change the generated text).
    """

    def __init__(self, model_path, backend, max_tokens, threads, activation=None):
        import litert_lm
        self.lm, self.max_tokens, self.engine, self.backend_name = litert_lm, max_tokens, None, None
        self.last_bench = {}
        errors = []
        for b in (["gpu", "cpu"] if backend == "auto" else [backend]):
            try:
                be = litert_lm.Backend.GPU() if b == "gpu" else litert_lm.Backend.CPU(thread_count=threads)
                kw = {"enable_benchmark": True}
                if b == "gpu" and activation:
                    kw["activation_data_type"] = getattr(litert_lm.ActivationDataType, activation.upper())
                try:
                    self.engine = litert_lm.Engine(model_path, backend=be, **kw)
                except TypeError:  # older litert-lm-api without these keywords
                    self.engine = litert_lm.Engine(model_path, backend=be)
                self.backend_name = b
                if not self.translate("Translate into English. Output only the translation.\n\nText:\n你好。"):
                    raise RuntimeError("empty output in smoke test")
                break
            except Exception as e:
                errors.append(f"{b}: {e!r}")
                print(f"  [backend] {b} not usable: {e!r}")
                self.close()
                self.engine = None
        if self.engine is None:
            raise RuntimeError("No usable backend: " + "; ".join(errors))
        print(f"  [backend] using {self.backend_name}")

    @staticmethod
    def _text(resp):
        contents = getattr(resp, "contents", None)          # litert-lm-api >= 0.19: Message object
        if contents is not None:
            return "".join(getattr(c, "text", "") for c in contents).strip()
        if isinstance(resp, dict):                          # older versions: plain dict
            c = resp.get("content", "")
            if isinstance(c, str):
                return c.strip()
            return "".join(p.get("text", "") for p in c if isinstance(p, dict)).strip()
        return str(resp or "").strip()

    def translate(self, prompt):
        lm = self.lm
        conv = self.engine.create_conversation(
            sampler_config=lm.SamplerConfig(top_k=1, top_p=1.0, temperature=1.0, seed=0),  # greedy
            thinking_config=lm.ThinkingConfig(enable_thinking=False),
            max_output_tokens=self.max_tokens)
        try:
            resp = conv.send_message(prompt)
            self.last_bench = {}
            try:
                b = conv.get_benchmark_info()
                self.last_bench = {"ttft_s": round(b.time_to_first_token_in_second, 4),
                                   "prefill_tokens": b.last_prefill_token_count,
                                   "prefill_tok_s": round(b.last_prefill_tokens_per_second, 2),
                                   "decode_tokens": b.last_decode_token_count,
                                   "decode_tok_s": round(b.last_decode_tokens_per_second, 2)}
            except Exception:
                pass
        finally:
            if hasattr(conv, "close"):
                conv.close()
        return self._text(resp)

    def n_tokens(self, text):
        if self.last_bench.get("decode_tokens") is not None:
            return self.last_bench["decode_tokens"]
        try:
            return len(self.engine.tokenize(text))
        except Exception:
            return None

    def close(self):
        try:
            if self.engine is not None:
                self.engine.close()
        except Exception:
            pass


class Monitor:
    """Background sampler: GPU (NVML) + this process (psutil). Works without either library."""

    def __init__(self, interval=1.0):
        import threading
        self.interval, self.samples, self.stop_ev = interval, [], threading.Event()
        self.nvml = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nvml, self.h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            pass
        try:
            import psutil
            self.proc = psutil.Process()
            self.proc.cpu_percent(None)
        except Exception:
            self.proc = None
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def gpu_info(self):
        if not self.nvml:
            return {}
        n = self.nvml
        name = n.nvmlDeviceGetName(self.h)
        return {"gpu_name": name.decode() if isinstance(name, bytes) else name,
                "gpu_driver": (lambda d: d.decode() if isinstance(d, bytes) else d)(n.nvmlSystemGetDriverVersion()),
                "gpu_mem_total_gb": round(n.nvmlDeviceGetMemoryInfo(self.h).total / 1e9, 1)}

    def energy_j(self):
        """Cumulative GPU energy in joules (Volta+), or None."""
        try:
            return self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.h) / 1000.0
        except Exception:
            return None

    def sample(self):
        s = {"t": time.time()}
        if self.nvml:
            n = self.nvml
            for key, fn in (("gpu_util_pct", lambda: n.nvmlDeviceGetUtilizationRates(self.h).gpu),
                            ("gpu_mem_used_gb", lambda: round(n.nvmlDeviceGetMemoryInfo(self.h).used / 1e9, 3)),
                            ("gpu_power_w", lambda: round(n.nvmlDeviceGetPowerUsage(self.h) / 1000, 1)),
                            ("gpu_temp_c", lambda: n.nvmlDeviceGetTemperature(self.h, 0)),
                            ("gpu_sm_clock_mhz", lambda: n.nvmlDeviceGetClockInfo(self.h, 1))):
                try:
                    s[key] = fn()
                except Exception:
                    pass
        if self.proc:
            try:
                s["proc_rss_gb"] = round(self.proc.memory_info().rss / 1e9, 3)
                s["proc_cpu_cores"] = round(self.proc.cpu_percent(None) / 100, 2)
            except Exception:
                pass
        return s

    def _loop(self):
        while not self.stop_ev.wait(self.interval):
            self.samples.append(self.sample())

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.stop_ev.set()
        self.thread.join(timeout=self.interval + 2)

    def window(self, t0, t1=None):
        return [s for s in self.samples if s["t"] >= t0 and (t1 is None or s["t"] <= t1)]


def read_jsonl(path):
    if not Path(path).exists():
        return []
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def _pct(vals, q):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    return round(vals[min(len(vals) - 1, int(round(q * (len(vals) - 1))))], 4)


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def _wandb(args):
    if not args.wandb:
        return None
    try:
        import wandb
        return wandb
    except ImportError:
        print("[wandb] not installed (pip install wandb); continuing without it")
        return None


# ----------------------------------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------------------------------
def check_gpu():
    print("== nvidia-smi")
    subprocess.run("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv", shell=True)
    print("== NVIDIA_DRIVER_CAPABILITIES =", os.environ.get("NVIDIA_DRIVER_CAPABILITIES"),
          "(must include 'graphics' or be 'all' for Vulkan inside a container)")
    try:
        import pynvml  # noqa: F401
        print("== pynvml: OK (GPU util/power/VRAM/energy will be recorded)")
    except ImportError:
        print("== pynvml missing: pip install nvidia-ml-py  (otherwise no GPU monitoring)")
    if not shutil.which("vulkaninfo"):
        print("vulkaninfo missing: apt-get install -y vulkan-tools libvulkan1")
        return
    r = subprocess.run("vulkaninfo --summary", shell=True, capture_output=True, text=True)
    out = r.stdout + r.stderr
    print("\n".join(l for l in out.splitlines() if any(k in l for k in ("deviceName", "deviceType", "ERROR"))))
    print("\nGPU via Vulkan:", "OK" if "DISCRETE_GPU" in out else
          "NOT available -> the sweep will use the CPU (still works, slower)")


def calibrate(models, data, args):
    path = models[0][1]
    sample = {ds: data[ds][:10] for ds in DATASETS}

    def timed(backend):
        t = Translator(path, backend, args.max_tokens, args.threads, args.gpu_activation)
        outs, secs = {}, {}
        for ds, pairs in sample.items():
            t.translate(make_prompt(pairs[0]))  # warm-up
            s = time.time()
            outs[ds] = [t.translate(make_prompt(p)) for p in pairs]
            secs[ds] = (time.time() - s) / len(pairs)
        name = t.backend_name
        t.close()
        return name, secs, outs

    used, secs, outs = timed(args.backend)
    per_model_h = sum(len(data[ds]) * secs[ds] for ds in DATASETS) / 3600
    total_h = per_model_h * len(models) * 1.15  # loading + bigger models are slower
    print(f"\nbackend {used}: s/sentence", {k: round(v, 2) for k, v in secs.items()})
    print(f"≈ {per_model_h:.2f} h per model × {len(models)} models ≈ {total_h:.1f} h "
          f"-> finishes ≈ {datetime.now() + timedelta(hours=total_h):%a %d %b %H:%M} (this machine's clock)")
    if used == "gpu":
        _, cs, co = timed("cpu")
        same = sum(a == b for ds in outs for a, b in zip(outs[ds], co[ds]))
        print(f"GPU vs CPU identical translations: {same}/20  (CPU s/sentence {({k: round(v, 2) for k, v in cs.items()})})")
        print("Many differences -> GPU numerics differ from the Pi's CPU; try --gpu-activation float32, "
              "mention it in the report, or use --backend cpu.")


def sweep(models, data, args, out):
    wandb = _wandb(args)
    mon = Monitor(args.monitor_interval).start()
    (out / "machine.json").write_text(json.dumps({**machine_info(), **mon.gpu_info()}, indent=1) + "\n")
    recent = {ds: [] for ds in DATASETS}
    try:
        for name, path in models:
            todo = {}
            for ds in DATASETS:
                done_ids = {r["id"] for r in read_jsonl(out / name / f"{ds}.jsonl")}
                todo[ds] = [p for p in data[ds] if p["id"] not in done_ids]
            if not any(todo.values()):
                print(f"[done already] {name}")
                continue
            print(f"\n=== {name}  ({os.path.getsize(path) / 1e9:.2f} GB)")
            base = mon.sample()
            t_load = time.time()
            try:
                tr = Translator(path, args.backend, args.max_tokens, args.threads, args.gpu_activation)
            except Exception as e:
                print(f"[FAILED to load] {name}: {e}")
                continue
            load_s = time.time() - t_load
            (out / name).mkdir(parents=True, exist_ok=True)
            run = None
            if wandb:
                run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, group=args.wandb_group,
                                 job_type="chrf", name=f"chrf_{name}", reinit=True,
                                 config={"model": name, "model_gb": os.path.getsize(path) / 1e9,
                                         "backend": tr.backend_name, "gpu_activation": args.gpu_activation,
                                         "limit_iwslt": args.limit_iwslt, "limit_wmt": args.limit_wmt,
                                         "max_tokens": args.max_tokens, **mon.gpu_info()})
            t_model = time.time()
            step = 0
            for ds in DATASETS:
                pp = out / name / f"{ds}.jsonl"
                with open(pp, "a", encoding="utf-8") as f:
                    for i, pair in enumerate(todo[ds], 1):
                        e0, t0 = mon.energy_j(), time.time()
                        try:
                            hyp, status = tr.translate(make_prompt(pair)), "ok"
                        except Exception as e:
                            hyp, status = "", f"error: {e!r}"
                        lat, e1 = time.time() - t0, mon.energy_j()
                        ntok = tr.n_tokens(hyp) if hyp else 0
                        rec = {"id": pair["id"], "dataset": ds, "domain": pair.get("domain"),
                               "source": pair["source"], "reference": pair["reference"],
                               "prediction": hyp, "status": status, "latency_s": round(lat, 3),
                               "output_tokens": ntok, "backend": tr.backend_name,
                               "truncated": bool(ntok and ntok >= args.max_tokens - 1),
                               "gpu_energy_j": round(e1 - e0, 2) if e0 is not None and e1 is not None else None,
                               **tr.last_bench}
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f.flush()
                        recent[ds].append(lat)
                        step += 1
                        if run:
                            run.log({f"{ds}/latency_s": lat, f"{ds}/decode_tok_s": rec.get("decode_tok_s"),
                                     f"{ds}/ttft_s": rec.get("ttft_s"), f"{ds}/gpu_energy_j": rec["gpu_energy_j"],
                                     **{f"sys/{k}": v for k, v in mon.sample().items() if k != "t"}}, step=step)
                        if i % args.log_every == 0 or i == len(todo[ds]):
                            rows = read_jsonl(pp)
                            sc = chrf_score([r["prediction"] for r in rows], [r["reference"] for r in rows])
                            avg = sum(recent[ds][-50:]) / len(recent[ds][-50:])
                            left = sum(len(todo[d]) for d in DATASETS) - step
                            print(f"  {name} {ds}: {len(rows)}/{len(data[ds])}  chrF++ {sc:.2f}  {avg:.2f} s/sent"
                                  f"  ({left} left for this model)", flush=True)
                            if run:
                                run.log({f"{ds}/chrfpp_running": sc, f"{ds}/done": len(rows)}, step=step)
            tr.close()
            win = mon.window(t_model)
            stats = {"model": name, "backend": tr.backend_name, "model_gb": round(os.path.getsize(path) / 1e9, 3),
                     "engine_load_s": round(load_s, 1), "session_wall_s": round(time.time() - t_model, 1),
                     "peak_gpu_mem_gb": max((s.get("gpu_mem_used_gb", 0) for s in win), default=None),
                     "gpu_mem_baseline_gb": base.get("gpu_mem_used_gb"),
                     "mean_gpu_util_pct": _mean([s.get("gpu_util_pct") for s in win]),
                     "mean_gpu_power_w": _mean([s.get("gpu_power_w") for s in win]),
                     "max_gpu_temp_c": max((s.get("gpu_temp_c", 0) for s in win), default=None),
                     "peak_proc_rss_gb": max((s.get("proc_rss_gb", 0) for s in win), default=None),
                     "mean_proc_cpu_cores": _mean([s.get("proc_cpu_cores") for s in win])}
            sp = out / name / "session_stats.jsonl"     # one line per session (resumes add lines)
            with open(sp, "a") as f:
                f.write(json.dumps(stats) + "\n")
            if run:
                run.summary.update(stats)
                run.finish()
    finally:
        mon.stop()


def machine_info():
    info = {"hostname": os.uname().nodename, "cpu_cores": os.cpu_count(), "python": sys.version.split()[0]}
    try:
        info["cpu_model"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    try:
        from importlib import metadata
        info["litert_lm_api"] = metadata.version("litert-lm-api")
    except Exception:
        pass
    return info


def perf_summary(models, data, out):
    """Per model x dataset: speed, energy and memory. GPU speed is NOT Pi speed; report as secondary."""
    rows = []
    for name, _ in models:
        sess = read_jsonl(out / name / "session_stats.jsonl")
        peak = lambda k: max((s[k] for s in sess if s.get(k) is not None), default=None)
        for ds in DATASETS:
            recs = [r for r in read_jsonl(out / name / f"{ds}.jsonl") if r.get("status") == "ok"]
            if not recs:
                continue
            energy = [r.get("gpu_energy_j") for r in recs]
            rows.append({
                "model": name, "dataset": ds, "n": len(recs), "backend": recs[-1].get("backend"),
                "latency_p50_s": _pct([r["latency_s"] for r in recs], .5),
                "latency_p95_s": _pct([r["latency_s"] for r in recs], .95),
                "ttft_p50_s": _pct([r.get("ttft_s") for r in recs], .5),
                "prefill_tok_s_p50": _pct([r.get("prefill_tok_s") for r in recs], .5),
                "decode_tok_s_p50": _pct([r.get("decode_tok_s") for r in recs], .5),
                "output_tokens_mean": _mean([r.get("output_tokens") for r in recs]),
                "truncated": sum(bool(r.get("truncated")) for r in recs),
                "gpu_energy_j_per_sentence": _mean(energy),
                "gpu_energy_j_per_token": (round(sum(e for e in energy if e) /
                                                 max(1, sum(r.get("output_tokens") or 0 for r in recs)), 4)
                                           if any(energy) else None),
                "engine_load_s": sess[0]["engine_load_s"] if sess else None,
                "peak_gpu_mem_gb": peak("peak_gpu_mem_gb"), "gpu_mem_baseline_gb": peak("gpu_mem_baseline_gb"),
                "mean_gpu_util_pct": _mean([s.get("mean_gpu_util_pct") for s in sess]),
                "mean_gpu_power_w": _mean([s.get("mean_gpu_power_w") for s in sess]),
                "peak_proc_rss_gb": peak("peak_proc_rss_gb"),
            })
    if not rows:
        return
    path = out / "perf_summary.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path, "(speed/energy/memory on this machine — not Pi numbers)")


def summarize(models, data, args, out):
    from sacrebleu.metrics import CHRF
    from sacrebleu.significance import PairedTest
    rows = []
    for ds in DATASETS:
        ids, refs = [p["id"] for p in data[ds]], [p["reference"] for p in data[ds]]
        preds = {}
        for name, _ in models:
            by_id = {r["id"]: r["prediction"] for r in read_jsonl(out / name / f"{ds}.jsonl")}
            if all(i in by_id for i in ids):
                preds[name] = [by_id[i] for i in ids]
        base = chrf_score(preds[BASELINE], refs) if BASELINE in preds else None
        sig = {}
        if base is not None and len(preds) > 1:
            systems = [(BASELINE, preds[BASELINE])] + [(n, h) for n, h in preds.items() if n != BASELINE]
            _, res = PairedTest(systems, {"chrF": CHRF(char_order=6, word_order=2, beta=2)}, [refs],
                                test_type="bs", n_samples=args.bootstrap)()
            key = [k for k in res if k != "System"][0]
            sig = dict(zip(res["System"], res[key]))
        for name, _ in models:
            recs = read_jsonl(out / name / f"{ds}.jsonl")
            backend = "+".join(sorted({r.get("backend") for r in recs if r.get("backend")})) or None
            if name not in preds:
                n_done = len(read_jsonl(out / name / f"{ds}.jsonl"))
                rows.append({"model": name, "dataset": ds, "n": n_done, "status": f"incomplete {n_done}/{len(ids)}",
                             "backend": backend})
                continue
            s, r = chrf_score(preds[name], refs), sig.get(name)
            rows.append({"model": name, "dataset": ds, "n": len(ids), "chrfpp": round(s, 2),
                         "delta_vs_official": round(s - base, 2) if base is not None else None,
                         "ci95": round(r.ci, 2) if r is not None and getattr(r, "ci", None) is not None else None,
                         "p_value": round(r.p_value, 4) if r is not None and r.p_value is not None else None,
                         "empty": sum(not h for h in preds[name]), "backend": backend, "status": "complete"})
    cols = ["model", "dataset", "n", "chrfpp", "delta_vs_official", "ci95", "p_value", "empty", "backend", "status"]
    path = out / "chrf_summary.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"\n{'model':14s} {'dataset':10s} {'chrF++':>7s} {'Δ':>6s} {'p':>7s}  backend")
    for r in rows:
        print(f"{r['model']:14s} {r['dataset']:10s} {str(r.get('chrfpp', '-')):>7s} "
              f"{str(r.get('delta_vs_official', '-')):>6s} {str(r.get('p_value', '-')):>7s}  "
              f"{r.get('backend')}  {'' if r['status'] == 'complete' else r['status']}")
    print("p < 0.05: difference vs the official model is unlikely to be noise (paired bootstrap).")
    print("wrote", path)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=DEFAULT_VARIANTS, help="variant names (official always added)")
    ap.add_argument("--float", action="store_true", help="also score the FP32 export")
    ap.add_argument("--skip-official", action="store_true",
                    help="do not run the official model here (another process runs it); for parallel CPU runs")
    ap.add_argument("--limit-iwslt", type=int, default=1000, help="first N IWSLT sentences (0 = all 8,549)")
    ap.add_argument("--limit-wmt", type=int, default=0, help="first N WMT24++ sentences (0 = all 960)")
    ap.add_argument("--backend", choices=["auto", "gpu", "cpu"], default="auto")
    ap.add_argument("--gpu-activation", choices=["float32", "float16"], default=None,
                    help="GPU activation precision (default: LiteRT-LM's choice). float32 is closest to the Pi's CPU")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--max-tokens", type=int, default=256,
                    help="output limit, same as the Pi/Colab runs; longest WMT zh reference is 234 Gemma tokens")
    ap.add_argument("--out", default="chrf_out")
    ap.add_argument("--work", default="chrf_work", help="data + downloaded models")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--monitor-interval", type=float, default=1.0, help="seconds between GPU/RAM samples")
    ap.add_argument("--wandb", action="store_true", help="log to W&B (needs WANDB_API_KEY or `wandb login`)")
    ap.add_argument("--wandb-entity", default="hpml-group-8")
    ap.add_argument("--wandb-project", default="gemma4-e2b-quantization")
    ap.add_argument("--wandb-group", default="gpu-chrf-sweep")
    ap.add_argument("--check", action="store_true", help="only check whether the GPU is usable")
    ap.add_argument("--calibrate", action="store_true", help="time 10 sentences, print the ETA, exit")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if args.check:
        check_gpu()
        return
    work, out = Path(args.work), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data_dir = work / "data"
    if not (data_dir / "manifest.json").exists():
        print("Preparing datasets ...")
        prepare_data(data_dir)
    manifest = json.load(open(data_dir / "manifest.json"))
    limits = {"iwslt2017": args.limit_iwslt, "wmt24pp": args.limit_wmt}
    data = {ds: load_pairs(data_dir / manifest["datasets"][ds]["path"], limits[ds]) for ds in DATASETS}
    print("Sentences per model:", {ds: f"{len(v)} of {manifest['datasets'][ds].get('saved_rows', '?')}" for ds, v in data.items()})

    if args.summarize_only:
        # No downloads: score every result folder already in OUT (official first), including models
        # evaluated elsewhere with the same format, e.g. hf_bf16/ from colab_hf_bf16_baseline.ipynb.
        found = {d.name for d in out.iterdir() if d.is_dir() and any((d / f"{ds}.jsonl").exists() for ds in DATASETS)}
        order = [BASELINE] + DEFAULT_VARIANTS + ["float_fp32"]
        models = [(n, None) for n in order if n in found] + [(n, None) for n in sorted(found - set(order))]
        print("Result folders:", [n for n, _ in models])
        summarize(models, data, args, out)
        perf_summary(models, data, out)
        return
    print("Models:")
    models = download_models(args.models, args.float, str(work / "models"), not args.skip_official)
    print(f"Total translations: {sum(len(v) for v in data.values())} × {len(models)} models = "
          f"{sum(len(v) for v in data.values()) * len(models)}")
    (out / "run_config.json").write_text(json.dumps({**vars(args), "models": [n for n, _ in models],
                                                    "data_manifest": manifest}, indent=1, default=str) + "\n")
    if args.calibrate:
        calibrate(models, data, args)
        return
    sweep(models, data, args, out)
    rows = summarize(models, data, args, out)
    perf_summary(models, data, out)
    wandb = _wandb(args)
    if wandb and rows:
        run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, group=args.wandb_group,
                         job_type="summary", name="chrf_summary", reinit=True)
        cols = sorted({k for r in rows for k in r})
        run.log({"chrf_summary": wandb.Table(columns=cols, data=[[r.get(c) for c in cols] for r in rows])})
        for fn in ("chrf_summary.csv", "perf_summary.csv", "machine.json"):
            if (out / fn).exists():
                run.save(str(out / fn), base_path=str(out))
        run.finish()


if __name__ == "__main__":
    main()
