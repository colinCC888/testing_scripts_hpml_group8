"""chrF++ sweep over quantized Gemma 4 E2B .litertlm files (Colab or any Linux box).

Accuracy only (no speed claims: Colab is not the Pi). For every model and both datasets it
translates the SAME sentences with the SAME prompt and chrF++ settings as the team's Pi pipeline
(imports load_pairs / make_prompt / chrf_score from sweep/evaluate_translations.py), using the
LiteRT-LM Python API with greedy decoding and thinking off.

  IWSLT2017 test  zh -> en   (sweep/data/prepared/iwslt2017_zh_en_test.jsonl)
  WMT24++         en -> zh   (sweep/data/prepared/wmt24pp_en_zh_CN.jsonl)

Resumable: predictions are appended per sentence; re-running skips finished ids.
Prints and logs to W&B a running chrF++, seconds/sentence, and an ETA with the finish clock time.
At the end: chrF++ per model/dataset, delta vs the baseline model, and a paired bootstrap
p-value (sacrebleu, 1000 samples) for each model vs the baseline.

    python chrf_sweep.py --sweep-dir sweep --models official=/content/m/official.litertlm \\
        g_mixed48=/content/m/gemma4_e2b_g_mixed48.litertlm --limit-iwslt 500 --limit-wmt 500
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

DATASETS = ("iwslt2017", "wmt24pp")


def now_local(tz):
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo(tz))
    except Exception:
        return datetime.now()


def read_jsonl(path):
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class Translator:
    """One LiteRT-LM engine; a fresh conversation per sentence (no history carried over)."""

    def __init__(self, model_path, backend, max_tokens, threads):
        import litert_lm
        self.lm = litert_lm
        self.max_tokens = max_tokens
        self.backend_name = None
        self.engine = None
        order = ["gpu", "cpu"] if backend == "auto" else [backend]
        last_err = None
        for b in order:
            try:
                be = litert_lm.Backend.GPU() if b == "gpu" else litert_lm.Backend.CPU(thread_count=threads)
                self.engine = litert_lm.Engine(model_path, backend=be)
                self.backend_name = b
                self.translate("你好。")          # smoke test: fails here if the backend is unusable
                break
            except Exception as e:
                last_err = e
                print(f"[backend] {b} not usable: {e!r}")
                if self.engine is not None:
                    try:
                        self.engine.close()
                    except Exception:
                        pass
                self.engine = None
        if self.engine is None:
            raise RuntimeError(f"No usable backend: {last_err!r}")
        print(f"[backend] using {self.backend_name}")

    def translate(self, prompt):
        lm = self.lm
        conv = self.engine.create_conversation(
            sampler_config=lm.SamplerConfig(top_k=1, top_p=1.0, temperature=1.0, seed=0),  # greedy
            thinking_config=lm.ThinkingConfig(enable_thinking=False),
            max_output_tokens=self.max_tokens)
        try:
            resp = conv.send_message(prompt)
        finally:
            close = getattr(conv, "close", None)
            if close:
                close()
        parts = resp.get("content", []) if isinstance(resp, dict) else []
        return "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()

    def n_tokens(self, text):
        try:
            return len(self.engine.tokenize(text))
        except Exception:
            return None

    def close(self):
        try:
            self.engine.close()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep-dir", required=True, help="folder with the team's evaluate_translations.py and data/prepared")
    ap.add_argument("--models", nargs="+", required=True, help="name=path.litertlm; the first is the baseline")
    ap.add_argument("--limit-iwslt", type=int, default=1000, help="first N IWSLT sentences (0 = all 8,549)")
    ap.add_argument("--limit-wmt", type=int, default=0, help="first N WMT24++ sentences (0 = all 960)")
    ap.add_argument("--backend", choices=["auto", "gpu", "cpu"], default="auto")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", default="chrf_results")
    ap.add_argument("--tz", default="America/New_York", help="time zone for the finish-time estimate")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--wandb-project", default="gemma4-e2b-quantization")
    ap.add_argument("--wandb-entity", default="hpml-group-8")
    ap.add_argument("--wandb-group", default="colab-chrf-sweep")
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.sweep_dir).resolve()))
    from evaluate_translations import chrf_score, load_pairs, make_prompt  # the team's exact code

    manifest = json.load(open(Path(args.sweep_dir) / "data/prepared/manifest.json"))
    limits = {"iwslt2017": args.limit_iwslt, "wmt24pp": args.limit_wmt}
    data = {ds: load_pairs(Path(args.sweep_dir) / "data/prepared" / manifest["datasets"][ds]["path"], limits[ds])
            for ds in DATASETS}
    models = [m.split("=", 1) for m in args.models]
    base_name = models[0][0]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print("Sentences per model:", {ds: len(p) for ds, p in data.items()}, "| models:", [n for n, _ in models])

    def pred_path(name, ds):
        return out / name / f"{ds}.jsonl"

    def remaining_work():
        return {(n, ds): len(data[ds]) - len({r["id"] for r in read_jsonl(pred_path(n, ds))})
                for n, _ in models for ds in DATASETS}

    sec_per = {ds: [] for ds in DATASETS}            # observed seconds/sentence (all models)
    for n, _ in models:                              # include earlier sessions
        for ds in DATASETS:
            sec_per[ds] += [r["latency_s"] for r in read_jsonl(pred_path(n, ds)) if "latency_s" in r]

    def eta():
        rem = remaining_work()
        if not all(sec_per[ds] for ds in DATASETS):
            return None, None
        s = sum(rem[k] * (sum(sec_per[k[1]][-200:]) / len(sec_per[k[1]][-200:])) for k in rem)
        return s, now_local(args.tz) + timedelta(seconds=s)

    wandb = None
    if not args.no_wandb:
        try:
            import wandb as _w
            wandb = _w
        except ImportError:
            print("wandb not installed; continuing without it")

    for name, path in models:
        todo = {ds: [p for p in data[ds] if p["id"] not in {r["id"] for r in read_jsonl(pred_path(name, ds))}]
                for ds in DATASETS}
        if not any(todo.values()):
            print(f"[skip] {name}: all sentences done")
            continue
        print(f"\n=== {name}  ({path}, {os.path.getsize(path) / 1e9:.2f} GB)")
        t_load = time.time()
        tr = Translator(path, args.backend, args.max_tokens, args.threads)
        load_s = time.time() - t_load
        run = None
        if wandb:
            run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, group=args.wandb_group,
                             job_type="chrf", name=f"chrf_{name}",
                             config={"model": name, "model_path": path, "model_gb": os.path.getsize(path) / 1e9,
                                     "backend": tr.backend_name, "limits": limits, "max_tokens": args.max_tokens,
                                     "decoding": "greedy (top_k=1), thinking off",
                                     "prompt": "sweep/evaluate_translations.make_prompt"})
            run.summary["engine_load_s"] = round(load_s, 1)
        for ds in DATASETS:
            pp = pred_path(name, ds)
            pp.parent.mkdir(parents=True, exist_ok=True)
            with open(pp, "a", encoding="utf-8") as f:
                for i, pair in enumerate(todo[ds], 1):
                    t0 = time.time()
                    try:
                        hyp, status = tr.translate(make_prompt(pair)), "ok"
                    except Exception as e:
                        hyp, status = "", f"error: {e!r}"
                    lat = time.time() - t0
                    ntok = tr.n_tokens(hyp) if hyp else 0
                    rec = {"id": pair["id"], "dataset": ds, "direction": pair["direction"], "source": pair["source"],
                           "reference": pair["reference"], "prediction": hyp, "status": status,
                           "latency_s": round(lat, 3), "output_tokens": ntok,
                           "truncated": bool(ntok and ntok >= args.max_tokens - 1)}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    sec_per[ds].append(lat)
                    if i % args.log_every == 0 or i == len(todo[ds]):
                        done = read_jsonl(pp)
                        score = chrf_score([r["prediction"] for r in done], [r["reference"] for r in done])
                        left_s, finish = eta()
                        msg = (f"  {name} {ds}: {len(done)}/{len(data[ds])}  chrF++={score:.2f}  "
                               f"{sum(sec_per[ds][-50:]) / len(sec_per[ds][-50:]):.2f} s/sent")
                        if left_s is not None:
                            msg += f"  | all models left ≈ {left_s / 3600:.1f} h -> finish ≈ {finish:%a %d %b %H:%M} ({args.tz})"
                        print(msg, flush=True)
                        if run:
                            run.log({f"{ds}/done": len(done), f"{ds}/chrfpp_running": score,
                                     f"{ds}/sec_per_sentence": lat, "eta_hours": (left_s or 0) / 3600})
        tr.close()
        if run:
            for ds in DATASETS:
                done = read_jsonl(pred_path(name, ds))
                run.summary[f"{ds}/chrfpp"] = chrf_score([r["prediction"] for r in done], [r["reference"] for r in done])
                run.summary[f"{ds}/n"] = len(done)
                run.summary[f"{ds}/mean_latency_s"] = sum(r["latency_s"] for r in done) / len(done)
                run.summary[f"{ds}/truncated"] = sum(r["truncated"] for r in done)
                run.summary[f"{ds}/empty"] = sum(not r["prediction"] for r in done)
            run.finish()

    summarize(models, data, out, pred_path, chrf_score, base_name, args, wandb)


def summarize(models, data, out, pred_path, chrf_score, base_name, args, wandb):
    """chrF++ table, delta vs baseline, paired bootstrap p-value vs baseline."""
    from sacrebleu.metrics import CHRF
    from sacrebleu.significance import PairedTest
    rows = []
    for ds in DATASETS:
        ids = [p["id"] for p in data[ds]]
        preds = {}
        for name, _ in models:
            by_id = {r["id"]: r["prediction"] for r in read_jsonl(pred_path(name, ds))}
            if all(i in by_id for i in ids):
                preds[name] = [by_id[i] for i in ids]
        refs = [p["reference"] for p in data[ds]]
        base_score = chrf_score(preds[base_name], refs) if base_name in preds else None
        sig = {}
        if base_name in preds and len(preds) > 1 and args.bootstrap:
            systems = [(base_name, preds[base_name])] + [(n, h) for n, h in preds.items() if n != base_name]
            _, res = PairedTest(systems, {"chrF": CHRF(char_order=6, word_order=2, beta=2)}, [refs],
                                test_type="bs", n_samples=args.bootstrap)()
            key = [k for k in res if k != "System"][0]
            sig = {n: r for n, r in zip(res["System"], res[key])}
        for name, _ in models:
            if name not in preds:
                rows.append({"model": name, "dataset": ds, "n": None, "chrfpp": None, "status": "incomplete"})
                continue
            s = chrf_score(preds[name], refs)
            r = sig.get(name)
            rows.append({"model": name, "dataset": ds, "n": len(refs), "chrfpp": round(s, 2),
                         "delta_vs_baseline": round(s - base_score, 2) if base_score is not None else None,
                         "ci95": round(r.ci, 2) if r is not None and r.ci is not None else None,
                         "p_value_vs_baseline": (round(r.p_value, 4) if r is not None and r.p_value is not None
                                                 else None),
                         "status": "complete"})
    path = out / "chrf_summary.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "dataset", "n", "chrfpp", "delta_vs_baseline", "ci95",
                                          "p_value_vs_baseline", "status"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nchrF++ (baseline = {base_name}); p < 0.05 means the difference is unlikely to be noise")
    for r in rows:
        print(f"  {r['model']:16s} {r['dataset']:10s} chrF++={r['chrfpp']}  Δ={r.get('delta_vs_baseline')}  "
              f"p={r.get('p_value_vs_baseline')}")
    print("wrote", path)
    if wandb:
        run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, group=args.wandb_group,
                         job_type="summary", name="chrf_summary")
        import pandas as pd
        run.log({"chrf_summary": wandb.Table(dataframe=pd.DataFrame(rows))})
        run.finish()


if __name__ == "__main__":
    main()
