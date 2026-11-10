"""Illustrative post-hoc W&B import of the October 21 summary results.

This is a new example for review, not the original historical import script.
By default it validates local inputs and does not import W&B or contact a server.
"""
import argparse
import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "example_data"


def read_table(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = list(reader)
    if not columns or not rows:
        raise ValueError(f"Empty CSV: {path}")
    return columns, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dry-run", "offline", "online"), default="dry-run")
    parser.add_argument("--entity", default="hpml-group-8")
    parser.add_argument("--project", default="brian-wandb-logging-example")
    args = parser.parse_args()
    timing_columns, timing_rows = read_table(DATA / "timing_summary.csv")
    pmu_columns, pmu_rows = read_table(DATA / "pmu_summary.csv")
    image_path = DATA / "thread_scaling.png"
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    print(f"Inputs valid: {len(timing_rows)} timing rows, {len(pmu_rows)} PMU rows, 1 figure.")
    if args.mode == "dry-run":
        print("Dry run: no W&B calls and no upload.")
        return

    # W&B sends results to the server; it does not run the inference experiment.
    import wandb
    if args.mode == "online" and not os.environ.get("WANDB_BASE_URL"):
        raise SystemExit("Set WANDB_BASE_URL before online mode; see README.md.")
    with wandb.init(
        entity=args.entity,
        project=args.project,
        mode=args.mode,
        job_type="post-hoc-summary-example",
        tags=["brian", "example", "historical-summary"],
        config={
            "measurement_date": "2026-10-21",
            "device": "Raspberry Pi 5",
            "model": "Gemma-4-E2B",
            "runtime": "LiteRT-LM 0.17.1",
            "source": "existing CSV summaries; not a new experiment",
        },
        settings=wandb.Settings(x_disable_stats=True, x_disable_meta=True, console="off"),
    ) as run:
        # CSV values are strings here so this table preserves the source as written.
        run.log({
            "timing_summary": wandb.Table(columns=timing_columns, data=[[r[c] for c in timing_columns] for r in timing_rows]),
            "pmu_summary": wandb.Table(columns=pmu_columns, data=[[r[c] for c in pmu_columns] for r in pmu_rows]),
            "thread_scaling": wandb.Image(str(image_path)),
        })
        # The numerical example below is a precomputed three-run median, not an
        # individual experiment or an uploaded time series.
        selected = next((r for r in timing_rows if r["configuration"] == "t4_p128_d64"), None)
        if selected:
            run.summary["example_median_decode_tokens_per_s"] = float(selected["decode_tokens_per_s"])
            run.summary["example_median_ttft_seconds"] = float(selected["ttft_seconds"])

        # Artifacts are uploaded with log_artifact. api.artifact(...).download()
        # is a separate, optional way for someone else to retrieve that data.
        artifact = wandb.Artifact("brian-cpu-summary-example", type="dataset")
        for path in (DATA / "timing_summary.csv", DATA / "pmu_summary.csv", image_path):
            artifact.add_file(str(path), name=path.name)
        run.log_artifact(artifact)
    print(f"Completed in {args.mode} mode.")


if __name__ == "__main__":
    main()
