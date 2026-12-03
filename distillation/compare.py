"""Collect the latest eval.py run per role from W&B into one comparison table and charts."""

import argparse
import numbers

import wandb

from data import ROLES, add_wandb_arguments, configure_wandb


BASELINE = "student-base"
METRIC_PREFIXES = ("chrf++/", "throughput_", "truncated/", "latency/", "model_size_gb")
SPEED_KEY = "latency/ms_per_output_token"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", default="comparison", help="W&B group the eval.py runs were logged to.")
    add_wandb_arguments(parser)
    args = parser.parse_args()
    configure_wandb(args)

    api = wandb.Api()
    runs = api.runs(
        f"{args.wandb_entity}/{args.wandb_project}",
        filters={"group": args.group},
        order="+created_at",
    )
    latest = {}
    for run in runs:
        # Later runs replace earlier ones, so each role keeps its newest finished evaluation.
        if run.job_type == "eval" and run.state == "finished" and run.config.get("role") in ROLES:
            latest[run.config["role"]] = run
    if not latest:
        parser.error(f"No finished eval.py runs in group {args.group!r}.")

    metrics = {
        role: {
            key: value
            for key, value in run.summary.items()
            if key.startswith(METRIC_PREFIXES) and isinstance(value, numbers.Number)
        }
        for role, run in latest.items()
    }
    metric_keys = sorted({key for values in metrics.values() for key in values})
    chrf_keys = [key for key in metric_keys if key.startswith("chrf++/")]
    baseline = metrics.get(BASELINE, {})
    gain_keys = [f"chrf++_gain_vs_{BASELINE}/{key.removeprefix('chrf++/')}" for key in chrf_keys]

    roles = [role for role in ROLES if role in latest]
    table = wandb.Table(columns=["role", "run", "model", *metric_keys, *gain_keys])
    for role in roles:
        values = metrics[role]
        gains = [
            values[key] - baseline[key] if key in values and key in baseline else None
            for key in chrf_keys
        ]
        table.add_data(
            role,
            latest[role].name,
            latest[role].config.get("model"),
            *(values.get(key) for key in metric_keys),
            *gains,
        )

    run = wandb.init(
        name=f"compare-{args.group}",
        group=args.group,
        job_type="compare",
        config={"eval_runs": {role: latest[role].id for role in roles}},
    )
    charts = {}
    for key in chrf_keys:
        set_name = key.removeprefix("chrf++/")
        charts[f"charts/chrf++_{set_name}"] = wandb.plot.bar(
            table, "role", key, title=f"chrF++ on {set_name}"
        )
        if SPEED_KEY in metric_keys:
            charts[f"charts/quality_vs_speed_{set_name}"] = wandb.plot.scatter(
                table, SPEED_KEY, key, title=f"chrF++ on {set_name} vs ms per output token"
            )
    wandb.log({"comparison": table, **charts})
    for role in roles:
        print(role, latest[role].name, {key: metrics[role].get(key) for key in chrf_keys})
    run.finish()


if __name__ == "__main__":
    main()
