"""Per-execution accuracy, runtime and cost for a group of repeated configurations.

Reads every execution in a results folder (default: results/E3), prints one row
per execution with its accuracy, runtime and cost, then the mean and sample
standard deviation (ddof=1) of each metric over the group.

An execution is a pair of eval_metrics*.json and runtime-cost-metrics*.json
files sharing the same directory and the same suffix, so both layouts work:
    E3/eval_metrics (1).json   + E3/runtime-cost-metrics (1).json
    R2/.../<config>/eval_metrics.json + R2/.../<config>/runtime-cost-metrics.json

Metrics are extracted as in AwsSdgCloudRunner.__read_bucket_results:
    accuracy = eval_metrics.json            -> test.mAP.mAP
    runtime  = runtime-cost-metrics.json    -> runtime.wall_clock_seconds
    cost     = runtime-cost-metrics.json    -> costs.total_actual_usd

Usage:
    python repeated_configuration_sensitivity.py
    python repeated_configuration_sensitivity.py --results-dir results/E3
"""
import argparse
import json
import statistics
from pathlib import Path

DEFAULT_GROUP_DIR = Path(__file__).resolve().parents[3] / "results" / "E3"

EVAL_PREFIX = "eval_metrics"
RC_PREFIX = "runtime-cost-metrics"

METRICS = ("accuracy", "runtime", "runtime_min", "cost")
HEADERS = {
    "accuracy": "accuracy (mAP)",
    "runtime": "runtime (s)",
    "runtime_min": "runtime (min)",
    "cost": "cost (USD)",
}


def find_executions(group_dir: Path) -> list[tuple[str, Path, Path]]:
    """Return (label, eval_metrics path, runtime-cost-metrics path) per execution."""
    executions = []
    for eval_file in sorted(group_dir.rglob(f"{EVAL_PREFIX}*.json")):
        suffix = eval_file.name[len(EVAL_PREFIX):]
        rc_file = eval_file.with_name(RC_PREFIX + suffix)
        if not rc_file.exists():
            raise FileNotFoundError(f"No {rc_file.name} next to {eval_file}")
        label = str(eval_file.parent.relative_to(group_dir) / suffix.removesuffix(".json").strip())
        executions.append((label.replace("\\", "/").strip("./") or ".", eval_file, rc_file))
    return executions


def read_execution(eval_file: Path, rc_file: Path) -> dict:
    eval_metrics = json.loads(eval_file.read_text(encoding="utf-8"))
    rc_metrics = json.loads(rc_file.read_text(encoding="utf-8"))
    runtime = rc_metrics["runtime"]["wall_clock_seconds"]
    return {
        "config": rc_metrics.get("config_encoded", "unknown"),
        "accuracy": eval_metrics["test"]["mAP"]["mAP"],
        "runtime": runtime,
        "runtime_min": runtime / 60,
        "cost": rc_metrics["costs"]["total_actual_usd"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_GROUP_DIR,
                    help="folder holding the repeated executions (default: results/E3)")
    args = ap.parse_args()

    executions = find_executions(args.results_dir)
    if not executions:
        raise SystemExit(f"No {EVAL_PREFIX}*.json files found under {args.results_dir}")
    rows = [(label, read_execution(e, rc)) for label, e, rc in executions]

    configs = sorted({r["config"] for _, r in rows})
    print(f"Group: {args.results_dir}  ({len(rows)} executions)")
    print(f"Configuration(s): {', '.join(configs)}")
    if len(configs) > 1:
        print("WARNING: the group mixes different configurations.")
    print()

    label_w = max(12, *(len(label) for label, _ in rows))
    col_w = 22
    print(f"{'execution':<{label_w}}" + "".join(f"{HEADERS[m]:>{col_w}}" for m in METRICS))
    print("-" * (label_w + col_w * len(METRICS)))
    for label, r in rows:
        print(f"{label:<{label_w}}" + "".join(f"{r[m]:>{col_w}.4f}" for m in METRICS))
    print("-" * (label_w + col_w * len(METRICS)))

    values = {m: [r[m] for _, r in rows] for m in METRICS}
    means = {m: statistics.mean(v) for m, v in values.items()}
    stds = {m: statistics.stdev(v) if len(v) > 1 else float("nan") for m, v in values.items()}
    print(f"{'mean ± std':<{label_w}}"
          + "".join(f"{f'{means[m]:.4f} ± {stds[m]:.4f}':>{col_w}}" for m in METRICS))


if __name__ == "__main__":
    main()
