"""Mean and std of accuracy, runtime and cost: practitioner baseline and R2 recommended configuration.

Reads the three practitioner-baseline repeats (EFS-based) and the three R2
executions of the recommended configuration, then prints the mean and sample
standard deviation (ddof=1) of accuracy, runtime and cost for each group.

Metrics are extracted as in AwsSdgCloudRunner.__read_bucket_results:
    accuracy = eval_metrics.json            -> test.mAP.mAP
    runtime  = runtime-cost-metrics.json    -> runtime.wall_clock_seconds
    cost     = runtime-cost-metrics.json    -> costs.total_actual_usd

Usage:
    python practitioner_baseline_comparison.py
    python practitioner_baseline_comparison.py --results-dir results
"""
import argparse
import json
import statistics
from pathlib import Path

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"

BASELINE_DIRS = [
    "practitioner_baseline_aws/efs-based/repeat-1",
    "practitioner_baseline_aws/efs-based/repeat-2",
    "practitioner_baseline_aws/efs-based/repeat-3",
]

R2_CONFIG = (
    "pipeline_template_steps10_res512_sched2_nimgs75_gvcpus8_ggpu2"
    "_evcpus8_egpu0_compute1_stype1_feasible1"
)
R2_DIRS = [
    f"R2/observations/{R2_CONFIG}",
    f"R2/repeated_observations/2/{R2_CONFIG}",
    f"R2/repeated_observations/3/{R2_CONFIG}",
]

# Constant corrections applied to every execution of a group, in case a fixed
# amount of time (seconds) or cost (USD) must be subtracted. 0 = no correction.
BASELINE_RUNTIME_OFFSET_S = 0.0
BASELINE_COST_OFFSET_USD = 0.0
R2_RUNTIME_OFFSET_S = 0.0
R2_COST_OFFSET_USD = 0.0

METRICS = ("accuracy", "runtime", "runtime_min", "cost")
UNITS = {"accuracy": "mAP", "runtime": "s", "runtime_min": "min", "cost": "USD"}


def read_execution(execution_dir: Path, runtime_offset: float, cost_offset: float) -> dict:
    # Only the canonical file names are read; browser-download duplicates such
    # as "eval_metrics(1).json" are ignored.
    eval_metrics = json.loads((execution_dir / "eval_metrics.json").read_text(encoding="utf-8"))
    rc_metrics = json.loads((execution_dir / "runtime-cost-metrics.json").read_text(encoding="utf-8"))
    runtime = rc_metrics["runtime"]["wall_clock_seconds"] - runtime_offset
    return {
        "accuracy": eval_metrics["test"]["mAP"]["mAP"],
        "runtime": runtime,
        "runtime_min": runtime / 60,
        "cost": rc_metrics["costs"]["total_actual_usd"] - cost_offset,
    }


def summarize(executions: list[dict]) -> dict:
    return {
        m: (statistics.mean(e[m] for e in executions), statistics.stdev(e[m] for e in executions))
        for m in METRICS
    }


def load_group(results_dir: Path, dirs: list[str], runtime_offset: float, cost_offset: float) -> list[dict]:
    return [read_execution(results_dir / d, runtime_offset, cost_offset) for d in dirs]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = ap.parse_args()

    groups = {
        "Practitioner baseline": load_group(
            args.results_dir, BASELINE_DIRS, BASELINE_RUNTIME_OFFSET_S, BASELINE_COST_OFFSET_USD
        ),
        "R2": load_group(args.results_dir, R2_DIRS, R2_RUNTIME_OFFSET_S, R2_COST_OFFSET_USD),
    }

    cols = [f"{m.replace('_min', '')} ({UNITS[m]})" for m in METRICS]
    print(f"{'':<24}" + "".join(f"{c:>22}" for c in cols))
    for name, executions in groups.items():
        stats = summarize(executions)
        cells = [f"{stats[m][0]:.3f} +- {stats[m][1]:.3f}" for m in METRICS]
        print(f"{name:<24}" + "".join(f"{c:>22}" for c in cells))


if __name__ == "__main__":
    main()
