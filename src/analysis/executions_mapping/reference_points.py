"""Best and worst accuracy, runtime and cost across R2, B1, B2 and the practitioner baseline.

Recursively scans each source folder for executions, i.e. directories holding
both eval_metrics.json and runtime-cost-metrics.json (initial, candidate and
repeated/validation observations are all included). It then prints, across all
sources, the best and worst value of each objective together with the
configuration (and source) that produced it.

Metrics are extracted as in AwsSdgCloudRunner.__read_bucket_results:
    accuracy = eval_metrics.json            -> test.mAP.mAP           (higher is better)
    runtime  = runtime-cost-metrics.json    -> runtime.wall_clock_seconds (lower is better)
    cost     = runtime-cost-metrics.json    -> costs.total_actual_usd (lower is better)

Usage:
    python reference_points.py
    python reference_points.py --results-dir results
"""
import argparse
import json
from pathlib import Path

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"

SOURCES = {
    "R2": "R2",
    "B1": "B1",
    "B2": "B2",
    "Practitioner (EFS)": "practitioner_baseline_aws/efs-based",
}

# Best runtime after the instance-waiting-time adjustment (see docs/aws_sdg_outputs.md).
TRUE_BEST_RUNTIME_CONFIG = "steps50_res256_sched3_nimgs50_gvcpus16_ggpu2_evcpus8_egpu1_compute4_stype3_feasible1"
TRUE_BEST_RUNTIME_MEASURED_S = 1153.52
TRUE_BEST_RUNTIME_WAITING_S = 425

# metric -> (unit, True if higher is better)
METRICS = {
    "accuracy": ("mAP", True),
    "runtime": ("s", False),
    "cost": ("USD", False),
}


def read_execution(execution_dir: Path) -> dict:
    # Only the canonical file names are read; browser-download duplicates such
    # as "eval_metrics(1).json" are ignored.
    eval_metrics = json.loads((execution_dir / "eval_metrics.json").read_text(encoding="utf-8"))
    rc_metrics = json.loads((execution_dir / "runtime-cost-metrics.json").read_text(encoding="utf-8"))
    return {
        "accuracy": eval_metrics["test"]["mAP"]["mAP"],
        "runtime": rc_metrics["runtime"]["wall_clock_seconds"],
        "cost": rc_metrics["costs"]["total_actual_usd"],
        "config": rc_metrics.get("config_encoded", execution_dir.name),
    }


def load_source(results_dir: Path, rel_dir: str) -> list[dict]:
    executions = []
    for eval_file in sorted((results_dir / rel_dir).rglob("eval_metrics.json")):
        execution_dir = eval_file.parent
        if not (execution_dir / "runtime-cost-metrics.json").is_file():
            print(f"[skip] missing runtime-cost-metrics.json in {execution_dir}")
            continue
        execution = read_execution(execution_dir)
        execution["path"] = execution_dir.relative_to(results_dir).as_posix()
        executions.append(execution)
    return executions


def extremes(executions: list[dict]) -> dict:
    """metric -> (best execution, worst execution)."""
    out = {}
    for metric, (_, higher_is_better) in METRICS.items():
        lo = min(executions, key=lambda e: e[metric])
        hi = max(executions, key=lambda e: e[metric])
        out[metric] = (hi, lo) if higher_is_better else (lo, hi)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = ap.parse_args()

    all_executions = []
    for name, rel_dir in SOURCES.items():
        executions = load_source(args.results_dir, rel_dir)
        for e in executions:
            e["source"] = name
        all_executions.extend(executions)

    if not all_executions:
        print("no executions found")
        return

    print(
        f"Reference points from all {len(all_executions)} measurements of the four compared strategies\n"
        f"({', '.join(SOURCES)}), including the validation repetitions.\n"
        "Excluded: preliminary analysis (R1) and controlled experiments E1-E3.\n"
    )
    for metric, (best, worst) in extremes(all_executions).items():
        unit = METRICS[metric][0]
        for label, e in (("best", best), ("worst", worst)):
            print(f"{metric:<8} {label:<5} {e[metric]:>10.3f} {unit:<4} [{e['source']}] {e['config']}")

    print()
    print(
        "NOTE: the runtimes above are the raw measured wall-clock values. The true best runtime\n"
        "      corresponds to the R2 LHS configuration\n"
        f"      pipeline_template_{TRUE_BEST_RUNTIME_CONFIG}.\n"
        f"      It was measured at {TRUE_BEST_RUNTIME_MEASURED_S:.3f} s, but the instance-availability waiting time\n"
        f"      ({TRUE_BEST_RUNTIME_WAITING_S:.3f} s) was subtracted, giving {TRUE_BEST_RUNTIME_MEASURED_S - TRUE_BEST_RUNTIME_WAITING_S:.3f} s,\n"
        "      which is the value used as the runtime reference point. See docs/aws_sdg_outputs.md\n"
        "      for the description of the waiting-time subtraction from runtimes."
    )


if __name__ == "__main__":
    main()
