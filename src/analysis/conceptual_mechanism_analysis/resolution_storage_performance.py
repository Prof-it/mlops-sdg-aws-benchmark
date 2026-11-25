"""Resolution and storage performance for E2.

Each configuration folder under results/E2 holds a runtime-cost-metrics.json.
The configurations cross two image resolutions (res, parsed from config_encoded)
with two storage backends (the "storage" field, e.g. EBS/gp3 or EFS).

For each (resolution, storage) pair the table reports:
    Total runtime (s)      runtime.wall_clock_seconds (end-to-end pipeline execution)
    Generator runtime (s)  runtime.generator_seconds
    Evaluator runtime (s)  runtime.evaluator_seconds

Usage:
    python resolution_storage_performance.py
    python resolution_storage_performance.py --results-dir results --param E2
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"

# Best runtime after the instance-waiting-time adjustment (see docs/aws_sdg_outputs.md).
RES256_EFS_CONFIG = "steps10_res256_sched2_nimgs75_gvcpus4_ggpu0_evcpus4_egpu0_compute1_stype3_feasible1"
RES256_EFS_WALL_CLOCK_MEASURED_S = 4712.20
RES256_EFS_EVALUATOR_MEASURED_S = 4186.61
RES256_EFS_WAITING_S = 3711


def load_records(param_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(param_dir.glob("*/runtime-cost-metrics.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        runtime = m["runtime"]
        rows.append({
            "res": int(re.search(r"res(\d+)", m["config_encoded"]).group(1)),
            "storage": m["storage"],
            "total_s": float(runtime["wall_clock_seconds"]),
            "generator_s": float(runtime["generator_seconds"]),
            "evaluator_s": float(runtime["evaluator_seconds"]),
        })
    if not rows:
        raise SystemExit(f"No runtime-cost-metrics.json found under {param_dir}")
    return pd.DataFrame(rows).sort_values(["res", "storage"]).reset_index(drop=True)


def performance_table(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Resolution": df["res"],
        "Storage": df["storage"],
        "Total runtime (s)": df["total_s"].round(3),
        "Generator runtime (s)": df["generator_s"].round(3),
        "Evaluator runtime (s)": df["evaluator_s"].round(3),
    })


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--param", default="E2", help="input parameter folder under results/")
    args = ap.parse_args()

    df = load_records(args.results_dir / args.param)
    print(f"== {args.param}: runtime per resolution and storage ==")
    print(performance_table(df).to_string(index=False))

    print()
    print(
        "NOTE: the total and evaluator runtimes above are the raw measured wall-clock values. For the\n"
        "      res=256, EFS/Bursting configuration\n"
        f"      pipeline_template_{RES256_EFS_CONFIG},\n"
        f"      total runtime was measured at {RES256_EFS_WALL_CLOCK_MEASURED_S:.2f} s and evaluator runtime at\n"
        f"      {RES256_EFS_EVALUATOR_MEASURED_S:.2f} s, but the instance-availability waiting time\n"
        f"      ({RES256_EFS_WAITING_S} s) was subtracted, giving {RES256_EFS_WALL_CLOCK_MEASURED_S - RES256_EFS_WAITING_S:.2f} s total\n"
        f"      and {RES256_EFS_EVALUATOR_MEASURED_S - RES256_EFS_WAITING_S:.2f} s evaluator runtime, which are the values used as\n"
        "      reference. See docs/aws_sdg_outputs.md for the description of the waiting-time\n"
        "      subtraction from runtimes."
    )


if __name__ == "__main__":
    main()
