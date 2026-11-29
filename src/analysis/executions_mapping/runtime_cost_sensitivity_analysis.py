"""Sensitivity of the set-level metrics to runtime/cost variability across repeated executions.

The input CSV holds a Pareto front whose configurations were executed several times.
Accuracy is fixed (``mean_accuracy``), while runtime and cost are available per execution
(``runtime_1, runtime_2, ...`` / ``cost_1, cost_2, ...``).

For each execution ``i`` the front (mean_accuracy, runtime_i, cost_i) is normalised and the
set-level metrics are computed (Hypervolume, Additive Epsilon, IGD, IGD+), using the same
reference point / reference front as the scripts in ``src/analysis/set-level-metrics``.
Finally, mean and standard deviation of each metric across executions are reported.

Usage:
    python src/analysis/executions_mapping/runtime_cost_sensitivity_analysis.py \
        --input results/R2/pareto_front_runtime_cost_variation.csv
"""

import argparse
import re
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pymoo.indicators.epsilon import Epsilon
from pymoo.indicators.hv import HV
from pymoo.indicators.igd import IGD
from pymoo.indicators.igd_plus import IGDPlus

SET_LEVEL_METRICS_DIR = Path(__file__).resolve().parent.parent / "set-level-metrics"
sys.path.insert(0, str(SET_LEVEL_METRICS_DIR))
import common

DEFAULT_INPUT = common.RESULTS_PATH / "R2" / "pareto_front_runtime_cost_variation.csv"
HV_REF_POINT = np.array([0.000, 1.000, 1.000])
METRICS = ["Hypervolume", "Epsilon", "IGD", "IGD+"]


def detect_executions(df: pd.DataFrame) -> list[int]:
    """Return the execution indices i for which both runtime_i and cost_i columns exist."""
    runtime_ids = {int(m.group(1)) for c in df.columns if (m := re.fullmatch(r"runtime_(\d+)", c))}
    cost_ids = {int(m.group(1)) for c in df.columns if (m := re.fullmatch(r"cost_(\d+)", c))}
    executions = sorted(runtime_ids & cost_ids)
    if not executions:
        raise ValueError("No matching runtime_<i>/cost_<i> column pairs found in the input CSV.")
    return executions


def front_for_execution(df: pd.DataFrame, execution: int) -> list:
    """Build the front of Individuals using mean accuracy and the runtime/cost of one execution."""
    return [
        common.Individual(config=None, accuracy=acc, runtime=rt, cost=cs)
        for acc, rt, cs in zip(df["mean_accuracy"], df[f"runtime_{execution}"], df[f"cost_{execution}"])
    ]


def compute_metrics(front: np.ndarray, reference_front: np.ndarray) -> dict[str, float]:
    return {
        "Hypervolume": float(HV(ref_point=HV_REF_POINT)(front)),
        "Epsilon": float(Epsilon(reference_front)(front)),
        "IGD": float(IGD(reference_front)(front)),
        "IGD+": float(IGDPlus(reference_front)(front)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, metavar="CSV",
                        help="Front CSV with mean_accuracy, runtime_<i>, cost_<i> columns (default: %(default)s)")
    parser.add_argument("--worst-accuracy", type=float, default=common.WORST_ACCURACY, metavar="X")
    parser.add_argument("--worst-runtime", type=float, default=common.WORST_RUNTIME, metavar="X")
    parser.add_argument("--worst-cost", type=float, default=common.WORST_COST, metavar="X")
    args = parser.parse_args()
    common.apply_worst_bounds(args)

    df = pd.read_csv(args.input)
    executions = detect_executions(df)
    reference_front = common.normalize_front(common.load_front(common.DEFAULT_REFERENCE_FRONT))

    rows = []
    for execution in executions:
        front = common.normalize_front(front_for_execution(df, execution))
        values = compute_metrics(front, reference_front)
        rows.append({"execution": str(execution), **values})
        print(f"Execution {execution}: " + ", ".join(f"{m}={values[m]:.3f}" for m in METRICS))

    stats = {}
    for metric in METRICS:
        values = [r[metric] for r in rows]
        mean = statistics.mean(values)
        std = statistics.stdev(values) if len(values) > 1 else 0.0
        stats[metric] = (mean, std)

    print(f"\nSummary over {len(executions)} executions (mean +/- sample std):")
    for metric, (mean, std) in stats.items():
        print(f"  {metric:<12} {mean:.3f} +/- {std:.3f}")


if __name__ == "__main__":
    main()
