"""Workload-dependent parallelization of the generator stage for E1.

Each configuration folder under results/E1 holds a runtime-cost-metrics.json.
The workload is the number of inference steps: the smallest value is "low",
the largest is "high". Units (k) are the parallel generator units
(compute_units). W = N * S * (R / 512)^2 with N images (nimgs per category x number of
categories in eval_metrics.json), S inference steps and R resolution, all parsed from config_encoded.

For each workload w and k:
    T_{w,k}  generator runtime, runtime.generator_seconds (generator wall-clock window)
    S_{w,k} = T_{w,1} / T_{w,k}                          (speedup)
    E_{w,k} = S_{w,k} / k                                 (efficiency)
    C_{w,k}  generator compute cost, costs.__generator_compute_usd

A second table, for each workload with k > 1, gives:
    Runtime reduction     = 1 - T_{w,k} / T_{w,1}
    Compute-cost increase = C_{w,k} / C_{w,1} - 1

Usage:
    python workload_dependent_parallelization.py
    python workload_dependent_parallelization.py --results-dir results --param E1
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"


def load_records(param_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(param_dir.glob("*/runtime-cost-metrics.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        cfg = m["config_encoded"]
        steps = int(re.search(r"steps(\d+)", cfg).group(1))
        res = int(re.search(r"res(\d+)", cfg).group(1))
        nimgs = int(re.search(r"nimgs(\d+)", cfg).group(1))
        # nimgs is per category: total images N = nimgs * number of categories
        eval_m = json.loads((f.parent / "eval_metrics.json").read_text(encoding="utf-8"))
        n_images = nimgs * len(eval_m["categories"])
        rows.append({
            "steps": steps,
            "W": n_images * steps * (res / 512) ** 2,
            "k": int(m["compute_units"]),
            "runtime_s": float(m["runtime"]["generator_seconds"]),
            "cost_usd": float(m["costs"]["__generator_compute_usd"]),
        })
    if not rows:
        raise SystemExit(f"No runtime-cost-metrics.json found under {param_dir}")
    df = pd.DataFrame(rows)
    df["workload"] = df["steps"].map(workload_labels(df["steps"].unique()))
    return df.sort_values(["steps", "k"]).reset_index(drop=True)


def workload_labels(steps_values) -> dict:
    steps_values = sorted(steps_values)
    if len(steps_values) == 2:
        return dict(zip(steps_values, ["low", "high"]))
    return {s: f"steps{s}" for s in steps_values}


def baseline(df: pd.DataFrame, col: str) -> pd.Series:
    base = df[df["k"] == 1].set_index("workload")[col]
    missing = set(df["workload"]) - set(base.index)
    if missing:
        raise SystemExit(f"No k=1 baseline for workload(s): {sorted(missing)}")
    return df["workload"].map(base)


def scaling_table(df: pd.DataFrame) -> pd.DataFrame:
    speedup = baseline(df, "runtime_s") / df["runtime_s"]
    return pd.DataFrame({
        "Workload": df["workload"],
        "Inference steps": df["steps"],
        "W": df["W"].round(3),
        "Units (k)": df["k"],
        "Generator runtime (s)": df["runtime_s"].round(3),
        "Speedup": speedup.round(3),
        "Efficiency": (speedup / df["k"]).round(3),
        "Generator compute cost (USD)": df["cost_usd"].round(3),
    })


def tradeoff_table(df: pd.DataFrame) -> pd.DataFrame:
    reduction = 1 - df["runtime_s"] / baseline(df, "runtime_s")
    increase = df["cost_usd"] / baseline(df, "cost_usd") - 1
    out = pd.DataFrame({
        "Workload": df["workload"],
        "Units (k)": df["k"],
        "Runtime reduction": reduction.map("{:.1%}".format),
        "Compute-cost increase": increase.map("{:+.1%}".format),
    })
    return out[df["k"] > 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--param", default="E1", help="input parameter folder under results/")
    args = ap.parse_args()

    df = load_records(args.results_dir / args.param)
    print(f"== {args.param}: generator scaling per workload and parallel units ==")
    print(scaling_table(df).to_string(index=False))
    print()
    print(f"== {args.param}: runtime reduction vs compute-cost increase relative to k=1 ==")
    print(tradeoff_table(df).to_string(index=False))


if __name__ == "__main__":
    main()
