"""Mean accuracy per generator/evaluator GPU pair for B2.

Records are taken from results/B2/lhs_samples_bo.csv and
results/B2/candidates/*.csv. The GPU family (g4dn, g5, g6, g6e, ...) is the
instance-type prefix. Records without an accuracy value are skipped.

Prints a table with generator GPUs as rows and evaluator GPUs as columns;
each cell is "mean accuracy (n records)".

Usage:
    python generator-evaluator-gpu-pair-analysis.py
    python generator-evaluator-gpu-pair-analysis.py --results-dir results --param B2
"""
import argparse
from pathlib import Path

import pandas as pd

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"


def load_records(param_dir: Path) -> pd.DataFrame:
    files = [param_dir / "lhs_samples_bo.csv", *sorted((param_dir / "candidates").glob("*.csv"))]
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["generator_gpu"] = df["generator_instance_type"].str.split(".").str[0]
    df["evaluator_gpu"] = df["evaluator_instance_type"].str.split(".").str[0]
    return df.dropna(subset=["accuracy"])


def gpu_order(name: str):
    # g4dn < g5 < g6 < g6e
    digits = "".join(c for c in name if c.isdigit())
    return int(digits or 0), name


def pair_table(df: pd.DataFrame) -> pd.DataFrame:
    stats = df.groupby(["generator_gpu", "evaluator_gpu"])["accuracy"].agg(["mean", "count"])
    gens = sorted(df["generator_gpu"].unique(), key=gpu_order)
    evals = sorted(df["evaluator_gpu"].unique(), key=gpu_order)
    table = pd.DataFrame("-", index=pd.Index(gens, name="generator \\ evaluator"), columns=evals)
    for (g, e), row in stats.iterrows():
        table.loc[g, e] = f"{row['mean']:.3f} ({int(row['count'])})"
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--param", default="B2", help="input parameter folder under results/")
    args = ap.parse_args()

    df = load_records(args.results_dir / args.param)
    print(f"== {args.param}: mean accuracy (count) per generator/evaluator GPU pair, {len(df)} records ==")
    print(pair_table(df).to_string())


if __name__ == "__main__":
    main()
