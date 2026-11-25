"""Accuracy sensitivity to the model-side parameters.

Isolates the model-side parameters (inference steps, image resolution, scheduler
and number of generated images) and, for each value of each parameter, reports
the mean, sample standard deviation (ddof=1) and count of the accuracy objective
over the evaluated records.

Records are taken from (paths relative to the repository root):
    results/R2/lhs_samples.csv
    results/B1/lhs_samples_mo.csv
    results/practitioner_baseline_aws/efs-based/first_run_pb.csv

Records without an accuracy value (infeasible / not executed) are skipped.

Usage:
    python accuracy_sensitivity_analysis.py
    python accuracy_sensitivity_analysis.py --results-dir results
"""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"

SOURCES = (
    "R2/lhs_samples.csv",
    "B1/lhs_samples_mo.csv",
    "practitioner_baseline_aws/efs-based/first_run_pb.csv",
)

# parameter -> candidate column names, in order of preference
PARAMETERS = {
    "num_inference_steps": ("num_inference_steps",),
    "resolution": ("resolution",),
    "scheduler": ("scheduler_value", "scheduler"),
    "num_generated_images": ("num_generated_images", "nimgs"),
}
NUMERIC_PARAMETERS = {"num_inference_steps", "resolution", "num_generated_images"}


def resolve_sources(results_dir: Path) -> list[Path]:
    files = []
    for pattern in SOURCES:
        matches = sorted(results_dir.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"No file matches {results_dir / pattern}")
        files.extend(matches)
    return files


def read_records(csv_file: Path) -> list[dict]:
    records = []
    with csv_file.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            accuracy = (row.get("accuracy") or "").strip()
            if not accuracy:
                continue
            record = {"accuracy": float(accuracy)}
            for param, columns in PARAMETERS.items():
                column = next((c for c in columns if c in row), None)
                if column is None:
                    raise KeyError(f"{csv_file}: none of {columns} found in header")
                value = row[column].strip()
                record[param] = int(float(value)) if param in NUMERIC_PARAMETERS else value
            records.append(record)
    return records


def summarize(records: list[dict], param: str) -> list[tuple]:
    groups = defaultdict(list)
    for r in records:
        groups[r[param]].append(r["accuracy"])
    rows = []
    for value in sorted(groups):
        acc = groups[value]
        std = statistics.stdev(acc) if len(acc) > 1 else float("nan")
        rows.append((value, statistics.mean(acc), std, len(acc)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR,
                    help="root results folder (default: <repo>/results)")
    args = ap.parse_args()

    records = []
    print("Sources:")
    for csv_file in resolve_sources(args.results_dir):
        file_records = read_records(csv_file)
        records.extend(file_records)
        print(f"  {csv_file.relative_to(args.results_dir).as_posix():<65} {len(file_records):>4} records")
    print(f"Total records with accuracy: {len(records)}\n")

    for param in PARAMETERS:
        print(f"== {param}")
        print(f"{'value':>14}{'mean':>10}{'std':>10}{'count':>8}")
        for value, mean, std, count in summarize(records, param):
            print(f"{str(value):>14}{mean:>10.3f}{std:>10.3f}{count:>8}")
        print()


if __name__ == "__main__":
    main()
