import argparse

import numpy as np
from pathlib import Path
import pandas as pd

from sae.generation_manager.generation_manager import Individual

IDEAL_ACCURACY = 0.467
IDEAL_RUNTIME  = 728.52
IDEAL_COST     = 0.2260
WORST_ACCURACY = 0.2110
WORST_RUNTIME  = 8852.77
WORST_COST     = 9.3070

RESULTS_PATH = Path(__file__).parent.parent.parent.parent / "results"

# Default front locations
DEFAULT_REFERENCE_FRONT = RESULTS_PATH / "reference-front.csv"
DEFAULT_JOINT_FRONT = RESULTS_PATH / "R2" / "final_pareto_front.csv"
DEFAULT_MODEL_FRONT = RESULTS_PATH / "B1" / "final_pareto_front_b1.csv"
DEFAULT_CLOUD_FRONT = RESULTS_PATH / "B2" / "final_pareto_front_b2.csv"
DEFAULT_PRACTITIONER_FRONT = (
    RESULTS_PATH / "practitioner_baseline_aws" / "efs-based" / "final_pareto_front_pb.csv"
)


def build_front_parser(description: str, with_reference: bool) -> argparse.ArgumentParser:
    """Build an argument parser exposing the front CSV paths (defaults to the paper's results)."""
    parser = argparse.ArgumentParser(description=description)
    if with_reference:
        parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE_FRONT, metavar="CSV",
                            help="Reference front CSV (default: %(default)s)")
    parser.add_argument("--joint", type=Path, default=DEFAULT_JOINT_FRONT, metavar="CSV",
                        help="Joint-optimisation front CSV (default: %(default)s)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_FRONT, metavar="CSV",
                        help="Model-only baseline front CSV (default: %(default)s)")
    parser.add_argument("--cloud", type=Path, default=DEFAULT_CLOUD_FRONT, metavar="CSV",
                        help="Cloud-only baseline front CSV (default: %(default)s)")
    parser.add_argument("--practitioner", type=Path, default=DEFAULT_PRACTITIONER_FRONT, metavar="CSV",
                        help="Practitioner baseline front CSV (default: %(default)s)")
    parser.add_argument("--worst-accuracy", type=float, default=WORST_ACCURACY, metavar="X",
                        help="Worst accuracy used for normalisation (default: %(default)s)")
    parser.add_argument("--worst-runtime", type=float, default=WORST_RUNTIME, metavar="X",
                        help="Worst runtime used for normalisation (default: %(default)s)")
    parser.add_argument("--worst-cost", type=float, default=WORST_COST, metavar="X",
                        help="Worst cost used for normalisation (default: %(default)s)")
    return parser


def apply_worst_bounds(args: argparse.Namespace) -> None:
    """Override the worst-case normalisation bounds with the values parsed from the CLI."""
    global WORST_ACCURACY, WORST_RUNTIME, WORST_COST
    WORST_ACCURACY = args.worst_accuracy
    WORST_RUNTIME = args.worst_runtime
    WORST_COST = args.worst_cost


def normalize_front(front: list) -> np.ndarray:
    return np.array([
        [
            -((ind.accuracy - WORST_ACCURACY) / (IDEAL_ACCURACY - WORST_ACCURACY)),  # negated: maximization → minimization
            (ind.runtime  - IDEAL_RUNTIME)  /  (WORST_RUNTIME  - IDEAL_RUNTIME),
            (ind.cost     - IDEAL_COST)     /  (WORST_COST     - IDEAL_COST)
        ]
        for ind in front
    ])


def load_front(file_path: Path) -> list:
    df = pd.read_csv(file_path)
    return [
        Individual(config=None, accuracy=row.accuracy, runtime=row.runtime, cost=row.cost)
        for row in df.itertuples(index=False)
    ]
