from pathlib import Path

from pymoo.indicators.hv import HV

import numpy as np
from common import (
    normalize_front,
    load_front,
    build_front_parser,
    apply_worst_bounds,
    DEFAULT_JOINT_FRONT,
    DEFAULT_MODEL_FRONT,
    DEFAULT_CLOUD_FRONT,
    DEFAULT_PRACTITIONER_FRONT,
)


def compute_hypervolume(
    joint_path: Path = DEFAULT_JOINT_FRONT,
    model_path: Path = DEFAULT_MODEL_FRONT,
    cloud_path: Path = DEFAULT_CLOUD_FRONT,
    practitioner_path: Path = DEFAULT_PRACTITIONER_FRONT,
) -> None:
    """Compute and print the Hypervolume (HV) indicator for each Pareto front.

    All fronts are normalised to [0, 1]^3 before evaluation.  The reference
    point is set to (0.0, 1.0, 1.0), corresponding to the worst acceptable
    values in normalised space.

    Fronts evaluated:
    - Joint optimisation  (default: R2)
    - Model-only baseline (default: B1)
    - Cloud-only baseline (default: B2)
    - Practitioner baseline (default: efs-based)
    """
    # Joint-optimization Pareto front
    normalized_joint_front = normalize_front(load_front(joint_path))
    print("Normalized Joint Front:", normalized_joint_front)

    # Model-optimization Pareto front
    normalized_model_front = normalize_front(load_front(model_path))

    # Cloud-optimization Pareto front
    normalized_cloud_front = normalize_front(load_front(cloud_path))

    # Practitioner baseline Pareto front
    normalized_practitioner_front = normalize_front(load_front(practitioner_path))

    # Initialise HV indicator; ref_point anchors the dominated-volume calculation
    ind_hv = HV(ref_point=np.array([0.000, 1.000, 1.000]))

    print("Hypervolume Joint:", round(ind_hv(normalized_joint_front), 3))
    print("Hypervolume Model:", round(ind_hv(normalized_model_front), 3))
    print("Hypervolume Cloud:", round(ind_hv(normalized_cloud_front), 3))
    print("Hypervolume Practitioner:", round(ind_hv(normalized_practitioner_front), 3))


if __name__ == "__main__":
    args = build_front_parser(
        "Compute the Hypervolume indicator for each Pareto front.", with_reference=False
    ).parse_args()
    apply_worst_bounds(args)
    compute_hypervolume(args.joint, args.model, args.cloud, args.practitioner)
