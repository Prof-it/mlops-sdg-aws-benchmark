from pathlib import Path

from pymoo.indicators.epsilon import Epsilon
from common import (
    normalize_front,
    load_front,
    build_front_parser,
    apply_worst_bounds,
    DEFAULT_REFERENCE_FRONT,
    DEFAULT_JOINT_FRONT,
    DEFAULT_MODEL_FRONT,
    DEFAULT_CLOUD_FRONT,
    DEFAULT_PRACTITIONER_FRONT,
)


def compute_epsilon_indicator(
    reference_path: Path = DEFAULT_REFERENCE_FRONT,
    joint_path: Path = DEFAULT_JOINT_FRONT,
    model_path: Path = DEFAULT_MODEL_FRONT,
    cloud_path: Path = DEFAULT_CLOUD_FRONT,
    practitioner_path: Path = DEFAULT_PRACTITIONER_FRONT,
) -> None:
    """Compute and print the Additive Epsilon Indicator for each Pareto front.

    All fronts are normalised to [0, 1]^3 before evaluation so that the three
    objectives (accuracy, runtime, cost) are treated on an equal scale.

    Fronts evaluated:
    - Joint optimisation  (default: R2)
    - Model-only baseline (default: B1)
    - Cloud-only baseline (default: B2)
    - Practitioner baseline (default: practitioner_baseline_aws/efs-based)
    """
    # Load reference front (all non-dominated solutions across the baselines)
    normalized_reference_front = normalize_front(load_front(reference_path))

    # Joint-optimization Pareto front
    normalized_joint_front = normalize_front(load_front(joint_path))

    # Model-optimization Pareto front
    normalized_model_front = normalize_front(load_front(model_path))

    # Cloud-optimization Pareto front
    normalized_cloud_front = normalize_front(load_front(cloud_path))

    # Practitioner baseline Pareto front
    normalized_practitioner_front = normalize_front(load_front(practitioner_path))

    # Initialise the indicator once against the (normalised) reference front
    ind_eps = Epsilon(normalized_reference_front)

    print("Epsilon Joint:", round(ind_eps(normalized_joint_front), 3))
    print("Epsilon Model-only:", round(ind_eps(normalized_model_front), 3))
    print("Epsilon Cloud-only:", round(ind_eps(normalized_cloud_front), 3))
    print("Epsilon Practitioner baseline:", round(ind_eps(normalized_practitioner_front), 3))


if __name__ == "__main__":
    args = build_front_parser(
        "Compute the Additive Epsilon indicator for each Pareto front.", with_reference=True
    ).parse_args()
    apply_worst_bounds(args)
    compute_epsilon_indicator(args.reference, args.joint, args.model, args.cloud, args.practitioner)
