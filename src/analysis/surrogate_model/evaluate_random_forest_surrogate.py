import argparse

from sae.surrogate_models.aws_joint_sdg_surrogate_models import AwsJointSdgSurrogateModel
from analysis.surrogate_model._surrogate_evaluation import DEFAULT_DATA_PATH, evaluate_surrogate_rank_correlation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the random forest surrogate model via rank correlation.")
    parser.add_argument(
        "--csv-path",
        default=str(DEFAULT_DATA_PATH),
        help="Path to the CSV file with the training data (default: %(default)s)",
    )
    args = parser.parse_args()

    evaluate_surrogate_rank_correlation(
        model_class=AwsJointSdgSurrogateModel,
        model_label="surrogate model",
        seed_label="RF Seed",
        n_runs=45,
        csv_path=args.csv_path,
    )
