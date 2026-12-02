"""Permutation importance analysis for the three SAE objectives using Random Forests."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

RAW_FEATURE_NAMES = [
    "num_inference_steps", "resolution", "scheduler",
    "generator_instance_type", "evaluator_instance_type", "pricing_strategy",
    "compute_units", "storage_type", "num_generated_images",
]


K = 100  # number of trees


def load_samples(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    feasible = df["feasible"].astype(str).str.upper() == "TRUE"
    return df[feasible & df["accuracy"].notna()].reset_index(drop=True)


def _plot_importance(result, feature_names: list, title: str, out_path: Path) -> None:
    order = result.importances_mean.argsort()[::-1]
    means = result.importances_mean[order]
    stds = result.importances_std[order]
    names = [feature_names[i] for i in order]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(
        names[::-1],
        means[::-1],
        xerr=stds[::-1],
        align="center",
        capsize=3,
    )
    ax.set_xlabel("Permutation importance (mean decrease in R²)")
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main(csv_path: Path, random_state: int) -> None:
    df = load_samples(csv_path)
    print(f"Loaded {len(df)} feasible samples with known objectives.")

    X = df[RAW_FEATURE_NAMES].to_numpy(dtype=float)
    y_acc  = df["accuracy"].to_numpy(dtype=float)
    y_run  = np.log1p(np.maximum(0.0, df["runtime"].to_numpy(dtype=float)))
    y_cost = np.log1p(np.maximum(0.0, df["cost"].to_numpy(dtype=float)))

    X_train, X_val, y_acc_tr, y_acc_val, y_run_tr, y_run_val, y_cost_tr, y_cost_val = (
        train_test_split(X, y_acc, y_run, y_cost, test_size=0.3, random_state=random_state)
    )
    print(f"Train: {len(X_train)}   Val: {len(X_val)}")

    out_dir = Path(__file__).resolve().parent.parent.parent.parent / "logs" / "analysis"

    for target, y_tr, y_val, label in [
        ("accuracy", y_acc_tr,  y_acc_val,  "Accuracy"),
        ("runtime",  y_run_tr,  y_run_val,  "Runtime (log1p)"),
        ("cost",     y_cost_tr, y_cost_val, "Cost (log1p)"),
    ]:
        print(f"\n--- {label} ---")
        rf = RandomForestRegressor(n_estimators=K, random_state=random_state)
        rf.fit(X_train, y_tr)

        r = permutation_importance(rf, X_val, y_val, n_repeats=30, random_state=random_state)

        for i in r.importances_mean.argsort()[::-1]:
            if r.importances_mean[i] - 2 * r.importances_std[i] > 0:
                print(f"  {RAW_FEATURE_NAMES[i]:<20}"
                      f"{r.importances_mean[i]:.3f}"
                      f" +/- {r.importances_std[i]:.3f}")

        _plot_importance(
            r,
            RAW_FEATURE_NAMES,
            title=f"Permutation Importance — {label}",
            out_path=out_dir / f"permutation_importance_{target}.png",
        )

        if target == "accuracy":
            _plot_importance_by_resolution(
                rf, X_val, y_acc_val, RAW_FEATURE_NAMES, random_state,
                out_path=out_dir / "permutation_importance_accuracy_by_resolution.png",
            )


def _plot_importance_by_resolution(
    rf, X_val: np.ndarray, y_val: np.ndarray,
    feature_names: list, random_state: int, out_path: Path,
) -> None:
    RES_IDX = feature_names.index("resolution")
    res_indices = sorted(set(X_val[:, RES_IDX].astype(int)))
    res_labels = [str(r) for r in res_indices]

    res_results = []
    for res_idx_val in res_indices:
        mask = X_val[:, RES_IDX].astype(int) == res_idx_val
        if mask.sum() < 5:
            res_results.append(None)
            continue
        r = permutation_importance(rf, X_val[mask], y_val[mask], n_repeats=30, random_state=random_state)
        res_results.append(r)

    valid = [r for r in res_results if r is not None]
    x_max = max(r.importances_mean.max() for r in valid) if valid else 1.0
    x_min = min(r.importances_mean.min() for r in valid) if valid else 0.0
    x_margin = max((x_max - x_min) * 0.05, 0.02)

    n_res = len(res_indices)
    ncols = min(n_res, 3)
    nrows = (n_res + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows), squeeze=False)
    feat_arr = np.array(feature_names)

    for plot_i, (res_label, r) in enumerate(zip(res_labels, res_results)):
        ax = axes.ravel()[plot_i]
        if r is None:
            ax.set_title(f"res={res_label} (too few samples)")
            ax.axis("off")
            continue
        order = r.importances_mean.argsort()
        ax.barh(
            feat_arr[order],
            r.importances_mean[order],
            xerr=r.importances_std[order],
            align="center",
            capsize=3,
        )
        ax.set_xlabel("Permutation importance (mean decrease in R²)")
        ax.set_title(f"Accuracy — resolution={res_label}")
        ax.set_xlim(x_min - x_margin, x_max + x_margin)

    for ax in axes.ravel()[n_res:]:
        ax.set_visible(False)

    fig.suptitle("Permutation Importance — Accuracy (by resolution)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Permutation importance for the SAE surrogate.")
    parser.add_argument("--csv", type=Path,
                        default=Path(__file__).resolve().parents[3] / "results" / "R1" / "lhs_samples.csv",
                        metavar="CSV")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.csv, args.seed)


"""
python src/analysis/permutation_importance.py
python src/analysis/permutation_importance.py --csv data/lhs_samples.csv
python src/analysis/permutation_importance.py --csv data/lhs_samples.csv --seed 0
"""