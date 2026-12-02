"""Sensitivity analysis of the three SAE objectives on the preliminary search space.

Produces exactly two figures for the selected objective(s) (--objective, default all three):
  1. Partial Dependence Plot (PDP) of each objective w.r.t. every configuration
     parameter, computed from one Random Forest surrogate per objective.
  2. Mutual-information analysis (horizontal bars, baseline MI +/- bootstrap std) between
     the configuration parameters and each objective (same method as old_pa.py).
"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression

RAW_FEATURE_NAMES = [
    "num_inference_steps", "resolution", "scheduler",
    "generator_instance_type", "evaluator_instance_type", "pricing_strategy",
    "compute_units", "storage_type", "num_generated_images",
]

OBJECTIVES = [
    # (column, axis label, colour)
    ("accuracy", "Accuracy",           "#257de0"),
    ("runtime",  "log(1 + runtime)",   "#257de0"),
    ("cost",     "log(1 + cost)",      "#257de0"),
]

K = 100            # number of trees in each Random Forest surrogate
MI_BOOTSTRAPS = 30  # bootstrap resamples used to get the std of the MI estimate

# Parameters stored as raw values in the CSV (the others are already index codes).
VALUE_FEATURES = {"num_inference_steps", "resolution", "compute_units", "num_generated_images"}
# Accuracy only depends on the model-quality parameters.
MI_FEATURES = {"accuracy": ["num_inference_steps", "resolution", "scheduler"]}

TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e5e5e5"


def load_samples(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    feasible = df["feasible"].astype(str).str.upper() == "TRUE"
    return df[feasible & df["accuracy"].notna()].reset_index(drop=True)


def _targets(df: pd.DataFrame) -> dict:
    return {
        "accuracy": df["accuracy"].to_numpy(dtype=float),
        "runtime":  np.log1p(np.maximum(0.0, df["runtime"].to_numpy(dtype=float))),
        "cost":     np.log1p(np.maximum(0.0, df["cost"].to_numpy(dtype=float))),
    }


def _tick_labels(df: pd.DataFrame, feature: str, codes: np.ndarray) -> list:
    """Human-readable tick labels: use the `<feature>_value` column when it exists."""
    value_col = f"{feature}_value"
    if value_col in df.columns:
        mapping = (df[[feature, value_col]].drop_duplicates()
                   .set_index(feature)[value_col].to_dict())
        return [str(mapping.get(c, c)) for c in codes]
    return [str(int(c)) if float(c).is_integer() else f"{c:g}" for c in codes]


def _partial_dependence(model, X: np.ndarray, j: int, grid: np.ndarray) -> np.ndarray:
    """Brute-force PD evaluated exactly at the observed levels of feature j."""
    X_mod = X.copy()
    pd_vals = np.empty(len(grid))
    for k, v in enumerate(grid):
        X_mod[:, j] = v
        pd_vals[k] = model.predict(X_mod).mean()
    return pd_vals


def _style_axis(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_partial_dependence(df: pd.DataFrame, X: np.ndarray, targets: dict, objectives: list,
                            random_state: int, out_path: Path) -> None:
    n_obj, n_feat = len(objectives), len(RAW_FEATURE_NAMES)
    single = n_obj == 1
    if single:
        # one objective: 3x3 grid of features, one shared y-axis
        ncols = 3
        nrows = int(np.ceil(n_feat / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.0 * nrows),
                                 sharey=True, squeeze=False)
    else:
        # several objectives: one row per objective, one column per feature
        fig, axes = plt.subplots(n_obj, n_feat, figsize=(2.6 * n_feat, 2.8 * n_obj),
                                 sharey="row", squeeze=False)

    for row, (target, label, color) in enumerate(objectives):
        rf = RandomForestRegressor(n_estimators=K, oob_score=True, random_state=random_state)
        rf.fit(X, targets[target])
        print(f"  {target:<9} RF OOB R² = {rf.oob_score_:.3f}")

        for j, feature in enumerate(RAW_FEATURE_NAMES):
            ax = axes.ravel()[j] if single else axes[row, j]
            grid = np.unique(X[:, j])
            pd_vals = _partial_dependence(rf, X, j, grid)
            pos = np.arange(len(grid))

            ax.plot(pos, pd_vals, linewidth=2, marker="o", markersize=6,
                    color=color, markeredgecolor="white", markeredgewidth=1.5)

            ax.set_xticks(pos)
            ax.set_xticklabels(_tick_labels(df, feature, grid),
                               rotation=0,
                               ha="center")
            ax.set_xlim(-0.5, len(grid) - 0.5)
            _style_axis(ax)

            if row == 0:
                ax.set_title(feature, fontsize=9)

    for ax in axes.ravel()[n_feat if single else axes.size:]:
        ax.set_visible(False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def _ordinal_encode(df: pd.DataFrame) -> np.ndarray:
    """Feature matrix with every parameter as a 0-based level index.

    Instance types, scheduler, pricing and storage are already index codes in the CSV;
    steps, resolution, compute units and number of images hold raw values, so they are
    replaced by the rank of their value within the domain.
    """
    cols = []
    for feature in RAW_FEATURE_NAMES:
        v = df[feature].to_numpy(dtype=float)
        if feature in VALUE_FEATURES:
            v = np.unique(v, return_inverse=True)[1].astype(float)
        cols.append(v)
    return np.column_stack(cols)


def _data_importance(X: np.ndarray, y: np.ndarray, n_repeats: int,
                     random_state: int) -> tuple:
    """Model-free feature importance via mutual information with bootstrap variance.

    The baseline MI is estimated once on the full data; the std comes from repeating
    the estimation on bootstrap resamples.
    """
    rng = np.random.default_rng(random_state)
    n = len(y)
    mi_baseline = mutual_info_regression(X, y, random_state=random_state)
    mi_boot = np.zeros((n_repeats, X.shape[1]))
    for r in range(n_repeats):
        idx = rng.integers(n, size=n)
        mi_boot[r] = mutual_info_regression(X[idx], y[idx], random_state=random_state)
    return mi_baseline, mi_boot.std(axis=0)


def plot_mutual_information(X: np.ndarray, targets: dict, objectives: list,
                            random_state: int, out_path: Path) -> None:
    n_obj = len(objectives)
    fig, axes = plt.subplots(1, n_obj, figsize=(6.5 * n_obj, 5), squeeze=False)

    for ax, (target, label, color) in zip(axes.ravel(), objectives):
        # accuracy: only the model-quality parameters; runtime/cost: all parameters
        names = MI_FEATURES.get(target, RAW_FEATURE_NAMES)
        cols = [RAW_FEATURE_NAMES.index(f) for f in names]
        means, stds = _data_importance(X[:, cols], targets[target],
                                       n_repeats=MI_BOOTSTRAPS, random_state=random_state)
        feat_arr = np.array(names)

        print(f"\n  {label}")
        for i in means.argsort()[::-1]:
            print(f"    {names[i]:<25}{means[i]:.3f} +/- {stds[i]:.3f}")

        order = means.argsort()  # ascending -> largest bar on top
        ax.barh(feat_arr[order], means[order], xerr=stds[order], color=color,
                height=0.7, capsize=3, error_kw={"ecolor": TEXT_SECONDARY, "linewidth": 1})
        ax.set_xlabel(label, fontsize=9)
        _style_axis(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
        ax.tick_params(axis="y", labelsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def main(csv_path: Path, random_state: int, objective_names: list) -> None:
    objectives = [o for o in OBJECTIVES if o[0] in objective_names]
    suffix = "objectives" if len(objectives) == len(OBJECTIVES) else "_".join(objective_names)

    df = load_samples(csv_path)
    print(f"Loaded {len(df)} feasible samples with known objectives.")

    X = df[RAW_FEATURE_NAMES].to_numpy(dtype=float)
    targets = _targets(df)
    out_dir = Path(__file__).resolve().parents[3] / "logs" / "analysis"

    print("\n--- Partial dependence ---")
    plot_partial_dependence(df, X, targets, objectives, random_state,
                            out_path=out_dir / f"partial_dependence_{suffix}.png")

    print("\n--- Mutual information ---")
    plot_mutual_information(_ordinal_encode(df), targets, objectives, random_state,
                            out_path=out_dir / f"mutual_information_{suffix}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="PDP and mutual-information analysis of the three SAE objectives.")
    parser.add_argument("--csv", type=Path,
                        default=Path(__file__).resolve().parents[3] / "results" / "R1" / "lhs_samples.csv",
                        metavar="CSV")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--objective", nargs="+", choices=[t for t, _, _ in OBJECTIVES],
                        default=[t for t, _, _ in OBJECTIVES],
                        help="Objective(s) to analyse (default: all three).")
    args = parser.parse_args()
    # keep canonical order, drop duplicates
    selected = [t for t, _, _ in OBJECTIVES if t in args.objective]
    main(args.csv, args.seed, selected)


"""
python src/analysis/preliminary_analysis/preliminary_analysis.py
python src/analysis/preliminary_analysis/preliminary_analysis.py --csv results/R1/lhs_samples.csv --seed 0
python src/analysis/preliminary_analysis/preliminary_analysis.py --objective accuracy
python src/analysis/preliminary_analysis/preliminary_analysis.py --objective runtime cost
"""
