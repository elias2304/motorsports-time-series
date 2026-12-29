import pandas as pd
import numpy as np
from .data_prep import folds

KEYS = ["unique_id", "ds"]


def evaluate(end, runner, df, hist_cols, cal_enc, runner_kwargs = {}, n_folds=12):
    """
    walk-forward validation with expanding window across monthly folds.
    """
    results, models = [], {}
    for cutoff, train, valid in folds(df, end, hist_cols, n=n_folds):
        h = valid["ds"].nunique()  # exact days in this validation month
        preds, model = runner(train, cal_enc, hist_cols, h=h, **runner_kwargs)
        res = valid[KEYS + ["y"]].merge(preds, on=KEYS, validate="one_to_one")
        results.append(res.assign(cutoff=cutoff))
        models[cutoff] = model
    return pd.concat(results, ignore_index=True), models


def _compute_metric_row(g: pd.DataFrame) -> pd.Series:
    valid = g[["y", "y_hat"]].dropna()
    if valid.empty:
        return pd.Series(
            {"wMAPE": np.nan, "MAE": np.nan, "R2": np.nan, "MSE": np.nan, "RMSE": np.nan}
        )

    y = valid["y"].to_numpy(dtype=np.float64)
    y_hat = valid["y_hat"].to_numpy(dtype=np.float64)
    err = y - y_hat
    abs_err = np.abs(err)

    abs_y_sum = np.abs(y).sum()
    wmape = float(abs_err.sum() / abs_y_sum) if abs_y_sum > 0 else np.nan

    mae = float(abs_err.mean())
    mse = float((err**2).mean())
    rmse = float(np.sqrt(mse))

    ss_res = float((err**2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = float(1.0 - ss_res / ss_tot) if (len(y) >= 2 and ss_tot > 0) else np.nan

    return pd.Series({"wMAPE": wmape, "MAE": mae, "R2": r2, "MSE": mse, "RMSE": rmse})


def metrics_total_by_model(df: pd.DataFrame) -> pd.DataFrame:
    """Compute total metrics across all series and folds for each model."""
    group_cols = ["family", "model"] if "family" in df.columns else ["model"]
    out = (
        df.groupby(group_cols, observed=True, sort=False)
        .apply(_compute_metric_row, include_groups=False)
        .reset_index()
    )
    return out.sort_values("wMAPE", ascending=True, na_position="last").reset_index(drop=True)


def metrics_by_model_and_series(df: pd.DataFrame) -> pd.DataFrame:
    """Compute metrics per model and per series"""
    group_cols = (
        ["family", "model", "unique_id"]
        if "family" in df.columns
        else ["model", "unique_id"]
    )
    out = (
        df.groupby(group_cols, observed=True, sort=False)
        .apply(_compute_metric_row, include_groups=False)
        .reset_index()
    )
    return out.sort_values(["model", "wMAPE"], ascending=[True, True], na_position="last").reset_index(drop=True)



import math
import matplotlib.pyplot as plt


def plot_top_models_by_series(
    val_all: pd.DataFrame,
    total_metrics: pd.DataFrame,
    top_k: int = 4,
    exclude_models: tuple[str, ...] = ("index",),
    id_col: str = "unique_id",
    ds_col: str = "ds",
    y_col: str = "y",
    cutoff_col: str = "cutoff",
    series_list: list[str] | None = None,
    ncols: int = 3,
    figsize_per_panel: tuple[float, float] = (5.2, 3.2),
):
    """Plot actual `y` vs. predictions for the top-K models per series."""
    # Rank models, exclude artifacts (like 'index'), and keep only columns present in val_all
    ranked = (
        total_metrics[~total_metrics["model"].isin(exclude_models)]
        .sort_values(by=["wMAPE", "RMSE", "MAE"], ascending=[True, True, True])
    )
    available_cols = set(val_all.columns)
    top_models = [m for m in ranked["model"] if m in available_cols][:top_k]

    if not top_models:
        raise ValueError("None of the top ranked models exist as columns in `val_all`.")

    df = val_all.copy()
    df[ds_col] = pd.to_datetime(df[ds_col])

    # 2. Choose series to plot
    all_series = sorted(df[id_col].unique())
    targets = series_list if series_list is not None else all_series
    n_panels = len(targets)
    nrows = math.ceil(n_panels / ncols)

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(figsize_per_panel[0] * ncols, figsize_per_panel[1] * nrows),
        sharex=False,
        squeeze=False,
    )
    axes_flat = axes.ravel()

    # 3. Plot actuals + top-K model predictions
    for ax, uid in zip(axes_flat, targets):
        sub = df[df[id_col] == uid].sort_values(ds_col)
        if sub.empty:
            ax.set_visible(False)
            continue

        ax.plot(sub[ds_col], sub[y_col], label="Actual (y)", color="black", linewidth=2.0)

        for model in top_models:
            ax.plot(
                sub[ds_col],
                sub[model],
                label=model,
                linewidth=1.35,
                alpha=0.9,
            )

        # Mark fold boundaries if multiple cutoffs are present (handy once n=12)
        if cutoff_col in sub.columns and sub[cutoff_col].nunique() > 1:
            for cutoff in sorted(sub[cutoff_col].unique()):
                ax.axvline(pd.to_datetime(cutoff), color="gray", linestyle="--", linewidth=0.8, alpha=0.6)

        ax.set_title(str(uid), fontsize=10, fontweight="bold")
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        ax.grid(True, linestyle=":", alpha=0.4)

    for ax in axes_flat[n_panels:]:
        ax.set_visible(False)

    # Single shared legend at the top
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"Actual vs. Top {len(top_models)} Models ({', '.join(top_models)})", y=1.06, fontsize=13)
    fig.tight_layout()
    return fig, axes, top_models
